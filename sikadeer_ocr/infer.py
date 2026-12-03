"""Inference with safeguards against the two typical failures of generative OCR.

1. The decoder writes what the sentence "should" say instead of what is on the page.
   -> every text line is also read by the CTC head, which has no language prior. Where the two
      readings differ the span is reported as uncertain (both readings are kept; nothing is silently chosen).
2. The decoder over-generates or loops.
   -> the token limit comes from the image size (and, for a line, from the CTC character count), and
      SikaDeerOCR.generate stops and trims repeated tails.

Region-first reading (read_page): one pass over the page for layout (regions + boxes), then each text
region is cropped, cut into lines, and every line is read on its own. Short sequences keep a 1B decoder on track.
"""
from __future__ import annotations

import json
import unicodedata

import cv2
import numpy as np
import torch
from rapidfuzz.distance import Levenshtein

from . import preprocess as D
from . import tasks as T
from .model import ctc_decode

# Token limit = A * (number of 32x32 px cells) + B: generous for real text, tight enough to stop a runaway output.
BUDGET = {"text": (1.4, 32), "markdown": (1.5, 48), "json": (1.5, 128), "kv": (1.5, 128), "short": (0.0, 48), "cangjie": (0.0, 640)}
TOKENS_PER_CTC_CHAR = 2.5          # line crops: limit = 2.5 x CTC characters + 16 (observed max 2.2 tokens/char)
CHECKED_TYPES = ("heading", "paragraph", "line", "list", "key_value")
NO_TEXT = ("（沒有文字）", "(沒有文字)")


def token_budget(task, h, w, ctc_chars=None):
    cells = ((h + 31) // 32) * ((w + 31) // 32)
    a, b = BUDGET.get(task, BUDGET["json"])                 # free-form instruction: the most generous limit
    n = int(a * cells + b)
    if ctc_chars:
        n = min(n, int(TOKENS_PER_CTC_CHAR * ctc_chars + 16))
    return n


def _norm(s):
    return "".join(unicodedata.normalize("NFKC", s).split())


def cross_check(llm_text, ctc_text, ctc_conf=None, min_conf=0.5):
    """Compare the decoder's reading of a line with the CTC reading.

    Returns dict(text, norm, agreement in [0,1], uncertain=[dict(start, end, llm, ctc)]); start/end index `text`
    (the decoder's reading as written), llm/ctc are the folded strings that differ. A span whose CTC side is itself below min_conf gets
    low=True, so a caller can rank the flags; it is still reported.
    """
    a, b = _norm(llm_text), _norm(ctc_text)
    spans = []
    for tag, i0, i1, j0, j1 in Levenshtein.opcodes(a, b):
        if tag == "equal":
            continue
        low = bool(ctc_conf) and j1 > j0 and len(ctc_conf) >= j1 and min(ctc_conf[j0:j1]) < min_conf
        spans.append(dict(start=i0, end=i1, llm=a[i0:i1], ctc=b[j0:j1], low=low))
    dist = Levenshtein.distance(a, b)
    # `text` is the decoder's own reading (spaces between words, full-width punctuation kept); the spans,
    # computed on the folded text, are moved onto it. `norm` keeps the folded text the comparison used.
    shown = llm_text.strip()
    pos = [i for i, ch in enumerate(shown) for _ in _norm(ch)]
    if len(pos) != len(a):                                 # folding is not per character here: keep the old form
        return dict(text=a, norm=a, ctc=b, agreement=1.0 - dist / max(1, len(a), len(b)), uncertain=spans)
    for sp in spans:
        s0 = pos[sp["start"]] if sp["start"] < len(pos) else len(shown)
        sp["start"], sp["end"] = s0, (pos[sp["end"] - 1] + 1 if sp["end"] > sp["start"] else s0)
    return dict(text=shown, norm=a, ctc=b, agreement=1.0 - dist / max(1, len(a), len(b)), uncertain=spans)


def mark(text, spans):
    """Render uncertain spans inline as ⟦decoder|ctc⟧ for human review."""
    out, k = [], 0
    for s in spans:
        out.append(text[k:s["start"]]); out.append(f"⟦{s['llm']}|{s['ctc']}⟧"); k = s["end"]
    return "".join(out) + text[k:]


# --------------------------------------------------------------------------- #
# line splitting (projection profiles; no model)
# --------------------------------------------------------------------------- #
def _segments(profile, thr):
    on = profile > thr
    edges = np.flatnonzero(np.diff(np.concatenate([[0], on.view(np.int8), [0]])))
    return [(int(a), int(b)) for a, b in zip(edges[::2], edges[1::2])]


def _merge_small(segs, frac=0.4):
    """Attach slivers (punctuation, inserted characters, diacritics) to the nearest real line."""
    if len(segs) < 2:
        return segs
    med = float(np.median([b - a for a, b in segs]))
    out = []
    for a, b in segs:
        if out and (b - a) < frac * med:
            out[-1] = (out[-1][0], b)
        elif out and (out[-1][1] - out[-1][0]) < frac * med:
            out[-1] = (out[-1][0], b)
        else:
            out.append((a, b))
    return out


def split_lines(img, pad=0.18):
    """Cut a text block into lines. Returns (vertical, [x0,y0,x1,y1] in reading order).

    Ink = dark pixels after removing long straight rules. The writing direction is the one whose
    lines are long compared with their thickness.
    """
    g = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    g = cv2.GaussianBlur(g, (0, 0), 1.0)
    bg = cv2.morphologyEx(g, cv2.MORPH_CLOSE, np.ones((25, 25), np.uint8))       # paper + lighting
    ink = ((bg.astype(np.int16) - g) > 28).astype(np.uint8)
    h, w = ink.shape
    for k in (np.ones((1, max(40, w // 3)), np.uint8), np.ones((max(40, h // 3), 1), np.uint8)):
        ink &= ~cv2.dilate(cv2.morphologyEx(ink, cv2.MORPH_OPEN, k), np.ones((3, 3), np.uint8)) & 1
    ys, xs = np.nonzero(ink)
    if len(ys) < 8:
        return False, [[0, 0, w, h]]
    y0, y1, x0, x1 = int(ys.min()), int(ys.max()) + 1, int(xs.min()), int(xs.max()) + 1
    box = ink[y0:y1, x0:x1]
    rows, cols = box.sum(1).astype(np.float32), box.sum(0).astype(np.float32)
    rs = _merge_small(_segments(rows, 0.03 * rows.max()))
    cs = _merge_small(_segments(cols, 0.03 * cols.max()))
    th_r = float(np.median([b - a for a, b in rs])); th_c = float(np.median([b - a for a, b in cs]))
    vertical = (y1 - y0) / max(1.0, th_c) > 1.15 * (x1 - x0) / max(1.0, th_r)
    out = []
    if vertical:
        p = int(th_c * pad)
        for a, b in reversed(cs):                         # columns are read right to left
            out.append([max(0, x0 + a - p), max(0, y0 - p), min(w, x0 + b + p), min(h, y1 + p)])
    else:
        p = int(th_r * pad)
        for a, b in rs:
            out.append([max(0, x0 - p), max(0, y0 + a - p), min(w, x1 + p), min(h, y0 + b + p)])
    return bool(vertical), out


# --------------------------------------------------------------------------- #
# model calls
# --------------------------------------------------------------------------- #
def _dev(model):
    return next(model.encoder.parameters()).device


@torch.no_grad()
def ctc_read(model, images, vertical, charset, max_batch=32, max_pixels=32 * 64 * 1280):
    """CTC reading of line images. Returns [(text, [conf])].

    Lines are batched by padded size and a batch holds at most max_pixels: one tall crop (a rotated
    margin note, a figure) is no longer padded together with 31 wide lines into 32 near-square images.
    """
    itos = [""] + list(charset)
    dev = _dev(model)
    ims = [D.fit(im) for im in images]
    shape = lambda k: ((ims[k].shape[0] + 31) // 32 * 32, (ims[k].shape[1] + 31) // 32 * 32)
    order = sorted(range(len(ims)), key=lambda k: (shape(k), k))
    out, i = [None] * len(ims), 0
    while i < len(order):
        part = [order[i]]
        H, W = shape(order[i])
        while i + len(part) < len(order) and len(part) < max_batch:
            h, w = shape(order[i + len(part)])
            if (len(part) + 1) * max(H, h) * max(W, w) > max_pixels:
                break
            part.append(order[i + len(part)]); H, W = max(H, h), max(W, w)
        i += len(part)
        b = D.collate([dict(image=ims[k], task="text", target="") for k in part])
        sizes = b["sizes"].to(dev)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            feats = model.encoder(b["images"].to(dev), sizes)
            logp, lens = model.ctc(feats, sizes, torch.tensor([vertical[k] for k in part]))
        for k, r in zip(part, ctc_decode(logp, lens, itos)):
            out[k] = r
    return out


@torch.no_grad()
def llm_read(model, images, task, ctc_chars=None, max_new_tokens=2048):
    """Decoder reading. Images are grouped by token grid (the decoder cannot be left-padded).
    Returns [(text, info)] in input order; info has stop ('eos' | 'cap' | 'loop') and token probabilities."""
    dev = _dev(model)
    ims = [D.fit(im) for im in images]
    groups = {}
    for k, im in enumerate(ims):
        groups.setdefault(((im.shape[0] + 31) // 32, (im.shape[1] + 31) // 32), []).append(k)
    res = [None] * len(ims)
    for ks in groups.values():
        for i in range(0, len(ks), 16):
            part = ks[i:i + 16]
            b = D.collate([dict(image=ims[k], task=task, target="") for k in part])
            caps = [token_budget(task, *ims[k].shape[:2], ctc_chars[k] if ctc_chars else None) for k in part]
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                texts, info = model.generate(b["images"].to(dev), b["sizes"].to(dev), b["tasks"],
                                             max_new_tokens=max_new_tokens, caps=caps, return_info=True)
            for k, t, f in zip(part, texts, info):
                res[k] = (t, f)
    return res


@torch.no_grad()
def ask(model, image, instruction, budget="json"):
    """Instruction-guided reading: any free-form instruction about one image -> (answer, stop).
    The CTC cross-check does not apply (the answer is not necessarily a transcription); the length limit
    and the loop guard do."""
    dev = _dev(model)
    im = D.fit(image)
    b = D.collate([dict(image=im, task=instruction, target="")])
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
        texts, info = model.generate(b["images"].to(dev), b["sizes"].to(dev), [instruction],
                                     caps=[token_budget(budget, *im.shape[:2])], return_info=True)
    return texts[0], info[0]["stop"]


def read_lines(model, images, vertical, charset):
    """Read single-line images with both heads and cross-check them."""
    ctc = ctc_read(model, images, vertical, charset)
    llm = llm_read(model, images, "text", [len(t) for t, _ in ctc])
    out = []
    for (ct, cf), (lt, info) in zip(ctc, llm):
        if lt.strip() in NO_TEXT:                          # the decoder's answer for an empty crop
            lt = ""
        r = cross_check(lt, ct, cf)
        r.update(stop=info["stop"], min_prob=min(info["probs"], default=1.0))
        if info["stop"] != "eos" and ct:                   # the decoder ran away on this line: keep the
            r.update(text=ct, llm_text=lt, fallback="ctc",    # CTC reading, flagged as a whole
                     uncertain=[dict(start=0, end=len(ct), llm=_norm(lt)[:40], ctc=ct, low=False)])
        out.append(r)
    return out


def read_page(model, image, charset, margin=0.06):
    """Region-first reading of a page.

    Returns dict(regions=[...], stop=..., ok=bool). Each region keeps the layout pass's own text
    (`text_layout`) and, for text regions, the line-by-line re-reading (`text`, `lines`, `agreement`).
    Tables, seals, signatures and checkbox rows are not re-read (`checked=False`).
    """
    img = D.fit(image)
    H, W = img.shape[:2]
    FH, FW = image.shape[:2]                               # lines are cut from the original resolution
    (raw, info), = llm_read(model, [img], "json")
    obj, status = T.parse_structured("json", raw)
    if obj is None:                                        # layout pass failed: read the page as one block
        obj = {"regions": [{"type": "paragraph", "source": "unknown", "bbox": [0, 0, 999, 999], "text": ""}]}
    regions, crops, owner, vert = [], [], [], []
    for r in obj["regions"]:
        r = dict(r, text_layout=r["text"], checked=False, lines=[])
        regions.append(r)
        if r["type"] not in CHECKED_TYPES or "[x]" in r["text"] or "[ ]" in r["text"]:
            continue
        x0, y0, x1, y1 = [v / 999 for v in r["bbox"]]
        mx, my = margin * (x1 - x0) + 4 / W, margin * (y1 - y0) + 4 / H
        X0, Y0 = int(max(0, x0 - mx) * FW), int(max(0, y0 - my) * FH)
        X1, Y1 = int(min(1, x1 + mx) * FW), int(min(1, y1 + my) * FH)
        if X1 - X0 < 8 or Y1 - Y0 < 8:
            continue
        crop = image[Y0:Y1, X0:X1]
        v, boxes = split_lines(crop)
        for b in boxes:
            if b[2] - b[0] < 6 or b[3] - b[1] < 6:
                continue
            crops.append(crop[b[1]:b[3], b[0]:b[2]]); vert.append(v); owner.append(len(regions) - 1)
            r["lines"].append(dict(bbox=T.norm_bbox([X0 + b[0], Y0 + b[1], X0 + b[2], Y0 + b[3]], FW, FH), vertical=v))
        r["checked"] = bool(r["lines"])
    if crops:
        read = read_lines(model, crops, vert, charset)
        cursor = {}
        for k, res in zip(owner, read):
            j = cursor.get(k, 0); cursor[k] = j + 1
            regions[k]["lines"][j].update(res)
        for r in regions:
            if r["checked"]:
                r["text"] = ("" if r["type"] == "paragraph" else "\n").join(l["text"] for l in r["lines"])
                r["agreement"] = float(np.mean([l["agreement"] for l in r["lines"]]))
                r["n_uncertain"] = sum(len(l["uncertain"]) for l in r["lines"])
    return dict(regions=regions, layout_status=status, layout_stop=info["stop"],
                ok=status != "invalid" and info["stop"] == "eos")


def find_blocks(img):
    """Text blocks of a page in reading order, found without the decoder: [x0, y0, x1, y1] at the input resolution.

    Ink is smeared horizontally (about two characters) and vertically (about half a line), so each paragraph
    becomes one component; blocks are then ordered column by column, top to bottom.
    """
    g = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    bg = cv2.morphologyEx(g, cv2.MORPH_CLOSE, np.ones((25, 25), np.uint8))
    ink = ((bg.astype(np.int16) - g) > 28).astype(np.uint8)
    h, w = ink.shape
    # character height = median height of the ink components; smear 2 characters across, 0.9 down
    _, _, st, _ = cv2.connectedComponentsWithStats(ink, 8)
    hs = st[1:, 3][(st[1:, 3] > 3) & (st[1:, 3] < h * 0.1)]
    ch = float(np.median(hs)) if len(hs) else h / 60
    kx, ky = max(5, int(2.0 * ch)), max(3, int(0.9 * ch))
    blob = cv2.dilate(ink, np.ones((ky, kx), np.uint8))
    n, _, stats, _ = cv2.connectedComponentsWithStats(blob, 8)
    boxes = [[int(x), int(y), int(x + bw), int(y + bh)] for x, y, bw, bh, a in stats[1:]
             if bw > w * 0.01 and bh > h * 0.004 and a > 0]
    if not boxes:
        return [[0, 0, w, h]]
    # a block lying inside another one (text in a framed box: the frame is its own component) would
    # have its lines read twice: keep only the outer block.
    def inside(a, b):
        ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
        return a is not b and ix * iy >= 0.9 * (a[2] - a[0]) * (a[3] - a[1])
    boxes = [a for a in boxes if not any(inside(a, b) for b in boxes)]
    # a short block on the same row as a larger one and just left/right of it (an article number such
    # as "1" before its line, a page-number fragment) is merged into it, so it is read with its line.
    merged = True
    while merged:
        merged = False
        for a in sorted(boxes, key=lambda b: (b[2] - b[0])):
            for b in boxes:
                if a is b or (b[2] - b[0]) <= (a[2] - a[0]):
                    continue
                vy = min(a[3], b[3]) - max(a[1], b[1])
                gap = max(b[0] - a[2], a[0] - b[2])
                if vy > 0.5 * (a[3] - a[1]) and gap < 2.5 * ch and (a[2] - a[0]) < 4 * ch:
                    b[0], b[1], b[2], b[3] = min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])
                    boxes.remove(a); merged = True
                    break
            if merged:
                break
    # Full-width blocks (titles, single-column text) are read in vertical order; narrower blocks are grouped
    # into columns by x-overlap, and a run of columns between two full-width blocks is read column by column.
    wide = lambda b: b[2] - b[0] >= 0.6 * w
    out, run = [], []

    def flush():
        cols = []
        for b in sorted(run, key=lambda b: b[0]):
            for c in cols:
                if b[0] < c[-1][2] and b[2] > min(x[0] for x in c):
                    c.append(b); break
            else:
                cols.append([b])
        # label / value pairs (forms, key-value tables): when most rows hold blocks from several columns,
        # read row by row, left to right, instead of column by column.
        rows = []
        for b in sorted(run, key=lambda b: (b[1] + b[3]) / 2):
            r = rows[-1] if rows else None
            if r and min(b[3], r[1]) - max(b[1], r[0]) > 0.5 * (b[3] - b[1]):
                r[0], r[1] = min(r[0], b[1]), max(r[1], b[3]); r[2].append(b)
            else:
                rows.append([b[1], b[3], [b]])
        if len(cols) >= 2 and len(rows) >= 3 and sum(len(r[2]) >= 2 for r in rows) >= 0.6 * len(rows):
            for r in rows:
                out.extend(sorted(r[2], key=lambda b: b[0]))
        else:
            for c in cols:
                out.extend(sorted(c, key=lambda b: b[1]))
        run.clear()

    for b in sorted(boxes, key=lambda b: b[1]):
        if wide(b):
            flush(); out.append(b)
        else:
            run.append(b)
    flush()
    return out


def erase_rules(img, frac=0.08):
    """White out long straight horizontal and vertical rules (table borders, form lines, underlines)."""
    g = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    ink = (g < 160).astype(np.uint8)
    h, w = ink.shape
    hl = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((1, max(40, int(w * frac))), np.uint8))
    vl = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((max(40, int(h * frac)), 1), np.uint8))
    rules = cv2.dilate(hl | vl, np.ones((3, 3), np.uint8))
    if not rules.any():
        return img
    out = img.copy()
    out[rules > 0] = 255
    return out


def read_page_lines(model, image, charset, pad=4, min_line_ratio=2.5):
    """Layout-free page reading: classical block and line detection on the ORIGINAL resolution, then every
    line is read by the decoder and the CTC head and cross-checked. No long decoder output, so no loops.

    Returns dict(blocks=[dict(bbox, lines=[...])], text=..., marked=...).
    """
    H, W = image.shape[:2]
    original = image
    image = erase_rules(image)                             # table / form rules would split cells into columns
    blocks, crops, owner, vert = [], [], [], []
    for X0, Y0, X1, Y1 in find_blocks(image):
        X0, Y0, X1, Y1 = max(0, X0 - pad), max(0, Y0 - pad), min(W, X1 + pad), min(H, Y1 + pad)
        crop = image[Y0:Y1, X0:X1]
        v, boxes = split_lines(crop)
        blk = dict(bbox=T.norm_bbox([X0, Y0, X1, Y1], W, H), lines=[])
        for b in boxes:
            if b[2] - b[0] < 6 or b[3] - b[1] < 6:
                continue
            crops.append(crop[b[1]:b[3], b[0]:b[2]]); vert.append(v); owner.append(len(blocks))
            blk["lines"].append(dict(bbox=T.norm_bbox([X0 + b[0], Y0 + b[1], X0 + b[2], Y0 + b[3]], W, H), vertical=v))
        blocks.append(blk)
    # The classical splitter is built for typeset text. When most "lines" it finds are short, near-square
    # pieces (handwriting split character by character, form fields), reading them one by one loses the order
    # and the context: read the whole image as one block instead, as the text task does.
    ratios = [c.shape[1] / max(1, c.shape[0]) if not v else c.shape[0] / max(1, c.shape[1]) for c, v in zip(crops, vert)]
    # Only for images the model already sees at full resolution (photos of a line, a note, a small form): a whole
    # page always keeps the line-by-line path, where a long decoder output could run away.
    small = max(H, W) <= D.MAX_SIDE
    if not crops or (small and len(crops) >= 3 and float(np.median(ratios)) < min_line_ratio):
        (text, info), = llm_read(model, [original], "text")
        return dict(blocks=[dict(bbox=[0, 0, 999, 999], lines=[dict(bbox=[0, 0, 999, 999], text=text, uncertain=[],
                    stop=info["stop"], vertical=False)])], text=text, marked=text, fallback="text")
    if crops:
        cursor = {}
        for k, res in zip(owner, read_lines(model, crops, vert, charset)):
            j = cursor.get(k, 0); cursor[k] = j + 1
            blocks[k]["lines"][j].update(res)
    blocks = [b for b in blocks if b["lines"]]
    text = "\n\n".join("\n".join(l["text"] for l in b["lines"]) for b in blocks)
    marked = "\n\n".join("\n".join(mark(l["text"], l["uncertain"]) for l in b["lines"]) for b in blocks)
    return dict(blocks=blocks, text=text, marked=marked)


def to_markdown(page):
    """Plain reading-order text of a read_page result, with uncertain spans marked ⟦decoder|ctc⟧."""
    out = []
    for r in page["regions"]:
        if r["checked"]:
            body = ("" if r["type"] == "paragraph" else "\n").join(mark(l["text"], l["uncertain"]) for l in r["lines"])
        else:
            body = r["text"]
        out.append(("## " if r["type"] == "heading" else "") + body)
    return "\n\n".join(out)
