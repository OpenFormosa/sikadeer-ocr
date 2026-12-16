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
import re as _re
import unicodedata

import cv2
import numpy as np
import torch
from rapidfuzz.distance import Levenshtein

from . import preprocess as D
from . import tasks as T
from .model import ctc_decode

import os as _os
OFF = set(filter(None, _os.environ.get("SIKADEER_OFF", "").split(",")))   # ablations only
ON = set(filter(None, _os.environ.get("SIKADEER_ON", "").split(",")))     # experiments only


def upright(image):
    """-> (image with dark writing on a light ground, inverted?). Chalk on a blackboard or a white-on-dark sign
    is turned into dark ink on light paper, the only polarity the line finder and the CTC reader handle."""
    if "polarity" not in ON:                               # experiment only: measured worse on boards (eval/feedback)
        return image, False
    return D.normalize_polarity(image)

# What the decoder says for a crop with nothing to read; a line reading this is an empty line.
NO_TEXT = ("（沒有文字）", "(沒有文字)")

# Token limit = A * (number of 32x32 px cells) + B: generous for real text, tight enough to stop a runaway output.
BUDGET = {"text": (1.4, 32), "markdown": (1.5, 48), "json": (1.5, 128), "kv": (1.5, 128), "short": (0.0, 48), "cangjie": (0.0, 640)}
TOKENS_PER_CTC_CHAR = 2.5          # line crops: limit = 2.5 x CTC characters + 16 (observed max 2.2 tokens/char)
CHECKED_TYPES = ("heading", "paragraph", "line", "list", "key_value")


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
    # the CTC side as it was read (with its spaces), for prefer_ctc_latin
    ctc_shown = ctc_text.strip()
    cpos = [i for i, ch in enumerate(ctc_shown) for _ in _norm(ch)]
    if len(cpos) == len(b):
        diffs = [o for o in Levenshtein.opcodes(a, b) if o[0] != "equal"]
        for (_, i0, i1, j0, j1), sp in zip(diffs, spans):
            sp["ctc_raw"] = ctc_shown[cpos[j0]:cpos[j1 - 1] + 1] if j1 > j0 else ""
    return dict(text=shown, norm=a, ctc=b, agreement=1.0 - dist / max(1, len(a), len(b)), uncertain=spans)


def prefer_ctc_latin(r):
    """Where the two readers disagree on Latin letters or digits (an ASCII-only span) and CTC read something,
    `text` takes the CTC reading; the span stays flagged (⟦decoder|ctc⟧ in `marked`) with pick="ctc".
    On Latin text the decoder's language prior can swap a word for a likelier one ("capable" for "equitable");
    the CTC head reads what is drawn. On the public pages CTC was right in 72% of such spans, the decoder in
    25%; on Chinese spans it is the other way round (decoder 88%), so those keep the decoder."""
    if "latin" in OFF:
        return r
    text, shift = r["text"], 0
    for sp in sorted(r["uncertain"], key=lambda x: x["start"]):
        sp["start"] += shift; sp["end"] += shift
        raw = sp.get("ctc_raw")
        if raw and sp["ctc"] and (sp["llm"] + sp["ctc"]).isascii():
            text = text[:sp["start"]] + raw + text[sp["end"]:]
            shift += len(raw) - (sp["end"] - sp["start"])
            sp["end"] = sp["start"] + len(raw); sp["pick"] = "ctc"
    r["text"] = text
    return r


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


LINE_MAX_H = 96          # experiment (SIKADEER_ON=line_scale): line crops taller than this are shrunk to it


def _line_scale(images, vertical):
    out = []
    for im, v in zip(images, vertical):
        side = im.shape[1] if v else im.shape[0]           # the line's thickness
        if side > LINE_MAX_H:
            f = LINE_MAX_H / side
            im = cv2.resize(im, (max(8, round(im.shape[1] * f)), max(8, round(im.shape[0] * f))), interpolation=cv2.INTER_AREA)
        out.append(im)
    return out


def read_lines(model, images, vertical, charset):
    """Read single-line images with both heads and cross-check them."""
    if "line_scale" in ON:
        images = _line_scale(images, vertical)
    ctc = ctc_read(model, images, vertical, charset)
    llm = llm_read(model, images, "text", [len(t) for t, _ in ctc])
    out = []
    for (ct, cf), (lt, info) in zip(ctc, llm):
        if lt.strip() in NO_TEXT:
            lt = ""
        r = prefer_ctc_latin(cross_check(lt, ct, cf))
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


def find_leaders(img, min_run=8, max_cv=0.4):
    """Dot leaders (the '.......' between a table-of-contents entry and its page number): runs of >= min_run
    small solid dots on one row, regularly spaced, with no other ink between them.
    Returns (runs, mask): runs = [dict(x0, y0, x1, y1, n)], mask = the dots' pixels."""
    g = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    ink = (g < 160).astype(np.uint8)
    n, lab, st, cen = cv2.connectedComponentsWithStats(ink, 8)
    if n <= min_run:
        return [], None
    tall = st[1:, cv2.CC_STAT_HEIGHT][st[1:, cv2.CC_STAT_HEIGHT] >= max(8, img.shape[0] // 275)]
    ch = float(np.median(tall)) if len(tall) else 20.0             # text height
    lim = max(3.0, 0.4 * ch)
    dots = [k for k in range(1, n) if st[k, 2] <= lim and st[k, 3] <= lim
            and st[k, 2] <= 2.5 * st[k, 3] and st[k, 3] <= 2.5 * st[k, 2]
            and st[k, cv2.CC_STAT_AREA] >= 0.5 * st[k, 2] * st[k, 3]]

    def between(a, b):
        y0 = int(min(st[a, 1], st[b, 1])); y1 = int(max(st[a, 1] + st[a, 3], st[b, 1] + st[b, 3]))
        x0 = int(st[a, 0] + st[a, 2]); x1 = int(st[b, 0])
        return x1 > x0 and ink[y0:y1, x0:x1].any()
    rows = []
    for k in sorted(dots, key=lambda k: cen[k, 1]):
        if rows and abs(cen[k, 1] - rows[-1][0]) <= max(2.0, 0.6 * lim):
            r = rows[-1]; r[1].append(k); r[0] += (cen[k, 1] - r[0]) / len(r[1])
        else:
            rows.append([cen[k, 1], [k]])
    runs, ids = [], []
    for _, ks in rows:
        ks.sort(key=lambda k: st[k, 0])
        run = [ks[0]]
        for k in ks[1:] + [None]:
            gap = None if k is None else st[k, 0] - (st[run[-1], 0] + st[run[-1], 2])
            if k is not None and 0 < gap <= 1.2 * ch and not between(run[-1], k):
                run.append(k); continue
            if len(run) >= min_run:
                gaps = np.diff([st[j, 0] for j in run]).astype(float)
                sz = np.array([st[j, 3] for j in run], float)
                if gaps.std() <= max_cv * gaps.mean() and sz.std() <= 0.3 * sz.mean():
                    runs.append(dict(x0=int(st[run[0], 0]), x1=int(st[run[-1], 0] + st[run[-1], 2]),
                                     y0=int(min(st[j, 1] for j in run)), y1=int(max(st[j, 1] + st[j, 3] for j in run)),
                                     n=len(run)))
                    ids += run
            run = [k] if k is not None else []
    return runs, (np.isin(lab, ids) if ids else None)


def _ink_cols(crop):
    g = crop.min(axis=2) if crop.ndim == 3 else crop
    cols = np.flatnonzero((g < 160).any(axis=0))
    return (int(cols[0]), int(cols[-1]) + 1) if len(cols) else None


def _join_parts(parts, dots):
    """One line read in pieces around a dot leader: entry + '.' * dots + page number."""
    text, unc, stops, agr = "", [], [], []
    for side, p in parts:
        if side == "R":
            text += "." * dots
        off = len(text)
        unc += [dict(sp, start=sp["start"] + off, end=sp["end"] + off) for sp in p["uncertain"]]
        text += p["text"]; stops.append(p["stop"]); agr.append(p["agreement"])
        if side == "L" and len(parts) == 1:
            text += "." * dots
    out = dict(parts[0][1])
    out.update(text=text, uncertain=unc, agreement=min(agr), leader_dots=dots,
               stop="loop" if "loop" in stops else "cap" if "cap" in stops else "eos")
    return out


def read_page_lines(model, image, charset, pad=4, min_line_ratio=2.5):
    """Layout-free page reading: classical block and line detection on the ORIGINAL resolution, then every
    line is read by the decoder and the CTC head and cross-checked. No long decoder output, so no loops.

    Returns dict(blocks=[dict(bbox, lines=[...])], text=..., marked=...).
    """
    image, inverted = upright(image)
    H, W = image.shape[:2]
    original = image
    image = erase_rules(image)                             # table / form rules would split cells into columns
    # Dot leaders: the lines are found with each leader drawn as a solid bar (so an entry and its page number
    # stay one line), then read without the dots, entry and page number apart; the dots are counted, not read.
    runs, dots_mask = find_leaders(image) if "leaders" not in OFF else ([], None)
    seg = image
    if runs:
        image = image.copy(); image[dots_mask] = 255
        seg = image.copy()
        for r in runs:
            seg[r["y0"]:r["y1"], r["x0"]:r["x1"]] = 0
    blocks, crops, owner, vert, plan = [], [], [], [], []
    for X0, Y0, X1, Y1 in find_blocks(seg):
        X0, Y0, X1, Y1 = max(0, X0 - pad), max(0, Y0 - pad), min(W, X1 + pad), min(H, Y1 + pad)
        crop = image[Y0:Y1, X0:X1]
        v, boxes = split_lines(seg[Y0:Y1, X0:X1])
        blk = dict(bbox=T.norm_bbox([X0, Y0, X1, Y1], W, H), lines=[])
        for b in boxes:
            if b[2] - b[0] < 6 or b[3] - b[1] < 6:
                continue
            lx0, ly0, lx1, ly1 = X0 + b[0], Y0 + b[1], X0 + b[2], Y0 + b[3]
            lead = None if v else next((r for r in runs if ly0 <= (r["y0"] + r["y1"]) / 2 <= ly1
                                        and r["x0"] >= lx0 - 2 and r["x1"] <= lx1 + 2), None)
            pieces = []
            if lead:
                for side, a, z in (("L", lx0, lead["x0"]), ("R", lead["x1"], lx1)):
                    c = image[ly0:ly1, a:z] if z > a else None
                    cols = _ink_cols(c) if c is not None and c.size else None
                    if cols:
                        pieces.append((side, c[:, max(0, cols[0] - 4):cols[1] + 4]))
            else:
                pieces.append(("", crop[b[1]:b[3], b[0]:b[2]]))
            idx = []
            for side, c in pieces:
                idx.append((side, len(crops))); crops.append(c); vert.append(v); owner.append(len(blocks))
            plan.append((len(blocks), len(blk["lines"]), idx, lead["n"] if lead else 0))
            blk["lines"].append(dict(bbox=T.norm_bbox([lx0, ly0, lx1, ly1], W, H), vertical=v))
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
        res = read_lines(model, crops, vert, charset)
        for k, j, idx, ndots in plan:
            parts = [(side, res[i]) for side, i in idx]
            if not parts:                                  # a leader with nothing around it
                blocks[k]["lines"][j].update(text="." * ndots, uncertain=[], stop="eos", agreement=1.0)
            elif ndots:
                blocks[k]["lines"][j].update(_join_parts(parts, ndots))
            else:
                blocks[k]["lines"][j].update(parts[0][1])
    blocks = [b for b in blocks if b["lines"]]
    text = "\n\n".join("\n".join(l["text"] for l in b["lines"]) for b in blocks)
    marked = "\n\n".join("\n".join(mark(l["text"], l["uncertain"]) for l in b["lines"]) for b in blocks)
    return dict(blocks=blocks, text=text, marked=marked, inverted=inverted)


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


# --------------------------------------------------------------------------- #
# markdown, regions and form fields built on the checked line readings
# --------------------------------------------------------------------------- #
_HEAD = _re.compile(r"^(第[一二三四五六七八九十百零〇0-9]{1,4}[章節編篇條]|[一二三四五六七八九十]{1,3}、|[0-9]{1,2}(\.[0-9]{1,2}){0,2}\.?\s|[A-Z]\.\s|Appendix\b)")


def _flat_lines(p, H):
    out = []
    for b in p["blocks"]:
        for l in b["lines"]:
            if (l.get("text") or "").strip():
                x0, y0, x1, y1 = l["bbox"]
                out.append(dict(l, _h=(y1 - y0) / 999 * H, _y0=y0 / 999 * H, _y1=y1 / 999 * H))
    return out


def _join(a, b):
    if not a:
        return b
    if a.endswith("-") and b[:1].islower():
        return a[:-1] + b
    return a + (" " if a[-1:].isascii() and a[-1:].isalnum() and b[:1].isascii() and b[:1].isalnum() else "") + b


def page_paragraphs(p, H):
    """Group the checked lines into headings and paragraphs: a heading is a line clearly taller than the body
    text (title) or a short line starting with a section number (一、 / 1. / 第一章); a paragraph ends at a
    heading or at a vertical gap larger than the body line height."""
    lines = _flat_lines(p, H)
    if not lines:
        return []
    body = float(np.median([l["_h"] for l in lines]))
    paras, cur, prev = [], None, None
    for l in lines:
        t = l["text"].strip()
        tall = l["_h"] >= 1.3 * body
        numbered = len(t) <= 40 and bool(_HEAD.match(t)) and not t.endswith(("。", "，", ",", ";", "；"))
        if tall or numbered:
            paras.append(dict(type="heading", level=1 if tall else 2, lines=[l])); cur = None
        else:
            gap = l["_y0"] - prev["_y1"] if prev is not None else 0
            same_row = prev is not None and l["_y0"] < prev["_y1"] - 0.3 * body      # side by side (label | value)
            if cur is None or gap > 1.0 * body or l["_y0"] < prev["_y0"] or same_row:
                cur = dict(type="paragraph", lines=[]); paras.append(cur)
            cur["lines"].append(l)
        prev = l
    for q in paras:
        q["text"] = ""
        q["marked"] = ""
        for l in q["lines"]:
            q["text"] = _join(q["text"], l["text"].strip())
            q["marked"] = _join(q["marked"], mark(l["text"], l.get("uncertain") or []).strip())
        xs = [l["bbox"] for l in q["lines"]]
        q["bbox"] = [min(b[0] for b in xs), min(b[1] for b in xs), max(b[2] for b in xs), max(b[3] for b in xs)]
    return paras


def page_markdown(p, H):
    """Markdown from the checked lines. Pieces side by side on one row (a form's label and its value) are
    written on one line, "label：value"."""
    out, out_m, prev = [], [], None
    for q in page_paragraphs(p, H):
        b = q["bbox"]
        if prev is not None and q["type"] == "paragraph" and prev["type"] == "paragraph" and \
                min(b[3], prev["bbox"][3]) - max(b[1], prev["bbox"][1]) > 0.5 * min(b[3] - b[1], prev["bbox"][3] - prev["bbox"][1]):
            sep = "：" if len(prev["text"]) <= 8 and not prev["text"].endswith(("：", ":")) else " "
            out[-1] += sep + q["text"]; out_m[-1] += sep + q["marked"]
            prev = dict(q, bbox=[min(b[0], prev["bbox"][0]), min(b[1], prev["bbox"][1]), max(b[2], prev["bbox"][2]), max(b[3], prev["bbox"][3])])
            continue
        h = "#" * q.get("level", 0) + " " if q["type"] == "heading" else ""
        out.append(h + q["text"]); out_m.append(h + q["marked"]); prev = q
    return "\n\n".join(out), "\n\n".join(out_m)


def page_regions(p, H):
    """Regions in the json task's schema, from the checked lines (bbox 0..999; source is not judged here)."""
    regs = [dict(type=q["type"], source="unknown", bbox=[int(v) for v in q["bbox"]], text=q["text"])
            for q in page_paragraphs(p, H)]
    for r in regs:
        x0, y0, x1, y1 = r["bbox"]
        r["bbox"] = [min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)]
    return T.dump({"schema_version": T.SCHEMA_VERSION, "regions": regs})


NAME_KEY = _re.compile(r"(姓名|名字|簽名|負責人|聯絡人|申請人|代理人|監護人|收件人|寄件人|Name\b|name\b)")


def check_value(value, lines):
    """Check one form value against the page read line by line, by BOTH readers.

    The decoder's reading of a line shares the decoder's language prior with the field reading, so a value it
    "confirms" is only checked against itself: a rare character in a name ("睛") becomes the common one ("晴")
    in both. The CTC head has no language prior. -> dict(status, ctc=None|the CTC reading at that place):
    confirmed (both readers agree), differs (the decoder's line holds the value, CTC reads something else
    there), near (a line is almost the value; not flagged, as before), flagged (no line holds the value), empty."""
    v = _norm(value)
    if not v:
        return dict(status="empty", ctc=None)
    dec = [(_norm(l.get("text") or ""), _norm(l.get("ctc") or "")) for l in lines]
    hit = [(d, c, d.index(v)) for d, c in dec if v in d]
    if not hit:                                            # as before: a line that is almost the value
        near = any(d and Levenshtein.distance(v, d) <= len(v) // 6 for d, _ in dec)
        return dict(status="near" if near else "flagged", ctc=None)
    for d, c, i0 in hit:
        if v in c:
            return dict(status="confirmed", ctc=v)
    d, c, i0 = hit[0]
    if not c:
        return dict(status="confirmed_decoder_only", ctc=None)
    return dict(status="differs", ctc=_aligned(d, c, i0, i0 + len(v)))


def _aligned(a, b, i0, i1):
    """The part of b that the edit alignment of a -> b maps a[i0:i1] onto."""
    js = []
    for tag, a0, a1, b0, b1 in Levenshtein.opcodes(a, b):
        lo, hi = max(a0, i0), min(a1, i1)
        if lo >= hi and not (tag == "insert" and i0 < a0 < i1):
            continue
        if tag in ("equal", "replace") and a1 - a0 == b1 - b0:
            js += [b0 + lo - a0, b0 + hi - a0]
        else:
            js += [b0, b1]
    return b[min(js):max(js)] if js else ""


def read_kv_checked(model, image, charset):
    """Form fields: the model's field structure, every value checked against the page read line by line by both
    readers (check_value). A value no line holds is flagged ⟦value|?⟧; a value the CTC head reads differently
    is marked ⟦value|ctc⟧ in `marked`. In a name field (NAME_KEY) a same-length CJK substitution is where the
    decoder's prior is most likely wrong (names choose rare characters on purpose); with SIKADEER_ON=name_ctc
    the CTC reading is used there (experiment; the span stays marked). source is set to "unknown": the model's
    handwritten/printed label was wrong on the demo form and no simple rule was checked to be reliable."""
    raw, info = llm_read(model, [image], "kv")[0]
    obj, status = T.parse_structured("kv", raw)
    if obj is None:
        return dict(text=raw, stop=info["stop"], status=status, checks=[])
    p = read_page_lines(model, image, charset)
    lines = [l for b in p["blocks"] for l in b["lines"]]
    checks, marked_fields = [], []
    for f in obj["fields"]:
        c = check_value(f["value"], lines)
        if "kv_ctc" not in ON and c["status"] in ("differs", "confirmed_decoder_only", "near"):
            c = dict(status="confirmed", ctc=c["ctc"])    # released behaviour: the decoder's line reading confirms
        st, alt, shown = c["status"], c["ctc"], f["value"]
        if st == "differs" and "name_ctc" in ON and NAME_KEY.search(f["key"]):
            v = _norm(f["value"])
            if len(alt) == len(v) and all("\u3400" <= ch <= "\u9fff" for a, b in zip(v, alt) if a != b for ch in a + b):
                f["value"], st = alt, "differs_picked_ctc"
        checks.append(dict(key=f["key"], value=f["value"], model_source=f["source"], status=st, ctc=alt))
        f["source"] = "unknown"
        if st == "flagged":
            shown = f"⟦{f['value']}|?⟧"
        elif st.startswith("differs"):
            shown = f"⟦{shown}|{alt}⟧"
        else:
            shown = f["value"]
        marked_fields.append(dict(f, value=shown))
    marked = dict(obj, fields=marked_fields)
    return dict(text=T.dump(obj), marked=T.dump(marked), stop=info["stop"], status=status, checks=checks)


_FIELD_Q = _re.compile(r"(欄|寫了|填了|填寫|是什麼|是多少|多少|哪)")


def ask_field(model, image, charset, question):
    """A question about a form field ("備註欄寫了什麼？") is answered from the checked form fields; None if
    the question names no field."""
    if not _FIELD_Q.search(question):
        return None
    kv = read_kv_checked(model, image, charset)
    obj, _ = T.parse_structured("kv", kv["text"])
    if obj is None:
        return None
    hits = [f for f in obj["fields"] if len(f["key"]) >= 2 and f["key"] in question]
    if not hits:
        return None
    f = max(hits, key=lambda f: len(f["key"]))
    c = next(c for c in kv["checks"] if c["key"] == f["key"])
    return dict(text=f["value"] or "（空白）", stop="eos", field=f["key"], check=c["status"])


def is_document(image):
    """Paper-like: mostly near-white, low-saturation pixels (a scanned or photographed form or page, not a
    shop sign or street photo)."""
    small = cv2.resize(image, (256, max(1, int(256 * image.shape[0] / image.shape[1]))), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(small, cv2.COLOR_RGB2HSV)
    light = (hsv[..., 2] >= 190) & (hsv[..., 1] <= 40)
    return float(light.mean()) >= 0.6


def text_with_line_check(model, image, charset, min_missing=0.15, min_chars=3):
    """Default text task. The whole-image reading is kept, except
    - on a small paper-like image (form, note) where the line-by-line CTC readings hold a clear share of
      characters the whole reading left out (handwritten values on a printed form), and
    - (experiment, SIKADEER_ON=polarity) on light writing on a dark ground, at any size, the line-by-line
      reading of the board turned dark-on-light. Measured 12/16 on 146 synthetic boards it is WORSE than the
      whole reading (eval/feedback/RESULTS.md), so it is off by default.
    In both cases the checked line-by-line reading is returned."""
    up, inverted = upright(image)
    seen_by_decoder = up if inverted and "decoder_inverted" in ON else image
    (text, info), = llm_read(model, [seen_by_decoder], "text")
    out = dict(text=text, stop=info["stop"])
    if "textcheck" in OFF:
        return out
    if not inverted and (max(image.shape[:2]) > D.MAX_SIDE or not is_document(image)):
        return out
    p = read_page_lines(model, image, charset)
    if p.get("fallback"):
        return out
    stops = [l.get("stop", "eos") for b in p["blocks"] for l in b["lines"]]
    lines = dict(text=p["text"], marked=p["marked"], stop="loop" if "loop" in stops else "cap" if "cap" in stops else "eos",
                 blocks=p["blocks"])
    if inverted:
        return dict(lines, routed="lines-inverted", whole_text=text)
    from collections import Counter
    have = Counter(_norm(text))
    seen = Counter("".join(_norm(l.get("ctc") or "") for b in p["blocks"] for l in b["lines"]))
    missing = sum((seen - have).values())
    if missing >= min_chars and missing >= min_missing * max(1, sum(seen.values())):
        return dict(lines, routed="lines", missing_chars=missing)
    if "samemark" in ON and _norm(text) == _norm(p["text"]) and p["marked"] != p["text"]:
        # Same text both ways: keep it, but show where the CTC reader saw something else (a rare character the
        # decoder swapped for a common one, 睛 -> 晴, is only visible here).
        out.update(marked=p["marked"], blocks=p["blocks"])
    return out
