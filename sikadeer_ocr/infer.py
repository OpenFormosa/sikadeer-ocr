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

    Returns dict(agreement in [0,1], uncertain=[dict(start, end, llm, ctc)]) with start/end indexing the
    whitespace-free, width-folded decoder text. A span whose CTC side is itself below min_conf gets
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
    return dict(text=a, ctc=b, agreement=1.0 - dist / max(1, len(a), len(b)), uncertain=spans)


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
def ctc_read(model, images, vertical, charset):
    """CTC reading of line images. Returns [(text, [conf])]."""
    itos = [""] + list(charset)
    dev, out = _dev(model), []
    for i in range(0, len(images), 32):
        b = D.collate([dict(image=D.fit(im), task="text", target="") for im in images[i:i + 32]])
        sizes = b["sizes"].to(dev)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            feats = model.encoder(b["images"].to(dev), sizes)
            logp, lens = model.ctc(feats, sizes, torch.tensor(vertical[i:i + 32]))
        out += ctc_decode(logp, lens, itos)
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
        r = cross_check(lt, ct, cf)
        r.update(stop=info["stop"], min_prob=min(info["probs"], default=1.0))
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
        X0, Y0 = int(max(0, x0 - mx) * W), int(max(0, y0 - my) * H)
        X1, Y1 = int(min(1, x1 + mx) * W), int(min(1, y1 + my) * H)
        if X1 - X0 < 8 or Y1 - Y0 < 8:
            continue
        crop = img[Y0:Y1, X0:X1]
        v, boxes = split_lines(crop)
        for b in boxes:
            if b[2] - b[0] < 6 or b[3] - b[1] < 6:
                continue
            crops.append(crop[b[1]:b[3], b[0]:b[2]]); vert.append(v); owner.append(len(regions) - 1)
            r["lines"].append(dict(bbox=T.norm_bbox([X0 + b[0], Y0 + b[1], X0 + b[2], Y0 + b[3]], W, H), vertical=v))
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
