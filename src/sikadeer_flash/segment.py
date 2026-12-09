"""Classical page layout for SikaDeer-Flash-OCR: no model is involved.

Copied from SikaDeer-OCR (sikadeer_ocr/infer.py and preprocess.py) so both versions cut a page the same way:
    erase_rules   white out table borders and form lines
    find_leaders  dot leaders in tables of contents ("Chapter 1 ........ 3")
    find_blocks   text blocks in reading order
    split_lines   one block -> lines (horizontal or vertical)
    fit / pad32   the resize and padding rule of the encoder
The browser version (web/segment.js) is a line-by-line port of this file.
"""
from __future__ import annotations

import cv2
import numpy as np

MAX_SIDE = 1280


def pad32(img):
    """Pad an RGB uint8 image on the right/bottom with white to multiples of 32. Returns (img, (h, w))."""
    h, w = img.shape[:2]
    H, W = (h + 31) // 32 * 32, (w + 31) // 32 * 32
    if (H, W) != (h, w):
        out = np.full((H, W, 3), 255, np.uint8)
        out[:h, :w] = img
        img = out
    return img, (h, w)


def fit(img, max_side=MAX_SIDE, min_side=48):
    """Resize rule used everywhere: bound the long side, lift tiny crops."""
    h, w = img.shape[:2]
    f = 1.0
    if max(h, w) > max_side:
        f = max_side / max(h, w)
    elif min(h, w) < min_side:
        f = min(min_side / min(h, w), max_side / max(h, w))
    if f != 1.0:
        img = cv2.resize(img, (max(8, round(w * f)), max(8, round(h * f))),
                         interpolation=cv2.INTER_AREA if f < 1 else cv2.INTER_CUBIC)
    return img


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


def layout(image, pad=4):
    """Page -> blocks of lines, each line as one or more crops to read. Same cuts as SikaDeer-OCR's read_page_lines.

    Returns (blocks, crops): blocks = [dict(bbox, lines=[dict(bbox, vertical, pieces=[(side, crop index)], dots)])],
    bbox in pixels [x0, y0, x1, y1]; crops = [(RGB uint8 array, vertical)]. A line with a dot leader is cut in two
    pieces around it (side "L" and "R"); the dots are counted, not read.
    """
    H, W = image.shape[:2]
    image = erase_rules(image)                             # table / form rules would split cells into columns
    runs, dots_mask = find_leaders(image)
    seg = image
    if runs:
        image = image.copy(); image[dots_mask] = 255
        seg = image.copy()
        for r in runs:
            seg[r["y0"]:r["y1"], r["x0"]:r["x1"]] = 0
    blocks, crops = [], []
    for X0, Y0, X1, Y1 in find_blocks(seg):
        X0, Y0, X1, Y1 = max(0, X0 - pad), max(0, Y0 - pad), min(W, X1 + pad), min(H, Y1 + pad)
        crop = image[Y0:Y1, X0:X1]
        v, boxes = split_lines(seg[Y0:Y1, X0:X1])
        blk = dict(bbox=[X0, Y0, X1, Y1], lines=[])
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
                        pieces.append((side, len(crops))); crops.append((c[:, max(0, cols[0] - 4):cols[1] + 4], v))
            else:
                pieces.append(("", len(crops))); crops.append((crop[b[1]:b[3], b[0]:b[2]], v))
            blk["lines"].append(dict(bbox=[lx0, ly0, lx1, ly1], vertical=v, pieces=pieces, dots=lead["n"] if lead else 0))
        if blk["lines"]:
            blocks.append(blk)
    return blocks, crops


def join_line(line, texts):
    """Text of one line from the readings of its pieces (texts[crop index]), dots put back between them."""
    if not line["pieces"]:
        return "." * line["dots"]
    out = ""
    for side, k in line["pieces"]:
        if side == "R":
            out += "." * line["dots"]
        out += texts[k]
        if side == "L" and len(line["pieces"]) == 1:
            out += "." * line["dots"]
    return out


def join_blocks(blocks):
    """Page text from blocks whose lines have "text": lines joined by newlines, blocks by a blank line, except that
    * a block sitting on the same row as the previous block's last line (an article number and its sentence, a form
      label and its value) continues that line after a space;
    * a block starting less than 0.8 line heights below the previous one (the line finder often makes every line of
      a page its own block) starts on the next line, without a blank line.
    Only whitespace differs from plain joining, so the error rate is unchanged."""
    out = ""
    for k, b in enumerate(blocks):
        lines = [l["text"] for l in b["lines"]]
        if k:
            p, q = blocks[k - 1]["lines"][-1]["bbox"], b["lines"][0]["bbox"]
            overlap = min(p[3], q[3]) - max(p[1], q[1])
            same_row = not b["lines"][0].get("vertical") and q[0] >= p[2] - 2 and overlap > 0.5 * min(p[3] - p[1], q[3] - q[1])
            h = min(p[3] - p[1], q[3] - q[1])
            out += " " if same_row else "\n" if not b["lines"][0].get("vertical") and 0 <= q[1] - p[3] < 0.8 * h else "\n\n"
        out += "\n".join(lines)
    return out
