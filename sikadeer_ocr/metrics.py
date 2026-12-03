"""Evaluation metrics."""
from __future__ import annotations

import unicodedata

from rapidfuzz.distance import Levenshtein

from . import tasks as T


def norm_text(s, keep_newlines=False):
    """Width-fold (NFKC) and drop whitespace, so layout whitespace is not counted as error."""
    s = unicodedata.normalize("NFKC", s)
    if keep_newlines:
        return "\n".join("".join(l.split()) for l in s.split("\n") if l.strip())
    return "".join(s.split())


def cer(pairs):
    """pairs: iterable of (hyp, ref). Micro-averaged character error rate."""
    err = n = 0
    for hyp, ref in pairs:
        h, r = norm_text(hyp), norm_text(ref)
        err += Levenshtein.distance(h, r); n += len(r)
    return err / max(1, n)


def typo_scores(hyps, refs, typos):
    """For lines with known wrong characters written into fluent text (ref contains the wrong character):
    kept = transcribed as written, fixed = replaced by the character the sentence "should" have.
    `fixed` is the direct measure of a model reading with its language prior instead of its eyes."""
    kept = fixed = n = 0
    for hyp, ref, t in zip(hyps, refs, typos):
        at = {}
        for tag, i0, i1, j0, j1 in Levenshtein.opcodes(ref, hyp):
            if tag in ("equal", "replace"):
                for k in range(min(i1 - i0, j1 - j0)):
                    at[i0 + k] = hyp[j0 + k]
        for pos, orig in zip(t["pos"], t["orig"]):
            n += 1; kept += at.get(pos) == ref[pos]; fixed += at.get(pos) == orig
    return dict(n=n, kept=kept / max(1, n), fixed=fixed / max(1, n))


def xcheck_scores(llm, ctc, refs):
    """Line-level value of the CTC cross-check: how often a line is flagged (the two readings differ),
    and what share of the decoder's wrong lines the flag catches."""
    flag = err = both = 0
    for a, c, r in zip(llm, ctc, refs):
        f, e = norm_text(a) != norm_text(c), norm_text(a) != norm_text(r)
        flag += f; err += e; both += f and e
    n = max(1, len(refs))
    return dict(flag_rate=flag / n, llm_line_err=err / n, err_caught=both / max(1, err))


def structured_scores(task, hyps, refs):
    """JSON validity and content scores for 'json' / 'kv' outputs."""
    import json
    out = dict(n=len(hyps), valid=0, repaired=0, invalid=0)
    pairs, f_tp, f_hyp, f_ref, iou_sum, iou_n = [], 0, 0, 0, 0.0, 0
    key = "regions" if task == "json" else "fields"
    for hyp, ref in zip(hyps, refs):
        obj, status = T.parse_structured(task, hyp)
        out[status] += 1
        ref_items = json.loads(ref)[key]
        items = obj[key] if obj else []
        if task == "json":
            pairs.append(("\n".join(i["text"] for i in items), "\n".join(i["text"] for i in ref_items)))
            for a, b in zip(items, ref_items):
                iou_sum += _iou(a["bbox"], b["bbox"]); iou_n += 1
        else:
            ref_kv = {(i["key"], norm_text(i["value"])) for i in ref_items}
            hyp_kv = {(i["key"], norm_text(i["value"])) for i in items}
            f_tp += len(ref_kv & hyp_kv); f_hyp += len(hyp_kv); f_ref += len(ref_kv)
            pairs.append(("\n".join(i["value"] for i in items), "\n".join(i["value"] for i in ref_items)))
    out["cer"] = cer(pairs)
    if task == "kv":
        p, r = f_tp / max(1, f_hyp), f_tp / max(1, f_ref)
        out["field_f1"] = 2 * p * r / max(1e-9, p + r)
    else:
        out["mean_iou_aligned"] = iou_sum / max(1, iou_n)
    return out


def _json(text):
    import json
    try:
        return json.loads(text)
    except Exception:
        return None


def _box(text):
    import re
    m = re.findall(r"-?\d+", text)
    return [int(v) for v in m[:4]] if len(m) >= 4 else None


def instruct_scores(metric, hyps, refs, alts=None):
    """Scores for instruction-guided tasks.
    cer: character error rate.  exact: exact match after width folding.  iou: box overlap (and share >= 0.5).
    kvmap: JSON object {key: value}; F1 over (key, value) pairs.  lines: JSON list of {bbox, text}; text CER + box IoU.
    follows: of the samples that have a contrasting target (`alt`), how often the output is closer to the
    asked target than to the contrasting one -- ~0.5 means the instruction is being ignored."""
    out = dict(n=len(hyps))
    if metric == "cer":
        out["cer"] = cer(zip(hyps, refs))
    elif metric == "exact":
        out["acc"] = sum(norm_text(h) == norm_text(r) for h, r in zip(hyps, refs)) / max(1, len(hyps))
    elif metric == "iou":
        ious = []
        for h, r in zip(hyps, refs):
            a, b = _box(h), _box(r)
            ious.append(_iou(a, b) if a and len(a) == 4 else 0.0)
        out["iou"] = sum(ious) / max(1, len(ious)); out["iou50"] = sum(v >= 0.5 for v in ious) / max(1, len(ious))
    elif metric == "kvmap":
        tp = nh = nr = valid = 0
        for h, r in zip(hyps, refs):
            a, b = _json(h), _json(r)
            ok = isinstance(a, dict) and all(isinstance(v, str) for v in a.values())
            valid += ok
            A = {(k, norm_text(v)) for k, v in a.items()} if ok else set()
            B = {(k, norm_text(v)) for k, v in b.items()}
            tp += len(A & B); nh += len(A); nr += len(B)
        p, r_ = tp / max(1, nh), tp / max(1, nr)
        out["valid"] = valid / max(1, len(hyps)); out["f1"] = 2 * p * r_ / max(1e-9, p + r_)
    elif metric == "lines":
        pairs, ious, valid = [], [], 0
        for h, r in zip(hyps, refs):
            a, b = _json(h), _json(r)
            ok = isinstance(a, list) and all(isinstance(i, dict) and isinstance(i.get("text"), str) and
                                             isinstance(i.get("bbox"), list) and len(i["bbox"]) == 4 for i in a)
            valid += ok
            a = a if ok else []
            pairs.append(("\n".join(i["text"] for i in a), "\n".join(i["text"] for i in b)))
            for x, y in zip(a, b):
                try:
                    ious.append(_iou([int(v) for v in x["bbox"]], y["bbox"]))
                except Exception:
                    ious.append(0.0)
            ious += [0.0] * max(0, len(b) - len(a))
        out["valid"] = valid / max(1, len(hyps)); out["cer"] = cer(pairs); out["iou"] = sum(ious) / max(1, len(ious))
    if alts is not None:
        n = f = 0
        for h, r, a in zip(hyps, refs, alts):
            if a is None:
                continue
            hh, rr, aa = norm_text(h), norm_text(r), norm_text(a)
            n += 1; f += Levenshtein.distance(hh, rr) < Levenshtein.distance(hh, aa)
        if n:
            out["follows"] = f / n; out["n_alt"] = n
    return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in out.items()}


def _iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0
