#!/usr/bin/env python3
"""Character error rate of OCR output against the reference text.

    python eval/score.py --pred results.json --gt eval/data/gt
    python eval/score.py --pred outdir/ --gt eval/data/gt --mask-header --by-page

--pred: the JSON written by `scripts/ocr.py ... --out results.json` (keys are image paths), or a folder of
        <id>.txt files (<id>.<anything>.txt also works).
CER = Levenshtein(hyp, ref) / len(ref) after NFKC normalisation (full-width -> half-width) and removing all
whitespace. Uncertain spans marked ⟦decoder|ctc⟧ are scored on the decoder side. The total is weighted
by reference length; the median is over pages.
--mask-header: drop the law database logo header ("全國法規資料庫" / "Law(s) & Regulations Database of The
        Republic of China (Taiwan)") from the first lines of a zh_ prediction. It is printed in the page
        image but is not in the PDF text layer, so it otherwise counts as inserted text. (Reading the
        header-blanked images in data/pages_masked/ gives the same effect at the image level.)
"""
import argparse
import json
import os
import re
import statistics
import sys
import unicodedata

try:
    from rapidfuzz.distance import Levenshtein
    lev = Levenshtein.distance
except ImportError:                                   # plain DP fallback
    def lev(a, b):
        prev = list(range(len(b) + 1))
        for i, ca in enumerate(a, 1):
            cur = [i]
            for j, cb in enumerate(b, 1):
                cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
            prev = cur
        return prev[-1]

MARK = re.compile(r"⟦([^|⟧]*)\|[^⟧]*⟧")
HEADER = ["全國法規資料庫", "Laws&RegulationsDatabaseofTheRepublicofChina(Taiwan)",
          "Law&RegulationsDatabaseofTheRepublicofChina(Taiwan)"]


def norm(s):
    return re.sub(r"\s+", "", unicodedata.normalize("NFKC", s))


def drop_header(text):
    lines, out, seen = text.split("\n"), [], 0
    for ln in lines:
        t = norm(ln)
        if t and seen < 4:
            seen += 1
            if any(lev(t, h) <= 0.3 * len(h) for h in map(norm, HEADER)):
                continue
        out.append(ln)
    return "\n".join(out)


def load_pred(path):
    if os.path.isdir(path):
        out = {}
        for f in sorted(os.listdir(path)):
            if f.endswith(".txt"):
                out.setdefault(f.split(".")[0], open(os.path.join(path, f), encoding="utf-8").read())
        return out
    data = json.load(open(path, encoding="utf-8"))
    return {os.path.splitext(os.path.basename(k))[0]: (v.get("text", "") if isinstance(v, dict) else v)
            for k, v in data.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", required=True)
    ap.add_argument("--gt", default="eval/data/gt")
    ap.add_argument("--mask-header", action="store_true")
    ap.add_argument("--by-page", action="store_true", help="print the per-page table")
    a = ap.parse_args()
    pred = load_pred(a.pred)
    rows = []
    for f in sorted(os.listdir(a.gt)):
        pid = f[:-4]
        ref = norm(open(os.path.join(a.gt, f), encoding="utf-8").read())
        if pid not in pred:
            print(f"missing prediction: {pid}", file=sys.stderr)
            continue
        hyp = MARK.sub(r"\1", pred[pid])
        if a.mask_header and pid.startswith("zh_"):
            hyp = drop_header(hyp)
        e = lev(norm(hyp), ref)
        rows.append((pid, e, len(ref)))
    if not rows:
        sys.exit("no pages scored")
    if a.by_page:
        print(f"{'page':28s} {'edits':>6s} {'ref':>6s} {'CER':>8s}")
        for pid, e, n in rows:
            print(f"{pid:28s} {e:6d} {n:6d} {e / n:8.2%}")
        print()
    for name, sel in (("all", rows), ("zh_law", [r for r in rows if r[0].startswith("zh_")]),
                      ("en_nist", [r for r in rows if r[0].startswith("en_")])):
        if sel:
            e, n = sum(r[1] for r in sel), sum(r[2] for r in sel)
            med = statistics.median(r[1] / r[2] for r in sel)
            print(f"{name:8s} pages={len(sel):3d}  CER={e / n:.2%}  median={med:.2%}  edits={e}  ref_chars={n}")


if __name__ == "__main__":
    main()
