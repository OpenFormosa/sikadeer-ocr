#!/usr/bin/env python3
"""Character error rate of SikaDeer-OCR on your own labelled images (same JSONL format as finetune.py).

    python scripts/evaluate.py --data my_test.jsonl --image-root my_images/ [--model runs/my_forms/best] [--out preds.jsonl]

CER = edit distance / reference length, after width folding (NFKC) and removing whitespace.
Rows with "line": true are also read by the CTC head; the report then adds how often the two readers disagree
and what share of the decoder's wrong lines that flag catches.
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import cv2  # noqa: E402

from sikadeer_ocr import infer as I  # noqa: E402
from sikadeer_ocr import load  # noqa: E402
from sikadeer_ocr import metrics as M  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True); ap.add_argument("--image-root", default=".")
    ap.add_argument("--model", default="OpenFormosa/sikadeer-ocr"); ap.add_argument("--out"); ap.add_argument("--device")
    a = ap.parse_args()
    model, charset = load(a.model, device=a.device)
    rows = [json.loads(l) for l in open(a.data, encoding="utf-8") if l.strip()]
    pairs, lines = [], []
    for r in rows:
        img = cv2.cvtColor(cv2.imread(os.path.join(a.image_root, r["image"])), cv2.COLOR_BGR2RGB)
        if r.get("prompt"):
            hyp, _ = I.ask(model, img, r["prompt"])
        elif r.get("line"):
            x = I.read_lines(model, [img], [bool(r.get("vertical"))], charset)[0]
            hyp = x["text"]; lines.append((hyp, x["ctc"], r["target"]))
        else:
            (hyp, _), = I.llm_read(model, [img], r.get("task", "text"))
        r["prediction"] = hyp
        pairs.append((hyp, r["target"]))
    rep = dict(n=len(rows), cer=round(M.cer(pairs), 4))
    if lines:
        rep["cross_check"] = M.xcheck_scores(*zip(*lines))
    print(json.dumps(rep, ensure_ascii=False, indent=1))
    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
