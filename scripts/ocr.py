#!/usr/bin/env python3
"""Read text from images with SikaDeer-OCR.

    python scripts/ocr.py photo.jpg                          # all text, line by line
    python scripts/ocr.py page.png --task markdown           # whole document as Markdown
    python scripts/ocr.py form.jpg --task kv                 # form fields as JSON
    python scripts/ocr.py page.png --task json               # text blocks with boxes as JSON
    python scripts/ocr.py page.png --page                    # whole page, line by line at full resolution, every line checked
    python scripts/ocr.py line.jpg --line                    # one text line, checked by a second reader
    python scripts/ocr.py form.jpg --ask "電話欄寫了什麼？"   # any instruction about the image
    python scripts/ocr.py a.jpg b.jpg --out results.json     # several images, save results

--model takes a Hugging Face repo id (default OpenFormosa/sikadeer-ocr) or a local release folder.
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import cv2  # noqa: E402

from sikadeer_ocr import load, read  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("images", nargs="+")
    ap.add_argument("--model", default="OpenFormosa/sikadeer-ocr")
    ap.add_argument("--task", default="text", choices=["text", "markdown", "json", "kv"])
    ap.add_argument("--line", action="store_true", help="the image is a single text line (adds a second-reader check)")
    ap.add_argument("--page", action="store_true", help="whole page: blocks and lines found at full resolution, every line checked")
    ap.add_argument("--page-layout", action="store_true", help="(experimental) decoder layout pass first, then lines")
    ap.add_argument("--ask", help="a free-form instruction instead of --task")
    ap.add_argument("--device", help="cuda / mps / cpu (default: cuda if available)")
    ap.add_argument("--out", help="save all results to this JSON file")
    a = ap.parse_args()
    t0 = time.time()
    model, charset = load(a.model, device=a.device)
    print(f"[model loaded on {next(model.parameters()).device} in {time.time() - t0:.0f}s]", file=sys.stderr)
    results = {}
    for path in a.images:
        img = cv2.imread(path, cv2.IMREAD_COLOR)
        if img is None:
            print(f"== {path}: cannot open", file=sys.stderr)
            continue
        t1 = time.time()
        r = read(model, charset, cv2.cvtColor(img, cv2.COLOR_BGR2RGB), a.task, a.line, a.ask, "layout" if a.page_layout else a.page)
        results[path] = r
        note = "" if r["stop"] == "eos" else f" (stopped: {r['stop']})"
        print(f"== {path} [{time.time() - t1:.1f}s]{note}")
        print(r.get("marked") or r["text"])
    if a.out:
        json.dump(results, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
