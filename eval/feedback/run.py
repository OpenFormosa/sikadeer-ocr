"""Score SikaDeer-OCR on the feedback images, before and after the fixes, in one process.

    python eval/feedback/run.py --model OpenFormosa/sikadeer-ocr --images DIR [--extra frame1.jpg=答案 ...] --out res.jsonl
Variants (module switches, no reload):
  before      released behaviour (also this branch's default)
  after       SIKADEER_ON=polarity,samemark: boards turned dark-on-light and read line by line, CTC marks shown
  after+dec   ... and the decoder also sees the inverted image
  after+scale ... and line crops taller than 96 px are shrunk
Result 12/16 (146 synthetic images): "after" is WORSE on medium and large boards (green large exact 13/16 -> 7/16:
line reading drops 十 as 一 and reads dust crops as text), so these stay experiments, off by default.
CER is on characters with whitespace and punctuation removed. For the names sheet we also report whether 睛 is
read, or flagged as ⟦晴|睛⟧.
"""
import argparse
import json
import os
import re
import sys
import time
import unicodedata

import cv2

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from rapidfuzz.distance import Levenshtein  # noqa: E402

from sikadeer_ocr import infer as I, load, read  # noqa: E402

VARIANTS = {"before": (set(), set()), "after": (set(), {"polarity", "samemark"}),
            "after+dec": (set(), {"polarity", "samemark", "decoder_inverted"}),
            "after+scale": (set(), {"polarity", "samemark", "line_scale"})}


def clean(s):
    s = re.sub(r"⟦([^|⟧]*)\|[^⟧]*⟧", r"\1", s)
    return "".join(ch for ch in unicodedata.normalize("NFKC", s) if ch.isalnum())


def cer(hyp, ref):
    h, r = clean(hyp), clean(ref)
    return Levenshtein.distance(h, r) / max(1, len(r))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="OpenFormosa/sikadeer-ocr")
    ap.add_argument("--images", required=True)
    ap.add_argument("--extra", nargs="*", default=[], help="path=answer (\\n for a new line)")
    ap.add_argument("--variants", default=",".join(VARIANTS))
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rows = [json.loads(l) for l in open(os.path.join(a.images, "answers.jsonl"), encoding="utf-8")]
    for r in rows:
        r["path"] = os.path.join(a.images, r["file"])
    for e in a.extra:
        p, t = e.split("=", 1)
        rows.append(dict(path=p, file=os.path.basename(p), text=t.replace("\\n", "\n"), kind="user", ground="?", size="?"))
    model, charset = load(a.model)
    with open(a.out, "w", encoding="utf-8") as f:
        for v in a.variants.split(","):
            off, on = VARIANTS[v]
            I.OFF.clear(); I.OFF.update(off); I.ON.clear(); I.ON.update(on)
            for r in rows:
                img = cv2.cvtColor(cv2.imread(r["path"]), cv2.COLOR_BGR2RGB)
                t = time.time()
                out = read(model, charset, img, task="text")
                text, marked = out["text"], out.get("marked") or out["text"]
                row = dict(variant=v, file=r["file"], kind=r["kind"], ground=r["ground"], size=r["size"],
                           cer=round(cer(text, r["text"]), 4), text=text, marked=marked, routed=out.get("routed"),
                           seconds=round(time.time() - t, 2))
                if "睛" in r["text"]:
                    row["jing_read"] = "睛" in text
                    row["jing_flagged"] = bool(re.search(r"⟦[^⟧]*\|[^⟧]*睛[^⟧]*⟧", marked))
                f.write(json.dumps(row, ensure_ascii=False) + "\n"); f.flush()
                print(v, r["file"], row["cer"], text.replace("\n", "/")[:40], flush=True)
    summarize(a.out)


def summarize(path):
    rows = [json.loads(l) for l in open(path, encoding="utf-8")]
    groups = {}
    for r in rows:
        key = (r["variant"], r["kind"], r["ground"], r["size"])
        groups.setdefault(key, []).append(r)
    print("variant      kind   ground size  n  meanCER  exact")
    for k in sorted(groups):
        g = groups[k]
        print(f"{k[0]:11s}  {k[1]:6s} {k[2]:6s} {k[3]:4s} {len(g):2d}  {sum(x['cer'] for x in g) / len(g):.3f}   "
              f"{sum(x['cer'] == 0 for x in g)}/{len(g)}")
    for r in rows:
        if "jing_read" in r:
            print(r["variant"], r["file"], "睛 read:", r["jing_read"], "flagged:", r["jing_flagged"])


if __name__ == "__main__":
    if sys.argv[1:2] == ["--summary"]:
        summarize(sys.argv[2])
    else:
        main()
