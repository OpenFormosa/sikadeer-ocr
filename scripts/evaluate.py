#!/usr/bin/env python3
"""Read page images with SikaDeer-Flash-OCR and write results that eval/score.py can score.

    python scripts/evaluate.py eval/data/pages/*.png --model OpenFormosa/sikadeer-flash-ocr --out eval/flash.json
    python scripts/evaluate.py eval/data/pages/*.png --onnx web/flash.int8.onnx --charset web/charset.json --out eval/flash.int8.json
    python eval/score.py --pred eval/flash.json --gt eval/data/gt --mask-header --by-page

--onnx runs the exported graph with onnxruntime (CPU) instead of PyTorch: the same numbers the web page gets.
Also reports the time per page and per line.
"""
import argparse, json, sys, time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from sikadeer_flash import segment as S  # noqa: E402
from sikadeer_flash.model import ctc_decode, to_batch  # noqa: E402


class OnnxReader:
    def __init__(self, path, charset, threads):
        import onnxruntime as ort
        o = ort.SessionOptions(); o.intra_op_num_threads = threads
        self.s = ort.InferenceSession(path, o, providers=["CPUExecutionProvider"])
        self.itos = [""] + json.load(open(charset, encoding="utf-8"))

    def read_lines(self, images, vertical):
        import torch
        out = []
        for im, v in zip(images, vertical):
            x, sz = to_batch([S.fit(im)])
            lh, lv = self.s.run(None, {"image": x.numpy(), "size": sz[0].numpy()})
            lp = (lv if v else lh)[0]
            n = 2 * ((int(sz[0][0 if v else 1]) + 15) // 16)
            out += ctc_decode(torch.from_numpy(lp[:n])[:, None], torch.tensor([n]), self.itos)
        return out

    def read(self, image):
        from sikadeer_flash.model import SikaDeerFlash
        return SikaDeerFlash.read(self, image)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("images", nargs="+"); ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="OpenFormosa/sikadeer-flash-ocr"); ap.add_argument("--dtype", default="float32")
    ap.add_argument("--device"); ap.add_argument("--onnx"); ap.add_argument("--charset"); ap.add_argument("--threads", type=int, default=1)
    a = ap.parse_args()
    if a.onnx:
        reader = OnnxReader(a.onnx, a.charset or str(Path(a.onnx).with_name("charset.json")), a.threads)
    else:
        from sikadeer_flash import SikaDeerFlash
        import torch
        torch.set_num_threads(a.threads)
        reader = SikaDeerFlash.from_pretrained(a.model, device=a.device, dtype=a.dtype)
    results, secs, lines = {}, [], 0
    for p in a.images:
        img = cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB)
        t = time.perf_counter(); r = reader.read(img); secs.append(time.perf_counter() - t)
        n = sum(len(b["lines"]) for b in r["blocks"]); lines += n
        results[p] = dict(text=r["text"], lines=n, seconds=round(secs[-1], 3))
        print(f"{Path(p).name}: {n} lines, {secs[-1]:.2f} s", flush=True)
    Path(a.out).write_text(json.dumps(results, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"{len(secs)} pages, {lines} lines: {np.mean(secs):.2f} s per page, {1000 * sum(secs) / max(1, lines):.0f} ms per line")


if __name__ == "__main__":
    main()
