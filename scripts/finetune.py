#!/usr/bin/env python3
"""Fine-tune SikaDeer-OCR on your own images.

    python scripts/finetune.py --train my_train.jsonl --valid my_valid.jsonl --image-root my_images/ --out runs/my_forms

One JSON object per line:
    {"image": "forms/0001.jpg", "task": "text", "target": "王小明"}
    {"image": "forms/0002.jpg", "task": "kv", "target": "{\"schema_version\":\"twocr_v1\",\"fields\":[...]}"}
    {"image": "forms/0003.jpg", "prompt": "只讀電話欄", "target": "0912-345-678"}
    {"image": "lines/0004.jpg", "task": "text", "target": "0912-345-678", "line": true}

task is one of text / markdown / json / kv; prompt is any instruction (used instead of task).
"line": true marks a single-line crop; its target also trains the CTC reader (characters outside charset.json are skipped).

Defaults are chosen for a small, specific set (hundreds to a few thousand images):
  * the vision encoder is frozen (--train-encoder to unfreeze); it already reads strokes, and a small set overfits it fast;
  * projector, CTC head and decoder are trained with AdamW, cosine schedule, BF16 autocast on GPU;
  * the best checkpoint by validation CER is written as a release folder (same layout as the download), so
    scripts/ocr.py --model runs/my_forms/best works directly.
"""
import argparse
import json
import math
import os
import random
import shutil
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import cv2  # noqa: E402
import torch  # noqa: E402
from safetensors.torch import save_model  # noqa: E402

from sikadeer_ocr import load  # noqa: E402
from sikadeer_ocr import infer as I  # noqa: E402
from sikadeer_ocr import metrics as M  # noqa: E402
from sikadeer_ocr.api import resolve  # noqa: E402
from sikadeer_ocr.preprocess import collate, fit  # noqa: E402


def read_jsonl(path, root):
    rows = []
    for line in open(path, encoding="utf-8"):
        if line.strip():
            r = json.loads(line)
            r["path"] = os.path.join(root, r["image"])
            rows.append(r)
    return rows


def sample(r, cs):
    img = cv2.imread(r["path"], cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(r["path"])
    s = dict(image=fit(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)), task=r.get("task", "text"), prompt=r.get("prompt"),
             target=r["target"], vertical=bool(r.get("vertical")))
    if r.get("line") and "\n" not in r["target"] and all(c in cs for c in r["target"]):
        s["ctc_text"] = r["target"]
    return s


def batches(rows, max_pixels, max_samples, rng):
    """Group images of similar size so little is spent on padding."""
    rows = sorted(rows, key=lambda r: r["_hw"])
    out, cur, H, W = [], [], 0, 0
    for r in rows:
        h, w = r["_hw"]
        H2, W2 = max(H, (h + 31) // 32 * 32), max(W, (w + 31) // 32 * 32)
        if cur and (H2 * W2 * (len(cur) + 1) > max_pixels or len(cur) >= max_samples):
            out.append(cur); cur, H2, W2 = [], (h + 31) // 32 * 32, (w + 31) // 32 * 32
        cur.append(r); H, W = H2, W2
    if cur:
        out.append(cur)
    rng.shuffle(out)
    return out


@torch.no_grad()
def evaluate(model, rows, charset):
    model.eval()
    pairs = []
    for r in rows:
        img = cv2.cvtColor(cv2.imread(r["path"]), cv2.COLOR_BGR2RGB)
        if r.get("prompt"):
            hyp, _ = I.ask(model, img, r["prompt"])
        else:
            (hyp, _), = I.llm_read(model, [img], r.get("task", "text"))
        pairs.append((hyp, r["target"]))
    model.train()
    return M.cer(pairs)


def save_release(model, src, dst):
    if os.path.exists(dst):
        shutil.rmtree(dst)
    os.makedirs(dst)
    for f in ("sikadeer_ocr.json", "charset.json", "LICENSE", "NOTICE"):
        if os.path.exists(os.path.join(src, f)):
            shutil.copy2(os.path.join(src, f), dst)
    shutil.copytree(os.path.join(src, "barbet"), os.path.join(dst, "barbet"))
    save_model(model, os.path.join(dst, "model.safetensors"))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train", required=True); ap.add_argument("--valid", required=True)
    ap.add_argument("--image-root", default="."); ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="OpenFormosa/sikadeer-ocr")
    ap.add_argument("--epochs", type=int, default=3); ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--warmup", type=float, default=0.05); ap.add_argument("--ctc-weight", type=float, default=0.3)
    ap.add_argument("--max-pixels", type=int, default=4 * 1024 * 1024, help="padded pixels per batch (lower it on a small GPU)")
    ap.add_argument("--max-samples", type=int, default=16); ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--train-encoder", action="store_true"); ap.add_argument("--grad-checkpoint", action="store_true")
    ap.add_argument("--eval-every", type=int, default=200); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device")
    a = ap.parse_args()
    random.seed(a.seed); torch.manual_seed(a.seed); rng = random.Random(a.seed)
    src = resolve(a.model)
    model, charset = load(src, device=a.device)
    dev = next(model.parameters()).device
    stoi = {c: i + 1 for i, c in enumerate(charset)}
    cs = set(charset)
    train, valid = read_jsonl(a.train, a.image_root), read_jsonl(a.valid, a.image_root)
    for r in train:
        im = cv2.imread(r["path"])
        if im is None:
            sys.exit(f"cannot open {r['path']}")
        r["_hw"] = fit(im).shape[:2]
    for p in model.encoder.parameters():
        p.requires_grad = a.train_encoder
    if a.grad_checkpoint:
        model.encoder.cfg.grad_checkpoint = True
        if hasattr(model.llm, "gradient_checkpointing_enable"):
            model.llm.gradient_checkpointing_enable()
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.01, betas=(0.9, 0.95))
    steps = a.epochs * len(batches(train, a.max_pixels, a.max_samples, random.Random(0))) // a.grad_accum
    warm = max(1, int(a.warmup * steps))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / max(1, steps)))))
    best = evaluate(model, valid, charset)
    print(f"[start] valid CER {best:.4f}, {len(train)} training images, {steps} optimizer steps", flush=True)
    os.makedirs(a.out, exist_ok=True)
    save_release(model, src, os.path.join(a.out, "best"))
    model.train(); step = 0; t0 = time.time()
    for ep in range(a.epochs):
        for k, group in enumerate(batches(train, a.max_pixels, a.max_samples, rng)):
            b = collate([sample(r, cs) for r in group], stoi)
            ctc = {kk: v.to(dev) for kk, v in b["ctc"].items()} if b["ctc"]["index"].numel() else None
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                out = model(b["images"].to(dev), b["sizes"].to(dev), b["tasks"], b["targets"], ctc)
                loss = out["loss_lm"] + a.ctc_weight * out.get("loss_ctc", 0.0)
            (loss / a.grad_accum).backward()
            if (k + 1) % a.grad_accum:
                continue
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step(); sched.step(); opt.zero_grad(set_to_none=True); step += 1
            if step % 20 == 0:
                print(f"[ep {ep} step {step}/{steps}] loss {float(loss):.4f} lr {sched.get_last_lr()[0]:.2e} {time.time() - t0:.0f}s", flush=True)
            if step % a.eval_every == 0 or step == steps:
                c = evaluate(model, valid, charset)
                print(f"[valid] step {step} CER {c:.4f} (best {best:.4f})", flush=True)
                if c < best:
                    best = c; save_release(model, src, os.path.join(a.out, "best"))
    print(f"done. best valid CER {best:.4f}; model in {os.path.join(a.out, 'best')}")


if __name__ == "__main__":
    main()
