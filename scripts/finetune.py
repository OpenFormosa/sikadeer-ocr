#!/usr/bin/env python3
"""Fine-tune SikaDeer-Flash-OCR on your own line images (CTC loss only; no decoder, so it fits a small GPU).

    python scripts/finetune.py --model OpenFormosa/sikadeer-flash-ocr --train lines/train.jsonl --dev lines/dev.jsonl \
        --out runs/my-flash --train-part all --steps 2000

Manifest: one JSON per line, {"image": "crops/0001.png", "text": "第一條　本法所稱", "vertical": false} (paths relative to
the manifest). Each image is ONE text line, as segment.layout() would cut it. Characters outside charset.json cannot be
learned and are dropped from the target (they are counted and reported). The charset never changes, so the fine-tuned
folder loads, exports to ONNX and runs in web/ like the original.
--train-part head   only the CTC head (7.6 M parameters): cheapest, for a new font or print quality
--train-part top    the last 4 Transformer blocks + the CTC head
--train-part all    the whole model (lower --lr)
The dev set is scored every --eval-every steps (character error rate, NFKC, spaces removed); the best checkpoint is
written to --out as a model folder.
"""
import argparse, json, math, random, shutil, sys, unicodedata
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.nn import functional as F
from safetensors.torch import save_model

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from sikadeer_flash import SikaDeerFlash, segment as S  # noqa: E402
from sikadeer_flash.model import to_batch  # noqa: E402


def norm(s):
    return "".join(unicodedata.normalize("NFKC", s).split())


def cer(hyp, ref):
    from rapidfuzz.distance import Levenshtein
    e = sum(Levenshtein.distance(norm(h), norm(r)) for h, r in zip(hyp, ref)); n = sum(len(norm(r)) for r in ref)
    return e / max(1, n)


def read_manifest(path):
    base = Path(path).resolve().parent; rows = []
    for line in open(path, encoding="utf-8"):
        if line.strip():
            r = json.loads(line); p = Path(r["image"]); r["image"] = str(p if p.is_absolute() else base / p); rows.append(r)
    return rows


def load_rgb(p):
    return cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="OpenFormosa/sikadeer-flash-ocr"); ap.add_argument("--train", required=True)
    ap.add_argument("--dev", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--train-part", choices=["head", "top", "all"], default="all")
    ap.add_argument("--steps", type=int, default=2000); ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--batch", type=int, default=32); ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--device")
    a = ap.parse_args()
    random.seed(a.seed); torch.manual_seed(a.seed)
    flash = SikaDeerFlash.from_pretrained(a.model, device=a.device); model, dev = flash.model.float(), flash.device
    stoi = {c: i + 1 for i, c in enumerate(flash.charset)}
    train, dset = read_manifest(a.train), read_manifest(a.dev)
    dropped = sum(1 for r in train for c in r["text"] if not c.isspace() and c not in stoi)
    print(f"train {len(train)} lines, dev {len(dset)}; {dropped} target characters outside the charset are dropped")

    for p in model.parameters(): p.requires_grad = a.train_part == "all"
    if a.train_part != "all":
        for p in model.ctc.parameters(): p.requires_grad = True
        if a.train_part == "top":
            for blk in model.encoder.blocks[-4:]:
                for p in blk.parameters(): p.requires_grad = True
            for p in model.encoder.norm.parameters(): p.requires_grad = True
    params = [p for p in model.parameters() if p.requires_grad]
    print(f"training {sum(p.numel() for p in params):,} parameters ({a.train_part})")
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.01)
    warm = max(1, a.steps // 20)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1, s / a.steps))))

    def evaluate():
        model.eval()
        hyp = [t for t, _ in flash.read_lines([load_rgb(r["image"]) for r in dset], [bool(r.get("vertical")) for r in dset])]
        model.train(); return cer(hyp, [r["text"] for r in dset])

    best = evaluate(); print(f"step 0: dev CER {100 * best:.2f}%"); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

    def save():
        save_model(model, str(out / "model.safetensors"))
        src = Path(a.model) if Path(a.model).is_dir() else None
        if src is None:
            from huggingface_hub import snapshot_download
            src = Path(snapshot_download(a.model, allow_patterns=["config.json", "charset.json"]))
        for f in ("config.json", "charset.json"): shutil.copy2(src / f, out / f)
    save(); model.train()
    for step in range(1, a.steps + 1):
        rows = random.sample(train, min(a.batch, len(train)))
        ims = [S.fit(load_rgb(r["image"])) for r in rows]
        x, sizes = to_batch(ims); vert = torch.tensor([bool(r.get("vertical")) for r in rows])
        labels = [[stoi[c] for c in r["text"] if c in stoi] for r in rows]
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            logp, lens = model(x.to(dev), sizes.to(dev), vert)
        tgt = torch.tensor([i for l in labels for i in l], dtype=torch.long)
        loss = F.ctc_loss(logp.float(), tgt, lens.cpu(), torch.tensor([len(l) for l in labels]), blank=0, zero_infinity=True)
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step(); sched.step()
        if step % 50 == 0: print(f"step {step}: loss {loss.item():.3f}", flush=True)
        if step % a.eval_every == 0 or step == a.steps:
            c = evaluate(); print(f"step {step}: dev CER {100 * c:.2f}%" + (" (best, saved)" if c < best else ""), flush=True)
            if c < best: best = c; save()
    print(f"best dev CER {100 * best:.2f}% -> {out}")


if __name__ == "__main__":
    main()
