#!/usr/bin/env python3
"""Cut SikaDeer-Flash-OCR out of a SikaDeer-OCR release: keep the vision encoder and the CTC head, drop the rest.

    python scripts/export_flash.py --src <SikaDeer-OCR folder or OpenFormosa/sikadeer-ocr> --out dist/sikadeer-flash-ocr
    python scripts/export_flash.py --src ... --out ... --check page.png   # also compare with SikaDeer-OCR itself

Writes config.json, charset.json and model.safetensors (fp32), plus bf16/ with a half-size copy. Only the tensors
encoder.* and ctc.* are read; the projector and the Barbet decoder are never loaded. With --check (needs the
sikadeer_ocr package and its dependencies) the CTC readings of the page's lines are compared with SikaDeer-OCR's
own ctc_read: the logits must match.
"""
import argparse, json, os, shutil, sys
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_model

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from sikadeer_flash.encoder import EncoderConfig, num_params  # noqa: E402
from sikadeer_flash.model import FlashOCR  # noqa: E402


def resolve(src):
    if os.path.isdir(src):
        return src
    from huggingface_hub import snapshot_download
    return snapshot_download(src, allow_patterns=["config.json", "sikadeer_ocr.json", "charset.json", "model.safetensors"])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", default="OpenFormosa/sikadeer-ocr"); ap.add_argument("--out", required=True)
    ap.add_argument("--check", help="an RGB page image: compare line readings with SikaDeer-OCR")
    a = ap.parse_args()
    src, out = resolve(a.src), Path(a.out)
    meta_file = "config.json" if os.path.exists(os.path.join(src, "config.json")) else "sikadeer_ocr.json"
    meta = json.load(open(os.path.join(src, meta_file), encoding="utf-8"))
    charset = json.load(open(os.path.join(src, "charset.json"), encoding="utf-8"))
    model = FlashOCR(len(charset) + 1, EncoderConfig(**meta.get("encoder", {})))
    want = model.state_dict()
    state = {}
    with safe_open(os.path.join(src, "model.safetensors"), framework="pt") as f:
        for k in f.keys():
            if k in want:
                state[k] = f.get_tensor(k).float()
    model.load_state_dict(state, strict=True)                     # every encoder / CTC tensor present, nothing extra
    model.eval()
    n = num_params(model)
    print(f"parameters: {n:,} (encoder {num_params(model.encoder):,}, CTC head {num_params(model.ctc):,}); charset {len(charset):,}")

    for sub, dt in (("", torch.float32), ("bf16", torch.bfloat16)):
        d = out / sub; d.mkdir(parents=True, exist_ok=True)
        m = FlashOCR(len(charset) + 1, EncoderConfig(**meta.get("encoder", {}))); m.load_state_dict(state); m.to(dt)
        save_model(m, str(d / "model.safetensors"))
        shutil.copy2(os.path.join(src, "charset.json"), d / "charset.json")
        cfg = dict(model_type="sikadeer-flash-ocr", architecture="SikaDeer-OCR vision encoder + CTC head",
                   encoder=meta.get("encoder", EncoderConfig().to_dict()), vocab_size=len(charset) + 1, blank_id=0,
                   parameters=n, dtype=str(dt).replace("torch.", ""), source="OpenFormosa/sikadeer-ocr")
        (d / "config.json").write_text(json.dumps(cfg, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        print(d / "model.safetensors", f"{(d / 'model.safetensors').stat().st_size / 1e6:.1f} MB")

    if a.check:
        import cv2, numpy as np
        from sikadeer_ocr.api import load as load_full
        from sikadeer_ocr import infer as I, preprocess as D
        from sikadeer_flash import segment as S
        from sikadeer_flash.model import to_batch
        img = cv2.cvtColor(cv2.imread(a.check), cv2.COLOR_BGR2RGB)
        _, crops = S.layout(img)
        full, _ = load_full(a.src, device="cpu")
        worst = 0.0
        for c, v in crops[:16]:
            im = S.fit(c)
            x, sizes = to_batch([im]); b = D.collate([dict(image=im, task="text", target="")])
            with torch.no_grad():
                ref = full.ctc(full.encoder(b["images"], b["sizes"]), b["sizes"], torch.tensor([v]))[0]
                got = model(x, sizes, torch.tensor([v]))[0]
            worst = max(worst, (ref - got).abs().max().item())
        print(f"{len(crops[:16])} lines: max log-prob difference vs SikaDeer-OCR {worst:.2e}")
        assert worst < 1e-4, "Flash does not reproduce SikaDeer-OCR's CTC head"


if __name__ == "__main__":
    main()
