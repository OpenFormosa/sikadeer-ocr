#!/usr/bin/env python3
"""Make the release folder from a training checkpoint.

    python scripts/export_release.py --checkpoint weights/sikadeer-ocr-1.4b.pt --barbet barbet/ \
        --charset assets/charset.json --out dist/sikadeer-ocr

Kept: the model weights (as safetensors), the encoder settings, the CTC character set, and the decoder's code / config /
tokenizer.  Left out on purpose: every other part of the checkpoint (optimizer, sampler state, run settings), and any file
of the decoder folder that is not needed to build it.  The script reloads the written folder and checks that every weight
matches the checkpoint bit for bit.
"""
import argparse
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path

import torch
from safetensors.torch import save_model

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sikadeer_ocr.api import build, load  # noqa: E402

BARBET_KEEP = ("config.json", "generation_config.json", "configuration_barbet.py", "modeling_barbet.py",
               "megatron_long_context.py", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json",
               "added_tokens.json", "vocab.json", "merges.txt", "chat_template.jinja", "LICENSE")


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True); ap.add_argument("--barbet", required=True)
    ap.add_argument("--charset", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--dtype", choices=["bfloat16", "float32"], default="bfloat16",
                    help="bfloat16 = the precision the checkpoint is stored in (about 2.5 GB; tied weights are stored once)")
    a = ap.parse_args()
    out = Path(a.out)
    if out.exists() and any(out.iterdir()):
        sys.exit(f"{out} is not empty")
    (out / "barbet").mkdir(parents=True, exist_ok=True)
    for f in BARBET_KEEP:
        if (Path(a.barbet) / f).exists():
            shutil.copy2(Path(a.barbet) / f, out / "barbet" / f)
    missing = [f for f in ("config.json", "tokenizer.json") if not (out / "barbet" / f).exists()]
    if missing:
        sys.exit(f"decoder folder lacks {missing}")
    shutil.copy2(a.charset, out / "charset.json")
    charset = json.load(open(out / "charset.json", encoding="utf-8"))

    ck = torch.load(a.checkpoint, map_location="cpu", weights_only=False)
    state, enc = ck["model"], dict(ck.get("encoder", {}))
    print("checkpoint parts:", sorted(ck), "-> keeping only 'model' and 'encoder'")
    del ck
    meta = {"name": "SikaDeer-OCR", "format_version": 1, "dtype": a.dtype, "encoder": enc}
    # top-level config.json is the file the Hugging Face Hub counts downloads by (hf.co/docs/hub/models-download-stats);
    # sikadeer_ocr.json keeps the same content for older code
    for name in ("config.json", "sikadeer_ocr.json"):
        (out / name).write_text(json.dumps(meta, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")

    model = build(str(out), len(charset), enc)
    miss, unexp = model.load_state_dict(state, strict=False)
    miss = [k for k in miss if "rotary" not in k and "inv_freq" not in k]
    if miss or unexp:
        sys.exit(f"checkpoint does not match the model: missing {miss[:5]} unexpected {unexp[:5]}")
    model = model.to(getattr(torch, a.dtype))
    save_model(model, str(out / "model.safetensors"))

    # bit-for-bit check against the checkpoint
    re_model, _ = load(str(out), device="cpu", dtype=getattr(torch, a.dtype))
    sd = re_model.state_dict()
    bad = [k for k, v in state.items() if k in sd and not torch.equal(sd[k], v.to(getattr(torch, a.dtype)))]
    if bad:
        sys.exit(f"reloaded weights differ from the checkpoint: {bad[:5]}")
    n = sum(v.numel() for v in sd.values()) / 1e9
    sums = {str(p.relative_to(out)): sha256(p) for p in sorted(out.rglob("*")) if p.is_file()}
    (out / "SHA256SUMS").write_text("".join(f"{v}  {k}\n" for k, v in sums.items()))
    size = sum(p.stat().st_size for p in out.rglob("*") if p.is_file()) / 1e9
    print(f"wrote {out}: {n:.2f} B parameters, {size:.2f} GB, reload check passed")


if __name__ == "__main__":
    main()
