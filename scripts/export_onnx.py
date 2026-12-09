#!/usr/bin/env python3
"""Export SikaDeer-Flash-OCR to ONNX for the browser (onnxruntime-web) or other runtimes, optionally quantized.

    python scripts/export_onnx.py --model <Flash folder | OpenFormosa/sikadeer-flash-ocr> --out web/ --quantize int8

One text line per call:
    input  "image"     float32 [1, 3, H, W]  RGB scaled to [-1, 1]; H, W multiples of 32, padded right / bottom with
                                             white (1.0)
    input  "size"      int64   [2]           the un-padded (h, w) in pixels
    output "logp_h"    float32 [1, 2*W/16, V] CTC log-probs for a horizontal line (left to right)
    output "logp_v"    float32 [1, 2*H/16, V] the same for a vertical line (top to bottom)
Keep the first 2*ceil(w/16) (horizontal) or 2*ceil(h/16) (vertical) frames; greedy CTC: argmax, collapse repeats,
drop blank 0; class k is charset[k - 1]. Before export, the wrapper is checked against the PyTorch model.
"""
import argparse, json, sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from sikadeer_flash.encoder import apply_rope  # noqa: E402
from sikadeer_flash.model import FlashOCR, SikaDeerFlash, to_batch  # noqa: E402


class OnnxFlash(nn.Module):
    """Batch-1 FlashOCR.forward with shape-independent control flow (the attention mask is always applied)."""

    def __init__(self, model: FlashOCR):
        super().__init__(); self.m = model

    def forward(self, image, size):
        enc, cfg = self.m.encoder, self.m.encoder.cfg
        x = enc.stage1(enc.stem(image))
        x = enc.stage2(enc.down1(x))
        x = enc.down2(x)                                              # (1, D, gh, gw)
        _, d, gh, gw = x.shape
        x = x.flatten(2).transpose(1, 2)
        # 2-D RoPE tables (encoder.rope_2d without repeat_interleave)
        hd = d // cfg.heads; q = hd // 4
        freq = 1.0 / (100.0 ** (torch.arange(q, dtype=torch.float32) / q))
        ys = torch.arange(gh, dtype=torch.float32)[:, None, None] * freq
        xs = torch.arange(gw, dtype=torch.float32)[None, :, None] * freq
        ang = torch.cat([ys.expand(gh, gw, q), xs.expand(gh, gw, q)], -1).reshape(gh * gw, 2 * q)
        cos, sin = ang.cos(), ang.sin()
        # valid cells (grid_valid_mask for one image)
        vh = torch.div(size[0] + 15, 16, rounding_mode="floor"); vw = torch.div(size[1] + 15, 16, rounding_mode="floor")
        valid = (torch.arange(gh)[:, None] < vh) & (torch.arange(gw)[None, :] < vw)          # (gh, gw)
        mask = valid.reshape(1, 1, 1, gh * gw)
        for blk in enc.blocks:
            b, n, _ = x.shape
            qkv = blk.qkv(blk.norm1(x)).view(b, n, 3, blk.heads, d // blk.heads).permute(2, 0, 3, 1, 4)
            qq, kk, vv = apply_rope(qkv[0], cos, sin), apply_rope(qkv[1], cos, sin), qkv[2]
            att = F.scaled_dot_product_attention(qq, kk, vv, attn_mask=mask)
            x = x + blk.proj(att.transpose(1, 2).reshape(b, n, d)) * blk.g1
            x = x + blk.fc2(F.gelu(blk.fc1(blk.norm2(x)))) * blk.g2
        f = enc.norm(x).view(gh, gw, d)
        m = valid.to(f.dtype)[..., None]
        head = self.m.ctc

        def read(s):                                                   # (L, D) -> (1, L*k, V) log-probs
            # 3-D inputs keep the Linear layers as MatMul (a 2-D Gemm breaks dynamic int8 quantization)
            h = head.norm(F.gelu(head.up(s[None]).view(1, -1, head.up.out_features // head.k)))
            return head.out(h).log_softmax(-1)
        sh = (f * m).sum(0) / m.sum(0).clamp_min(1)                    # horizontal: average over rows
        sv = (f * m).sum(1) / m.sum(1).clamp_min(1)                    # vertical: average over columns
        return read(sh), read(sv)


def reference(model, im, vertical):
    x, sizes = to_batch([im])
    with torch.no_grad():
        logp, lens = model(x, sizes, torch.tensor([vertical]))
    return logp[: int(lens[0]), 0].numpy(), x, sizes[0]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="OpenFormosa/sikadeer-flash-ocr", help="folder, HF repo id, or 'random' (export check only)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--quantize", choices=["none", "int8", "int4"], default="int8")
    ap.add_argument("--check-image", help="a real line image (recommended): the quantized files are compared on it")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    if a.model == "random":
        torch.manual_seed(0); model = FlashOCR(13245).eval(); charset = [chr(0x4e00 + i) for i in range(13244)]   # real charset size
        with torch.no_grad():
            for p in model.parameters(): p.add_(0.02 * torch.randn_like(p))
    else:
        f = SikaDeerFlash.from_pretrained(a.model, device="cpu", dtype="float32"); model, charset = f.model.float().eval(), f.charset
    wrap = OnnxFlash(model).eval()

    # 1) wrapper == model, with and without padding, horizontal and vertical
    rng = np.random.default_rng(1)
    cases = [((64, 640), False), ((50, 333), False), ((300, 48), True), ((96, 1280), False)]
    for (h, w), v in cases:
        im = rng.integers(0, 256, (h, w, 3), dtype=np.uint8)
        ref, x, size = reference(model, im, v)
        with torch.no_grad():
            lh, lv = wrap(x, size)
        got = (lv if v else lh)[0, : ref.shape[0]].numpy()
        d = float(np.abs(ref - got).max()); print(f"wrapper vs model {h}x{w} {'V' if v else 'H'}: max diff {d:.2e}")
        assert d < 1e-3, "wrapper does not match the model"

    fp32 = out / "flash.onnx"
    x0, s0 = reference(model, rng.integers(0, 256, (64, 320, 3), dtype=np.uint8), False)[1:]
    torch.onnx.export(wrap, (x0, s0), str(fp32), input_names=["image", "size"], output_names=["logp_h", "logp_v"],
                      dynamic_axes={"image": {2: "H", 3: "W"}, "logp_h": {1: "Th"}, "logp_v": {1: "Tv"}},
                      opset_version=17, dynamo=False)
    files = [fp32]
    if a.quantize == "int8":
        from onnxruntime.quantization import quantize_dynamic, QuantType
        import onnx
        q = out / "flash.int8.onnx"          # MatMul only: onnxruntime-web has no ConvInteger kernel
        quantize_dynamic(str(fp32), str(q), weight_type=QuantType.QInt8, per_channel=True, op_types_to_quantize=["MatMul"],
                         extra_options={"DefaultTensorType": onnx.TensorProto.FLOAT})
        files.append(q)
    elif a.quantize == "int4":
        from onnxruntime.quantization.matmul_nbits_quantizer import MatMulNBitsQuantizer
        import onnx
        qz = MatMulNBitsQuantizer(onnx.load(str(fp32)), block_size=32, is_symmetric=True); qz.process()
        q = out / "flash.int4.onnx"; qz.model.save_model_to_file(str(q), use_external_data_format=False); files.append(q)
    (out / "charset.json").write_text(json.dumps(charset, ensure_ascii=False) + "\n", encoding="utf-8")

    # 2) ONNX vs PyTorch on a real line if given (random pixels decode to blanks and hide broken quantization)
    import onnxruntime as ort
    if a.check_image:
        import cv2
        from sikadeer_flash.segment import fit
        im = fit(cv2.cvtColor(cv2.imread(a.check_image), cv2.COLOR_BGR2RGB))
    else:
        im = rng.integers(0, 256, (64, 480, 3), dtype=np.uint8)
    ref, x, size = reference(model, im, False)
    report = {}
    for p in files:
        s = ort.InferenceSession(str(p), providers=["CPUExecutionProvider"])
        y = s.run(None, {"image": x.numpy(), "size": size.numpy()})[0][0, : ref.shape[0]]
        report[p.name] = dict(MB=round(p.stat().st_size / 1e6, 1), max_diff=float(np.abs(y - ref).max()),
                              argmax_agreement=float((y.argmax(-1) == ref.argmax(-1)).mean()))
        print(p.name, report[p.name])
    assert report["flash.onnx"]["max_diff"] < 1e-2, "fp32 ONNX does not match PyTorch"
    (out / "export_report.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
