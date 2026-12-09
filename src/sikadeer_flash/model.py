"""SikaDeer-Flash-OCR: the vision encoder and CTC head of SikaDeer-OCR, without the projector and the Barbet decoder.

The weights are the same tensors as in SikaDeer-OCR (encoder.* and ctc.* of its model.safetensors), so a line read
here gives exactly the CTC reading that SikaDeer-OCR uses to cross-check its decoder.
"""
from __future__ import annotations

import json
import os

import numpy as np
import torch
from torch import nn

from . import segment as S
from .encoder import CTCHead, EncoderConfig, VisionEncoder

FILES = ("config.json", "model.safetensors", "charset.json")


class FlashOCR(nn.Module):
    def __init__(self, vocab_size: int, enc_cfg: EncoderConfig | None = None):
        super().__init__()
        self.encoder = VisionEncoder(enc_cfg)
        self.ctc = CTCHead(self.encoder.cfg.dim, vocab_size)

    def forward(self, images, sizes, vertical):
        """images (B,3,H,W) in [-1,1], H and W multiples of 32; sizes (B,2) valid (h, w); vertical (B,) bool.
        -> log-probs (T,B,V), frame lengths (B,)."""
        return self.ctc(self.encoder(images, sizes), sizes, vertical)


def to_batch(ims):
    """RGB uint8 crops (already fit()) -> padded tensor in [-1,1] and their (h, w)."""
    ims, sizes = zip(*[S.pad32(im) for im in ims])
    H, W = max(i.shape[0] for i in ims), max(i.shape[1] for i in ims)
    x = torch.full((len(ims), 3, H, W), 1.0)
    for k, im in enumerate(ims):
        x[k, :, :im.shape[0], :im.shape[1]] = torch.from_numpy(np.ascontiguousarray(im)).permute(2, 0, 1).float().div_(127.5).sub_(1.0)
    return x, torch.tensor(sizes)


def ctc_decode(logp, lens, itos):
    """Greedy CTC with a confidence per output character (probability of its best frame).
    logp (T,B,V) -> list of (text, [conf])."""
    p, best = logp.float().exp().max(-1)
    p, best = p.transpose(0, 1).tolist(), best.transpose(0, 1).tolist()
    out = []
    for seq, pr, n in zip(best, p, lens.tolist()):
        prev, chars, conf = 0, [], []
        for t, q in zip(seq[:n], pr[:n]):
            if t != 0 and t != prev:
                chars.append(itos[t]); conf.append(q)
            elif t != 0 and conf:
                conf[-1] = max(conf[-1], q)
            prev = t
        out.append(("".join(chars), conf))
    return out


class SikaDeerFlash:
    """model = SikaDeerFlash.from_pretrained("OpenFormosa/sikadeer-flash-ocr"); model.read(rgb)["text"]"""

    def __init__(self, model: FlashOCR, charset, device="cpu"):
        self.model, self.charset, self.device = model, charset, torch.device(device)
        self.itos = [""] + list(charset)

    @classmethod
    def from_pretrained(cls, path_or_repo="OpenFormosa/sikadeer-flash-ocr", device=None, dtype="float32"):
        from safetensors.torch import load_model
        folder = path_or_repo
        if not os.path.isdir(folder):
            from huggingface_hub import snapshot_download
            folder = snapshot_download(path_or_repo, allow_patterns=list(FILES))
        meta = json.load(open(os.path.join(folder, "config.json"), encoding="utf-8"))
        charset = json.load(open(os.path.join(folder, "charset.json"), encoding="utf-8"))
        model = FlashOCR(len(charset) + 1, EncoderConfig(**meta.get("encoder", {})))
        load_model(model, os.path.join(folder, "model.safetensors"), strict=True)
        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        model = model.to(getattr(torch, dtype)).to(device).eval()
        return cls(model, charset, device)

    @torch.no_grad()
    def read_lines(self, images, vertical=None, max_batch=32, max_pixels=32 * 64 * 1280):
        """Single-line RGB uint8 images -> [(text, [conf per character])]. vertical: list of bool (default: all False).
        Lines are batched by padded size; a batch holds at most max_pixels."""
        vertical = list(vertical) if vertical is not None else [False] * len(images)
        ims = [S.fit(im) for im in images]
        shape = lambda k: ((ims[k].shape[0] + 31) // 32 * 32, (ims[k].shape[1] + 31) // 32 * 32)
        order = sorted(range(len(ims)), key=lambda k: (shape(k), k))
        out, i = [None] * len(ims), 0
        dt = next(self.model.parameters()).dtype
        while i < len(order):
            part = [order[i]]
            H, W = shape(order[i])
            while i + len(part) < len(order) and len(part) < max_batch:
                h, w = shape(order[i + len(part)])
                if (len(part) + 1) * max(H, h) * max(W, w) > max_pixels:
                    break
                part.append(order[i + len(part)]); H, W = max(H, h), max(W, w)
            i += len(part)
            x, sizes = to_batch([ims[k] for k in part])
            x, sizes = x.to(self.device, dt), sizes.to(self.device)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.device.type == "cuda"):
                logp, lens = self.model(x, sizes, torch.tensor([vertical[k] for k in part]))
            for k, r in zip(part, ctc_decode(logp, lens, self.itos)):
                out[k] = r
        return out

    def read_line(self, image, vertical=False):
        """One line -> text."""
        return self.read_lines([image], [vertical])[0][0]

    def read(self, image):
        """A page or a photo (RGB uint8) -> dict(text, blocks). Text blocks and lines are found with classical image
        processing (segment.layout); every line is read by the CTC head. Blocks are separated by a blank line, except a
        block on the same row as the previous one (segment.join_blocks)."""
        blocks, crops = S.layout(image)
        res = self.read_lines([c for c, _ in crops], [v for _, v in crops]) if crops else []
        texts = [t for t, _ in res]
        for b in blocks:
            for ln in b["lines"]:
                ln["text"] = S.join_line(ln, texts)
                ln["conf"] = [c for _, k in ln["pieces"] for c in res[k][1]]
                del ln["pieces"]
        return dict(text=S.join_blocks(blocks), blocks=blocks)
