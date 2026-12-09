"""Vision encoder trained from scratch: conv stem (stride 16) + ViT with 2-D RoPE.

Design notes:
* Convolutions do the early, high-resolution work. A from-scratch ViT with a plain
  16x16 patch embedding needs far more data to learn stroke-level features; the conv
  stages give the locality prior that OCR needs.
* Any image size that is a multiple of 32 is accepted (no fixed resolution, no
  position table to interpolate): positions enter only through 2-D rotary embeddings.
* Output is a stride-16 feature map. The CTC head reads it directly; the LLM
  projector merges 2x2 so that one LLM token covers 32x32 pixels.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, asdict

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint


@dataclass
class EncoderConfig:
    stem_dims: tuple = (64, 128, 256)     # channels at stride 2, 4, 8
    stage_depths: tuple = (2, 2)          # ConvNeXt blocks at stride 4 and stride 8
    dim: int = 768                        # transformer width (stride 16)
    depth: int = 12
    heads: int = 12
    mlp_ratio: float = 4.0
    drop_path: float = 0.1
    layer_scale: float = 1e-2
    grad_checkpoint: bool = False

    def to_dict(self):
        return asdict(self)


class LayerNorm2d(nn.Module):
    """LayerNorm over channels of an NCHW tensor (independent of image size)."""

    def __init__(self, c, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(c))
        self.bias = nn.Parameter(torch.zeros(c))
        self.eps = eps

    def forward(self, x):
        x = x.permute(0, 2, 3, 1)
        x = F.layer_norm(x, (self.weight.shape[0],), self.weight, self.bias, self.eps)   # constant shape (ONNX export)
        return x.permute(0, 3, 1, 2)


class ConvNeXtBlock(nn.Module):
    def __init__(self, c, drop_path=0.0):
        super().__init__()
        self.dw = nn.Conv2d(c, c, 7, padding=3, groups=c)
        self.norm = nn.LayerNorm(c, eps=1e-6)
        self.fc1 = nn.Linear(c, 4 * c)
        self.fc2 = nn.Linear(4 * c, c)
        self.gamma = nn.Parameter(torch.full((c,), 1e-2))
        self.drop_path = drop_path

    def forward(self, x):
        y = self.dw(x).permute(0, 2, 3, 1)
        y = self.fc2(F.gelu(self.fc1(self.norm(y)))) * self.gamma
        return x + _drop_path(y.permute(0, 3, 1, 2), self.drop_path, self.training)


def _drop_path(x, p, training):
    if p == 0.0 or not training:
        return x
    keep = torch.rand(x.shape[0], *([1] * (x.dim() - 1)), device=x.device) >= p
    return x * keep / (1 - p)


def rope_2d(h, w, head_dim, device, base=100.0):
    """cos/sin tables for axial 2-D rotary embedding; shape (h*w, head_dim/2)."""
    quarter = head_dim // 4
    freq = 1.0 / (base ** (torch.arange(quarter, device=device, dtype=torch.float32) / quarter))
    ys = torch.arange(h, device=device, dtype=torch.float32)
    xs = torch.arange(w, device=device, dtype=torch.float32)
    ay = (ys[:, None] * freq[None]).repeat_interleave(w, dim=0)      # (h*w, quarter)
    ax = (xs[:, None] * freq[None]).repeat(h, 1)
    ang = torch.cat([ay, ax], dim=1)                                 # (h*w, head_dim/2)
    return ang.cos(), ang.sin()


def apply_rope(x, cos, sin):
    # x: (B, heads, N, head_dim); rotate consecutive pairs
    x1, x2 = x[..., 0::2], x[..., 1::2]
    out = torch.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)
    return out.flatten(-2)


class Block(nn.Module):
    def __init__(self, cfg: EncoderConfig, drop_path):
        super().__init__()
        d = cfg.dim
        self.heads = cfg.heads
        self.norm1 = nn.LayerNorm(d, eps=1e-6)
        self.qkv = nn.Linear(d, 3 * d)
        self.proj = nn.Linear(d, d)
        self.norm2 = nn.LayerNorm(d, eps=1e-6)
        hidden = int(d * cfg.mlp_ratio)
        self.fc1 = nn.Linear(d, hidden)
        self.fc2 = nn.Linear(hidden, d)
        self.g1 = nn.Parameter(torch.full((d,), cfg.layer_scale))
        self.g2 = nn.Parameter(torch.full((d,), cfg.layer_scale))
        self.drop_path = drop_path

    def forward(self, x, cos, sin, attn_mask):
        b, n, d = x.shape
        q, k, v = self.qkv(self.norm1(x)).view(b, n, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        a = self.proj(a.transpose(1, 2).reshape(b, n, d))
        x = x + _drop_path(a * self.g1, self.drop_path, self.training)
        m = self.fc2(F.gelu(self.fc1(self.norm2(x))))
        return x + _drop_path(m * self.g2, self.drop_path, self.training)


class VisionEncoder(nn.Module):
    """images (B,3,H,W) in [-1,1], H and W multiples of 32 -> (B, H/16, W/16, dim)."""

    stride = 16

    def __init__(self, cfg: EncoderConfig | None = None):
        super().__init__()
        self.cfg = cfg = cfg or EncoderConfig()
        c1, c2, c3 = cfg.stem_dims
        self.stem = nn.Sequential(
            nn.Conv2d(3, c1, 3, stride=2, padding=1), LayerNorm2d(c1), nn.GELU(),
            nn.Conv2d(c1, c2, 3, stride=2, padding=1), LayerNorm2d(c2),
        )
        self.stage1 = nn.Sequential(*[ConvNeXtBlock(c2) for _ in range(cfg.stage_depths[0])])
        self.down1 = nn.Sequential(LayerNorm2d(c2), nn.Conv2d(c2, c3, 2, stride=2))
        self.stage2 = nn.Sequential(*[ConvNeXtBlock(c3) for _ in range(cfg.stage_depths[1])])
        self.down2 = nn.Sequential(LayerNorm2d(c3), nn.Conv2d(c3, cfg.dim, 2, stride=2))
        rates = torch.linspace(0, cfg.drop_path, cfg.depth).tolist()
        self.blocks = nn.ModuleList([Block(cfg, r) for r in rates])
        self.norm = nn.LayerNorm(cfg.dim, eps=1e-6)
        self.apply(self._init)
        # channels_last is the layout cuDNN prefers for convolutions under autocast
        self.to(memory_format=torch.channels_last)

    @staticmethod
    def _init(m):
        if isinstance(m, (nn.Linear, nn.Conv2d)):
            nn.init.trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)

    def forward(self, images, sizes=None):
        """sizes: optional (B,2) long tensor of valid (h, w) in pixels for padded batches."""
        x = self.stage1(self.stem(images.contiguous(memory_format=torch.channels_last)))
        x = self.stage2(self.down1(x))
        x = self.down2(x)                                   # (B, dim, gh, gw)
        b, d, gh, gw = x.shape
        x = x.flatten(2).transpose(1, 2)
        cos, sin = rope_2d(gh, gw, d // self.cfg.heads, x.device)
        cos, sin = cos.to(x.dtype), sin.to(x.dtype)
        mask = None
        if sizes is not None:
            valid = grid_valid_mask(sizes, gh, gw, self.stride)           # (B, gh*gw) bool
            if not bool(valid.all()):
                mask = valid[:, None, None, :]                            # keys only
        for blk in self.blocks:
            if self.cfg.grad_checkpoint and self.training:
                x = checkpoint(blk, x, cos, sin, mask, use_reentrant=False)
            else:
                x = blk(x, cos, sin, mask)
        return self.norm(x).view(b, gh, gw, d)


def grid_valid_mask(sizes, gh, gw, stride):
    """(B, gh*gw) bool: True where the cell lies inside the un-padded image."""
    vh = torch.div(sizes[:, 0] + stride - 1, stride, rounding_mode='floor')
    vw = torch.div(sizes[:, 1] + stride - 1, stride, rounding_mode='floor')
    ys = torch.arange(gh, device=sizes.device)[None, :, None] < vh[:, None, None]
    xs = torch.arange(gw, device=sizes.device)[None, None, :] < vw[:, None, None]
    return (ys & xs).flatten(1)


class CTCHead(nn.Module):
    """Line recogniser used to pre-train the encoder and, later, to cross-check the LLM.

    The short image axis is averaged away, giving a sequence along the long axis
    (left-to-right for horizontal lines, top-to-bottom for vertical ones). Each
    stride-16 column is split into two frames so narrow glyphs (digits, Latin
    letters) still get at least one frame each.
    """

    def __init__(self, dim, vocab_size, frames_per_cell=2, hidden=512, cj=None, compose=False, cj_weight=0.5, cj_classes=28):
        """cj: optional (vocab, 5) table of Cangjie letters per class. It adds five small heads that
        read the components of the character in each frame (auxiliary CTC losses, SikaDeerOCR.ctc_loss). compose=True also
        adds, to the score of every Han class, the scores of its five letters: classes that share components then
        share evidence, which is what a rare character needs."""
        super().__init__()
        self.k = frames_per_cell
        self.up = nn.Linear(dim, hidden * frames_per_cell)
        self.norm = nn.LayerNorm(hidden)
        self.out = nn.Linear(hidden, vocab_size)
        self.compose, self.cj_weight = compose, cj_weight
        if cj is not None:
            t = torch.as_tensor(cj, dtype=torch.long)
            self.register_buffer("cj", t, persistent=False)
            self.register_buffer("cj_han", (t[:, 0] > 1).float(), persistent=False)
            self.cj_k = cj_classes
            self.cj_out = nn.Linear(hidden, t.shape[1] * cj_classes)
        else:
            self.cj = None

    def forward(self, feats, sizes, vertical, slots=False):
        """feats (B,gh,gw,D); sizes (B,2) pixels; vertical (B,) bool.
        Returns log-probs (T,B,V) and frame lengths (B,) [and, with slots=True, component log-probs (T,B,5,28) or None]."""
        b, gh, gw, d = feats.shape
        valid = grid_valid_mask(sizes, gh, gw, 16).view(b, gh, gw, 1).to(feats.dtype)
        seqs, lens = [], []
        for i in range(b):
            f, m = feats[i], valid[i]
            if bool(vertical[i]):
                f, m = f.transpose(0, 1), m.transpose(0, 1)      # long axis last
            s = (f * m).sum(0) / m.sum(0).clamp_min(1)           # (L, D)
            n = int(m.amax(0).sum())
            seqs.append(s)
            lens.append(n * self.k)
        t = max(s.shape[0] for s in seqs)
        x = torch.stack([F.pad(s, (0, 0, 0, t - s.shape[0])) for s in seqs])     # (B,T,D)
        x = self.up(x).view(b, t * self.k, -1)
        h = self.norm(F.gelu(x))
        logits, sl = self.out(h).float(), None
        if self.cj is not None:
            sl = self.cj_out(h).float().view(b, t * self.k, self.cj.shape[1], self.cj_k)
            if self.compose:
                comp = sum(sl[:, :, j].index_select(-1, self.cj[:, j]) for j in range(self.cj.shape[1]))
                logits = logits + comp * self.cj_han
            sl = sl.log_softmax(-1).transpose(0, 1)
        logp, lens = logits.log_softmax(-1).transpose(0, 1), torch.tensor(lens, device=feats.device)
        return (logp, lens, sl) if slots else (logp, lens)


def num_params(m):
    return sum(p.numel() for p in m.parameters())
