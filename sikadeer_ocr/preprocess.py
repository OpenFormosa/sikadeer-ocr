"""Image preparation shared by inference and fine-tuning."""
from __future__ import annotations

import cv2
import numpy as np
import torch

MAX_SIDE = 1280


def pad32(img):
    """Pad an RGB uint8 image on the right/bottom with white to multiples of 32. Returns (img, (h, w))."""
    h, w = img.shape[:2]
    H, W = (h + 31) // 32 * 32, (w + 31) // 32 * 32
    if (H, W) != (h, w):
        out = np.full((H, W, 3), 255, np.uint8)
        out[:h, :w] = img
        img = out
    return img, (h, w)


def fit(img, max_side=MAX_SIDE, min_side=48):
    """Resize rule used everywhere: bound the long side, lift tiny crops."""
    h, w = img.shape[:2]
    f = 1.0
    if max(h, w) > max_side:
        f = max_side / max(h, w)
    elif min(h, w) < min_side:
        f = min(min_side / min(h, w), max_side / max(h, w))
    if f != 1.0:
        img = cv2.resize(img, (max(8, round(w * f)), max(8, round(h * f))),
                         interpolation=cv2.INTER_AREA if f < 1 else cv2.INTER_CUBIC)
    return img


def collate(samples, stoi=None):
    """samples: dicts with image (uint8 HxWx3), task (or prompt), target, and optionally ctc_text / vertical.
    stoi (character -> CTC class) adds the labels of the auxiliary line loss."""
    ims, sizes = zip(*[pad32(s["image"]) for s in samples])
    H, W = max(i.shape[0] for i in ims), max(i.shape[1] for i in ims)
    x = torch.full((len(ims), 3, H, W), 1.0)
    for k, im in enumerate(ims):
        x[k, :, :im.shape[0], :im.shape[1]] = torch.from_numpy(im).permute(2, 0, 1).float().div_(127.5).sub_(1.0)
    batch = dict(images=x, sizes=torch.tensor(sizes), tasks=[s.get("prompt") or s["task"] for s in samples],
                 targets=[s["target"] for s in samples])
    if stoi is not None:
        idx = [k for k, s in enumerate(samples) if s.get("ctc_text")]
        labs = [[stoi[c] for c in samples[k]["ctc_text"] if c in stoi] for k in idx]
        keep = [j for j, l in enumerate(labs) if l]
        idx, labs = [idx[j] for j in keep], [labs[j] for j in keep]
        L = max((len(l) for l in labs), default=1)
        batch["ctc"] = dict(index=torch.tensor(idx, dtype=torch.long),
                            labels=torch.tensor([l + [0] * (L - len(l)) for l in labs], dtype=torch.long).reshape(len(labs), L),
                            label_lens=torch.tensor([len(l) for l in labs], dtype=torch.long),
                            vertical=torch.tensor([bool(samples[k].get("vertical")) for k in idx]))
    return batch


def light_on_dark(img, max_median=140, gap=60, min_ink=0.001, ratio=2.0):
    """True for light writing on a dark ground (chalk on a blackboard, a white-on-dark sign).

    The line finder and the CTC reader look for dark ink on light paper; on a dark ground they take the gaps
    between strokes for ink. The ground is the median brightness; writing is what stands far from it. Here the
    far-brighter pixels must clearly outnumber the far-darker ones. (A global split such as Otsu's fails on a
    board with little writing: it cuts the dusty ground in two.)
    """
    g = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    h, w = g.shape
    f = 512 / max(h, w)
    if f < 1:
        g = cv2.resize(g, (max(8, round(w * f)), max(8, round(h * f))), interpolation=cv2.INTER_AREA)
    med = float(np.median(g))
    if med > max_median:
        return False
    bright = float((g > med + gap).mean())
    dark = float((g < med - gap).mean())
    return bright >= min_ink and bright > ratio * dark


def dark_on_light(img):
    """Grey, inverted copy of a light-on-dark image with the ground flattened: dark writing on even, light paper.
    Colour is dropped (a green board would invert to magenta). The ground (a max filter wider than any stroke)
    divides the image, which removes uneven light and dust; the ink is then stretched to full black."""
    g = 255 - cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    h, w = g.shape
    k = max(15, round(min(h, w) / 24)) | 1
    bg = cv2.GaussianBlur(cv2.dilate(g, np.ones((k, k), np.uint8)), (0, 0), k / 2).astype(np.float32)
    flat = np.clip(g.astype(np.float32) / np.maximum(bg, 1) * 255, 0, 255)
    lo = float(np.percentile(flat, 0.2))
    if lo < 200:
        flat = np.clip((flat - lo) * (255 / (255 - lo)), 0, 255)
    return np.repeat(flat.astype(np.uint8)[..., None], 3, axis=2)


def normalize_polarity(img):
    """-> (image with dark writing on a light ground, inverted?)"""
    if light_on_dark(img):
        return dark_on_light(img), True
    return img, False
