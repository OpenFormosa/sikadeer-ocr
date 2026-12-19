"""Test images modelled on a user's report (12/5): chalk on a blackboard read as unrelated words, and a rare
character in a name (睛) read as the common one (晴). All synthetic; the user's own frames are added separately.

    python eval/feedback/make_images.py OUT_DIR [--font path.ttf ...]
-> OUT_DIR/*.png and OUT_DIR/answers.jsonl (file, text, kind, ground, size)
"""
import argparse
import glob
import json
import os

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

BOARD = [("今日作業", "數學習作第十二頁"), ("明天第二節考英文", "記得帶字典"), ("本週目標", "完成資料清理"),
         ("會議改到三樓", "下午兩點開始"), ("午餐訂便當", "十二點前登記"), ("放學後打掃", "記得關窗戶"),
         ("週五校外教學", "八點在校門集合"), ("期末考範圍", "第三課到第六課")]
NAMES = ["邱宏宇、邱宸宇、葉宏均、葉宸均", "江美玲、江美鈴、江美齡、彭玉玲、彭玉鈴", "簡承偉、簡承緯、簡承瑋、潘家瑋、潘家偉",
         "范雅婷、范雅亭、杜雨晴、杜雨睛、王亭婷", "梁俊宏、梁峻宏、梁駿宏、魏俊宸、魏峻宸", "顏彥廷、顏家銘、顏家鳴、鄭彥銘、鄭彥鳴"]
GROUNDS = {"paper": ((246, 244, 236), (30, 30, 35)), "green": ((40, 62, 48), (232, 234, 226)), "black": ((28, 30, 32), (236, 236, 230))}
SIZES = {"s": 1 / 14, "m": 1 / 9, "l": 1 / 6}        # character height as a share of the image height ("l" as in the report)
CANDIDATES = ["/System/Library/Fonts/Supplemental/Kaiti.ttc", "/System/Library/Fonts/STHeiti Medium.ttc",
              "/Library/Fonts/Kaiti.ttc", "/usr/share/fonts/**/*CJK*.tt*", "/usr/share/fonts/**/Noto*TC*.ttf",
              "/mnt/project-files/barbet-1b-promo/fonts/Noto_Sans_TC_wght_400.ttf"]


def find_fonts(extra):
    out = [f for f in extra if os.path.exists(f)]
    for pat in CANDIDATES:
        out += sorted(glob.glob(pat, recursive=True))
    return list(dict.fromkeys(out))[:2]


def chalk(img, ink_mask, ground, ink, rng):
    """Chalk: uneven strokes with gaps, dusty ground, a soft light gradient."""
    h, w = ink_mask.shape
    keep = (rng.random((h, w)) > 0.18).astype(np.float32)
    keep = cv2.GaussianBlur(keep, (0, 0), 1.0)
    a = cv2.GaussianBlur(ink_mask.astype(np.float32), (0, 0), 1.2) * keep
    out = np.empty((h, w, 3), np.float32); out[:] = ground
    dust = cv2.GaussianBlur(rng.normal(0, 1, (h // 8, w // 8)).astype(np.float32), (0, 0), 2)
    out += cv2.resize(dust, (w, h))[..., None] * 10
    out += np.linspace(-14, 14, w, dtype=np.float32)[None, :, None]
    out = out * (1 - a[..., None]) + np.array(ink, np.float32) * a[..., None]
    out += rng.normal(0, 6, out.shape)
    return np.clip(out, 0, 255).astype(np.uint8)


def render(lines, font, size_frac, ground, ink, rough, W=1280, H=720, seed=0):
    rng = np.random.default_rng(seed)
    fs = int(H * size_frac)
    f = ImageFont.truetype(font, fs)
    mask = Image.new("L", (W, H), 0); d = ImageDraw.Draw(mask)
    y = (H - len(lines) * fs * 1.5) / 2
    for t in lines:
        x = max(20, (W - d.textlength(t, font=f)) / 2)
        d.text((x, y), t, font=f, fill=255); y += fs * 1.5
    m = np.asarray(mask) > 127
    if rough:
        return chalk(None, m, ground, ink, rng)
    img = np.empty((H, W, 3), np.uint8); img[:] = ground; img[m] = ink
    return img


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("--font", nargs="*", default=[])
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    fonts = find_fonts(a.font)
    assert fonts, "no CJK font found; pass --font"
    rows = []
    for fi, font in enumerate(fonts):
        for bi, lines in enumerate(BOARD):
            for g, (ground, ink) in GROUNDS.items():
                for sk, frac in SIZES.items():
                    name = f"board{bi}_{g}_{sk}_f{fi}.png"
                    img = render(lines, font, frac, ground, ink, rough=g != "paper", seed=bi)
                    cv2.imwrite(os.path.join(a.out, name), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
                    rows.append(dict(file=name, text="\n".join(lines), kind="board", ground=g, size=sk, font=os.path.basename(font)))
        name = f"names_f{fi}.png"
        img = render(NAMES, font, 1 / 16, (255, 255, 255), (20, 20, 20), rough=False, W=1280, H=900)
        cv2.imwrite(os.path.join(a.out, name), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
        rows.append(dict(file=name, text="\n".join(NAMES), kind="names", ground="paper", size="s", font=os.path.basename(font)))
    with open(os.path.join(a.out, "answers.jsonl"), "w", encoding="utf-8") as f:
        f.write("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    print(len(rows), "images with", [os.path.basename(x) for x in fonts])


if __name__ == "__main__":
    main()
