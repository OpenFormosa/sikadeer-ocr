"""Synthetic test pages for the layout parity test (Python segment.py vs web/segment.js)."""
import sys
from PIL import Image, ImageDraw, ImageFont

FONT = sys.argv[1]; OUT = sys.argv[2]
f = lambda s: ImageFont.truetype(FONT, s)

def page1():
    im = Image.new("RGB", (1400, 1800), "white"); d = ImageDraw.Draw(im)
    d.text((100, 80), "第一章　總則", font=f(48), fill="black")
    y = 180
    for t in ["第一條　本法所稱主管機關：在中央為數位發展部。", "第二條　本法用詞，定義如下：",
              "一、資料：指以電子方式產生之紀錄。", "二、開放：指任何人得自由使用、修改及分享。",
              "Open models make OCR research reproducible in Taiwan."]:
        d.text((100, y), t, font=f(30), fill="black"); y += 52
    y += 40
    for t, p in [("目錄 Contents", ""), ("1. Introduction", "1"), ("2. Method", "3"), ("3. 實驗結果", "12")]:
        d.text((100, y), t, font=f(28), fill="black")
        if p:
            x = 420
            while x < 1150: d.ellipse((x, y + 24, x + 5, y + 29), fill="black"); x += 14
            d.text((1180, y), p, font=f(28), fill="black")
        y += 50
    y += 40
    for r in range(4):                                     # a table with rules
        d.line((100, y + r * 60, 1300, y + r * 60), fill="black", width=2)
    for x in (100, 500, 1300):
        d.line((x, y, x, y + 180), fill="black", width=2)
    for r, (a, b) in enumerate([("姓名", "王小明"), ("電話", "02-1234-5678"), ("地址", "臺北市大安區羅斯福路四段1號")]):
        d.text((120, y + r * 60 + 12), a, font=f(28), fill="black"); d.text((520, y + r * 60 + 12), b, font=f(28), fill="black")
    y += 260
    for c, x in enumerate((100, 740)):                     # two columns
        for k in range(5):
            d.text((x, y + k * 46), f"第{c + 1}欄第{k + 1}行文字內容測試", font=f(28), fill="black")
    return im

def page2():                                               # vertical text
    im = Image.new("RGB", (900, 1000), "white"); d = ImageDraw.Draw(im)
    for c, col in enumerate(["床前明月光", "疑是地上霜", "舉頭望明月", "低頭思故鄉"]):
        x = 700 - c * 120
        for k, ch in enumerate(col):
            d.text((x, 120 + k * 80), ch, font=f(56), fill="black")
    return im

page1().save(f"{OUT}/page1.png"); page2().save(f"{OUT}/page2.png")
