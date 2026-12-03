# 教學 2：讀文字與文件

**這一步的目標：** 學會兩種最常用的讀法，並知道什麼時候該用哪一種。

## 1. 逐行文字（預設）

```bash
python scripts/ocr.py note.jpg
```

輸出保留原本的換行，一個視覺上的行就是輸出的一行。適合照片、筆記、單據。

## 2. 整份文件轉 Markdown

```bash
python scripts/ocr.py page.png --task markdown
```

被排版斷開的句子會接回來，標題加上 `#`，表格轉成 Markdown 表格。適合印刷文件與書頁。

**為什麼分成兩種：** 「照原樣抄」與「整理成文件」是不同的需求。抄錄時要保留換行，才能和原圖逐行對照；整理成文件時，換行反而是雜訊。

## 3. 在 Python 裡使用

```python
import cv2
from sikadeer_ocr import load, read

model, charset = load("OpenFormosa/sikadeer-ocr")
img = cv2.cvtColor(cv2.imread("page.png"), cv2.COLOR_BGR2RGB)   # 模型要 RGB

r = read(model, charset, img, task="markdown")
print(r["text"])
print(r["stop"])     # eos = 正常結束；cap = 到達長度上限；loop = 偵測到重複並截斷
```

## 4. 讓結果更準的三個習慣

1. **裁切。** 只把要讀的區域給模型。圖越小、字越少，越準。
2. **字要夠大。** 一行字的高度最好有 30 像素以上。模型會把長邊縮到 1280 像素，所以整頁大圖裡的小字會變得更小。
3. **看 `stop`。** 不是 `eos` 時，代表輸出被截斷。把圖裁小再讀一次。

**為什麼有長度上限：** 生成式 OCR 有時會一直重複同一段字。模型依照圖片大小算出合理的輸出長度，超過就停，並把重複的尾巴刪掉。

## 5. 直排文字

直排書頁可以直接讀，模型會從右到左、由上到下輸出。直排的正確率比橫排低，重要內容請人工核對。

下一步：[教學 3：表單、JSON 與指令](03-forms-and-instructions.md)
