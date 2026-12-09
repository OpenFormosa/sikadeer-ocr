# Tutorial 2: Read text and documents

**Goal:** Learn the two most common ways to read text and when to use each one.

## 1. Text with original line breaks (default)

```bash
python scripts/ocr.py note.jpg
```

The output preserves the line breaks in the image: each visible line becomes one line of text. Use this mode for photos, notes and receipts.

## 2. Convert a whole document to Markdown

```bash
python scripts/ocr.py page.png --task markdown
```

This mode joins sentences split by line wrapping, marks headings with `#` and converts tables to Markdown tables. Use it for printed documents and book pages.

**Why there are two modes:** A faithful transcription and a formatted document serve different purposes. For a transcription, keeping the original line breaks makes it easy to check each line against the image. For a formatted document, those line breaks can interrupt the flow of the text.

## 3. Use the Python API

```python
import cv2
from sikadeer_ocr import load, read

model, charset = load("OpenFormosa/sikadeer-ocr")
img = cv2.cvtColor(cv2.imread("page.png"), cv2.COLOR_BGR2RGB)   # 模型要 RGB

r = read(model, charset, img, task="markdown")
print(r["text"])
print(r["stop"])     # eos = 正常結束；cap = 到達長度上限；loop = 偵測到重複並截斷
```

The model expects an RGB image. The `stop` value is `eos` for normal completion, `cap` when the output reaches its length limit, or `loop` if the model detects repetition and cuts it off.

## 4. Three habits for more accurate results

1. **Crop the image.** Give the model only the area you want to read. Smaller crops with less text tend to be more accurate.
2. **Make sure the text is large enough.** Aim for at least 30 pixels of height per text line. The model resizes the image so its longest side is 1280 pixels, which makes small text on a large full-page image even smaller.
3. **Check `stop`.** A value other than `eos` means the output was cut short. Crop the image to a smaller area and try again.

**Why there is an output length limit:** Generative OCR sometimes repeats the same text. The model sets a reasonable output length based on the image size, stops when it reaches that limit and removes any repeated text at the end.

## 5. Read vertical text

The model can read vertical book pages directly. It reads columns from right to left and reads each column from top to bottom. Accuracy is lower than for horizontal text, so check important content by hand.

Next: [Tutorial 3: Forms, JSON and instructions](03-forms-and-instructions.en.md)
