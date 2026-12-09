# Tutorial 3: Forms, JSON and instructions

**Goal:** Turn a form into JSON you can store in a database, and use a one-sentence instruction to read only the fields you need.

## 1. Extract form fields: `--task kv`

```bash
python scripts/ocr.py form.jpg --task kv
```

```json
{"schema_version":"twocr_v1","title":"社區活動報名表",
 "fields":[{"key":"姓名","value":"王小明","source":"unknown","bbox":[212,120,480,160]},
           {"key":"電話","value":"0912-345-678","source":"unknown","bbox":[212,170,520,210]}]}
```

- `source`: `handwritten`, `printed`, `mixed`, `stamp` (a seal or stamp), or `unknown`. The current version does not classify this reliably, so it always outputs `unknown`. Values that could not be verified are marked as `⟦值|?⟧`, where the first part is the value. Check those values against the source image.
- `bbox`: `[x0, y0, x1, y1]` in relative coordinates from 0 to 999. To convert to pixels, multiply each x coordinate by the image width and each y coordinate by the image height, then divide by 999.

**Why use relative coordinates:** If you scan the same form at different resolutions, the coordinates stay the same and your downstream code doesn't need to change.

## 2. Get text blocks and their positions: `--task json`

```bash
python scripts/ocr.py page.png --task json
```

Each block includes its type (heading, paragraph, table, stamp, signature, and so on), whether the text is handwritten or printed, its position, and its text. The blocks are listed in reading order.

## 3. Parse and validate the output

```python
from sikadeer_ocr.tasks import parse_structured

obj, status = parse_structured("kv", r["text"])
# status: valid = 完全符合格式；repaired = 輸出被截斷，已去掉最後不完整的一筆；invalid = 無法解析
```

A `status` of `valid` means the output fully matches the expected format. `repaired` means the output was cut short and the last incomplete entry was removed. `invalid` means the output could not be parsed.

**Why return `repaired`:** A long form can occasionally be cut off partway through its final entry. Rather than discard the entire form, the parser keeps the complete fields and tells you the output is incomplete.

## 4. Give a one-sentence instruction: `--ask`

```bash
python scripts/ocr.py form.jpg --ask "電話欄寫了什麼？"
python scripts/ocr.py form.jpg --ask "只讀手寫的部分"
python scripts/ocr.py receipt.jpg --ask "總金額是多少？只回答數字"
```

These prompts ask, in order: “What is written in the phone field?”, “Read only the handwritten parts,” and “What is the total amount? Answer with numbers only.”

**When not to use it:** Free-form instructions are less reliable than predefined tasks. For large batches of forms, use `--task kv` and select the fields you need from the output for more consistent results.

## 5. A practical workflow for forms

1. Read the whole form with `--task kv` to get each field's position.
2. For important fields, such as phone numbers or national ID numbers, crop the image to each field's `bbox` and read it again with `--line` (see Tutorial 4).
3. If the two results disagree or `--line` flags uncertain characters, have a person check the result.

Next: [Tutorial 4: Full-page OCR, batch processing and human review](04-page-batch-review.en.md) (in Chinese)
