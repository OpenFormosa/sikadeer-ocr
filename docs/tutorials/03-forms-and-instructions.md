# 教學 3：表單、JSON 與指令

**這一步的目標：** 把表單直接變成可以存進資料庫的 JSON，並學會用一句話只讀需要的欄位。

## 1. 表單欄位：`--task kv`

```bash
python scripts/ocr.py form.jpg --task kv
```

```json
{"schema_version":"twocr_v1","title":"社區活動報名表",
 "fields":[{"key":"姓名","value":"王小明","source":"unknown","bbox":[212,120,480,160]},
           {"key":"電話","value":"0912-345-678","source":"unknown","bbox":[212,170,520,210]}]}
```

- `source`：`handwritten`（手寫）、`printed`（印刷）、`mixed`、`stamp`（印章）、`unknown`。目前的版本判斷不可靠，所以一律輸出 `unknown`。核對不上的值會標成 `⟦值|?⟧`，請對照原圖確認。
- `bbox`：`[x0, y0, x1, y1]`，0 到 999 的相對座標。乘上圖片寬高再除以 999，就是像素位置。

**為什麼用相對座標：** 同一張表單掃描成不同解析度，座標仍然一樣，後續程式不用改。

## 2. 文字區塊與位置：`--task json`

```bash
python scripts/ocr.py page.png --task json
```

每個區塊有類型（標題、段落、表格、印章、簽名等）、手寫或印刷、位置與文字，依閱讀順序排列。

## 3. 解析與驗證輸出

```python
from sikadeer_ocr.tasks import parse_structured

obj, status = parse_structured("kv", r["text"])
# status: valid = 完全符合格式；repaired = 輸出被截斷，已去掉最後不完整的一筆；invalid = 無法解析
```

**為什麼要 `repaired`：** 長表單偶爾會在最後一筆被截斷。與其整份丟掉，不如保留前面完整的欄位，並告訴你少了尾巴。

## 4. 用一句話下指令：`--ask`

```bash
python scripts/ocr.py form.jpg --ask "電話欄寫了什麼？"
python scripts/ocr.py form.jpg --ask "只讀手寫的部分"
python scripts/ocr.py receipt.jpg --ask "總金額是多少？只回答數字"
```

**什麼時候不要用：** 自由指令比固定任務不穩定。要批次處理大量表單時，用 `--task kv` 再自己挑欄位，結果比較一致。

## 5. 表單的實用流程

1. 先用 `--task kv` 讀整張表，拿到每個欄位的位置。
2. 對重要欄位（電話、身分證字號），依 `bbox` 裁下來，再用 `--line` 讀一次（見教學 4）。
3. 兩次結果不同，或 `--line` 標出不確定的字時，交給人工確認。

下一步：[教學 4：整頁、批次與人工核對](04-page-batch-review.md)
