# 公開評測：印刷文件 40 頁

用公開文件測 SikaDeer-OCR 的印刷文字辨識：

- 中文：全國法規資料庫，10 部法規各取前 3 頁，共 30 頁。
- 英文：美國 NIST 出版品 4 份，共 10 頁。

各頁的來源網址、頁碼與授權說明列在 `pages.csv`。這個資料夾只放腳本，不放 PDF 或圖片，要用下面的步驟自己下載。

答案是同一頁 PDF 的文字層（PyMuPDF `page.get_text()`），不是人工標註，所以會有以下差異：

- 法規頁首的 logo 是圖片，裡面的「全國法規資料庫 / Laws & Regulations Database…」不在文字層。模型讀出這段字，會被算成多出來的字。
- NIST 目錄頁的點線（`.....`）在文字層裡。

## 1. 下載與轉圖

```bash
pip install pymupdf rapidfuzz
python eval/fetch_public.py --out eval/data
```

會產生以下內容：

- `eval/data/pages/`：200 dpi 的 PNG
- `eval/data/pages_masked/`：法規頁把頁首 logo 塗白的版本
- `eval/data/gt/`：答案

法規 PDF 由網站即時產生，條文修正後內容就會變。檔案和我們評測時的版本不同時，程式會印出提示，這時分數也可能不一樣。

## 2. 跑辨識

```bash
python scripts/ocr.py eval/data/pages/*.png --page --out eval/page.json   # 逐行讀（建議）
python scripts/ocr.py eval/data/pages/*.png --out eval/text.json          # 預設：整張讀
```

## 3. 算分

```bash
python eval/score.py --pred eval/page.json --gt eval/data/gt --by-page
python eval/score.py --pred eval/page.json --gt eval/data/gt --mask-header
```

CER 的算法：先做 NFKC 正規化（全形轉半形），再去掉所有空白，最後用編輯距離除以答案字數。請用 `--out` 存的 JSON 計分，它取的是結果的 `text` 欄位。如果改用印在畫面上、含 `⟦解碼器|CTC⟧` 標記的文字，score.py 會取解碼器那側；但解碼器失控後改用 CTC 的那幾行會因此不同，分數可能略高。

`--mask-header` 會從法規頁的預測中刪掉頁首 logo 的字。另一個做法是改跑 `pages_masked/` 的圖，結果相近。

## 參考結果（2026-12-03，bf16，`--page`）

| 資料 | CER | 中位數 |
|---|---|---|
| 法規 30 頁 | 7.94% | 8.04% |
| 法規 30 頁（`--mask-header`） | 0.12% | 0.00% |
| 法規 30 頁（跑 `pages_masked/` 的圖） | 0.12% | 0.00% |
| NIST 10 頁 | 23.8% | 8.0% |

法規頁的 CER 幾乎全來自頁首 logo 的字。NIST 的平均是被 3 張目錄頁拉高的。
