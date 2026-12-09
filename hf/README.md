---
language:
- zh
- en
language_bcp47:
- zh-Hant-TW
license: apache-2.0
pipeline_tag: image-to-text
library_name: pytorch
tags:
- ocr
- ctc
- onnx
- on-device
- browser
- traditional-chinese
- open-formosa
base_model: OpenFormosa/sikadeer-ocr
extra_gated_heading: "申請使用 SikaDeer-Flash-OCR / Request access to SikaDeer-Flash-OCR"
extra_gated_description: >-
  填寫後即可下載。我們只用這些資料管理存取、處理濫用回報與寄送安全通知，
  不用於行銷，也不提供給第三方。詳見 https://openformosa.com/privacy/ 。
  We only use this information to manage access, handle misuse reports, and
  send security notices. See https://openformosa.com/privacy/ .
  可接受使用政策 / Acceptable Use Policy: https://openformosa.com/acceptable-use/
extra_gated_button_content: "同意並申請 / Agree and request access"
extra_gated_fields:
  姓名或稱呼 / Name: text
  所屬單位（無可填 none）/ Affiliation (none if not applicable): text
  國家或地區 / Country: country
  預期用途 / Intended use:
    type: select
    options:
      - 學術研究 / Research
      - 教育 / Education
      - 個人專案 / Personal project
      - 商業產品或服務 / Commercial
      - 公部門 / Public sector
      - label: 其他 / Other
        value: other
  我同意 OpenFormosa 可接受使用政策 / I agree to the OpenFormosa Acceptable Use Policy: checkbox
  我已閱讀隱私權政策中關於模型存取申請的告知事項 / I have read the privacy notice for access requests: checkbox
---

# SikaDeer-Flash-OCR

SikaDeer-Flash-OCR 是 [SikaDeer-OCR](https://github.com/OpenFormosa/sikadeer-ocr) 的小型版。它只保留視覺編碼器和 CTC 頭，拿掉投影層和 Barbet 解碼器。參數量從 12.2 億降到約 9,500 萬，大約是原本的 1/13。int8 版約 130 MB，可以直接在瀏覽器裡跑。

<p align="center">
  <a href="https://github.com/OpenFormosa/sikadeer-flash-ocr/blob/main/LICENSE"><img src="https://img.shields.io/badge/license-Apache%202.0-0b6b50?style=flat-square" alt="License: Apache 2.0"></a>
  <a href="https://huggingface.co/OpenFormosa/sikadeer-flash-ocr"><img src="https://img.shields.io/badge/Hugging%20Face-model-154f83?style=flat-square" alt="Hugging Face"></a>
  <img src="https://img.shields.io/badge/python-3.10%2B-64584c?style=flat-square" alt="Python 3.10 or later">
  <a href="https://discord.gg/N4YnrjjcW7"><img src="https://img.shields.io/badge/Discord-join-17120d?style=flat-square" alt="Discord"></a>
</p>

<p align="center"><b>繁體中文</b> · <a href="https://github.com/OpenFormosa/sikadeer-flash-ocr/blob/main/README.en.md">English</a></p>

> 從這個頁面下載需先填寫申請表並同意[可接受使用政策](https://openformosa.com/acceptable-use/)，送出後自動核准。申請表只用於知情同意與安全通知；權重依 Apache 2.0 授權。程式碼、網頁版與微調工具在 [GitHub](https://github.com/OpenFormosa/sikadeer-flash-ocr)。

檔案：根目錄是 fp32 的 `model.safetensors`（380 MB），`bf16/` 是半精度版（190 MB），`onnx/flash.int8.onnx` 是網頁與 CPU 用的 int8 ONNX（130 MB）；三者共用 `charset.json`。


## 為什麼做這個

完整版 SikaDeer-OCR 能讀手寫、能把表單轉成 JSON，也能照一句話的指示找欄位。不過它要載入 11 億參數的解碼器，需要 GPU。很多情境其實只需要把印刷文字讀出來，例如掃描的公文、法規、論文或說明書。

完整版本來就有兩個辨識器。解碼器會「寫句子」，CTC 頭只「看字形」，用來逐行複查解碼器。我們把 CTC 這條路徑單獨切出來，切行用傳統影像處理，完全不需要解碼器。Flash 讀出的每一行，和完整版的 CTC 複查結果完全相同，匯出腳本會逐一比對。

結果比我們預期好。在公開的印刷文件上，只用 CTC 的錯誤率接近完整版：法規頁 0.32%（完整版 0.12%），英文 NIST 文件 6.37%（完整版 6.69%）。代價是功能：Flash 只會逐行讀出純文字，而且不適合手寫照片與街景。

## 快速開始

**不想安裝**：直接開 [openformosa.com/try/flash-ocr](https://openformosa.com/try/flash-ocr/)。圖片不會離開你的電腦。

**用 Python**：

1. 安裝：

   ```bash
   git clone https://github.com/OpenFormosa/sikadeer-flash-ocr && cd sikadeer-flash-ocr
   pip install -e .
   ```

2. 讀一張圖。第一次執行會從 Hugging Face 下載約 380 MB 的權重，需要先在模型頁填寫申請表，送出後自動核准：

   ```python
   import cv2
   from sikadeer_flash import SikaDeerFlash

   ocr = SikaDeerFlash.from_pretrained("OpenFormosa/sikadeer-flash-ocr")
   img = cv2.cvtColor(cv2.imread("page.png"), cv2.COLOR_BGR2RGB)
   print(ocr.read(img)["text"])
   ```

3. 畫面會印出整頁文字。區塊之間空一行。

## 安裝

| 項目 | 需求 |
| --- | --- |
| Python | 3.10 以上 |
| 作業系統 | Linux、macOS（Windows 尚未測試） |
| 硬體 | CPU 就夠。int8 ONNX、4 執行緒，一頁約 1.8 秒；有 GPU 一頁約 0.13 秒 |
| 磁碟 | 權重 380 MB（fp32）；bf16 版 190 MB；int8 ONNX 130 MB |

只需要 PyTorch、safetensors 和 OpenCV，不需要 transformers。

## 使用範例

### 只讀一行

```python
ocr.read_line(line_img)                       # 橫書
ocr.read_line(line_img, vertical=True)        # 直書，由上往下
```

### 一次讀很多行，附上每個字的把握程度

```python
for text, conf in ocr.read_lines([a, b, c]):
    print(text, min(conf, default=1.0))
```

`conf` 是每個字的機率。低於 0.5 的字值得人工再看一眼，網頁版會用黃色標出來。

### 整頁的版面資訊

```python
r = ocr.read(img)
for block in r["blocks"]:
    for line in block["lines"]:
        print(line["bbox"], line["text"])
```

`bbox` 是像素座標 `[x0, y0, x1, y1]`。目錄頁的點線（`......`）不讀，用數的再補回去。

## 效果

錯誤率（CER）是每 100 個字錯幾個，越低越好。測試頁、評分程式和 SikaDeer-OCR 相同（[eval/](https://github.com/OpenFormosa/sikadeer-flash-ocr/blob/main/eval/)）：全國法規資料庫 10 部法規各取前 3 頁，以及美國 NIST 出版品 4 份共 10 頁，200 dpi，答案是 PDF 的文字層。

| 測試 | 頁數 | Flash ↓ | 完整版 SikaDeer-OCR ↓ |
| --- | ---: | ---: | ---: |
| 法規（遮掉頁首 logo） | 30 | 0.32 | 0.12 |
| NIST 英文 | 10 | 6.37 | 6.69 |
| NIST 英文，去掉 3 張目錄頁 | 7 | 3.49 | 3.44 |

- 法規頁 Flash 多出來的錯，大多是罕見字，例如「僱」常被漏掉，「劾」讀成「刻」。這些字都在字表裡，只是 CTC 頭沒有語言知識，完整版靠解碼器補回來。
- 英文和數字本來就是 CTC 讀得比較準。完整版遇到兩邊不一致時，英數字也改用 CTC 的讀法。
- NIST 剩下的錯，主要來自目錄頁的點線數量、字表裡沒有的彎引號（“ ” ’ – •），以及版面順序。

| 項目 | Flash | 完整版 |
| --- | ---: | ---: |
| 參數量 | 9,500 萬 | 12.2 億 |
| 權重檔 | 380 MB（bf16 190 MB；int8 ONNX 130 MB） | 2.4 GB（bf16） |
| GPU，每頁 | 0.13 秒 | 4.4 秒 |
| CPU 4 執行緒，每頁（int8 ONNX） | 1.8 秒 | — |

速度是 40 頁評測頁的平均，含切行，不含載入模型。

## 量化與網頁版

`scripts/export_onnx.py` 把模型匯出成 ONNX，可選 int8 或 int4。int8 錯誤率和 fp32 幾乎相同。

| 版本 | 檔案 | 法規 ↓ | NIST ↓ |
| --- | ---: | ---: | ---: |
| PyTorch fp32 | 380 MB | 0.31 | 6.39 |
| ONNX fp32 | 380 MB | 0.31 | 6.38 |
| **ONNX int8** | **130 MB** | **0.33** | **6.37** |

```bash
pip install -e ".[export]"
python scripts/export_onnx.py --model OpenFormosa/sikadeer-flash-ocr --out web/ --quantize int8 --check-image line.png
python scripts/evaluate.py eval/data/pages/*.png --onnx web/flash.int8.onnx --out eval/flash.int8.json
```

int8 只量化矩陣乘法，卷積保持 fp32（onnxruntime-web 沒有 ConvInteger）。

瀏覽器版在 [web/](https://github.com/OpenFormosa/sikadeer-flash-ocr/blob/main/web/)。切行程式 [web/segment.js](https://github.com/OpenFormosa/sikadeer-flash-ocr/blob/main/web/segment.js) 是 [segment.py](https://github.com/OpenFormosa/sikadeer-flash-ocr/blob/main/src/sikadeer_flash/segment.py) 的逐行移植，不需要 OpenCV。測試會確認兩邊切出的區塊、行與裁切大小完全相同。

## 用自己的資料微調

Flash 只有 CTC 損失，一張小 GPU 就能微調。資料是一行一張的裁切圖：

```bash
python scripts/finetune.py --model OpenFormosa/sikadeer-flash-ocr \
    --train lines/train.jsonl --dev lines/dev.jsonl --out runs/my-flash --train-part all
```

每行資料是 `{"image": "crops/0001.png", "text": "第一條　本法所稱", "vertical": false}`。`--train-part` 決定調哪些參數：`head` 只調 CTC 頭，適合新字型；`top` 多調最後 4 層；`all` 全部。字表（13,244 字）不會改變，所以微調後的模型一樣可以匯出成網頁版。字表以外的字無法學會，腳本會列出被略過的數量。

適合微調的情境：

| 情境 | 建議準備的資料 |
| --- | --- |
| 自家文件或表格 | 固定字型、常見欄位名稱、公司或產品名 |
| 古籍、舊公文 | 直書、舊字形、掃描雜訊 |
| 印刷品質差的單據 | 熱感紙、點陣印表機、模糊或歪斜 |

## 限制

- 只輸出純文字。表單轉 JSON、Markdown、照指示找欄位，請用完整版 SikaDeer-OCR。
- 不適合手寫照片與街景招牌。傳統切行法在這類圖上會切出很多不是文字的碎塊，Flash 會讀出雜訊。完整版會改用解碼器整張讀。
- 罕見字比完整版容易漏讀或讀錯。
- 字表以外的符號讀不出來，例如「※」和英文彎引號。
- 公文、合約、醫療或法律文件，請人工校對。

## 參與貢獻

OpenFormosa 是社群專案，每個人都可以是貢獻者。

- 討論與提問：[Discord](https://discord.gg/N4YnrjjcW7) 或 [社群頁](https://openformosa.com/community/)
- 回報問題：[Issues](https://github.com/OpenFormosa/sikadeer-flash-ocr/issues)。請用文字描述錯誤，不要上傳含個資的圖片。
- 送出修改：請先讀 [CONTRIBUTING.md](https://github.com/OpenFormosa/sikadeer-flash-ocr/blob/main/CONTRIBUTING.md)
- 一般聯絡：<hello@openformosa.com>；安全問題：<security@openformosa.com>

## 授權

程式碼、文件與模型權重都以 [Apache License 2.0](https://github.com/OpenFormosa/sikadeer-flash-ocr/blob/main/LICENSE) 釋出，© 2026 OpenFormosa contributors。

## 致謝

致謝請見 [OpenFormosa 官網致謝區](https://openformosa.com/community/#thanks)。

## 引用

```bibtex
@misc{openformosasikadeerflash2026,
  title  = {{SikaDeer-Flash-OCR}: A Small CTC Text Recognizer for Traditional Chinese that Runs in the Browser},
  author = {{OpenFormosa contributors}},
  year   = {2026},
  url    = {https://github.com/OpenFormosa/sikadeer-flash-ocr}
}
```
