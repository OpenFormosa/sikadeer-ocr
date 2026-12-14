<!-- 草稿：Eric 審閱前不得公開。標 [待確認] 的地方都要 Eric 決定。 -->

<p align="center"><img src="assets/banner.png" alt="SikaDeer-OCR 梅花鹿" width="100%"></p>

# SikaDeer-OCR

SikaDeer-OCR 是讀得懂臺灣手寫字與印刷文件的開源文字辨識模型，給需要把紙本表單、筆記與文件變成資料的人使用。它只有 12 億參數，在 30 份真人手寫表單上，欄位完全正確的比例是 84.6 %，和大它 20 倍以上的通用模型（Qwen3.8-27B，85.9 %）差不多。

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache%202.0-0b6b50?style=flat-square" alt="License: Apache 2.0"></a>
  <a href="https://huggingface.co/OpenFormosa/sikadeer-ocr"><img src="https://img.shields.io/badge/Hugging%20Face-model-154f83?style=flat-square" alt="Hugging Face"></a>
  <a href="https://ocr.openformosa.com/"><img src="https://img.shields.io/badge/demo-try%20it-c64332?style=flat-square" alt="Demo"></a>
  <img src="https://img.shields.io/badge/python-3.10%E2%80%933.13-64584c?style=flat-square" alt="Python 3.10 to 3.13">
  <a href="https://discord.gg/N4YnrjjcW7"><img src="https://img.shields.io/badge/Discord-join-17120d?style=flat-square" alt="Discord"></a>
</p>

<p align="center"><b>繁體中文</b> · <a href="README.en.md">English</a></p>

<p align="center">
  <a href="https://ocr.openformosa.com/">線上試用</a> · <a href="https://huggingface.co/OpenFormosa/sikadeer-ocr">模型</a> · <a href="docs/">文件</a> · <a href="https://openformosa.com/community/">社群</a>
</p>

## 為什麼做這個

一張社區活動報名表上，電話寫成「0912-345-678」，姓名是潦草的「王小明」。通用的開源 OCR 常把潦草的繁體字讀成語意通順、但紙上沒寫的字，而且不會告訴你它不確定。
SikaDeer-OCR 為臺灣的字訓練，並用第二個只看字形的辨識器逐行複查。兩者不一致的地方會被標出來，人工只需要看那幾個字。
梅花鹿是臺灣特有亞種，身上的白色斑點像一頁頁等著被讀出來的字。

## 快速開始

1. 在 [模型頁](https://huggingface.co/OpenFormosa/sikadeer-ocr) 按「同意並申請」，然後安裝：

   ```bash
   git clone https://github.com/OpenFormosa/sikadeer-ocr && cd sikadeer-ocr
   pip install -r requirements.txt
   huggingface-cli login
   ```

2. 讀一張範例圖：

   ```bash
   python scripts/ocr.py examples/handwriting_line.jpg
   ```

3. 第一次執行會下載約 2.5 GB 的權重。成功時會看到 `王小明明天下午三點到臺北車站`。

## 安裝

| 項目 | 需求 |
| --- | --- |
| Python | 3.10 到 3.13 |
| 作業系統 | Linux、macOS、Windows |
| 硬體 | 建議 NVIDIA GPU（8 GB 以上記憶體）；CPU 與 Apple Silicon 也能跑，但較慢 |
| 記憶體與硬碟 | 約 6 GB 記憶體、3 GB 硬碟 |

有 NVIDIA GPU 時，另外安裝 Mamba 加速元件（裝不起來也能跑，只是比較慢）：

```bash
pip install -e ".[gpu]" --no-build-isolation
```

我們實測可用的組合是 `torch==2.11.0`（CUDA 13.0）、`mamba-ssm==2.3.2.post1`、`causal-conv1d==1.6.2.post1`。較新的 PyTorch 可能編譯不過 `mamba-ssm`，遇到編譯錯誤時請先裝這組版本。

## 使用範例

### 讀出圖上所有文字

照片、筆記、單據最常用這個。

```bash
python scripts/ocr.py photo.jpg
```

### 表單欄位整理成 JSON

```bash
python scripts/ocr.py form.jpg --task kv
```

```json
{"schema_version":"twocr_v1","fields":[{"key":"姓名","value":"王小明","source":"handwritten","bbox":[212,120,480,160]}, …]}
```

### 只讀一行，並讓第二個辨識器複查

已經裁好一個欄位或一行字時用。不一致的地方會標成 `⟦解碼器|CTC⟧`。

```bash
python scripts/ocr.py phone_field.jpg --line
```

### 整頁文件：逐行讀，不確定處標出來

```bash
python scripts/ocr.py page.png --page
```

模型看圖時長邊最多 1280 像素，整頁縮下去字會太小。`--page` 會在原始解析度上逐行讀，並把兩個辨識器意見不同的地方標成 `⟦解碼器|CTC⟧`。它只適合白底的印刷文件；招牌、照片與手寫照片請用預設模式。

### 用一句話下指令

```bash
python scripts/ocr.py form.jpg --ask "電話欄寫了什麼？"
```

### 多張圖，結果存檔

```bash
python scripts/ocr.py a.jpg b.jpg c.jpg --out results.json
```

## 效果

| 系統 | 參數量 | 手寫表單欄位完全正確 ↑ |
| --- | ---: | ---: |
| Qwen3.8-27B | 27B | 85.9 % |
| **SikaDeer-OCR** | **1.2B** | **84.6 %** |
| Qwen3.5-4B | 4B | 78.7 % |
| Chandra OCR 2 | 5.3B | 73.6 % |
| GLM-OCR | 1.3B | 59.5 % |
| Qwen3.5-0.8B | 0.8B | 56.2 % |
| PaddleOCR-VL | 0.96B | 51.8 % |

**怎麼讀這些數字：** 100 個手寫欄位，SikaDeer-OCR 約有 85 個一字不差。

**公開測試（任何人都能重現）：** 臺灣法規 30 頁，字元錯誤率 **0.12 %**（扣除頁首圖示；計入為 7.9 %）；美國 NIST 英文文件 10 頁，**6.7 %**（中位數 3.8 %）。沒有被複查標記的行，錯誤率約 0.05 %。測試頁與評分程式在 [`eval/`](eval/)。

測試集是 30 份真人填寫的手寫表單，每份 13 個手寫欄位，屬內部測試集，因含個人資料不公開。各類文字（印刷、直排、招牌、手寫數字）的結果見 [模型卡](https://huggingface.co/OpenFormosa/sikadeer-ocr) 與 [使用報告](docs/USAGE_REPORT.md)。

## 文件

- [使用報告：一般讀者版](docs/USAGE_REPORT.md)
- [教學 1：安裝與第一張圖](docs/tutorials/01-install.md)
- [教學 2：讀文字與文件](docs/tutorials/02-read.md)
- [教學 3：表單、JSON 與指令](docs/tutorials/03-forms-and-instructions.md)
- [教學 4：整頁、批次與人工核對](docs/tutorials/04-page-batch-review.md)
- [教學 5：用自己的資料微調](docs/tutorials/05-finetune.md)

## 限制

- 目錄頁的點線會先拿掉再讀，再補回，點的數目不一定和原文相同；沒看過的專有名詞可能讀成相近的字，通常會被標記。
- 整頁印刷文件請用 `--page`、`--task markdown` 或 `--task json`，這三種都逐行讀。預設模式是整張一次讀，大張文件請先裁切。`--page` 不適合招牌與照片。
- 直排書頁與街景照片比印刷文件弱，每 100 字約錯 10 到 17 字。直排可能排錯欄的順序，或重複輸出部分文字（[#3](https://github.com/OpenFormosa/sikadeer-ocr/issues/3) 例 9），請人工核對。
- 不支援注音符號與聲調符號：訓練資料幾乎沒有注音，含注音的課本、練習卡或童書，注音會漏讀或讀錯（#3 例 3）。
- 形近字可能讀錯而不被標記，例如「園」讀成「邑」；英文細節可能少一個字母、多一個字母，或把底線讀成空格（#3 例 1、2、8）。
- 寫錯的字會照寫，劃掉的字不輸出。
- 表格、印章、簽名與勾選框不做逐行複查。
- 自由指令比固定任務不穩定。問到表單上有的欄位時，會直接回傳 `--task kv` 核對過的值。
- 表單請用 `--task kv`；核對不上的值會標成 `⟦值|?⟧`。
- 輸出裡的 `source`（手寫或印刷）目前一律是 `unknown`。
- 沒有測過簡體字、日文、手寫英文長文與古籍。
- 結果要寫進醫療、法律、金融或戶政紀錄前，必須人工核對。

## 參與貢獻

OpenFormosa 是社群專案，每個人都可以是貢獻者。

- 討論與提問：[Discord](https://discord.gg/N4YnrjjcW7) 或 [社群頁](https://openformosa.com/community/)
- 回報讀錯的例子：[Issues](../../issues)。圖片若含個人資料，請先遮掉。
- 送出修改：請先讀 [CONTRIBUTING.md](CONTRIBUTING.md)
- 一般聯絡：<hello@openformosa.com>
- 安全問題：<security@openformosa.com>（請不要公開發 issue）
- 行為準則：[CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md)，回報請寄 <conduct@openformosa.com>

## 授權

本 repository 的程式碼與文件以 [Apache License 2.0](LICENSE) 釋出，© 2026 OpenFormosa contributors。

模型權重同樣以 Apache License 2.0 釋出。

## 致謝

致謝請見 [OpenFormosa 官網致謝區](https://openformosa.com/community/#thanks)。

## 引用

```bibtex
@misc{openformosasikadeer2026,
  title  = {SikaDeer-OCR: Traditional Chinese Handwriting and Document OCR for Taiwan},
  author = {OpenFormosa contributors},
  year   = {2026},
  url    = {https://github.com/OpenFormosa/sikadeer-ocr}
}
```
