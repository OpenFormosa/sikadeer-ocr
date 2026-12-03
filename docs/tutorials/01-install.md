# 教學 1：安裝與第一張圖

**這一步的目標：** 在你的電腦上讀出第一張圖，確認環境沒問題。大約 10 分鐘。

## 1. 申請下載權限

模型採申請制。到 [模型頁](https://huggingface.co/OpenFormosa/sikadeer-ocr) 填表並按「同意並申請」，系統會自動核准。

**為什麼要申請：** 申請表只用來讓使用者知道可接受使用政策，以及在發現安全問題時聯絡你。授權仍是 Apache 2.0。

## 2. 安裝

```bash
git clone https://github.com/OpenFormosa/sikadeer-ocr && cd sikadeer-ocr
python -m venv .venv && source .venv/bin/activate     # Windows：.venv\Scripts\activate
pip install -r requirements.txt
huggingface-cli login                                  # 貼上你的 Hugging Face token
```

有 NVIDIA GPU 時，再裝 Mamba 加速元件：

```bash
pip install mamba-ssm causal-conv1d --no-build-isolation
```

我們實測可用的組合是 `torch==2.11.0`（CUDA 13.0）、`mamba-ssm==2.3.2.post1`、`causal-conv1d==1.6.2.post1`。較新的 PyTorch 可能編譯不過 `mamba-ssm`，遇到編譯錯誤時請先裝這組版本。

**為什麼是選用的：** 解碼器 Barbet 有幾層是 Mamba2。沒有這個元件時，程式會改用純 PyTorch 的寫法，結果一樣，只是比較慢。

## 3. 讀第一張圖

```bash
python scripts/ocr.py examples/handwriting_line.jpg
```

第一次會下載約 2.5 GB 的權重（BF16），之後就不用再下載。成功時會看到：

```
[model loaded on cuda:0 in 12s]
== examples/handwriting_line.jpg [0.4s]
王小明明天下午三點到臺北車站
```

`examples/answers.txt` 有每張範例圖的正確答案，可以對照。

## 4. 確認安裝（不需要下載權重）

```bash
pip install pytest
python -m pytest tests -q
```

測試會建一個很小的隨機模型，把讀圖、表單、整頁、微調、評測都跑一次。全部通過代表程式碼與套件版本相容。

## 常見問題

| 狀況 | 原因與做法 |
| --- | --- |
| `401` 或 `GatedRepoError` | 還沒申請或沒登入。完成第 1 步與 `huggingface-cli login`。 |
| 載入很慢、一張圖要好幾分鐘 | 在 CPU 上執行。可用 GPU，或先把圖裁小。 |
| `mamba-ssm` 編譯失敗 | 可以略過，程式仍能執行。 |
| 記憶體不足 | 至少需要約 6 GB 記憶體。 |

下一步：[教學 2：讀文字與文件](02-read.md)
