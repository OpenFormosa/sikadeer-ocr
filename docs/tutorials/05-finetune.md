# 教學 5：用自己的資料微調

**這一步的目標：** 用幾百到幾千張你自己的圖，讓模型更會讀你的表單格式或筆跡。

## 1. 什麼時候需要微調

先用 `scripts/evaluate.py` 量現在的錯誤率。如果某一類圖（例如固定格式的申請表）錯得特別多，才需要微調。只有少數幾張讀錯，通常裁切或改用 `--line` 就能解決。

## 2. 準備資料

每張圖一行 JSON：

```json
{"image": "forms/0001.jpg", "task": "text", "target": "王小明"}
{"image": "forms/0002.jpg", "task": "kv", "target": "{\"schema_version\":\"twocr_v1\",\"fields\":[{\"key\":\"電話\",\"value\":\"0912-345-678\",\"source\":\"handwritten\",\"bbox\":[212,170,520,210]}]}"}
{"image": "forms/0003.jpg", "prompt": "只讀電話欄", "target": "0912-345-678"}
{"image": "lines/0004.jpg", "task": "text", "target": "0912-345-678", "line": true}
```

- `task` 是 text、markdown、json、kv 之一；`prompt` 是自由指令，有 `prompt` 時就不看 `task`。
- `line: true` 表示這張圖只有一行字。它也會用來訓練 CTC 複查頭。
- 參考答案要**照紙上寫的**，包括寫錯的字。
- 另外切出驗證集，至少 50 張，不要和訓練集重複。

**處理個人資料：** 請確認你有權利使用這些圖。訓練完的模型可能記住部分內容，含個人資料的微調模型不要公開。

## 3. 開始訓練

```bash
python scripts/finetune.py --train train.jsonl --valid valid.jsonl --image-root data/ --out runs/my_forms
```

預設設定與理由：

| 設定 | 預設 | 為什麼 |
| --- | --- | --- |
| 視覺編碼器 | 凍結 | 它已經會看筆畫；少量資料很快就會把它練壞。資料超過一萬張再加 `--train-encoder`。 |
| 學習率 | 2e-5，cosine，前 5 % 暖身 | 小幅修正，不忘掉原本的能力 |
| CTC 權重 | 0.3 | 讓複查頭也學到你的字，但以解碼器為主 |
| 每批大小 | 依像素數自動決定（`--max-pixels`） | 大小不同的圖混在一起時，記憶體用量穩定 |
| 輪數 | 3 | 每 200 步評估一次，只留驗證 CER 最低的版本 |

GPU 記憶體不夠時：降低 `--max-pixels`、加 `--grad-accum 4`，或加 `--grad-checkpoint`。

## 4. 評估與使用

```bash
python scripts/evaluate.py --data test.jsonl --image-root data/ --model runs/my_forms/best
python scripts/ocr.py new_form.jpg --model runs/my_forms/best --task kv
```

`runs/my_forms/best` 的格式和官方下載的一樣，所有指令都能直接用。請一定比較微調前後在**同一份測試集**上的 CER，並看一下其他類型的圖有沒有變差。

## 5. 分享你的成果

如果你的資料可以公開，歡迎到 [Discord](https://discord.gg/N4YnrjjcW7) 分享。社群會一起整理成大家都能用的評測集。
