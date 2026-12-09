# 網頁版

`index.html` 在瀏覽器裡跑 SikaDeer-Flash-OCR（onnxruntime-web，WASM）。圖片不離開使用者的電腦。

- `segment.js`：找區塊、切行、找目錄點線、擦掉表格線。是 `src/sikadeer_flash/segment.py` 的逐行移植，不需要 OpenCV。
- `prep.js`：把一行縮放到模型要的大小（和 `cv2.resize` 的 INTER_AREA／INTER_CUBIC 相同算法，差距最多 1 個灰階），補白到 32 的倍數，以及 greedy CTC。

步驟：

1. 匯出：`python scripts/export_onnx.py --model <Flash 資料夾> --out web/ --quantize int8`。會同時寫出 `charset.json`。
2. 靜態主機單檔上限 25 MB 時，切檔：`split -b 20m web/flash.int8.onnx web/flash.int8.part.`，再寫 `web/flash.int8.json`：`{"parts": ["flash.int8.part.aa", "flash.int8.part.ab", ...]}`，用 `index.html?model=flash.int8.json` 開啟。
3. 任何靜態伺服器都能開，例如 `python -m http.server -d web`。

多執行緒：WebAssembly 要在 cross-origin isolated 的頁面才能用多執行緒。伺服器加上 `Cross-Origin-Opener-Policy: same-origin` 和 `Cross-Origin-Embedder-Policy: credentialless` 兩個標頭即可。我們的測試裡，4 執行緒每行約 0.26 秒，單執行緒約 0.59 秒（雲端 Xeon 2.3 GHz，無頭 Chromium）。

確認網頁與 Python 一致：

```bash
cd tests && npm i && cd ..
pytest tests/          # 包含 segment.js 與 segment.py 切出完全相同的版面
```
