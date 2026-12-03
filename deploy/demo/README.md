# SikaDeer-OCR 線上試用（自架 GPU 版）

一張 GPU，讓很多人同時用手機試 SikaDeer-OCR。人太多時自動排隊，並用 Cloudflare 擋掉攻擊與濫用。做法和 [BlackBear-ASR 的線上試用](https://github.com/OpenFormosa/blackbear-asr/tree/main/deploy/demo) 相同，兩個試用頁可以放在同一台主機上。

目前的 GPU 主機由 [造序科技](https://zaoseq.com/) 免費提供。

## 架構

```
手機瀏覽器 ── HTTPS / WebSocket ──> Cloudflare（WAF、限流、Turnstile）
                                       │  Cloudflare Tunnel（主機主動連出，不開任何 port）
                                       ▼
                         GPU 主機 127.0.0.1:8001  server.py
                           ├─ 公平排隊（記憶體內，先到先服務）
                           ├─ 每位訪客同時 1 件、每小時 30 件
                           └─ 模型行程（OCR_WORKERS，預設 1）
```

為什麼這樣設計：

- **為什麼預設只開 1 個模型行程。** 同一張卡上還有 BlackBear-ASR 的試用。一個 OCR 行程讀整頁文件時峰值約 3 GB（BF16）。先開 1 個，用 `nvidia-smi` 看還有空間再加。
- **為什麼在瀏覽器先轉正、縮小、轉成 JPEG。** 手機照片可能是 HEIC，也可能是橫躺的。瀏覽器依照片的方向資訊轉正，長邊縮到 2600 像素，再存成 JPEG。一張照片通常不到 1 MB，伺服器只要讀 JPEG、PNG、WebP。
- **為什麼圖片不落地，也不用表單上傳。** 瀏覽器把設定和圖片包成一段原始資料送出（4 bytes 長度、JSON 設定、圖片檔），伺服器邊讀邊檢查大小，全部放在記憶體，超過上限就中斷。不用 multipart 表單，是因為 Starlette 會把超過 1 MB 的上傳檔先寫進暫存檔。圖片在記憶體裡解碼，交給模型行程後，伺服器這端就不留副本；模型讀完也不留。
- **辨識結果和圖片分開處理。** 圖片用完即丟。辨識結果在記憶體多留 10 分鐘，讓人切到別的 App 回來還看得到，之後自動刪除。限流用的 IP 計數在記憶體留 1 小時。服務重啟時全部清空。
- **log 不寫 IP。** `server.py` 關掉存取紀錄，`start.sh` 加了 `--no-access-log --no-proxy-headers --log-level warning`。`tests/no_disk_writes.py` 會檢查。
- **GPU 編譯快取盡量不落地。** `CUDA_CACHE_DISABLE=1`、`USE_PYTORCH_KERNEL_CACHE=0`。Triton 的快取放在 `/dev/shm`（記憶體）。有些主機的 `/dev/shm` 不能執行程式（noexec），這時 Triton 改用預設的 `~/.triton`。那裡只有編譯好的 GPU 程式，沒有圖片或結果。每個模型行程啟動時會先用範例圖把四種模式各跑一次，第一位訪客進來前就編譯好了。
- **機器人驗證交給 Cloudflare（Turnstile 預先通關）。** 和 ASR 試用頁相同，見下面的 Cloudflare 設定。
- **沒有「幫忙修正」。** ASR 試用頁可以送修正，OCR 不做：照片常含個人資料，我們不收任何圖片。讀錯的地方請在 GitHub issue 用文字描述。

## 部署（換主機時照做一次即可）

1. 在主機建立設定檔。唯一要填的是 Turnstile 的 site key，它是公開的：

   ```bash
   sudo curl -fsSL -o /etc/sikadeer-demo.env https://raw.githubusercontent.com/OpenFormosa/sikadeer-ocr/main/deploy/demo/demo.env.example
   sudo chmod 600 /etc/sikadeer-demo.env && sudo nano /etc/sikadeer-demo.env
   ```

2. 安裝（可重複執行）：

   ```bash
   curl -fsSL https://raw.githubusercontent.com/OpenFormosa/sikadeer-ocr/main/deploy/demo/install.sh | sudo bash
   ```

   它會安裝 Python 3.12、PyTorch（CUDA 13）和 Barbet 需要的 Mamba Triton kernel（同一台主機有 BlackBear-ASR 試用時，從它複製一份），建立 `sikadeer-demo` 服務。沒有 systemd 的容器會改用 `start.sh`。

3. 放模型權重，二選一：

   - 在設定檔填 `HF_TOKEN`，重跑步驟 2。
   - 或在一台已登入 Hugging Face 的電腦下載，再傳上去：

     ```bash
     hf download OpenFormosa/sikadeer-ocr --local-dir sikadeer-ocr
     tar -C sikadeer-ocr -cf - . | ssh -p <port> <user>@<host> 'mkdir -p ~/ocr-model && tar -C ~/ocr-model -xf -'
     ssh -p <port> <user>@<host> 'sudo rm -rf /opt/sikadeer-demo/model && sudo mv ~/ocr-model /opt/sikadeer-demo/model'
     ```

     然後重跑步驟 2。

4. 接上 Cloudflare Tunnel（和 ASR 的 tunnel 分開，互不影響）：

   ```bash
   sudo bash /opt/sikadeer-demo/src/deploy/demo/tunnel.sh
   ```

   它會印出一個連結。用登入 Cloudflare 的瀏覽器打開，選 `openformosa.com`，按 Authorize。

5. 檢查：`curl localhost:8001/api/status`，再用手機打開 https://ocr.openformosa.com/ 。

6. 確認圖片不落盤（需要 `strace`）：

   ```bash
   sudo python3 /opt/sikadeer-demo/src/deploy/demo/tests/no_disk_writes.py --pid auto
   ```

   同一台主機有 ASR 試用時，`--pid auto` 會找到兩個 `server:app`，請改用 `--pid` 指定 OCR 服務的行程（`cat /opt/sikadeer-demo/run/demo.pid` 是 keep.sh 的行程，用 `pgrep -f 'port 8001'` 找 uvicorn）。

## Cloudflare 設定

沿用 ASR 試用頁的 Turnstile 小工具與防火牆規則，只要把 `ocr.openformosa.com` 加進去：

- **Turnstile**：另建一個小工具，主機名稱填 `ocr.openformosa.com`，開預先通關。把 site key 填進 `/etc/sikadeer-demo.env`。
- **WAF**：另加一條自訂規則「主機是 `ocr.openformosa.com`，路徑是 `/api/jobs`，方法是 POST」→ Managed Challenge。
- **限流**：免費方案只能有 1 條規則，同樣把主機條件加上 `ocr.openformosa.com`。

## 容器重開之後

沒有 systemd 的容器裡：`sudo bash /opt/sikadeer-demo/src/deploy/demo/start.sh all ensure`。`ensure` 只啟動沒在跑的部分，重複執行也安全。

`.github/workflows/demo-uptime.yml` 可以每 15 分鐘檢查 `https://ocr.openformosa.com/healthz`，連不上就開 `demo-down` issue。repo 還是私有時，GitHub Actions 會計費，所以排程先關著，公開後再打開。

## 本機測試（不需要 GPU）

```bash
pip install fastapi "uvicorn[standard]" httpx websockets opencv-python-headless numpy pytest
OCR_FAKE=1 OCR_WORKERS=2 python -m uvicorn server:app --app-dir deploy/demo --port 8765 &
OCR_DEMO_URL=http://127.0.0.1:8765 pytest deploy/demo/tests
python3 deploy/demo/tests/no_disk_writes.py --start      # 需要 strace
```
