"""SikaDeer-OCR public demo server.

One GPU, many visitors. The server keeps a fair queue in memory, feeds it to model processes on the same GPU, and
pushes queue position and results to each browser over a WebSocket. Same design as the BlackBear-ASR demo.

    uvicorn server:app --app-dir deploy/demo --host 127.0.0.1 --port 8001

It listens on 127.0.0.1 only. Visitors reach it through a Cloudflare Tunnel (see deploy/demo/README.md), so
Cloudflare's WAF, rate limiting and Turnstile sit in front of it.

Every setting is an environment variable (see deploy/demo/demo.env.example). OCR_FAKE=1 swaps the model for a stub
so the queue, limits and web page can be tested on a machine without a GPU.

Images are never written to disk: the upload is read into memory, decoded in memory, handed to a model process and
dropped. Results stay in memory for 10 minutes. tests/no_disk_writes.py checks this.
"""
from __future__ import annotations

import os
import sys

# After start-up the server must not write anything to disk (tests/no_disk_writes.py checks it).
sys.dont_write_bytecode = True
os.environ.setdefault('HF_HUB_DISABLE_TELEMETRY', '1')

import logging

# Visitor IP addresses stay in memory, for the rate limits only; uvicorn would otherwise log them.
logging.getLogger('uvicorn.access').disabled = True
logging.getLogger('uvicorn.error').setLevel(logging.WARNING)

import asyncio
import json
import math
import multiprocessing as mp
import queue
import secrets
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response
from starlette.requests import ClientDisconnect

HERE = Path(__file__).resolve().parent

# Compiled GPU kernels would be cached as files; keep them in memory (see the BlackBear-ASR demo README).
os.environ.setdefault('CUDA_CACHE_DISABLE', '1')
os.environ.setdefault('USE_PYTORCH_KERNEL_CACHE', '0')


def _triton_cache_dir() -> None:
    """Put Triton's compiled kernels in /dev/shm (memory) when it allows running code from it.

    Some hosts mount /dev/shm noexec; Triton then cannot load its kernels from there and every request fails.
    On such hosts Triton keeps its default cache (~/.triton). It holds compiled GPU code only, never an image or
    a result, and the warm-up in each model process compiles the kernels before the first visitor arrives.
    """
    if 'TRITON_CACHE_DIR' in os.environ:
        return
    try:
        noexec = bool(os.statvfs('/dev/shm').f_flag & os.ST_NOEXEC)
    except (OSError, AttributeError):
        noexec = True
    if not noexec:
        os.environ['TRITON_CACHE_DIR'] = '/dev/shm/sikadeer-triton'


_triton_cache_dir()


def _env(name: str, default: str) -> str:
    return os.environ.get(name, default).strip()


@dataclass
class Settings:
    model: str = _env('OCR_MODEL', 'OpenFormosa/sikadeer-ocr')
    workers: int = int(_env('OCR_WORKERS', '1'))             # model processes on the GPU (about 3.5 GB each at peak)
    max_mb: float = float(_env('OCR_MAX_MB', '6'))           # largest image upload
    max_side: int = int(_env('OCR_MAX_SIDE', '2600'))         # longer side after decoding; larger images are shrunk
    queue_max: int = int(_env('OCR_QUEUE_MAX', '40'))
    ip_active: int = int(_env('OCR_IP_ACTIVE', '1'))
    ip_per_hour: int = int(_env('OCR_IP_PER_HOUR', '30'))
    turnstile_secret: str = _env('OCR_TURNSTILE_SECRET', '')
    turnstile_sitekey: str = _env('OCR_TURNSTILE_SITEKEY', '')
    allowed_origins: list[str] = field(default_factory=lambda: [o for o in _env(
        'OCR_ALLOWED_ORIGINS', 'https://ocr.openformosa.com,https://openformosa.com').split(',') if o])
    trust_cf: bool = _env('OCR_TRUST_CF', '1') == '1'
    ga_id: str = _env('OCR_GA_ID', '')
    result_ttl: float = 600.
    fake: bool = _env('OCR_FAKE', '0') == '1'
    job_timeout: float = float(_env('OCR_JOB_TIMEOUT', '180'))


S = Settings()
# photo: signs, photos, handwriting (whole image) | page: printed page, line by line with cross-check
# form: form fields as JSON | ask: one question about the image
MODES = {'photo', 'page', 'form', 'ask'}


# ---------------------------------------------------------------------------------------------- model processes
def _die_with_parent() -> None:
    try:
        import ctypes
        import signal
        ctypes.CDLL(None, use_errno=True).prctl(1, int(signal.SIGKILL))       # PR_SET_PDEATHSIG
        if os.getppid() == 1:
            os._exit(0)
    except Exception:
        pass


def decode(data: bytes, max_side: int):
    """JPEG/PNG/WebP bytes -> RGB uint8 array, in memory. EXIF orientation is applied by the browser before upload."""
    import cv2
    import numpy as np
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError('not an image')
    h, w = img.shape[:2]
    if max(h, w) > max_side:
        s = max_side / max(h, w)
        img = cv2.resize(img, (max(1, round(w * s)), max(1, round(h * s))), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def run_model(model, charset, rgb, mode: str, params: dict) -> dict:
    from sikadeer_ocr import read
    if mode == 'page':
        r = read(model, charset, rgb, page=True)
        return {'text': r['text'], 'marked': r.get('marked', r['text'])}
    if mode == 'form':
        r = read(model, charset, rgb, task='kv')
        return {'text': r['text']}
    if mode == 'ask':
        r = read(model, charset, rgb, ask=params['question'])
        return {'text': r['text']}
    r = read(model, charset, rgb)
    return {'text': r['text']}


def warm_up(model, charset, max_side: int) -> None:
    """Run every mode once on the bundled samples, so GPU kernels are compiled before the first visitor."""
    if os.environ.get('OCR_WARMUP', '1') == '0':
        return
    examples = HERE.parent.parent / 'examples'
    for name, mode in (('handwriting_phone.jpg', 'photo'), ('synthetic_printed_page.jpg', 'photo'),
                       ('synthetic_printed_page.jpg', 'page'), ('synthetic_form.jpg', 'page'),
                       ('synthetic_form.jpg', 'form'), ('synthetic_printed_page.jpg', 'form'),
                       ('synthetic_form.jpg', 'ask')):
        try:
            run_model(model, charset, decode((examples / name).read_bytes(), max_side), mode, {'question': '電話'})
        except Exception:
            pass


def worker_main(idx: int, tasks, results, model_path: str, fake: bool, max_side: int) -> None:
    """One model copy. Reads (job_id, mode, image_bytes, params); answers ('done' | 'error', idx, job_id, result, seconds)."""
    _die_with_parent()
    model = charset = None
    if not fake:
        import torch
        from sikadeer_ocr import load
        model, charset = load(model_path, device='cuda', dtype=torch.bfloat16)   # the published numbers are BF16; FP32 doubles the memory
        torch.set_grad_enabled(False)
        warm_up(model, charset, max_side)
    results.put(('ready', idx, None, None, 0.))
    while True:
        item = tasks.get()
        if item is None:
            return
        job_id, mode, data, params = item
        t0 = time.monotonic()
        try:
            rgb = decode(data, max_side)
            del data
            if model is None:
                time.sleep(float(params.get('fake_delay', 0.5)))
                h, w = rgb.shape[:2]
                out = {'text': f'（測試模式）{mode}，{w}×{h}' + (f'，問：{params["question"]}' if mode == 'ask' else '')}
                if mode == 'page':
                    out['marked'] = out['text'] + ' ⟦4|9⟧'
            else:
                out = run_model(model, charset, rgb, mode, params)
            del rgb
            results.put(('done', idx, job_id, out, time.monotonic() - t0))
        except Exception as e:  # keep the process alive; one bad request must not take a model copy down
            if model is not None:
                import torch
                torch.cuda.empty_cache()
            kind = 'bad_image' if isinstance(e, ValueError) and str(e) == 'not an image' else type(e).__name__
            results.put(('error', idx, job_id, kind, time.monotonic() - t0))


@dataclass
class Job:
    id: str
    ip: str
    mode: str
    data: bytes
    params: dict
    created: float = field(default_factory=time.monotonic)
    status: str = 'queued'            # queued | running | done | error | cancelled
    result: dict | None = None
    error: str | None = None
    worker: int | None = None
    started: float | None = None
    finished: float | None = None


class Changes:
    def __init__(self):
        self._ev = asyncio.Event()

    def notify(self):
        self._ev.set(); self._ev = asyncio.Event()

    async def wait(self, timeout: float) -> None:
        try:
            await asyncio.wait_for(self._ev.wait(), timeout)
        except asyncio.TimeoutError:
            pass


class Engine:
    def __init__(self, s: Settings):
        self.s = s
        self.ctx = mp.get_context('spawn')
        self.results = self.ctx.Queue()
        self.tasks: list = []
        self.procs: list = []
        self.ready: set[int] = set()
        self.idle: set[int] = set()
        self.running: dict[int, Job] = {}
        self.pending: deque[Job] = deque()
        self.jobs: dict[str, Job] = {}
        self.ip_hits: dict[str, deque[float]] = {}
        self.sec_per_job = 4.0
        self.counts = {'done': 0, 'error': 0, 'images': 0}
        self.changes: Changes | None = None
        self.loop: asyncio.AbstractEventLoop | None = None
        self._stop = threading.Event()

    def start(self, loop: asyncio.AbstractEventLoop):
        self.loop = loop; self.changes = Changes()
        for i in range(self.s.workers):
            self.tasks.append(self.ctx.Queue()); self.procs.append(None); self._spawn(i)
        threading.Thread(target=self._read_results, daemon=True).start()

    def _spawn(self, i: int):
        p = self.ctx.Process(target=worker_main, args=(i, self.tasks[i], self.results, self.s.model, self.s.fake,
                                                       self.s.max_side), daemon=True)
        p.start(); self.procs[i] = p

    def stop(self):
        self._stop.set()
        for q in self.tasks:
            q.put(None)
        for p in self.procs:
            if p is not None: p.join(timeout=5)

    def _read_results(self):
        while not self._stop.is_set():
            try:
                msg = self.results.get(timeout=1)
            except queue.Empty:
                continue
            self.loop.call_soon_threadsafe(self._on_result, msg)

    def _on_result(self, msg):
        kind, idx, job_id, out, secs = msg
        if kind == 'ready':
            self.ready.add(idx); self.idle.add(idx)
        else:
            job = self.running.pop(idx, None)
            self.idle.add(idx)
            if job is not None and job.id == job_id:
                job.finished = time.monotonic()
                if kind == 'done':
                    job.status, job.result = 'done', out
                    self.sec_per_job = 0.8 * self.sec_per_job + 0.2 * secs
                    self.counts['done'] += 1; self.counts['images'] += 1
                else:
                    job.status = 'error'
                    job.error = ('讀不懂這張圖，請換成 JPG 或 PNG 再試。' if out == 'bad_image'
                                 else '辨識時發生錯誤，請再試一次。')
                    self.counts['error'] += 1
                job.data = b''
        self._dispatch()

    async def watchdog(self):
        while True:
            await asyncio.sleep(5)
            now = time.monotonic()
            for i, p in enumerate(self.procs):
                job = self.running.get(i)
                hung = job is not None and job.started is not None and now - job.started > self.s.job_timeout
                if (p is not None and not p.is_alive()) or hung:
                    if hung: p.kill()
                    self.ready.discard(i); self.idle.discard(i)
                    if job is not None:
                        self.running.pop(i, None)
                        job.status, job.error, job.finished, job.data = 'error', '這次辨識逾時，請再試一次。', now, b''
                    self.tasks[i] = self.ctx.Queue(); self._spawn(i)
                    self.changes.notify()
            for jid in [j for j, job in self.jobs.items() if job.finished and now - job.finished > self.s.result_ttl]:
                self.jobs.pop(jid, None)
            for jid in [j for j, job in self.jobs.items() if job.status == 'queued' and now - job.created > 900]:
                self.cancel(jid)

    def _dispatch(self):
        while self.pending and self.idle:
            job = self.pending.popleft()
            if job.status != 'queued':
                continue
            i = min(self.idle); self.idle.discard(i)
            job.status, job.worker, job.started = 'running', i, time.monotonic()
            self.running[i] = job
            data, job.data = job.data, b''                  # the model process gets the image; we keep no copy
            self.tasks[i].put((job.id, job.mode, data, job.params))
        self.changes.notify()

    def admit(self, ip: str) -> str | None:
        now = time.time()
        hits = self.ip_hits.setdefault(ip, deque())
        while hits and now - hits[0] > 3600:
            hits.popleft()
        if len(hits) >= self.s.ip_per_hour:
            return '這一小時的試用次數已用完，請稍後再來。'
        if sum(1 for j in self.jobs.values() if j.ip == ip and j.status in ('queued', 'running')) >= self.s.ip_active:
            return '你已經有一張圖在處理中，請等它完成。'
        if sum(1 for j in self.pending if j.status == 'queued') >= self.s.queue_max:
            return '現在人太多，排隊已滿，請過幾分鐘再試。'
        return None

    def submit(self, job: Job):
        self.ip_hits.setdefault(job.ip, deque()).append(time.time())
        self.jobs[job.id] = job; self.pending.append(job)
        self._dispatch()

    def cancel(self, job_id: str):
        job = self.jobs.get(job_id)
        if job is not None and job.status == 'queued':
            job.status, job.finished, job.data = 'cancelled', time.monotonic(), b''
            self.changes.notify()

    def position(self, job: Job) -> int:
        n = 0
        for j in self.pending:
            if j.status != 'queued':
                continue
            n += 1
            if j is job:
                return n
        return 0

    def snapshot(self, job: Job) -> dict:
        d = {'type': 'status', 'id': job.id, 'status': job.status}
        if job.status == 'queued':
            pos = self.position(job); lanes = max(1, len(self.ready))
            d.update(position=pos, eta=round(math.ceil(pos / lanes) * self.sec_per_job + self.sec_per_job))
        elif job.status == 'running':
            d.update(eta=round(max(1., self.sec_per_job - (time.monotonic() - (job.started or time.monotonic())))))
        elif job.status == 'done':
            d.update(mode=job.mode, seconds=round((job.finished or 0) - (job.started or 0), 2), **(job.result or {}))
        elif job.status == 'error':
            d.update(message=job.error)
        return d

    def status(self) -> dict:
        waiting = sum(1 for j in self.pending if j.status == 'queued'); lanes = max(1, len(self.ready))
        return {'ready': len(self.ready), 'workers': self.s.workers, 'waiting': waiting, 'running': len(self.running),
                'eta': round(math.ceil(waiting / lanes) * self.sec_per_job + self.sec_per_job), 'max_mb': self.s.max_mb}


# ---------------------------------------------------------------------------------------------- HTTP
engine = Engine(S)
app = FastAPI(title='SikaDeer-OCR demo', docs_url=None, redoc_url=None, openapi_url=None)
app.add_middleware(CORSMiddleware, allow_origins=S.allowed_origins, allow_methods=['GET', 'POST'], allow_headers=['*'])

MAX_IMAGE = int(S.max_mb * 2 ** 20)
MAX_META = 16 * 1024
MAX_BODY = 4 + MAX_META + MAX_IMAGE
IMAGE_MAGIC = (b'\xff\xd8\xff', b'\x89PNG\r\n\x1a\n', b'RIFF')        # JPEG, PNG, WebP


@app.on_event('startup')
async def _startup():
    engine.start(asyncio.get_running_loop())
    asyncio.create_task(engine.watchdog())


@app.on_event('shutdown')
async def _shutdown():
    engine.stop()


@app.middleware('http')
async def _limits(request: Request, call_next):
    cl = request.headers.get('content-length')
    if cl is not None and cl.isdigit() and int(cl) > MAX_BODY:
        return JSONResponse({'detail': '圖片太大。'}, status_code=413)
    resp = await call_next(request)
    resp.headers['X-Content-Type-Options'] = 'nosniff'
    resp.headers['Referrer-Policy'] = 'strict-origin-when-cross-origin'
    resp.headers['Permissions-Policy'] = 'camera=(self)'
    return resp


def client_ip(headers, fallback: str) -> str:
    if S.trust_cf and headers.get('cf-connecting-ip'):
        return headers['cf-connecting-ip']
    return fallback


async def verify_turnstile(token: str, ip: str) -> bool:
    if not S.turnstile_secret:
        return True        # local testing, or pre-clearance: Cloudflare's WAF already checked the clearance cookie
    if not token:
        return False
    import httpx
    try:
        async with httpx.AsyncClient(timeout=8) as c:
            r = await c.post('https://challenges.cloudflare.com/turnstile/v0/siteverify',
                             data={'secret': S.turnstile_secret, 'response': token, 'remoteip': ip})
        return bool(r.json().get('success'))
    except Exception:
        return False


@app.get('/api/config')
async def config():
    return {'turnstileSiteKey': S.turnstile_sitekey, 'maxMB': S.max_mb, 'maxSide': S.max_side, 'gaId': S.ga_id}


@app.get('/api/status')
async def status():
    return engine.status()


async def read_body(request: Request, limit: int) -> bytearray:
    """Raw body into memory, stopped as soon as it passes `limit` (a multipart form would be spooled to disk)."""
    too_big = f'圖片太大，最多 {S.max_mb:g} MB。'
    cl = request.headers.get('content-length')
    if cl is not None and (not cl.isdigit() or int(cl) > limit):
        raise HTTPException(413, too_big)
    buf = bytearray()
    try:
        async for chunk in request.stream():
            if len(buf) + len(chunk) > limit:
                raise HTTPException(413, too_big)
            buf += chunk
    except ClientDisconnect:
        raise HTTPException(400, '上傳中斷了，請再試一次。')
    return buf


def split_body(body: bytearray) -> tuple[dict, bytes]:
    """4-byte little-endian length N, N bytes of UTF-8 JSON settings, then the image file (JPEG, PNG or WebP)."""
    n = int.from_bytes(body[:4], 'little') if len(body) >= 4 else -1
    if not 0 < n <= MAX_META or 4 + n > len(body):
        raise HTTPException(400, '參數不正確。')
    try:
        meta = json.loads(bytes(body[4:4 + n]).decode('utf-8'))
        assert isinstance(meta, dict)
    except Exception:
        raise HTTPException(400, '參數不正確。')
    return meta, bytes(memoryview(body)[4 + n:])


@app.post('/api/jobs')
async def create_job(request: Request):
    """Body: see split_body. Settings: mode (photo | page | form | ask), question (for ask), turnstile."""
    ip = client_ip(request.headers, request.client.host if request.client else '?')
    body = await read_body(request, MAX_BODY)
    meta, data = split_body(body)
    del body
    mode = str(meta.get('mode', 'photo'))
    if mode not in MODES:
        raise HTTPException(400, '參數不正確。')
    if not data:
        raise HTTPException(400, '請先選一張圖。')
    if len(data) > MAX_IMAGE:
        raise HTTPException(413, f'圖片太大，最多 {S.max_mb:g} MB。')
    if not data.startswith(IMAGE_MAGIC) or (data.startswith(b'RIFF') and data[8:12] != b'WEBP'):
        raise HTTPException(400, '請上傳 JPG、PNG 或 WebP 圖片。')
    params: dict = {}
    if mode == 'ask':
        question = str(meta.get('question', '')).strip()[:100]
        if not question:
            raise HTTPException(400, '請輸入想問的問題。')
        params['question'] = question
    if S.fake and 'fake_delay' in meta:
        params['fake_delay'] = float(meta['fake_delay'])
    reason = engine.admit(ip)
    if reason:
        raise HTTPException(429, reason)
    if not await verify_turnstile(str(meta.get('turnstile', '')), ip):
        raise HTTPException(403, '安全驗證沒有通過，請重新整理頁面再試。')
    job = Job(id=secrets.token_urlsafe(12), ip=ip, mode=mode, data=data, params=params)
    engine.submit(job)
    return engine.snapshot(job)


@app.get('/api/jobs/{job_id}')
async def get_job(job_id: str):
    job = engine.jobs.get(job_id)
    if job is None:
        raise HTTPException(404, '找不到這筆工作，可能已過期。')
    return engine.snapshot(job)


@app.post('/api/jobs/{job_id}/cancel')
async def cancel_job(job_id: str):
    engine.cancel(job_id)
    return {'ok': True}


@app.websocket('/api/jobs/{job_id}/ws')
async def job_ws(ws: WebSocket, job_id: str):
    origin = ws.headers.get('origin')
    if origin and S.allowed_origins and origin not in S.allowed_origins and origin != f'https://{ws.headers.get("host")}':
        await ws.close(code=1008); return
    await ws.accept()
    job = engine.jobs.get(job_id)
    if job is None:
        await ws.send_json({'type': 'status', 'id': job_id, 'status': 'error', 'message': '找不到這筆工作，可能已過期。'})
        await ws.close(); return

    async def read_client():
        try:
            while True:
                if await ws.receive_text() == 'cancel':
                    engine.cancel(job_id)
        except WebSocketDisconnect:
            engine.cancel(job_id)
        except Exception:
            pass

    reader = asyncio.create_task(read_client())
    last = None
    try:
        while not reader.done():
            snap = engine.snapshot(job)
            if snap != last:
                await ws.send_json(snap); last = snap
            else:
                await ws.send_json({'type': 'ping'})      # Cloudflare drops idle WebSockets after about 100 s
            if job.status in ('done', 'error', 'cancelled'):
                break
            await engine.changes.wait(20)
    except Exception:
        pass
    finally:
        reader.cancel()
        try:
            await ws.close()
        except Exception:
            pass


# ---------------------------------------------------------------------------------------------- web page
@app.get('/')
async def index():
    return FileResponse(HERE / 'web' / 'index.html', headers={'Cache-Control': 'no-cache'})


@app.get('/examples/{name}')
async def example(name: str):
    """The synthetic sample images from examples/ (fictional names and numbers), for the "try a sample" buttons."""
    allowed = {'handwriting_line.jpg', 'handwriting_phone.jpg', 'synthetic_form.jpg', 'synthetic_printed_page.jpg'}
    if name not in allowed:
        raise HTTPException(404)
    return FileResponse(HERE.parent.parent / 'examples' / name, headers={'Cache-Control': 'public, max-age=86400'})


@app.get('/metrics')
async def metrics():
    """Counters in the Prometheus text format, for the host's monitoring and the monthly report to the GPU sponsor."""
    st, c = engine.status(), engine.counts
    rows = [('workers_ready', st['ready']), ('jobs_waiting', st['waiting']), ('jobs_running', st['running']),
            ('jobs_done_total', c['done']), ('jobs_failed_total', c['error']),
            ('seconds_per_job', round(engine.sec_per_job, 2))]
    return Response(''.join(f'sikadeer_demo_{k} {v}\n' for k, v in rows), media_type='text/plain; version=0.0.4')


@app.get('/healthz')
async def healthz():
    return Response('ok' if engine.ready else 'starting', status_code=200 if engine.ready else 503)
