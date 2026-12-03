"""Queue, limits and WebSocket flow of the demo server, with the model replaced by a stub (OCR_FAKE=1).

    OCR_FAKE=1 OCR_WORKERS=2 python -m uvicorn server:app --app-dir deploy/demo --port 8765 &
    OCR_DEMO_URL=http://127.0.0.1:8765 pytest deploy/demo/tests
"""
import asyncio
import json
import os
from pathlib import Path

import httpx
import pytest

URL = os.environ.get('OCR_DEMO_URL', '')
pytestmark = pytest.mark.skipif(not URL, reason='set OCR_DEMO_URL to a running demo server with OCR_FAKE=1')
IMAGE = (Path(__file__).resolve().parents[3] / 'examples' / 'handwriting_phone.jpg').read_bytes()


def body(image: bytes, **settings) -> bytes:
    """The request body the web page sends: 4-byte little-endian length, JSON settings, the image file."""
    meta = json.dumps({'mode': 'photo', **settings}).encode()
    return len(meta).to_bytes(4, 'little') + meta + image


async def submit(c, ip, image=IMAGE, **settings):
    return await c.post(URL + '/api/jobs', content=body(image, **settings),
                        headers={'CF-Connecting-IP': ip, 'Content-Type': 'application/octet-stream'})


async def wait_done(c, job_id, timeout=60):
    for _ in range(timeout * 5):
        r = (await c.get(URL + f'/api/jobs/{job_id}')).json()
        if r['status'] in ('done', 'error', 'cancelled'):
            return r
        await asyncio.sleep(.2)
    raise TimeoutError(job_id)


def test_every_mode_returns_text():
    async def run():
        async with httpx.AsyncClient(timeout=30) as c:
            for i, mode in enumerate(['photo', 'page', 'form', 'ask']):
                r = await submit(c, f'10.0.1.{i}', mode=mode, question='電話欄寫了什麼？')
                assert r.status_code == 200, r.text
                d = await wait_done(c, r.json()['id'])
                assert d['status'] == 'done' and d['text'] and d['mode'] == mode
                if mode == 'page':
                    assert '⟦' in d['marked']
    asyncio.run(run())


def test_queue_serves_everyone_in_order():
    async def run():
        async with httpx.AsyncClient(timeout=30) as c:
            rs = [await submit(c, f'10.0.0.{i}') for i in range(6)]
            assert all(r.status_code == 200 for r in rs), [r.text for r in rs]
            first = [r.json() for r in rs]
            queued = [j['position'] for j in first if j['status'] == 'queued']
            assert queued == sorted(queued) and (not queued or queued[0] == 1)
            done = await asyncio.gather(*(wait_done(c, j['id']) for j in first))
            assert all(d['status'] == 'done' and d['text'] for d in done)
    asyncio.run(run())


def test_limits():
    async def run():
        async with httpx.AsyncClient(timeout=30) as c:
            a = await submit(c, '10.1.0.1', fake_delay=2)
            b = await submit(c, '10.1.0.1')                                   # same visitor, first job not finished
            assert a.status_code == 200 and b.status_code == 429
            assert (await submit(c, '10.1.0.2', image=b'')).status_code == 400
            assert (await submit(c, '10.1.0.3', image=b'GIF89a....')).status_code == 400       # not JPEG/PNG/WebP
            assert (await submit(c, '10.1.0.4', mode='ask')).status_code == 400              # a question is required
            assert (await submit(c, '10.1.0.5', mode='xx')).status_code == 400
            bad = await c.post(URL + '/api/jobs', content=b'\xff\xff\xff\x7f' + IMAGE, headers={'CF-Connecting-IP': '10.1.0.6'})
            assert bad.status_code == 400
            big = await c.post(URL + '/api/jobs', content=body(IMAGE) + b'\0' * 7_000_000, headers={'CF-Connecting-IP': '10.1.0.7'})
            assert big.status_code == 413
            broken = await submit(c, '10.1.0.8', image=b'\xff\xd8\xff' + b'\0' * 100)       # JPEG header, no image
            assert (await wait_done(c, broken.json()['id']))['status'] == 'error'
            await wait_done(c, a.json()['id'])
    asyncio.run(run())


def test_websocket_pushes_status_and_cancel_frees_the_place():
    import websockets

    async def run():
        async with httpx.AsyncClient(timeout=30) as c:
            jobs = [(await submit(c, f'10.2.0.{i}', fake_delay=1.5)).json() for i in range(4)]
            last = jobs[-1]
            async with websockets.connect(URL.replace('http', 'ws') + f'/api/jobs/{last["id"]}/ws') as ws:
                m = json.loads(await ws.recv())
                assert m['type'] == 'status' and m['status'] == 'queued' and m['position'] >= 1
                await ws.send('cancel')
                while m.get('status') != 'cancelled':
                    m = json.loads(await ws.recv())
            for j in jobs[:-1]:
                await wait_done(c, j['id'])
    asyncio.run(run())


def test_examples_are_served_and_nothing_else():
    async def run():
        async with httpx.AsyncClient(timeout=30) as c:
            assert (await c.get(URL + '/examples/synthetic_form.jpg')).status_code == 200
            assert (await c.get(URL + '/examples/..%2Fserver.py')).status_code == 404
            assert (await c.get(URL + '/examples/answers.txt')).status_code == 404
    asyncio.run(run())
