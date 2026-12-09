"""Checks that need no real weights: run with `pytest tests/`."""
import json, shutil, subprocess, sys
from pathlib import Path

import numpy as np
import pytest
import torch
from safetensors.torch import save_file

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
from sikadeer_flash import SikaDeerFlash, segment as S  # noqa: E402
from sikadeer_flash.encoder import EncoderConfig  # noqa: E402
from sikadeer_flash.model import FlashOCR  # noqa: E402

SMALL = dict(stem_dims=[16, 32, 64], stage_depths=[1, 1], dim=96, depth=2, heads=4)


def fake_release(tmp, vocab=60):
    """A SikaDeer-OCR-shaped folder: encoder.* and ctc.* plus decoder tensors that Flash must ignore."""
    torch.manual_seed(0)
    m = FlashOCR(vocab + 1, EncoderConfig(**SMALL))
    sd = {k: v + 0.02 * torch.randn_like(v) for k, v in m.state_dict().items()}
    sd["projector.fc1.weight"] = torch.zeros(4, 4); sd["llm.model.embed_tokens.weight"] = torch.zeros(8, 4)
    src = tmp / "full"; src.mkdir()
    save_file({k: v.contiguous() for k, v in sd.items()}, str(src / "model.safetensors"))
    (src / "config.json").write_text(json.dumps(dict(encoder=SMALL)))
    (src / "charset.json").write_text(json.dumps([chr(0x4E00 + i) for i in range(vocab)], ensure_ascii=False))
    return src, sd


def test_export_keeps_encoder_and_ctc(tmp_path):
    src, sd = fake_release(tmp_path)
    subprocess.run([sys.executable, str(ROOT / "scripts/export_flash.py"), "--src", str(src), "--out", str(tmp_path / "flash")], check=True)
    f = SikaDeerFlash.from_pretrained(str(tmp_path / "flash"), device="cpu")
    for k, v in f.model.state_dict().items():
        assert torch.equal(v, sd[k]), k
    assert (tmp_path / "flash/bf16/model.safetensors").exists()


def test_batched_equals_single(tmp_path):
    src, _ = fake_release(tmp_path)
    subprocess.run([sys.executable, str(ROOT / "scripts/export_flash.py"), "--src", str(src), "--out", str(tmp_path / "flash")], check=True)
    f = SikaDeerFlash.from_pretrained(str(tmp_path / "flash"), device="cpu")
    rng = np.random.default_rng(0)
    ims = [rng.integers(0, 256, (h, w, 3), dtype=np.uint8) for h, w in [(40, 300), (64, 900), (52, 120), (300, 60)]]
    vert = [False, False, False, True]
    batched = f.read_lines(ims, vert)
    single = [f.read_lines([im], [v])[0] for im, v in zip(ims, vert)]
    assert [t for t, _ in batched] == [t for t, _ in single]


def test_page_runs(tmp_path):
    src, _ = fake_release(tmp_path)
    subprocess.run([sys.executable, str(ROOT / "scripts/export_flash.py"), "--src", str(src), "--out", str(tmp_path / "flash")], check=True)
    f = SikaDeerFlash.from_pretrained(str(tmp_path / "flash"), device="cpu")
    import cv2
    img = cv2.cvtColor(cv2.imread(str(ROOT / "tests/data/page1.png")), cv2.COLOR_BGR2RGB)
    r = f.read(img)
    assert len(r["blocks"]) > 5 and all("text" in l for b in r["blocks"] for l in b["lines"])


@pytest.mark.skipif(not shutil.which("node") or not (ROOT / "tests/node_modules/pngjs").exists(),
                    reason="needs node and `npm i pngjs` in tests/")
@pytest.mark.parametrize("page", ["page1.png", "page2.png", "page3.png"])
def test_web_layout_matches_python(page):
    run = lambda *c: json.loads(subprocess.run(c, check=True, capture_output=True, text=True, cwd=ROOT).stdout)
    py = run(sys.executable, "tests/layout_dump.py", f"tests/data/{page}")
    js = run("node", "tests/layout_dump.mjs", f"tests/data/{page}")
    assert py == js
