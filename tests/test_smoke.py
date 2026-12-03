"""Offline smoke test with a tiny random model: every public entry point runs end to end.

    python -m pytest tests/ -q
"""
import json
import os
import subprocess
import sys

import cv2
import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


@pytest.fixture(scope="module")
def release(tmp_path_factory):
    out = str(tmp_path_factory.mktemp("tiny"))
    subprocess.run([sys.executable, os.path.join(ROOT, "tests", "make_tiny_release.py"), out], check=True)
    return out


def image(h=64, w=256):
    img = np.full((h, w, 3), 255, np.uint8)
    cv2.putText(img, "0912-345", (8, h - 20), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (40, 40, 120), 2)
    return img


def test_read_all_modes(release):
    from sikadeer_ocr import load, read
    model, charset = load(release, device="cpu")
    for task in ("text", "markdown", "json", "kv"):
        r = read(model, charset, image(), task=task)
        assert r["stop"] in ("eos", "cap", "loop")
    r = read(model, charset, image(), line=True)
    assert 0.0 <= r["agreement"] <= 1.0
    assert read(model, charset, image(), ask="只讀電話")["stop"] in ("eos", "cap", "loop")
    r = read(model, charset, image(256, 256), page=True)
    assert "regions" in r


def test_structured_parser():
    from sikadeer_ocr.tasks import parse_structured
    ok = '{"schema_version":"twocr_v1","fields":[{"key":"電話","value":"0912","source":"handwritten","bbox":[1,2,3,4]}]}'
    assert parse_structured("kv", ok)[1] == "valid"
    cut = ok[:-2] + ',{"key":"x'
    assert parse_structured("kv", cut)[1] in ("repaired", "invalid")


def test_finetune_and_evaluate(release, tmp_path):
    d = tmp_path / "data"; d.mkdir()
    rows = []
    for i in range(4):
        cv2.imwrite(str(d / f"{i}.png"), image())
        rows.append(dict(image=f"{i}.png", task="text", target="0912-345", line=True))
    (d / "train.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows))
    out = tmp_path / "run"
    subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "finetune.py"), "--train", str(d / "train.jsonl"),
                    "--valid", str(d / "train.jsonl"), "--image-root", str(d), "--out", str(out), "--model", release,
                    "--epochs", "1", "--eval-every", "1", "--device", "cpu"], check=True)
    assert (out / "best" / "model.safetensors").exists()
    r = subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "evaluate.py"), "--data", str(d / "train.jsonl"),
                        "--image-root", str(d), "--model", str(out / "best"), "--device", "cpu"],
                       check=True, capture_output=True, text=True)
    assert json.loads(r.stdout)["n"] == 4


def test_hub_counts_downloads(release):
    """The Hub counts a download when config.json at the top of the repo is requested (hf.co/docs/hub/models-download-stats)."""
    from sikadeer_ocr.api import FILES
    assert "config.json" in FILES
    assert os.path.exists(os.path.join(release, "config.json"))
