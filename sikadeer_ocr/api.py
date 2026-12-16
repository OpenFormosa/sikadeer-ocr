"""Load SikaDeer-OCR and read images.

    from sikadeer_ocr import load, read
    model, charset = load("OpenFormosa/sikadeer-ocr")        # a Hugging Face repo id or a local folder
    print(read(model, charset, rgb_image)["text"])

A release folder holds: sikadeer_ocr.json (encoder settings), model.safetensors (all weights), charset.json
(the CTC character set) and barbet/ (the decoder's code, config and tokenizer).
"""
from __future__ import annotations

import json
import os

import torch

from .encoder import EncoderConfig
from .model import SikaDeerOCR, load_tokenizer

FILES = ("config.json", "sikadeer_ocr.json", "model.safetensors", "charset.json", "barbet/*")


def resolve(path_or_repo):
    """A local folder as is; anything else is downloaded from Hugging Face (needs an accepted access request)."""
    if os.path.isdir(path_or_repo):
        return path_or_repo
    from huggingface_hub import snapshot_download
    return snapshot_download(path_or_repo, allow_patterns=list(FILES))


def build(folder, charset_size, encoder_cfg=None):
    """Model with random weights in the shape of a release (used by load() and by tests)."""
    from transformers import AutoConfig, AutoModelForCausalLM
    barbet = os.path.join(folder, "barbet")
    conf = AutoConfig.from_pretrained(barbet, trust_remote_code=True, local_files_only=True)
    llm = AutoModelForCausalLM.from_config(conf, trust_remote_code=True)
    return SikaDeerOCR(llm, load_tokenizer(barbet), EncoderConfig(**(encoder_cfg or {})), ctc_vocab=charset_size + 1)


def load(path_or_repo="OpenFormosa/sikadeer-ocr", device=None, dtype=torch.float32):
    """-> (model, charset). On a GPU the forward pass runs under BF16 autocast either way."""
    from safetensors.torch import load_model
    folder = resolve(path_or_repo)
    meta_file = "config.json" if os.path.exists(os.path.join(folder, "config.json")) else "sikadeer_ocr.json"
    meta = json.load(open(os.path.join(folder, meta_file), encoding="utf-8"))
    charset = json.load(open(os.path.join(folder, "charset.json"), encoding="utf-8"))
    model = build(folder, len(charset), meta.get("encoder"))
    missing, unexpected = load_model(model, os.path.join(folder, "model.safetensors"), strict=False)
    missing = [k for k in missing if "rotary" not in k and "inv_freq" not in k]
    if missing or unexpected:
        raise RuntimeError(f"weights do not match the model: missing {missing[:5]} unexpected {unexpected[:5]}")
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    return model.to(dtype).to(device).eval(), charset


def read(model, charset, image, task="text", line=False, ask=None, page=False):
    """image: RGB uint8 array (H, W, 3).

    task: "text" (whole image; a small paper-like image is checked line by line) | "markdown" (built from the
        checked lines; the decoder's own Markdown if line finding fails) | "json" (regions from the checked lines)
        | "kv" (form fields, each value re-read from its box)
    line=True: the image is one text line; a second reader (CTC) checks it and disagreements are marked.
    ask: a free-form instruction instead of a task.
    page=True (or "lines"): whole page, found block by block and line by line at the original resolution,
        every line read and checked. page="layout": the older decoder layout pass first (experimental).
    -> dict(text=..., stop='eos'|'cap'|'loop', ...)
    """
    from . import infer as I
    if ask:
        hit = I.ask_field(model, image, charset, ask) if "askkv" not in I.OFF else None
        if hit:
            return hit
        text, stop = I.ask(model, image, ask, "json")
        return dict(text=text, stop=stop)
    if line:
        r = I.read_lines(model, [I.upright(image)[0]], [False], charset)[0]
        return dict(text=r["text"], stop=r["stop"], marked=I.mark(r["text"], r["uncertain"]),
                    agreement=round(r["agreement"], 3), uncertain=r["uncertain"])
    if page and page != "layout":
        p = I.read_page_lines(model, image, charset)
        stops = [l.get("stop", "eos") for b in p["blocks"] for l in b["lines"]]
        stop = "loop" if "loop" in stops else "cap" if "cap" in stops else "eos"   # worst line decides
        return dict(text=p["text"], marked=p["marked"], stop=stop, blocks=p["blocks"], regions=p["blocks"], ok=True,
                    line_stops={s: stops.count(s) for s in set(stops)})
    if page:
        p = I.read_page(model, image, charset)
        return dict(text=I.to_markdown(p), stop=p["layout_stop"], regions=p["regions"], ok=p["ok"])
    if task == "markdown" and "md" not in I.OFF:
        p = I.read_page_lines(model, image, charset)
        if not p.get("fallback"):
            text, marked = I.page_markdown(p, image.shape[0])
            return dict(text=text, marked=marked, stop="eos", blocks=p["blocks"])
    if task == "json" and "json" not in I.OFF:
        p = I.read_page_lines(model, image, charset)
        if not p.get("fallback"):
            return dict(text=I.page_regions(p, image.shape[0]), stop="eos", blocks=p["blocks"])
    if task == "kv" and "kv" not in I.OFF:
        return I.read_kv_checked(model, image, charset)
    if task == "text":
        return I.text_with_line_check(model, image, charset)
    text, info = I.llm_read(model, [image], task)[0]
    return dict(text=text, stop=info["stop"])
