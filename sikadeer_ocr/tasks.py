"""Tasks, prompts and output formats.

Four tasks share one model. The prompt is a fixed short string per task, so the
model never has to interpret free-form instructions (the backbone's model card
says free-form instruction following is unreliable).

text      faithful transcription, one visual line per output line
markdown  logical document: wrapped lines re-joined, headings / tables marked
json      grounded regions in reading order (type, source, bbox, text)
kv        form fields (key, value, bbox of the value)

All JSON is emitted compactly with a fixed key order. bbox = [x0,y0,x1,y1] as
integers 0..999 relative to the image (independent of resize).
"""
from __future__ import annotations

import json

import jsonschema

SCHEMA_VERSION = "twocr_v1"
TASKS = ("text", "markdown", "json", "kv")
PROMPTS = {
    "text": "<|ocr|>逐行辨識圖中文字。",
    "markdown": "<|ocr|>將圖中文件轉成 Markdown。",
    "json": "<|ocr|><|bbox|>依閱讀順序輸出各區塊的 JSON。",
    "kv": "<|ocr|><|bbox|>擷取表單欄位，輸出 JSON。",
}
REGION_TYPES = ["heading", "paragraph", "line", "list", "table", "key_value", "signature", "seal", "figure", "unknown"]
SOURCES = ["handwritten", "printed", "mixed", "stamp", "unknown"]
_BBOX = {"type": "array", "items": {"type": "integer", "minimum": 0, "maximum": 999}, "minItems": 4, "maxItems": 4}

JSON_SCHEMA = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "type": "object", "additionalProperties": False, "required": ["schema_version", "regions"],
    "properties": {
        "schema_version": {"const": SCHEMA_VERSION},
        "regions": {"type": "array", "items": {
            "type": "object", "additionalProperties": False, "required": ["type", "source", "bbox", "text"],
            "properties": {"type": {"enum": REGION_TYPES}, "source": {"enum": SOURCES}, "bbox": _BBOX,
                           "text": {"type": "string"}}}},
    },
}
KV_SCHEMA = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "type": "object", "additionalProperties": False, "required": ["schema_version", "fields"],
    "properties": {
        "schema_version": {"const": SCHEMA_VERSION},
        "title": {"type": "string"},
        "fields": {"type": "array", "items": {
            "type": "object", "additionalProperties": False, "required": ["key", "value", "source", "bbox"],
            "properties": {"key": {"type": "string"}, "value": {"type": "string"}, "source": {"enum": SOURCES},
                           "bbox": _BBOX}}},
    },
}
_VALIDATORS = {"json": jsonschema.Draft202012Validator(JSON_SCHEMA), "kv": jsonschema.Draft202012Validator(KV_SCHEMA)}


def norm_bbox(box, width, height):
    x0, y0, x1, y1 = box
    f = lambda v, s: max(0, min(999, int(round(v / s * 999))))
    return [f(x0, width), f(y0, height), f(x1, width), f(y1, height)]


def dump(obj):
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"))


def regions_target(regions, width, height):
    """regions: list of dict(type, source, box(pixels), text) in reading order."""
    return dump({"schema_version": SCHEMA_VERSION, "regions": [
        {"type": r["type"], "source": r["source"], "bbox": norm_bbox(r["box"], width, height), "text": r["text"]}
        for r in regions]})


def kv_target(fields, width, height, title=None):
    obj = {"schema_version": SCHEMA_VERSION}
    if title:
        obj["title"] = title
    obj["fields"] = [{"key": f["key"], "value": f["value"], "source": f["source"],
                      "bbox": norm_bbox(f["box"], width, height)} for f in fields]
    return dump(obj)


def parse_structured(task, text):
    """Parse a model output for a structured task.

    Returns (obj, status): status is 'valid', 'repaired' (truncated output cut back
    to the last complete list item, then valid) or 'invalid' (obj is None).
    """
    v = _VALIDATORS[task]
    try:
        obj = json.loads(text)
        if v.is_valid(obj):
            return obj, "valid"
    except json.JSONDecodeError:
        pass
    key = "regions" if task == "json" else "fields"
    cut = text.rfind("},{")
    while cut > 0:                       # drop trailing incomplete items
        try:
            obj = json.loads(text[:cut] + "}]}")
            if v.is_valid(obj) and key in obj:
                return obj, "repaired"
        except json.JSONDecodeError:
            pass
        cut = text.rfind("},{", 0, cut)
    return None, "invalid"
