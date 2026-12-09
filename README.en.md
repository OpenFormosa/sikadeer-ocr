# SikaDeer-Flash-OCR

SikaDeer-Flash-OCR is the small version of [SikaDeer-OCR](https://github.com/OpenFormosa/sikadeer-ocr). It keeps only the vision encoder and the CTC head, and drops the projector and the Barbet decoder. Parameters go from 1.22B to about 95M, roughly 1/13. The int8 version is about 130 MB and runs directly in a browser.

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache%202.0-0b6b50?style=flat-square" alt="License: Apache 2.0"></a>
  <a href="https://huggingface.co/OpenFormosa/sikadeer-flash-ocr"><img src="https://img.shields.io/badge/Hugging%20Face-model-154f83?style=flat-square" alt="Hugging Face"></a>
  <img src="https://img.shields.io/badge/python-3.10%2B-64584c?style=flat-square" alt="Python 3.10 or later">
  <a href="https://discord.gg/N4YnrjjcW7"><img src="https://img.shields.io/badge/Discord-join-17120d?style=flat-square" alt="Discord"></a>
</p>

<p align="center"><a href="README.md">繁體中文</a> · <b>English</b></p>

## Why

The full SikaDeer-OCR reads handwriting, turns forms into JSON, and finds fields from a one-sentence instruction. It also loads a 1.1B-parameter decoder and needs a GPU. Many tasks only need the printed text: scanned letters, regulations, papers, manuals.

The full model already has two readers. The decoder "writes sentences"; the CTC head only "looks at glyphs" and cross-checks the decoder line by line. We cut the CTC path out on its own. Lines are found with classical image processing, so no decoder is needed at all. Every line Flash reads is exactly the CTC reading of the full model, and the export script checks this.

The result is better than we expected. On public printed documents, CTC alone is close to the full model: 0.32% on regulations (full model 0.12%) and 6.37% on English NIST documents (full model 6.69%). The price is features: Flash only reads plain text line by line, and it is not meant for handwriting photos or street scenes.

## Quick start

**No install**: open [openformosa.com/try/flash-ocr](https://openformosa.com/try/flash-ocr/). Your image never leaves your computer.

**Python**:

```bash
git clone https://github.com/OpenFormosa/sikadeer-flash-ocr && cd sikadeer-flash-ocr
pip install -e .
```

```python
import cv2
from sikadeer_flash import SikaDeerFlash

ocr = SikaDeerFlash.from_pretrained("OpenFormosa/sikadeer-flash-ocr")   # ~380 MB; accept the access form on the model page first
img = cv2.cvtColor(cv2.imread("page.png"), cv2.COLOR_BGR2RGB)
print(ocr.read(img)["text"])
```

Other calls: `ocr.read_line(img, vertical=False)` for one line; `ocr.read_lines([a, b])` returns `(text, confidence per character)`; `ocr.read(img)["blocks"]` gives every line with its pixel box. Characters below 0.5 confidence are worth a second look (the web page highlights them).

## Results

Character error rate (CER, lower is better), same pages and scorer as SikaDeer-OCR ([eval/](eval/)): the first 3 pages of 10 Taiwanese regulations and 10 pages of 4 NIST publications, 200 dpi, reference = the PDF text layer.

| Test | Pages | Flash ↓ | Full SikaDeer-OCR ↓ |
| --- | ---: | ---: | ---: |
| Regulations (logo header masked) | 30 | 0.32 | 0.12 |
| NIST, English | 10 | 6.37 | 6.69 |
| NIST without 3 table-of-contents pages | 7 | 3.49 | 3.44 |

Most extra errors on the regulations are rare characters (for example 僱 is often dropped). They are in the character set; the CTC head simply has no language knowledge, and the full model's decoder fills them in.

| | Flash | Full |
| --- | ---: | ---: |
| Parameters | 95M | 1.22B |
| Weights | 380 MB (bf16 190 MB; int8 ONNX 130 MB) | 2.4 GB (bf16) |
| GPU, per page | 0.13 s | 4.4 s |
| CPU, 4 threads, per page (int8 ONNX) | 1.8 s | — |

## Quantization and the web page

`scripts/export_onnx.py` exports ONNX, optionally int8 or int4. int8 (130 MB) scores 0.33 / 6.37, the same as fp32. Only matrix multiplications are quantized; convolutions stay fp32 (onnxruntime-web has no ConvInteger). The browser version is in [web/](web/); [web/segment.js](web/segment.js) is a line-by-line port of [segment.py](src/sikadeer_flash/segment.py) without OpenCV, and a test checks that both cut exactly the same blocks and lines.

## Fine-tuning

CTC loss only, so a small GPU is enough. One line image per row: `{"image": "crops/0001.png", "text": "...", "vertical": false}`.

```bash
python scripts/finetune.py --model OpenFormosa/sikadeer-flash-ocr --train lines/train.jsonl --dev lines/dev.jsonl --out runs/my-flash
```

The character set (13,244 characters) does not change, so a fine-tuned model exports to the web page in the same way.

## Limitations

- Plain text only. For JSON, Markdown or instructions, use the full SikaDeer-OCR.
- Not for handwriting photos or street signs: the classical line finder cuts them into fragments that are not text.
- Rare characters are dropped or misread more often than with the full model.
- Symbols outside the character set (such as ※ and curly quotes) cannot be read.
- Proofread official, legal and medical documents.

## License, thanks, citation

Code, documentation and weights: [Apache License 2.0](LICENSE), © 2026 OpenFormosa contributors. Acknowledgements: [openformosa.com/community/#thanks](https://openformosa.com/community/#thanks).

```bibtex
@misc{openformosasikadeerflash2026,
  title  = {{SikaDeer-Flash-OCR}: A Small CTC Text Recognizer for Traditional Chinese that Runs in the Browser},
  author = {{OpenFormosa contributors}},
  year   = {2026},
  url    = {https://github.com/OpenFormosa/sikadeer-flash-ocr}
}
```
