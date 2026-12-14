<!-- Draft: not public until Eric has reviewed it. Items marked [TBC] need his decision. -->

<p align="center"><img src="assets/banner.png" alt="SikaDeer-OCR" width="100%"></p>

# SikaDeer-OCR

SikaDeer-OCR is an open OCR model that reads Taiwanese handwriting and printed documents, for anyone who needs to turn paper forms, notes and documents into data. With 1.2 B parameters, it reads 84.6 % of handwritten form fields exactly right on 30 real handwritten forms, close to a general model more than 20 times its size (85.9 %) [TBC].

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache%202.0-0b6b50?style=flat-square" alt="License: Apache 2.0"></a>
  <a href="https://huggingface.co/OpenFormosa/sikadeer-ocr"><img src="https://img.shields.io/badge/Hugging%20Face-model-154f83?style=flat-square" alt="Hugging Face"></a>
  <a href="https://ocr.openformosa.com/"><img src="https://img.shields.io/badge/demo-try%20it-c64332?style=flat-square" alt="Demo"></a>
  <img src="https://img.shields.io/badge/python-3.10%E2%80%933.13-64584c?style=flat-square" alt="Python 3.10 to 3.13">
  <a href="https://discord.gg/N4YnrjjcW7"><img src="https://img.shields.io/badge/Discord-join-17120d?style=flat-square" alt="Discord"></a>
</p>

<p align="center"><a href="README.md">繁體中文</a> · <b>English</b></p>

<p align="center">
  <a href="https://ocr.openformosa.com/">Demo</a> · <a href="https://huggingface.co/OpenFormosa/sikadeer-ocr">Model</a> · <a href="docs/">Docs</a> · <a href="https://openformosa.com/community/">Community</a>
</p>

## Why

On a community sign-up form, the phone number reads "0912-345-678" and the name is a hurried "王小明". General open OCR models often turn messy Traditional Chinese handwriting into fluent text that is not on the page, and they do not say when they are unsure.
SikaDeer-OCR is trained for the way Taiwan writes, and a second reader that looks only at character shapes checks every line. Where the two disagree, both readings are marked, so a person only needs to look at those characters.
The Formosan sika deer is endemic to Taiwan; its white spots look like a page of characters waiting to be read.

## Quick start

1. Accept the access form on the [model page](https://huggingface.co/OpenFormosa/sikadeer-ocr), then install:

   ```bash
   git clone https://github.com/OpenFormosa/sikadeer-ocr && cd sikadeer-ocr
   pip install -r requirements.txt
   huggingface-cli login
   ```

2. Read an example image:

   ```bash
   python scripts/ocr.py examples/handwriting_line.jpg
   ```

3. The first run downloads about 2.5 GB of weights. On success you will see `王小明明天下午三點到臺北車站`.

## Installation

| Item | Requirement |
| --- | --- |
| Python | 3.10 to 3.13 |
| OS | Linux, macOS, Windows |
| Hardware | NVIDIA GPU with 8 GB or more recommended; CPU and Apple Silicon work, but slower |
| Memory and disk | about 6 GB RAM, 3 GB disk |

With an NVIDIA GPU, also install the Mamba kernels (optional; without them everything still runs, only slower):

```bash
pip install -e ".[gpu]" --no-build-isolation
```

Tested combination: `torch==2.11.0` (CUDA 13.0), `mamba-ssm==2.3.2.post1`, `causal-conv1d==1.6.2.post1`. Newer PyTorch releases may fail to build `mamba-ssm`; if the build fails, install these versions first.

## Usage

### Read all text in an image

```bash
python scripts/ocr.py photo.jpg
```

### Form fields as JSON

```bash
python scripts/ocr.py form.jpg --task kv
```

### One line, checked by a second reader

Disagreements are marked as `⟦decoder|CTC⟧`.

```bash
python scripts/ocr.py phone_field.jpg --line
```

### A whole page: line by line, uncertain spots marked

```bash
python scripts/ocr.py page.png --page
```

The model sees at most 1280 px on the long side, so a shrunk page makes characters too small. `--page` reads line by line at the original resolution and marks where the two readers disagree as `⟦decoder|CTC⟧`. It is meant for printed documents on a plain background; use the default mode for signs, photos and handwriting.

### A free-form instruction

```bash
python scripts/ocr.py form.jpg --ask "電話欄寫了什麼？"
```

### Several images, results saved

```bash
python scripts/ocr.py a.jpg b.jpg c.jpg --out results.json
```

## Results

| System | Params | Handwritten form fields exactly right ↑ |
| --- | ---: | ---: |
| Qwen3.8-27B [TBC] | 27B | 85.9 % |
| **SikaDeer-OCR** | **1.2B** | **84.6 %** |
| Qwen3.5-4B | 4B | 78.7 % |
| Chandra OCR 2 | 5.3B | 73.6 % |
| GLM-OCR | 1.3B | 59.5 % |
| Qwen3.5-0.8B | 0.8B | 56.2 % |
| PaddleOCR-VL | 0.96B | 51.8 % |

**How to read this:** out of 100 handwritten fields, SikaDeer-OCR gets about 85 exactly right.

The test set is 30 forms filled in by hand by real people, 13 handwritten fields each. It is internal and not published because it contains personal data. Results on print, vertical text, signs and handwritten digits are in the [model card](https://huggingface.co/OpenFormosa/sikadeer-ocr).

**Public test (reproducible):** 30 pages of Taiwanese laws, character error rate **0.12 %** (page-header logo excluded; 7.9 % with it); 10 pages of US NIST documents, **6.7 %** (median 3.8 %). Lines without a cross-check flag have about 0.05 % CER. Test pages and scoring code are in [`eval/`](eval/).

## Documentation

Tutorials (English):

- [1. Install and read your first image](docs/tutorials/01-install.en.md)
- [2. Read text and documents](docs/tutorials/02-read.en.md)
- [3. Forms, JSON and instructions](docs/tutorials/03-forms-and-instructions.en.md)
- [4. Full pages, batching and human review](docs/tutorials/04-page-batch-review.en.md)
- [5. Fine-tune on your own data](docs/tutorials/05-finetune.en.md)

The Traditional Chinese versions and the plain-language usage report are under [docs/](docs/).

## Limitations

- Dot leaders in tables of contents are removed before reading and put back after, so the number of dots may differ; unseen proper names may be read as similar words (usually flagged).
- Use `--page`, `--task markdown` or `--task json` for full printed pages; all three read line by line. The default mode reads the whole image in one pass, so crop large documents first. `--page` is not for signs or photos.
- Vertical book pages and street photos are weaker than print: about 10 to 17 errors per 100 characters. Vertical text can come out with its columns in the wrong order or with parts repeated ([#3](https://github.com/OpenFormosa/sikadeer-ocr/issues/3), case 9); check it by hand.
- Zhuyin (bopomofo) and tone marks are not supported: the training data has almost none, so zhuyin in textbooks, practice cards or children's books is missed or misread (#3, case 3).
- Look-alike characters can be misread without a flag, for example 園 as 邑; English can lose or gain a letter, or turn an underscore into a space (#3, cases 1, 2 and 8).
- Miswritten characters are transcribed as written; crossed-out characters are skipped.
- Tables, seals, signatures and checkboxes are not cross-checked line by line.
- Free-form instructions are less stable than the fixed tasks. A question about a field on a form returns the value checked by `--task kv`.
- Use `--task kv` for forms; a value that fails the check is marked `⟦value|?⟧`.
- The `source` field (handwritten or printed) is always `unknown` for now.
- Not tested on Simplified Chinese, Japanese, long English handwriting or classical texts.
- Check results by hand before they enter medical, legal, financial or civil records.

## Contributing

OpenFormosa is a community project, and everyone can contribute.

- Questions and discussion: [Discord](https://discord.gg/N4YnrjjcW7) or the [community page](https://openformosa.com/community/)
- Report misreads: [Issues](../../issues). Please mask personal data in images first.
- Contributions: read [CONTRIBUTING.md](CONTRIBUTING.md)
- Contact: <hello@openformosa.com>
- Security: <security@openformosa.com> (please do not open a public issue)
- Code of conduct: [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md), reports to <conduct@openformosa.com>

## License

The code and documentation in this repository are released under the [Apache License 2.0](LICENSE), © 2026 OpenFormosa contributors.

The model weights are also released under the Apache License 2.0.

## Acknowledgements

See the [acknowledgements on the OpenFormosa website](https://openformosa.com/community/#thanks).

## Citation

```bibtex
@misc{openformosasikadeer2026,
  title  = {SikaDeer-OCR: Traditional Chinese Handwriting and Document OCR for Taiwan},
  author = {OpenFormosa contributors},
  year   = {2026},
  url    = {https://github.com/OpenFormosa/sikadeer-ocr}
}
```
