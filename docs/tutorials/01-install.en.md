# Tutorial 1: Install SikaDeer-OCR and read your first image

**Goal:** Read your first image on your computer to make sure your setup works. Allow about 10 minutes.

## 1. Request download access

Access to the model is gated. Open the [model page](https://huggingface.co/OpenFormosa/sikadeer-ocr), fill out the form, and agree to the terms to submit your request. Access is granted automatically.

**Why access is gated:** The form makes sure users are aware of the acceptable use policy and lets us contact you if a safety issue is discovered. The license is still Apache 2.0.

## 2. Install

```bash
git clone https://github.com/OpenFormosa/sikadeer-ocr && cd sikadeer-ocr
python -m venv .venv && source .venv/bin/activate     # Windows：.venv\Scripts\activate
pip install -r requirements.txt
huggingface-cli login                                  # 貼上你的 Hugging Face token
```

On Windows, use `.venv\Scripts\activate` to activate the virtual environment. Paste your Hugging Face token when the login command prompts for it.

If you have an NVIDIA GPU, also install the Mamba acceleration packages:

```bash
pip install mamba-ssm causal-conv1d --no-build-isolation
```

We tested the following combination: `torch==2.11.0` (CUDA 13.0), `mamba-ssm==2.3.2.post1`, and `causal-conv1d==1.6.2.post1`. Newer versions of PyTorch may fail to build `mamba-ssm`. If you get a build error, try these versions first.

**Why this is optional:** Several layers in the Barbet decoder use Mamba2. Without these packages, the code falls back to a pure PyTorch implementation. The results are the same, but it runs more slowly.

## 3. Read your first image

```bash
python scripts/ocr.py examples/handwriting_line.jpg
```

The first run downloads about 2.5 GB of weights (BF16). Later runs reuse the downloaded weights. On success, you'll see:

```
[model loaded on cuda:0 in 12s]
== examples/handwriting_line.jpg [0.4s]
王小明明天下午三點到臺北車站
```

Compare the output with `examples/answers.txt`, which contains the expected text for each sample image.

## 4. Check your installation (no weights needed)

```bash
pip install pytest
python -m pytest tests -q
```

The tests create a tiny, randomly initialized model and exercise image reading, forms, full-page OCR, fine-tuning, and evaluation. If they all pass, the code and the installed package versions are compatible.

## Troubleshooting

| Symptom | Cause and what to do |
| --- | --- |
| `401` or `GatedRepoError` | You haven't requested access or signed in. Complete step 1 and run `huggingface-cli login`. |
| Slow loading, or one image takes several minutes | You're running on the CPU. Use a GPU if available, or crop the image to a smaller region. |
| `mamba-ssm` fails to build | You can skip it. The program still works. |
| Out of memory | You'll need at least about 6 GB of memory. |

Next: [Tutorial 2: Read text and documents](02-read.en.md)
