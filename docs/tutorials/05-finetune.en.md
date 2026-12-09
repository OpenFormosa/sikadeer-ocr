# Tutorial 5: Fine-tune on your own data

**Goal:** Use a few hundred to a few thousand of your own images to improve recognition of your form layouts or handwriting.

## 1. Decide whether to fine-tune

First, use `scripts/evaluate.py` to measure the current error rate. Consider fine-tuning if the model makes especially frequent errors on a particular kind of image, such as application forms with a fixed layout. If it only misreads a few images, cropping them or switching to `--line` is usually enough.

## 2. Prepare your data

Use one JSON object per line, with one line for each image:

```json
{"image": "forms/0001.jpg", "task": "text", "target": "王小明"}
{"image": "forms/0002.jpg", "task": "kv", "target": "{\"schema_version\":\"twocr_v1\",\"fields\":[{\"key\":\"電話\",\"value\":\"0912-345-678\",\"source\":\"handwritten\",\"bbox\":[212,170,520,210]}]}"}
{"image": "forms/0003.jpg", "prompt": "只讀電話欄", "target": "0912-345-678"}
{"image": "lines/0004.jpg", "task": "text", "target": "0912-345-678", "line": true}
```

- `task` is one of `text`, `markdown`, `json`, or `kv`. `prompt` is a free-form instruction. If `prompt` is set, `task` is ignored.
- `line: true` indicates that the image contains just one line of text. This example is also used to train the CTC verification head.
- The reference answer should match **exactly what's written on the page**, including any mistakes.
- Set aside at least 50 images for validation. Do not include any of those images in the training set.

**Handling personal data:** Make sure you have the right to use the images. The fine-tuned model may memorize some of the content. Do not release fine-tuned models that contain personal data.

## 3. Start training

```bash
python scripts/finetune.py --train train.jsonl --valid valid.jsonl --image-root data/ --out runs/my_forms
```

Default settings and why they're used:

| Setting | Default | Why |
| --- | --- | --- |
| Vision encoder | Frozen | It already recognizes strokes, and fine-tuning it on a small dataset can quickly degrade that ability. Only add `--train-encoder` once you have more than 10,000 images. |
| Learning rate | 2e-5, cosine schedule, 5% warmup | Small updates help preserve what the model already knows. |
| CTC weight | 0.3 | The verification head also learns to read your text, while training still prioritizes the decoder. |
| Batch size | Determined automatically by pixel count (`--max-pixels`) | This keeps memory usage stable when image sizes vary. |
| Epochs | 3 | Evaluate every 200 steps and keep only the checkpoint with the lowest validation character error rate (CER). |

If you run out of GPU memory, lower `--max-pixels`, add `--grad-accum 4`, or add `--grad-checkpoint`.

## 4. Evaluate and use the fine-tuned model

```bash
python scripts/evaluate.py --data test.jsonl --image-root data/ --model runs/my_forms/best
python scripts/ocr.py new_form.jpg --model runs/my_forms/best --task kv
```

`runs/my_forms/best` uses the same format as the officially downloadable model, so the same commands work without changes. Make sure to compare CER before and after fine-tuning on **the same test set**, and check whether performance got worse on other kinds of images.

## 5. Share your results

If your data can be made public, you're welcome to share your results on [Discord](https://discord.gg/N4YnrjjcW7). The community works together to build evaluation sets that everyone can use.
