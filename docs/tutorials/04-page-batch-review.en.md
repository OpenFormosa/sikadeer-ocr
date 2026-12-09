# Tutorial 4: Full-page OCR, batch processing and human review

**Goal:** Process large batches or long documents while minimizing what a person has to check.

## 1. Double-check a single line: `--line`

```bash
python scripts/ocr.py phone_field.jpg --line
```

```
== phone_field.jpg [0.3s]
電話：0912-3⟦4|9⟧5-678
```

The model reads the same line with two recognizers:

- **Decoder:** Uses context and is better at reading messy handwriting, but it may guess characters to make the result read naturally.
- **CTC verification head:** Looks only at character shapes, not meaning.

`⟦4|9⟧` means the decoder read 4 and CTC read 9. The output preserves both readings instead of silently choosing one. In Python, `read(..., line=True)` also returns `agreement` (a score from 0 to 1) and a list of positions where the recognizers disagree.

**Why this matters:** For forms, an incorrect result that looks plausible is worse than an unreadable result. Marking disagreements lets a reviewer focus on the flagged characters.

## 2. Read a full page: `--page`

```bash
python scripts/ocr.py page.png --page --out page.json
```

This mode works as follows:

1. At the **original resolution**, image processing—not the model—detects text blocks and splits each block into lines. It first erases borders and table lines, avoids reading text inside a border twice, and keeps article numbers with their corresponding lines.
2. Both recognizers read each line and cross-check their results. If the decoder repeats text or produces an overly long result for a line, the model falls back to the CTC reading and flags the whole line.

The output includes `⟦…|…⟧` markers. In `page.json`, each block has `lines`, each line has `agreement`, `uncertain`, and `stop`, and the top-level `line_stops` counts how each line ended.

**Why not read the full page in one pass:** The model sees images with a maximum of 1280 pixels on the longest side. After a 200 dpi A4 page is resized, printed characters are only about 17 pixels high. Generating about 800 characters at once also makes it easier to repeat text or skip lines. On a public legal-document test page, the character error rate was 21.4% in one pass and 7.9% line by line. Excluding the header icon brought the line-by-line error rate down to 0.12%.

**When not to use `--page`:** The line segmentation is designed for printed documents on white backgrounds. It can split signs, street scenes, and photos of handwriting into small fragments. When reading those fragments, the decoder may invent addresses or phone numbers. Use the default mode on the whole image instead.

**The older approach** generates JSON for the full-page layout before splitting the page into lines. It is still available as `--page-layout` for comparison, but its error rate is noticeably higher.

## 3. Process a batch of images

```bash
python scripts/ocr.py scans/*.jpg --task kv --out results.json
```

The model loads once and then reads the images one at a time. To speed things up in Python, pass multiple images to `sikadeer_ocr.infer.llm_read` together. Images of similar sizes are grouped into the same batch.

## 4. Suggested rules for human review

| Condition | What to do |
| --- | --- |
| `stop` is not `eos` (check `line_stops` in `--page` mode) | Find those lines, crop them more tightly, and read them again. |
| `agreement` is below 0.9, or the output contains `⟦…\|…⟧` | Check the flagged characters by hand. |
| The JSON `status` is `repaired` or `invalid` | Fill in the last few fields by hand. |
| National ID numbers, phone numbers, and amounts | Always read them again with `--line`. |

Treat these thresholds as a starting point and adjust them for your own data.

Next: [Tutorial 5: Fine-tune on your own data](05-finetune.en.md) (in Chinese)
