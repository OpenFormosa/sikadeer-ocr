# Feedback images, 12/16 (job on one 20 GB GPU, model OpenFormosa/sikadeer-ocr)

146 synthetic images (8 two-line board texts x paper / green / black x small / medium / large characters x 2 fonts,
plus a similar-names sheet per font) and two frames cut from the user's video. Mean CER / exact images, 16 per cell.

| ground | size | before (released) | after (polarity + line reading) | after + scale |
|---|---|---|---|---|
| black | l | 0.023, 13/16 | 0.106, 9/16 | 0.101, 10/16 |
| black | m | 0.000, 16/16 | 0.253, 14/16 | 0.254, 13/16 |
| black | s | 0.000, 16/16 | 0.000, 16/16 | 0.000, 16/16 |
| green | l | 0.023, 13/16 | 0.119, 7/16 | 0.061, 11/16 |
| green | m | 0.000, 16/16 | 0.066, 11/16 | 0.050, 10/16 |
| green | s | 0.000, 16/16 | 0.000, 16/16 | 0.000, 16/16 |
| paper | l | 0.325, 9/16 | 0.325, 9/16 | 0.319, 9/16 |
| paper | m | 0.192, 9/16 | 0.192, 9/16 | 0.183, 10/16 |
| paper | s | 0.106, 15/16 | 0.106, 15/16 | 0.106, 15/16 |

What this says
- The released whole-image reading already reads boards well. Reading them line by line after inverting is worse:
  large 十 becomes 一, and dust-only crops are read as text. So the board switches stay off by default.
- The user's blackboard frame is read correctly by every variant, including the released one. The reported
  「茶飲旅食地」 does not reproduce from the video frame; the user tested the 11/26 test package, older than the
  public code. The original image and command are needed to say more.
- 睛 -> 晴 reproduces (frame and synthetic sheets), and the CTC head also reads 晴, so no cross-check can flag it.
  This is a visual confusion of the model (目 vs 日 on the left), to be fixed in training (look-alike name lines).
- Large characters on paper (one sixth of the image height) are the weakest case here (9/16 exact) for every variant.
