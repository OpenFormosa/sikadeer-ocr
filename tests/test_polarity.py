"""Light writing on a dark ground (blackboard, white-on-dark sign) is found and turned into dark ink on light paper."""
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from sikadeer_ocr import infer as I  # noqa: E402
from sikadeer_ocr import preprocess as D  # noqa: E402

EX = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "examples")


def board(ground, ink, lines=3, size=(900, 1600), seed=0):
    """Text-like strokes: rows of small character boxes, each with a few strokes."""
    rng = np.random.default_rng(seed)
    img = np.empty((*size, 3), np.uint8); img[:] = ground
    for r in range(lines):
        y = 120 + r * 220
        for c in range(14):
            x = 100 + c * 100
            for _ in range(4):
                p = (x + int(rng.integers(0, 70)), y + int(rng.integers(0, 70)))
                q = (x + int(rng.integers(0, 70)), y + int(rng.integers(0, 70)))
                cv2.line(img, p, q, ink, 7)
    noise = rng.normal(0, 8, img.shape)
    return np.clip(img + noise, 0, 255).astype(np.uint8)


def test_board_is_found_and_inverted():
    for ground in ((38, 58, 46), (25, 25, 25), (20, 60, 140)):
        img = board(ground, (230, 230, 225))
        assert D.light_on_dark(img)
        up, inv = D.normalize_polarity(img)
        assert inv and up.shape == img.shape and np.median(up) > 180   # light ground now
        assert I.is_document(up) and not I.is_document(img)            # the line check now applies


def test_paper_is_left_alone():
    assert not D.light_on_dark(board((245, 244, 238), (20, 20, 20)))
    for name in ("synthetic_form.jpg", "handwriting_phone.jpg", "handwriting_line.jpg", "synthetic_printed_page.jpg"):
        img = cv2.cvtColor(cv2.imread(os.path.join(EX, name)), cv2.COLOR_BGR2RGB)
        up, inv = D.normalize_polarity(img)
        assert not inv and up is img


def test_white_on_black_page_reads_like_the_page():
    """A printed page shown white on black: same polarity decision, same blocks and lines as the page itself."""
    page = cv2.cvtColor(cv2.imread(os.path.join(EX, "synthetic_printed_page.jpg")), cv2.COLOR_BGR2RGB)
    neg = 255 - page
    assert D.light_on_dark(neg)
    up, inv = D.normalize_polarity(neg)
    assert inv
    assert len(I.find_blocks(up)) == len(I.find_blocks(page))
    assert len(I.split_lines(up)[1]) == len(I.split_lines(page)[1])


def test_form_value_is_checked_by_the_ctc_reader():
    """A value the decoder 'confirms' only with its own line reading is not confirmed: the CTC head decides."""
    lines = [dict(text="姓名：杜雨晴", ctc="姓名:杜雨睛"), dict(text="電話：0912-345-678", ctc="電話:0912-345-678")]
    assert I.check_value("0912-345-678", lines)["status"] == "confirmed"
    c = I.check_value("杜雨晴", lines)
    assert c["status"] == "differs" and c["ctc"] == "杜雨睛"
    assert I.check_value("王小明", lines)["status"] == "flagged"
    assert I.check_value("", lines)["status"] == "empty"
    assert I.NAME_KEY.search("申請人姓名") and not I.NAME_KEY.search("電話")
