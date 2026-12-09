"""SikaDeer-Flash-OCR: the encoder and CTC head of SikaDeer-OCR, small enough for a browser."""
from .model import FlashOCR, SikaDeerFlash, ctc_decode

__all__ = ["FlashOCR", "SikaDeerFlash", "ctc_decode"]
__version__ = "1.0.0"
