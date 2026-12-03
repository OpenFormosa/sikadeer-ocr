"""SikaDeer-OCR: Traditional Chinese handwriting and print OCR (OpenFormosa)."""
from .api import build, load, read  # noqa: F401
from .model import SikaDeerOCR  # noqa: F401
from .tasks import PROMPTS, TASKS  # noqa: F401

__version__ = "1.0.0"
