"""OCR engine wrapper.

The model is loaded once (lazily) because loading EasyOCR takes a few seconds.
The first run downloads the Arabic + English models (~100 MB) automatically.
"""
from functools import lru_cache

import numpy as np
from PIL import Image

from app.config import settings


@lru_cache(maxsize=1)
def _get_reader():
    import easyocr  # imported here so the app starts fast

    return easyocr.Reader(settings.ocr_languages, gpu=False)


def ocr_image(image: Image.Image) -> str:
    """Read text from a PIL image and return it as plain text."""
    reader = _get_reader()
    lines = reader.readtext(np.array(image.convert("RGB")), detail=0, paragraph=True)
    return "\n".join(line.strip() for line in lines if line.strip())
