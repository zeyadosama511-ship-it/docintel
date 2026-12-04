"""Turn an uploaded file (PDF or image) into text, page by page.

Strategy (this is the "smart" part):
- Digital PDF page  -> read the embedded text directly (fast, 100% accurate).
- Scanned PDF page  -> render it as an image, then OCR it.
- Image file        -> OCR it.
"""
import io
import time
from pathlib import Path
from typing import Callable

from PIL import Image

from app.config import settings
from app.schemas import ExtractionMethod, ExtractionResult, PageResult

OcrFn = Callable[[Image.Image], str]


def _default_ocr(image: Image.Image) -> str:
    from app.services.ocr import ocr_image

    return ocr_image(image)


def _extract_pdf(data: bytes, ocr: OcrFn) -> list[PageResult]:
    import fitz  # PyMuPDF

    pages: list[PageResult] = []
    with fitz.open(stream=data, filetype="pdf") as doc:
        for i, page in enumerate(doc, start=1):
            text = page.get_text("text").strip()
            method = ExtractionMethod.NATIVE

            if len(text) < settings.min_chars_for_native_text:
                pix = page.get_pixmap(dpi=settings.ocr_dpi)
                image = Image.open(io.BytesIO(pix.tobytes("png")))
                text = ocr(image)
                method = ExtractionMethod.OCR

            pages.append(PageResult(page_number=i, text=text, method=method, char_count=len(text)))
    return pages


def _extract_image(data: bytes, ocr: OcrFn) -> list[PageResult]:
    image = Image.open(io.BytesIO(data))
    text = ocr(image)
    return [PageResult(page_number=1, text=text, method=ExtractionMethod.OCR, char_count=len(text))]


def extract_document(filename: str, data: bytes, ocr: OcrFn | None = None) -> ExtractionResult:
    """Main entry point. `ocr` can be swapped out (useful for tests)."""
    ocr = ocr or _default_ocr
    start = time.perf_counter()

    suffix = Path(filename).suffix.lower()
    if suffix == ".pdf":
        pages = _extract_pdf(data, ocr)
        file_type = "pdf"
    else:
        pages = _extract_image(data, ocr)
        file_type = "image"

    return ExtractionResult(
        filename=filename,
        file_type=file_type,
        page_count=len(pages),
        pages=pages,
        full_text="\n\n".join(p.text for p in pages),
        processing_time_sec=round(time.perf_counter() - start, 2),
    )
