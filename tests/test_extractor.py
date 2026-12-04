"""Tests use a fake OCR function, so they run in a second without downloading models."""
import io

import fitz
from PIL import Image

from app.schemas import ExtractionMethod
from app.services.extractor import extract_document


def fake_ocr(image: Image.Image) -> str:
    return "FAKE OCR TEXT"


def make_pdf(texts: list[str]) -> bytes:
    doc = fitz.open()
    for t in texts:
        page = doc.new_page()
        if t:
            page.insert_text((72, 72), t)
    data = doc.tobytes()
    doc.close()
    return data


def test_digital_pdf_uses_native_text():
    pdf = make_pdf(["Invoice number 12345, total amount 500 EGP, thank you"])
    result = extract_document("invoice.pdf", pdf, ocr=fake_ocr)
    assert result.page_count == 1
    assert result.pages[0].method == ExtractionMethod.NATIVE
    assert "12345" in result.full_text


def test_empty_pdf_page_falls_back_to_ocr():
    pdf = make_pdf(["This page has plenty of real text inside it to read", ""])
    result = extract_document("mixed.pdf", pdf, ocr=fake_ocr)
    assert [p.method for p in result.pages] == [ExtractionMethod.NATIVE, ExtractionMethod.OCR]
    assert result.pages[1].text == "FAKE OCR TEXT"


def test_image_goes_to_ocr():
    buf = io.BytesIO()
    Image.new("RGB", (100, 50), "white").save(buf, format="PNG")
    result = extract_document("scan.png", buf.getvalue(), ocr=fake_ocr)
    assert result.file_type == "image"
    assert result.pages[0].method == ExtractionMethod.OCR
