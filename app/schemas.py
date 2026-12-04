from enum import Enum

from pydantic import BaseModel, Field


class ExtractionMethod(str, Enum):
    NATIVE = "native"  # text was already inside the PDF
    OCR = "ocr"        # text was read from an image


class PageResult(BaseModel):
    page_number: int = Field(..., ge=1)
    text: str
    method: ExtractionMethod
    char_count: int


class ExtractionResult(BaseModel):
    filename: str
    file_type: str
    page_count: int
    pages: list[PageResult]
    full_text: str
    processing_time_sec: float
