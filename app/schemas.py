from enum import Enum

from pydantic import BaseModel, Field


# ---------- Step 1: text extraction ----------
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


# ---------- Step 2: understanding ----------
class DocumentType(str, Enum):
    INVOICE = "invoice"
    RECEIPT = "receipt"
    CONTRACT = "contract"
    ID_CARD = "id_card"
    CV = "cv"
    ACADEMIC = "academic"      # lectures, sections, papers, exams
    LETTER = "letter"
    REPORT = "report"
    OTHER = "other"


class KeyField(BaseModel):
    name: str = Field(description="Field name in snake_case English, e.g. invoice_number, total_amount")
    value: str = Field(description="Value exactly as written in the document")


class DocumentAnalysis(BaseModel):
    """What the LLM must return. Pydantic validates it, so bad JSON never reaches the user."""

    document_type: DocumentType
    language: str = Field(description="Main language: ar, en, or mixed")
    title: str = Field(description="A short title for the document")
    summary: str = Field(description="2-4 sentence summary, written in the document's main language")
    key_fields: list[KeyField] = Field(description="The most important data points in the document")
    confidence: float = Field(ge=0, le=1, description="How confident you are in the document_type")


class AnalysisResult(BaseModel):
    extraction: ExtractionResult
    analysis: DocumentAnalysis
    llm_provider: str
    llm_time_sec: float
