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


# ---------- Step 3: chat with your document (RAG) ----------
class Chunk(BaseModel):
    chunk_id: int
    page_number: int
    text: str


class IndexResult(BaseModel):
    doc_id: str
    filename: str
    page_count: int
    chunk_count: int
    processing_time_sec: float


class IndexedDocument(BaseModel):
    doc_id: str
    filename: str
    chunk_count: int


class AskRequest(BaseModel):
    question: str = Field(..., min_length=2, max_length=1000)
    top_k: int | None = Field(default=None, ge=1, le=10)


class ChatAnswer(BaseModel):
    """What the LLM must return when answering a question."""

    answer: str = Field(description="The answer, in the same language as the question")
    answer_found: bool = Field(description="false if the context does not contain the answer")
    source_pages: list[int] = Field(description="Page numbers from the context that support the answer")


class SourceChunk(BaseModel):
    page_number: int
    text: str
    score: float


class AskResponse(BaseModel):
    question: str
    answer: str
    answer_found: bool
    cited_pages: list[int]
    sources: list[SourceChunk]
    time_sec: float
