import logging
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool

from app.config import ALLOWED_EXTENSIONS, settings
from app.schemas import (
    AnalysisResult,
    AskRequest,
    AskResponse,
    ExtractionResult,
    IndexedDocument,
    IndexResult,
)
from app.services.analyzer import analyze_text
from app.services.embeddings import get_embedder
from app.services.extractor import extract_document
from app.services.llm import LLMError, get_provider
from app.services.rag import answer_question, index_document
from app.services.vector_store import DocumentNotFound, VectorStore

log = logging.getLogger("docintel")


@asynccontextmanager
async def lifespan(_: FastAPI):
    """Load the heavy models BEFORE the first request, so no user waits for them."""
    if settings.preload_models:
        log.warning("Loading embedding model...")
        await run_in_threadpool(get_embedder)
        log.warning("Embedding model ready.")
    yield


app = FastAPI(
    lifespan=lifespan,
    title="DocIntel API",
    description="AI Document Intelligence — Arabic & English document understanding",
    version="0.4.0",
)

store = VectorStore(settings.index_dir)


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "llm_provider": settings.llm_provider}


async def _read_and_validate(file: UploadFile) -> bytes:
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in ALLOWED_EXTENSIONS:
        raise HTTPException(400, f"Unsupported file type '{suffix}'. Allowed: {sorted(ALLOWED_EXTENSIONS)}")

    data = await file.read()
    if not data:
        raise HTTPException(400, "Empty file")
    if len(data) > settings.max_file_size_mb * 1024 * 1024:
        raise HTTPException(413, f"File is larger than {settings.max_file_size_mb} MB")
    return data


async def _extract(filename: str, data: bytes) -> ExtractionResult:
    try:
        # OCR is CPU-heavy, so run it off the event loop
        return await run_in_threadpool(extract_document, filename, data)
    except Exception as exc:  # corrupted PDF, unreadable image, ...
        raise HTTPException(422, f"Could not process the document: {exc}") from exc


@app.post("/documents/extract", response_model=ExtractionResult)
async def extract(file: UploadFile = File(...)) -> ExtractionResult:
    data = await _read_and_validate(file)
    return await _extract(file.filename, data)


@app.post("/documents/analyze", response_model=AnalysisResult)
async def analyze(file: UploadFile = File(...)) -> AnalysisResult:
    data = await _read_and_validate(file)
    extraction = await _extract(file.filename, data)

    start = time.perf_counter()
    try:
        provider = get_provider()
        analysis = await run_in_threadpool(analyze_text, extraction.full_text, provider)
    except LLMError as exc:
        raise HTTPException(502, str(exc)) from exc

    return AnalysisResult(
        extraction=extraction,
        analysis=analysis,
        llm_provider=provider.name,
        llm_time_sec=round(time.perf_counter() - start, 2),
    )


# ---------- Step 3: chat with your document ----------
@app.post("/documents/index", response_model=IndexResult)
async def index(file: UploadFile = File(...)) -> IndexResult:
    """Read a document and prepare it for questions. Returns the doc_id to ask with."""
    data = await _read_and_validate(file)
    extraction = await _extract(file.filename, data)
    try:
        return await run_in_threadpool(index_document, extraction, get_embedder(), store)
    except LLMError as exc:
        raise HTTPException(422, str(exc)) from exc


@app.get("/documents", response_model=list[IndexedDocument])
def list_documents() -> list[IndexedDocument]:
    return store.list_documents()


@app.post("/documents/{doc_id}/ask", response_model=AskResponse)
async def ask(doc_id: str, body: AskRequest) -> AskResponse:
    try:
        return await run_in_threadpool(
            answer_question, doc_id, body.question, get_embedder(), store, get_provider(), body.top_k
        )
    except DocumentNotFound as exc:
        raise HTTPException(404, "Document not found. Index it first with /documents/index") from exc
    except LLMError as exc:
        raise HTTPException(502, str(exc)) from exc
