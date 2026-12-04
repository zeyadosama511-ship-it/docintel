from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool

from app.config import ALLOWED_EXTENSIONS, settings
from app.schemas import ExtractionResult
from app.services.extractor import extract_document

app = FastAPI(
    title="DocIntel API",
    description="AI Document Intelligence — Arabic & English document understanding",
    version="0.1.0",
)


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/documents/extract", response_model=ExtractionResult)
async def extract(file: UploadFile = File(...)) -> ExtractionResult:
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in ALLOWED_EXTENSIONS:
        raise HTTPException(400, f"Unsupported file type '{suffix}'. Allowed: {sorted(ALLOWED_EXTENSIONS)}")

    data = await file.read()
    if len(data) > settings.max_file_size_mb * 1024 * 1024:
        raise HTTPException(413, f"File is larger than {settings.max_file_size_mb} MB")
    if not data:
        raise HTTPException(400, "Empty file")

    try:
        # OCR is CPU-heavy, so run it off the event loop
        return await run_in_threadpool(extract_document, file.filename, data)
    except Exception as exc:  # corrupted PDF, unreadable image, ...
        raise HTTPException(422, f"Could not process the document: {exc}") from exc
