"""Step 3: Retrieval-Augmented Generation (RAG).

Index (once per document):   pages -> chunks -> vectors -> vector store
Ask   (every question):      question -> vector -> top-k similar chunks -> LLM answers
                             using ONLY those chunks, and says which pages it used.
"""
import time
import uuid

from app.config import settings
from app.schemas import AskResponse, ChatAnswer, ExtractionResult, IndexResult, SourceChunk
from app.services.chunker import chunk_pages
from app.services.embeddings import Embedder
from app.services.llm import LLMError, LLMProvider, generate_validated
from app.services.vector_store import VectorStore

PROMPT_TEMPLATE = """You answer questions about a document. Use ONLY the context below.
The context comes from the document, split into passages labelled with their page number.
It may contain OCR mistakes — be tolerant of them.

Rules:
- Answer in the same language as the question (Arabic question -> Arabic answer).
- If the context does not contain the answer, set answer_found to false, say clearly that
  the document does not mention it, and leave source_pages empty. Never guess.
- source_pages = the page numbers of the passages you actually used.

Context:
{context}

Question: {question}
"""


def index_document(extraction: ExtractionResult, embedder: Embedder, store: VectorStore) -> IndexResult:
    start = time.perf_counter()
    chunks = chunk_pages(extraction.pages, settings.chunk_size, settings.chunk_overlap)
    if not chunks:
        raise LLMError("The document has no readable text to index.")

    vectors = embedder.embed_documents([c.text for c in chunks])
    doc_id = uuid.uuid4().hex
    store.save(doc_id, extraction.filename, chunks, vectors)

    return IndexResult(
        doc_id=doc_id,
        filename=extraction.filename,
        page_count=extraction.page_count,
        chunk_count=len(chunks),
        processing_time_sec=round(time.perf_counter() - start, 2),
    )


def answer_question(
    doc_id: str,
    question: str,
    embedder: Embedder,
    store: VectorStore,
    llm: LLMProvider,
    top_k: int | None = None,
) -> AskResponse:
    start = time.perf_counter()

    # 1. Retrieve: find the chunks closest in meaning to the question
    hits = store.search(doc_id, embedder.embed_query(question), top_k or settings.top_k)
    context = "\n\n".join(f"[Page {chunk.page_number}]\n{chunk.text}" for chunk, _ in hits)

    # 2. Generate: the LLM answers from those chunks only
    result = generate_validated(
        llm, PROMPT_TEMPLATE.format(context=context, question=question), ChatAnswer
    )

    # 3. Verify citations: keep only pages that were really in the context.
    #    An LLM can "cite" a page it never saw — we don't pass that on to the user.
    retrieved_pages = {chunk.page_number for chunk, _ in hits}
    cited = sorted({p for p in result.source_pages if p in retrieved_pages}) if result.answer_found else []

    return AskResponse(
        question=question,
        answer=result.answer,
        answer_found=result.answer_found,
        cited_pages=cited,
        sources=[SourceChunk(page_number=c.page_number, text=c.text, score=round(s, 3)) for c, s in hits],
        time_sec=round(time.perf_counter() - start, 2),
    )
