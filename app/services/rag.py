"""Step 3: Retrieval-Augmented Generation (RAG).

Index (once per document):   pages -> chunks -> vectors -> vector store
Ask   (every question):      question -> vector -> top-k similar chunks -> LLM answers
                             using ONLY those chunks, and says which pages it used.
"""
import time
import uuid

import numpy as np

from app.config import settings
from app.schemas import AskResponse, ChatAnswer, ExtractionResult, IndexResult, SourceChunk
from app.services.bm25 import BM25
from app.services.chunker import chunk_pages
from app.services.cleaner import remove_repeated_lines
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
    pages = remove_repeated_lines(extraction.pages)
    chunks = chunk_pages(pages, settings.chunk_size, settings.chunk_overlap)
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


_bm25_cache: dict[str, BM25] = {}


def hybrid_search(doc_id: str, question: str, embedder: Embedder, store: VectorStore, top_k: int):
    """Combine meaning-search (embeddings) and word-search (BM25) with Reciprocal Rank Fusion.

    RRF ignores the raw scores (they live on different scales) and uses only the RANK
    each method gave a chunk:  score = 1/(60 + rank_vectors) + 1/(60 + rank_bm25).
    A chunk ranked high by both methods wins; a chunk only one method likes still gets a chance.
    """
    _, chunks, vectors = store.load(doc_id)
    if not chunks:
        return []

    cosine = vectors @ embedder.embed_query(question)

    if doc_id not in _bm25_cache:
        _bm25_cache[doc_id] = BM25([c.text for c in chunks])
    keyword = np.array(_bm25_cache[doc_id].scores(question))

    fused = np.zeros(len(chunks))
    for scores in (cosine, keyword):
        if not scores.any():          # BM25 finds no shared word -> it has no opinion
            continue
        order = np.argsort(-scores)
        for rank, idx in enumerate(order):
            if scores is keyword and keyword[idx] == 0:
                break                 # a chunk with no matching word gets nothing from BM25
            fused[idx] += 1.0 / (60 + rank)

    best = np.argsort(-fused)[:top_k]
    return [(chunks[i], float(cosine[i])) for i in best]


def answer_question(
    doc_id: str,
    question: str,
    embedder: Embedder,
    store: VectorStore,
    llm: LLMProvider,
    top_k: int | None = None,
) -> AskResponse:
    start = time.perf_counter()

    # 1. Retrieve: hybrid search = closest in meaning + exact word matches
    hits = hybrid_search(doc_id, question, embedder, store, top_k or settings.top_k)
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
