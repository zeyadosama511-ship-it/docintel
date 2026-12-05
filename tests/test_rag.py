"""RAG tests with a fake embedder and a fake LLM: no model download, no internet."""
import json
import zlib

import numpy as np
import pytest

from app.schemas import ExtractionMethod, ExtractionResult, PageResult
from app.services.rag import answer_question, index_document
from app.services.vector_store import DocumentNotFound, VectorStore


class FakeEmbedder:
    """Bag-of-words vectors: texts sharing words get similar vectors."""

    dim = 256

    def _vec(self, text: str) -> np.ndarray:
        v = np.zeros(self.dim, dtype=np.float32)
        for word in text.lower().replace("passage:", "").replace("query:", "").split():
            v[zlib.crc32(word.strip("?.,").encode()) % self.dim] += 1
        return v / (np.linalg.norm(v) or 1)

    def embed_documents(self, texts):
        return np.stack([self._vec(t) for t in texts])

    def embed_query(self, text):
        return self._vec(text)


class FakeLLM:
    name = "fake"

    def __init__(self, answer: dict):
        self.answer = answer
        self.last_prompt = ""

    def generate_json(self, prompt, schema):
        self.last_prompt = prompt
        return json.dumps(self.answer)


def make_doc() -> ExtractionResult:
    texts = {
        1: "Python is a programming language created by Guido van Rossum",
        2: "The Nile is the longest river in Africa",
        3: "Photosynthesis turns sunlight into chemical energy in plants",
    }
    pages = [PageResult(page_number=n, text=t, method=ExtractionMethod.NATIVE, char_count=len(t))
             for n, t in texts.items()]
    return ExtractionResult(filename="notes.pdf", file_type="pdf", page_count=3, pages=pages,
                            full_text="\n\n".join(texts.values()), processing_time_sec=0.0)


@pytest.fixture
def indexed(tmp_path):
    store = VectorStore(tmp_path)
    embedder = FakeEmbedder()
    info = index_document(make_doc(), embedder, store)
    return info, store, embedder


def test_index_saves_document(indexed):
    info, store, _ = indexed
    assert info.chunk_count == 3
    docs = store.list_documents()
    assert docs[0].doc_id == info.doc_id and docs[0].filename == "notes.pdf"


def test_most_relevant_chunk_is_retrieved_first(indexed):
    info, store, embedder = indexed
    hits = store.search(info.doc_id, embedder.embed_query("which river is the longest?"), top_k=3)
    assert hits[0][0].page_number == 2


def test_answer_keeps_only_citations_that_were_in_context(indexed):
    info, store, embedder = indexed
    # The LLM cites page 2 (real) and page 99 (doesn't exist) -> 99 must be dropped
    llm = FakeLLM({"answer": "The Nile", "answer_found": True, "source_pages": [2, 99]})
    resp = answer_question(info.doc_id, "longest river?", embedder, store, llm, top_k=2)
    assert resp.cited_pages == [2]
    assert "[Page 2]" in llm.last_prompt  # the retrieved chunk really went into the prompt


def test_not_found_answer_has_no_citations(indexed):
    info, store, embedder = indexed
    llm = FakeLLM({"answer": "Not in the document", "answer_found": False, "source_pages": [1]})
    resp = answer_question(info.doc_id, "who won the world cup?", embedder, store, llm)
    assert resp.answer_found is False
    assert resp.cited_pages == []


def test_unknown_or_malicious_doc_id_is_rejected(indexed):
    _, store, embedder = indexed
    llm = FakeLLM({"answer": "x", "answer_found": False, "source_pages": []})
    for bad_id in ["0" * 32, "../../etc/passwd"]:
        with pytest.raises(DocumentNotFound):
            answer_question(bad_id, "anything", embedder, store, llm)
