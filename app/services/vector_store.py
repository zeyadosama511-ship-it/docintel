"""A small vector database built on NumPy, saved to disk.

For each document we keep:
  data/index/<doc_id>.npy   -> matrix of vectors (one row per chunk)
  data/index/<doc_id>.json  -> filename + the chunks' text and page numbers

Search = cosine similarity. Vectors are normalised, so it is just a dot product.
Fine for thousands of chunks; swap in Chroma / Qdrant / pgvector for millions.
"""
import json
import re
from pathlib import Path

import numpy as np

from app.schemas import Chunk, IndexedDocument

_DOC_ID = re.compile(r"^[0-9a-f]{32}$")


class DocumentNotFound(LookupError):
    pass


class VectorStore:
    def __init__(self, base_dir: str | Path) -> None:
        self.base_dir = Path(base_dir)
        self.base_dir.mkdir(parents=True, exist_ok=True)

    def _paths(self, doc_id: str) -> tuple[Path, Path]:
        # doc_id comes from the URL: only accept our own format, so nobody can
        # pass something like "../../secrets" and read files outside the index.
        if not _DOC_ID.match(doc_id):
            raise DocumentNotFound(doc_id)
        return self.base_dir / f"{doc_id}.npy", self.base_dir / f"{doc_id}.json"

    def save(self, doc_id: str, filename: str, chunks: list[Chunk], vectors: np.ndarray) -> None:
        if len(chunks) != len(vectors):
            raise ValueError("chunks and vectors must have the same length")
        vec_path, meta_path = self._paths(doc_id)
        np.save(vec_path, vectors.astype(np.float32))
        meta = {"filename": filename, "chunks": [c.model_dump() for c in chunks]}
        meta_path.write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")

    def _load(self, doc_id: str) -> tuple[dict, list[Chunk], np.ndarray]:
        vec_path, meta_path = self._paths(doc_id)
        if not (vec_path.exists() and meta_path.exists()):
            raise DocumentNotFound(doc_id)
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        chunks = [Chunk(**c) for c in meta["chunks"]]
        return meta, chunks, np.load(vec_path)

    def search(self, doc_id: str, query_vector: np.ndarray, top_k: int) -> list[tuple[Chunk, float]]:
        _, chunks, vectors = self._load(doc_id)
        if not chunks:
            return []
        scores = vectors @ query_vector                    # cosine similarity per chunk
        best = np.argsort(-scores)[:top_k]                 # highest scores first
        return [(chunks[i], float(scores[i])) for i in best]

    def list_documents(self) -> list[IndexedDocument]:
        docs = []
        for meta_path in sorted(self.base_dir.glob("*.json")):
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            docs.append(IndexedDocument(
                doc_id=meta_path.stem, filename=meta["filename"], chunk_count=len(meta["chunks"])
            ))
        return docs
