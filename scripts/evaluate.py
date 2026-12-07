"""Measure how good the search is, with numbers.

Usage (from the project folder, venv active):
    python scripts/evaluate.py "path/to/Sections 7 Part2.pdf" eval/questions.json

questions.json = [{"question": "...", "pages": [1, 6]}, ...]
   "pages" = the page(s) where a human found the answer.

For every question we check: did the right page appear in the top-k retrieved chunks?
    Hit@k = % of questions where it did.   We compare vector-only vs hybrid (vector + BM25).
No LLM is called, so this costs nothing and takes seconds.
"""
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import settings  # noqa: E402
from app.services.embeddings import get_embedder  # noqa: E402
from app.services.extractor import extract_document  # noqa: E402
from app.services.rag import hybrid_search, index_document  # noqa: E402
from app.services.vector_store import VectorStore  # noqa: E402


def main(pdf_path: str, questions_path: str) -> None:
    questions = json.loads(Path(questions_path).read_text(encoding="utf-8"))
    pdf = Path(pdf_path)

    embedder = get_embedder()
    with tempfile.TemporaryDirectory() as tmp:          # throw-away index: real data/ untouched
        store = VectorStore(tmp)
        info = index_document(extract_document(pdf.name, pdf.read_bytes()), embedder, store)
        print(f"{info.page_count} pages -> {info.chunk_count} chunks\n")

        k_values = (1, 3, 4)
        hits = {m: {k: 0 for k in k_values} for m in ("vector", "hybrid")}
        reciprocal = {"vector": 0.0, "hybrid": 0.0}

        for q in questions:
            expected = set(q["pages"])
            vec = store.search(info.doc_id, embedder.embed_query(q["question"]), 10)
            hyb = hybrid_search(info.doc_id, q["question"], embedder, store, 10)
            line, got = [], {}
            for name, result in (("vector", vec), ("hybrid", hyb)):
                pages = [c.page_number for c, _ in result]
                first = next((i for i, p in enumerate(pages) if p in expected), None)
                for k in k_values:
                    hits[name][k] += first is not None and first < k
                reciprocal[name] += 1 / (first + 1) if first is not None else 0
                line.append(f"{name}: {'rank ' + str(first + 1) if first is not None else 'MISS'}")
                got[name] = pages[:4]
            print(f"  {q['question'][:55]:<55} expected {sorted(expected)}")
            print(f"      vector top-4 pages {got['vector']} | hybrid top-4 pages {got['hybrid']}   ({' | '.join(line)})")

    n = len(questions)
    print(f"\n{'':8}" + "".join(f"Hit@{k:<6}" for k in k_values) + "MRR")
    for name in ("vector", "hybrid"):
        row = "".join(f"{hits[name][k] / n:<10.0%}" for k in k_values)
        print(f"{name:<8}{row}{reciprocal[name] / n:.2f}")
    print(f"\n({n} questions, top_k used by the app = {settings.top_k})")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
