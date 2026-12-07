import numpy as np

from app.schemas import ExtractionMethod, PageResult
from app.services.bm25 import BM25, tokenize
from app.services.cleaner import remove_repeated_lines
from app.services.rag import _bm25_cache, hybrid_search
from app.services.vector_store import VectorStore
from app.schemas import Chunk


def page(n, text):
    return PageResult(page_number=n, text=text, method=ExtractionMethod.NATIVE, char_count=len(text))


# ---------- BM25 ----------
def test_bm25_ranks_exact_rare_word_first():
    docs = ["the cat sat on the mat", "invoice INV-2041 total 500 EGP", "the dog sat on the log"]
    scores = BM25(docs).scores("INV-2041")
    assert int(np.argmax(scores)) == 1


def test_bm25_gives_zero_when_no_word_matches():
    assert not any(BM25(["hello world"]).scores("zebra"))


def test_tokenizer_normalises_arabic_letters_and_diacritics():
    assert tokenize("أَحْمَد") == tokenize("احمد")
    assert tokenize("مدرسة") == tokenize("مدرسه")


# ---------- header / footer cleaner ----------
WORDS = {1: list('abcdefg'), 2: ['alpha','beta','gamma','delta','omega','sigma','kappa'],
         3: ['red','green','blue','pink','gold','gray','teal'], 4: ['one','two','six','ten','nine','four','five']}

def test_repeated_header_is_kept_once_and_page_numbers_are_ignored():
    pages = [page(i, f"Logic Programming\nPage {i} of 4\n" + "\n".join(f"{w} fact from section {w}{i}x" for w in WORDS[i])) for i in range(1, 5)]
    cleaned = remove_repeated_lines(pages)
    assert "Logic Programming" in cleaned[0].text          # first page keeps it
    assert "Page 1 of 4" in cleaned[0].text
    for number, p in enumerate(cleaned[1:], start=2):
        assert "Logic Programming" not in p.text and "Page" not in p.text
        assert all(w in p.text for w in WORDS[number])   # real content untouched


def test_short_documents_are_left_alone():
    pages = [page(1, "Header\nA"), page(2, "Header\nB")]
    assert remove_repeated_lines(pages) == pages


# ---------- hybrid search ----------
class OnlyMeaningEmbedder:
    """Pretends meaning-search is confused: every chunk looks equally similar."""

    def embed_query(self, text):
        return np.ones(4, dtype=np.float32) / 2


def test_keyword_match_rescues_a_name_the_embeddings_cannot_find(tmp_path):
    store = VectorStore(tmp_path)
    chunks = [Chunk(chunk_id=i, page_number=i + 1, text=t) for i, t in enumerate(
        ["about unification and logic", "about sibling relations", "lecturer is Dr Dabour", "about prolog goals"])]
    store.save("a" * 32, "x.pdf", chunks, np.ones((4, 4), dtype=np.float32) / 2)
    _bm25_cache.clear()

    hits = hybrid_search("a" * 32, "who is Dabour", OnlyMeaningEmbedder(), store, top_k=1)
    assert hits[0][0].page_number == 3


def test_identical_lines_in_the_body_are_never_removed():
    body = "\n".join(f"row {j}: value" for j in range(10))   # same text on every page, mid-page
    pages = [page(i, f"Header\nPage {i}\n{body}\nFooter\nPage {i}") for i in range(1, 5)]
    cleaned = remove_repeated_lines(pages)
    assert all("row 5: value" in p.text for p in cleaned)


def test_stopwords_in_the_question_do_not_attract_irrelevant_chunks():
    docs = ["what does the system do with the data in the end", "invoice total 500 EGP", "the weather is nice"]
    scores = BM25(docs).scores("what does the invoice total")
    assert int(np.argmax(scores)) == 1
    assert BM25(docs).scores("what does the") == [0.0, 0.0, 0.0]
