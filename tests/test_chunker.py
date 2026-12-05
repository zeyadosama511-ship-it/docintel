import pytest

from app.schemas import ExtractionMethod, PageResult
from app.services.chunker import chunk_pages


def page(n: int, text: str) -> PageResult:
    return PageResult(page_number=n, text=text, method=ExtractionMethod.NATIVE, char_count=len(text))


def test_short_page_is_one_chunk():
    chunks = chunk_pages([page(1, "نص قصير")], size=100, overlap=20)
    assert len(chunks) == 1
    assert chunks[0].page_number == 1


def test_long_page_is_split_and_keeps_page_number():
    text = " ".join(f"word{i}" for i in range(300))  # ~2000 chars
    chunks = chunk_pages([page(7, text)], size=200, overlap=50)
    assert len(chunks) > 5
    assert all(c.page_number == 7 for c in chunks)
    assert all(len(c.text) <= 200 for c in chunks)
    # nothing is lost: the first and last words are both somewhere in the chunks
    assert "word0" in chunks[0].text and "word299" in chunks[-1].text


def test_neighbouring_chunks_overlap():
    text = " ".join(f"w{i}" for i in range(200))
    chunks = chunk_pages([page(1, text)], size=100, overlap=30)
    last_word_of_first = chunks[0].text.split()[-1]
    assert last_word_of_first in chunks[1].text


def test_empty_pages_are_skipped_and_ids_are_sequential():
    chunks = chunk_pages([page(1, "first page"), page(2, "   "), page(3, "third page")])
    assert [c.page_number for c in chunks] == [1, 3]
    assert [c.chunk_id for c in chunks] == [0, 1]


def test_overlap_must_be_smaller_than_size():
    with pytest.raises(ValueError):
        chunk_pages([page(1, "x")], size=100, overlap=100)
