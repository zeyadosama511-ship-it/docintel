"""Split page text into overlapping chunks that remember which page they came from.

Why chunks? The LLM gets only the few most relevant pieces of the document,
not the whole thing. Smaller pieces = more precise search + page-level citations.
Why overlap? So a sentence cut at a chunk border still appears whole in one of them.
"""
from app.schemas import Chunk, PageResult


def _split_text(text: str, size: int, overlap: int) -> list[str]:
    text = " ".join(text.split())  # normalise whitespace / newlines
    if len(text) <= size:
        return [text] if text else []

    pieces: list[str] = []
    start = 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            # Prefer to cut at a space so words are not split in half
            space = text.rfind(" ", start + size // 2, end)
            if space != -1:
                end = space
        pieces.append(text[start:end].strip())
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return [p for p in pieces if p]


def chunk_pages(pages: list[PageResult], size: int = 800, overlap: int = 150) -> list[Chunk]:
    if overlap >= size:
        raise ValueError("overlap must be smaller than size")

    chunks: list[Chunk] = []
    for page in pages:
        for piece in _split_text(page.text, size, overlap):
            chunks.append(Chunk(chunk_id=len(chunks), page_number=page.page_number, text=piece))
    return chunks
