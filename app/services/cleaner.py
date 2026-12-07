"""Remove running headers / footers that repeat on every page.

"Logic Programming  Dr. Walid Dabour  Page 3 of 8" on every page adds the same words
to every chunk, which blurs the search. We keep the line on the FIRST page where it
appears (so facts like the lecturer's name are not lost) and drop the copies.
"""
import re
from collections import Counter

from app.schemas import PageResult


def _signature(line: str) -> str:
    # Page numbers change from page to page: "Page 3 of 8" -> "page # of #"
    return re.sub(r"\d+", "#", " ".join(line.lower().split()))


def _edge_lines(text: str, n: int = 3) -> list[str]:
    """Headers and footers live in the first / last few lines of a page, never in the body."""
    lines = [l for l in text.splitlines() if l.strip()]
    return lines[:n] + lines[-n:]


def remove_repeated_lines(pages: list[PageResult], min_pages: int = 3, ratio: float = 0.5) -> list[PageResult]:
    """A line is a header/footer if its signature appears on >= `ratio` of the pages."""
    if len(pages) < min_pages:
        return pages

    per_page = [{_signature(l) for l in _edge_lines(p.text)} for p in pages]
    counts = Counter(sig for sigs in per_page for sig in sigs)
    repeated = {sig for sig, c in counts.items() if c >= max(min_pages, ratio * len(pages))}
    if not repeated:
        return pages

    seen: set[str] = set()
    cleaned = []
    for page in pages:
        lines = page.text.splitlines()
        non_empty = [i for i, l in enumerate(lines) if l.strip()]
        edge_idx = set(non_empty[:3] + non_empty[-3:])
        kept = []
        for i, line in enumerate(lines):
            sig = _signature(line)
            if i in edge_idx and sig in repeated:
                if sig in seen:
                    continue          # a repeat: drop it
                seen.add(sig)         # first time: keep it
            kept.append(line)
        text = "\n".join(kept)
        cleaned.append(page.model_copy(update={"text": text, "char_count": len(text)}))
    return cleaned
