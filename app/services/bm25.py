"""BM25: classic keyword search (the idea behind old-school Google).

Embeddings search by MEANING; BM25 searches by EXACT WORDS. Names, numbers and
codes ("Dabour", "INV-2041") are where BM25 wins, so we use both (hybrid search).

Score of a chunk = sum over query words of:
    IDF(word) * tf * (k1 + 1) / (tf + k1 * (1 - b + b * len / avg_len))
- IDF: rare words count more than common ones ("Dabour" > "the")
- tf:  how many times the word appears in the chunk (with diminishing returns)
- len / avg_len: long chunks are slightly penalised
"""
import math
import re
from collections import Counter

_TOKEN = re.compile(r"[\w]+", re.UNICODE)
_ARABIC_DIACRITICS = re.compile(r"[ً-ْـ]")  # tashkeel + tatweel


def tokenize(text: str) -> list[str]:
    text = _ARABIC_DIACRITICS.sub("", text.lower())
    # Treat different forms of the same Arabic letter as one
    text = (text.replace("أ", "ا").replace("إ", "ا").replace("آ", "ا")
                .replace("ى", "ي").replace("ة", "ه"))
    return _TOKEN.findall(text)


# Words that appear everywhere and say nothing about WHICH chunk is relevant.
STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "do", "does", "did", "of", "in", "on",
    "at", "to", "for", "with", "by", "from", "and", "or", "what", "which", "who", "whom", "how", "why",
    "when", "where", "this", "that", "these", "those", "it", "its", "as", "about", "can", "will",
    "في", "من", "علي", "على", "الي", "الى", "عن", "ما", "ماذا", "هل", "هو", "هي", "ده", "دي", "ايه",
    "اي", "هذا", "هذه", "ذلك", "التي", "الذي", "كان", "كيف", "ليه", "لماذا", "مين", "فين", "و",
}


def terms(text: str) -> list[str]:
    return [t for t in tokenize(text) if t not in STOPWORDS]


class BM25:
    def __init__(self, documents: list[str], k1: float = 1.5, b: float = 0.75) -> None:
        self.k1, self.b = k1, b
        self.docs = [Counter(terms(d)) for d in documents]
        self.lengths = [sum(c.values()) for c in self.docs]
        self.avg_len = (sum(self.lengths) / len(self.lengths)) if self.lengths else 0.0

        n = len(self.docs)
        df: Counter = Counter()
        for doc in self.docs:
            df.update(doc.keys())
        self.idf = {w: math.log(1 + (n - f + 0.5) / (f + 0.5)) for w, f in df.items()}

    def scores(self, query: str) -> list[float]:
        words = terms(query)
        out = []
        for doc, length in zip(self.docs, self.lengths):
            score = 0.0
            for w in words:
                tf = doc.get(w, 0)
                if tf:
                    norm = tf + self.k1 * (1 - self.b + self.b * length / (self.avg_len or 1))
                    score += self.idf[w] * tf * (self.k1 + 1) / norm
            out.append(score)
        return out
