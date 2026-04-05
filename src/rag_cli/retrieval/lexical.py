from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Iterable

from rag_cli.core.models import DocumentChunk, RetrievedChunk, to_retrieved_chunk


STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "for",
    "from",
    "how",
    "in",
    "is",
    "of",
    "on",
    "or",
    "that",
    "the",
    "this",
    "to",
    "what",
    "when",
    "where",
    "who",
    "with",
    "и",
    "в",
    "во",
    "не",
    "на",
    "по",
    "что",
    "как",
    "какой",
    "какая",
    "какие",
    "какое",
    "это",
    "тот",
    "та",
    "то",
    "для",
    "при",
    "или",
    "а",
    "о",
    "об",
    "к",
    "до",
    "после",
}
TOKEN_RE = re.compile(r"[A-Za-zА-Яа-я0-9-]{2,}")


def tokenize(text: str) -> list[str]:
    return [token.lower() for token in TOKEN_RE.findall(text) if token.lower() not in STOPWORDS]


class BM25Index:
    def __init__(self, chunks: Iterable[DocumentChunk], *, k1: float = 1.5, b: float = 0.75) -> None:
        self.chunks = list(chunks)
        self.k1 = k1
        self.b = b
        self._doc_term_freqs: list[Counter[str]] = []
        self._doc_lengths: list[int] = []
        self._doc_frequencies: Counter[str] = Counter()
        self._avg_doc_len = 0.0
        self._build()

    def _build(self) -> None:
        if not self.chunks:
            return
        total_terms = 0
        for chunk in self.chunks:
            tokens = tokenize(self._lexical_text(chunk))
            term_freqs = Counter(tokens)
            self._doc_term_freqs.append(term_freqs)
            doc_len = len(tokens)
            self._doc_lengths.append(doc_len)
            total_terms += doc_len
            for term in term_freqs:
                self._doc_frequencies[term] += 1
        self._avg_doc_len = total_terms / len(self.chunks) if self.chunks else 0.0

    def search(self, query: str, *, top_n: int) -> list[RetrievedChunk]:
        query_terms = list(dict.fromkeys(tokenize(query)))
        if not query_terms or not self.chunks:
            return []

        scored: list[tuple[float, int, DocumentChunk]] = []
        for index, chunk in enumerate(self.chunks):
            score = self._score(query_terms, index)
            if score <= 0.0:
                continue
            scored.append((score, index, chunk))

        scored.sort(key=lambda item: item[0], reverse=True)
        results: list[RetrievedChunk] = []
        for rank, (score, _, chunk) in enumerate(scored[:top_n], start=1):
            results.append(to_retrieved_chunk(chunk, bm25_rank=rank, bm25_score=score))
        return results

    def _score(self, query_terms: list[str], index: int) -> float:
        if self._avg_doc_len <= 0.0:
            return 0.0

        doc_freqs = self._doc_term_freqs[index]
        doc_len = self._doc_lengths[index]
        corpus_size = len(self.chunks)
        score = 0.0

        for term in query_terms:
            term_freq = doc_freqs.get(term, 0)
            if term_freq == 0:
                continue
            doc_frequency = self._doc_frequencies.get(term, 0)
            idf = math.log(1.0 + (corpus_size - doc_frequency + 0.5) / (doc_frequency + 0.5))
            denominator = term_freq + self.k1 * (1.0 - self.b + self.b * doc_len / self._avg_doc_len)
            score += idf * (term_freq * (self.k1 + 1.0)) / denominator

        return score

    @staticmethod
    def _lexical_text(chunk: DocumentChunk) -> str:
        parts = [
            chunk.breadcrumb or chunk.section_path,
            f"п. {chunk.paragraph_number}" if chunk.paragraph_number else "",
            f"подп. {chunk.subparagraph_numbers}" if chunk.subparagraph_numbers else "",
            chunk.body,
        ]
        return "\n".join(part for part in parts if part)
