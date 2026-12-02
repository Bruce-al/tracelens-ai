from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass

TOKEN = re.compile(r"[a-zA-Z0-9_]+")


def tokenize(text: str) -> list[str]:
    return TOKEN.findall(text.lower())


@dataclass(frozen=True)
class RetrievedDocument:
    id: str
    text: str
    metadata: dict[str, str]
    score: float


class LocalRetriever:
    """A deterministic BM25 retriever suitable for offline demos and tests."""

    def __init__(self) -> None:
        self._documents: dict[str, tuple[str, dict[str, str], Counter[str]]] = {}

    @property
    def size(self) -> int:
        return len(self._documents)

    def upsert(self, documents: list[tuple[str, str, dict[str, str]]]) -> None:
        updated_documents: dict[str, tuple[str, dict[str, str], Counter[str]]] = {}
        for document_id, text, metadata in documents:
            updated_documents[document_id] = (text, dict(metadata), Counter(tokenize(text)))
        self._documents.update(updated_documents)

    def search(self, query: str, top_k: int) -> list[RetrievedDocument]:
        terms = tokenize(query)
        if not terms or not self._documents:
            return []
        document_frequency = Counter(
            term for _, _, counts in self._documents.values() for term in counts.keys()
        )
        average_length = (
            sum(sum(counts.values()) for _, _, counts in self._documents.values()) / self.size
        )
        ranked: list[RetrievedDocument] = []
        for document_id, (text, metadata, counts) in self._documents.items():
            length = sum(counts.values())
            score = 0.0
            for term in terms:
                frequency = counts[term]
                if not frequency:
                    continue
                idf = math.log(
                    1
                    + (self.size - document_frequency[term] + 0.5)
                    / (document_frequency[term] + 0.5)
                )
                score += idf * (frequency * 2.2) / (
                    frequency + 1.2 * (1 - 0.75 + 0.75 * length / average_length)
                )
            if score:
                ranked.append(RetrievedDocument(document_id, text, metadata, score))
        return sorted(ranked, key=lambda item: (-item.score, item.id))[:top_k]
