from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from threading import RLock
from unicodedata import normalize

TOKEN = re.compile(r"[^\W_]+", re.UNICODE)


def tokenize(text: str) -> list[str]:
    return TOKEN.findall(normalize("NFKC", text).casefold())


@dataclass(frozen=True)
class RetrievedDocument:
    id: str
    text: str
    metadata: dict[str, str]
    score: float
    chunk_index: int


class LocalRetriever:
    """A deterministic, passage-level BM25 retriever for offline demos and tests."""

    def __init__(self, *, chunk_size: int = 200, chunk_overlap: int = 40) -> None:
        if chunk_size < 1:
            raise ValueError("chunk_size must be positive.")
        if chunk_overlap < 0 or chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap must be non-negative and smaller than chunk_size.")
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self._lock = RLock()
        self._documents: dict[str, tuple[str, dict[str, str]]] = {}
        self._chunks: dict[tuple[str, int], tuple[str, Counter[str]]] = {}
        self._postings: dict[str, set[tuple[str, int]]] = {}
        self._total_token_count = 0

    @property
    def size(self) -> int:
        with self._lock:
            return len(self._documents)

    @property
    def chunk_count(self) -> int:
        with self._lock:
            return len(self._chunks)

    def upsert(self, documents: list[tuple[str, str, dict[str, str]]]) -> None:
        updated_documents: dict[str, tuple[str, dict[str, str]]] = {}
        updated_chunks: dict[tuple[str, int], tuple[str, Counter[str]]] = {}
        for document_id, text, metadata in documents:
            updated_documents[document_id] = (text, dict(metadata))

        for document_id, (text, _) in updated_documents.items():
            for chunk_index, chunk in enumerate(self._split_into_chunks(text)):
                updated_chunks[(document_id, chunk_index)] = (chunk, Counter(tokenize(chunk)))

        updated_ids = set(updated_documents)
        with self._lock:
            obsolete_chunks = [
                chunk_key for chunk_key in self._chunks if chunk_key[0] in updated_ids
            ]
            for chunk_key in obsolete_chunks:
                _, counts = self._chunks.pop(chunk_key)
                self._total_token_count -= sum(counts.values())
                for term in counts:
                    posting = self._postings[term]
                    posting.remove(chunk_key)
                    if not posting:
                        del self._postings[term]

            self._documents.update(updated_documents)
            self._chunks.update(updated_chunks)
            for chunk_key, (_, counts) in updated_chunks.items():
                self._total_token_count += sum(counts.values())
                for term in counts:
                    self._postings.setdefault(term, set()).add(chunk_key)

    def _split_into_chunks(self, text: str) -> list[str]:
        token_spans = list(TOKEN.finditer(text))
        chunks: list[str] = []
        start_token = 0
        while start_token < len(token_spans):
            end_token = min(start_token + self.chunk_size, len(token_spans))
            start_character = token_spans[start_token].start()
            end_character = token_spans[end_token - 1].end()
            chunks.append(text[start_character:end_character])
            if end_token == len(token_spans):
                break
            start_token = end_token - self.chunk_overlap
        return chunks

    def search(
        self,
        query: str,
        top_k: int,
        *,
        minimum_score: float = 0.0,
    ) -> list[RetrievedDocument]:
        if not math.isfinite(minimum_score) or not 0 <= minimum_score <= 100:
            raise ValueError("minimum_score must be finite and between 0 and 100.")
        with self._lock:
            return self._search(query, top_k, minimum_score)

    def _search(self, query: str, top_k: int, minimum_score: float) -> list[RetrievedDocument]:
        terms = tokenize(query)
        if not terms or top_k <= 0 or not self._chunks:
            return []
        candidate_chunks: set[tuple[str, int]] = set()
        for term in terms:
            candidate_chunks.update(self._postings.get(term, ()))
        if not candidate_chunks:
            return []

        chunk_count = len(self._chunks)
        average_length = self._total_token_count / chunk_count
        ranked: list[RetrievedDocument] = []
        for document_id, chunk_index in candidate_chunks:
            text, counts = self._chunks[(document_id, chunk_index)]
            length = sum(counts.values())
            score = 0.0
            for term in terms:
                frequency = counts[term]
                if not frequency:
                    continue
                idf = math.log(
                    1
                    + (chunk_count - len(self._postings[term]) + 0.5)
                    / (len(self._postings[term]) + 0.5)
                )
                score += idf * (frequency * 2.2) / (
                    frequency + 1.2 * (1 - 0.75 + 0.75 * length / average_length)
                )
            if score >= minimum_score and score > 0:
                metadata = self._documents[document_id][1]
                ranked.append(
                    RetrievedDocument(document_id, text, metadata, score, chunk_index)
                )

        results: list[RetrievedDocument] = []
        seen_document_ids: set[str] = set()
        for result in sorted(ranked, key=lambda item: (-item.score, item.id, item.chunk_index)):
            if result.id in seen_document_ids:
                continue
            results.append(result)
            seen_document_ids.add(result.id)
            if len(results) == top_k:
                break
        return results
