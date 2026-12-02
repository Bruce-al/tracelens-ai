from __future__ import annotations

from dataclasses import dataclass
from threading import Lock


@dataclass(frozen=True)
class MetricsSnapshot:
    corpus_size: int
    documents_ingested: int
    ask_requests: int
    grounded_answers: int
    ungrounded_answers: int
    grounded_answer_rate: float
    evaluation_requests: int


class ServiceMetrics:
    """Thread-safe, privacy-safe counters for the local service process."""

    def __init__(self) -> None:
        self._lock = Lock()
        self._documents_ingested = 0
        self._ask_requests = 0
        self._grounded_answers = 0
        self._ungrounded_answers = 0
        self._evaluation_requests = 0

    def record_ingest(self, document_count: int) -> None:
        with self._lock:
            self._documents_ingested += document_count

    def record_answer(self, *, grounded: bool) -> None:
        with self._lock:
            self._ask_requests += 1
            if grounded:
                self._grounded_answers += 1
            else:
                self._ungrounded_answers += 1

    def record_evaluation(self) -> None:
        with self._lock:
            self._evaluation_requests += 1

    def snapshot(self, *, corpus_size: int) -> MetricsSnapshot:
        with self._lock:
            grounded_answer_rate = (
                self._grounded_answers / self._ask_requests if self._ask_requests else 0.0
            )
            return MetricsSnapshot(
                corpus_size=corpus_size,
                documents_ingested=self._documents_ingested,
                ask_requests=self._ask_requests,
                grounded_answers=self._grounded_answers,
                ungrounded_answers=self._ungrounded_answers,
                grounded_answer_rate=round(grounded_answer_rate, 4),
                evaluation_requests=self._evaluation_requests,
            )
