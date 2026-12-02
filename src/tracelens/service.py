from __future__ import annotations

from dataclasses import dataclass, field
from uuid import uuid4

from .metrics import ServiceMetrics
from .retrieval import LocalRetriever
from .schemas import (
    AskResponse,
    Citation,
    EvaluationRequest,
    EvaluationResponse,
    IngestRequest,
    IngestResponse,
    MetricsResponse,
)


def excerpt(text: str, max_length: int = 300) -> str:
    normalized = " ".join(text.split())
    return normalized if len(normalized) <= max_length else f"{normalized[:max_length - 1]}…"


@dataclass
class QuestionAnsweringService:
    retriever: LocalRetriever
    metrics: ServiceMetrics = field(default_factory=ServiceMetrics)

    def ingest(self, request: IngestRequest) -> IngestResponse:
        self.retriever.upsert([(item.id, item.text, item.metadata) for item in request.documents])
        self.metrics.record_ingest(len(request.documents))
        return IngestResponse(indexed=len(request.documents), corpus_size=self.retriever.size)

    def ask(self, question: str, top_k: int, minimum_score: float = 0.0) -> AskResponse:
        hits = self.retriever.search(question, top_k, minimum_score=minimum_score)
        trace_id = str(uuid4())
        citations = [
            Citation(
                document_id=hit.id,
                chunk_index=hit.chunk_index,
                score=round(hit.score, 4),
                excerpt=excerpt(hit.text),
            )
            for hit in hits
        ]
        if not hits:
            response = AskResponse(
                answer="I don't have grounded evidence to answer that question.",
                citations=[],
                grounded=False,
                trace_id=trace_id,
            )
        else:
            # Baseline is deliberately extractive: it never claims facts outside retrieved context.
            evidence = " ".join(f"[{hit.id}] {excerpt(hit.text, 500)}" for hit in hits)
            response = AskResponse(
                answer=evidence,
                citations=citations,
                grounded=True,
                trace_id=trace_id,
            )
        self.metrics.record_answer(grounded=response.grounded)
        return response

    def evaluate(self, request: EvaluationRequest) -> EvaluationResponse:
        hits = 0
        for case in request.cases:
            retrieved = {item.id for item in self.retriever.search(case.question, request.top_k)}
            hits += bool(retrieved & case.expected_document_ids)
        response = EvaluationResponse(
            recall_at_k=round(hits / len(request.cases), 4),
            evaluated_cases=len(request.cases),
        )
        self.metrics.record_evaluation()
        return response

    def metrics_snapshot(self) -> MetricsResponse:
        snapshot = self.metrics.snapshot(corpus_size=self.retriever.size)
        return MetricsResponse(**snapshot.__dict__)
