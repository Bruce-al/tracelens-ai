from __future__ import annotations

from fastapi import FastAPI, HTTPException

from .observability import RequestContextMiddleware
from .retrieval import LocalRetriever
from .schemas import (
    AskRequest,
    AskResponse,
    EvaluationRequest,
    EvaluationResponse,
    IngestRequest,
    IngestResponse,
    MetricsResponse,
)
from .service import QuestionAnsweringService

app = FastAPI(
    title="TraceLens",
    version="0.1.0",
    description="Grounded retrieval with evaluation built in.",
)
app.add_middleware(RequestContextMiddleware)
service = QuestionAnsweringService(LocalRetriever())


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/v1/metrics", response_model=MetricsResponse)
def metrics() -> MetricsResponse:
    return service.metrics_snapshot()


@app.post("/v1/documents", response_model=IngestResponse)
def ingest_documents(request: IngestRequest) -> IngestResponse:
    return service.ingest(request)


@app.post("/v1/ask", response_model=AskResponse)
def ask(request: AskRequest) -> AskResponse:
    if service.retriever.size == 0:
        raise HTTPException(status_code=409, detail="Ingest documents before asking questions.")
    return service.ask(request.question, request.top_k, request.minimum_score)


@app.post("/v1/evaluations/retrieval", response_model=EvaluationResponse)
def evaluate(request: EvaluationRequest) -> EvaluationResponse:
    if service.retriever.size == 0:
        raise HTTPException(status_code=409, detail="Ingest documents before evaluating retrieval.")
    return service.evaluate(request)
