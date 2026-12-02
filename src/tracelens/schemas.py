from __future__ import annotations

from pydantic import BaseModel, Field


class DocumentInput(BaseModel):
    id: str = Field(min_length=1, max_length=128, pattern=r"^[A-Za-z0-9_.-]+$")
    text: str = Field(min_length=1, max_length=100_000)
    metadata: dict[str, str] = Field(default_factory=dict)


class IngestRequest(BaseModel):
    documents: list[DocumentInput] = Field(min_length=1, max_length=100)


class IngestResponse(BaseModel):
    indexed: int
    corpus_size: int


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=2_000)
    top_k: int = Field(default=3, ge=1, le=10)


class Citation(BaseModel):
    document_id: str
    score: float
    excerpt: str


class AskResponse(BaseModel):
    answer: str
    citations: list[Citation]
    grounded: bool
    trace_id: str


class EvaluationCase(BaseModel):
    question: str = Field(min_length=3)
    expected_document_ids: set[str] = Field(min_length=1)


class EvaluationRequest(BaseModel):
    cases: list[EvaluationCase] = Field(min_length=1, max_length=100)
    top_k: int = Field(default=3, ge=1, le=10)


class EvaluationResponse(BaseModel):
    recall_at_k: float
    evaluated_cases: int


class MetricsResponse(BaseModel):
    corpus_size: int
    documents_ingested: int
    ask_requests: int
    grounded_answers: int
    ungrounded_answers: int
    grounded_answer_rate: float
    evaluation_requests: int
