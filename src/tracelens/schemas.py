from __future__ import annotations

from pydantic import BaseModel, Field, field_validator, model_validator


class DocumentInput(BaseModel):
    id: str = Field(min_length=1, max_length=128, pattern=r"^[A-Za-z0-9_.-]+$")
    text: str = Field(min_length=1, max_length=100_000)
    metadata: dict[str, str] = Field(default_factory=dict)

    @field_validator("text")
    @classmethod
    def text_must_contain_non_whitespace(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Document text must contain non-whitespace characters.")
        return value

    @field_validator("metadata")
    @classmethod
    def metadata_must_be_bounded(cls, value: dict[str, str]) -> dict[str, str]:
        if len(value) > 32:
            raise ValueError("A document may have at most 32 metadata fields.")
        if any(not key.strip() or len(key) > 80 or len(item) > 500 for key, item in value.items()):
            raise ValueError("Metadata keys must be non-empty and <=80 chars; values <=500 chars.")
        return value


class IngestRequest(BaseModel):
    documents: list[DocumentInput] = Field(min_length=1, max_length=100)

    @model_validator(mode="after")
    def validate_batch(self) -> IngestRequest:
        document_ids = [document.id for document in self.documents]
        if len(document_ids) != len(set(document_ids)):
            raise ValueError("Document IDs must be unique within an ingestion batch.")

        payload_characters = sum(
            len(document.text)
            + sum(len(key) + len(value) for key, value in document.metadata.items())
            for document in self.documents
        )
        if payload_characters > 2_000_000:
            raise ValueError("An ingestion batch may contain at most 2,000,000 characters.")
        return self


class IngestResponse(BaseModel):
    indexed: int
    corpus_size: int


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=2_000)
    top_k: int = Field(default=3, ge=1, le=10)
    minimum_score: float = Field(default=0.0, ge=0.0, le=100.0)


class Citation(BaseModel):
    document_id: str
    chunk_index: int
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
