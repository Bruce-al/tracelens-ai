import json
import logging
import re

import pytest
from fastapi.testclient import TestClient

from tracelens.evaluation import (
    QualityGateError,
    RetrievalCase,
    enforce_quality_gate,
    evaluate_retrieval,
)
from tracelens.evaluation import main as evaluation_main
from tracelens.main import app, service
from tracelens.metrics import ServiceMetrics
from tracelens.retrieval import LocalRetriever

client = TestClient(app)


def setup_function() -> None:
    service.retriever = LocalRetriever()
    service.metrics = ServiceMetrics()


def test_grounded_question_flow() -> None:
    response = client.post(
        "/v1/documents",
        json={
            "documents": [
                {"id": "policy", "text": "A refund is available within 30 days of purchase."}
            ]
        },
    )
    assert response.status_code == 200
    response = client.post("/v1/ask", json={"question": "How long do I have for a refund?"})
    body = response.json()
    assert response.status_code == 200
    assert body["grounded"] is True
    assert body["citations"][0]["document_id"] == "policy"


def test_question_without_evidence_is_not_grounded() -> None:
    client.post(
        "/v1/documents",
        json={"documents": [{"id": "policy", "text": "Refunds are available within 30 days."}]},
    )
    response = client.post("/v1/ask", json={"question": "What is the office address?"})

    assert response.status_code == 200
    assert response.json()["grounded"] is False
    assert response.json()["citations"] == []


def test_evaluation_reports_recall() -> None:
    client.post(
        "/v1/documents",
        json={"documents": [{"id": "security", "text": "All secrets are encrypted at rest."}]},
    )
    response = client.post(
        "/v1/evaluations/retrieval",
        json={
            "cases": [
                {"question": "How are secrets stored?", "expected_document_ids": ["security"]}
            ]
        },
    )
    assert response.json() == {"recall_at_k": 1.0, "evaluated_cases": 1}


def test_metrics_track_quality_without_capturing_content() -> None:
    client.post(
        "/v1/documents",
        json={"documents": [{"id": "policy", "text": "Refunds are available within 30 days."}]},
    )
    client.post("/v1/ask", json={"question": "When are refunds available?"})
    client.post("/v1/ask", json={"question": "What is the office address?"})
    client.post(
        "/v1/evaluations/retrieval",
        json={
            "cases": [
                {"question": "When are refunds available?", "expected_document_ids": ["policy"]}
            ]
        },
    )

    response = client.get("/v1/metrics")

    assert response.status_code == 200
    assert response.json() == {
        "corpus_size": 1,
        "documents_ingested": 1,
        "ask_requests": 2,
        "grounded_answers": 1,
        "ungrounded_answers": 1,
        "grounded_answer_rate": 0.5,
        "evaluation_requests": 1,
    }


def test_offline_evaluation_reports_misses_and_reciprocal_rank() -> None:
    retriever = LocalRetriever()
    retriever.upsert(
        [
            ("first", "Shared token first relevant content.", {}),
            ("second", "Shared token second relevant content.", {}),
        ]
    )
    result = evaluate_retrieval(
        retriever,
        [
            RetrievalCase("ranked", "shared token", frozenset({"second"})),
            RetrievalCase("missed", "unknown phrase", frozenset({"first"})),
        ],
        top_k=2,
    )

    assert result.recall_at_k == 0.5
    assert result.mrr_at_k == 0.25
    assert result.missed_case_ids == ("missed",)
    with pytest.raises(QualityGateError):
        enforce_quality_gate(result, min_recall=1.0, min_mrr=1.0)


def test_evaluation_cli_fails_when_a_threshold_is_not_met(tmp_path) -> None:
    documents_path = tmp_path / "documents.json"
    cases_path = tmp_path / "cases.json"
    documents_path.write_text(json.dumps([{"id": "policy", "text": "Refunds are available."}]))
    cases_path.write_text(
        json.dumps(
            [
                {
                    "id": "address",
                    "question": "What is the office address?",
                    "expected_document_ids": ["policy"],
                }
            ]
        )
    )

    with pytest.raises(QualityGateError):
        evaluation_main(
            [
                "--documents",
                str(documents_path),
                "--cases",
                str(cases_path),
                "--min-recall",
                "1.0",
            ]
        )


def test_request_correlation_id_is_returned_and_logged(caplog) -> None:
    caplog.set_level(logging.INFO, logger="tracelens.request")

    response = client.get("/health", headers={"X-Request-ID": "portfolio-check-42"})

    assert response.headers["x-request-id"] == "portfolio-check-42"
    request_record = next(
        record for record in caplog.records if record.name == "tracelens.request"
    )
    assert request_record.message == "request_completed"
    assert request_record.request_id == "portfolio-check-42"
    assert request_record.path == "/health"
    assert request_record.status_code == 200


def test_invalid_request_correlation_id_is_replaced() -> None:
    response = client.get("/health", headers={"X-Request-ID": "not a valid identifier"})

    assert response.headers["x-request-id"] != "not a valid identifier"
    assert re.fullmatch(r"[a-f0-9]{32}", response.headers["x-request-id"])
