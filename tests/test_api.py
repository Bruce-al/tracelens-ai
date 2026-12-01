from fastapi.testclient import TestClient

from tracelens.main import app, service
from tracelens.retrieval import LocalRetriever

client = TestClient(app)


def setup_function() -> None:
    service.retriever = LocalRetriever()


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
