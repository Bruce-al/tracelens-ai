from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from .retrieval import LocalRetriever
from .schemas import DocumentInput


@dataclass(frozen=True)
class RetrievalCase:
    id: str
    question: str
    expected_document_ids: frozenset[str]


@dataclass(frozen=True)
class RetrievalEvaluation:
    recall_at_k: float
    mrr_at_k: float
    evaluated_cases: int
    missed_case_ids: tuple[str, ...]


class QualityGateError(ValueError):
    """Raised when an offline retrieval evaluation misses its release threshold."""


def evaluate_retrieval(
    retriever: LocalRetriever,
    cases: list[RetrievalCase],
    *,
    top_k: int,
) -> RetrievalEvaluation:
    if not cases:
        raise ValueError("At least one evaluation case is required.")

    hits = 0
    reciprocal_rank_total = 0.0
    missed_case_ids: list[str] = []
    for case in cases:
        retrieved_ids = [item.id for item in retriever.search(case.question, top_k)]
        match_rank = next(
            (
                rank
                for rank, document_id in enumerate(retrieved_ids, start=1)
                if document_id in case.expected_document_ids
            ),
            None,
        )
        if match_rank is None:
            missed_case_ids.append(case.id)
            continue
        hits += 1
        reciprocal_rank_total += 1 / match_rank

    case_count = len(cases)
    return RetrievalEvaluation(
        recall_at_k=round(hits / case_count, 4),
        mrr_at_k=round(reciprocal_rank_total / case_count, 4),
        evaluated_cases=case_count,
        missed_case_ids=tuple(missed_case_ids),
    )


def enforce_quality_gate(
    evaluation: RetrievalEvaluation,
    *,
    min_recall: float,
    min_mrr: float,
) -> None:
    if not 0 <= min_recall <= 1 or not 0 <= min_mrr <= 1:
        raise ValueError("Quality thresholds must be between 0 and 1.")
    if evaluation.recall_at_k < min_recall or evaluation.mrr_at_k < min_mrr:
        raise QualityGateError(
            "Retrieval quality gate failed: "
            f"recall@k={evaluation.recall_at_k} (minimum {min_recall}), "
            f"mrr@k={evaluation.mrr_at_k} (minimum {min_mrr}), "
            f"misses={list(evaluation.missed_case_ids)}"
        )


def load_documents(path: Path) -> list[tuple[str, str, dict[str, str]]]:
    payload = _load_json_array(path)
    documents = [DocumentInput.model_validate(item) for item in payload]
    return [(document.id, document.text, document.metadata) for document in documents]


def load_cases(path: Path) -> list[RetrievalCase]:
    payload = _load_json_array(path)
    cases: list[RetrievalCase] = []
    for item in payload:
        case_id = item.get("id")
        question = item.get("question")
        expected_document_ids = item.get("expected_document_ids")
        if not isinstance(case_id, str) or not case_id:
            raise ValueError(f"{path}: every case requires a non-empty string id.")
        if not isinstance(question, str) or not question:
            raise ValueError(f"{path}: case {case_id!r} requires a non-empty string question.")
        if not isinstance(expected_document_ids, list) or not all(
            isinstance(document_id, str) and document_id for document_id in expected_document_ids
        ):
            raise ValueError(f"{path}: case {case_id!r} requires expected_document_ids.")
        cases.append(
            RetrievalCase(
                id=case_id,
                question=question,
                expected_document_ids=frozenset(expected_document_ids),
            )
        )
    return cases


def _load_json_array(path: Path) -> list[dict[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, list) or not all(isinstance(item, dict) for item in payload):
        raise ValueError(f"{path}: expected a JSON array of objects.")
    return payload


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run an offline TraceLens retrieval regression gate."
    )
    parser.add_argument("--documents", required=True, type=Path)
    parser.add_argument("--cases", required=True, type=Path)
    parser.add_argument("--top-k", default=3, type=int)
    parser.add_argument("--min-recall", default=1.0, type=float)
    parser.add_argument("--min-mrr", default=1.0, type=float)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.top_k < 1:
        raise ValueError("--top-k must be at least 1.")

    retriever = LocalRetriever()
    retriever.upsert(load_documents(args.documents))
    evaluation = evaluate_retrieval(retriever, load_cases(args.cases), top_k=args.top_k)
    print(json.dumps(asdict(evaluation), indent=2, sort_keys=True))
    enforce_quality_gate(evaluation, min_recall=args.min_recall, min_mrr=args.min_mrr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
