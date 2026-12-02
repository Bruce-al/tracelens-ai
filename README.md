# TraceLens

![CI](https://github.com/Bruce-al/tracelens-ai/actions/workflows/ci.yml/badge.svg)

TraceLens is a local-first retrieval API designed to demonstrate the parts of AI engineering that matter in production: grounded responses, deterministic retrieval, explicit evaluation, input contracts, test coverage, and containerized deployment.

It runs without model credentials. The default answerer is extractive by design: every answer is composed from retrieved evidence and returns citations. This makes the safety posture inspectable. A hosted LLM adapter can be added behind the same service boundary without changing API contracts.

## Architecture

```
documents -> validation -> overlapping chunks -> BM25 index -> cited extractive answer
                                          \-> recall@k evaluation + service metrics
```

## Run locally

```bash
py -m venv .venv
.venv\Scripts\activate
pip install -e ".[dev]"
uvicorn tracelens.main:app --reload
```

Open `http://127.0.0.1:8000/docs` for interactive API documentation.

## Example

```bash
curl -X POST http://127.0.0.1:8000/v1/documents -H "content-type: application/json" -d '{"documents":[{"id":"refund-policy","text":"Refunds are available within 30 days of purchase."}]}'
curl -X POST http://127.0.0.1:8000/v1/ask -H "content-type: application/json" -d '{"question":"When can I request a refund?"}'
```

## Quality checks

```bash
ruff check .
pytest -q
docker build -t tracelens .
```

## Operational visibility

`GET /v1/metrics` exposes process-local counters for retrieval quality and service
usage. It intentionally excludes query text, document text, user identifiers, and
trace IDs so the baseline remains useful without creating content telemetry.

Every HTTP response also includes `X-Request-ID`. TraceLens preserves a valid
caller-supplied identifier or generates one, then logs only the identifier, route,
method, status, and duration. Request bodies and query content are never logged.

Tokenization uses Unicode normalization and case folding, so non-ASCII text is
indexed consistently. Documents are indexed as overlapping 200-token passages
by default. Retrieval
returns the best matching passage per source document, and citations include its
zero-based chunk index so callers can identify the supporting excerpt.

An inverted index narrows scoring to passages containing at least one query
term. Index updates and searches share a lock so requests cannot observe a
partially replaced document.

`POST /v1/ask` accepts `minimum_score` (0 by default). A calibrated threshold
lets clients abstain on weak lexical matches; tune it against representative
evaluation questions rather than treating BM25 scores as probabilities.

## Retrieval regression gate

The repository includes a small, versioned retrieval dataset and runs it in CI.
Recall@k, precision@k, MRR@k, and NDCG@k make retrieval coverage and ranking a
release condition instead of a dashboard-only metric.

Ingestion validates an entire batch before indexing it. IDs must be unique within
the batch, metadata has explicit bounds, and batch size is capped to limit memory
and CPU use during indexing.

```bash
python -m tracelens.evaluation \
  --documents evaluation/sample_corpus.json \
  --cases evaluation/retrieval_cases.json \
  --top-k 1 \
  --min-recall 1.0 \
  --min-mrr 1.0 \
  --min-precision 1.0 \
  --min-ndcg 1.0
```

## Design decisions

- **Grounding by construction:** the baseline refuses unsupported answers rather than fabricating an answer.
- **Evaluation is a product surface:** retrieval `recall@k` is exposed as an endpoint, suitable for regression gates in CI.
- **Deterministic offline baseline:** reproducible test and demo behaviour does not depend on an API provider, GPU, or credentials.
- **Clear extension seam:** `QuestionAnsweringService` isolates orchestration from retrieval and delivery.
