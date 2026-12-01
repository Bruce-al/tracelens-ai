# Contributing

## Development setup

```bash
py -m venv .venv
.venv\Scripts\activate
pip install -e ".[dev]"
```

## Before opening a pull request

```bash
ruff check .
pytest -q
```

Keep public API changes backwards compatible where practical, add tests for changed behaviour, and keep retrieval evaluation cases representative of expected production questions.
