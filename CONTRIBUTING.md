# Contributing

Thanks for helping make private LLM sizing harder to get wrong.

## Development

```bash
git clone https://github.com/anilnhayade/onprem-ai-kit.git
cd onprem-ai-kit
python -m pip install -e ".[dev]"
pytest
ruff check src tests
mypy src/onprem_ai_kit
```

Python 3.10 or newer is required.

If you edit `src/onprem_ai_kit/data/*.yaml`, regenerate the JSON copies:

```bash
python scripts/export_json_catalogs.py
```

Starter tasks are listed in [docs/good-first-issues.md](docs/good-first-issues.md).

## What to work on

- Catalog rows with a public model card or datasheet link
- Formula tests that lock a worked example
- Clearer warnings when a plan does not fit
- Docs and examples that use invented organisations only

## Pull requests

1. Add or update tests for the behaviour you change.
2. Keep runtime dependencies small.
3. Do not include real client names, quotes, credentials, or internal documents.
4. Describe the user-facing change in the PR template.

## Releasing

Maintainers release with PyPI Trusted Publishing. Pushing a `v*` tag runs the Release workflow. Merging to `main` does not publish. See [RELEASING.md](RELEASING.md).

## Code of conduct

This project follows [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md).
