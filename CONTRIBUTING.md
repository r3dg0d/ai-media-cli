# Contributing to ai-media-cli

Thanks for helping build local-first AI media tooling.

## Development setup

```bash
cd ai-media-cli
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pytest -q
```

GPU model weights are **not** required for unit tests. Optional backends need
their own setup scripts under `scripts/`.

## Guidelines

- Keep shared modules GPU-free and unit-testable.
- Prefer Rich for CLI UX; stop animations before image render.
- Never commit secrets, weights, or multi-GB artifacts.
- Fail closed for cloud/external calls in `3dai` / `editvideo`.
- Match existing style: type hints, pathlib, argparse CLIs.
- prompt2music: keep `ai_media/music/backends/*` and `worker.py` stdlib-only at
  import time (they run inside backend venvs, some on Python 3.10). Declare
  capabilities in `registry.py`; refuse unsupported operations instead of
  approximating them. Mock or random-weight tests in CI; real-weight tests
  carry `@pytest.mark.gpu` / `network`.
- Checks: `ruff check src tests`, `mypy` (music package), `pytest`.

## Pull requests

1. Branch from `main`.
2. Add/adjust tests.
3. Update `CHANGELOG.md` and `STATUS.md` when behavior changes.
4. Ensure `pytest` and `ruff check` pass.
