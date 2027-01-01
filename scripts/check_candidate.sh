#!/usr/bin/env bash
# Rehearse a single committed checkout. No tag, upload, external inference or CI dispatch.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
sha=$(git rev-parse HEAD)
if [[ -n "$(git status --porcelain --untracked-files=no)" ]]; then
  echo "Commit tracked changes before checking a candidate." >&2
  exit 1
fi
echo "Rehearsing $sha with tracked files only"
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
mkdir "$work/source"
git archive "$sha" | tar -x -C "$work/source"
unset PYTHONPATH VIRTUAL_ENV UV_PROJECT_ENVIRONMENT CANITOOLCALL_API_KEY CANITOOLCALL_FIXTURES
cd "$work/source"
uv sync --frozen
uv run --frozen python scripts/check_release.py
uv run --frozen ruff check src tests scripts examples
uv run --frozen ruff format --check src tests scripts examples
uv run --frozen mypy
uv run --frozen canitoolcall validate
uv run --frozen pytest -q
snapshot="$work/source/results/2027-01-01"
# This snapshot has no vllm_rust report. Drop the option when a snapshot that has one is committed.
uv run --frozen python scripts/validate_nightly.py --results "$snapshot" --predates vllm_rust
uv build --build-constraints scripts/build-constraints.txt --out-dir "$work/packages"
uvx --constraints scripts/build-constraints.txt twine check --strict "$work"/packages/*
wheel=("$work"/packages/*.whl)

# Run outside the checkout to exercise the wheel's bundled fixtures, spec and templates.
cd "$work"
uv venv --python 3.12 clean
uv pip install --python clean/bin/python "${wheel[0]}"
cli="$work/clean/bin/canitoolcall"
"$cli" --version
"$cli" validate
"$cli" engines
"$cli" matrix --results "$snapshot" --out current
test -s current/index.html
test -s current/assets/finder.js
"$cli" lookup deepseek-ai/DeepSeek-V3.2 --engine ollama --matrix current/matrix.json
"$cli" matrix --results source/results/2026-11-15 --out historical
"$cli" lookup deepseek-ai/DeepSeek-V3.2 --engine ollama --matrix historical/matrix.json --json > historical.json
clean/bin/python - <<'PY'
import json
from pathlib import Path

row, = json.loads(Path("historical.json").read_bytes())["cells"]
if row["scope"] != "family" or row["fixtures_digest_matches"] is not False:
    raise SystemExit("The historical fixture mismatch must yield only family evidence")
PY
uv pip install --python clean/bin/python "${wheel[0]}[mcp]"
clean/bin/python source/scripts/check_agent_clients.py --matrix current/matrix.json
echo "Candidate checks passed for $sha. Confirm release metadata and outstanding blockers separately."
