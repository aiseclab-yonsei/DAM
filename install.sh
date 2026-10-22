#!/usr/bin/env bash
set -euo pipefail
REPO_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$REPO_DIR"
if ! command -v uv >/dev/null 2>&1; then
  printf '%s\n' 'Install uv first: https://docs.astral.sh/uv/getting-started/installation/' >&2
  exit 1
fi
ARGS=(sync --locked)
if [[ "${INSTALL_API:-0}" == "1" ]]; then ARGS+=(--extra api); fi
uv "${ARGS[@]}"
"$REPO_DIR/.venv/bin/python" scripts/dam.py doctor
"$REPO_DIR/.venv/bin/python" scripts/dam.py verify-assets
