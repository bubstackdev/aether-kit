#!/usr/bin/env bash
# Weight-free exporter checks. Dependency installation uses Forge/uv.lock.
set -euo pipefail
cd "$(dirname "$0")/.."

uv sync --frozen --project Forge --python 3.12
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1

for test in \
  Forge/krea2/test_export_krea2.py \
  Forge/parakeet/test_parakeet_graphs.py \
  Forge/qwen3_5/test_qwen3_5_graphs.py \
  Forge/qwen3vl/test_qwen3vl_graphs.py; do
  printf '\n==> %s\n' "$test"
  uv run --frozen --no-sync --project Forge python -I "$test"
done
