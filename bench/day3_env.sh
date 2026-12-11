# Source this (bash or zsh) to get the project environment; then run things from FreeToken-metal/ with `uv run ...`.
R="$(cd "$(dirname "${BASH_SOURCE[0]:-${(%):-%x}}")/.." && pwd)"
export PATH="$R/.cache/uv-bootstrap/bin:$PATH" UV_CACHE_DIR="$R/.cache/uv" UV_PYTHON_INSTALL_DIR="$R/.cache/python" \
  TMPDIR="$R/.cache/tmp" HF_HOME="$R/.cache/huggingface" PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$R/optimizations"
export MODEL="$R/models/gemma-4-26b-a4b-it-4bit"
