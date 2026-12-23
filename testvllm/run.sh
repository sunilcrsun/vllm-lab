#!/usr/bin/env bash
# Usage: ./run.sh [2|4]   (default: 2)
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

case "${1:-2}" in
  2) ;;
  4) exec python3 04_paged_memory.py ;;  # standard library only
  *) echo "Usage: $0 [2|4]" >&2; exit 2 ;;
esac

[[ -f .venv/.setup-complete ]] || ./00_setup.sh

# Recommended by vLLM for CPU performance.
export LD_PRELOAD="$PWD/.venv/lib/libiomp5.so${LD_PRELOAD:+:$LD_PRELOAD}"
exec .venv/bin/python 02_offline_inference.py
