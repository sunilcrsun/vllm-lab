#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
[[ -f .venv/.setup-complete ]] || ./00_setup.sh

# Recommended by vLLM for CPU performance.
export LD_PRELOAD="$PWD/.venv/lib/libiomp5.so${LD_PRELOAD:+:$LD_PRELOAD}"
exec .venv/bin/python 02_offline_inference.py "$@"
