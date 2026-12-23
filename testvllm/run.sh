#!/usr/bin/env bash
# Usage: ./run.sh [2|4|5|6|7|8]   (default: 2)
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

case "${1:-2}" in
  2) script=02_offline_inference.py ;;
  4) exec python3 04_paged_memory.py ;;  # standard library only
  5) script=05_start_api_server.py ;;
  6) script=06_load_test.py ;;
  7) script=07_compare_settings.py ;;
  8) script=08_dashboard.py ;;
  *) echo "Usage: $0 [2|4|5|6|7|8]" >&2; exit 2 ;;
esac

# Reinstall when requirements.txt has changed since the last setup.
cmp -s requirements.txt .venv/.setup-complete || ./00_setup.sh

# Recommended by vLLM for CPU performance.
export LD_PRELOAD="$PWD/.venv/lib/libiomp5.so${LD_PRELOAD:+:$LD_PRELOAD}"
exec .venv/bin/python "$script"
