#!/usr/bin/env bash
# Creates .venv and installs CPU-only vLLM (x86_64 Debian/Ubuntu, glibc 2.39+, e.g. Ubuntu 24.04).
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

# vLLM's Triton CPU backend compiles kernels at runtime, so it needs g++ and Python.h.
packages=(python3-venv python3-dev g++)
if ! dpkg -s "${packages[@]}" >/dev/null 2>&1; then
  SUDO=""
  [[ $EUID -eq 0 ]] || SUDO=sudo
  $SUDO apt-get update
  $SUDO apt-get install -y "${packages[@]}"
fi

python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
cp requirements.txt .venv/.setup-complete
