#!/usr/bin/env python3
"""Run Task 2 repeatedly and save the measurements to web/results.json.

The first run starts with an empty Triton kernel cache; the rest reuse it.
"""

import datetime
import json
import os
import platform
import re
import subprocess
import sys
import tempfile
from importlib.metadata import version
from pathlib import Path

HERE = Path(__file__).resolve().parent
WARM_RUNS = 5


def run_once(env, markers):
    out = subprocess.run(
        [str(HERE / "run.sh")], env=env, check=True, text=True,
        stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
    ).stdout
    metrics = dict(
        line.split("=") for line in (markers / "vllm_baseline.txt").read_text().splitlines()
    )
    # The script prints the first 200 characters followed by "...".
    text = re.search(r"Generated text: (.*?)\.\.\.\n\nGenerated tokens:", out, re.S).group(1)
    return {
        "tokens_per_second": float(metrics["tokens_per_second"]),
        "total_time": float(metrics["total_time"]),
        "generated_tokens": int(metrics["generated_tokens"]),
        "text": text.strip(),
    }


def main():
    with tempfile.TemporaryDirectory() as tmp:
        markers = Path(tmp) / "markers"
        env = {**os.environ, "MARKERS_DIR": str(markers),
               "TRITON_CACHE_DIR": str(Path(tmp) / "triton")}
        runs = []
        for i in range(1 + WARM_RUNS):
            runs.append({"cache": "warm" if i else "cold", **run_once(env, markers)})
            print(runs[-1], file=sys.stderr)

    cpu = re.search(r"model name\s*: (.*)", Path("/proc/cpuinfo").read_text()).group(1)
    results = {
        "recorded": datetime.datetime.now(datetime.timezone.utc).date().isoformat(),
        "vllm": version("vllm"),
        "torch": version("torch"),
        "python": platform.python_version(),
        "cpu": cpu,
        "vcpus": os.cpu_count(),
        "runs": runs,
    }
    target = HERE / "web" / "results.json"
    target.parent.mkdir(exist_ok=True)
    target.write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
