#!/usr/bin/env python3
"""
Task 7: Tuning vLLM Parameters for Production
Experiment with key vLLM configuration options.
"""

import os
import sys
import time
import json
import signal
import socket
import subprocess
import asyncio

# Configure vLLM for CPU-only execution.
# The lab VM has a 4GB memory limit, so run the engine in-process
# (VLLM_ENABLE_V1_MULTIPROCESSING=0) and cap the KV cache via
# --kv-cache-memory-bytes. VLLM_CPU_KVCACHE_SPACE is deliberately
# unset - it would override the explicit KV cache size.
# The server subprocess inherits this environment.
os.environ["VLLM_TARGET_DEVICE"] = "cpu"
os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
os.environ.pop("VLLM_CPU_KVCACHE_SPACE", None)
os.environ["TORCHDYNAMO_DISABLE"] = "1"

# 128MB holds ~43 full-length sequences for SmolLM-135M at
# max_model_len=128 - plenty for the 10-request benchmarks here.
KV_CACHE_BYTES = 128 * 1024 * 1024

# The lab reads /root/markers, which only root can write to.
MARKERS_DIR = os.environ.get("MARKERS_DIR") or (
    "/root/markers"
    if os.geteuid() == 0
    else os.path.join(os.path.dirname(os.path.abspath(__file__)), "markers")
)
PID_FILE = os.path.join(MARKERS_DIR, "vllm_server_pid.txt")
SERVER_LOG = os.path.join(MARKERS_DIR, "vllm_server.log")


async def send_request(session, url, model, prompt, max_tokens=50):
    """Send a single completion request."""
    payload = {
        "model": model,
        "prompt": prompt,
        "max_tokens": max_tokens,
        "temperature": 0.7,
    }
    start = time.time()
    try:
        async with session.post(
            f"{url}/v1/completions",
            json=payload,
            headers={"Content-Type": "application/json"},
        ) as resp:
            data = await resp.json()
            end = time.time()
            if resp.status != 200:
                return {
                    "latency": end - start,
                    "tokens": 0,
                    "success": False,
                    "error": f"HTTP {resp.status}: {str(data)[:150]}",
                }
            tokens = data.get("usage", {}).get("completion_tokens", 0)
            return {"latency": end - start, "tokens": tokens, "success": True}
    except Exception as e:
        return {"latency": time.time() - start, "tokens": 0, "success": False, "error": str(e)}


async def run_quick_benchmark(url, model, num_requests=10):
    """Run a quick benchmark with concurrent requests."""
    import aiohttp

    prompts = [
        "What is machine learning?",
        "Explain neural networks.",
        "How does AI work?",
        "What are transformers?",
        "Describe deep learning.",
    ]

    async with aiohttp.ClientSession() as session:
        tasks = [
            send_request(session, url, model, prompts[i % len(prompts)])
            for i in range(num_requests)
        ]
        start = time.time()
        results = await asyncio.gather(*tasks)
        total_time = time.time() - start

    successful = [r for r in results if r["success"]]
    failed = [r for r in results if not r["success"]]
    total_tokens = sum(r["tokens"] for r in successful)
    avg_latency = sum(r["latency"] for r in successful) / len(successful) if successful else 0
    throughput = total_tokens / total_time if total_time > 0 else 0

    if failed:
        print(f"  WARNING: {len(failed)} request(s) failed.")
        print(f"  First error: {failed[0].get('error', 'unknown')}")

    return {
        "throughput": throughput,
        "avg_latency": avg_latency,
        "total_tokens": total_tokens,
        "total_time": total_time,
        "success_count": len(successful),
    }


def port_in_use():
    with socket.socket() as s:
        return s.connect_ex(("127.0.0.1", 8000)) == 0


def is_vllm_server(pid):
    """Guard against a stale PID file whose PID now belongs to another process."""
    try:
        with open(f"/proc/{pid}/cmdline", "rb") as f:
            return b"vllm.entrypoints.openai.api_server" in f.read()
    except OSError:
        return False


def stop_server(timeout=30):
    """Stop the vLLM server started by Task 5 or a previous config."""
    if os.path.exists(PID_FILE):
        with open(PID_FILE, "r") as f:
            pid = int(f.read().strip())
        if is_vllm_server(pid):
            os.kill(pid, signal.SIGTERM)
            deadline = time.time() + timeout
            while is_vllm_server(pid) and time.time() < deadline:
                time.sleep(0.5)
            if is_vllm_server(pid):
                # The server leads its own process group, which includes the engine.
                os.killpg(pid, signal.SIGKILL)
                time.sleep(1)
            print("  Previous server stopped.")

    # Otherwise the benchmark could silently measure whatever is still listening.
    if port_in_use():
        sys.exit("  ERROR: Port 8000 is still in use by a process this script didn't start. "
                 "Stop it and run this script again.")


def start_server(model, max_model_len, max_num_seqs):
    """Start vLLM server with given parameters."""
    import requests

    cmd = [
        sys.executable, "-m", "vllm.entrypoints.openai.api_server",
        "--model", model,
        # The server has no authentication, so keep it off the network.
        "--host", "127.0.0.1",
        "--port", "8000",
        "--max-model-len", str(max_model_len),
        "--max-num-seqs", str(max_num_seqs),
        "--kv-cache-memory-bytes", str(KV_CACHE_BYTES),
        # swap-space removed in vLLM v0.18+ (shown in output only)
        "--enforce-eager",
    ]

    # Detached with logs to a file - piping to this script would break
    # the server once the script exits or stall it on full pipe buffers.
    os.makedirs(MARKERS_DIR, exist_ok=True)
    server_log = open(SERVER_LOG, "w")
    proc = subprocess.Popen(
        cmd,
        stdout=server_log,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )

    # Save PID
    with open(PID_FILE, "w") as f:
        f.write(str(proc.pid))

    # Wait for ready
    timeout = 300
    start = time.time()
    while time.time() - start < timeout and proc.poll() is None:
        try:
            resp = requests.get("http://localhost:8000/health")
            if resp.status_code == 200:
                return proc
        except Exception:
            pass
        time.sleep(2)

    return None


def main():
    print("=" * 65)
    print("Task 7: Tuning vLLM Parameters for Production")
    print("=" * 65)

    model_name = "HuggingFaceTB/SmolLM-135M"
    server_url = "http://localhost:8000"
    num_test_requests = 10

    print(f"\nModel: {model_name}")
    print(f"Benchmark: {num_test_requests} concurrent requests per config")
    print("-" * 65)

    # Define configurations to test
    configs = [
        {
            "name": "A: Default",
            "max_model_len": 128,
            "max_num_seqs": 256,
            "swap_space": 1,
        },
        {
            "name": "B: Shorter Context",
            # TODO 1: Set a shorter context length
            # Hint: Shorter context = less memory per request
            "max_model_len": 64,  # TODO: Set to 64
            "max_num_seqs": 256,
            "swap_space": 1,
        },
        {
            "name": "C: Limited Concurrency",
            "max_model_len": 64,
            # TODO 2: Limit concurrent sequences
            # Hint: Fewer concurrent sequences = less memory pressure
            "max_num_seqs": 8,  # TODO: Set to 8
            "swap_space": 1,
        },
    ]

    results = []
    all_ok = True

    for i, config in enumerate(configs):
        print(f"\n--- CONFIG {config['name']} ---")
        print(f"  max_model_len={config['max_model_len']}, "
              f"max_num_seqs={config['max_num_seqs']}, "
              f"swap_space={config['swap_space']}GB (not applied: removed from vLLM)")

        # Stop existing server
        print("  Stopping previous server...")
        stop_server()

        # Start with new config
        print(f"  Starting server with config {config['name']}...")
        proc = start_server(
            model_name,
            config["max_model_len"],
            config["max_num_seqs"],
        )

        if proc is None:
            print(f"  ERROR: Server failed to start with this config. See {SERVER_LOG}")
            results.append({"config": config["name"], "throughput": 0, "avg_latency": 0})
            all_ok = False
            continue

        print("  Server ready! Running benchmark...")
        benchmark = asyncio.run(run_quick_benchmark(server_url, model_name, num_test_requests))
        all_ok = all_ok and benchmark["success_count"] == num_test_requests

        results.append({
            "config": config["name"],
            "max_model_len": config["max_model_len"],
            "max_num_seqs": config["max_num_seqs"],
            "throughput": benchmark["throughput"],
            "avg_latency": benchmark["avg_latency"],
            "total_tokens": benchmark["total_tokens"],
        })

        print(f"  Result: {benchmark['throughput']:.1f} tok/s, "
              f"{benchmark['avg_latency']:.2f}s avg latency")

    # --- COMPARISON TABLE ---
    print(f"\n--- CONFIGURATION COMPARISON ---")
    print(f"{'Config':<22} {'max_model_len':>14} {'max_num_seqs':>13} {'Throughput':>11} {'Latency':>9}")
    print("-" * 72)
    for r in results:
        print(
            f"{r['config']:<22} "
            f"{r.get('max_model_len', 'N/A'):>14} "
            f"{r.get('max_num_seqs', 'N/A'):>13} "
            f"{r['throughput']:>8.1f} tok/s "
            f"{r['avg_latency']:>7.2f}s"
        )

    # --- KEY PARAMETERS ---
    print(f"\n--- KEY PARAMETERS EXPLAINED ---")
    print(f"  max_model_len:  Maximum context length per request.")
    print(f"                  Lower = less memory per request.")
    print(f"                  vLLM's CPU backend allocates 128-token blocks, though,")
    print(f"                  so going from 128 to 64 saves no memory here.")
    print(f"  max_num_seqs:   Maximum concurrent sequences in a batch.")
    print(f"                  Controls concurrency vs per-request resources.")
    print(f"  swap_space:     CPU swap space (GB) for KV cache overflow.")
    print(f"                  Older vLLM only: removed in v0.18, not tested here.")

    # Save results
    os.makedirs(MARKERS_DIR, exist_ok=True)
    with open(os.path.join(MARKERS_DIR, "tuning_results.json"), "w") as f:
        json.dump(results, f, indent=2)

    if not all_ok:
        sys.exit("\nERROR: Some configs or requests failed, so Task 7 is not complete.")

    # --- KEY INSIGHT ---
    print("\n" + "=" * 65)
    print("KEY INSIGHT:")
    print("- Lower max_model_len saves memory per request (above the block size)")
    print("- max_num_seqs controls concurrency vs per-request resources")
    print("- Always tune based on YOUR workload pattern")
    print("- Next: Build a monitoring dashboard to track these metrics (Task 8)")
    print("=" * 65)

    # Create marker
    with open(os.path.join(MARKERS_DIR, "task7_complete.txt"), "w") as f:
        f.write("TASK_7_COMPLETE\n")

    print("\nTask 7 Complete!")
    print("Next: ./run.sh 8")


if __name__ == "__main__":
    main()
