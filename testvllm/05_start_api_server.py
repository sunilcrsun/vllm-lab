#!/usr/bin/env python3
"""
Task 5: Launch vLLM as an OpenAI-Compatible API Server
Serve SmolLM via HTTP and interact using the OpenAI Python client.
"""

import os
import sys
import time
import subprocess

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
# max_model_len=128 - plenty for the 20-user load test in Task 6.
KV_CACHE_BYTES = 128 * 1024 * 1024

# The lab reads /root/markers, which only root can write to.
MARKERS_DIR = os.environ.get("MARKERS_DIR") or (
    "/root/markers"
    if os.geteuid() == 0
    else os.path.join(os.path.dirname(os.path.abspath(__file__)), "markers")
)
SERVER_LOG = os.path.join(MARKERS_DIR, "vllm_server.log")


def wait_for_server(url, timeout=300):
    """Wait for the vLLM server to be ready."""
    import requests

    start = time.time()
    while time.time() - start < timeout:
        try:
            resp = requests.get(f"{url}/health")
            if resp.status_code == 200:
                return True
        except Exception:
            pass
        time.sleep(2)
        elapsed = int(time.time() - start)
        print(f"  Waiting for server... ({elapsed}s)", end="\r")
    return False


def main():
    print("=" * 65)
    print("Task 5: vLLM OpenAI-Compatible API Server")
    print("=" * 65)

    model_name = "HuggingFaceTB/SmolLM-135M"
    server_url = "http://localhost:8000"
    prompt = "What is inference in machine learning?"

    print(f"\nModel: {model_name}")
    print(f"Server URL: {server_url}")
    print(f"Prompt: \"{prompt}\"")
    print("-" * 65)

    os.makedirs(MARKERS_DIR, exist_ok=True)

    # --- START vLLM SERVER ---
    print("\nStarting vLLM server (this may take a moment)...")
    print("Command: python -m vllm.entrypoints.openai.api_server --model HuggingFaceTB/SmolLM-135M --port 8000")

    # Check if server is already running
    import requests
    try:
        resp = requests.get(f"{server_url}/health")
        if resp.status_code == 200:
            print("  Server is already running!")
        else:
            sys.exit(f"  ERROR: Port 8000 is in use by something that isn't a healthy vLLM server "
                     f"(/health returned {resp.status_code}). Stop it and run this script again.")
    except requests.exceptions.RequestException:
        # Start the server detached, logging to a file. Piping to this
        # script would break the server once the script exits (closed
        # pipes) or stall it during startup (full pipe buffers).
        server_log = open(SERVER_LOG, "w")
        server_process = subprocess.Popen(
            [
                sys.executable, "-m", "vllm.entrypoints.openai.api_server",
                "--model", model_name,
                # The server has no authentication, so keep it off the network.
                "--host", "127.0.0.1",
                "--port", "8000",
                "--max-model-len", "128",
                "--kv-cache-memory-bytes", str(KV_CACHE_BYTES),
                "--enforce-eager",
            ],
            stdout=server_log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        print(f"  Server process started (PID: {server_process.pid})")
        print(f"  Server logs: {SERVER_LOG}")

        # Save PID for later tasks
        with open(os.path.join(MARKERS_DIR, "vllm_server_pid.txt"), "w") as f:
            f.write(str(server_process.pid))

    # Wait for server to be ready
    print("\n  Waiting for server to be ready...")
    if wait_for_server(server_url):
        print("  Server is ready!")
    else:
        print(f"  ERROR: Server did not start within timeout. Last lines of {SERVER_LOG}:\n" + (open(SERVER_LOG).read()[-1500:] if os.path.exists(SERVER_LOG) else "  (no log)"))
        print("  To retry, stop the old server (pkill -f vllm.entrypoints.openai.api_server) and run this script again.")
        sys.exit(1)

    # --- SEND REQUEST ---
    print(f"\n--- SENDING REQUEST ---")
    print(f"Endpoint: {server_url}/v1/completions")

    from openai import OpenAI

    # TODO 1: Configure the OpenAI client to point to the local vLLM server
    # Hint: Point the client to the local vLLM server URL
    client = OpenAI(base_url="http://localhost:8000/v1", api_key="not-needed")  # TODO: Set to "http://localhost:8000/v1" and "not-needed"

    # TODO 2: Send a completion request
    # Hint: Use the model_name variable
    start_time = time.time()
    response = client.completions.create(
        model=model_name,  # TODO: Set to model_name
        prompt=prompt,
        max_tokens=50,
        temperature=0.7,
    )
    end_time = time.time()

    # Extract response
    response_text = response.choices[0].text
    latency = end_time - start_time

    # --- RESPONSE ---
    print(f"\n--- RESPONSE ---")
    print(f"Model: {response.model}")
    print(f"Response: {response_text[:200]}")
    print(f"Latency: {latency:.2f}s")

    if response.usage:
        print(f"Prompt tokens: {response.usage.prompt_tokens}")
        print(f"Completion tokens: {response.usage.completion_tokens}")

    # --- API DETAILS ---
    print(f"\n--- API DETAILS ---")
    print(f"Endpoint: {server_url}/v1/completions")
    print(f"Format: OpenAI-compatible (drop-in replacement)")
    print(f"Auth: No API key needed (local server)")

    # --- KEY INSIGHT ---
    print("\n" + "=" * 65)
    print("KEY INSIGHT:")
    print("- vLLM serves an OpenAI-compatible API out of the box")
    print("- Any app using the OpenAI SDK works with vLLM - zero code changes")
    print("- This is how you self-host LLMs in production")
    print("- The server stays running for Tasks 6-8")
    print("=" * 65)

    # Create marker
    with open(os.path.join(MARKERS_DIR, "task5_complete.txt"), "w") as f:
        f.write("TASK_5_COMPLETE\n")

    print("\nTask 5 Complete!")
    print("Next: ./run.sh 6")


if __name__ == "__main__":
    main()
