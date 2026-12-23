#!/usr/bin/env python3
"""
Task 8: Production Monitoring Dashboard (Capstone)
Build a live Gradio dashboard to monitor vLLM inference metrics.
"""

import os
import sys
import json
import time
import socket

# Disable Gradio analytics to avoid CORS errors behind reverse proxy
os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"

# The lab reads /root/markers, which only root can write to.
MARKERS_DIR = os.environ.get("MARKERS_DIR") or (
    "/root/markers"
    if os.geteuid() == 0
    else os.path.join(os.path.dirname(os.path.abspath(__file__)), "markers")
)

# The dashboard has no login. Set DASHBOARD_HOST=0.0.0.0 to open it to the network.
DASHBOARD_HOST = os.environ.get("DASHBOARD_HOST", "127.0.0.1")
DASHBOARD_PORT = 7860


def load_metrics(name):
    """Read a key=value metrics file, or return {} if that task hasn't run."""
    path = os.path.join(MARKERS_DIR, name)
    if not os.path.exists(path):
        return {}
    with open(path, "r") as f:
        return {k: float(v) for k, v in (line.strip().split("=") for line in f if "=" in line)}


def load_json(name):
    """Read a JSON results file, or return [] if that task hasn't run."""
    path = os.path.join(MARKERS_DIR, name)
    if not os.path.exists(path):
        return []
    with open(path, "r") as f:
        return json.load(f)


def main():
    print("=" * 65)
    print("Task 8: Production Monitoring Dashboard (Capstone)")
    print("=" * 65)

    import gradio as gr
    import requests

    server_url = "http://localhost:8000"
    model_name = "HuggingFaceTB/SmolLM-135M"

    # Verify server is running
    try:
        resp = requests.get(f"{server_url}/health", timeout=5)
        if resp.status_code != 200:
            raise Exception("Server not healthy")
    except Exception:
        print("\nERROR: vLLM server is not running on port 8000.")
        print("Run Task 5 first: ./run.sh 5")
        sys.exit(1)

    with socket.socket() as s:
        if s.connect_ex(("127.0.0.1", DASHBOARD_PORT)) == 0:
            sys.exit(f"\nERROR: Port {DASHBOARD_PORT} is already in use. If that's an earlier "
                     "dashboard, stop it with Ctrl+C and run this script again.")

    print(f"\nServer: {server_url} (running)")
    print(f"Dashboard will be available at: http://localhost:{DASHBOARD_PORT}")
    print("-" * 65)

    # Load previous results
    hf_baseline = load_metrics("hf_baseline.txt")
    vllm_baseline = load_metrics("vllm_baseline.txt")
    load_test_results = load_json("load_test_results.json")
    tuning_results = load_json("tuning_results.json")

    # TODO 1: Send a test request to the vLLM server
    # Hint: Use the requests library to send a POST request
    def get_live_metrics():
        """Send a test request and return latency and token count."""
        try:
            payload = {
                "model": model_name,
                "prompt": "Hello, how are you?",
                "max_tokens": 20,
                "temperature": 0.7,
            }
            start = time.time()
            resp = requests.post(  # TODO: Set to requests.post
                f"{server_url}/v1/completions",
                json=payload,
                headers={"Content-Type": "application/json"},
                timeout=60,
            )
            latency = time.time() - start
            resp.raise_for_status()
            data = resp.json()
            tokens = data.get("usage", {}).get("completion_tokens", 0)
            tps = tokens / latency if latency > 0 else 0
            return {
                "latency": round(latency, 3),
                "tokens": tokens,
                "tokens_per_second": round(tps, 1),
                "status": "healthy",
            }
        except requests.exceptions.ConnectionError:
            status = "error: vLLM server is not reachable"
        except Exception as e:
            status = f"error: {str(e)}"
        return {"latency": 0, "tokens": 0, "tokens_per_second": 0, "status": status}

    # TODO 2: Build the comparison chart data
    # Hint: Use the baseline values loaded above
    hf_tps = hf_baseline.get("tokens_per_second", 0)
    vllm_tps = vllm_baseline.get("tokens_per_second", 0)
    measured = {name: tps for name, tps in (("HuggingFace", hf_tps), ("vLLM", vllm_tps)) if tps > 0}

    # TODO 3: Calculate the improvement ratio
    # Hint: Divide vLLM speed by HuggingFace speed
    improvement = vllm_tps / hf_tps if hf_tps > 0 else 0  # TODO: Set to vllm_tps / hf_tps

    hf_text = f"{hf_tps:.1f}" if hf_tps else "not measured"
    vllm_text = f"{vllm_tps:.1f}" if vllm_tps else "not measured"
    improvement_text = f"{improvement:.1f}x" if improvement else "-"
    if improvement > 1:
        verdict = f"**vLLM is {improvement:.1f}x faster** for single-request inference."
    elif improvement:
        verdict = "vLLM was not faster for a single request in this measurement."
    else:
        verdict = "Run Task 1 (HuggingFace) and Task 2 (vLLM) to compare the two engines."

    # --- THEME AND CSS ---
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib.figure import Figure

    def make_bar_chart(labels, values, colors, title, xlabel=None, figsize=(6, 3.5)):
        fig = Figure(figsize=figsize)
        ax = fig.subplots()
        bars = ax.bar(labels, values, color=colors, width=0.5, edgecolor="white")
        if xlabel:
            ax.set_xlabel(xlabel)
        ax.set_ylabel("Tokens per Second")
        ax.set_title(title)
        ax.bar_label(bars, fmt="%.1f", padding=2, fontweight="bold")
        ax.set_ylim(0, max(values) * 1.3 if max(values) > 0 else 10)
        fig.tight_layout()
        return fig

    def make_comparison_chart():
        """Create HF vs vLLM comparison bar chart."""
        colors = {"HuggingFace": "#ef4444", "vLLM": "#22c55e"}
        return make_bar_chart(list(measured), list(measured.values()),
                              [colors[name] for name in measured],
                              "Single Request Throughput", figsize=(5, 3.5))

    def make_load_chart():
        """Create load test throughput chart."""
        return make_bar_chart([str(r["users"]) for r in load_test_results],
                              [r["throughput"] for r in load_test_results],
                              "#3b82f6", "Throughput by Concurrent Users", "Concurrent Users")

    def make_tuning_chart():
        """Create tuning results chart."""
        return make_bar_chart([r["config"] for r in tuning_results],
                              [r["throughput"] for r in tuning_results],
                              "#a855f7", "Throughput by Configuration")

    # Custom CSS - !important overrides Gradio defaults
    custom_css = """
    .gradio-container {
        max-width: 100% !important;
        padding: 40px clamp(12px, 5vw, 80px) !important;
    }

    h1, h2, h3 {
        color: #29ddff !important;
    }

    table {
        border-collapse: collapse !important;
        width: 100% !important;
        margin-bottom: 16px !important;
    }

    th {
        background: #161b22 !important;
        color: #29ddff !important;
        padding: 10px 12px !important;
        text-align: left !important;
    }

    td {
        padding: 10px 12px !important;
        border-bottom: 1px solid #29ddff22 !important;
    }

    tr:last-child td {
        border-bottom: none !important;
    }

    blockquote {
        border-left: 4px solid #29ddff !important;
        padding-left: 12px !important;
    }

    button.primary {
        background: linear-gradient(135deg, #a5fecb, #12d8fa, #1fa2ff) !important;
        color: #0a0e14 !important;
        font-weight: 600 !important;
    }

    button.primary:hover {
        background: linear-gradient(135deg, #12d8fa, #1fa2ff, #7c3aed) !important;
    }
    """

    # Dark theme with cyan accents
    dashboard_theme = gr.themes.Base(
        primary_hue=gr.themes.colors.cyan,
        secondary_hue=gr.themes.colors.purple,
        neutral_hue=gr.themes.colors.slate,
    ).set(
        body_background_fill="#0a0e14",
        body_background_fill_dark="#0a0e14",
        background_fill_primary="#161b22",
        background_fill_primary_dark="#161b22",
        background_fill_secondary="#1e293b",
        background_fill_secondary_dark="#1e293b",
        body_text_color="#ffffff",
        body_text_color_dark="#ffffff",
        body_text_color_subdued="#94a3b8",
        body_text_color_subdued_dark="#94a3b8",
        border_color_primary="#29ddff33",
        border_color_primary_dark="#29ddff33",
        input_background_fill="#161b22",
        input_background_fill_dark="#161b22",
        input_border_color="#29ddff33",
        input_border_color_dark="#29ddff33",
        button_primary_background_fill="#29ddff",
        button_primary_background_fill_dark="#29ddff",
        button_primary_background_fill_hover="#12d8fa",
        button_primary_background_fill_hover_dark="#12d8fa",
        button_primary_text_color="#0a0e14",
        button_primary_text_color_dark="#0a0e14",
        block_background_fill="#161b22",
        block_background_fill_dark="#161b22",
        block_border_color="#29ddff22",
        block_border_color_dark="#29ddff22",
        block_label_background_fill="#1e293b",
        block_label_background_fill_dark="#1e293b",
        block_label_text_color="#29ddff",
        block_label_text_color_dark="#29ddff",
    )

    # Build the dashboard
    with gr.Blocks(title="vLLM Monitoring Dashboard") as dashboard:

        gr.Markdown("# vLLM Production Monitoring Dashboard")
        gr.Markdown("*InferenceIO - SmolLM-135M Inference Server*")

        # --- ROW 1: Live Status ---
        with gr.Row():
            with gr.Column(scale=1):
                status_text = gr.Textbox(
                    label="Server Status",
                    value="Checking...",
                    interactive=False,
                )
            with gr.Column(scale=1):
                live_tps = gr.Number(
                    label="Live Tokens/sec",
                    value=0,
                    interactive=False,
                )
            with gr.Column(scale=1):
                live_latency = gr.Number(
                    label="Live Latency (s)",
                    value=0,
                    interactive=False,
                )

        refresh_btn = gr.Button("Refresh Live Metrics", variant="primary", size="lg")

        def refresh_metrics():
            metrics = get_live_metrics()
            return (
                metrics["status"],
                metrics["tokens_per_second"],
                metrics["latency"],
            )

        live_outputs = [status_text, live_tps, live_latency]
        refresh_btn.click(fn=refresh_metrics, outputs=live_outputs)
        dashboard.load(fn=refresh_metrics, outputs=live_outputs)

        gr.Markdown("---")

        # --- ROW 2: Before/After Comparison ---
        gr.Markdown("## HuggingFace vs vLLM Comparison")

        with gr.Row():
            if measured:
                with gr.Column(scale=1):
                    gr.Plot(value=make_comparison_chart(), show_label=False)
            with gr.Column(scale=1):
                gr.Markdown(f"""
### Performance Summary

| Metric | HuggingFace | vLLM |
|--------|-------------|------|
| Tokens/sec | {hf_text} | {vllm_text} |
| Improvement | - | {improvement_text} |

{verdict}
""")

        gr.Markdown("---")

        # --- ROW 3: Load Test Results ---
        if load_test_results:
            gr.Markdown("## Multi-User Load Test Results")
            gr.Plot(value=make_load_chart(), show_label=False)
            gr.Markdown("---")

        # --- ROW 4: Tuning Results ---
        if tuning_results:
            gr.Markdown("## Parameter Tuning Results")
            gr.Plot(value=make_tuning_chart(), show_label=False)
            gr.Markdown("---")

        # --- ROW 5: Lab Journey Summary ---
        hf_result = f"{hf_text} tok/s (single user)" if hf_tps else "not measured"
        vllm_result = f"{vllm_text} tok/s" if vllm_tps else "not measured"
        if improvement:
            vllm_result += f" ({improvement:.1f}x HuggingFace)"
        load_result = "not measured"
        if load_test_results:
            peak = max(load_test_results, key=lambda r: r["throughput"])
            load_result = f"Peak {peak['throughput']:.1f} tok/s at {peak['users']} users"
        tuning_result = "not measured"
        if tuning_results:
            best = max(tuning_results, key=lambda r: r["throughput"])
            tuning_result = f"Fastest config: {best['config']} ({best['throughput']:.1f} tok/s)"

        gr.Markdown("## Lab Journey Summary")
        gr.Markdown(f"""
| Task | What You Did | Key Result |
|------|-------------|------------|
| 1 | HuggingFace baseline | {hf_result} |
| 2 | vLLM offline inference | {vllm_result} |
| 3 | KV cache simulation | ~80% memory waste with contiguous allocation |
| 4 | PagedAttention simulation | ~95% memory utilization with paging |
| 5 | OpenAI-compatible API | Server on port 8000 |
| 6 | Multi-user load test | {load_result} |
| 7 | Parameter tuning | {tuning_result} |
| 8 | Monitoring dashboard | This dashboard! |
""")

        gr.Markdown("""
### Key Takeaways

1. **Inference engines matter** — same model, different speeds
2. **KV cache is the bottleneck** — traditional systems waste 60-80% of memory
3. **PagedAttention solves it** — inspired by OS virtual memory paging
4. **vLLM scales** — throughput improves with concurrent users
5. **Production needs monitoring** — always track tokens/sec and latency
""")

        gr.Markdown("---")
        gr.Markdown("**vLLM Monitoring Dashboard** — InferenceIO Production Monitoring")

    # Verify the live metrics path works before marking the task
    # complete - this catches an unfilled TODO 1, which would otherwise
    # be swallowed by get_live_metrics' error handling.
    print("\nTesting live metrics against the vLLM server...")
    metrics = get_live_metrics()
    if metrics["status"] != "healthy":
        print(f"\nERROR: Live metrics check failed: {metrics['status']}")
        sys.exit(1)

    print("\nLaunching dashboard...")
    dashboard.launch(
        server_name=DASHBOARD_HOST,
        server_port=DASHBOARD_PORT,
        share=False,
        theme=dashboard_theme,
        css=custom_css,
        prevent_thread_lock=True,
    )

    # Create marker
    os.makedirs(MARKERS_DIR, exist_ok=True)
    with open(os.path.join(MARKERS_DIR, "task8_complete.txt"), "w") as f:
        f.write("TASK_8_COMPLETE\n")

    print("\nTask 8 Complete!")
    print(f"Open http://localhost:{DASHBOARD_PORT} to view the dashboard.")
    print("Press Ctrl+C to stop.\n", flush=True)
    dashboard.block_thread()


if __name__ == "__main__":
    main()
