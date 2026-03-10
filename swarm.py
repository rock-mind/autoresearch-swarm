"""
autoresearch-swarm: Multi-agent autonomous ML research.

Launches N agents across GPUs, starts a live dashboard,
and coordinates result sharing between agents.

Usage:
    uv run swarm.py --agents 4 --gpus 0,1,2,3
    uv run swarm.py --agents 2 --gpus 0,1 --model claude-sonnet-4-20250514
    uv run swarm.py --agents 1 --gpus 0 --dashboard-port 9090

Environment:
    ANTHROPIC_API_KEY  — required for LLM-driven experiment proposals
"""

import argparse
import os
import signal
import subprocess
import sys
import threading
import time

from dashboard import run_dashboard
from results_db import init_db, get_summary
from report import generate_report

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def launch_agent(agent_id: int, gpu_id: int, model: str,
                 max_experiments: int, sync_interval: int) -> subprocess.Popen:
    """Launch a single agent as a subprocess."""
    venv_python = os.path.join(BASE_DIR, ".venv", "bin", "python")
    if not os.path.exists(venv_python):
        venv_python = sys.executable

    cmd = [
        venv_python, os.path.join(BASE_DIR, "agent.py"),
        "--agent-id", str(agent_id),
        "--gpu", str(gpu_id),
        "--model", model,
        "--sync-interval", str(sync_interval),
    ]
    if max_experiments > 0:
        cmd.extend(["--max-experiments", str(max_experiments)])

    env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu_id)}

    log_dir = os.path.join(BASE_DIR, "workspaces", f"agent-{agent_id}")
    os.makedirs(log_dir, exist_ok=True)
    log_file = open(os.path.join(log_dir, "agent.log"), "w")

    proc = subprocess.Popen(cmd, env=env, stdout=log_file, stderr=subprocess.STDOUT)
    return proc


def main():
    parser = argparse.ArgumentParser(
        description="autoresearch-swarm: multi-agent autonomous ML research"
    )
    parser.add_argument("--agents", type=int, required=True, help="Number of agents to launch")
    parser.add_argument("--gpus", type=str, required=True, help="Comma-separated GPU IDs (e.g., 0,1,2,3)")
    parser.add_argument("--model", default="claude-sonnet-4-20250514", help="Claude model for experiment proposals")
    parser.add_argument("--max-experiments", type=int, default=0, help="Max experiments per agent (0=infinite)")
    parser.add_argument("--sync-interval", type=int, default=5, help="Sync from global best every N experiments")
    parser.add_argument("--dashboard-port", type=int, default=8080, help="Dashboard HTTP port")
    parser.add_argument("--no-dashboard", action="store_true", help="Disable web dashboard")
    parser.add_argument("--report-on-exit", action="store_true", help="Generate report when swarm stops")
    args = parser.parse_args()

    gpu_ids = [int(g.strip()) for g in args.gpus.split(",")]
    if args.agents > len(gpu_ids):
        # Round-robin GPU assignment when more agents than GPUs
        gpu_assignment = [gpu_ids[i % len(gpu_ids)] for i in range(args.agents)]
        print(f"Warning: {args.agents} agents > {len(gpu_ids)} GPUs, sharing GPUs via round-robin")
    else:
        gpu_assignment = gpu_ids[:args.agents]

    # Verify API key
    if not os.environ.get("ANTHROPIC_API_KEY"):
        print("Error: ANTHROPIC_API_KEY environment variable is required.")
        sys.exit(1)

    # Initialize shared database
    init_db()

    print(f"=== autoresearch-swarm ===")
    print(f"Agents: {args.agents}")
    print(f"GPUs:   {gpu_assignment}")
    print(f"Model:  {args.model}")
    print()

    # Start dashboard in background thread
    if not args.no_dashboard:
        dashboard_thread = threading.Thread(
            target=run_dashboard, args=(args.dashboard_port,), daemon=True
        )
        dashboard_thread.start()
        print(f"Dashboard: http://localhost:{args.dashboard_port}")
        print()

    # Launch agents
    processes = []
    for i in range(args.agents):
        gpu = gpu_assignment[i]
        print(f"Launching agent {i} on GPU {gpu}...")
        proc = launch_agent(i, gpu, args.model, args.max_experiments, args.sync_interval)
        processes.append(proc)
        time.sleep(2)  # stagger starts to avoid data download race

    print(f"\nAll {args.agents} agents launched. Press Ctrl+C to stop.\n")

    # Graceful shutdown handler
    shutdown = threading.Event()

    def handle_signal(signum, frame):
        print("\nShutting down agents...")
        shutdown.set()
        for proc in processes:
            proc.terminate()

    signal.signal(signal.SIGINT, handle_signal)
    signal.signal(signal.SIGTERM, handle_signal)

    # Monitor loop
    try:
        while not shutdown.is_set():
            alive = sum(1 for p in processes if p.poll() is None)
            if alive == 0:
                print("All agents finished.")
                break
            shutdown.wait(timeout=30)

            # Periodic status
            if not shutdown.is_set():
                summary = get_summary()
                best = summary.get("best_val_bpb")
                best_str = f"{best:.6f}" if best else "—"
                print(f"[swarm] {alive}/{args.agents} agents alive | "
                      f"{summary['total_experiments']} experiments | "
                      f"best val_bpb: {best_str}")
    except KeyboardInterrupt:
        handle_signal(None, None)

    # Wait for agents to finish
    for proc in processes:
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()

    # Generate report
    if args.report_on_exit:
        report = generate_report()
        report_path = os.path.join(BASE_DIR, "report.md")
        with open(report_path, "w") as f:
            f.write(report)
        print(f"\nReport saved to {report_path}")

    print("\nSwarm stopped.")
    summary = get_summary()
    if summary["best_val_bpb"]:
        print(f"Best val_bpb: {summary['best_val_bpb']:.6f} (agent {summary['best_agent']})")
        print(f"Total experiments: {summary['total_experiments']}")


if __name__ == "__main__":
    main()
