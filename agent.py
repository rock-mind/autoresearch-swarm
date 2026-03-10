"""
Single autonomous research agent.

Proposes experiments via Claude API, runs training, evaluates results,
keeps or discards. Designed to run as a subprocess managed by swarm.py.

Usage (standalone, for debugging):
    ANTHROPIC_API_KEY=... CUDA_VISIBLE_DEVICES=0 python agent.py --agent-id 0 --gpu 0
"""

import argparse
import os
import re
import shutil
import subprocess
import sys
import time

import anthropic

from results_db import (
    DB_PATH,
    get_agent_results,
    get_global_best,
    init_db,
    record_result,
    register_agent,
    update_agent_status,
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_MODEL = "claude-sonnet-4-20250514"

SYSTEM_PROMPT = """\
You are an autonomous ML researcher optimizing a small GPT training script.
Your single goal: lower val_bpb (validation bits per byte) within a fixed 5-minute training budget.

Rules:
- You may ONLY modify train.py. Do not reference or import anything not already available.
- Do not add new dependencies. Only use what's in pyproject.toml.
- The evaluation function (evaluate_bpb in prepare.py) is fixed and cannot be changed.
- Keep changes focused: one idea per experiment. Radical rewrites are fine if justified.
- Simpler is better. If you can remove complexity for equal results, do it.
- VRAM is a soft constraint. Some increase is OK for meaningful BPB gains.

You must respond with:
1. A one-line description of your change (after "DESCRIPTION:").
2. The complete modified train.py inside a ```python ... ``` code block.

Do NOT include explanations beyond the description line.\
"""


def _build_user_prompt(current_code: str, history: list[dict], best_global: dict | None) -> str:
    parts = []

    # History summary
    if history:
        parts.append("## Experiment history (this agent)\n")
        parts.append("| # | val_bpb | mem_gb | status | description |")
        parts.append("|---|---------|--------|--------|-------------|")
        for r in history[-20:]:  # last 20
            bpb = f"{r['val_bpb']:.6f}" if r["val_bpb"] else "crash"
            mem = f"{r['peak_memory_gb']:.1f}" if r["peak_memory_gb"] else "—"
            parts.append(f"| {r['experiment_num']} | {bpb} | {mem} | {r['status']} | {r['description']} |")
        parts.append("")

    if best_global:
        parts.append(f"## Global best across all agents: val_bpb = {best_global['val_bpb']:.6f}")
        parts.append(f"Found by agent {best_global['agent_id']}: {best_global['description']}\n")

    parts.append("## Current train.py\n")
    parts.append(f"```python\n{current_code}\n```\n")
    parts.append("Propose a single experiment to lower val_bpb. Return DESCRIPTION: line and full modified train.py.")

    return "\n".join(parts)


def _parse_response(text: str) -> tuple[str, str] | None:
    """Extract description and code from LLM response."""
    # Extract description
    desc_match = re.search(r"DESCRIPTION:\s*(.+)", text)
    description = desc_match.group(1).strip() if desc_match else "undescribed experiment"

    # Extract python code block
    code_match = re.search(r"```python\n(.*?)```", text, re.DOTALL)
    if not code_match:
        return None
    code = code_match.group(1).strip()
    if "from prepare import" not in code:
        return None
    return description, code


def _run_experiment(workspace: str, gpu_id: int) -> dict:
    """Run train.py and parse the results."""
    venv_python = os.path.join(BASE_DIR, ".venv", "bin", "python")
    if not os.path.exists(venv_python):
        venv_python = sys.executable

    env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu_id), "PYTHONPATH": BASE_DIR}
    train_path = os.path.join(workspace, "train.py")
    log_path = os.path.join(workspace, "run.log")

    try:
        result = subprocess.run(
            [venv_python, train_path],
            cwd=workspace,
            env=env,
            capture_output=True,
            text=True,
            timeout=600,  # 10 min hard timeout
        )
        output = result.stdout + "\n" + result.stderr
        with open(log_path, "w") as f:
            f.write(output)
    except subprocess.TimeoutExpired:
        return {"val_bpb": 0.0, "peak_memory_gb": 0.0, "crashed": True, "error": "timeout (>10min)"}
    except Exception as e:
        return {"val_bpb": 0.0, "peak_memory_gb": 0.0, "crashed": True, "error": str(e)}

    if result.returncode != 0:
        # Read last 30 lines for error info
        error_lines = output.strip().split("\n")[-30:]
        return {"val_bpb": 0.0, "peak_memory_gb": 0.0, "crashed": True, "error": "\n".join(error_lines)}

    # Parse metrics
    val_bpb = 0.0
    peak_mem = 0.0
    for line in output.split("\n"):
        if line.startswith("val_bpb:"):
            try:
                val_bpb = float(line.split(":")[1].strip())
            except ValueError:
                pass
        elif line.startswith("peak_vram_mb:"):
            try:
                peak_mem = float(line.split(":")[1].strip()) / 1024
            except ValueError:
                pass

    if val_bpb == 0.0:
        return {"val_bpb": 0.0, "peak_memory_gb": 0.0, "crashed": True, "error": "no val_bpb in output"}

    return {"val_bpb": val_bpb, "peak_memory_gb": peak_mem, "crashed": False, "error": None}


class ResearchAgent:
    def __init__(self, agent_id: int, gpu_id: int, model: str = DEFAULT_MODEL,
                 db_path: str = DB_PATH, sync_interval: int = 5):
        self.agent_id = agent_id
        self.gpu_id = gpu_id
        self.model = model
        self.db_path = db_path
        self.sync_interval = sync_interval
        self.workspace = os.path.join(BASE_DIR, "workspaces", f"agent-{agent_id}")
        self.best_bpb = float("inf")
        self.best_code = None
        self.experiment_num = 0
        self.client = anthropic.Anthropic()

        os.makedirs(self.workspace, exist_ok=True)
        init_db(db_path)
        register_agent(agent_id, gpu_id, db_path)

    def _log(self, msg: str):
        print(f"[Agent {self.agent_id}] {msg}", flush=True)

    def _read_train_py(self) -> str:
        path = os.path.join(self.workspace, "train.py")
        with open(path) as f:
            return f.read()

    def _write_train_py(self, code: str):
        path = os.path.join(self.workspace, "train.py")
        with open(path, "w") as f:
            f.write(code)

    def _restore_best(self):
        """Restore train.py to the best known version."""
        if self.best_code:
            self._write_train_py(self.best_code)

    def _sync_from_global_best(self):
        """Adopt code from the globally best result if it's better than ours."""
        best = get_global_best(self.db_path)
        if best and best["val_bpb"] < self.best_bpb and best["agent_id"] != self.agent_id:
            if best["code"]:
                self._write_train_py(best["code"])
                self.best_code = best["code"]
                self.best_bpb = best["val_bpb"]
                self._log(f"Synced from agent {best['agent_id']}: val_bpb={best['val_bpb']:.6f}")

    def setup(self):
        """Initialize workspace with baseline train.py and run baseline experiment."""
        src = os.path.join(BASE_DIR, "train.py")
        shutil.copy2(src, os.path.join(self.workspace, "train.py"))
        self.best_code = self._read_train_py()

        self._log("Running baseline experiment...")
        update_agent_status(self.agent_id, "running", "baseline", db_path=self.db_path)

        result = _run_experiment(self.workspace, self.gpu_id)
        self.experiment_num = 0

        if result["crashed"]:
            self._log(f"Baseline crashed: {result['error']}")
            record_result(self.agent_id, 0, 0.0, 0.0, "crash", "baseline",
                          self.best_code, self.db_path)
            return False

        self.best_bpb = result["val_bpb"]
        self._log(f"Baseline: val_bpb={result['val_bpb']:.6f}, mem={result['peak_memory_gb']:.1f}GB")
        record_result(self.agent_id, 0, result["val_bpb"], result["peak_memory_gb"],
                      "keep", "baseline", self.best_code, self.db_path)
        update_agent_status(self.agent_id, "idle", best_val_bpb=self.best_bpb, db_path=self.db_path)
        return True

    def propose_experiment(self) -> tuple[str, str] | None:
        """Ask the LLM to propose a code modification."""
        current_code = self._read_train_py()
        history = get_agent_results(self.agent_id, self.db_path)
        global_best = get_global_best(self.db_path)
        user_prompt = _build_user_prompt(current_code, history, global_best)

        try:
            response = self.client.messages.create(
                model=self.model,
                max_tokens=12000,
                system=SYSTEM_PROMPT,
                messages=[{"role": "user", "content": user_prompt}],
            )
            text = response.content[0].text
            return _parse_response(text)
        except Exception as e:
            self._log(f"LLM API error: {e}")
            return None

    def run_loop(self, max_experiments: int = 0):
        """Main experiment loop. Runs indefinitely unless max_experiments > 0."""
        if not self.setup():
            self._log("Baseline failed. Stopping.")
            return

        while True:
            self.experiment_num += 1
            if max_experiments > 0 and self.experiment_num > max_experiments:
                break

            # Periodic sync from global best
            if self.experiment_num % self.sync_interval == 0:
                update_agent_status(self.agent_id, "syncing", db_path=self.db_path)
                self._sync_from_global_best()

            # Propose experiment
            update_agent_status(self.agent_id, "proposing",
                                f"experiment {self.experiment_num}", db_path=self.db_path)
            self._log(f"Experiment {self.experiment_num}: proposing...")

            proposed = self.propose_experiment()
            if proposed is None:
                self._log("Failed to get valid proposal, retrying...")
                record_result(self.agent_id, self.experiment_num, 0.0, 0.0,
                              "crash", "invalid LLM response", "", self.db_path)
                self._restore_best()
                continue

            description, new_code = proposed
            self._log(f"Experiment {self.experiment_num}: {description}")

            # Apply and run
            self._write_train_py(new_code)
            update_agent_status(self.agent_id, "running",
                                f"#{self.experiment_num}: {description}", db_path=self.db_path)

            result = _run_experiment(self.workspace, self.gpu_id)

            if result["crashed"]:
                self._log(f"Crashed: {result['error'][:100]}")
                record_result(self.agent_id, self.experiment_num, 0.0, 0.0,
                              "crash", description, new_code, self.db_path)
                self._restore_best()
                continue

            # Evaluate
            update_agent_status(self.agent_id, "evaluating", db_path=self.db_path)
            val_bpb = result["val_bpb"]
            mem_gb = result["peak_memory_gb"]

            if val_bpb < self.best_bpb:
                self._log(f"KEEP: val_bpb={val_bpb:.6f} (was {self.best_bpb:.6f}, "
                          f"delta={self.best_bpb - val_bpb:.6f})")
                self.best_bpb = val_bpb
                self.best_code = new_code
                record_result(self.agent_id, self.experiment_num, val_bpb, mem_gb,
                              "keep", description, new_code, self.db_path)
                update_agent_status(self.agent_id, "idle",
                                    best_val_bpb=self.best_bpb, db_path=self.db_path)
            else:
                self._log(f"DISCARD: val_bpb={val_bpb:.6f} (best={self.best_bpb:.6f})")
                record_result(self.agent_id, self.experiment_num, val_bpb, mem_gb,
                              "discard", description, new_code, self.db_path)
                self._restore_best()
                update_agent_status(self.agent_id, "idle", db_path=self.db_path)

        update_agent_status(self.agent_id, "stopped", db_path=self.db_path)
        self._log(f"Done. Best val_bpb={self.best_bpb:.6f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run a single research agent")
    parser.add_argument("--agent-id", type=int, required=True)
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Claude model to use")
    parser.add_argument("--max-experiments", type=int, default=0, help="Max experiments (0=infinite)")
    parser.add_argument("--sync-interval", type=int, default=5, help="Sync from global best every N experiments")
    args = parser.parse_args()

    agent = ResearchAgent(
        agent_id=args.agent_id,
        gpu_id=args.gpu,
        model=args.model,
        sync_interval=args.sync_interval,
    )
    agent.run_loop(max_experiments=args.max_experiments)
