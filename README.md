# autoresearch-swarm

Multi-agent fork of [karpathy/autoresearch](https://github.com/karpathy/autoresearch). While you sleep, a swarm of AI agents runs hundreds of experiments across your GPUs, sharing discoveries in real-time.

![teaser](progress.png)

## What's new over upstream

| Feature | upstream | swarm |
|---------|----------|-------|
| Agents | 1 (manual Claude Code session) | N (programmatic, via Claude API) |
| GPUs | 1 | multi-GPU, one agent per GPU |
| Result sharing | none | agents sync best code from each other |
| Monitoring | grep run.log | live web dashboard |
| Reporting | manual TSV | auto-generated markdown report |

The original three files (`prepare.py`, `train.py`, `program.md`) are untouched. The swarm layer is additive.

## Quick start

**Requirements:** NVIDIA GPU(s), Python 3.10+, [uv](https://docs.astral.sh/uv/), an [Anthropic API key](https://console.anthropic.com/).

```bash
# 1. Install dependencies
uv sync

# 2. Download data and train tokenizer (one-time)
uv run prepare.py

# 3. Verify single-GPU training works
uv run train.py

# 4. Launch the swarm
export ANTHROPIC_API_KEY=sk-ant-...
uv run swarm.py --agents 4 --gpus 0,1,2,3
```

Open http://localhost:8080 to watch the dashboard.

## How it works

```
swarm.py          — orchestrator: launches agents, runs dashboard, coordinates
  agent.py        — autonomous researcher: proposes experiments via Claude API,
                    runs training, evaluates, keeps or discards
  dashboard.py    — live web UI (stdlib http.server, no Flask)
  results_db.py   — shared SQLite database (WAL mode, safe concurrent writes)
  report.py       — auto-generate markdown research report
```

Each agent:
1. Gets assigned a GPU and an isolated workspace (`workspaces/agent-N/`)
2. Runs the baseline `train.py` to establish a starting val_bpb
3. Enters an infinite loop: ask Claude to propose a code change, apply it, train for 5 minutes, evaluate
4. If val_bpb improves, keep. Otherwise discard and revert.
5. Every N experiments, check if another agent found something better and adopt their code.

## Single agent mode

The original workflow still works. Open Claude Code in this repo and say:

```
Hi have a look at program.md and let's kick off a new experiment!
```

## Swarm options

```
uv run swarm.py --agents 4 --gpus 0,1,2,3           # 4 agents, 4 GPUs
uv run swarm.py --agents 8 --gpus 0,1,2,3            # 8 agents, round-robin on 4 GPUs
uv run swarm.py --agents 2 --gpus 0,1 --no-dashboard # headless
uv run swarm.py --agents 4 --gpus 0,1,2,3 \
    --max-experiments 50 --report-on-exit             # stop after 50 each, write report
uv run swarm.py --agents 4 --gpus 0,1,2,3 \
    --model claude-sonnet-4-20250514                     # specify model
```

## Generate a report

After (or during) a swarm run:

```bash
uv run report.py -o report.md
```

Produces a markdown report with: experiment summary, progression of improvements, top deltas by magnitude, per-agent statistics, and crash log.

## Dashboard

The dashboard runs on `http://localhost:8080` (configurable via `--dashboard-port`). It shows:

- Summary cards: total experiments, keeps, discards, crashes, best val_bpb
- Per-agent status: GPU assignment, current task, best result
- Progress chart: running-best val_bpb per agent over time
- Results table: all experiments with metrics and descriptions

Built with vanilla HTML/CSS/JS + Chart.js (CDN). No build step.

## Project structure

```
prepare.py        — fixed data prep + eval (do not modify)
train.py          — model + training loop (agents modify copies of this)
program.md        — instructions for single-agent mode (Claude Code / Codex)
swarm.py          — multi-agent orchestrator + dashboard launcher
agent.py          — single autonomous agent (Claude API-driven)
dashboard.py      — live web dashboard
results_db.py     — shared experiment results (SQLite)
report.py         — research report generator
analysis.ipynb    — manual analysis notebook (from upstream)
pyproject.toml    — dependencies
```

## Design choices

Everything from upstream applies, plus:

- **One agent per GPU.** Each agent gets an isolated workspace with its own `train.py` copy. No file contention.
- **SQLite with WAL.** Multiple agents write results concurrently without locking issues. WAL mode allows concurrent readers and writers.
- **Periodic sync.** Every N experiments, an agent checks if the global best (from any agent) beats its own best. If so, it adopts that code. This balances independent exploration with knowledge sharing.
- **Stdlib dashboard.** No Flask/Django dependency. Python's built-in `http.server` + a single HTML page with Chart.js from CDN.
- **Additive, not invasive.** The original three files are untouched. You can still use single-agent mode exactly as upstream.

## Acknowledgments

Built on top of [karpathy/autoresearch](https://github.com/karpathy/autoresearch).

## License

MIT
