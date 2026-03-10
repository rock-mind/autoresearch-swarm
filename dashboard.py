"""
Live dashboard for autoresearch swarm.

Minimal HTTP server using only Python stdlib — no Flask needed.
Serves a real-time web UI that polls /api/status every 2 seconds.

Usage:
    python dashboard.py                  # default port 8080
    python dashboard.py --port 9090
"""

import argparse
import json
import os
import sys
from http.server import HTTPServer, BaseHTTPRequestHandler

# Ensure imports work regardless of cwd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from results_db import get_all_results, get_agents, get_summary, init_db

DASHBOARD_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>autoresearch swarm</title>
<script src="https://cdn.jsdelivr.net/npm/chart.js@4"></script>
<style>
  :root {
    --bg: #0d1117; --surface: #161b22; --border: #30363d;
    --text: #e6edf3; --text2: #8b949e; --green: #3fb950;
    --red: #f85149; --yellow: #d29922; --blue: #58a6ff;
  }
  * { margin: 0; padding: 0; box-sizing: border-box; }
  body { font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Helvetica, Arial, sans-serif;
         background: var(--bg); color: var(--text); padding: 24px; line-height: 1.5; }
  h1 { font-size: 24px; margin-bottom: 4px; }
  .subtitle { color: var(--text2); margin-bottom: 24px; font-size: 14px; }
  .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 16px; margin-bottom: 24px; }
  .card { background: var(--surface); border: 1px solid var(--border); border-radius: 8px; padding: 16px; }
  .card .label { color: var(--text2); font-size: 12px; text-transform: uppercase; letter-spacing: 0.5px; }
  .card .value { font-size: 28px; font-weight: 600; margin-top: 4px; }
  .agents { display: grid; grid-template-columns: repeat(auto-fit, minmax(280px, 1fr)); gap: 12px; margin-bottom: 24px; }
  .agent-card { background: var(--surface); border: 1px solid var(--border); border-radius: 8px; padding: 14px; }
  .agent-header { display: flex; justify-content: space-between; align-items: center; margin-bottom: 8px; }
  .agent-name { font-weight: 600; }
  .status { padding: 2px 8px; border-radius: 12px; font-size: 11px; font-weight: 500; text-transform: uppercase; }
  .status-running { background: rgba(63,185,80,0.15); color: var(--green); }
  .status-proposing { background: rgba(88,166,255,0.15); color: var(--blue); }
  .status-idle { background: rgba(139,148,158,0.15); color: var(--text2); }
  .status-syncing { background: rgba(210,153,34,0.15); color: var(--yellow); }
  .status-stopped { background: rgba(248,81,73,0.15); color: var(--red); }
  .status-evaluating { background: rgba(210,153,34,0.15); color: var(--yellow); }
  .agent-detail { color: var(--text2); font-size: 13px; }
  .chart-container { background: var(--surface); border: 1px solid var(--border); border-radius: 8px;
                     padding: 16px; margin-bottom: 24px; }
  table { width: 100%; border-collapse: collapse; font-size: 13px; }
  th { text-align: left; color: var(--text2); font-weight: 500; padding: 8px 12px;
       border-bottom: 1px solid var(--border); font-size: 12px; text-transform: uppercase; }
  td { padding: 8px 12px; border-bottom: 1px solid var(--border); }
  .keep { color: var(--green); } .discard { color: var(--text2); } .crash { color: var(--red); }
  .table-wrap { background: var(--surface); border: 1px solid var(--border); border-radius: 8px;
                overflow-x: auto; max-height: 400px; overflow-y: auto; }
</style>
</head>
<body>
  <h1>autoresearch swarm</h1>
  <p class="subtitle">Live experiment dashboard &mdash; refreshes every 2s</p>

  <div class="grid" id="summary"></div>
  <div class="agents" id="agents"></div>
  <div class="chart-container"><canvas id="chart" height="80"></canvas></div>
  <div class="table-wrap"><table id="results"><thead><tr>
    <th>#</th><th>Agent</th><th>val_bpb</th><th>Memory</th><th>Status</th><th>Description</th><th>Time</th>
  </tr></thead><tbody></tbody></table></div>

<script>
const COLORS = ['#58a6ff','#3fb950','#d29922','#f85149','#bc8cff','#f0883e','#39d353','#db61a2'];

let chart = null;

function renderSummary(s) {
  document.getElementById('summary').innerHTML = [
    {label:'Total Experiments', value: s.total_experiments, color:'var(--text)'},
    {label:'Kept', value: s.keeps, color:'var(--green)'},
    {label:'Discarded', value: s.discards, color:'var(--text2)'},
    {label:'Crashes', value: s.crashes, color:'var(--red)'},
    {label:'Best val_bpb', value: s.best_val_bpb ? s.best_val_bpb.toFixed(6) : '—', color:'var(--blue)'},
  ].map(c => `<div class="card"><div class="label">${c.label}</div><div class="value" style="color:${c.color}">${c.value}</div></div>`).join('');
}

function renderAgents(agents) {
  document.getElementById('agents').innerHTML = agents.map(a => {
    const st = a.status || 'idle';
    const bpb = a.best_val_bpb ? a.best_val_bpb.toFixed(6) : '—';
    return `<div class="agent-card">
      <div class="agent-header">
        <span class="agent-name">Agent ${a.id} (GPU ${a.gpu_id})</span>
        <span class="status status-${st}">${st}</span>
      </div>
      <div class="agent-detail">Best: ${bpb} &bull; Experiments: ${a.experiments_run}</div>
      <div class="agent-detail" style="margin-top:4px;font-size:12px;opacity:0.7">${a.current_experiment||''}</div>
    </div>`;
  }).join('');
}

function renderChart(results) {
  const agents = [...new Set(results.map(r => r.agent_id))];
  const datasets = agents.map((aid, i) => {
    const kept = results.filter(r => r.agent_id === aid && r.status === 'keep' && r.val_bpb > 0);
    let best = Infinity;
    const data = kept.map((r, idx) => { best = Math.min(best, r.val_bpb); return {x: idx, y: best}; });
    return { label: `Agent ${aid}`, data, borderColor: COLORS[i % COLORS.length],
             backgroundColor: 'transparent', tension: 0.3, pointRadius: 3 };
  });
  if (!chart) {
    chart = new Chart(document.getElementById('chart'), {
      type: 'line', data: {datasets},
      options: { responsive: true, plugins: {title:{display:true,text:'Best val_bpb per Agent',color:'#e6edf3'}},
        scales: { x:{title:{display:true,text:'Kept Experiment #',color:'#8b949e'},ticks:{color:'#8b949e'},grid:{color:'#21262d'}},
                  y:{title:{display:true,text:'val_bpb',color:'#8b949e'},ticks:{color:'#8b949e'},grid:{color:'#21262d'}} }}
    });
  } else { chart.data.datasets = datasets; chart.update('none'); }
}

function renderResults(results) {
  const tbody = document.querySelector('#results tbody');
  tbody.innerHTML = results.slice().reverse().slice(0, 100).map(r => {
    const bpb = r.val_bpb > 0 ? r.val_bpb.toFixed(6) : '—';
    const mem = r.peak_memory_gb > 0 ? r.peak_memory_gb.toFixed(1) + ' GB' : '—';
    const time = r.created_at ? r.created_at.split('.')[0] : '';
    return `<tr><td>${r.experiment_num}</td><td>Agent ${r.agent_id}</td>
      <td class="${r.status}">${bpb}</td><td>${mem}</td>
      <td class="${r.status}">${r.status}</td><td>${r.description||''}</td><td>${time}</td></tr>`;
  }).join('');
}

async function poll() {
  try {
    const resp = await fetch('/api/status');
    const data = await resp.json();
    renderSummary(data.summary);
    renderAgents(data.agents);
    renderChart(data.results);
    renderResults(data.results);
  } catch(e) { console.error('Poll error:', e); }
}
poll();
setInterval(poll, 2000);
</script>
</body>
</html>"""


class DashboardHandler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        pass  # suppress request logs

    def do_GET(self):
        if self.path == "/" or self.path == "/index.html":
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.end_headers()
            self.wfile.write(DASHBOARD_HTML.encode())
        elif self.path == "/api/status":
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            data = {
                "summary": get_summary(),
                "agents": get_agents(),
                "results": get_all_results(),
            }
            self.wfile.write(json.dumps(data).encode())
        else:
            self.send_error(404)


def run_dashboard(port: int = 8080):
    init_db()
    server = HTTPServer(("0.0.0.0", port), DashboardHandler)
    print(f"Dashboard running at http://localhost:{port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        server.shutdown()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the swarm dashboard")
    parser.add_argument("--port", type=int, default=8080)
    args = parser.parse_args()
    run_dashboard(args.port)
