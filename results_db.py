"""
Shared results database for multi-agent experiments.
SQLite with WAL mode for safe concurrent access from multiple agent processes.
"""

import sqlite3
import os
import threading
from dataclasses import dataclass
from typing import List, Optional

DB_PATH = os.path.join(os.path.dirname(__file__), "results.db")
_local = threading.local()


@dataclass
class ExperimentResult:
    id: int
    agent_id: int
    experiment_num: int
    val_bpb: float
    peak_memory_gb: float
    status: str  # 'keep', 'discard', 'crash'
    description: str
    code: str  # full train.py snapshot
    created_at: str


def _get_conn(db_path: str = DB_PATH) -> sqlite3.Connection:
    """Get a thread-local connection with WAL mode enabled."""
    if not hasattr(_local, "conn") or _local.conn is None:
        _local.conn = sqlite3.connect(db_path, timeout=30)
        _local.conn.execute("PRAGMA journal_mode=WAL")
        _local.conn.execute("PRAGMA busy_timeout=5000")
        _local.conn.row_factory = sqlite3.Row
    return _local.conn


def init_db(db_path: str = DB_PATH):
    """Create tables if they don't exist."""
    conn = _get_conn(db_path)
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS results (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            agent_id INTEGER NOT NULL,
            experiment_num INTEGER NOT NULL,
            val_bpb REAL,
            peak_memory_gb REAL,
            status TEXT NOT NULL,
            description TEXT,
            code TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        );
        CREATE TABLE IF NOT EXISTS agents (
            id INTEGER PRIMARY KEY,
            gpu_id INTEGER,
            status TEXT DEFAULT 'idle',
            current_experiment TEXT,
            best_val_bpb REAL,
            experiments_run INTEGER DEFAULT 0,
            last_updated TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        );
    """)
    conn.commit()


def register_agent(agent_id: int, gpu_id: int, db_path: str = DB_PATH):
    conn = _get_conn(db_path)
    conn.execute(
        "INSERT OR REPLACE INTO agents (id, gpu_id, status, experiments_run, last_updated) "
        "VALUES (?, ?, 'idle', 0, CURRENT_TIMESTAMP)",
        (agent_id, gpu_id),
    )
    conn.commit()


def update_agent_status(agent_id: int, status: str, current_experiment: str = None,
                        best_val_bpb: float = None, db_path: str = DB_PATH):
    conn = _get_conn(db_path)
    fields = ["status = ?", "last_updated = CURRENT_TIMESTAMP"]
    values = [status]
    if current_experiment is not None:
        fields.append("current_experiment = ?")
        values.append(current_experiment)
    if best_val_bpb is not None:
        fields.append("best_val_bpb = ?")
        values.append(best_val_bpb)
    values.append(agent_id)
    conn.execute(f"UPDATE agents SET {', '.join(fields)} WHERE id = ?", values)
    conn.execute(
        "UPDATE agents SET experiments_run = experiments_run + 1 WHERE id = ? AND ? = 'evaluating'",
        (agent_id, status),
    )
    conn.commit()


def record_result(agent_id: int, experiment_num: int, val_bpb: float,
                  peak_memory_gb: float, status: str, description: str,
                  code: str, db_path: str = DB_PATH) -> int:
    conn = _get_conn(db_path)
    cur = conn.execute(
        "INSERT INTO results (agent_id, experiment_num, val_bpb, peak_memory_gb, "
        "status, description, code) VALUES (?, ?, ?, ?, ?, ?, ?)",
        (agent_id, experiment_num, val_bpb, peak_memory_gb, status, description, code),
    )
    conn.commit()
    return cur.lastrowid


def get_all_results(db_path: str = DB_PATH) -> List[dict]:
    conn = _get_conn(db_path)
    rows = conn.execute(
        "SELECT * FROM results ORDER BY created_at ASC"
    ).fetchall()
    return [dict(r) for r in rows]


def get_agent_results(agent_id: int, db_path: str = DB_PATH) -> List[dict]:
    conn = _get_conn(db_path)
    rows = conn.execute(
        "SELECT * FROM results WHERE agent_id = ? ORDER BY created_at ASC",
        (agent_id,),
    ).fetchall()
    return [dict(r) for r in rows]


def get_global_best(db_path: str = DB_PATH) -> Optional[dict]:
    conn = _get_conn(db_path)
    row = conn.execute(
        "SELECT * FROM results WHERE status = 'keep' AND val_bpb > 0 "
        "ORDER BY val_bpb ASC LIMIT 1"
    ).fetchone()
    return dict(row) if row else None


def get_agents(db_path: str = DB_PATH) -> List[dict]:
    conn = _get_conn(db_path)
    rows = conn.execute(
        "SELECT * FROM agents ORDER BY id ASC"
    ).fetchall()
    return [dict(r) for r in rows]


def get_summary(db_path: str = DB_PATH) -> dict:
    conn = _get_conn(db_path)
    total = conn.execute("SELECT COUNT(*) FROM results").fetchone()[0]
    keeps = conn.execute("SELECT COUNT(*) FROM results WHERE status='keep'").fetchone()[0]
    discards = conn.execute("SELECT COUNT(*) FROM results WHERE status='discard'").fetchone()[0]
    crashes = conn.execute("SELECT COUNT(*) FROM results WHERE status='crash'").fetchone()[0]
    best = get_global_best(db_path)
    return {
        "total_experiments": total,
        "keeps": keeps,
        "discards": discards,
        "crashes": crashes,
        "best_val_bpb": best["val_bpb"] if best else None,
        "best_description": best["description"] if best else None,
        "best_agent": best["agent_id"] if best else None,
    }
