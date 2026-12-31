"""Operational store: user feedback, recommendation audit trail, metrics.

Single SQLite file (``data/processed/app.db``) — swap for Postgres in
production keeping the same schema (see ``src/data/schema.sql`` conventions).

NOTE: ``sqlite3.connect`` used as a context manager commits but does NOT
close — every helper below closes explicitly to avoid WAL lock leaks.

- ``feedback``      : explicit user signals closing the learning loop and
                      feeding propensity logging for retraining.
- ``audit_log``     : every recommendation served (model version + item ids)
                      — required for contesting an HR decision.
- ``metrics``       : counters exposed on ``/api/metrics`` (Prometheus format).
"""
from __future__ import annotations

import json
import sqlite3
import threading
import time
from pathlib import Path

_SCHEMA = """
CREATE TABLE IF NOT EXISTS feedback (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts REAL NOT NULL,
    user_id TEXT NOT NULL,
    item_id TEXT NOT NULL,
    label TEXT NOT NULL,          -- relevant | not_relevant | clicked | applied | ignored
    stage TEXT,
    context TEXT                  -- JSON: position, score, coverage, badges
);
CREATE TABLE IF NOT EXISTS audit_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts REAL NOT NULL,
    user_id TEXT NOT NULL,
    endpoint TEXT NOT NULL,
    model_version TEXT,
    payload TEXT NOT NULL         -- JSON: item_ids, scores, latency_ms
);
CREATE TABLE IF NOT EXISTS metrics (
    name TEXT NOT NULL,
    labels TEXT NOT NULL DEFAULT '{}',
    value REAL NOT NULL DEFAULT 0,
    ts REAL NOT NULL,
    PRIMARY KEY (name, labels)
);
CREATE TABLE IF NOT EXISTS chat_threads (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    owner TEXT NOT NULL,           -- user_id or role bucket owning the thread
    title TEXT NOT NULL,
    created_ts REAL NOT NULL,
    updated_ts REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS chat_messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    thread_id INTEGER NOT NULL REFERENCES chat_threads(id) ON DELETE CASCADE,
    role TEXT NOT NULL,            -- user | assistant
    text TEXT NOT NULL,
    meta TEXT,                     -- JSON: intent, used_llm, sources, latency_ms
    ts REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_chat_msg_thread ON chat_messages(thread_id, ts);
"""

# columns added after first release — applied idempotently on init
_MIGRATIONS = [
    "ALTER TABLE chat_threads ADD COLUMN meta TEXT",
]

_lock = threading.Lock()
_db_path: Path | None = None


def _conn() -> sqlite3.Connection:
    global _db_path
    if _db_path is None:
        from src.common import data_path, load_config
        _db_path = data_path(load_config(), "app.db")
        _db_path.parent.mkdir(parents=True, exist_ok=True)
    c = sqlite3.connect(str(_db_path), timeout=10)
    c.execute("PRAGMA journal_mode=WAL")
    return c


def _write(sql: str, args: tuple) -> sqlite3.Cursor:
    """Execute one write statement on a fresh, properly closed connection."""
    init_db()
    with _lock:
        c = _conn()
        try:
            cur = c.execute(sql, args)
            c.commit()
            return cur
        finally:
            c.close()


def init_db() -> None:
    global _db_path
    with _lock:
        c = _conn()
        try:
            c.executescript(_SCHEMA)
            for sql in _MIGRATIONS:
                try:
                    c.execute(sql)
                except sqlite3.OperationalError:
                    pass  # column already exists
            c.commit()
        finally:
            c.close()


def log_feedback(user_id: str, item_id: str, label: str,
                 stage: str | None = None, context: dict | None = None) -> int:
    cur = _write(
        "INSERT INTO feedback(ts,user_id,item_id,label,stage,context) VALUES(?,?,?,?,?,?)",
        (time.time(), user_id, item_id, label, stage, json.dumps(context or {})))
    return int(cur.lastrowid)


def log_recommendation(user_id: str, item_ids: list[str], scores: list[float],
                       latency_ms: float, model_version: str,
                       endpoint: str = "/api/recommend") -> None:
    payload = json.dumps({"item_ids": item_ids,
                          "scores": [round(float(s), 4) for s in scores],
                          "latency_ms": latency_ms})
    _write("INSERT INTO audit_log(ts,user_id,endpoint,model_version,payload) "
           "VALUES(?,?,?,?,?)",
           (time.time(), user_id, endpoint, model_version, payload))
    inc_metric("recommend_served_total", {"endpoint": endpoint})
    inc_metric("recommend_latency_ms_sum", {}, latency_ms)
    inc_metric("recommend_latency_ms_count", {})


def log_chat(user_id: str, question: str, intent: str, used_llm: bool,
             latency_ms: float) -> None:
    """Audit every chat question — contestability requires the question text,
    the routed intent and whether the LLM phrased the answer."""
    payload = json.dumps({"question": question[:500], "intent": intent,
                          "used_llm": bool(used_llm)})
    _write("INSERT INTO audit_log(ts,user_id,endpoint,model_version,payload) "
           "VALUES(?,?,?,?,?)",
           (time.time(), user_id, "/api/chat", "chat/v1", payload))


# ---------------- chat threads ----------------

def chat_create_thread(owner: str, title: str) -> int:
    now = time.time()
    cur = _write("INSERT INTO chat_threads(owner,title,created_ts,updated_ts) "
                 "VALUES(?,?,?,?)", (owner, title[:120], now, now))
    return int(cur.lastrowid)


def chat_touch_thread(thread_id: int) -> None:
    _write("UPDATE chat_threads SET updated_ts=? WHERE id=?",
           (time.time(), thread_id))


def chat_add_message(thread_id: int, role: str, text: str,
                     meta: dict | None = None) -> None:
    _write("INSERT INTO chat_messages(thread_id,role,text,meta,ts) VALUES(?,?,?,?,?)",
           (thread_id, role, text, json.dumps(meta or {}), time.time()))


def chat_threads(owner: str, limit: int = 50) -> list[dict]:
    init_db()
    with _lock:
        c = _conn()
        try:
            rows = c.execute(
                "SELECT t.id,t.title,t.created_ts,t.updated_ts,"
                " (SELECT COUNT(*) FROM chat_messages m WHERE m.thread_id=t.id) AS n "
                "FROM chat_threads t WHERE t.owner=? ORDER BY t.updated_ts DESC LIMIT ?",
                (owner, limit)).fetchall()
        finally:
            c.close()
    return [dict(id=r[0], title=r[1], created_ts=r[2], updated_ts=r[3], n_messages=r[4])
            for r in rows]


def chat_thread_messages(thread_id: int, owner: str) -> list[dict] | None:
    """Messages of a thread the owner may read; None if not theirs/missing."""
    init_db()
    with _lock:
        c = _conn()
        try:
            t = c.execute("SELECT owner FROM chat_threads WHERE id=?",
                          (thread_id,)).fetchone()
            if not t or t[0] != owner:
                return None
            rows = c.execute(
                "SELECT role,text,meta,ts FROM chat_messages WHERE thread_id=? "
                "ORDER BY ts,id", (thread_id,)).fetchall()
        finally:
            c.close()
    return [dict(role=r[0], text=r[1], meta=json.loads(r[2] or "{}"), ts=r[3])
            for r in rows]


def chat_get_meta(thread_id: int) -> dict:
    init_db()
    with _lock:
        c = _conn()
        try:
            r = c.execute("SELECT meta FROM chat_threads WHERE id=?",
                          (thread_id,)).fetchone()
        finally:
            c.close()
    return json.loads(r[0]) if r and r[0] else {}


def chat_set_meta(thread_id: int, meta: dict) -> None:
    _write("UPDATE chat_threads SET meta=? WHERE id=?",
           (json.dumps(meta), thread_id))


def chat_delete_thread(thread_id: int, owner: str) -> bool:
    init_db()
    with _lock:
        c = _conn()
        try:
            t = c.execute("SELECT owner FROM chat_threads WHERE id=?",
                          (thread_id,)).fetchone()
            if not t or t[0] != owner:
                return False
            c.execute("DELETE FROM chat_messages WHERE thread_id=?", (thread_id,))
            c.execute("DELETE FROM chat_threads WHERE id=?", (thread_id,))
            c.commit()
            return True
        finally:
            c.close()


def inc_metric(name: str, labels: dict | None = None, value: float = 1.0) -> None:
    lab = json.dumps(labels or {}, sort_keys=True)
    _write("INSERT INTO metrics(name,labels,value,ts) VALUES(?,?,?,?) "
           "ON CONFLICT(name,labels) DO UPDATE SET value=value+?, ts=?",
           (name, lab, value, time.time(), value, time.time()))


def recent_audit(user_id: str | None = None, limit: int = 50) -> list[dict]:
    init_db()
    q = "SELECT ts,user_id,endpoint,model_version,payload FROM audit_log"
    args: tuple = ()
    if user_id:
        q += " WHERE user_id=?"; args = (user_id,)
    q += " ORDER BY ts DESC LIMIT ?"; args += (limit,)
    with _lock:
        c = _conn()
        try:
            rows = c.execute(q, args).fetchall()
        finally:
            c.close()
    return [dict(ts=r[0], user_id=r[1], endpoint=r[2], model_version=r[3],
                 **json.loads(r[4])) for r in rows]


def user_actions(user_id: str) -> list[dict]:
    """Latest product action per item for a user (applied/saved/dismissed)."""
    init_db()
    with _lock:
        c = _conn()
        try:
            rows = c.execute(
                "SELECT item_id, label, MAX(ts) ts FROM feedback "
                "WHERE user_id=? AND label IN ('applied','saved','dismissed') "
                "GROUP BY item_id, label ORDER BY ts DESC", (user_id,)).fetchall()
        finally:
            c.close()
    return [dict(item_id=r[0], action=r[1], ts=r[2]) for r in rows]


def feedback_stats() -> dict:
    init_db()
    with _lock:
        c = _conn()
        try:
            rows = c.execute(
                "SELECT label, COUNT(*) FROM feedback GROUP BY label").fetchall()
            recent = c.execute(
                "SELECT user_id,item_id,label,ts FROM feedback "
                "ORDER BY ts DESC LIMIT 20").fetchall()
        finally:
            c.close()
    return {"counts": {r[0]: int(r[1]) for r in rows},
            "recent": [dict(user_id=r[0], item_id=r[1], label=r[2], ts=r[3])
                       for r in recent]}


def export_feedback_csv(path: Path) -> int:
    """Export feedback as interaction-like rows for retraining ingestion."""
    init_db()
    with _lock:
        c = _conn()
        try:
            rows = c.execute(
                "SELECT ts,user_id,item_id,label,context FROM feedback").fetchall()
        finally:
            c.close()
    import csv
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["timestamp", "collaborateur_id", "item_id", "event_type",
                    "propensity", "context"])
        for ts, uid, iid, label, ctx in rows:
            ev = {"relevant": "feedback_relevant", "not_relevant": "feedback_negative",
                  "clicked": "click", "applied": "application"}.get(label, "feedback")
            w.writerow([int(ts), uid, iid, ev, 1.0, ctx])
    return len(rows)


def metrics_text() -> str:
    """Prometheus text exposition of counters."""
    init_db()
    with _lock:
        c = _conn()
        try:
            vals = {(n, l): v for n, l, v in
                    c.execute("SELECT name,labels,value FROM metrics")}
        finally:
            c.close()
    out: list[str] = []
    typed: set[str] = set()
    served = lat_sum = lat_count = 0.0

    def emit(name: str, labels: dict, value: float) -> None:
        if name not in typed:
            out.append(f"# TYPE {name} counter"); typed.add(name)
        lab_str = "".join(f'{k}="{v}",' for k, v in labels.items()).rstrip(",")
        suffix = f"{{{lab_str}}}" if lab_str else ""
        out.append(f"{name}{suffix} {value}")

    for (name, labels), value in sorted(vals.items()):
        lab = json.loads(labels)
        if name == "recommend_latency_ms_sum":
            lat_sum += value
        elif name == "recommend_latency_ms_count":
            lat_count += value
        else:
            emit(name, lab, value)
            if name == "recommend_served_total":
                served += value
    if lat_count:
        out += ["# TYPE recommend_latency_ms summary",
                f"recommend_latency_ms_sum {lat_sum}",
                f"recommend_latency_ms_count {lat_count}"]
    return "\n".join(out) + "\n"


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "export":
        from src.common import experiments_path, load_config
        out = experiments_path(load_config(), "feedback_export.csv")
        n = export_feedback_csv(out)
        print(f"exported {n} feedback rows -> {out}")
        print("Merge into the generator's interaction stream before retraining.")
    else:
        print("usage: python -m src.api.opsdb export")
