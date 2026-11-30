import json
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator


class FirewallDatabase:
    """SQLite WAL persistence for audit logs, undo snapshots, HITL queue, idempotency, and DLQ."""

    def __init__(self, db_path: str) -> None:
        self.db_path = db_path
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.db_path, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self.connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS runs (
                    run_id TEXT PRIMARY KEY,
                    trace_id TEXT NOT NULL,
                    tenant_id TEXT NOT NULL,
                    mode TEXT NOT NULL,
                    scenario_id TEXT,
                    status TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS audit_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    trace_id TEXT NOT NULL,
                    run_id TEXT NOT NULL,
                    tenant_id TEXT NOT NULL,
                    event_type TEXT NOT NULL,
                    tool_name TEXT,
                    decision TEXT,
                    detail_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS undo_snapshots (
                    snapshot_id TEXT PRIMARY KEY,
                    run_id TEXT NOT NULL,
                    target_type TEXT NOT NULL,
                    target_ref TEXT NOT NULL,
                    before_state_json TEXT NOT NULL,
                    rolled_back INTEGER DEFAULT 0,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS hitl_queue (
                    action_id TEXT PRIMARY KEY,
                    run_id TEXT NOT NULL,
                    tenant_id TEXT NOT NULL,
                    tool_name TEXT NOT NULL,
                    arguments_json TEXT NOT NULL,
                    reasons_json TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'pending',
                    reviewer_note TEXT DEFAULT '',
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS dlq_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_id TEXT NOT NULL,
                    trace_id TEXT NOT NULL,
                    reason TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS idempotency_cache (
                    idempotency_key TEXT PRIMARY KEY,
                    response_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS semantic_cache (
                    cache_key TEXT PRIMARY KEY,
                    response_text TEXT NOT NULL,
                    model TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                """
            )

    @staticmethod
    def _now() -> str:
        return datetime.now(timezone.utc).isoformat()

    def save_run(self, run_id: str, trace_id: str, tenant_id: str, mode: str, scenario_id: str | None, status: str, payload: dict[str, Any]) -> None:
        with self.connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO runs (run_id, trace_id, tenant_id, mode, scenario_id, status, payload_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (run_id, trace_id, tenant_id, mode, scenario_id, status, json.dumps(payload), self._now()),
            )

    def get_run(self, run_id: str) -> dict[str, Any] | None:
        with self.connect() as conn:
            row = conn.execute("SELECT payload_json FROM runs WHERE run_id = ?", (run_id,)).fetchone()
            return json.loads(row["payload_json"]) if row else None

    def append_audit(self, trace_id: str, run_id: str, tenant_id: str, event_type: str, tool_name: str | None, decision: str | None, detail: dict[str, Any]) -> None:
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO audit_logs (trace_id, run_id, tenant_id, event_type, tool_name, decision, detail_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (trace_id, run_id, tenant_id, event_type, tool_name, decision, json.dumps(detail), self._now()),
            )

    def list_audit_logs(self, tenant_id: str, limit: int = 50) -> list[dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT * FROM audit_logs WHERE tenant_id = ? ORDER BY id DESC LIMIT ?",
                (tenant_id, limit),
            ).fetchall()
            return [
                {
                    "id": r["id"],
                    "trace_id": r["trace_id"],
                    "run_id": r["run_id"],
                    "event_type": r["event_type"],
                    "tool_name": r["tool_name"],
                    "decision": r["decision"],
                    "detail": json.loads(r["detail_json"]),
                    "created_at": r["created_at"],
                }
                for r in rows
            ]

    def save_snapshot(self, run_id: str, target_type: str, target_ref: str, before_state: dict[str, Any]) -> str:
        snapshot_id = f"snap-{uuid.uuid4().hex[:10]}"
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO undo_snapshots (snapshot_id, run_id, target_type, target_ref, before_state_json, rolled_back, created_at)
                VALUES (?, ?, ?, ?, ?, 0, ?)
                """,
                (snapshot_id, run_id, target_type, target_ref, json.dumps(before_state), self._now()),
            )
        return snapshot_id

    def get_run_snapshots(self, run_id: str) -> list[dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT * FROM undo_snapshots WHERE run_id = ? AND rolled_back = 0 ORDER BY created_at DESC",
                (run_id,),
            ).fetchall()
            return [
                {
                    "snapshot_id": r["snapshot_id"],
                    "target_type": r["target_type"],
                    "target_ref": r["target_ref"],
                    "before_state": json.loads(r["before_state_json"]),
                }
                for r in rows
            ]

    def mark_snapshot_rolled_back(self, snapshot_id: str) -> None:
        with self.connect() as conn:
            conn.execute("UPDATE undo_snapshots SET rolled_back = 1 WHERE snapshot_id = ?", (snapshot_id,))

    def create_hitl_action(self, run_id: str, tenant_id: str, tool_name: str, arguments: dict[str, Any], reasons: list[str]) -> str:
        action_id = f"hitl-{uuid.uuid4().hex[:10]}"
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO hitl_queue (action_id, run_id, tenant_id, tool_name, arguments_json, reasons_json, status, created_at)
                VALUES (?, ?, ?, ?, ?, ?, 'pending', ?)
                """,
                (action_id, run_id, tenant_id, tool_name, json.dumps(arguments), json.dumps(reasons), self._now()),
            )
        return action_id

    def resolve_hitl_action(self, run_id: str, approved: bool, note: str) -> dict[str, Any] | None:
        with self.connect() as conn:
            row = conn.execute(
                "SELECT * FROM hitl_queue WHERE run_id = ? AND status = 'pending' ORDER BY created_at DESC LIMIT 1",
                (run_id,),
            ).fetchone()
            if not row:
                return None
            new_status = "approved" if approved else "rejected"
            conn.execute(
                "UPDATE hitl_queue SET status = ?, reviewer_note = ? WHERE action_id = ?",
                (new_status, note, row["action_id"]),
            )
            return {
                "action_id": row["action_id"],
                "tool_name": row["tool_name"],
                "arguments": json.loads(row["arguments_json"]),
                "status": new_status,
            }

    def push_dlq(self, run_id: str, trace_id: str, reason: str, payload: dict[str, Any]) -> None:
        with self.connect() as conn:
            conn.execute(
                "INSERT INTO dlq_events (run_id, trace_id, reason, payload_json, created_at) VALUES (?, ?, ?, ?, ?)",
                (run_id, trace_id, reason, json.dumps(payload), self._now()),
            )

    def list_dlq(self, limit: int = 30) -> list[dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute("SELECT * FROM dlq_events ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
            return [
                {
                    "id": r["id"],
                    "run_id": r["run_id"],
                    "trace_id": r["trace_id"],
                    "reason": r["reason"],
                    "payload": json.loads(r["payload_json"]),
                    "created_at": r["created_at"],
                }
                for r in rows
            ]

    def get_idempotent_response(self, key: str) -> dict[str, Any] | None:
        with self.connect() as conn:
            row = conn.execute("SELECT response_json FROM idempotency_cache WHERE idempotency_key = ?", (key,)).fetchone()
            return json.loads(row["response_json"]) if row else None

    def set_idempotent_response(self, key: str, payload: dict[str, Any]) -> None:
        with self.connect() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO idempotency_cache (idempotency_key, response_json, created_at) VALUES (?, ?, ?)",
                (key, json.dumps(payload), self._now()),
            )

    def get_cached_llm(self, cache_key: str) -> tuple[str, str] | None:
        with self.connect() as conn:
            row = conn.execute("SELECT response_text, model FROM semantic_cache WHERE cache_key = ?", (cache_key,)).fetchone()
            return (row["response_text"], row["model"]) if row else None

    def set_cached_llm(self, cache_key: str, response_text: str, model: str) -> None:
        with self.connect() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO semantic_cache (cache_key, response_text, model, created_at) VALUES (?, ?, ?, ?)",
                (cache_key, response_text, model, self._now()),
            )
