"""SQLite persistence layer for OpsCrew AI."""

from __future__ import annotations

import json
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

from opscrew.config import get_settings
from opscrew.llm import extract_text_content

SAMPLE_EMAILS: list[dict[str, str]] = [
    {
        "email_id": "EM-101",
        "sender": "pagerduty-alerts@acmecorp.io",
        "subject": "[P1] Checkout API latency spike > 2.4s in us-east-1",
        "received_at": "2026-12-25T08:12:00Z",
        "body": (
            "Alert triggered at 08:10 UTC. p95 latency on checkout-service exceeded 2400ms "
            "(baseline 180ms). Error rate rose to 3.8% on Redis connection pool exhaustion. "
            "On-call engineer requested immediate triage and mitigation plan."
        ),
        "folder": "inbox",
    },
    {
        "email_id": "EM-102",
        "sender": "billing@cloudvector.ai",
        "subject": "Invoice #INV-8841 due in 5 days ($4,250.00)",
        "received_at": "2026-12-25T07:45:00Z",
        "body": (
            "Your monthly Enterprise Vector Search subscription invoice #INV-8841 for "
            "$4,250.00 is due on December 30, 2026. Please confirm PO approval with Finance."
        ),
        "folder": "inbox",
    },
    {
        "email_id": "EM-103",
        "sender": "security@acmecorp.io",
        "subject": "Action Required: Rotate staging OAuth client secret before Jan 5",
        "received_at": "2026-12-24T19:30:00Z",
        "body": (
            "Quarterly credential hygiene scan flagged staging OAuth app 'opscrew-staging' "
            "with a secret older than 90 days. Please schedule rotation before Jan 5, 2027."
        ),
        "folder": "inbox",
    },
    {
        "email_id": "EM-104",
        "sender": "maya.patel@acmecorp.io",
        "subject": "Q1 Customer Onboarding Automation Proposal",
        "received_at": "2026-12-24T16:05:00Z",
        "body": (
            "Hi Ops team, Product wants to automate enterprise onboarding checklists in Q1. "
            "Could you research integration options and draft a phased rollout plan for next week's sync?"
        ),
        "folder": "inbox",
    },
    {
        "email_id": "EM-105",
        "sender": "digest@saasweekly.news",
        "subject": "SaaS Weekly #412: 10 AI Trends for 2027",
        "received_at": "2026-12-24T12:00:00Z",
        "body": (
            "Top stories this week: multi-agent orchestration benchmarks, serverless pricing updates, "
            "and our annual sponsor showcase. Unsubscribe anytime."
        ),
        "folder": "inbox",
    },
]


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class OpsCrewStore:
    """Thread-safe SQLite store for tasks, agent activity, conversations, and sample emails."""

    def __init__(self, db_path: str | None = None) -> None:
        self.db_path = db_path or get_settings().db_path
        Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self.init_db()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.db_path, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    def init_db(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS conversations (
                    thread_id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS tasks (
                    task_id TEXT PRIMARY KEY,
                    thread_id TEXT NOT NULL,
                    user_query TEXT NOT NULL,
                    status TEXT NOT NULL,
                    selected_provider TEXT NOT NULL,
                    selected_model TEXT NOT NULL,
                    active_provider TEXT,
                    active_model TEXT,
                    fallback_used INTEGER NOT NULL DEFAULT 0,
                    iteration INTEGER NOT NULL DEFAULT 0,
                    max_iterations INTEGER NOT NULL DEFAULT 8,
                    progress INTEGER NOT NULL DEFAULT 0,
                    current_agent TEXT,
                    routing_history TEXT NOT NULL DEFAULT '[]',
                    agent_outputs TEXT NOT NULL DEFAULT '{}',
                    final_response TEXT,
                    error TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    FOREIGN KEY (thread_id) REFERENCES conversations(thread_id)
                );

                CREATE TABLE IF NOT EXISTS agent_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    task_id TEXT NOT NULL,
                    agent_name TEXT NOT NULL,
                    event_type TEXT NOT NULL,
                    summary TEXT NOT NULL,
                    payload TEXT NOT NULL DEFAULT '{}',
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (task_id) REFERENCES tasks(task_id)
                );

                CREATE TABLE IF NOT EXISTS sample_emails (
                    email_id TEXT PRIMARY KEY,
                    sender TEXT NOT NULL,
                    subject TEXT NOT NULL,
                    received_at TEXT NOT NULL,
                    body TEXT NOT NULL,
                    folder TEXT NOT NULL DEFAULT 'inbox'
                );
                """
            )
            for email in SAMPLE_EMAILS:
                conn.execute(
                    """
                    INSERT OR IGNORE INTO sample_emails
                    (email_id, sender, subject, received_at, body, folder)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (
                        email["email_id"],
                        email["sender"],
                        email["subject"],
                        email["received_at"],
                        email["body"],
                        email["folder"],
                    ),
                )

    def ensure_conversation(self, thread_id: str | None, title: str) -> str:
        tid = thread_id or f"thread-{uuid.uuid4().hex[:12]}"
        now = _utc_now()
        short_title = title.strip()[:80] or "New OpsCrew Session"
        with self._connect() as conn:
            existing = conn.execute(
                "SELECT thread_id FROM conversations WHERE thread_id = ?", (tid,)
            ).fetchone()
            if existing:
                conn.execute(
                    "UPDATE conversations SET updated_at = ? WHERE thread_id = ?",
                    (now, tid),
                )
            else:
                conn.execute(
                    """
                    INSERT INTO conversations (thread_id, title, created_at, updated_at)
                    VALUES (?, ?, ?, ?)
                    """,
                    (tid, short_title, now, now),
                )
        return tid

    def create_task(
        self,
        thread_id: str,
        user_query: str,
        selected_provider: str,
        selected_model: str,
        max_iterations: int = 8,
    ) -> dict[str, Any]:
        task_id = f"task-{uuid.uuid4().hex[:12]}"
        now = _utc_now()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO tasks (
                    task_id, thread_id, user_query, status,
                    selected_provider, selected_model, max_iterations,
                    progress, created_at, updated_at
                ) VALUES (?, ?, ?, 'queued', ?, ?, ?, 0, ?, ?)
                """,
                (
                    task_id,
                    thread_id,
                    user_query,
                    selected_provider,
                    selected_model,
                    max_iterations,
                    now,
                    now,
                ),
            )
        return self.get_task(task_id)  # type: ignore[return-value]

    def update_task(self, task_id: str, **fields: Any) -> None:
        if not fields:
            return
        serialized: dict[str, Any] = {}
        for k, v in fields.items():
            if k in ("routing_history", "agent_outputs") and not isinstance(v, str):
                serialized[k] = json.dumps(v)
            elif k == "fallback_used":
                serialized[k] = int(bool(v))
            elif k == "final_response" and v is not None:
                serialized[k] = extract_text_content(v)
            else:
                serialized[k] = v
        serialized["updated_at"] = _utc_now()

        assignments = ", ".join(f"{col} = ?" for col in serialized)
        values = [*serialized.values(), task_id]
        with self._connect() as conn:
            conn.execute(f"UPDATE tasks SET {assignments} WHERE task_id = ?", values)

    def add_event(
        self,
        task_id: str,
        agent_name: str,
        event_type: str,
        summary: str,
        payload: dict[str, Any] | None = None,
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO agent_events (task_id, agent_name, event_type, summary, payload, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    task_id,
                    agent_name,
                    event_type,
                    summary,
                    json.dumps(payload or {}),
                    _utc_now(),
                ),
            )

    def get_task(self, task_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM tasks WHERE task_id = ?", (task_id,)
            ).fetchone()
        if not row:
            return None
        return self._deserialize_task(row)

    def get_task_events(self, task_id: str) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM agent_events WHERE task_id = ? ORDER BY id ASC",
                (task_id,),
            ).fetchall()
        return [
            {
                "id": r["id"],
                "task_id": r["task_id"],
                "agent_name": r["agent_name"],
                "event_type": r["event_type"],
                "summary": r["summary"],
                "payload": json.loads(r["payload"] or "{}"),
                "created_at": r["created_at"],
            }
            for r in rows
        ]

    def list_conversations(self, limit: int = 30) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT c.*, COUNT(t.task_id) AS task_count
                FROM conversations c
                LEFT JOIN tasks t ON c.thread_id = t.thread_id
                GROUP BY c.thread_id
                ORDER BY c.updated_at DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [dict(r) for r in rows]

    def get_conversation_detail(self, thread_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            conv = conn.execute(
                "SELECT * FROM conversations WHERE thread_id = ?", (thread_id,)
            ).fetchone()
            if not conv:
                return None
            task_rows = conn.execute(
                "SELECT * FROM tasks WHERE thread_id = ? ORDER BY created_at ASC",
                (thread_id,),
            ).fetchall()
        return {
            **dict(conv),
            "tasks": [self._deserialize_task(r) for r in task_rows],
        }

    def list_sample_emails(self, query: str | None = None) -> list[dict[str, Any]]:
        with self._connect() as conn:
            if query:
                like = f"%{query.strip()}%"
                rows = conn.execute(
                    """
                    SELECT * FROM sample_emails
                    WHERE subject LIKE ? OR sender LIKE ? OR body LIKE ?
                    ORDER BY received_at DESC
                    """,
                    (like, like, like),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM sample_emails ORDER BY received_at DESC"
                ).fetchall()
        return [dict(r) for r in rows]

    def get_sample_email(self, email_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM sample_emails WHERE email_id = ?", (email_id,)
            ).fetchone()
        return dict(row) if row else None

    def check_health(self) -> bool:
        with self._connect() as conn:
            conn.execute("SELECT 1").fetchone()
        return True

    @staticmethod
    def _deserialize_task(row: sqlite3.Row) -> dict[str, Any]:
        d = dict(row)
        d["fallback_used"] = bool(d.get("fallback_used", 0))
        d["routing_history"] = json.loads(d.get("routing_history") or "[]")
        d["agent_outputs"] = json.loads(d.get("agent_outputs") or "{}")
        if d.get("final_response") is not None:
            d["final_response"] = extract_text_content(d["final_response"])
        return d
