"""SQLite persistence: bindings, channel history, approvals, plugin key-value store, audit log.

One aiosqlite connection in WAL mode. Every write commits immediately so a crash
never leaves half-recorded state. The whole database is a single portable file.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import aiosqlite

from core.models import Approval, ApprovalStatus, Message, ToolCall, ToolResult

SCHEMA_VERSION = 1
AUDIT_MAX_CHARS = 2048

SCHEMA = """
CREATE TABLE IF NOT EXISTS bindings (
    channel_id TEXT PRIMARY KEY,
    plugin_id  TEXT NOT NULL,
    bound_at   TEXT NOT NULL
);

-- History is kept per (channel, plugin), so rebinding a channel starts a separate conversation.
CREATE TABLE IF NOT EXISTS messages (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    channel_id   TEXT NOT NULL,
    plugin_id    TEXT NOT NULL,
    role         TEXT NOT NULL CHECK (role IN ('user', 'assistant', 'tool_call', 'tool_result')),
    tool_call_id TEXT,
    content      TEXT NOT NULL,
    created_at   TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_messages_conversation ON messages (channel_id, plugin_id, id);
CREATE INDEX IF NOT EXISTS idx_messages_tool_call ON messages (channel_id, plugin_id, tool_call_id);

CREATE TABLE IF NOT EXISTS pending_approvals (
    id         TEXT PRIMARY KEY,
    channel_id TEXT NOT NULL,
    plugin_id  TEXT NOT NULL,
    call_id    TEXT NOT NULL,
    tool_name  TEXT NOT NULL,
    args       TEXT NOT NULL,
    status     TEXT NOT NULL,
    message_id TEXT,
    created_at TEXT NOT NULL,
    expires_at TEXT NOT NULL,
    decided_at TEXT
);
CREATE INDEX IF NOT EXISTS idx_approvals_channel ON pending_approvals (channel_id, status);

CREATE TABLE IF NOT EXISTS plugin_kv (
    plugin_id  TEXT NOT NULL,
    key        TEXT NOT NULL,
    value      TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    PRIMARY KEY (plugin_id, key)
);

CREATE TABLE IF NOT EXISTS audit_log (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    ts         TEXT NOT NULL,
    channel_id TEXT,
    event      TEXT NOT NULL,
    data       TEXT NOT NULL
);

-- Reserved for core/scheduler.py, which is not implemented yet.
CREATE TABLE IF NOT EXISTS scheduled_jobs (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    channel_id  TEXT NOT NULL,
    spec        TEXT NOT NULL,
    prompt      TEXT NOT NULL,
    next_run_at TEXT,
    enabled     INTEGER NOT NULL DEFAULT 1
);
"""


def utcnow() -> datetime:
    return datetime.now(UTC)


class Database:
    def __init__(self, conn: aiosqlite.Connection) -> None:
        self._conn = conn

    @classmethod
    async def open(cls, path: Path) -> Database:
        path.parent.mkdir(parents=True, exist_ok=True)
        conn = await aiosqlite.connect(path)
        conn.row_factory = aiosqlite.Row
        await conn.execute("PRAGMA journal_mode=WAL")
        await conn.execute("PRAGMA synchronous=NORMAL")
        await conn.execute("PRAGMA busy_timeout=5000")
        await conn.executescript(SCHEMA)
        await _check_schema_version(conn)
        await conn.commit()
        return cls(conn)

    async def close(self) -> None:
        await self._conn.close()

    async def _write(self, sql: str, params: tuple[Any, ...]) -> int:
        cursor = await self._conn.execute(sql, params)
        await self._conn.commit()
        return cursor.rowcount

    # --- bindings ---------------------------------------------------------

    async def set_binding(self, channel_id: str, plugin_id: str) -> None:
        await self._write(
            "INSERT INTO bindings (channel_id, plugin_id, bound_at) VALUES (?, ?, ?) "
            "ON CONFLICT (channel_id) DO UPDATE SET plugin_id = excluded.plugin_id, bound_at = excluded.bound_at",
            (channel_id, plugin_id, utcnow().isoformat()),
        )

    async def remove_binding(self, channel_id: str) -> bool:
        return await self._write("DELETE FROM bindings WHERE channel_id = ?", (channel_id,)) == 1

    async def get_binding(self, channel_id: str) -> str | None:
        async with self._conn.execute("SELECT plugin_id FROM bindings WHERE channel_id = ?", (channel_id,)) as cur:
            row = await cur.fetchone()
        return None if row is None else str(row["plugin_id"])

    # --- messages ---------------------------------------------------------

    async def append_message(self, channel_id: str, plugin_id: str, message: Message) -> None:
        call_id = _tool_call_id(message)
        await self._write(
            "INSERT INTO messages (channel_id, plugin_id, role, tool_call_id, content, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (channel_id, plugin_id, message.role, call_id, json.dumps(_encode_message(message)), utcnow().isoformat()),
        )

    async def recent_messages(self, channel_id: str, plugin_id: str, limit: int) -> list[Message]:
        """About the last `limit` messages, oldest first, starting on a user message.

        The window reaches back to the newest user message even if that exceeds `limit`,
        so a long tool loop never drops the request it is answering. It is then trimmed to
        start on a user message, because providers reject a history that opens with an
        orphaned tool call or result.
        """
        async with self._conn.execute(
            "SELECT MIN(window_start) AS start_id FROM ("
            "  SELECT MIN(id) AS window_start FROM ("
            "    SELECT id FROM messages WHERE channel_id = ? AND plugin_id = ? ORDER BY id DESC LIMIT ?)"
            "  UNION ALL"
            "  SELECT MAX(id) FROM messages WHERE channel_id = ? AND plugin_id = ? AND role = 'user')",
            (channel_id, plugin_id, limit, channel_id, plugin_id),
        ) as cur:
            row = await cur.fetchone()
        if row is None or row["start_id"] is None:
            return []
        async with self._conn.execute(
            "SELECT role, content FROM messages WHERE channel_id = ? AND plugin_id = ? AND id >= ? ORDER BY id",
            (channel_id, plugin_id, row["start_id"]),
        ) as cur:
            rows = await cur.fetchall()
        messages = [_decode_message(row["role"], row["content"]) for row in rows]
        first_user = next((i for i, m in enumerate(messages) if m.role == "user"), len(messages))
        return messages[first_user:]

    async def unanswered_tool_calls(self, channel_id: str, plugin_id: str) -> list[ToolCall]:
        async with self._conn.execute(
            "SELECT role, content FROM messages AS call "
            "WHERE call.channel_id = ? AND call.plugin_id = ? AND call.role = 'tool_call' AND NOT EXISTS ("
            "  SELECT 1 FROM messages AS result WHERE result.channel_id = call.channel_id "
            "  AND result.plugin_id = call.plugin_id "
            "  AND result.role = 'tool_result' AND result.tool_call_id = call.tool_call_id"
            ") ORDER BY call.id",
            (channel_id, plugin_id),
        ) as cur:
            rows = await cur.fetchall()
        calls = [_decode_message(row["role"], row["content"]).tool_call for row in rows]
        return [call for call in calls if call is not None]

    # --- approvals --------------------------------------------------------

    async def insert_approval(self, approval: Approval) -> None:
        await self._write(
            "INSERT INTO pending_approvals "
            "(id, channel_id, plugin_id, call_id, tool_name, args, status, message_id, created_at, expires_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                approval.id,
                approval.channel_id,
                approval.plugin_id,
                approval.call_id,
                approval.tool_name,
                json.dumps(approval.args),
                approval.status,
                approval.message_id,
                utcnow().isoformat(),
                approval.expires_at.isoformat(),
            ),
        )

    async def set_approval_message_id(self, approval_id: str, message_id: str) -> None:
        await self._write("UPDATE pending_approvals SET message_id = ? WHERE id = ?", (message_id, approval_id))

    async def get_approval(self, approval_id: str) -> Approval | None:
        async with self._conn.execute("SELECT * FROM pending_approvals WHERE id = ?", (approval_id,)) as cur:
            row = await cur.fetchone()
        return None if row is None else _row_to_approval(row)

    async def pending_approvals(self, channel_id: str) -> list[Approval]:
        async with self._conn.execute(
            "SELECT * FROM pending_approvals WHERE channel_id = ? AND status = 'pending' ORDER BY created_at",
            (channel_id,),
        ) as cur:
            rows = await cur.fetchall()
        return [_row_to_approval(row) for row in rows]

    async def decide_approval(self, approval_id: str, status: ApprovalStatus) -> bool:
        """Move a pending approval to `status`. Returns False if it was already decided."""
        changed = await self._write(
            "UPDATE pending_approvals SET status = ?, decided_at = ? WHERE id = ? AND status = 'pending'",
            (status, utcnow().isoformat(), approval_id),
        )
        return changed == 1

    # --- plugin key-value store ------------------------------------------

    async def kv_get(self, plugin_id: str, key: str) -> Any | None:
        async with self._conn.execute(
            "SELECT value FROM plugin_kv WHERE plugin_id = ? AND key = ?", (plugin_id, key)
        ) as cur:
            row = await cur.fetchone()
        return None if row is None else json.loads(row["value"])

    async def kv_set(self, plugin_id: str, key: str, value: Any) -> None:
        await self._write(
            "INSERT INTO plugin_kv (plugin_id, key, value, updated_at) VALUES (?, ?, ?, ?) "
            "ON CONFLICT (plugin_id, key) DO UPDATE SET value = excluded.value, updated_at = excluded.updated_at",
            (plugin_id, key, json.dumps(value), utcnow().isoformat()),
        )

    # --- audit ------------------------------------------------------------

    async def audit(self, event: str, channel_id: str | None, data: dict[str, Any]) -> None:
        """Append an audit row. Serialized data over AUDIT_MAX_CHARS is cut and is then no longer valid JSON."""
        text = json.dumps(data, default=str)
        if len(text) > AUDIT_MAX_CHARS:
            text = text[:AUDIT_MAX_CHARS] + "...[truncated]"
        await self._write(
            "INSERT INTO audit_log (ts, channel_id, event, data) VALUES (?, ?, ?, ?)",
            (utcnow().isoformat(), channel_id, event, text),
        )


async def _check_schema_version(conn: aiosqlite.Connection) -> None:
    async with conn.execute("PRAGMA user_version") as cur:
        row = await cur.fetchone()
    version = 0 if row is None else int(row[0])
    if version == 0:
        await conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
    elif version != SCHEMA_VERSION:
        raise RuntimeError(f"Database schema version {version} is not supported (expected {SCHEMA_VERSION})")


def _tool_call_id(message: Message) -> str | None:
    if message.tool_call is not None:
        return message.tool_call.id
    if message.tool_result is not None:
        return message.tool_result.call_id
    return None


def _encode_message(message: Message) -> dict[str, Any]:
    if message.tool_call is not None:
        call = message.tool_call
        return {"id": call.id, "name": call.name, "args": call.args, "provider_data": call.provider_data}
    if message.tool_result is not None:
        result = message.tool_result
        return {"call_id": result.call_id, "name": result.name, "output": result.output}
    return {"text": message.text or ""}


def _decode_message(role: str, content: str) -> Message:
    data = json.loads(content)
    if role == "tool_call":
        return Message("tool_call", tool_call=ToolCall(data["id"], data["name"], data["args"], data["provider_data"]))
    if role == "tool_result":
        return Message("tool_result", tool_result=ToolResult(data["call_id"], data["name"], data["output"]))
    if role == "user":
        return Message("user", text=data["text"])
    if role == "assistant":
        return Message("assistant", text=data["text"])
    raise ValueError(f"Unknown message role {role!r}")


def _row_to_approval(row: aiosqlite.Row) -> Approval:
    return Approval(
        id=row["id"],
        channel_id=row["channel_id"],
        plugin_id=row["plugin_id"],
        call_id=row["call_id"],
        tool_name=row["tool_name"],
        args=json.loads(row["args"]),
        status=row["status"],
        expires_at=datetime.fromisoformat(row["expires_at"]),
        message_id=row["message_id"],
    )
