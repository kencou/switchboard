from __future__ import annotations

import asyncio
from pathlib import Path

from core.db import Database
from core.models import Message, ToolCall, ToolResult


def test_history_window_reaches_back_to_latest_user_message(tmp_path: Path) -> None:
    async def main() -> None:
        db = await Database.open(tmp_path / "agent.db")
        try:
            await db.append_message("c", "p", Message("user", text="old"))
            await db.append_message("c", "p", Message("assistant", text="old reply"))
            await db.append_message("c", "p", Message("user", text="go"))
            for i in range(5):
                call = ToolCall(f"id{i}", "t", {})
                await db.append_message("c", "p", Message("tool_call", tool_call=call))
                await db.append_message("c", "p", Message("tool_result", tool_result=ToolResult(call.id, "t", {})))

            window = await db.recent_messages("c", "p", limit=3)

            assert window[0] == Message("user", text="go")
            assert len(window) == 11
        finally:
            await db.close()

    asyncio.run(main())


def test_history_window_does_not_start_with_orphaned_tool_result(tmp_path: Path) -> None:
    async def main() -> None:
        db = await Database.open(tmp_path / "agent.db")
        try:
            call = ToolCall("id", "t", {})
            await db.append_message("c", "p", Message("user", text="a"))
            await db.append_message("c", "p", Message("tool_call", tool_call=call))
            await db.append_message("c", "p", Message("tool_result", tool_result=ToolResult("id", "t", {})))
            await db.append_message("c", "p", Message("assistant", text="done"))
            await db.append_message("c", "p", Message("user", text="b"))

            window = await db.recent_messages("c", "p", limit=3)

            assert [m.role for m in window] == ["user"]
        finally:
            await db.close()

    asyncio.run(main())
