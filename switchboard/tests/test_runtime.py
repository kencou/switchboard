from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from datetime import timedelta
from pathlib import Path
from typing import Any

from core.approvals import ApprovalGate
from core.db import Database
from core.llm import LLMReply
from core.models import ToolCall
from core.registry import Registry
from core.runtime import CANCELLED_BY_NEW_MESSAGE, CANCELLED_BY_REBIND, INTERRUPTED, REJECTION_OUTPUTS, Runtime
from tests.fakes import RecordingOutbound, ScriptedLLM, copy_template_plugin, load_registry

CHANNEL = "123"


def run_scenario(
    tmp_path: Path,
    replies: list[LLMReply],
    scenario: Callable[[Runtime, Database, ScriptedLLM], Awaitable[None]],
    ttl: timedelta = timedelta(hours=1),
    registry: Registry | None = None,
) -> None:
    async def main() -> None:
        db = await Database.open(tmp_path / "agent.db")
        llm = ScriptedLLM(list(replies))
        runtime = Runtime(
            db=db,
            registry=registry or load_registry(),
            llm=llm,
            approvals=ApprovalGate(db, ttl),
            model_aliases={"default": "test-model"},
        )
        assert await runtime.bind(CHANNEL, "template", RecordingOutbound())
        try:
            await scenario(runtime, db, llm)
        finally:
            await db.close()

    asyncio.run(main())


def call(name: str, call_id: str, args: dict[str, Any] | None = None) -> LLMReply:
    return LLMReply(text=None, tool_calls=[ToolCall(call_id, name, args or {})])


def test_read_only_tool_runs_and_turn_continues(tmp_path: Path) -> None:
    async def scenario(runtime: Runtime, db: Database, llm: ScriptedLLM) -> None:
        out = RecordingOutbound()
        await runtime.handle_message(CHANNEL, "what time is it?", out)

        assert out.texts == ["It is noon."]
        assert out.approvals == []
        roles = [m.role for m in llm.seen_histories[1]]
        assert roles == ["user", "tool_call", "tool_result"]
        result = llm.seen_histories[1][2].tool_result
        assert result is not None and "result" in result.output

    run_scenario(tmp_path, [call("get_time", "c1"), LLMReply(text="It is noon.")], scenario)


def test_side_effect_waits_for_approval_then_resumes(tmp_path: Path) -> None:
    async def scenario(runtime: Runtime, db: Database, llm: ScriptedLLM) -> None:
        out = RecordingOutbound()
        await runtime.handle_message(CHANNEL, "remember milk", out)

        assert len(out.approvals) == 1
        assert await db.kv_get("template", "notes") is None
        assert len(llm.seen_histories) == 1

        await runtime.resolve_approval(out.approvals[0].id, approved=True, out=out)

        assert await db.kv_get("template", "notes") == ["milk"]
        assert out.resolved[-1].status == "approved"
        assert out.texts == ["Saved."]

    run_scenario(tmp_path, [call("save_note", "c1", {"text": "milk"}), LLMReply(text="Saved.")], scenario)


def test_turn_resumes_only_after_every_approval_in_batch(tmp_path: Path) -> None:
    async def scenario(runtime: Runtime, db: Database, llm: ScriptedLLM) -> None:
        out = RecordingOutbound()
        await runtime.handle_message(CHANNEL, "remember milk and eggs", out)
        first, second = out.approvals

        await runtime.resolve_approval(first.id, approved=True, out=out)
        assert await db.kv_get("template", "notes") == ["milk"]
        assert len(llm.seen_histories) == 1

        await runtime.resolve_approval(second.id, approved=True, out=out)
        assert await db.kv_get("template", "notes") == ["milk", "eggs"]
        assert out.texts == ["Saved both."]

    batch = LLMReply(
        text=None,
        tool_calls=[ToolCall("c1", "save_note", {"text": "milk"}), ToolCall("c2", "save_note", {"text": "eggs"})],
    )
    run_scenario(tmp_path, [batch, LLMReply(text="Saved both.")], scenario)


def test_mixed_batch_runs_read_only_call_and_waits_for_side_effect(tmp_path: Path) -> None:
    async def scenario(runtime: Runtime, db: Database, llm: ScriptedLLM) -> None:
        out = RecordingOutbound()
        await runtime.handle_message(CHANNEL, "note the time", out)
        assert len(out.approvals) == 1
        assert len(llm.seen_histories) == 1

        await runtime.resolve_approval(out.approvals[0].id, approved=True, out=out)

        history = llm.seen_histories[1]
        assert [m.role for m in history] == ["user", "tool_call", "tool_call", "tool_result", "tool_result"]
        assert [m.tool_result.call_id for m in history[3:] if m.tool_result] == ["c1", "c2"]

    batch = LLMReply(
        text=None, tool_calls=[ToolCall("c1", "get_time", {}), ToolCall("c2", "save_note", {"text": "noon"})]
    )
    run_scenario(tmp_path, [batch, LLMReply(text="Noted.")], scenario)


def test_rejected_approval_reports_rejection_to_model(tmp_path: Path) -> None:
    async def scenario(runtime: Runtime, db: Database, llm: ScriptedLLM) -> None:
        out = RecordingOutbound()
        await runtime.handle_message(CHANNEL, "remember milk", out)
        await runtime.resolve_approval(out.approvals[0].id, approved=False, out=out)

        assert await db.kv_get("template", "notes") is None
        result = llm.seen_histories[1][-1].tool_result
        assert result is not None and result.output == {"error": REJECTION_OUTPUTS["rejected"]}

    run_scenario(tmp_path, [call("save_note", "c1", {"text": "milk"}), LLMReply(text="OK, not saved.")], scenario)


def test_second_click_does_not_run_tool_twice(tmp_path: Path) -> None:
    async def scenario(runtime: Runtime, db: Database, llm: ScriptedLLM) -> None:
        out = RecordingOutbound()
        await runtime.handle_message(CHANNEL, "remember milk", out)
        approval_id = out.approvals[0].id
        await runtime.resolve_approval(approval_id, approved=True, out=out)
        await runtime.resolve_approval(approval_id, approved=True, out=out)

        assert await db.kv_get("template", "notes") == ["milk"]
        assert len(llm.seen_histories) == 2

    run_scenario(tmp_path, [call("save_note", "c1", {"text": "milk"}), LLMReply(text="Saved.")], scenario)


def test_new_message_supersedes_pending_approval(tmp_path: Path) -> None:
    async def scenario(runtime: Runtime, db: Database, llm: ScriptedLLM) -> None:
        out = RecordingOutbound()
        await runtime.handle_message(CHANNEL, "remember milk", out)
        await runtime.handle_message(CHANNEL, "never mind", out)

        assert out.resolved[0].status == "superseded"
        assert [m.role for m in llm.seen_histories[1]] == ["user", "tool_call", "tool_result", "user"]
        result = llm.seen_histories[1][2].tool_result
        assert result is not None and result.output == {"error": CANCELLED_BY_NEW_MESSAGE}

        await runtime.resolve_approval(out.approvals[0].id, approved=True, out=out)
        assert await db.kv_get("template", "notes") is None

    run_scenario(tmp_path, [call("save_note", "c1", {"text": "milk"}), LLMReply(text="Okay.")], scenario)


def test_approved_call_without_result_is_reported_as_interrupted(tmp_path: Path) -> None:
    async def scenario(runtime: Runtime, db: Database, llm: ScriptedLLM) -> None:
        out = RecordingOutbound()
        await runtime.handle_message(CHANNEL, "remember milk", out)
        # The state a crash leaves behind: approved, but the tool never recorded a result.
        assert await db.decide_approval(out.approvals[0].id, "approved")

        await runtime.handle_message(CHANNEL, "did that work?", out)

        result = llm.seen_histories[1][2].tool_result
        assert result is not None and result.output == {"error": INTERRUPTED}

    run_scenario(tmp_path, [call("save_note", "c1", {"text": "milk"}), LLMReply(text="Not sure.")], scenario)


def test_rebind_cancels_pending_approval_and_keeps_each_plugin_history(tmp_path: Path) -> None:
    plugins_dir = tmp_path / "plugins"
    copy_template_plugin(plugins_dir, "template")
    copy_template_plugin(plugins_dir, "other")

    async def scenario(runtime: Runtime, db: Database, llm: ScriptedLLM) -> None:
        out = RecordingOutbound()
        await runtime.handle_message(CHANNEL, "remember milk", out)

        assert await runtime.bind(CHANNEL, "other", out)
        assert out.resolved[-1].status == "superseded"
        await runtime.resolve_approval(out.approvals[0].id, approved=True, out=out)
        assert await db.kv_get("template", "notes") is None

        await runtime.handle_message(CHANNEL, "hi other", out)
        assert [m.text for m in llm.seen_histories[1]] == ["hi other"]

        assert await runtime.bind(CHANNEL, "template", out)
        await runtime.handle_message(CHANNEL, "back", out)
        history = llm.seen_histories[2]
        assert [m.role for m in history] == ["user", "tool_call", "tool_result", "user"]
        result = history[2].tool_result
        assert result is not None and result.output == {"error": CANCELLED_BY_REBIND}

    replies = [call("save_note", "c1", {"text": "milk"}), LLMReply(text="Hello."), LLMReply(text="Welcome back.")]
    run_scenario(tmp_path, replies, scenario, registry=load_registry(plugins_dir))


def test_expired_approval_records_result_without_resuming(tmp_path: Path) -> None:
    async def scenario(runtime: Runtime, db: Database, llm: ScriptedLLM) -> None:
        out = RecordingOutbound()
        await runtime.handle_message(CHANNEL, "remember milk", out)
        decided = await runtime.resolve_approval(out.approvals[0].id, approved=True, out=out)

        assert decided is not None and decided.status == "expired"
        assert await db.kv_get("template", "notes") is None
        assert await db.unanswered_tool_calls(CHANNEL, "template") == []
        assert len(llm.seen_histories) == 1

    run_scenario(tmp_path, [call("save_note", "c1", {"text": "milk"})], scenario, ttl=timedelta(0))


def test_turn_stops_at_max_steps(tmp_path: Path) -> None:
    plugin = load_registry().get("template")
    assert plugin is not None

    async def scenario(runtime: Runtime, db: Database, llm: ScriptedLLM) -> None:
        out = RecordingOutbound()
        await runtime.handle_message(CHANNEL, "loop", out)

        assert len(llm.seen_histories) == plugin.max_steps
        assert "max_steps" in out.texts[-1]

    replies = [call("get_time", f"c{i}") for i in range(plugin.max_steps)]
    run_scenario(tmp_path, replies, scenario)


def test_unbound_channel_is_ignored(tmp_path: Path) -> None:
    async def scenario(runtime: Runtime, db: Database, llm: ScriptedLLM) -> None:
        out = RecordingOutbound()
        await runtime.handle_message("other-channel", "hello", out)

        assert out.texts == []
        assert llm.seen_histories == []

    run_scenario(tmp_path, [], scenario)
