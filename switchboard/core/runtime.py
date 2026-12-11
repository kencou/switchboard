"""Turn engine: serializes work per channel and runs the model / tool loop.

Transport-agnostic: adapters call `handle_message` and `resolve_approval` and pass an
`Outbound` for the channel. Channel ids are opaque strings chosen by the adapter.

A turn ends when the model replies without tool calls, when `max_steps` model calls
have been made, or when a side-effect tool needs approval. In that last case the
turn resumes, under the channel lock again, once every outstanding tool call in the
batch has a result.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Mapping
from dataclasses import dataclass

from core.approvals import ApprovalGate
from core.db import Database, utcnow
from core.llm import LLMClient, LLMError
from core.models import Approval, Message, Outbound, ToolCall, ToolResult
from core.registry import Plugin, Registry
from core.tools import PluginStore, ToolContext, ToolSpec, run_tool

log = logging.getLogger(__name__)

CORE_PREAMBLE = (
    "Current time (UTC): {now}.\n"
    "Some tools change things outside this chat. Those only run after the user approves them, "
    "so state clearly what you intend to do before calling one."
)

CANCELLED_BY_NEW_MESSAGE = "Cancelled: the user sent a new message before deciding."
CANCELLED_BY_REBIND = "Cancelled: the channel was switched away from this plugin before the user decided."
INTERRUPTED = "Interrupted: the bot stopped while this was running, so it may or may not have taken effect."
REJECTION_OUTPUTS = {
    "rejected": "The user rejected this action. Do not retry it unless asked.",
    "expired": "The approval request expired before the user decided.",
}


@dataclass(frozen=True)
class ChannelStatus:
    plugin_id: str | None
    plugin_loaded: bool
    pending_approvals: int


class ChannelLocks:
    """One lock per channel. asyncio.Lock wakes waiters in FIFO order, which keeps turns in arrival order."""

    def __init__(self) -> None:
        self._locks: dict[str, asyncio.Lock] = {}

    def get(self, channel_id: str) -> asyncio.Lock:
        return self._locks.setdefault(channel_id, asyncio.Lock())


class Runtime:
    def __init__(
        self,
        *,
        db: Database,
        registry: Registry,
        llm: LLMClient,
        approvals: ApprovalGate,
        model_aliases: Mapping[str, str],
    ) -> None:
        self._db = db
        self._registry = registry
        self._llm = llm
        self._approvals = approvals
        self._model_aliases = model_aliases
        self._locks = ChannelLocks()

    @property
    def plugin_ids(self) -> list[str]:
        return self._registry.ids()

    # --- channel management ----------------------------------------------

    async def bind(self, channel_id: str, plugin_id: str, out: Outbound) -> bool:
        """Bind a channel to a plugin. Returns False if no such plugin is loaded.

        Switching plugins cancels the previous plugin's waiting tool calls. Each plugin keeps
        its own history in the channel, so switching back resumes that conversation.
        """
        if self._registry.get(plugin_id) is None:
            return False
        async with self._locks.get(channel_id):
            previous = await self._db.get_binding(channel_id)
            if previous is not None and previous != plugin_id:
                await self._close_waiting_calls(channel_id, previous, out, CANCELLED_BY_REBIND)
            await self._db.set_binding(channel_id, plugin_id)
            await self._db.audit("bind", channel_id, {"plugin_id": plugin_id})
        return True

    async def unbind(self, channel_id: str, out: Outbound) -> bool:
        async with self._locks.get(channel_id):
            previous = await self._db.get_binding(channel_id)
            if previous is None:
                return False
            await self._close_waiting_calls(channel_id, previous, out, CANCELLED_BY_REBIND)
            await self._db.remove_binding(channel_id)
            await self._db.audit("unbind", channel_id, {"plugin_id": previous})
        return True

    async def status(self, channel_id: str) -> ChannelStatus:
        plugin_id = await self._db.get_binding(channel_id)
        pending = await self._db.pending_approvals(channel_id)
        loaded = plugin_id is not None and self._registry.get(plugin_id) is not None
        return ChannelStatus(plugin_id, loaded, len(pending))

    # --- turns ------------------------------------------------------------

    async def handle_message(self, channel_id: str, text: str, out: Outbound) -> None:
        """Run a turn for a user message. Messages in unbound channels are ignored."""
        async with self._locks.get(channel_id):
            plugin = await self._bound_plugin(channel_id, out)
            if plugin is None:
                return
            await self._db.audit("message_in", channel_id, {"text": text})
            await self._close_waiting_calls(channel_id, plugin.id, out, CANCELLED_BY_NEW_MESSAGE)
            await self._db.append_message(channel_id, plugin.id, Message("user", text=text))
            await self._run_turn(channel_id, plugin, out)

    async def resolve_approval(self, approval_id: str, approved: bool, out: Outbound) -> Approval | None:
        """Apply the user's decision on a side-effect tool call, then resume the turn if it is unblocked.

        Returns None if the approval id is unknown. A decision on an approval that is no longer
        pending (already decided, or superseded while this click waited for the lock) changes nothing.
        """
        approval = await self._db.get_approval(approval_id)
        if approval is None:
            return None
        channel_id = approval.channel_id
        async with self._locks.get(channel_id):
            decided, changed = await self._approvals.decide(approval, approved)
            await out.approval_resolved(decided)
            if not changed:
                return decided
            await self._db.audit("approval_decided", channel_id, {"approval_id": decided.id, "status": decided.status})

            plugin = self._registry.get(decided.plugin_id)
            await self._record_decision(decided, plugin)
            if decided.status == "expired" or plugin is None:
                return decided
            if await self._db.unanswered_tool_calls(channel_id, plugin.id):
                return decided
            await self._run_turn(channel_id, plugin, out)
        return decided

    async def _bound_plugin(self, channel_id: str, out: Outbound) -> Plugin | None:
        plugin_id = await self._db.get_binding(channel_id)
        if plugin_id is None:
            return None
        plugin = self._registry.get(plugin_id)
        if plugin is None:
            await out.send_text(
                f"This channel is bound to `{plugin_id}`, which is not loaded. Use /bind to choose another."
            )
        return plugin

    async def _close_waiting_calls(self, channel_id: str, plugin_id: str, out: Outbound, reason: str) -> None:
        """Give every unanswered tool call a result, so the history stays well-formed.

        Calls still waiting for approval get `reason`. Any other unanswered call was cut off
        mid-run by a crash or restart, so its outcome is unknown.
        """
        superseded = await self._approvals.supersede_pending(channel_id)
        for approval in superseded:
            await out.approval_resolved(approval)
        cancelled_ids = {approval.call_id for approval in superseded}
        for call in await self._db.unanswered_tool_calls(channel_id, plugin_id):
            output = reason if call.id in cancelled_ids else INTERRUPTED
            await self._record_result(channel_id, plugin_id, call, {"error": output})

    async def _run_turn(self, channel_id: str, plugin: Plugin, out: Outbound) -> None:
        async with out.typing():
            for _ in range(plugin.max_steps):
                history = await self._db.recent_messages(channel_id, plugin.id, plugin.history_limit)
                try:
                    reply = await self._llm.generate(
                        model=self._model_aliases[plugin.model_alias],
                        system_prompt=_system_prompt(plugin),
                        history=history,
                        tools=list(plugin.tools.values()),
                    )
                except LLMError as exc:
                    log.warning("LLM call failed in %s: %s", channel_id, exc, exc_info=True)
                    await self._db.audit("error", channel_id, {"stage": "llm", "error": str(exc)})
                    await out.send_text(f"LLM error: {exc}")
                    return

                await self._db.audit(
                    "llm_call",
                    channel_id,
                    {
                        "model": self._model_aliases[plugin.model_alias],
                        "input_tokens": reply.input_tokens,
                        "output_tokens": reply.output_tokens,
                        "latency_ms": round(reply.latency_ms),
                        "tool_calls": [call.name for call in reply.tool_calls],
                    },
                )
                if reply.text:
                    await self._db.append_message(channel_id, plugin.id, Message("assistant", text=reply.text))
                    await out.send_text(reply.text)
                if not reply.tool_calls:
                    if not reply.text:
                        await out.send_text(
                            f"The model returned an empty reply (finish reason: {reply.finish_reason})."
                        )
                    return
                if await self._dispatch_tool_calls(channel_id, plugin, reply.tool_calls, out):
                    return

        await out.send_text(f"Stopped after {plugin.max_steps} model steps (max_steps). Send a message to continue.")

    async def _dispatch_tool_calls(self, channel_id: str, plugin: Plugin, calls: list[ToolCall], out: Outbound) -> bool:
        """Run read-only calls now and open approvals for side-effect calls.

        All calls are recorded before any result, so a provider sees them as one batch.
        Returns True if any call is waiting for approval.
        """
        for call in calls:
            await self._db.append_message(channel_id, plugin.id, Message("tool_call", tool_call=call))

        waiting = False
        for call in calls:
            spec = plugin.tools.get(call.name)
            if spec is None:
                await self._record_result(channel_id, plugin.id, call, {"error": f"Unknown tool {call.name!r}"})
            elif spec.side_effect:
                await self._request_approval(channel_id, plugin, call, out)
                waiting = True
            else:
                await self._execute(channel_id, plugin, spec, call)
        return waiting

    async def _request_approval(self, channel_id: str, plugin: Plugin, call: ToolCall, out: Outbound) -> None:
        approval = await self._approvals.open(channel_id, plugin.id, call)
        message_id = await out.request_approval(approval)
        if message_id is not None:
            await self._db.set_approval_message_id(approval.id, message_id)
        await self._db.audit(
            "approval_requested", channel_id, {"approval_id": approval.id, "tool": call.name, "args": call.args}
        )

    async def _record_decision(self, approval: Approval, plugin: Plugin | None) -> None:
        call = ToolCall(approval.call_id, approval.tool_name, approval.args)
        channel_id, plugin_id = approval.channel_id, approval.plugin_id
        if approval.status != "approved":
            await self._record_result(channel_id, plugin_id, call, {"error": REJECTION_OUTPUTS[approval.status]})
            return
        spec = plugin.tools.get(call.name) if plugin else None
        if plugin is None or spec is None:
            await self._record_result(
                channel_id, plugin_id, call, {"error": f"Tool {call.name!r} is no longer available"}
            )
            return
        await self._execute(channel_id, plugin, spec, call)

    async def _execute(self, channel_id: str, plugin: Plugin, spec: ToolSpec, call: ToolCall) -> None:
        ctx = ToolContext(channel_id=channel_id, plugin_id=plugin.id, store=PluginStore(self._db, plugin.id))
        output, duration_ms = await run_tool(spec, call.args, ctx)
        await self._record_result(channel_id, plugin.id, call, output)
        await self._db.audit(
            "tool_call",
            channel_id,
            {"tool": call.name, "args": call.args, "output": output, "duration_ms": round(duration_ms)},
        )

    async def _record_result(self, channel_id: str, plugin_id: str, call: ToolCall, output: dict[str, object]) -> None:
        result = ToolResult(call_id=call.id, name=call.name, output=output)
        await self._db.append_message(channel_id, plugin_id, Message("tool_result", tool_result=result))


def _system_prompt(plugin: Plugin) -> str:
    preamble = CORE_PREAMBLE.format(now=utcnow().strftime("%Y-%m-%d %H:%M"))
    return f"{preamble}\n\n{plugin.prompt}"
