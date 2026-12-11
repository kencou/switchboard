"""Provider- and transport-neutral data shapes shared by core, adapters and plugins."""

from __future__ import annotations

from contextlib import AbstractAsyncContextManager
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Literal, Protocol

Role = Literal["user", "assistant", "tool_call", "tool_result"]
ApprovalStatus = Literal["pending", "approved", "rejected", "expired", "superseded"]


@dataclass(frozen=True)
class ToolCall:
    id: str
    name: str
    args: dict[str, Any]
    # Opaque data the LLM provider needs echoed back, e.g. Gemini thought signatures.
    provider_data: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class ToolResult:
    call_id: str
    name: str
    output: dict[str, Any]


@dataclass(frozen=True)
class Message:
    """One row of channel history. Exactly one of text / tool_call / tool_result is set."""

    role: Role
    text: str | None = None
    tool_call: ToolCall | None = None
    tool_result: ToolResult | None = None


@dataclass(frozen=True)
class Approval:
    id: str
    channel_id: str
    plugin_id: str
    call_id: str
    tool_name: str
    args: dict[str, Any]
    status: ApprovalStatus
    expires_at: datetime
    message_id: str | None = None


class Outbound(Protocol):
    """What the runtime needs from a chat transport. Adapters implement this per channel."""

    def typing(self) -> AbstractAsyncContextManager[None]:
        """Show a busy indicator while the context is open, if the transport has one."""
        ...

    async def send_text(self, text: str) -> None: ...

    async def request_approval(self, approval: Approval) -> str | None:
        """Show approve/reject controls; return the transport message id if there is one."""
        ...

    async def approval_resolved(self, approval: Approval) -> None:
        """Update the approval prompt once it is no longer pending."""
        ...
