"""Approval gate for side-effect tools, backed by the `pending_approvals` table."""

from __future__ import annotations

import uuid
from dataclasses import replace
from datetime import timedelta

from core.db import Database, utcnow
from core.models import Approval, ApprovalStatus, ToolCall


class ApprovalGate:
    def __init__(self, db: Database, ttl: timedelta) -> None:
        self._db = db
        self._ttl = ttl

    async def open(self, channel_id: str, plugin_id: str, call: ToolCall) -> Approval:
        approval = Approval(
            id=uuid.uuid4().hex,
            channel_id=channel_id,
            plugin_id=plugin_id,
            call_id=call.id,
            tool_name=call.name,
            args=call.args,
            status="pending",
            expires_at=utcnow() + self._ttl,
        )
        await self._db.insert_approval(approval)
        return approval

    async def decide(self, approval: Approval, approved: bool) -> tuple[Approval, bool]:
        """Record the user's decision. Returns the approval as stored, and whether this call changed it.

        A pending approval past its expiry becomes `expired` regardless of the decision.
        """
        if approval.status != "pending":
            return approval, False
        status: ApprovalStatus
        if utcnow() >= approval.expires_at:
            status = "expired"
        elif approved:
            status = "approved"
        else:
            status = "rejected"
        if not await self._db.decide_approval(approval.id, status):
            current = await self._db.get_approval(approval.id)
            return (current or approval), False
        return replace(approval, status=status), True

    async def supersede_pending(self, channel_id: str) -> list[Approval]:
        superseded: list[Approval] = []
        for approval in await self._db.pending_approvals(channel_id):
            if await self._db.decide_approval(approval.id, "superseded"):
                superseded.append(replace(approval, status="superseded"))
        return superseded
