"""Discord transport. The only module that imports discord.py.

Responsibilities: filter to the allowed user in the configured guild, turn Discord events
into runtime calls, and render runtime output (text, approval prompts) as Discord messages.
Runtime channel ids are `discord:<channel id>`, so ids from other transports never collide.

Requires the privileged "Message Content" intent enabled in the Discord developer portal.
"""

from __future__ import annotations

import json
import logging
from contextlib import AbstractAsyncContextManager
from typing import Any

import discord
from discord import app_commands

from core.config import Config
from core.models import Approval
from core.runtime import Runtime

log = logging.getLogger(__name__)

CHANNEL_PREFIX = "discord:"
DISCORD_MESSAGE_LIMIT = 2000
APPROVAL_ARGS_LIMIT = 1500
APPROVAL_ID_PATTERN = r"approval:(?P<action>approve|reject):(?P<approval_id>[0-9a-f]{32})"


def channel_key(channel_id: int) -> str:
    return f"{CHANNEL_PREFIX}{channel_id}"


def split_message(text: str, limit: int = DISCORD_MESSAGE_LIMIT) -> list[str]:
    """Split text into chunks of at most `limit`, preferring paragraph, then line, then word breaks.

    Does not repair Markdown code fences that end up split across chunks.
    """
    chunks: list[str] = []
    rest = text.strip()
    while len(rest) > limit:
        cut = next((i for sep in ("\n\n", "\n", " ") if (i := rest.rfind(sep, 0, limit)) > 0), limit)
        chunks.append(rest[:cut].rstrip())
        rest = rest[cut:].lstrip()
    if rest:
        chunks.append(rest)
    return [chunk for chunk in chunks if chunk]


def format_approval(approval: Approval) -> str:
    args = json.dumps(approval.args, indent=2, ensure_ascii=False)
    if len(args) > APPROVAL_ARGS_LIMIT:
        args = args[:APPROVAL_ARGS_LIMIT] + "\n...[truncated]"
    args = args.replace("```", "`\u200b``")
    header = f"**Approval needed:** `{approval.tool_name}`"
    if approval.status == "pending":
        footer = f"Expires <t:{int(approval.expires_at.timestamp())}:R>"
    else:
        footer = f"**{approval.status.capitalize()}**"
    return f"{header}\n```json\n{args}\n```\n{footer}"


class DiscordOutbound:
    """Runtime `Outbound` for one Discord channel."""

    def __init__(self, channel: discord.PartialMessageable) -> None:
        self._channel = channel

    def typing(self) -> AbstractAsyncContextManager[None]:
        return self._channel.typing()

    async def send_text(self, text: str) -> None:
        for chunk in split_message(text):
            await self._channel.send(chunk)

    async def request_approval(self, approval: Approval) -> str | None:
        view = discord.ui.View(timeout=None)
        view.add_item(ApprovalButton("approve", approval.id))
        view.add_item(ApprovalButton("reject", approval.id))
        message = await self._channel.send(format_approval(approval), view=view)
        return str(message.id)

    async def approval_resolved(self, approval: Approval) -> None:
        if approval.message_id is None:
            return
        message = self._channel.get_partial_message(int(approval.message_id))
        try:
            await message.edit(content=format_approval(approval), view=None)
        except discord.HTTPException as exc:
            log.warning("Could not update approval message %s: %s", approval.message_id, exc)


class ApprovalButton(discord.ui.DynamicItem[discord.ui.Button[Any]], template=APPROVAL_ID_PATTERN):
    """Approve / Reject button. Its state lives in custom_id, so it keeps working after a restart."""

    def __init__(self, action: str, approval_id: str) -> None:
        approve = action == "approve"
        super().__init__(
            discord.ui.Button(
                label="Approve" if approve else "Reject",
                style=discord.ButtonStyle.success if approve else discord.ButtonStyle.danger,
                custom_id=f"approval:{action}:{approval_id}",
            )
        )
        self.action = action
        self.approval_id = approval_id

    @classmethod
    async def from_custom_id(
        cls, interaction: discord.Interaction[Any], item: discord.ui.Item[Any], match: Any, /
    ) -> ApprovalButton:
        return cls(match["action"], match["approval_id"])

    async def callback(self, interaction: discord.Interaction[Any]) -> None:
        adapter = interaction.client
        if not isinstance(adapter, DiscordAdapter) or not await adapter.check_interaction(interaction):
            return
        assert interaction.channel_id is not None  # checked in check_interaction
        # Acknowledge within Discord's 3 second limit; the runtime may run a full turn after deciding.
        await interaction.response.defer()
        approved = self.action == "approve"
        result = await adapter.runtime.resolve_approval(
            self.approval_id, approved, adapter.outbound(interaction.channel_id)
        )
        if result is None:
            await interaction.followup.send("Unknown approval.", ephemeral=True)


class DiscordAdapter(discord.Client):
    def __init__(self, config: Config, runtime: Runtime) -> None:
        intents = discord.Intents.default()
        intents.message_content = True
        super().__init__(intents=intents, allowed_mentions=discord.AllowedMentions.none())
        self.config = config
        self.runtime = runtime
        self.tree = app_commands.CommandTree(self)
        self._guild = discord.Object(id=config.guild_id)

    def outbound(self, channel_id: int) -> DiscordOutbound:
        return DiscordOutbound(self.get_partial_messageable(channel_id, guild_id=self.config.guild_id))

    def is_allowed(self, user_id: int, guild_id: int | None) -> bool:
        return user_id == self.config.allowed_user_id and guild_id == self.config.guild_id

    async def check_interaction(self, interaction: discord.Interaction[Any]) -> bool:
        """Reject interactions from anyone else, outside the guild, or without a channel."""
        if self.is_allowed(interaction.user.id, interaction.guild_id) and interaction.channel_id is not None:
            return True
        await interaction.response.send_message("Not allowed.", ephemeral=True)
        return False

    async def setup_hook(self) -> None:
        self.add_dynamic_items(ApprovalButton)
        self._register_commands()
        # Guild-scoped sync shows command changes immediately; global sync can take up to an hour.
        await self.tree.sync(guild=self._guild)

    async def on_ready(self) -> None:
        log.info("Connected to Discord as %s", self.user)

    async def on_message(self, message: discord.Message) -> None:
        if message.author.bot or not self.is_allowed(message.author.id, message.guild.id if message.guild else None):
            return
        text = message.content.strip()
        if not text:
            return
        await self.runtime.handle_message(channel_key(message.channel.id), text, self.outbound(message.channel.id))

    def _register_commands(self) -> None:
        @app_commands.command(name="bind", description="Bind this channel to a plugin")
        @app_commands.describe(plugin_id="Plugin to handle messages in this channel")
        async def bind(interaction: discord.Interaction[Any], plugin_id: str) -> None:
            if not await self.check_interaction(interaction):
                return
            assert interaction.channel_id is not None
            if plugin_id not in self.runtime.plugin_ids:
                available = ", ".join(self.runtime.plugin_ids) or "none"
                await interaction.response.send_message(
                    f"No plugin `{plugin_id}`. Available: {available}", ephemeral=True
                )
                return
            # Binding waits for any running turn in this channel, which can exceed Discord's 3 second limit.
            await interaction.response.defer(thinking=True)
            channel = interaction.channel_id
            await self.runtime.bind(channel_key(channel), plugin_id, self.outbound(channel))
            await interaction.followup.send(f"Bound this channel to `{plugin_id}`.")

        @bind.autocomplete("plugin_id")
        async def bind_autocomplete(
            interaction: discord.Interaction[Any], current: str
        ) -> list[app_commands.Choice[str]]:
            matches = [pid for pid in self.runtime.plugin_ids if current.lower() in pid]
            return [app_commands.Choice(name=pid, value=pid) for pid in matches[:25]]

        @app_commands.command(name="unbind", description="Unbind this channel from its plugin")
        async def unbind(interaction: discord.Interaction[Any]) -> None:
            if not await self.check_interaction(interaction):
                return
            assert interaction.channel_id is not None
            await interaction.response.defer(thinking=True)
            channel = interaction.channel_id
            removed = await self.runtime.unbind(channel_key(channel), self.outbound(channel))
            await interaction.followup.send("Unbound." if removed else "This channel was not bound.")

        @app_commands.command(name="status", description="Show this channel's plugin binding")
        async def status(interaction: discord.Interaction[Any]) -> None:
            if not await self.check_interaction(interaction):
                return
            assert interaction.channel_id is not None
            state = await self.runtime.status(channel_key(interaction.channel_id))
            if state.plugin_id is None:
                text = f"Not bound. Plugins: {', '.join(self.runtime.plugin_ids) or 'none'}"
            else:
                loaded = "" if state.plugin_loaded else " (not loaded on this host)"
                text = f"Bound to `{state.plugin_id}`{loaded}. Pending approvals: {state.pending_approvals}"
            await interaction.response.send_message(text, ephemeral=True)

        self.tree.add_command(bind, guild=self._guild)
        self.tree.add_command(unbind, guild=self._guild)
        self.tree.add_command(status, guild=self._guild)
