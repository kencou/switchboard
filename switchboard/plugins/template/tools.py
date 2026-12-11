"""Example tools. Copy this folder to start a new plugin."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Annotated

from core.tools import ToolContext, tool

NOTES_KEY = "notes"


@tool()
async def get_time(ctx: ToolContext) -> str:
    """Return the current UTC time in ISO 8601 format."""
    return datetime.now(UTC).isoformat(timespec="seconds")


@tool()
async def list_notes(ctx: ToolContext) -> list[str]:
    """Return all notes saved in this plugin, oldest first."""
    notes: list[str] = await ctx.store.get(NOTES_KEY, [])
    return notes


@tool(side_effect=True)
async def save_note(ctx: ToolContext, text: Annotated[str, "The note to save"]) -> str:
    """Save a short note. Requires user approval."""
    notes: list[str] = await ctx.store.get(NOTES_KEY, [])
    notes.append(text)
    await ctx.store.set(NOTES_KEY, notes)
    return f"Saved. {len(notes)} note(s) stored."
