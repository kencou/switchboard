from __future__ import annotations

import asyncio
from typing import Annotated

import pytest

from core.tools import PluginStore, ToolContext, ToolDefinitionError, build_spec, run_tool


async def search(
    ctx: ToolContext, query: Annotated[str, "What to look for"], limit: int = 5, tags: list[str] | None = None
) -> str:
    """Search things."""
    return f"{query}:{limit}"


def test_schema_hides_ctx_and_marks_defaults_optional() -> None:
    spec = build_spec(search, side_effect=False)

    assert spec.parameters == {
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "What to look for"},
            "limit": {"type": "integer"},
            "tags": {"type": "array", "items": {"type": "string"}},
        },
        "required": ["query"],
    }


def test_unsupported_parameter_type_fails_at_load() -> None:
    async def bad(ctx: ToolContext, value: dict[str, str]) -> None:
        """Bad."""

    with pytest.raises(ToolDefinitionError):
        build_spec(bad, side_effect=False)


def test_invalid_arguments_are_returned_as_error_not_raised() -> None:
    spec = build_spec(search, side_effect=False)
    ctx = ToolContext("c", "p", PluginStore(None, "p"))  # type: ignore[arg-type]

    output, _ = asyncio.run(run_tool(spec, {"wrong": 1}, ctx))

    assert output["error"].startswith("Invalid arguments")
