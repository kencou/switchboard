"""Plugin tool declaration and execution.

A plugin tool is an async function decorated with `@tool`. Its first parameter must be
`ctx: ToolContext`, which the runtime injects and the model never sees. The JSON schema
sent to the model is derived from the remaining type hints; `Annotated[T, "description"]`
adds a parameter description.
"""

from __future__ import annotations

import asyncio
import inspect
import json
import time
import types
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Annotated, Any, Union, get_args, get_origin, get_type_hints

from core.db import Database

TOOL_TIMEOUT_SECONDS = 30.0
TOOL_MARKER = "__agent_tool__"

ToolFunction = Callable[..., Awaitable[Any]]

_JSON_TYPES: dict[type, str] = {str: "string", int: "integer", float: "number", bool: "boolean"}


class ToolDefinitionError(TypeError):
    """Raised at load time when a tool function cannot be turned into a schema."""


class PluginStore:
    """Key-value storage scoped to one plugin, persisted in the bot database."""

    def __init__(self, db: Database, plugin_id: str) -> None:
        self._db = db
        self._plugin_id = plugin_id

    async def get(self, key: str, default: Any = None) -> Any:
        value = await self._db.kv_get(self._plugin_id, key)
        return default if value is None else value

    async def set(self, key: str, value: Any) -> None:
        await self._db.kv_set(self._plugin_id, key, value)


@dataclass(frozen=True)
class ToolContext:
    channel_id: str
    plugin_id: str
    store: PluginStore


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    parameters: dict[str, Any]
    side_effect: bool
    function: ToolFunction


def tool(*, side_effect: bool = False) -> Callable[[ToolFunction], ToolFunction]:
    """Mark an async function as a plugin tool. Side-effect tools require user approval."""

    def mark(function: ToolFunction) -> ToolFunction:
        setattr(function, TOOL_MARKER, side_effect)
        return function

    return mark


def collect_tools(module: types.ModuleType) -> dict[str, ToolSpec]:
    specs = [
        build_spec(value, getattr(value, TOOL_MARKER))
        for value in vars(module).values()
        if callable(value) and hasattr(value, TOOL_MARKER)
    ]
    return {spec.name: spec for spec in specs}


def build_spec(function: ToolFunction, side_effect: bool) -> ToolSpec:
    name = function.__name__
    if not inspect.iscoroutinefunction(function):
        raise ToolDefinitionError(f"Tool {name} must be async")
    description = inspect.getdoc(function)
    if not description:
        raise ToolDefinitionError(f"Tool {name} needs a docstring; the model uses it to decide when to call it")

    params = list(inspect.signature(function).parameters.values())
    if not params or params[0].name != "ctx":
        raise ToolDefinitionError(f"Tool {name} must take `ctx: ToolContext` as its first parameter")

    hints = get_type_hints(function, include_extras=True)
    properties: dict[str, Any] = {}
    required: list[str] = []
    for param in params[1:]:
        if param.name not in hints:
            raise ToolDefinitionError(f"Tool {name} parameter {param.name} needs a type hint")
        properties[param.name] = _schema_for(hints[param.name], f"{name}.{param.name}")
        if param.default is inspect.Parameter.empty:
            required.append(param.name)

    parameters = {"type": "object", "properties": properties, "required": required}
    return ToolSpec(name, description, parameters, side_effect, function)


def _schema_for(hint: Any, where: str) -> dict[str, Any]:
    description: str | None = None
    if get_origin(hint) is Annotated:
        hint, *extras = get_args(hint)
        description = next((extra for extra in extras if isinstance(extra, str)), None)

    schema = _type_schema(_strip_optional(hint), where)
    if description:
        schema["description"] = description
    return schema


def _strip_optional(hint: Any) -> Any:
    if get_origin(hint) in (Union, types.UnionType):
        members = [arg for arg in get_args(hint) if arg is not type(None)]
        if len(members) == 1:
            return members[0]
    return hint


def _type_schema(hint: Any, where: str) -> dict[str, Any]:
    if hint in _JSON_TYPES:
        return {"type": _JSON_TYPES[hint]}
    if get_origin(hint) is list:
        (item,) = get_args(hint) or (None,)
        if item in _JSON_TYPES:
            return {"type": "array", "items": {"type": _JSON_TYPES[item]}}
    raise ToolDefinitionError(f"Unsupported type {hint!r} for {where}; use str, int, float, bool or list of those")


async def run_tool(spec: ToolSpec, args: dict[str, Any], ctx: ToolContext) -> tuple[dict[str, Any], float]:
    """Run a tool and wrap the outcome as `{"result": ...}` or `{"error": ...}`.

    Errors are returned, not raised, so the model can see what went wrong and react.
    Returns the output and the duration in milliseconds.
    """
    started = time.perf_counter()
    try:
        inspect.signature(spec.function).bind(ctx, **args)
    except TypeError as exc:
        return {"error": f"Invalid arguments: {exc}"}, 0.0
    try:
        result = await asyncio.wait_for(spec.function(ctx, **args), TOOL_TIMEOUT_SECONDS)
        # Results are stored as JSON; anything non-serializable is stored as its str().
        output: dict[str, Any] = {"result": json.loads(json.dumps(result, default=str))}
    except TimeoutError:
        output = {"error": f"Tool timed out after {TOOL_TIMEOUT_SECONDS:g}s"}
    except Exception as exc:
        output = {"error": f"{type(exc).__name__}: {exc}"}
    return output, (time.perf_counter() - started) * 1000
