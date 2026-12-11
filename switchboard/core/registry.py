"""Discovers and loads plugins from PLUGINS_DIR.

Each plugin is a folder `<plugin_id>/` holding:
  manifest.yaml  id (must match the folder name), model alias, max_steps, history_limit
  prompt.md      system prompt for channels bound to this plugin
  tools.py       optional; async functions marked with `@tool`

Plugins are trusted code: `tools.py` is imported as ordinary Python with no sandbox.
Folders whose name starts with `_` or `.` are skipped.
"""

from __future__ import annotations

import importlib.util
import logging
import re
import sys
import types
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from core.tools import ToolSpec, collect_tools

log = logging.getLogger(__name__)

PLUGIN_ID_PATTERN = re.compile(r"^[a-z][a-z0-9_]{0,31}$")
DEFAULT_MAX_STEPS = 6
DEFAULT_HISTORY_LIMIT = 20


class PluginError(ValueError):
    """Raised when a plugin folder is malformed. Startup fails rather than skipping it silently."""


@dataclass(frozen=True)
class Plugin:
    id: str
    prompt: str
    model_alias: str
    max_steps: int
    history_limit: int
    tools: Mapping[str, ToolSpec]


class Registry:
    def __init__(self, plugins: Iterable[Plugin]) -> None:
        self._plugins = {plugin.id: plugin for plugin in plugins}

    def get(self, plugin_id: str) -> Plugin | None:
        return self._plugins.get(plugin_id)

    def ids(self) -> list[str]:
        return sorted(self._plugins)

    @classmethod
    def load(cls, plugins_dir: Path, model_aliases: Iterable[str]) -> Registry:
        if not plugins_dir.is_dir():
            raise PluginError(f"PLUGINS_DIR {plugins_dir} does not exist")
        known_aliases = set(model_aliases)
        plugins = [
            load_plugin(folder, known_aliases)
            for folder in sorted(plugins_dir.iterdir())
            if folder.is_dir() and not folder.name.startswith(("_", "."))
        ]
        log.info("Loaded plugins: %s", ", ".join(p.id for p in plugins) or "(none)")
        return cls(plugins)


def load_plugin(folder: Path, known_aliases: set[str]) -> Plugin:
    manifest = _read_manifest(folder / "manifest.yaml")
    plugin_id = str(manifest.get("id", ""))
    if plugin_id != folder.name:
        raise PluginError(f"{folder}: manifest id {plugin_id!r} must match the folder name")
    if not PLUGIN_ID_PATTERN.match(plugin_id):
        raise PluginError(f"{folder}: id must match {PLUGIN_ID_PATTERN.pattern}")

    model_alias = str(manifest.get("model", "default"))
    if model_alias not in known_aliases:
        raise PluginError(f"{folder}: model alias {model_alias!r} is not configured")

    prompt_path = folder / "prompt.md"
    if not prompt_path.is_file():
        raise PluginError(f"{folder}: prompt.md is missing")

    tools_path = folder / "tools.py"
    tools = collect_tools(_import_tools(plugin_id, tools_path)) if tools_path.is_file() else {}

    return Plugin(
        id=plugin_id,
        prompt=prompt_path.read_text(encoding="utf-8").strip(),
        model_alias=model_alias,
        max_steps=_positive_int(manifest, "max_steps", DEFAULT_MAX_STEPS, folder),
        history_limit=_positive_int(manifest, "history_limit", DEFAULT_HISTORY_LIMIT, folder),
        tools=tools,
    )


def _read_manifest(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise PluginError(f"{path} is missing")
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise PluginError(f"{path} must be a mapping")
    return data


def _positive_int(manifest: Mapping[str, Any], key: str, default: int, folder: Path) -> int:
    value = manifest.get(key, default)
    if not isinstance(value, int) or isinstance(value, bool) or value < 1:
        raise PluginError(f"{folder}: {key} must be a positive integer")
    return value


def _import_tools(plugin_id: str, path: Path) -> types.ModuleType:
    """Import by file path under a unique module name, so PLUGINS_DIR need not be on sys.path."""
    spec = importlib.util.spec_from_file_location(f"agent_plugins.{plugin_id}.tools", path)
    if spec is None or spec.loader is None:
        raise PluginError(f"Cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    # Registered before running so dataclasses and other module-introspecting code work inside tools.py.
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module
