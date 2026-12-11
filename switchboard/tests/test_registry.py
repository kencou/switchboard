from __future__ import annotations

from pathlib import Path

from tests.fakes import copy_template_plugin, load_registry

DATACLASS_TOOLS = '''
from __future__ import annotations

from dataclasses import dataclass

from core.tools import ToolContext, tool


@dataclass
class Note:
    text: str


@tool()
async def echo(ctx: ToolContext, text: str) -> str:
    """Echo text."""
    return Note(text).text
'''


def test_plugin_tools_can_define_dataclasses(tmp_path: Path) -> None:
    copy_template_plugin(tmp_path, "dataclass_plugin")
    (tmp_path / "dataclass_plugin" / "tools.py").write_text(DATACLASS_TOOLS, encoding="utf-8")

    plugin = load_registry(tmp_path).get("dataclass_plugin")

    assert plugin is not None and list(plugin.tools) == ["echo"]
