from __future__ import annotations

import shutil
from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path

from core.llm import LLMReply
from core.models import Approval, Message
from core.registry import Registry
from core.tools import ToolSpec

PROJECT_ROOT = Path(__file__).resolve().parent.parent
TEMPLATE_PLUGIN = PROJECT_ROOT / "plugins" / "template"


def load_registry(plugins_dir: Path = PROJECT_ROOT / "plugins") -> Registry:
    return Registry.load(plugins_dir, ["default"])


def copy_template_plugin(plugins_dir: Path, plugin_id: str) -> None:
    """Create a plugin folder `plugin_id` that is the template plugin under another id."""
    folder = plugins_dir / plugin_id
    shutil.copytree(TEMPLATE_PLUGIN, folder, ignore=shutil.ignore_patterns("__pycache__"))
    manifest = folder / "manifest.yaml"
    manifest.write_text(
        manifest.read_text(encoding="utf-8").replace("id: template", f"id: {plugin_id}"), encoding="utf-8"
    )


@dataclass
class ScriptedLLM:
    """Returns queued replies in order and records the history it was shown."""

    replies: list[LLMReply]
    seen_histories: list[list[Message]] = field(default_factory=list)

    async def generate(
        self, *, model: str, system_prompt: str, history: Sequence[Message], tools: Sequence[ToolSpec]
    ) -> LLMReply:
        self.seen_histories.append(list(history))
        return self.replies.pop(0)


@dataclass
class RecordingOutbound:
    texts: list[str] = field(default_factory=list)
    approvals: list[Approval] = field(default_factory=list)
    resolved: list[Approval] = field(default_factory=list)

    @asynccontextmanager
    async def typing(self) -> AsyncIterator[None]:
        yield

    async def send_text(self, text: str) -> None:
        self.texts.append(text)

    async def request_approval(self, approval: Approval) -> str | None:
        self.approvals.append(approval)
        return f"msg-{len(self.approvals)}"

    async def approval_resolved(self, approval: Approval) -> None:
        self.resolved.append(approval)
