"""Entry point: load .env, wire core + adapter, run until stopped."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import signal
from datetime import timedelta

from dotenv import load_dotenv

from adapters.discord_adapter import DiscordAdapter
from core.approvals import ApprovalGate
from core.config import load_config
from core.db import Database
from core.llm import GeminiClient
from core.registry import Registry
from core.runtime import Runtime


async def run() -> None:
    config = load_config()
    logging.basicConfig(level=config.log_level, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    _cancel_on_sigterm()

    registry = Registry.load(config.plugins_dir, config.model_aliases.keys())
    db = await Database.open(config.db_path)
    try:
        runtime = Runtime(
            db=db,
            registry=registry,
            llm=GeminiClient(config.gemini_api_key),
            approvals=ApprovalGate(db, timedelta(hours=config.approval_ttl_hours)),
            model_aliases=config.model_aliases,
        )
        async with DiscordAdapter(config, runtime) as adapter:
            await adapter.start(config.discord_bot_token)
    finally:
        await db.close()


def _cancel_on_sigterm() -> None:
    """Turn SIGTERM (systemctl stop, docker stop) into task cancellation so cleanup runs.

    Without this, Python exits on SIGTERM without closing the database, leaving recent
    writes only in the WAL file. Windows has no SIGTERM handler support; Ctrl+C still works there.
    """
    task = asyncio.current_task()
    if task is None:
        return
    with contextlib.suppress(NotImplementedError):
        asyncio.get_running_loop().add_signal_handler(signal.SIGTERM, task.cancel)


def main() -> None:
    # Existing environment variables win over .env, so a host can override any setting.
    load_dotenv(override=False)
    with contextlib.suppress(KeyboardInterrupt, asyncio.CancelledError):
        asyncio.run(run())


if __name__ == "__main__":
    main()
