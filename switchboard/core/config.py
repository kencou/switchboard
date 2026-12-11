"""Runtime configuration, read only from environment variables.

Nothing here touches the filesystem or `.env`; `main.py` loads `.env` into the
environment first. Relative paths resolve against the process working directory,
so the same `.env` works on any host as long as the service starts in the project root.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

MODEL_ALIAS_PREFIX = "MODEL_ALIAS_"


class ConfigError(ValueError):
    """Raised when a required setting is missing or malformed."""


@dataclass(frozen=True)
class Config:
    discord_bot_token: str
    gemini_api_key: str
    allowed_user_id: int
    guild_id: int
    db_path: Path
    plugins_dir: Path
    model_aliases: Mapping[str, str]
    approval_ttl_hours: float
    log_level: str


def load_config(env: Mapping[str, str] | None = None) -> Config:
    env = os.environ if env is None else env
    data_dir = Path(env.get("DATA_DIR", "data"))
    aliases = _model_aliases(env)
    if "default" not in aliases:
        raise ConfigError(f"{MODEL_ALIAS_PREFIX}DEFAULT is required")
    return Config(
        discord_bot_token=_required(env, "DISCORD_BOT_TOKEN"),
        gemini_api_key=_required(env, "GEMINI_API_KEY"),
        allowed_user_id=_required_int(env, "ALLOWED_USER_ID"),
        guild_id=_required_int(env, "GUILD_ID"),
        db_path=Path(env.get("DB_PATH", str(data_dir / "agent.db"))),
        plugins_dir=Path(env.get("PLUGINS_DIR", "plugins")),
        model_aliases=aliases,
        approval_ttl_hours=float(env.get("APPROVAL_TTL_HOURS", "24")),
        log_level=env.get("LOG_LEVEL", "INFO").upper(),
    )


def _model_aliases(env: Mapping[str, str]) -> dict[str, str]:
    """`MODEL_ALIAS_FAST=gemini-x` becomes `{"fast": "gemini-x"}`."""
    return {
        key.removeprefix(MODEL_ALIAS_PREFIX).lower(): value
        for key, value in env.items()
        if key.startswith(MODEL_ALIAS_PREFIX) and value
    }


def _required(env: Mapping[str, str], key: str) -> str:
    value = env.get(key, "").strip()
    if not value:
        raise ConfigError(f"{key} is required")
    return value


def _required_int(env: Mapping[str, str], key: str) -> int:
    value = _required(env, key)
    try:
        return int(value)
    except ValueError:
        raise ConfigError(f"{key} must be an integer, got {value!r}") from None
