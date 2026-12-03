"""Shell config loading and API key resolution."""

from __future__ import annotations

import os
import re
from pathlib import Path

from loguru import logger


def strip_shell_quotes(value: str) -> str:
    value = value.strip()
    if len(value) >= 2 and value[0] == value[-1] and value[0] in ('"', "'"):
        return value[1:-1]
    return value


def load_shell_config(config_path: Path) -> dict[str, str]:
    """Parse a shell-style KEY=value config file.

    Supports ``$(cat <path>)`` expansions for reading token files.
    """
    cfg: dict[str, str] = {}
    if not config_path.exists():
        return cfg

    cat_re = re.compile(r"^\$\(cat\s+(.+)\)$")
    for raw in config_path.read_text().splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue

        key, value = line.split("=", 1)
        key = key.strip()
        value = strip_shell_quotes(value.strip())

        m = cat_re.match(value)
        if m:
            token_expr = strip_shell_quotes(m.group(1).strip())
            token_path = Path(token_expr)
            if not token_path.is_absolute():
                token_path = (config_path.parent / token_path).resolve()
            value = token_path.read_text().strip() if token_path.exists() else ""

        cfg[key] = value

    return cfg


def cfg_int(cfg: dict[str, str], key: str, default: int) -> int:
    v = cfg.get(key)
    if v is None or v == "":
        return default
    try:
        return int(v)
    except ValueError:
        logger.warning(f"Invalid integer for {key} in config: {v!r}; using default {default}")
        return default


def _read_token_file(token_path: str | None, config_path: Path | None = None) -> str:
    if not token_path:
        return ""
    p = Path(token_path)
    if not p.is_absolute() and config_path is not None:
        p = (config_path.parent / p).resolve()
    return p.read_text().strip() if p.exists() else ""


def resolve_openrouter_api_key(
    cli_key: str | None,
    cfg: dict[str, str],
    token_path: str | None,
    config_path: Path,
) -> str:
    if cli_key:
        return cli_key.strip()
    for source in (
        cfg.get("OPENROUTER_API_KEY"),
        os.environ.get("OPENROUTER_API_KEY"),
        os.environ.get("OPENAI_API_KEY"),
    ):
        if source and source.strip():
            return source.strip()
    return _read_token_file(token_path, config_path=config_path)
