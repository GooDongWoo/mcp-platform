"""Load MCP server definitions from YAML."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class ServerSpec:
    name: str
    command: str
    args: list[str]
    env: dict[str, str]
    cwd: str | None
    enabled: bool


def load_servers_config(path: Path) -> dict[str, ServerSpec]:
    if not path.is_file():
        raise FileNotFoundError(f"servers config not found: {path}")
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    servers_raw: dict[str, Any] = raw.get("servers") or {}
    out: dict[str, ServerSpec] = {}
    for name, cfg in servers_raw.items():
        if not isinstance(cfg, dict):
            continue
        enabled = bool(cfg.get("enabled", True))
        command = str(cfg["command"])
        args = list(cfg.get("args") or [])
        env = {str(k): str(v) for k, v in (cfg.get("env") or {}).items()}
        cwd = cfg.get("cwd")
        cwd_s = str(cwd) if cwd else None
        out[str(name)] = ServerSpec(
            name=str(name),
            command=command,
            args=args,
            env=env,
            cwd=cwd_s,
            enabled=enabled,
        )
    return out


def load_model_aliases(path: Path) -> dict[str, str]:
    if not path.is_file():
        return {}
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    aliases = raw.get("aliases") or {}
    return {str(k): str(v) for k, v in aliases.items()}


def resolve_model_name(requested: str | None, fallback_model: str, aliases: dict[str, str]) -> str:
    """Resolve user/alias selection to an Ollama model tag name."""
    if not requested:
        return aliases.get("default", fallback_model)
    return aliases.get(requested, requested)
