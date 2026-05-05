from __future__ import annotations

from pathlib import Path

import pytest

from orchestrator.registry import load_model_aliases, load_servers_config, resolve_model_name


def test_load_servers_config(tmp_path: Path) -> None:
    p = tmp_path / "servers.yaml"
    p.write_text(
        """
servers:
  a:
    command: python
    args: ["-m", "x"]
    env: {FOO: bar}
    enabled: true
""",
        encoding="utf-8",
    )
    cfg = load_servers_config(p)
    assert "a" in cfg
    assert cfg["a"].command == "python"
    assert cfg["a"].env["FOO"] == "bar"


def test_load_servers_config_missing() -> None:
    with pytest.raises(FileNotFoundError):
        load_servers_config(Path("/nonexistent/servers.yaml"))


def test_load_model_aliases(tmp_path: Path) -> None:
    p = tmp_path / "m.yaml"
    p.write_text(
        """
aliases:
  default: llama3.2
""",
        encoding="utf-8",
    )
    a = load_model_aliases(p)
    assert a["default"] == "llama3.2"


def test_load_model_aliases_missing() -> None:
    assert load_model_aliases(Path("/no")) == {}


def test_resolve_model_name() -> None:
    aliases = {"default": "llama3.2", "fast": "phi3"}
    assert resolve_model_name(None, "mistral", aliases) == "llama3.2"
    assert resolve_model_name("fast", "mistral", aliases) == "phi3"
    assert resolve_model_name("unknown", "mistral", aliases) == "unknown"
