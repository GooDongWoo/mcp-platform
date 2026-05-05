"""Orchestrator: lifecycle for stdio MCP server subprocesses + sessions."""

from __future__ import annotations

import asyncio
import logging
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from app_settings import Settings, get_settings
from clients.mcp_stdio_client import McpStdioClientAdapter
from clients.sampling import build_sampling_callback
from llm.factory import create_llm_provider
from orchestrator.registry import ServerSpec, load_servers_config

logger = logging.getLogger(__name__)


@dataclass
class ServerStatus:
    name: str
    enabled: bool
    running: bool
    last_error: str | None = None


@dataclass
class McpOrchestratorManager:
    settings: Settings
    adapters: dict[str, McpStdioClientAdapter] = field(default_factory=dict)
    specs: dict[str, ServerSpec] = field(default_factory=dict)
    _lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    _llm: Any | None = field(default=None, repr=False)

    @classmethod
    def from_settings(cls, settings: Settings | None = None) -> McpOrchestratorManager:
        s = settings or get_settings()
        specs = load_servers_config(Path(s.servers_config_path))
        return cls(settings=s, specs=specs)

    def _merge_env(self, spec: ServerSpec) -> dict[str, str]:
        base = {k: str(v) for k, v in os.environ.items()}
        base.update(spec.env)
        return base

    def _get_llm(self) -> Any:
        if self._llm is None:
            self._llm = create_llm_provider(self.settings.ollama_base_url, self.settings.ollama_provider)
        return self._llm

    def _make_adapter(self, spec: ServerSpec) -> McpStdioClientAdapter:
        llm = self._get_llm()
        sampling = build_sampling_callback(
            llm,
            self.settings.ollama_provider.lower(),
            self.settings.ollama_default_model,
        )
        return McpStdioClientAdapter(
            server_name=spec.name,
            command=spec.command,
            args=list(spec.args),
            env=self._merge_env(spec),
            cwd=spec.cwd,
            sampling_callback=sampling,
        )

    async def start_server(self, name: str) -> None:
        spec = self.specs.get(name)
        if spec is None:
            raise KeyError(f"unknown server: {name}")
        if not spec.enabled:
            return
        async with self._lock:
            old = self.adapters.pop(name, None)
            if old is not None:
                await old.stop()
            ad = self._make_adapter(spec)
            await ad.start()
            self.adapters[name] = ad
            logger.info("MCP server started: %s", name)

    async def stop_server(self, name: str) -> None:
        async with self._lock:
            ad = self.adapters.pop(name, None)
            if ad is not None:
                await ad.stop()
                logger.info("MCP server stopped: %s", name)

    async def restart_server(self, name: str) -> None:
        await self.start_server(name)

    async def start_enabled(self) -> None:
        for name, spec in self.specs.items():
            if spec.enabled:
                try:
                    await self.start_server(name)
                except Exception as e:  # noqa: BLE001
                    logger.exception("failed to start %s: %s", name, e)

    async def stop_all(self) -> None:
        async with self._lock:
            for name, ad in list(self.adapters.items()):
                try:
                    await ad.stop()
                except Exception as e:  # noqa: BLE001
                    logger.exception("stop error %s: %s", name, e)
            self.adapters.clear()

    def status(self) -> list[ServerStatus]:
        out: list[ServerStatus] = []
        for name, spec in self.specs.items():
            running = name in self.adapters
            out.append(ServerStatus(name=name, enabled=spec.enabled, running=running, last_error=None))
        return out

    def get_adapter_map(self) -> dict[str, McpStdioClientAdapter]:
        return dict(self.adapters)
