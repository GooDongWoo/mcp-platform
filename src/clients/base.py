"""MCP client adapter interface."""

from __future__ import annotations

from typing import Any, Protocol

import mcp.types as types


class McpClientAdapter(Protocol):
    """Minimal surface used by the orchestrator router."""

    @property
    def server_name(self) -> str: ...

    async def list_tools(self) -> list[types.Tool]: ...

    async def call_tool(self, name: str, arguments: dict[str, Any] | None) -> types.CallToolResult: ...

    async def list_resources(self) -> list[types.Resource]: ...

    async def read_resource(self, uri: Any) -> types.ReadResourceResult: ...

    async def list_prompts(self) -> list[types.Prompt]: ...

    async def get_prompt(self, name: str, arguments: dict[str, str] | None) -> types.GetPromptResult: ...
