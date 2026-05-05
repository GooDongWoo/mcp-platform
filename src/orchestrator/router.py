"""Route tool calls across MCP client adapters."""

from __future__ import annotations

import json
import logging
import re
from typing import Any

import mcp.types as types

from clients.base import McpClientAdapter

logger = logging.getLogger(__name__)


def prefixed_tool_name(server: str, tool: str) -> str:
    safe_server = re.sub(r"[^a-zA-Z0-9_]", "_", server)
    return f"{safe_server}__{tool}"


async def aggregate_openai_tools(
    adapters: list[McpClientAdapter],
    only_servers: set[str] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, tuple[str, str]]]:
    openai_tools: list[dict[str, Any]] = []
    mapping: dict[str, tuple[str, str]] = {}

    for ad in adapters:
        if only_servers is not None and ad.server_name not in only_servers:
            continue
        try:
            tools = await ad.list_tools()
        except Exception as e:  # noqa: BLE001
            logger.exception("list_tools failed for %s: %s", ad.server_name, e)
            continue
        for t in tools:
            pname = prefixed_tool_name(ad.server_name, t.name)
            mapping[pname] = (ad.server_name, t.name)
            input_schema = t.inputSchema or {"type": "object", "properties": {}}
            openai_tools.append(
                {
                    "type": "function",
                    "function": {
                        "name": pname,
                        "description": t.description or "",
                        "parameters": input_schema,
                    },
                }
            )
    return openai_tools, mapping


class McpToolRouter:
    def __init__(
        self,
        adapters: dict[str, McpClientAdapter],
        prefixed_name_map: dict[str, tuple[str, str]] | None = None,
    ) -> None:
        self._adapters = adapters
        self._prefixed_name_map = prefixed_name_map or {}

    def adapter(self, server: str) -> McpClientAdapter:
        if server not in self._adapters:
            raise KeyError(f"unknown MCP server: {server}")
        return self._adapters[server]

    async def dispatch_tool_call(self, prefixed_name: str, arguments: dict[str, Any]) -> types.CallToolResult:
        mapped = self._prefixed_name_map.get(prefixed_name)
        if mapped is not None:
            server, tool = mapped
            ad = self.adapter(server)
            return await ad.call_tool(tool, arguments)
        if len(self._adapters) == 1:
            only = next(iter(self._adapters.values()))
            return await only.call_tool(prefixed_name, arguments)
        raise ValueError(f"unknown tool name: {prefixed_name!r}")


def extract_text_from_tool_result(result: types.CallToolResult) -> str:
    parts: list[str] = []
    for c in result.content:
        if isinstance(c, types.TextContent):
            parts.append(c.text)
        else:
            parts.append(str(c))
    if result.structuredContent is not None:
        parts.append(json.dumps(result.structuredContent, ensure_ascii=False))
    return "\n".join(parts).strip()
