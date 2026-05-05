"""stdio MCP client adapter wrapping ClientSession."""

from __future__ import annotations

from contextlib import AsyncExitStack
from typing import Any

import mcp.types as types
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from pydantic import AnyUrl


class McpStdioClientAdapter:
    def __init__(
        self,
        server_name: str,
        command: str,
        args: list[str],
        env: dict[str, str] | None = None,
        cwd: str | None = None,
        sampling_callback=None,
    ) -> None:
        self._name = server_name
        self._params = StdioServerParameters(command=command, args=args, env=env, cwd=cwd)
        self._sampling_callback = sampling_callback
        self._stack: AsyncExitStack | None = None
        self._session: ClientSession | None = None

    @property
    def server_name(self) -> str:
        return self._name

    async def start(self) -> None:
        if self._session is not None:
            return
        self._stack = AsyncExitStack()
        read, write = await self._stack.enter_async_context(stdio_client(self._params))
        session = await self._stack.enter_async_context(
            ClientSession(read, write, sampling_callback=self._sampling_callback)
        )
        await session.initialize()
        self._session = session

    async def stop(self) -> None:
        if self._stack is not None:
            await self._stack.aclose()
        self._stack = None
        self._session = None

    def _require_session(self) -> ClientSession:
        if self._session is None:
            raise RuntimeError(f"MCP client {self._name!r} is not started")
        return self._session

    async def list_tools(self) -> list[types.Tool]:
        s = self._require_session()
        res = await s.list_tools()
        return list(res.tools)

    async def call_tool(self, name: str, arguments: dict[str, Any] | None) -> types.CallToolResult:
        s = self._require_session()
        return await s.call_tool(name, arguments=arguments or {})

    async def list_resources(self) -> list[types.Resource]:
        s = self._require_session()
        res = await s.list_resources()
        return list(res.resources)

    async def read_resource(self, uri: Any) -> types.ReadResourceResult:
        s = self._require_session()
        u = uri if isinstance(uri, AnyUrl) else AnyUrl(str(uri))
        return await s.read_resource(u)

    async def list_prompts(self) -> list[types.Prompt]:
        s = self._require_session()
        res = await s.list_prompts()
        return list(res.prompts)

    async def get_prompt(self, name: str, arguments: dict[str, str] | None) -> types.GetPromptResult:
        s = self._require_session()
        return await s.get_prompt(name, arguments=arguments)
