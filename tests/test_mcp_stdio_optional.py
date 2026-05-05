from __future__ import annotations

import os
import sys

import pytest

pytestmark = pytest.mark.skipif(
    os.environ.get("RUN_MCP_STDIO_INTEGRATION") != "1",
    reason="Set RUN_MCP_STDIO_INTEGRATION=1 to run (spawns subprocess + needs Ollama for sampling if used).",
)


@pytest.mark.asyncio
async def test_stdio_client_session_initialize():
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    cmd = sys.executable
    args = ["-m", "servers.math_stdio"]
    params = StdioServerParameters(command=cmd, args=args, env={**os.environ})
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            tools = await session.list_tools()
            names = [t.name for t in tools.tools]
            assert "add" in names
