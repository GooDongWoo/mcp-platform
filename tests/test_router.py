from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock

import pytest

import mcp.types as types
from orchestrator.router import McpToolRouter, aggregate_openai_tools, extract_text_from_tool_result, prefixed_tool_name


def test_prefixed_tool_name() -> None:
    assert prefixed_tool_name("math", "add") == "math__add"
    assert prefixed_tool_name("my-server", "add") == "my_server__add"


@pytest.mark.asyncio
async def test_aggregate_and_dispatch() -> None:
    tool = types.Tool(
        name="add",
        description="add",
        inputSchema={"type": "object", "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}}},
    )
    ad = MagicMock()
    ad.server_name = "math"
    ad.list_tools = AsyncMock(return_value=[tool])
    ad.call_tool = AsyncMock(
        return_value=types.CallToolResult(
            content=[types.TextContent(type="text", text="3")],
            structuredContent={"result": 3},
        )
    )

    otools, mapping = await aggregate_openai_tools([ad])
    assert any(t["function"]["name"] == "math__add" for t in otools)
    assert mapping["math__add"] == ("math", "add")

    router = McpToolRouter({"math": ad}, mapping)
    res = await router.dispatch_tool_call("math__add", {"a": 1, "b": 2})
    text = extract_text_from_tool_result(res)
    assert "3" in text
    ad.call_tool.assert_awaited_once()
