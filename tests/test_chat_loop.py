from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock

import mcp.types as types
import pytest

from orchestrator.chat import run_chat_with_tools


class FakeLLM:
    def __init__(self, responses: list[dict]) -> None:
        self._responses = list(responses)
        self.calls = 0

    async def chat(self, **kwargs):
        self.calls += 1
        return self._responses.pop(0)


@pytest.mark.asyncio
async def test_chat_no_tools():
    llm = FakeLLM(
        [
            {
                "choices": [
                    {
                        "message": {"role": "assistant", "content": "hello"},
                        "finish_reason": "stop",
                    }
                ]
            }
        ]
    )
    ad = MagicMock()
    ad.server_name = "math"
    out = await run_chat_with_tools(
        llm=llm,
        provider_kind="openai",
        adapters={"math": ad},
        model="m",
        user_message="hi",
        use_mcp_tools=False,
        max_rounds=3,
    )
    assert "hello" in (out["assistant"].get("content") or "")


@pytest.mark.asyncio
async def test_chat_with_one_tool_round():
    llm = FakeLLM(
        [
            {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": "",
                            "tool_calls": [
                                {
                                    "id": "call_1",
                                    "type": "function",
                                    "function": {"name": "math__add", "arguments": '{"a":1,"b":2}'},
                                }
                            ],
                        },
                        "finish_reason": "tool_calls",
                    }
                ]
            },
            {
                "choices": [
                    {
                        "message": {"role": "assistant", "content": "done"},
                        "finish_reason": "stop",
                    }
                ]
            },
        ]
    )
    ad = MagicMock()
    ad.server_name = "math"
    ad.list_tools = AsyncMock(
        return_value=[
            types.Tool(
                name="add",
                description="add",
                inputSchema={"type": "object", "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}}},
            )
        ]
    )
    ad.call_tool = AsyncMock(
        return_value=types.CallToolResult(
            content=[types.TextContent(type="text", text="3")],
        )
    )

    out = await run_chat_with_tools(
        llm=llm,
        provider_kind="openai",
        adapters={"math": ad},
        model="m",
        user_message="add",
        use_mcp_tools=True,
        max_rounds=4,
    )
    assert out["assistant"].get("content") == "done"
    ad.call_tool.assert_awaited()
