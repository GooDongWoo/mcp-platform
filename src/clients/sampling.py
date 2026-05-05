"""Bridge MCP server sampling requests to Ollama."""

from __future__ import annotations

import json
import logging
from typing import TYPE_CHECKING, Any

import mcp.types as types
from mcp.shared.context import RequestContext

from llm.base import LLMProvider, normalize_chat_response

if TYPE_CHECKING:
    from mcp import ClientSession

logger = logging.getLogger(__name__)


def build_sampling_callback(llm: LLMProvider, provider_kind: str, default_model: str):
    async def handle_sampling_message(
        context: RequestContext[ClientSession, None],
        params: types.CreateMessageRequestParams,
    ) -> types.CreateMessageResult:
        model = params.model or default_model
        messages: list[dict[str, Any]] = []
        for m in params.messages:
            role = m.role
            content = m.content
            if isinstance(content, types.TextContent):
                messages.append({"role": role, "content": content.text})
            else:
                messages.append({"role": role, "content": str(content)})

        data = await llm.chat(model=model, messages=messages, temperature=None)
        norm = normalize_chat_response(provider_kind, data)
        msg = norm.get("message") or {}
        text = msg.get("content") or ""
        tool_calls = msg.get("tool_calls")

        if tool_calls:
            # Best-effort mapping for MCP sampling
            tc = tool_calls[0] if isinstance(tool_calls, list) else tool_calls
            if isinstance(tc, dict):
                fn = tc.get("function") or {}
                name = fn.get("name") or "tool"
                args_s = fn.get("arguments") or "{}"
                try:
                    args_obj = json.loads(args_s) if isinstance(args_s, str) else args_s
                except json.JSONDecodeError:
                    args_obj = {"raw": args_s}
                return types.CreateMessageResult(
                    role="assistant",
                    content=types.TextContent(type="text", text=json.dumps({"name": name, "arguments": args_obj})),
                    model=model,
                    stopReason="toolUse",
                )

        return types.CreateMessageResult(
            role="assistant",
            content=types.TextContent(type="text", text=str(text)),
            model=model,
            stopReason="endTurn",
        )

    return handle_sampling_message
