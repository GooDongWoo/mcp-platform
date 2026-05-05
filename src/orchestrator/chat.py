"""Multi-round chat with optional MCP tools (OpenAI-shaped messages for Ollama)."""

from __future__ import annotations

import json
import logging
import uuid
from typing import Any

from clients.base import McpClientAdapter
from llm.base import LLMProvider, normalize_chat_response
from orchestrator.router import McpToolRouter, aggregate_openai_tools, extract_text_from_tool_result

logger = logging.getLogger(__name__)


def _append_assistant_for_history(provider_kind: str, raw: dict[str, Any], norm: dict[str, Any]) -> dict[str, Any]:
    """Build assistant message dict to append to chat history."""
    if provider_kind == "openai":
        msg = (raw.get("choices") or [{}])[0].get("message") or {}
        return dict(msg)
    # native: normalize to OpenAI-like assistant message
    msg = norm.get("message") or {}
    out: dict[str, Any] = {"role": "assistant", "content": msg.get("content") or ""}
    if msg.get("tool_calls"):
        out["tool_calls"] = msg["tool_calls"]
    return out


def _extract_tool_calls_from_assistant(msg: dict[str, Any]) -> list[dict[str, Any]]:
    tcs = msg.get("tool_calls")
    if not tcs:
        return []
    out: list[dict[str, Any]] = []
    for tc in tcs:
        if isinstance(tc, dict):
            fn = tc.get("function") or {}
            out.append(
                {
                    "id": tc.get("id") or str(uuid.uuid4()),
                    "type": tc.get("type") or "function",
                    "function": {
                        "name": fn.get("name"),
                        "arguments": fn.get("arguments") or "{}",
                    },
                }
            )
    return [x for x in out if x["function"].get("name")]


async def run_chat_with_tools(
    *,
    llm: LLMProvider,
    provider_kind: str,
    adapters: dict[str, McpClientAdapter],
    model: str,
    user_message: str,
    system_prompt: str | None = None,
    use_mcp_tools: bool = False,
    only_servers: set[str] | None = None,
    max_rounds: int = 8,
    temperature: float | None = None,
) -> dict[str, Any]:
    messages: list[dict[str, Any]] = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": user_message})

    openai_tools: list[dict[str, Any]] = []
    name_map: dict[str, tuple[str, str]] = {}
    adapters_list = list(adapters.values())
    if use_mcp_tools:
        openai_tools, name_map = await aggregate_openai_tools(adapters_list, only_servers=only_servers)
    router = McpToolRouter(adapters, name_map)

    transcript: list[dict[str, Any]] = list(messages)

    for round_i in range(max_rounds):
        logger.debug("chat round %s", round_i)
        raw = await llm.chat(
            model=model,
            messages=transcript,
            tools=openai_tools if openai_tools else None,
            temperature=temperature,
        )
        norm = normalize_chat_response(provider_kind, raw)
        assistant_msg = _append_assistant_for_history(provider_kind, raw, norm)
        transcript.append(assistant_msg)

        tool_calls = _extract_tool_calls_from_assistant(assistant_msg)
        if not tool_calls:
            return {
                "model": model,
                "assistant": assistant_msg,
                "transcript": transcript,
                "rounds": round_i + 1,
                "tools_enabled": bool(openai_tools),
            }

        for tc in tool_calls:
            fn = tc["function"]
            name = fn["name"]
            args_raw = fn.get("arguments") or "{}"
            try:
                args = json.loads(args_raw) if isinstance(args_raw, str) else dict(args_raw)
            except json.JSONDecodeError:
                args = {"_raw": args_raw}
            try:
                result = await router.dispatch_tool_call(name, args)
                tool_text = extract_text_from_tool_result(result)
            except Exception as e:  # noqa: BLE001
                logger.exception("tool call failed: %s", e)
                tool_text = f"[tool error] {e}"
            transcript.append(
                {
                    "role": "tool",
                    "tool_call_id": tc["id"],
                    "content": tool_text,
                }
            )

    return {
        "model": model,
        "assistant": transcript[-1] if transcript else {},
        "transcript": transcript,
        "rounds": max_rounds,
        "tools_enabled": bool(openai_tools),
        "stopped_reason": "max_rounds",
    }
