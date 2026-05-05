"""LLM provider abstraction for Ollama."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any


class LLMProvider(ABC):
    """Chat + model listing against Ollama (OpenAI-compatible or native API)."""

    @abstractmethod
    async def healthcheck(self) -> bool:
        """Return True if the runtime is reachable."""

    @abstractmethod
    async def list_models(self) -> list[str]:
        """Return installed model names."""

    @abstractmethod
    async def chat(
        self,
        *,
        model: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        temperature: float | None = None,
    ) -> dict[str, Any]:
        """Return raw JSON response from the backend (OpenAI-shaped or normalized)."""


def normalize_chat_response(provider_kind: str, data: dict[str, Any]) -> dict[str, Any]:
    """Normalize provider response to a common shape for the orchestrator."""
    if provider_kind == "openai":
        return {
            "id": data.get("id"),
            "model": data.get("model"),
            "message": (data.get("choices") or [{}])[0].get("message") or {},
            "finish_reason": (data.get("choices") or [{}])[0].get("finish_reason"),
            "raw": data,
        }
    # native: map message from data["message"] if present
    msg = data.get("message")
    if msg is None:
        return {"message": {}, "finish_reason": data.get("done_reason"), "raw": data}
    content = msg.get("content", "")
    tool_calls = msg.get("tool_calls")
    out_msg: dict[str, Any] = {"role": "assistant", "content": content}
    if tool_calls:
        out_msg["tool_calls"] = tool_calls
    return {
        "message": out_msg,
        "finish_reason": "tool_calls" if tool_calls else ("stop" if data.get("done") else None),
        "raw": data,
    }
