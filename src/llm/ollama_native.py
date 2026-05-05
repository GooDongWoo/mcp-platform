"""Ollama native HTTP API (/api/chat)."""

from __future__ import annotations

from typing import Any

import httpx

from llm.base import LLMProvider


class OllamaNativeProvider(LLMProvider):
    def __init__(self, base_url: str, timeout: float = 120.0) -> None:
        self._base = base_url.rstrip("/")
        self._timeout = timeout

    async def healthcheck(self) -> bool:
        try:
            async with httpx.AsyncClient(timeout=self._timeout) as client:
                r = await client.get(f"{self._base}/api/tags")
                return r.status_code == 200
        except httpx.HTTPError:
            return False

    async def list_models(self) -> list[str]:
        async with httpx.AsyncClient(timeout=self._timeout) as client:
            r = await client.get(f"{self._base}/api/tags")
            r.raise_for_status()
            payload = r.json()
            models = payload.get("models") or []
            return [m["name"] for m in models if "name" in m]

    async def chat(
        self,
        *,
        model: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        temperature: float | None = None,
    ) -> dict[str, Any]:
        # Native API uses {model, messages, stream, tools?, options?}
        body: dict[str, Any] = {"model": model, "messages": messages, "stream": False}
        if tools:
            body["tools"] = tools
        if temperature is not None:
            body["options"] = {"temperature": temperature}
        async with httpx.AsyncClient(timeout=self._timeout) as client:
            r = await client.post(f"{self._base}/api/chat", json=body)
            r.raise_for_status()
            return r.json()
