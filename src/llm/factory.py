"""Factory for LLM providers."""

from __future__ import annotations

from llm.base import LLMProvider
from llm.ollama_native import OllamaNativeProvider
from llm.ollama_openai import OllamaOpenAIProvider


def create_llm_provider(base_url: str, kind: str) -> LLMProvider:
    k = kind.lower().strip()
    if k in ("openai", "openai_compat", "compat"):
        return OllamaOpenAIProvider(base_url)
    if k in ("native", "ollama"):
        return OllamaNativeProvider(base_url)
    raise ValueError(f"Unknown OLLAMA_PROVIDER: {kind!r} (use 'openai' or 'native')")
