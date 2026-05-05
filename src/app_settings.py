"""Application settings (env + defaults)."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    ollama_base_url: str = Field(default="http://127.0.0.1:11434", alias="OLLAMA_BASE_URL")
    ollama_provider: str = Field(default="openai", alias="OLLAMA_PROVIDER")  # openai | native
    ollama_default_model: str = Field(default="llama3.2", alias="OLLAMA_DEFAULT_MODEL")

    servers_config_path: Path = Field(
        default_factory=lambda: Path("config/servers.yaml"),
        alias="SERVERS_CONFIG_PATH",
    )
    models_config_path: Path = Field(
        default_factory=lambda: Path("config/models.yaml"),
        alias="MODELS_CONFIG_PATH",
    )

    mcp_tool_loop_max_rounds: int = Field(default=8, alias="MCP_TOOL_LOOP_MAX_ROUNDS")
    log_json: bool = Field(default=False, alias="LOG_JSON")


@lru_cache
def get_settings() -> Settings:
    return Settings()


def clear_settings_cache() -> None:
    get_settings.cache_clear()
