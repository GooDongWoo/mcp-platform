"""FastAPI: orchestrator REST API + mounted streamable HTTP MCP servers."""

from __future__ import annotations

import logging
from contextlib import AsyncExitStack, asynccontextmanager

from orchestrator.logging_config import configure_logging
from pathlib import Path
from typing import Any

from app_settings import get_settings
from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field
from llm.factory import create_llm_provider
from orchestrator.chat import run_chat_with_tools
from orchestrator.manager import McpOrchestratorManager
from orchestrator.registry import load_model_aliases, resolve_model_name
from servers.echo_server import mcp as echo_mcp
from servers.math_server import mcp as math_mcp

logger = logging.getLogger(__name__)

math_mcp.settings.streamable_http_path = "/"
echo_mcp.settings.streamable_http_path = "/"


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    configure_logging(level=logging.INFO, json_style=settings.log_json)
    manager = McpOrchestratorManager.from_settings(settings)
    app.state.manager = manager
    app.state.settings = settings
    await manager.start_enabled()
    try:
        async with AsyncExitStack() as stack:
            await stack.enter_async_context(math_mcp.session_manager.run())
            await stack.enter_async_context(echo_mcp.session_manager.run())
            yield
    finally:
        await manager.stop_all()


app = FastAPI(title="MCP Local Orchestrator", lifespan=lifespan)
app.mount("/mcp/math", math_mcp.streamable_http_app())
app.mount("/mcp/echo", echo_mcp.streamable_http_app())


class ChatRequest(BaseModel):
    message: str = Field(..., description="User message")
    model: str | None = Field(None, description="Ollama model name or alias")
    use_mcp_tools: bool = False
    mcp_servers: list[str] | None = Field(
        None,
        description="Subset of MCP server names; default = all running",
    )
    system: str | None = None
    temperature: float | None = None


@app.get("/health")
async def health() -> dict[str, Any]:
    settings = get_settings()
    llm = create_llm_provider(settings.ollama_base_url, settings.ollama_provider)
    ok = await llm.healthcheck()
    return {"status": "ok" if ok else "degraded", "ollama_reachable": ok}


@app.get("/api/models")
async def api_models() -> dict[str, Any]:
    settings = get_settings()
    llm = create_llm_provider(settings.ollama_base_url, settings.ollama_provider)
    try:
        models = await llm.list_models()
    except Exception as e:  # noqa: BLE001
        raise HTTPException(status_code=502, detail=f"ollama error: {e}") from e
    aliases = load_model_aliases(Path(settings.models_config_path))
    return {"models": models, "aliases": aliases, "default": settings.ollama_default_model}


@app.post("/api/chat")
async def api_chat(req: ChatRequest, request: Request) -> dict[str, Any]:
    settings: Any = request.app.state.settings
    manager: McpOrchestratorManager = request.app.state.manager
    aliases = load_model_aliases(Path(settings.models_config_path))
    model = resolve_model_name(req.model, settings.ollama_default_model, aliases)
    llm = create_llm_provider(settings.ollama_base_url, settings.ollama_provider)
    try:
        available = await llm.list_models()
    except Exception as e:  # noqa: BLE001
        raise HTTPException(status_code=502, detail=f"ollama error: {e}") from e
    if model not in available:
        raise HTTPException(
            status_code=400,
            detail=f"model {model!r} not found in Ollama tags; available sample: {available[:10]}",
        )

    only = set(req.mcp_servers) if req.mcp_servers else None
    adapters = manager.get_adapter_map()
    try:
        result = await run_chat_with_tools(
            llm=llm,
            provider_kind=settings.ollama_provider.lower(),
            adapters=adapters,
            model=model,
            user_message=req.message,
            system_prompt=req.system,
            use_mcp_tools=req.use_mcp_tools,
            only_servers=only,
            max_rounds=settings.mcp_tool_loop_max_rounds,
            temperature=req.temperature,
        )
    except Exception as e:  # noqa: BLE001
        logger.exception("chat failed")
        raise HTTPException(status_code=500, detail=str(e)) from e
    return result


@app.get("/api/orchestrator/status")
async def orchestrator_status(request: Request) -> dict[str, Any]:
    manager: McpOrchestratorManager = request.app.state.manager
    return {"servers": [s.__dict__ for s in manager.status()]}


@app.post("/api/orchestrator/servers/{name}/restart")
async def orchestrator_restart(name: str, request: Request) -> dict[str, Any]:
    manager: McpOrchestratorManager = request.app.state.manager
    try:
        await manager.restart_server(name)
    except KeyError as e:
        raise HTTPException(status_code=404, detail=str(e)) from e
    except Exception as e:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=str(e)) from e
    return {"restarted": name, "servers": [s.__dict__ for s in manager.status()]}
