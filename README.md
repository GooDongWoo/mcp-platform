# MCP Local Orchestrator

Ollama-backed orchestrator that manages multiple MCP servers over **stdio** (subprocess) and exposes MCP over **FastAPI** (streamable HTTP) for local tools.

## Setup

```bash
cd mcp-test
python -m venv .venv
.venv\Scripts\activate
pip install -e ".[dev]"
```

## Run

**HTTP MCP servers + orchestrator API** (default `http://127.0.0.1:8000`):

```bash
mcp-orch run-http --host 127.0.0.1 --port 8000
```

**Stdio MCP server** (spawned by orchestrator; manual test):

```bash
python -m servers.math_stdio
```

Environment:

- `OLLAMA_BASE_URL` — default `http://127.0.0.1:11434`
- `OLLAMA_PROVIDER` — `openai` (default) or `native`
- `OLLAMA_DEFAULT_MODEL` — fallback model name

## API

- `GET /health` — health
- `GET /api/models` — list Ollama models
- `POST /api/chat` — chat with optional MCP tool loop (`use_mcp_tools`, `mcp_servers`)
- `GET /api/orchestrator/status` — MCP connection status
- `POST /api/orchestrator/servers/{name}/restart` — restart one server connection
- MCP streamable HTTP: `/mcp/math`, `/mcp/echo` (path ends at server root; default MCP route is `/mcp` on the inner app — see SDK)

Configure servers in `config/servers.yaml`.

## Tests

```bash
pytest -q
# optional subprocess MCP smoke test:
set RUN_MCP_STDIO_INTEGRATION=1
pytest tests/test_mcp_stdio_optional.py -q
```
