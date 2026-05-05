"""Run Echo MCP server over stdio (for orchestrator subprocess)."""

from __future__ import annotations

from servers.echo_server import mcp

if __name__ == "__main__":
    mcp.run()
