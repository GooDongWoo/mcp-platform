"""Echo MCP tools."""

from __future__ import annotations

from mcp.server.fastmcp import FastMCP

mcp = FastMCP("Echo", json_response=True, stateless_http=True)


@mcp.tool()
def echo_text(message: str) -> str:
    """Echo the given text back."""
    return message
