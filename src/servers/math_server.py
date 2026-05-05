"""Math MCP tools (shared FastMCP instance for stdio + HTTP mount)."""

from __future__ import annotations

from mcp.server.fastmcp import FastMCP

mcp = FastMCP("Math", json_response=True, stateless_http=True)


@mcp.tool()
def add(a: int, b: int) -> int:
    """Add two integers."""
    return a + b


@mcp.tool()
def multiply(a: int, b: int) -> int:
    """Multiply two integers."""
    return a * b
