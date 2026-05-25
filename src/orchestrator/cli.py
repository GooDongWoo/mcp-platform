"""CLI entrypoints (Typer)."""

from __future__ import annotations

import os
from pathlib import Path

import typer
import uvicorn
import logging

from orchestrator.logging_config import configure_logging

app = typer.Typer(no_args_is_help=True)


def main() -> None:
    """Console script entrypoint."""
    app()


@app.command("run-http")
def run_http(
    host: str = typer.Option("127.0.0.1", help="Bind host"),
    port: int = typer.Option(8000, help="Bind port"),
    reload: bool = typer.Option(False, help="Uvicorn reload"),
) -> None:
    """Run FastAPI (orchestrator API + MCP streamable HTTP mounts)."""
    configure_logging(level=logging.INFO)
    here = Path(__file__).resolve().parent
    root = next((p for p in [here, *here.parents] if (p / "pyproject.toml").is_file()), None)
    if root is not None:
        os.chdir(root)
    uvicorn.run("api.app:app", host=host, port=port, reload=reload, factory=False)


if __name__ == "__main__":
    main()
