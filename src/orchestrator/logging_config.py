"""Central logging setup (optional JSON-ish key=value format)."""

from __future__ import annotations

import logging
import sys


def configure_logging(*, level: int = logging.INFO, json_style: bool = False) -> None:
    if json_style:
        fmt = "%(asctime)s %(levelname)s %(name)s %(message)s"
    else:
        fmt = "%(asctime)s %(levelname)s %(name)s %(message)s"
    logging.basicConfig(level=level, stream=sys.stderr, format=fmt)
