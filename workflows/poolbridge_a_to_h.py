#!/usr/bin/env python3
"""
Retired A2A -> Hatchet bridge entrypoint.

The active control plane is canonical Supabase coordination plus holding-file
fallbacks when Supabase is unavailable. The historical poolbridge
implementation has been archived to the desktop on 2026-03-07 and is no longer
part of the current build.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Any

logger = logging.getLogger("poolbridge_a_to_h")


class PoolBridgeRetiredError(RuntimeError):
    """Raised when archived poolbridge code is invoked from the current build."""


def _retired_error(symbol: str) -> PoolBridgeRetiredError:
    return PoolBridgeRetiredError(
        f"{symbol} is retired. Use the canonical Supabase control plane instead "
        "of the legacy A2A/poolbridge dispatch path."
    )


def _get_a2a_data_dir() -> Path:
    raise _retired_error("_get_a2a_data_dir")


class A2APoolClient:
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        raise _retired_error("A2APoolClient")


def _make_hatchet_client(*args: Any, **kwargs: Any) -> Any:
    raise _retired_error("_make_hatchet_client")


def create_hatchet_job(*args: Any, **kwargs: Any) -> str:
    raise _retired_error("create_hatchet_job")


def sync_task_to_hatchet(*args: Any, **kwargs: Any) -> dict[str, Any]:
    raise _retired_error("sync_task_to_hatchet")


def poll_and_sync(*args: Any, **kwargs: Any) -> dict[str, Any]:
    raise _retired_error("poll_and_sync")


def main(argv: list[str] | None = None) -> int:
    logger.error(
        "poolbridge_a_to_h.py is retired. Use the canonical Supabase control "
        "plane instead of the legacy A2A/poolbridge dispatch path."
    )
    return 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
