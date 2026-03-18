#!/usr/bin/env python3
"""
Retired Hatchet -> A2A bridge entrypoint.

The active control plane is canonical Supabase coordination plus holding-file
fallbacks when Supabase is unavailable. The historical poolbridge
implementation has been archived to the desktop on 2026-03-07 and is no longer
part of the current build.
"""

from __future__ import annotations

import logging
import sys
from typing import Any

logger = logging.getLogger("poolbridge_h_to_a")


class PoolBridgeRetiredError(RuntimeError):
    """Raised when archived poolbridge code is invoked from the current build."""


def _retired_error(symbol: str) -> PoolBridgeRetiredError:
    return PoolBridgeRetiredError(
        f"{symbol} is retired. Use the canonical Supabase control plane instead "
        "of the legacy A2A/poolbridge result-sync path."
    )


def _extract_task_run_payload(details: Any) -> dict[str, Any] | None:
    raise _retired_error("_extract_task_run_payload")


class PoolTask:
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        raise _retired_error("PoolTask")


class A2APoolClient:
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        raise _retired_error("A2APoolClient")


class HatchetJobSyncer:
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        raise _retired_error("HatchetJobSyncer")


def register_workflows(*args: Any, **kwargs: Any) -> None:
    raise _retired_error("register_workflows")


def main(argv: list[str] | None = None) -> int:
    logger.error(
        "poolbridge_h_to_a.py is retired. Use the canonical Supabase control "
        "plane instead of the legacy A2A/poolbridge result-sync path."
    )
    return 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
