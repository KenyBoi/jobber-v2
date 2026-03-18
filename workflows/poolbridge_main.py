#!/usr/bin/env python3
"""
Retired poolbridge service entrypoint.

The hybrid A2A/poolbridge control plane has been removed from the active build.
This file remains only as a fail-closed stub so any stale systemd unit or
manual invocation exits clearly instead of silently reviving the old path.
"""

from __future__ import annotations

import logging
import sys

logger = logging.getLogger("poolbridge_main")


class PoolBridgeRetiredError(RuntimeError):
    """Raised when archived poolbridge code is invoked from the current build."""


class GenerationConflictError(PoolBridgeRetiredError):
    """Legacy compatibility symbol retained for archived test imports."""


class GenerationMetadataError(PoolBridgeRetiredError):
    """Legacy compatibility symbol retained for archived test imports."""


class PoolBridgeGenerationManager:
    def __init__(self, *args, **kwargs) -> None:
        raise PoolBridgeRetiredError(
            "PoolBridgeGenerationManager is retired with the hybrid "
            "A2A/poolbridge control plane."
        )


class PoolTaskBridgeService:
    def __init__(self, *args, **kwargs) -> None:
        raise PoolBridgeRetiredError(
            "PoolTaskBridgeService is retired with the hybrid "
            "A2A/poolbridge control plane."
        )


def main(argv: list[str] | None = None) -> int:
    logger.error(
        "poolbridge_main.py is retired. Use the canonical Supabase control "
        "plane instead of the legacy A2A/poolbridge bridge."
    )
    return 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
