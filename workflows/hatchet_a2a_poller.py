#!/usr/bin/env python3
"""
Retired Hatchet poller for the legacy A2A queue.

The current build dispatches canonical coordination jobs from Supabase. This
module is retained only as a fail-closed stub so stale references do not
silently reactivate the hybrid path.
"""

from __future__ import annotations

import logging
import sys

logger = logging.getLogger("hatchet_a2a_poller")


class A2APollerWorkflow:
    def __init__(self, *args, **kwargs) -> None:
        raise RuntimeError(
            "A2APollerWorkflow is retired. Use the canonical Supabase dispatch "
            "path instead of the legacy A2A poller."
        )


def main(argv: list[str] | None = None) -> int:
    logger.error(
        "hatchet_a2a_poller.py is retired. Use the canonical Supabase dispatch "
        "path instead of the legacy A2A poller."
    )
    return 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
