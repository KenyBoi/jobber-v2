#!/usr/bin/env python3
"""Retired launcher for the former a2a-local-poller entrypoint."""

from __future__ import annotations

import logging
import os
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def main() -> None:
    logging.basicConfig(
        level=os.environ.get("LOG_LEVEL", "INFO"),
        format="[%(asctime)s] a2a-local-poller - %(levelname)s: %(message)s",
    )
    logger = logging.getLogger("a2a-local-poller")
    logger.error(
        "a2a_local_poller.py is retired. Use the canonical Supabase control plane instead of A2A/poolbridge dispatch."
    )
    raise SystemExit(1)


if __name__ == "__main__":
    main()
