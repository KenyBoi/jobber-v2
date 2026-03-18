#!/usr/bin/env python3
"""
Retired legacy result-sync helper.

The old workflow that synced Hatchet results back into A2A task JSON is no
longer part of the active build. Completion state is tracked through the
canonical Supabase control plane plus post-job audit checks.
"""

from __future__ import annotations

import logging
import sys
from typing import Any

logger = logging.getLogger("sync_hatchet_results")


class LegacyResultSyncRetiredError(RuntimeError):
    """Raised when legacy result-sync helpers are invoked."""


def _retired_error(symbol: str) -> LegacyResultSyncRetiredError:
    return LegacyResultSyncRetiredError(
        f"{symbol} is retired. Use canonical Supabase job state plus "
        "post-job audit instead of syncing results back into A2A JSON."
    )


def fetch_completed_runs(*args: Any, **kwargs: Any) -> list[Any]:
    raise _retired_error("fetch_completed_runs")


def sync_to_a2a_pool(*args: Any, **kwargs: Any) -> bool:
    raise _retired_error("sync_to_a2a_pool")


def save_result_file(*args: Any, **kwargs: Any) -> None:
    raise _retired_error("save_result_file")


def create_batch_pr(*args: Any, **kwargs: Any) -> str | None:
    raise _retired_error("create_batch_pr")


def main(argv: list[str] | None = None) -> int:
    logger.error(
        "sync_hatchet_results.py is retired. Use canonical Supabase job state "
        "plus post-job audit instead of syncing results back into A2A JSON."
    )
    return 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
