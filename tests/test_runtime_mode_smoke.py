#!/usr/bin/env python3
"""Smoke coverage for the immutable runtime mode seam."""

import pytest

from runtime_mode import (
    RuntimeMode,
    RuntimeModeType,
    get_runtime_mode,
    get_runtime_mode_operator_snapshot,
    initialize_runtime_mode,
    reset_runtime_mode_for_testing,
)


@pytest.fixture(autouse=True)
def clear_runtime_mode():
    reset_runtime_mode_for_testing(None)
    yield
    reset_runtime_mode_for_testing(None)


def test_runtime_mode_smoke_initialization_exposes_operator_snapshot():
    mode = RuntimeMode.create_paper_trading(operator_initials="KO")

    initialize_runtime_mode(mode)

    assert get_runtime_mode() == mode
    assert get_runtime_mode().mode_type == RuntimeModeType.PAPER_TRADING

    snapshot = get_runtime_mode_operator_snapshot()
    assert snapshot == {
        "mode": "PAPER_TRADING",
        "set_at_utc": mode.set_at_utc,
        "operator_initials": "KO",
        "reason": "Paper trading mode enabled",
        "is_disabled": False,
        "is_paper_trading": True,
        "is_live_trading": False,
    }


def test_runtime_mode_smoke_defaults_operator_to_system():
    mode = RuntimeMode.create_live_trading()

    initialize_runtime_mode(mode)

    snapshot = get_runtime_mode_operator_snapshot()
    assert snapshot["mode"] == "LIVE_TRADING"
    assert snapshot["operator_initials"] == "SYSTEM"
    assert snapshot["is_live_trading"] is True


def test_runtime_mode_smoke_rejects_reinitialization():
    initialize_runtime_mode(RuntimeMode.create_disabled())

    with pytest.raises(RuntimeError, match="already initialized"):
        initialize_runtime_mode(RuntimeMode.create_live_trading(operator_initials="AB"))


def test_runtime_mode_smoke_snapshot_requires_initialization():
    with pytest.raises(RuntimeError, match="not initialized"):
        get_runtime_mode_operator_snapshot()
