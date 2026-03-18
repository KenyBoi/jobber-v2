from __future__ import annotations

import importlib
import json
from pathlib import Path


def test_symbol_policy_rejects_micro_analysis_symbols() -> None:
    policy = importlib.import_module("services.data_hub.symbol_policy")

    assert policy.parse_canonical_analysis_symbols("NQ,CL,GC,ES") == ["NQ", "CL", "GC", "ES"]
    assert policy.extract_futures_root_symbol("NQM26") == "NQ"
    assert policy.extract_futures_root_symbol("CLJ26") == "CL"
    assert policy.extract_futures_root_symbol("MNQU26") == "MNQ"
    assert policy.canonicalize_market_data_symbol("NQM26") == "NQ"
    assert policy.canonicalize_market_data_symbol("CLJ26") == "CL"
    assert policy.canonicalize_market_data_symbol("MNQU26") == "NQ"

    try:
        policy.parse_canonical_analysis_symbols("MNQ")
    except ValueError as error:
        assert "Unsupported analysis symbol 'MNQ'" in str(error)
    else:
        raise AssertionError("Expected MNQ to be rejected as an analysis symbol")


def test_setup01_market_policy_declares_initial_lane_symbols() -> None:
    policy = importlib.import_module("services.data_hub.symbol_policy")

    setup_policy = policy.get_market_universe_policy("setup_01")

    assert setup_policy.analysis_symbols == ("NQ", "CL", "GC", "ES")
    assert setup_policy.trade_symbols == ("MNQ", "MCL", "MGC", "MES")
    assert setup_policy.analysis_to_trade == {
        "NQ": "MNQ",
        "CL": "MCL",
        "GC": "MGC",
        "ES": "MES",
    }


def test_datahub_strategy_cycle_only_triggers_for_fresh_symbols(tmp_path) -> None:
    cycle = importlib.import_module("tools.datahub_strategy_cycle")

    datahub_root = tmp_path / "ticks"
    symbol_dir = datahub_root / "NQ"
    symbol_dir.mkdir(parents=True, exist_ok=True)
    parquet_file = symbol_dir / "2026-03-13.parquet"
    parquet_file.write_bytes(b"test")

    state = {"symbols": {}}
    ready = cycle._symbols_requiring_cycle(
        symbols=["NQ"],
        datahub_root=datahub_root,
        state=state,
        cooldown_seconds=0,
        now_epoch_seconds=1_800_000_000.0,
    )
    assert [entry.symbol for entry in ready] == ["NQ"]

    state["symbols"]["NQ"] = {
        "latest_file": str(parquet_file),
        "latest_mtime_ns": parquet_file.stat().st_mtime_ns,
        "last_completed_at_epoch": 1_800_000_000.0,
    }
    ready_again = cycle._symbols_requiring_cycle(
        symbols=["NQ"],
        datahub_root=datahub_root,
        state=state,
        cooldown_seconds=900,
        now_epoch_seconds=1_800_000_100.0,
    )
    assert ready_again == []


def test_run_canonical_strategy_build_rejects_micro_symbols() -> None:
    tool_module = importlib.import_module("tools.run_canonical_strategy_build")

    try:
        tool_module.main(["--symbols", "MNQ"])
    except ValueError as error:
        assert "Unsupported analysis symbol 'MNQ'" in str(error)
    else:
        raise AssertionError("Expected MNQ to be rejected by canonical builder")
