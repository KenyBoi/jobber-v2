from __future__ import annotations

import json
from pathlib import Path

import pytest

from ledgers.confidence.setup01_evidence_pipeline import (
    SETUP_CODE,
    append_evidence_bundle,
    assemble_setup01_evidence,
    select_best_trade_match,
)


def _snapshot_payload() -> dict:
    return {
        "snapshot_id": "snap-001",
        "position_id": "pos-001",
        "intent_id": "intent-001",
        "symbol": "MNQ",
        "timestamp": "2026-03-10T14:30:00Z",
        "strategy_name": "Setup01Momentum",
        "session_type": "RTH",
        "side": "BUY",
        "quantity": 1,
        "entry_price": 19400.25,
        "current_price": 19401.50,
        "indicator_positions": {"ema_cross": "LONG", "macd_histogram": 1.2},
        "derived_signals": {"breakout_bias": "LONG"},
        "market_features": {"atr_14": 120.5},
        "regime_features": {"volatility_regime": "expanding"},
        "model_snapshot": {"ensemble": 0.82},
        "meta": {"strategy_id": "setup01-momentum", "timeframe": "5m"},
    }


def _trade_payload(**overrides: object) -> dict:
    trade = {
        "trade_id": "trade-001",
        "position_id": "pos-001",
        "intent_id": "intent-001",
        "symbol": "MNQ",
        "side": "BUY",
        "contracts": 1,
        "entry_price": 19400.25,
        "exit_price": 19412.75,
        "entry_time": "2026-03-10T14:30:30Z",
        "exit_time": "2026-03-10T14:42:30Z",
        "pnl": 12.5,
        "exit_reason": "TP",
    }
    trade.update(overrides)
    return trade


def test_assemble_setup01_evidence_without_trade_keeps_pending_label() -> None:
    bundle = assemble_setup01_evidence(_snapshot_payload())

    merged = bundle.merged_signal_snapshot
    event = bundle.setup_event
    journal = bundle.trade_journal
    label = bundle.label_export

    assert merged["setup_code"] == SETUP_CODE
    assert merged["setup_id"] == event["setup_id"] == journal["setup_id"] == label["setup_id"]
    assert merged["snapshot_id"] == event["snapshot_id"] == journal["snapshot_id"] == label["snapshot_id"]
    assert merged["training_status"] == "pending_label"
    assert event["status"] == "triggered"
    assert journal["event_type"] == "ENTRY_SIGNAL"
    assert journal["label_status"] == "pending_label"
    assert label["label_status"] == "pending_label"
    assert label["outcome_label"] is None
    assert label["entry_price"] == 19400.25


def test_assemble_setup01_evidence_with_trade_promotes_closed_trade_outputs() -> None:
    bundle = assemble_setup01_evidence(_snapshot_payload(), trade_record=_trade_payload())

    merged = bundle.merged_signal_snapshot
    event = bundle.setup_event
    journal = bundle.trade_journal
    label = bundle.label_export

    assert merged["training_status"] == "ready_for_export"
    assert merged["trade_id"] == "trade-001"
    assert event["status"] == "labeled"
    assert journal["event_type"] == "TRADE_CLOSED"
    assert journal["pnl"] == 12.5
    assert journal["exit_reason"] == "TP"
    assert label["trade_id"] == "trade-001"
    assert label["label_status"] == "ready_for_export"
    assert label["outcome_label"] == "PROFIT"
    assert label["trade_duration_seconds"] == 720.0
    assert label["exit_price"] == 19412.75


def test_select_best_trade_match_prefers_position_id_before_time_match() -> None:
    snapshot = _snapshot_payload()
    candidates = [
        _trade_payload(
            trade_id="trade-near-time",
            position_id="pos-other",
            intent_id="intent-other",
            entry_time="2026-03-10T14:30:05Z",
        ),
        _trade_payload(
            trade_id="trade-position-match",
            position_id="pos-001",
            intent_id="intent-other",
            entry_time="2026-03-10T14:35:00Z",
        ),
    ]

    matched = select_best_trade_match(snapshot, candidates)

    assert matched is not None
    assert matched["trade_id"] == "trade-position-match"


def test_assemble_setup01_evidence_fails_closed_without_strategy_provenance() -> None:
    snapshot = _snapshot_payload()
    snapshot.pop("strategy_name")
    snapshot["meta"] = {}

    with pytest.raises(ValueError, match="strategy_name or meta.strategy_id"):
        assemble_setup01_evidence(snapshot)


def test_append_evidence_bundle_writes_four_jsonl_outputs(tmp_path: Path) -> None:
    bundle = assemble_setup01_evidence(_snapshot_payload(), trade_record=_trade_payload())
    written_paths = append_evidence_bundle(bundle, root=tmp_path)

    assert set(written_paths) == {
        "merged_signal_snapshot",
        "setup_event",
        "trade_journal",
        "label_export",
    }

    for path in written_paths.values():
        assert path.exists()
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        assert len(rows) == 1
