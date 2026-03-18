from datetime import datetime, timedelta, timezone

from telemetry_api import TelemetryCollector
from trade_expectation_tracker import TradeExpectationTracker


def test_trade_expectation_tracker_execution_quality_summary_separates_timing_and_fill_quality():
    tracker = TradeExpectationTracker(expiry_window_seconds=30.0)
    created_at = datetime(2026, 3, 14, 12, 0, tzinfo=timezone.utc)

    expectation_id = tracker.create_expectation(
        strategy_id="setup01_breakout",
        symbol="MNQ",
        side="BUY",
        contracts=2,
        intent_reason="SETUP01_LONG",
        expected_entry_price=21000.0,
        timestamp=created_at,
    )

    tracker.mark_submitted(
        expectation_id=expectation_id,
        order_id="ORD-1",
        timestamp=created_at + timedelta(milliseconds=120),
    )
    tracker.mark_filled(
        expectation_id=expectation_id,
        fill_price=21001.5,
        actual_fill_contracts=2,
        timestamp=created_at + timedelta(milliseconds=420),
    )

    summary = tracker.get_execution_quality_summary()

    assert summary["samples"] == 1
    assert summary["fill_rate"] == 1.0
    assert summary["timing_ms"]["signal_to_submit"]["avg"] == 120.0
    assert summary["timing_ms"]["submit_to_fill"]["avg"] == 300.0
    assert summary["timing_ms"]["signal_to_fill"]["avg"] == 420.0
    assert summary["fill_quality"]["signed_slippage"]["avg"] == 1.5
    assert summary["fill_quality"]["absolute_slippage"]["avg"] == 1.5
    assert summary["fill_quality"]["avg_fill_ratio"] == 1.0


def test_telemetry_strategy_payload_exposes_execution_quality_metrics():
    tracker = TradeExpectationTracker(expiry_window_seconds=30.0)
    created_at = datetime(2026, 3, 14, 13, 0, tzinfo=timezone.utc)

    expectation_id = tracker.create_expectation(
        strategy_id="setup01_reversal",
        symbol="MES",
        side="SELL",
        contracts=1,
        intent_reason="SETUP01_SHORT",
        expected_entry_price=5000.0,
        timestamp=created_at,
    )
    tracker.mark_submitted(
        expectation_id=expectation_id,
        order_id="ORD-2",
        timestamp=created_at + timedelta(milliseconds=80),
    )
    tracker.mark_filled(
        expectation_id=expectation_id,
        fill_price=4999.5,
        actual_fill_contracts=1,
        timestamp=created_at + timedelta(milliseconds=200),
    )

    trading_loop_ref = type(
        "LoopRef",
        (),
        {
            "_strategy_configs_snapshot": {},
            "expectation_tracker": tracker,
            "position_ledger": None,
        },
    )()

    payload = TelemetryCollector().get_strategy_telemetry(trading_loop_ref)

    assert payload["expectations"]["summary"]["filled"] == 1
    assert payload["expectations"]["execution_quality"]["timing_ms"]["signal_to_fill"]["avg"] == 200.0
    assert payload["expectations"]["execution_quality"]["fill_quality"]["signed_slippage"]["avg"] == 0.5
    assert payload["expectations"]["recent_filled"][0]["expected_entry_price"] == 5000.0
