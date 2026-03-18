"""Tests for batch metrics calculation from Phase 1 events."""
import pytest
from datetime import date, datetime, timezone
from services.observability.batch_metrics_calculator import (
    BatchMetricsCalculator,
)
from services.observability.metrics_models import (
    DailyMetrics,
    SymbolStats,
    ConfidenceStats,
)


@pytest.fixture
def sample_events():
    """Sample Phase 1 events for testing."""
    return [
        # Winning trade with L3 confidence
        {
            "event": "mem_outcome",
            "properties": {
                "symbol": "MES",
                "outcome": "WIN",
                "pnl_dollars": 26.25,
                "pnl_ticks": 5,
                "confidence_level": "L3",
                "exit_reason": "TP",
                "contracts": 1,
                "trade_duration_seconds": 300,
                "entry_price": 4720.50,
                "exit_price": 4725.75,
                "timestamp": "2026-02-18T14:30:00Z",
            },
        },
        # Losing trade with L2 confidence
        {
            "event": "mem_outcome",
            "properties": {
                "symbol": "MES",
                "outcome": "LOSS",
                "pnl_dollars": -12.50,
                "pnl_ticks": -2,
                "confidence_level": "L2",
                "exit_reason": "SL",
                "contracts": 1,
                "trade_duration_seconds": 150,
                "entry_price": 4720.00,
                "exit_price": 4717.50,
                "timestamp": "2026-02-18T14:40:00Z",
            },
        },
        # Winning trade with L3 confidence (MNQ)
        {
            "event": "mem_outcome",
            "properties": {
                "symbol": "MNQ",
                "outcome": "WIN",
                "pnl_dollars": 50.00,
                "pnl_ticks": 4,
                "confidence_level": "L3",
                "exit_reason": "TP",
                "contracts": 1,
                "trade_duration_seconds": 450,
                "entry_price": 19800.00,
                "exit_price": 19810.00,
                "timestamp": "2026-02-18T15:00:00Z",
            },
        },
    ]


def test_calculate_daily_metrics_from_events(sample_events):
    """Test basic daily metrics calculation."""
    calculator = BatchMetricsCalculator()
    metrics = calculator.calculate_daily_metrics(
        date_=date(2026, 2, 18),
        events=sample_events,
    )
    
    assert isinstance(metrics, DailyMetrics)
    assert metrics.date == date(2026, 2, 18)
    assert metrics.total_trades == 3
    assert metrics.wins == 2
    assert metrics.losses == 1
    assert metrics.total_pnl_dollars == 63.75
    assert metrics.win_rate == pytest.approx(0.667, abs=0.01)


def test_symbol_breakdown(sample_events):
    """Test per-symbol statistics calculation."""
    calculator = BatchMetricsCalculator()
    metrics = calculator.calculate_daily_metrics(
        date_=date(2026, 2, 18),
        events=sample_events,
    )
    
    assert len(metrics.symbol_stats) == 2
    
    # Find MES stats
    mes_stats = next(s for s in metrics.symbol_stats if s.symbol == "MES")
    assert mes_stats.total_trades == 2
    assert mes_stats.wins == 1
    assert mes_stats.losses == 1
    
    # Find MNQ stats
    mnq_stats = next(s for s in metrics.symbol_stats if s.symbol == "MNQ")
    assert mnq_stats.total_trades == 1
    assert mnq_stats.wins == 1


def test_confidence_breakdown(sample_events):
    """Test per-confidence-level statistics calculation."""
    calculator = BatchMetricsCalculator()
    metrics = calculator.calculate_daily_metrics(
        date_=date(2026, 2, 18),
        events=sample_events,
    )
    
    assert len(metrics.confidence_stats) == 2
    
    # L3 should have 2 wins
    l3_stats = next(s for s in metrics.confidence_stats if s.confidence_level == "L3")
    assert l3_stats.total_trades == 2
    assert l3_stats.wins == 2
    assert l3_stats.win_rate == 1.0
    
    # L2 should have 1 loss
    l2_stats = next(s for s in metrics.confidence_stats if s.confidence_level == "L2")
    assert l2_stats.total_trades == 1
    assert l2_stats.wins == 0
    assert l2_stats.losses == 1


def test_empty_events():
    """Test with no events."""
    calculator = BatchMetricsCalculator()
    metrics = calculator.calculate_daily_metrics(
        date_=date(2026, 2, 18),
        events=[],
    )
    
    assert metrics.total_trades == 0
    assert metrics.wins == 0
    assert metrics.win_rate == 0.0


def test_detect_anomalies_consecutive_sl(sample_events):
    """Test anomaly detection for 3+ consecutive SL exits."""
    sl_events = [
        {
            "event": "mem_outcome",
            "properties": {
                "symbol": "MES",
                "outcome": "LOSS",
                "pnl_dollars": -12.50,
                "confidence_level": "L2",
                "exit_reason": "SL",
                "timestamp": "2026-02-18T14:30:00Z",
            },
        },
        {
            "event": "mem_outcome",
            "properties": {
                "symbol": "MES",
                "outcome": "LOSS",
                "pnl_dollars": -12.50,
                "confidence_level": "L2",
                "exit_reason": "SL",
                "timestamp": "2026-02-18T14:40:00Z",
            },
        },
        {
            "event": "mem_outcome",
            "properties": {
                "symbol": "MES",
                "outcome": "LOSS",
                "pnl_dollars": -12.50,
                "confidence_level": "L2",
                "exit_reason": "SL",
                "timestamp": "2026-02-18T14:50:00Z",
            },
        },
    ]
    
    calculator = BatchMetricsCalculator()
    anomalies = calculator.detect_anomalies(events=sl_events)
    
    assert len(anomalies) > 0
    assert any(a.alert_type == "CONSECUTIVE_SL" for a in anomalies)


def test_anomaly_no_trigger_with_two_sl():
    """Test that 2 consecutive SL does NOT trigger anomaly."""
    events = [
        {
            "event": "mem_outcome",
            "properties": {
                "symbol": "MES",
                "outcome": "LOSS",
                "pnl_dollars": -12.50,
                "exit_reason": "SL",
                "timestamp": "2026-02-18T14:30:00Z",
            },
        },
        {
            "event": "mem_outcome",
            "properties": {
                "symbol": "MES",
                "outcome": "LOSS",
                "pnl_dollars": -12.50,
                "exit_reason": "SL",
                "timestamp": "2026-02-18T14:40:00Z",
            },
        },
    ]
    
    calculator = BatchMetricsCalculator()
    anomalies = calculator.detect_anomalies(events=events)
    
    # Should not trigger with only 2 consecutive SL
    assert not any(a.alert_type == "CONSECUTIVE_SL" for a in anomalies)
