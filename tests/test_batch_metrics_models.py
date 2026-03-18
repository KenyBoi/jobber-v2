"""Tests for batch metrics Pydantic models."""
import pytest
from datetime import date, datetime, timezone
from services.observability.metrics_models import (
    SymbolStats,
    ConfidenceStats,
    DailyMetrics,
    AnomalyAlert,
    AlertSeverity,
)


def test_symbol_stats_creation():
    """Test SymbolStats model creation."""
    stats = SymbolStats(
        symbol="MES",
        total_trades=10,
        wins=6,
        losses=4,
        breakevens=0,
        total_pnl_dollars=312.50,
        avg_pnl_per_trade=31.25,
        avg_trade_duration_seconds=300,
    )
    assert stats.symbol == "MES"
    assert stats.win_rate == 0.60
    assert stats.total_trades == 10


def test_confidence_stats_creation():
    """Test ConfidenceStats model creation."""
    stats = ConfidenceStats(
        confidence_level="L3",
        total_trades=5,
        wins=4,
        losses=1,
        total_pnl_dollars=200.00,
    )
    assert stats.confidence_level == "L3"
    assert stats.win_rate == 0.80


def test_daily_metrics_creation():
    """Test DailyMetrics model creation with symbols and confidence."""
    daily = DailyMetrics(
        date=date(2026, 2, 18),
        total_trades=15,
        wins=9,
        losses=6,
        total_pnl_dollars=450.00,
        max_drawdown=-100.00,
        symbol_stats=[
            SymbolStats(
                symbol="MES",
                total_trades=10,
                wins=6,
                losses=4,
                breakevens=0,
                total_pnl_dollars=312.50,
                avg_pnl_per_trade=31.25,
                avg_trade_duration_seconds=300,
            )
        ],
        confidence_stats=[
            ConfidenceStats(
                confidence_level="L3",
                total_trades=8,
                wins=7,
                losses=1,
                total_pnl_dollars=400.00,
            )
        ],
    )
    assert daily.total_trades == 15
    assert daily.win_rate == 0.60
    assert len(daily.symbol_stats) == 1


def test_anomaly_alert_creation():
    """Test AnomalyAlert model creation."""
    alert = AnomalyAlert(
        timestamp=datetime.now(timezone.utc),
        alert_type="L3_WIN_RATE_DROP",
        severity=AlertSeverity.WARNING,
        description="L3 win rate dropped to 35% (threshold: 45%)",
        value=0.35,
        threshold=0.45,
    )
    assert alert.alert_type == "L3_WIN_RATE_DROP"
    assert alert.severity == AlertSeverity.WARNING


def test_symbol_stats_win_rate_calculation():
    """Test win rate calculation (wins / total_trades)."""
    stats = SymbolStats(
        symbol="MNQ",
        total_trades=20,
        wins=12,
        losses=8,
        breakevens=0,
        total_pnl_dollars=600.00,
        avg_pnl_per_trade=30.00,
        avg_trade_duration_seconds=250,
    )
    assert stats.win_rate == 0.60
    assert stats.avg_pnl_per_trade == 30.00
