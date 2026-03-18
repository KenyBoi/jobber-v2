"""
tests/test_health_monitor.py — Tests for StrategyHealthMonitor (T20).
"""

import sys
from datetime import datetime, timezone, timedelta
from pathlib import Path

import pytest

_project_root = Path(__file__).resolve().parent.parent
_backtester_parent = _project_root / "ai-ml"
if str(_backtester_parent) not in sys.path:
    sys.path.insert(0, str(_backtester_parent))

from backtester.health_monitor import StrategyHealthMonitor
from backtester.metrics import MetricsCalculator
from backtester.models import HealthConfig, TradeRecord


def _make_trades(pnls):
    base = datetime(2025, 1, 1, tzinfo=timezone.utc)
    return [
        TradeRecord(
            trade_id=f"t{i}",
            symbol="MNQ",
            side="BUY",
            entry_price=15000.0,
            exit_price=15000.0 + pnl,
            contracts=1,
            pnl=pnl,
            entry_time=(base + timedelta(days=i)).isoformat(),
            exit_time=(base + timedelta(days=i, hours=1)).isoformat(),
        )
        for i, pnl in enumerate(pnls)
    ]


@pytest.fixture
def monitor():
    return StrategyHealthMonitor(MetricsCalculator())


@pytest.fixture
def healthy_trades():
    """Consistently profitable trades."""
    return _make_trades([10, 15, -5, 20, 12, -3, 18, 25, -8, 14] * 5)


@pytest.fixture
def degrading_trades():
    """Trades that start well but degrade."""
    good = [10, 15, 20, 12, 18] * 5
    bad = [-10, -15, -20, -12, -18] * 5
    return _make_trades(good + bad)


class TestStrategyHealthMonitor:
    def test_compute_health(self, monitor, healthy_trades):
        snapshot = monitor.compute_health(healthy_trades, window_size=20)
        assert 0.0 <= snapshot.health_score <= 1.0

    def test_generate_alerts(self, monitor, degrading_trades):
        alerts = monitor.generate_alerts("degrading_strat", degrading_trades)
        assert isinstance(alerts, list)

    def test_should_disable_healthy(self, monitor, healthy_trades):
        result = monitor.should_disable(healthy_trades, window_size=20)
        assert isinstance(result, bool)
        # Healthy trades should not trigger disable
        assert result is False

    def test_full_report(self, monitor, healthy_trades):
        report = monitor.full_report("test_strat", healthy_trades)
        assert report.strategy_name == "test_strat"
        assert len(report.snapshots) > 0

    def test_custom_config(self, healthy_trades):
        config = HealthConfig(window_size=10)
        monitor = StrategyHealthMonitor(MetricsCalculator(), config)
        snapshot = monitor.compute_health(healthy_trades, window_size=10)
        assert 0.0 <= snapshot.health_score <= 1.0

    def test_minimum_trades(self, monitor):
        """Very few trades should still produce a result."""
        trades = _make_trades([10, -5, 15])
        snapshot = monitor.compute_health(trades, window_size=3)
        assert snapshot is not None
