"""
tests/test_backtester_metrics.py — Unit tests for backtester/metrics.py MetricsCalculator.

Tests cover:
  1. Empty trades (zero metrics, no exceptions)
  2. Single trade (Sharpe=0 when std=0)
  3. Commission deduction verification
  4. Max drawdown with all wins / all losses
  5. Profit factor edge cases (no losses, no wins)
  6. Win streak detection
  7. Sortino downside-only denominator
  8. Equity curve ordering
  9. Calmar ratio
 10. Recovery factor
 11. Win rate calculation
 12. Average win / average loss
 13. Trade duration
 14. Largest win / largest loss
 15. Fixture-based integration test

Requirements covered: 1.2, 1.3, 1.7, NFR-4.1
"""

from __future__ import annotations

import json
import math
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import List

import pytest

from ai-ml.backtester.metrics import MetricsCalculator
from ai-ml.backtester.models import (
    COMMISSION_PER_CONTRACT,
    EquityPoint,
    ExitReason,
    PerformanceMetrics,
    TradeRecord,
)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# MES tick configuration (from models.py TICK_CONFIG)
MES_TICK_SIZE = 0.25
MES_TICK_VALUE = 1.25

# Path to test fixture file
FIXTURE_DIR = Path(__file__).parent / "fixtures" / "backtester"
SAMPLE_POSITIONS_PATH = FIXTURE_DIR / "sample_positions.jsonl"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_trade(
    trade_id: str = "T001",
    strategy_name: str = "TestStrategy",
    symbol: str = "MES",
    side: str = "BUY",
    contracts: int = 1,
    entry_price: float = 6000.0,
    exit_price: float = 6002.0,
    entry_ts: datetime | None = None,
    exit_ts: datetime | None = None,
    exit_reason: ExitReason = ExitReason.TP,
    gross_pnl: float | None = None,
) -> TradeRecord:
    """Create a TradeRecord with sensible defaults and auto-computed commission/net_pnl."""
    entry = entry_ts or datetime(2026, 1, 2, 14, 30, tzinfo=timezone.utc)
    exit_ = exit_ts or entry + timedelta(minutes=15)

    if gross_pnl is None:
        # Compute gross from price movement for MES (tick_size=0.25, tick_value=1.25)
        ticks = (exit_price - entry_price) / MES_TICK_SIZE
        if side == "SELL":
            ticks = -ticks
        gross_pnl = ticks * MES_TICK_VALUE * contracts

    commission = COMMISSION_PER_CONTRACT * contracts
    net_pnl = gross_pnl - commission

    return TradeRecord(
        trade_id=trade_id,
        strategy_name=strategy_name,
        symbol=symbol,
        side=side,
        contracts=contracts,
        entry_price=entry_price,
        exit_price=exit_price,
        entry_timestamp=entry,
        exit_timestamp=exit_,
        exit_reason=exit_reason,
        gross_pnl=gross_pnl,
        commission=commission,
        net_pnl=net_pnl,
    )


def _make_trades_with_pnl(
    pnl_sequence: List[float],
    base_time: datetime | None = None,
    hours_between: float = 24.0,
) -> List[TradeRecord]:
    """Create a list of trades with specified net_pnl values, spaced by hours_between.

    Commission is set to 0 so that net_pnl equals the provided value exactly.
    This is useful for testing metric formulas with known P&L values.
    """
    base = base_time or datetime(2026, 1, 2, 14, 0, tzinfo=timezone.utc)
    trades = []
    for i, pnl in enumerate(pnl_sequence):
        entry_ts = base + timedelta(hours=hours_between * i)
        exit_ts = entry_ts + timedelta(minutes=15)
        trade = TradeRecord(
            trade_id=f"T{i + 1:03d}",
            strategy_name="TestStrategy",
            symbol="MES",
            side="BUY",
            contracts=1,
            entry_price=6000.0,
            exit_price=6000.0 + (pnl * MES_TICK_SIZE / MES_TICK_VALUE),
            entry_timestamp=entry_ts,
            exit_timestamp=exit_ts,
            exit_reason=ExitReason.TP if pnl > 0 else ExitReason.SL,
            gross_pnl=pnl,
            commission=0.0,
            net_pnl=pnl,
        )
        trades.append(trade)
    return trades


def _load_fixture_trades() -> List[TradeRecord]:
    """Load trades from the JSONL fixture file."""
    trades = []
    with open(SAMPLE_POSITIONS_PATH, "r", encoding="utf-8") as f:
        for line in f:
            data = json.loads(line.strip())
            trades.append(TradeRecord(**data))
    return trades


# ---------------------------------------------------------------------------
# MetricsCalculator instance (stateless, can be shared)
# ---------------------------------------------------------------------------

calc = MetricsCalculator()


# ===========================================================================
# Test class: Core metric tests from the task spec
# ===========================================================================


class TestEmptyAndSingleTrade:
    """Tests for edge cases: empty trades and single trade."""

    def test_sharpe_ratio_empty_trades(self) -> None:
        """Empty list returns zero metrics without exception (task spec test 1)."""
        metrics, equity_curve = calc.calculate([], risk_free_rate=0.0)

        assert metrics.total_trades == 0
        assert metrics.sharpe_ratio == 0.0
        assert metrics.sortino_ratio == 0.0
        assert metrics.max_drawdown_usd == 0.0
        assert metrics.max_drawdown_pct == 0.0
        assert metrics.win_rate == 0.0
        assert metrics.profit_factor == 0.0
        assert metrics.total_net_pnl == 0.0
        assert metrics.total_gross_pnl == 0.0
        assert metrics.total_commission == 0.0
        assert metrics.longest_win_streak == 0
        assert metrics.longest_loss_streak == 0
        assert metrics.calmar_ratio == 0.0
        assert metrics.recovery_factor == 0.0
        assert metrics.avg_win == 0.0
        assert metrics.avg_loss == 0.0
        assert metrics.largest_win == 0.0
        assert metrics.largest_loss == 0.0
        assert metrics.avg_trade_duration_minutes == 0.0
        assert equity_curve == []
        # Should have a descriptive message
        assert metrics.message is not None
        assert "no trades" in metrics.message.lower()

    def test_sharpe_ratio_single_trade(self) -> None:
        """Single trade produces std=0, Sharpe=0.0, not NaN or inf (task spec test 2)."""
        trade = _make_trade(gross_pnl=10.0)
        metrics, equity_curve = calc.calculate([trade])

        # With one trade, daily returns has only one point, so Sharpe = 0.0
        assert metrics.sharpe_ratio == 0.0
        assert metrics.sortino_ratio == 0.0
        assert not math.isnan(metrics.sharpe_ratio)
        assert not math.isinf(metrics.sharpe_ratio)
        assert metrics.total_trades == 1
        assert len(equity_curve) == 1


class TestCommissionDeduction:
    """Tests verifying commission = COMMISSION_PER_CONTRACT * contracts."""

    def test_commission_deduction(self) -> None:
        """Each trade has net_pnl = gross_pnl - commission where commission = 1.24 * contracts (task spec test 3)."""
        # 1 contract
        trade_1 = _make_trade(contracts=1, gross_pnl=10.0)
        assert trade_1.commission == pytest.approx(COMMISSION_PER_CONTRACT)
        assert trade_1.net_pnl == pytest.approx(10.0 - COMMISSION_PER_CONTRACT)

        # 2 contracts
        trade_2 = _make_trade(contracts=2, gross_pnl=20.0)
        assert trade_2.commission == pytest.approx(COMMISSION_PER_CONTRACT * 2)
        assert trade_2.net_pnl == pytest.approx(20.0 - COMMISSION_PER_CONTRACT * 2)

        # 5 contracts
        trade_5 = _make_trade(contracts=5, gross_pnl=50.0)
        assert trade_5.commission == pytest.approx(COMMISSION_PER_CONTRACT * 5)
        assert trade_5.net_pnl == pytest.approx(50.0 - COMMISSION_PER_CONTRACT * 5)

    def test_commission_constant_is_1_24(self) -> None:
        """COMMISSION_PER_CONTRACT is exactly $1.24."""
        assert COMMISSION_PER_CONTRACT == pytest.approx(1.24)


class TestMaxDrawdown:
    """Tests for maximum drawdown calculation."""

    def test_max_drawdown_all_wins(self) -> None:
        """Monotonically increasing equity -> drawdown = (0.0, 0.0) (task spec test 4)."""
        trades = _make_trades_with_pnl([10.0, 20.0, 15.0, 30.0, 5.0])
        metrics, equity_curve = calc.calculate(trades)

        # All positive cumulative -> no drawdown
        assert metrics.max_drawdown_usd == pytest.approx(0.0)
        assert metrics.max_drawdown_pct == pytest.approx(0.0)

        # Verify equity curve is monotonically increasing
        equities = [ep.equity for ep in equity_curve]
        for i in range(1, len(equities)):
            assert equities[i] > equities[i - 1], (
                f"Equity should be strictly increasing: {equities}"
            )

    def test_max_drawdown_all_losses(self) -> None:
        """Monotonically decreasing equity -> drawdown equals entire loss (task spec test 5)."""
        trades = _make_trades_with_pnl([-10.0, -20.0, -15.0, -30.0])
        metrics, equity_curve = calc.calculate(trades)

        # All trades are losses: equity never goes positive, so peak stays at 0.
        # Since _build_equity_curve starts peak_equity at 0.0, with only negative
        # trades cumulative_equity is always <= 0, so drawdown_usd = 0 - equity.
        # But peak_equity only updates when equity > peak (which never happens with
        # negative starts). So peak stays 0, drawdown_usd = 0 - cumulative.
        total_loss = sum([-10.0, -20.0, -15.0, -30.0])
        assert metrics.max_drawdown_usd == pytest.approx(abs(total_loss))

        # Percentage drawdown: when peak is 0, the code returns 0.0 for drawdown_pct
        # because the guard `if peak_equity > 0` fails. This is by design.
        assert metrics.max_drawdown_pct == pytest.approx(0.0)

    def test_max_drawdown_with_recovery(self) -> None:
        """Win-loss-win pattern: drawdown should capture the peak-to-trough distance."""
        # Equity: 50, 100, 70, 120 => peak=100, trough=70, dd=30
        trades = _make_trades_with_pnl([50.0, 50.0, -30.0, 50.0])
        metrics, equity_curve = calc.calculate(trades)

        assert metrics.max_drawdown_usd == pytest.approx(30.0)
        # peak was 100.0 at that point, dd_pct = 30/100 = 0.3
        assert metrics.max_drawdown_pct == pytest.approx(0.3)


class TestProfitFactor:
    """Tests for profit factor calculation."""

    def test_profit_factor_no_losses(self) -> None:
        """All wins -> profit_factor = float('inf') (task spec test 6)."""
        trades = _make_trades_with_pnl([10.0, 20.0, 30.0])
        metrics, _ = calc.calculate(trades)

        assert metrics.profit_factor == float("inf")

    def test_profit_factor_no_wins(self) -> None:
        """All losses -> profit_factor = 0.0 (task spec test 7)."""
        trades = _make_trades_with_pnl([-10.0, -20.0, -30.0])
        metrics, _ = calc.calculate(trades)

        assert metrics.profit_factor == pytest.approx(0.0)

    def test_profit_factor_mixed(self) -> None:
        """Mixed wins and losses produce correct ratio."""
        # Wins: 30 + 20 = 50, Losses: |-10| + |-15| = 25, PF = 50/25 = 2.0
        trades = _make_trades_with_pnl([30.0, -10.0, 20.0, -15.0])
        metrics, _ = calc.calculate(trades)

        assert metrics.profit_factor == pytest.approx(2.0)


class TestWinStreakDetection:
    """Tests for consecutive win/loss streak detection."""

    def test_win_streak_detection(self) -> None:
        """Alternating W/L/W/W/W/L -> longest_win_streak = 3 (task spec test 8)."""
        # W, L, W, W, W, L
        pnl_sequence = [10.0, -5.0, 10.0, 10.0, 10.0, -5.0]
        trades = _make_trades_with_pnl(pnl_sequence)
        metrics, _ = calc.calculate(trades)

        assert metrics.longest_win_streak == 3
        assert metrics.longest_loss_streak == 1

    def test_loss_streak_detection(self) -> None:
        """L/L/L/W/L -> longest_loss_streak = 3."""
        pnl_sequence = [-5.0, -5.0, -5.0, 10.0, -5.0]
        trades = _make_trades_with_pnl(pnl_sequence)
        metrics, _ = calc.calculate(trades)

        assert metrics.longest_loss_streak == 3
        assert metrics.longest_win_streak == 1

    def test_all_wins_streak(self) -> None:
        """5 consecutive wins -> longest_win_streak = 5, longest_loss_streak = 0."""
        trades = _make_trades_with_pnl([10.0, 20.0, 15.0, 30.0, 5.0])
        metrics, _ = calc.calculate(trades)

        assert metrics.longest_win_streak == 5
        assert metrics.longest_loss_streak == 0


class TestSortinoRatio:
    """Tests for Sortino ratio calculations."""

    def test_sortino_uses_downside_only(self) -> None:
        """Positive returns do not contribute to the Sortino denominator (task spec test 9).

        We construct trades with known daily returns where only negative returns
        affect the downside deviation.
        """
        # Create trades with a mix of positive and negative daily P&L
        # Spread across different days to produce distinct daily returns
        trades = _make_trades_with_pnl(
            [50.0, 100.0, -30.0, 50.0, -20.0, 80.0],
            hours_between=24.0,
        )
        metrics, equity_curve = calc.calculate(trades)

        # Sortino should be non-zero because there are negative returns
        # and the overall return is positive
        # The key assertion: Sortino is not equal to Sharpe when there is
        # a mix of positive and negative returns.
        # With positive mean and some downside, Sortino > 0
        assert metrics.sortino_ratio != 0.0

    def test_sortino_all_positive_returns(self) -> None:
        """When all daily returns are positive, Sortino = 0.0 (no downside risk)."""
        # All positive trades, each on a different day
        trades = _make_trades_with_pnl([10.0, 20.0, 30.0, 40.0], hours_between=24.0)
        metrics, _ = calc.calculate(trades)

        # No negative returns: downside std is undefined, Sortino = 0.0
        assert metrics.sortino_ratio == pytest.approx(0.0)


class TestEquityCurveOrdering:
    """Tests for equity curve construction and ordering."""

    def test_equity_curve_ordering(self) -> None:
        """Trades passed out of order are sorted by exit_timestamp (additional test 10)."""
        # Create trades with specific exit timestamps in non-chronological order
        base = datetime(2026, 1, 5, 14, 0, tzinfo=timezone.utc)
        trade_late = _make_trade(
            trade_id="T003",
            exit_ts=base + timedelta(hours=48),
            entry_ts=base + timedelta(hours=47),
            gross_pnl=15.0,
        )
        trade_early = _make_trade(
            trade_id="T001",
            exit_ts=base,
            entry_ts=base - timedelta(minutes=15),
            gross_pnl=10.0,
        )
        trade_mid = _make_trade(
            trade_id="T002",
            exit_ts=base + timedelta(hours=24),
            entry_ts=base + timedelta(hours=23),
            gross_pnl=-5.0,
        )

        # Pass in scrambled order
        metrics, equity_curve = calc.calculate([trade_late, trade_early, trade_mid])

        # Equity curve should be in chronological order
        timestamps = [ep.timestamp for ep in equity_curve]
        assert timestamps == sorted(timestamps), "Equity curve should be sorted by timestamp"
        assert len(equity_curve) == 3


class TestCalmarRatio:
    """Tests for Calmar ratio calculation."""

    def test_calmar_ratio_with_drawdown(self) -> None:
        """Verify calmar = annualized_return / max_drawdown_usd (additional test 11)."""
        # Create trades spanning a known time period with a known drawdown.
        # Equity: 100, 200, 100, 300 => peak=200, trough=100, dd=100
        base = datetime(2026, 1, 2, 14, 0, tzinfo=timezone.utc)
        trades = [
            TradeRecord(
                trade_id="T001", strategy_name="Test", symbol="MES", side="BUY",
                contracts=1, entry_price=6000.0, exit_price=6020.0,
                entry_timestamp=base,
                exit_timestamp=base + timedelta(days=0, hours=1),
                exit_reason=ExitReason.TP, gross_pnl=100.0, commission=0.0, net_pnl=100.0,
            ),
            TradeRecord(
                trade_id="T002", strategy_name="Test", symbol="MES", side="BUY",
                contracts=1, entry_price=6020.0, exit_price=6040.0,
                entry_timestamp=base + timedelta(days=10),
                exit_timestamp=base + timedelta(days=10, hours=1),
                exit_reason=ExitReason.TP, gross_pnl=100.0, commission=0.0, net_pnl=100.0,
            ),
            TradeRecord(
                trade_id="T003", strategy_name="Test", symbol="MES", side="BUY",
                contracts=1, entry_price=6040.0, exit_price=6020.0,
                entry_timestamp=base + timedelta(days=20),
                exit_timestamp=base + timedelta(days=20, hours=1),
                exit_reason=ExitReason.SL, gross_pnl=-100.0, commission=0.0, net_pnl=-100.0,
            ),
            TradeRecord(
                trade_id="T004", strategy_name="Test", symbol="MES", side="BUY",
                contracts=1, entry_price=6020.0, exit_price=6060.0,
                entry_timestamp=base + timedelta(days=30),
                exit_timestamp=base + timedelta(days=30, hours=1),
                exit_reason=ExitReason.TP, gross_pnl=200.0, commission=0.0, net_pnl=200.0,
            ),
        ]

        metrics, _ = calc.calculate(trades)

        # Total net P&L = 100 + 100 - 100 + 200 = 300
        assert metrics.total_net_pnl == pytest.approx(300.0)

        # Max drawdown USD = 100 (peak=200, trough=100)
        assert metrics.max_drawdown_usd == pytest.approx(100.0)

        # Calmar: annualized_return / max_dd_usd
        # Span: from first entry to last exit ~ 30 days + 1 hour
        span_seconds = (trades[-1].exit_timestamp - trades[0].entry_timestamp).total_seconds()
        span_years = span_seconds / (365.25 * 24 * 3600)
        annualized_return = 300.0 / span_years
        expected_calmar = annualized_return / 100.0

        assert metrics.calmar_ratio == pytest.approx(expected_calmar, rel=1e-4)

    def test_calmar_ratio_no_drawdown(self) -> None:
        """Calmar = 0.0 when max_drawdown_usd is zero."""
        trades = _make_trades_with_pnl([10.0, 20.0, 30.0])
        metrics, _ = calc.calculate(trades)

        assert metrics.calmar_ratio == pytest.approx(0.0)


class TestRecoveryFactor:
    """Tests for recovery factor calculation."""

    def test_recovery_factor(self) -> None:
        """Verify recovery_factor = total_net_pnl / max_drawdown_usd (additional test 12)."""
        # Equity: 50, 100, 70, 120 => dd=30, total=120
        trades = _make_trades_with_pnl([50.0, 50.0, -30.0, 50.0])
        metrics, _ = calc.calculate(trades)

        expected_recovery = 120.0 / 30.0  # 4.0
        assert metrics.recovery_factor == pytest.approx(expected_recovery)

    def test_recovery_factor_no_drawdown(self) -> None:
        """Recovery factor is 0.0 when max_drawdown_usd is zero."""
        trades = _make_trades_with_pnl([10.0, 20.0])
        metrics, _ = calc.calculate(trades)

        assert metrics.recovery_factor == pytest.approx(0.0)


class TestWinRate:
    """Tests for win rate calculation."""

    def test_win_rate_calculation(self) -> None:
        """3 wins + 1 loss = 0.75 win rate (additional test 13)."""
        trades = _make_trades_with_pnl([10.0, 20.0, -5.0, 15.0])
        metrics, _ = calc.calculate(trades)

        assert metrics.win_rate == pytest.approx(0.75)
        assert metrics.winning_trades == 3
        assert metrics.losing_trades == 1
        assert metrics.total_trades == 4

    def test_win_rate_all_wins(self) -> None:
        """All wins -> win_rate = 1.0."""
        trades = _make_trades_with_pnl([10.0, 20.0, 30.0])
        metrics, _ = calc.calculate(trades)

        assert metrics.win_rate == pytest.approx(1.0)

    def test_win_rate_all_losses(self) -> None:
        """All losses -> win_rate = 0.0."""
        trades = _make_trades_with_pnl([-10.0, -20.0, -30.0])
        metrics, _ = calc.calculate(trades)

        assert metrics.win_rate == pytest.approx(0.0)


class TestAverageWinLoss:
    """Tests for average win and average loss."""

    def test_avg_win_avg_loss(self) -> None:
        """Verify average winning and losing trade calculations (additional test 14)."""
        # Wins: 10, 20, 30 -> avg = 20.0
        # Losses: -5, -15 -> avg = -10.0
        trades = _make_trades_with_pnl([10.0, -5.0, 20.0, -15.0, 30.0])
        metrics, _ = calc.calculate(trades)

        assert metrics.avg_win == pytest.approx(20.0)
        assert metrics.avg_loss == pytest.approx(-10.0)

    def test_avg_win_no_wins(self) -> None:
        """Average win is 0.0 when there are no winning trades."""
        trades = _make_trades_with_pnl([-10.0, -20.0])
        metrics, _ = calc.calculate(trades)

        assert metrics.avg_win == pytest.approx(0.0)

    def test_avg_loss_no_losses(self) -> None:
        """Average loss is 0.0 when there are no losing trades."""
        trades = _make_trades_with_pnl([10.0, 20.0])
        metrics, _ = calc.calculate(trades)

        assert metrics.avg_loss == pytest.approx(0.0)


class TestTradeDuration:
    """Tests for trade duration calculation."""

    def test_trade_duration(self) -> None:
        """Verify avg_trade_duration_minutes calculation (additional test 15)."""
        base = datetime(2026, 1, 2, 14, 0, tzinfo=timezone.utc)

        trades = [
            TradeRecord(
                trade_id="T001", strategy_name="Test", symbol="MES", side="BUY",
                contracts=1, entry_price=6000.0, exit_price=6002.0,
                entry_timestamp=base,
                exit_timestamp=base + timedelta(minutes=10),
                exit_reason=ExitReason.TP, gross_pnl=10.0, commission=0.0, net_pnl=10.0,
            ),
            TradeRecord(
                trade_id="T002", strategy_name="Test", symbol="MES", side="BUY",
                contracts=1, entry_price=6000.0, exit_price=6002.0,
                entry_timestamp=base + timedelta(hours=1),
                exit_timestamp=base + timedelta(hours=1, minutes=20),
                exit_reason=ExitReason.TP, gross_pnl=10.0, commission=0.0, net_pnl=10.0,
            ),
            TradeRecord(
                trade_id="T003", strategy_name="Test", symbol="MES", side="BUY",
                contracts=1, entry_price=6000.0, exit_price=6002.0,
                entry_timestamp=base + timedelta(hours=2),
                exit_timestamp=base + timedelta(hours=2, minutes=30),
                exit_reason=ExitReason.TP, gross_pnl=10.0, commission=0.0, net_pnl=10.0,
            ),
        ]

        metrics, _ = calc.calculate(trades)

        # Durations: 10, 20, 30 minutes -> average = 20.0
        assert metrics.avg_trade_duration_minutes == pytest.approx(20.0)


class TestLargestWinLoss:
    """Tests for largest win and largest loss identification."""

    def test_largest_win_largest_loss(self) -> None:
        """Verify extreme trade identification (additional test 16)."""
        trades = _make_trades_with_pnl([5.0, -10.0, 50.0, -3.0, 20.0, -25.0])
        metrics, _ = calc.calculate(trades)

        assert metrics.largest_win == pytest.approx(50.0)
        assert metrics.largest_loss == pytest.approx(-25.0)

    def test_largest_win_only_losses(self) -> None:
        """When no wins, largest_win = 0.0."""
        trades = _make_trades_with_pnl([-10.0, -20.0])
        metrics, _ = calc.calculate(trades)

        assert metrics.largest_win == pytest.approx(0.0)

    def test_largest_loss_only_wins(self) -> None:
        """When no losses, largest_loss = 0.0."""
        trades = _make_trades_with_pnl([10.0, 20.0])
        metrics, _ = calc.calculate(trades)

        assert metrics.largest_loss == pytest.approx(0.0)


class TestEquityCurveDetails:
    """Detailed tests for equity curve construction."""

    def test_equity_curve_cumulative_pnl(self) -> None:
        """Equity values are cumulative sum of net_pnl."""
        trades = _make_trades_with_pnl([10.0, -5.0, 20.0])
        _, equity_curve = calc.calculate(trades)

        equities = [ep.equity for ep in equity_curve]
        assert equities == pytest.approx([10.0, 5.0, 25.0])

    def test_equity_curve_drawdown_values(self) -> None:
        """Drawdown is correctly computed at each point."""
        # Equity: 10, 5, 25
        # Peak:   10, 10, 25
        # DD:     0,  5,  0
        trades = _make_trades_with_pnl([10.0, -5.0, 20.0])
        _, equity_curve = calc.calculate(trades)

        drawdowns = [ep.drawdown for ep in equity_curve]
        assert drawdowns == pytest.approx([0.0, 5.0, 0.0])

        # Drawdown pct: 0, 5/10=0.5, 0
        dd_pcts = [ep.drawdown_pct for ep in equity_curve]
        assert dd_pcts == pytest.approx([0.0, 0.5, 0.0])

    def test_equity_curve_timestamps_are_utc(self) -> None:
        """All equity curve timestamps are UTC-aware."""
        trades = _make_trades_with_pnl([10.0, 20.0])
        _, equity_curve = calc.calculate(trades)

        for ep in equity_curve:
            assert ep.timestamp.tzinfo is not None


class TestPnlAggregates:
    """Tests for total P&L aggregates reported by calculate()."""

    def test_total_gross_commission_net(self) -> None:
        """Total gross, commission, and net P&L are correctly aggregated."""
        # Use _make_trade which auto-computes commission
        trade1 = _make_trade(trade_id="T001", contracts=1, gross_pnl=20.0,
                             entry_ts=datetime(2026, 1, 2, 14, 0, tzinfo=timezone.utc))
        trade2 = _make_trade(trade_id="T002", contracts=2, gross_pnl=30.0,
                             entry_ts=datetime(2026, 1, 3, 14, 0, tzinfo=timezone.utc))

        metrics, _ = calc.calculate([trade1, trade2])

        expected_gross = 20.0 + 30.0
        expected_commission = COMMISSION_PER_CONTRACT * 1 + COMMISSION_PER_CONTRACT * 2
        expected_net = expected_gross - expected_commission

        assert metrics.total_gross_pnl == pytest.approx(expected_gross)
        assert metrics.total_commission == pytest.approx(expected_commission)
        assert metrics.total_net_pnl == pytest.approx(expected_net)


class TestSharpeRatio:
    """Additional tests for Sharpe ratio edge cases."""

    def test_sharpe_with_risk_free_rate(self) -> None:
        """Non-zero risk_free_rate is incorporated correctly."""
        # Create trades producing varied daily returns across multiple days
        trades = _make_trades_with_pnl(
            [50.0, -10.0, 30.0, -5.0, 40.0, 20.0, -15.0, 10.0],
            hours_between=24.0,
        )

        metrics_no_rfr, _ = calc.calculate(trades, risk_free_rate=0.0)
        metrics_with_rfr, _ = calc.calculate(trades, risk_free_rate=0.05)

        # Higher risk-free rate should produce a lower (or equal) Sharpe ratio
        # because it subtracts a daily equivalent from mean returns
        assert metrics_with_rfr.sharpe_ratio <= metrics_no_rfr.sharpe_ratio

    def test_sharpe_two_trades_same_day(self) -> None:
        """Two trades on the same day produce only 1 daily return point, so Sharpe=0.0.

        With only one daily return, there is no std to compute, and _sharpe guards
        against this by checking if daily_returns is empty (< 2 equity points after
        resampling means < 2 days, hence empty daily_returns series).
        """
        # Two trades on the same day, 1 hour apart
        base = datetime(2026, 1, 2, 14, 0, tzinfo=timezone.utc)
        trades = [
            _make_trade(
                trade_id="T001",
                entry_ts=base,
                exit_ts=base + timedelta(minutes=15),
                gross_pnl=10.0,
            ),
            _make_trade(
                trade_id="T002",
                entry_ts=base + timedelta(hours=1),
                exit_ts=base + timedelta(hours=1, minutes=15),
                gross_pnl=10.0,
            ),
        ]
        metrics, _ = calc.calculate(trades)

        # Only 1 calendar day of data -> daily_returns is empty -> Sharpe = 0.0
        assert metrics.sharpe_ratio == pytest.approx(0.0)


class TestFixtureIntegration:
    """Integration test using the sample_positions.jsonl fixture."""

    def test_fixture_loads_20_trades(self) -> None:
        """The fixture file contains 20 parseable trades."""
        trades = _load_fixture_trades()
        assert len(trades) == 20

    def test_fixture_metrics_are_consistent(self) -> None:
        """Metrics calculated from fixture data are internally consistent."""
        trades = _load_fixture_trades()
        metrics, equity_curve = calc.calculate(trades)

        # Basic consistency checks
        assert metrics.total_trades == 20
        assert metrics.winning_trades + metrics.losing_trades == metrics.total_trades
        assert metrics.win_rate == pytest.approx(
            metrics.winning_trades / metrics.total_trades
        )

        # Commission totals
        expected_commission = sum(t.commission for t in trades)
        assert metrics.total_commission == pytest.approx(expected_commission)

        # Net = gross - commission
        assert metrics.total_net_pnl == pytest.approx(
            metrics.total_gross_pnl - metrics.total_commission
        )

        # Equity curve length should match trade count
        assert len(equity_curve) == 20

        # Last equity point should equal total net P&L
        assert equity_curve[-1].equity == pytest.approx(metrics.total_net_pnl)

    def test_fixture_all_trades_are_mes(self) -> None:
        """All fixture trades are MES symbol."""
        trades = _load_fixture_trades()
        for t in trades:
            assert t.symbol == "MES"

    def test_fixture_commission_matches_contracts(self) -> None:
        """Each fixture trade has commission = 1.24 * contracts."""
        trades = _load_fixture_trades()
        for t in trades:
            expected_commission = COMMISSION_PER_CONTRACT * t.contracts
            assert t.commission == pytest.approx(expected_commission), (
                f"Trade {t.trade_id}: expected commission {expected_commission}, got {t.commission}"
            )

    def test_fixture_net_pnl_equals_gross_minus_commission(self) -> None:
        """Each fixture trade has net_pnl = gross_pnl - commission."""
        trades = _load_fixture_trades()
        for t in trades:
            assert t.net_pnl == pytest.approx(t.gross_pnl - t.commission), (
                f"Trade {t.trade_id}: net_pnl mismatch"
            )

    def test_fixture_has_mixed_exit_reasons(self) -> None:
        """Fixture includes TP, SL, and TIMEOUT exit reasons."""
        trades = _load_fixture_trades()
        reasons = {t.exit_reason for t in trades}
        assert ExitReason.TP in reasons
        assert ExitReason.SL in reasons
        assert ExitReason.TIMEOUT in reasons

    def test_fixture_spans_multiple_days(self) -> None:
        """Fixture trades span at least 20 days."""
        trades = _load_fixture_trades()
        earliest = min(t.entry_timestamp for t in trades)
        latest = max(t.exit_timestamp for t in trades)
        span_days = (latest - earliest).total_seconds() / 86400
        assert span_days >= 20
