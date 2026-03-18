from __future__ import annotations

import pandas as pd

from strategies.pattern_scanner.pattern_backtester import ExitRules, PatternBacktester
from strategies.pattern_scanner.pattern_definer import Condition, EntryType, Pattern


def _build_pattern(entry_side: EntryType) -> Pattern:
    return Pattern(
        conditions=[Condition(column="close", operator=">", value=0)],
        entry_side=entry_side,
        name=f"always_{entry_side.value.lower()}",
    )


def test_backtester_long_take_profit_counts_as_win() -> None:
    df = pd.DataFrame(
        [
            {"open": 100.0, "high": 100.25, "low": 99.75, "close": 100.0},
            {"open": 100.0, "high": 101.25, "low": 99.75, "close": 100.75},
            {"open": 100.75, "high": 101.0, "low": 100.5, "close": 100.9},
        ]
    )
    pattern = _build_pattern(EntryType.LONG)
    backtester = PatternBacktester(commission_bps=0)

    result = backtester._backtest_with_exits(
        pattern,
        df,
        ExitRules(take_profit_ticks=4.0, stop_loss_ticks=2.0, max_hold_bars=5),
        tick_size=0.25,
    )

    assert result.sample_size == 1
    trade = result.trades[0]
    assert trade.exit_reason == "TP"
    assert bool(trade.win) is True
    assert trade.pnl_ticks == 4.0
    assert result.win_rate == 1.0


def test_backtester_short_take_profit_counts_as_win() -> None:
    df = pd.DataFrame(
        [
            {"open": 100.0, "high": 100.25, "low": 99.75, "close": 100.0},
            {"open": 100.0, "high": 100.25, "low": 98.75, "close": 99.0},
            {"open": 99.0, "high": 99.25, "low": 98.5, "close": 98.75},
        ]
    )
    pattern = _build_pattern(EntryType.SHORT)
    backtester = PatternBacktester(commission_bps=0)

    result = backtester._backtest_with_exits(
        pattern,
        df,
        ExitRules(take_profit_ticks=4.0, stop_loss_ticks=2.0, max_hold_bars=5),
        tick_size=0.25,
    )

    assert result.sample_size == 1
    trade = result.trades[0]
    assert trade.exit_reason == "TP"
    assert bool(trade.win) is True
    assert trade.pnl_ticks == 4.0
    assert result.win_rate == 1.0


def test_backtester_duration_loss_stays_negative_after_commission() -> None:
    df = pd.DataFrame(
        [
            {"open": 100.0, "high": 100.25, "low": 99.75, "close": 100.0},
            {"open": 100.0, "high": 100.1, "low": 99.9, "close": 99.9},
            {"open": 99.9, "high": 99.95, "low": 99.5, "close": 99.5},
        ]
    )
    pattern = _build_pattern(EntryType.LONG)
    backtester = PatternBacktester(commission_bps=30)

    result = backtester._backtest_with_exits(
        pattern,
        df,
        ExitRules(take_profit_ticks=100.0, stop_loss_ticks=100.0, max_hold_bars=1),
        tick_size=0.25,
    )

    assert result.sample_size == 1
    trade = result.trades[0]
    assert trade.exit_reason == "Duration"
    assert bool(trade.win) is False
    assert trade.pnl < 0
