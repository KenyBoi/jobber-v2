from backtest_run.setup01_confluence_scorer import (
    Setup01ConfluenceScorer,
    Setup01SignalState,
)


def test_setup01_scores_four_core_signals_without_timing_rule() -> None:
    scorer = Setup01ConfluenceScorer(minimum_core_signals=3, require_timing_signal=False)

    result = scorer.score(
        Setup01SignalState(
            price_above_ema52=True,
            trend_above_hma34=True,
            support_above_sma19=True,
            momentum_above_sma6=False,
            timing_signal=False,
        )
    )

    assert result.core_signal_count == 3
    assert result.total_signal_count == 3
    assert result.core_signal_fraction == 0.75
    assert result.score == 0.75
    assert result.qualifies_core_setup is True
    assert result.timing_rule_enabled is False
    assert result.timing_rule_passed is True
    assert result.should_trade is True


def test_setup01_timing_rule_blocks_trade_when_core_setup_exists_but_timing_fails() -> None:
    scorer = Setup01ConfluenceScorer(minimum_core_signals=3, require_timing_signal=True)

    result = scorer.score(
        Setup01SignalState(
            price_above_ema52=True,
            trend_above_hma34=True,
            support_above_sma19=True,
            momentum_above_sma6=False,
            timing_signal=False,
        )
    )

    assert result.qualifies_core_setup is True
    assert result.timing_rule_enabled is True
    assert result.timing_rule_passed is False
    assert result.should_trade is False


def test_setup01_timing_signal_cannot_invent_trade() -> None:
    scorer = Setup01ConfluenceScorer(minimum_core_signals=3, require_timing_signal=True)

    result = scorer.score(
        Setup01SignalState(
            price_above_ema52=False,
            trend_above_hma34=False,
            support_above_sma19=True,
            momentum_above_sma6=True,
            timing_signal=True,
        )
    )

    assert result.core_signal_count == 2
    assert result.total_signal_count == 3
    assert result.qualifies_core_setup is False
    assert result.timing_rule_passed is True
    assert result.should_trade is False


def test_setup01_allows_trade_when_core_setup_and_timing_both_pass() -> None:
    scorer = Setup01ConfluenceScorer(minimum_core_signals=3, require_timing_signal=True)

    result = scorer.score(
        Setup01SignalState(
            price_above_ema52=True,
            trend_above_hma34=True,
            support_above_sma19=False,
            momentum_above_sma6=True,
            timing_signal=True,
        )
    )

    assert result.core_signal_count == 3
    assert result.total_signal_count == 4
    assert result.qualifies_core_setup is True
    assert result.timing_rule_passed is True
    assert result.should_trade is True
