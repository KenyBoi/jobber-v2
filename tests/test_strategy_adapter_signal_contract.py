from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

from backtester.models import OHLCVBar
from backtester.strategy_adapter import MockContext, StrategyAdapter


def _make_bar() -> OHLCVBar:
    return OHLCVBar(
        timestamp=datetime(2026, 1, 2, 14, 30, tzinfo=timezone.utc),
        open=6000.0,
        high=6002.0,
        low=5998.0,
        close=6001.0,
        volume=1000.0,
    )


class _Intent:
    def __init__(self, side: str) -> None:
        self.side = side


class _GenerateIntentStrategy:
    def __init__(self) -> None:
        self.context = MockContext()

    def evaluate(self, symbol: str) -> bool:
        return symbol == "MES"

    def generate_intent(self) -> _Intent:
        return _Intent("BUY")


class _ExplicitSignalStrategy:
    def __init__(self, signal: object) -> None:
        self.context = MockContext()
        self.signal = signal

    def evaluate(self, symbol: str) -> bool:
        return symbol == "MES"


def _build_adapter() -> StrategyAdapter:
    return StrategyAdapter(Path("strategy_registry.json"))


def test_evaluate_bar_uses_generate_intent_side_when_available() -> None:
    strategy = _GenerateIntentStrategy()

    signal = _build_adapter().evaluate_bar(strategy, _make_bar(), "MES")

    assert signal == "BUY"
    assert strategy.context.get_captured_signal() == "BUY"


def test_evaluate_bar_accepts_explicit_sell_signal_without_generate_intent() -> None:
    strategy = _ExplicitSignalStrategy("sell")

    signal = _build_adapter().evaluate_bar(strategy, _make_bar(), "MES")

    assert signal == "SELL"
    assert strategy.context.get_captured_signal() == "SELL"


def test_evaluate_bar_rejects_ambiguous_truthy_signal_without_generate_intent(
    caplog,
) -> None:
    strategy = _ExplicitSignalStrategy(True)

    signal = _build_adapter().evaluate_bar(strategy, _make_bar(), "MES")

    assert signal is None
    assert strategy.context.get_captured_signal() is None
    assert "refusing ambiguous non-string signal attribute" in caplog.text
