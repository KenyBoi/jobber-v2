import pytest

from strategies.setup_01_market_indicator_bridge import (
    build_setup_01_market_indicator_bridge,
)
from strategies.tick_vwap_range_fusion_es_89t import TickVWAPRangeFusionES_89T


def _build_buy_signal_bars() -> list[list[float]]:
    bars: list[list[float]] = []
    for idx in range(100):
        if idx < 98:
            close = 105.0
            open_price = 105.0
            high = 107.0
            low = 103.0
            volume = 100.0
        elif idx == 98:
            open_price = 98.0
            close = 97.0
            high = 99.0
            low = 95.0
            volume = 100.0
        else:
            open_price = 96.0
            close = 98.0
            high = 99.0
            low = 95.0
            volume = 130.0
        bars.append([idx, open_price, high, low, close, volume])
    return bars


class _DummyContext:
    def __init__(self, bars: list[list[float]]) -> None:
        self._bars = bars

    def get_ohlcv(self, symbol: str, timeframe: str, limit: int = 100) -> list[list[float]]:
        assert symbol == "MES"
        assert timeframe == "1m"
        return self._bars[-limit:]


def test_setup_01_bridge_exposes_coherent_contract() -> None:
    bridge = build_setup_01_market_indicator_bridge()

    assert bridge.market_policy.name == "Setup-01"
    assert bridge.market_policy.session == "GLOBEX_ONLY"
    assert bridge.market_policy.target_symbols == frozenset({"MES", "M2K"})
    assert bridge.data_requirements.min_bars == 100
    assert bridge.volume_confirmation.minimum_ratio == 1.0
    assert [indicator.name for indicator in bridge.indicator_registry] == [
        "session_vwap",
        "range_extremes",
        "reversal_bar",
        "volume_confirmation",
        "rsi_filter",
    ]


def test_setup_01_bridge_computes_expected_snapshot() -> None:
    bridge = build_setup_01_market_indicator_bridge()

    snapshot = bridge.compute_snapshot("MES", _build_buy_signal_bars())

    assert snapshot.vwap_long is True
    assert snapshot.range_long is True
    assert snapshot.reversal_long is True
    assert snapshot.volume_ok is True
    assert snapshot.rsi is not None
    assert snapshot.rsi_ok_long is True
    assert snapshot.displacement_threshold == 6
    assert snapshot.volume_ratio == pytest.approx(1.3)


def test_setup_01_bridge_rejects_unsupported_symbol() -> None:
    bridge = build_setup_01_market_indicator_bridge()

    with pytest.raises(ValueError, match="unsupported symbol"):
        bridge.compute_snapshot("MNQ", _build_buy_signal_bars())


def test_tick_vwap_range_fusion_uses_setup_01_bridge_for_buy_signal() -> None:
    strategy = TickVWAPRangeFusionES_89T(context=_DummyContext(_build_buy_signal_bars()), config={})

    assert strategy.evaluate("MES") is True
    assert strategy.signal_side == "BUY"
