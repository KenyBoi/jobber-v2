from __future__ import annotations

from datetime import datetime, timezone

import pytest

from brokers.ninjatrader.market_data_mapper import NTMarketDataMapper


def test_bar_from_nt_bar_maps_valid_payload_to_canonical_bar() -> None:
    mapper = NTMarketDataMapper()
    close_time = datetime(2026, 3, 11, 14, 30, tzinfo=timezone.utc)

    bar = mapper.bar_from_nt_bar(
        symbol="MES 03-26",
        open_price=6000.25,
        high_price=6002.0,
        low_price=5999.75,
        close_price=6001.5,
        volume=123,
        close_time=close_time,
    )

    assert bar.symbol == "MES"
    assert bar.open == 6000.25
    assert bar.high == 6002.0
    assert bar.low == 5999.75
    assert bar.close == 6001.5
    assert bar.volume == 123
    assert bar.close_time == close_time


def test_bar_from_nt_bar_converts_naive_datetime_to_utc() -> None:
    mapper = NTMarketDataMapper()

    bar = mapper.bar_from_nt_bar(
        symbol="MNQ 03-26",
        open_price=21000.0,
        high_price=21010.0,
        low_price=20995.0,
        close_price=21005.0,
        volume=10,
        close_time=datetime(2026, 3, 11, 14, 30),
    )

    assert bar.close_time.tzinfo == timezone.utc


def test_bar_from_tick_aggregation_builds_expected_bar() -> None:
    mapper = NTMarketDataMapper()

    bar = mapper.bar_from_tick_aggregation(
        symbol="MGC 04-26",
        ticks=[
            {"price": 3025.4, "volume": 2},
            {"price": 3026.1, "volume": 3},
            {"price": 3024.9, "volume": 4},
            {"price": 3025.8, "volume": 1},
        ],
        bar_close_time=datetime(2026, 3, 11, 14, 35, tzinfo=timezone.utc),
    )

    assert bar.symbol == "MGC"
    assert bar.open == 3025.4
    assert bar.high == 3026.1
    assert bar.low == 3024.9
    assert bar.close == 3025.8
    assert bar.volume == 10
    assert bar.close_time.tzinfo == timezone.utc


def test_bar_from_nt_bar_rejects_invalid_ohlc() -> None:
    mapper = NTMarketDataMapper()

    with pytest.raises(ValueError, match="High price"):
        mapper.bar_from_nt_bar(
            symbol="MES 03-26",
            open_price=6001.0,
            high_price=5999.0,
            low_price=6000.0,
            close_price=6000.5,
            volume=1,
            close_time=datetime(2026, 3, 11, 14, 30, tzinfo=timezone.utc),
        )


def test_normalize_symbol_returns_root_contract() -> None:
    assert NTMarketDataMapper._normalize_symbol("mnq 03-26") == "MNQ"

