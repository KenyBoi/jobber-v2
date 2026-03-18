from __future__ import annotations

import asyncio
import json
from unittest.mock import MagicMock

from bybit_tick_producer import (
    BybitTickProducer,
    _resolve_symbols,
    _subscribe_payload,
)
from services.data_hub import canonicalize_market_data_symbol, parse_canonical_datahub_symbols


def _producer() -> BybitTickProducer:
    return BybitTickProducer(
        redis_client=MagicMock(),
        symbols=["BTCUSDT", "ETHUSDT"],
    )


def test_subscribe_payload_contains_ticker_and_trade_topics() -> None:
    payload = _subscribe_payload(["BTCUSDT", "ETHUSDT"])

    assert payload == {
        "op": "subscribe",
        "args": [
            "tickers.BTCUSDT",
            "publicTrade.BTCUSDT",
            "tickers.ETHUSDT",
            "publicTrade.ETHUSDT",
        ],
    }


def test_resolve_symbols_accepts_crypto_only() -> None:
    assert _resolve_symbols("BTCUSDT,ETHUSDT") == ["BTCUSDT", "ETHUSDT"]
    assert parse_canonical_datahub_symbols("NQ,BTCUSDT") == ["NQ", "BTCUSDT"]
    assert canonicalize_market_data_symbol("BTCUSDT") == "BTCUSDT"

    try:
        _resolve_symbols("BTCUSDT,NQ")
    except ValueError as error:
        assert "Bybit crypto ingress only supports canonical crypto symbols" in str(error)
    else:
        raise AssertionError("Expected futures symbol to be rejected by Bybit crypto ingress")


def test_ticker_then_trade_produces_canonical_tick() -> None:
    producer = _producer()

    producer._process_ticker_payload(
        {
            "topic": "tickers.BTCUSDT",
            "ts": 1_710_000_000_123,
            "data": {
                "bid1Price": "62000.5",
                "ask1Price": "62001.0",
                "bid1Size": "12.3",
                "ask1Size": "11.7",
            },
        }
    )

    tick = producer._process_public_trade_payload(
        {
            "topic": "publicTrade.BTCUSDT",
            "data": [
                {
                    "s": "BTCUSDT",
                    "p": "62000.75",
                    "v": "0.042",
                    "T": 1_710_000_000_456,
                    "S": "Buy",
                }
            ],
        }
    )

    assert tick is not None
    assert tick.symbol == "BTCUSDT"
    assert tick.price == 62000.75
    assert tick.size == 1
    assert tick.bid_price == 62000.5
    assert tick.ask_price == 62001.0
    assert tick.spread == 0.5

    metadata = json.loads(tick.depth_levels or "{}")
    assert metadata["raw_trade_size"] == "0.042"
    assert metadata["trade_side"] == "Buy"


def test_partial_ticker_update_reuses_previous_quote() -> None:
    producer = _producer()

    producer._process_ticker_payload(
        {
            "topic": "tickers.ETHUSDT",
            "ts": 1_710_000_000_000,
            "data": {
                "bid1Price": "3100.5",
                "ask1Price": "3101.0",
            },
        }
    )
    producer._process_ticker_payload(
        {
            "topic": "tickers.ETHUSDT",
            "ts": 1_710_000_000_500,
            "data": {
                "bid1Price": "3100.75",
                "ask1Price": None,
            },
        }
    )

    quote = producer._latest_quotes["ETHUSDT"]
    assert quote.bid_price == 3100.75
    assert quote.ask_price == 3101.0


def test_process_broker_message_ignores_subscribe_ack() -> None:
    producer = _producer()

    tick = asyncio.run(
        producer._process_broker_message(
            json.dumps({"success": True, "op": "subscribe"})
        )
    )

    assert tick is None
