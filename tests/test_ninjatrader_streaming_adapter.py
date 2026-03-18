from __future__ import annotations

import pytest

from services.data_streaming.data_stream_adapter import TradeType
from services.data_streaming.ninjatrader_adapter import NinjaTraderStreamAdapter


@pytest.mark.asyncio
async def test_adapter_connect_and_health_check() -> None:
    adapter = NinjaTraderStreamAdapter(symbols=["MES"])

    assert await adapter.connect() is True
    assert await adapter.health_check() is True
    assert adapter.is_connected is True


@pytest.mark.asyncio
async def test_ingest_tick_event_streams_trade_message() -> None:
    adapter = NinjaTraderStreamAdapter(symbols=["MES"], trade_read_timeout_seconds=0.01)
    await adapter.connect()

    await adapter.ingest_event(
        {
            "type": "market.tick",
            "symbol": "MES",
            "ts": "2026-03-11T17:05:00Z",
            "payload": {
                "price": 6011.0,
                "size": 2,
                "trade_type": "trade",
                "bid": 6010.75,
                "ask": 6011.25,
                "bid_size": 5,
                "ask_size": 8,
            },
        }
    )

    trade = await adapter.stream_trades()
    assert trade is not None
    assert trade.symbol == "MES"
    assert trade.trade_type is TradeType.TRADE
    assert adapter.messages_received == 1


@pytest.mark.asyncio
async def test_ingest_depth_event_builds_trade_like_quote_message() -> None:
    adapter = NinjaTraderStreamAdapter(symbols=["MES"], trade_read_timeout_seconds=0.01)
    await adapter.connect()

    await adapter.ingest_event(
        {
            "type": "market.depth",
            "symbol": "MES",
            "ts": "2026-03-11T17:06:00Z",
            "payload": {
                "bids": [{"price": 6010.5, "size": 9, "level": 0}],
                "asks": [{"price": 6010.75, "size": 11, "level": 0}],
            },
        }
    )

    trade = await adapter.stream_trades()
    assert trade is not None
    assert trade.trade_type is TradeType.BID
    assert trade.bid == 6010.5
    assert trade.ask == 6010.75
    assert adapter.get_latest_depth("MES") is not None
