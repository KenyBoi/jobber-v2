from __future__ import annotations

import pytest

from brokers.ninjatrader.connection_manager import NinjaTraderConnectionManager
from brokers.ninjatrader.event_router import NinjaTraderEventRouter
from brokers.ninjatrader.position_provider import NinjaTraderPositionProvider
from services.data_streaming import NinjaTraderStreamAdapter
from services.unified_backend.routers.websocket import _build_ninjatrader_bridge_message


@pytest.mark.asyncio
async def test_readonly_stack_routes_tick_depth_and_positions_end_to_end() -> None:
    manager = NinjaTraderConnectionManager(instance_key="readonly-stack")
    session_id = manager.start_session(session_id="session-nt")
    manager.mark_connected(transport=object())

    router = NinjaTraderEventRouter()
    provider = NinjaTraderPositionProvider(cache_ttl=30.0)
    adapter = NinjaTraderStreamAdapter(symbols=["MES"], trade_read_timeout_seconds=0.01)
    await adapter.connect()

    connection_event = {
        "type": "connection.status",
        "ts": "2026-03-11T19:25:00Z",
        "payload": {"status": "connected", "connection_id": session_id},
    }
    provider.apply_event(connection_event)
    connection_routed = router.route(connection_event)
    connection_message = _build_ninjatrader_bridge_message(connection_routed.websocket_event)

    snapshot_event = {
        "type": "positions.snapshot",
        "ts": "2026-03-11T19:25:01Z",
        "payload": {"positions": [{"symbol": "MES", "quantity": 1, "average_price": 6001.0}]},
    }
    provider.apply_event(snapshot_event)
    positions = provider.get_positions_cached()

    tick_event = {
        "type": "market.tick",
        "symbol": "MES",
        "ts": "2026-03-11T19:25:02Z",
        "payload": {
            "price": 6001.25,
            "size": 2,
            "trade_type": "trade",
            "bid": 6001.0,
            "ask": 6001.5,
            "bid_size": 5,
            "ask_size": 7,
        },
    }
    tick_routed = router.route(tick_event)
    await adapter.ingest_event(tick_event)
    tick_trade = await adapter.stream_trades()
    tick_message = _build_ninjatrader_bridge_message(tick_routed.websocket_event)

    depth_event = {
        "type": "market.depth",
        "symbol": "MES",
        "ts": "2026-03-11T19:25:03Z",
        "payload": {
            "bids": [{"price": 6001.0, "size": 8, "level": 0}],
            "asks": [{"price": 6001.5, "size": 9, "level": 0}],
        },
    }
    depth_routed = router.route(depth_event)
    await adapter.ingest_event(depth_event)
    depth_trade = await adapter.stream_trades()
    depth_message = _build_ninjatrader_bridge_message(depth_routed.websocket_event)

    assert manager.snapshot().connected is True
    assert connection_message["payload"]["status"] == "connected"
    assert positions[0]["symbol"] == "MES"
    assert tick_trade is not None
    assert tick_trade.symbol == "MES"
    assert tick_message["type"] == "market.tick"
    assert depth_trade is not None
    assert depth_trade.bid == 6001.0
    assert depth_message["type"] == "market.depth"

    manager.stop()
