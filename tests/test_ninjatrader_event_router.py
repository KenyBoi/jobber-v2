from __future__ import annotations

from datetime import datetime, timezone

from brokers.ninjatrader.event_router import NinjaTraderEventRouter
from services.data_streaming.data_stream_adapter import TradeType


def test_route_market_tick_creates_trade_event_and_websocket_payload() -> None:
    router = NinjaTraderEventRouter()

    routed = router.route(
        {
            "type": "market.tick",
            "symbol": "MES",
            "ts": "2026-03-11T17:00:00Z",
            "src": "ninjatrader",
            "payload": {
                "price": 6010.25,
                "size": 3,
                "trade_type": "trade",
                "bid": 6010.0,
                "ask": 6010.5,
                "bid_size": 7,
                "ask_size": 9,
            },
        }
    )

    assert routed.trade_event is not None
    assert routed.trade_event.symbol == "MES"
    assert routed.trade_event.trade_type is TradeType.TRADE
    assert routed.websocket_event is not None
    assert routed.websocket_event["type"] == "market.tick"


def test_positions_snapshot_and_update_refresh_position_cache() -> None:
    router = NinjaTraderEventRouter()

    router.route(
        {
            "type": "positions.snapshot",
            "ts": "2026-03-11T17:00:00Z",
            "payload": {
                "positions": [
                    {"symbol": "MES", "quantity": 2, "average_price": 6000.5},
                    {"symbol": "MNQ", "quantity": -1, "average_price": 21000.0},
                ]
            },
        }
    )
    router.route(
        {
            "type": "position.update",
            "ts": datetime(2026, 3, 11, 17, 1, tzinfo=timezone.utc),
            "payload": {"symbol": "MES", "quantity": 1, "average_price": 6001.25},
        }
    )

    positions = {row["symbol"]: row for row in router.get_positions()}
    assert positions["MES"]["quantity"] == 1
    assert positions["MES"]["long_short"] == "Long"
    assert positions["MNQ"]["long_short"] == "Short"


def test_route_market_depth_keeps_best_levels_in_payload() -> None:
    router = NinjaTraderEventRouter()

    routed = router.route(
        {
            "type": "market.depth",
            "symbol": "MES",
            "ts": "2026-03-11T17:02:00Z",
            "payload": {
                "bids": [{"price": 6009.75, "size": 4, "level": 0}],
                "asks": [{"price": 6010.25, "size": 6, "level": 0}],
            },
        }
    )

    assert routed.depth_event is not None
    assert routed.depth_event["payload"]["bids"][0]["price"] == 6009.75
    assert routed.depth_event["payload"]["asks"][0]["size"] == 6
