from __future__ import annotations

from services.unified_backend.routers.websocket import _build_ninjatrader_bridge_message


def test_build_ninjatrader_connection_status_message() -> None:
    message = _build_ninjatrader_bridge_message(
        {
            "type": "connection.status",
            "timestamp_utc": "2026-03-11T19:20:00Z",
            "source": "ninjatrader",
            "payload": {"status": "connected", "connection_id": "nt-live"},
        }
    )

    assert message["v"] == 1
    assert message["type"] == "connection.status"
    assert message["payload"]["status"] == "connected"
    assert message["src"] == "ninjatrader"


def test_build_ninjatrader_market_depth_message() -> None:
    message = _build_ninjatrader_bridge_message(
        {
            "type": "market.depth",
            "symbol": "MES",
            "ts": "2026-03-11T19:21:00Z",
            "src": "ninjatrader",
            "mode": "live",
            "payload": {
                "bids": [{"price": 6010.25, "size": 4, "level": 0}],
                "asks": [{"price": 6010.5, "size": 6, "level": 0}],
            },
        }
    )

    assert message["type"] == "market.depth"
    assert message["symbol"] == "MES"
    assert message["payload"]["bids"][0]["price"] == 6010.25
    assert message["payload"]["asks"][0]["size"] == 6
