from __future__ import annotations

import pytest

from brokers.ninjatrader.position_provider import NinjaTraderPositionProvider


def test_positions_snapshot_populates_broker_authoritative_cache() -> None:
    provider = NinjaTraderPositionProvider(cache_ttl=30.0)
    provider.apply_event(
        {
            "type": "connection.status",
            "ts": "2026-03-11T18:00:00Z",
            "payload": {"status": "connected", "connection_id": "nt-live"},
        }
    )
    provider.apply_event(
        {
            "type": "positions.snapshot",
            "ts": "2026-03-11T18:00:01Z",
            "payload": {
                "positions": [
                    {"symbol": "MES", "quantity": 2, "average_price": 6000.5},
                    {"symbol": "MNQ", "quantity": -1, "average_price": 20999.0},
                ]
            },
        }
    )

    positions = {row["symbol"]: row for row in provider.get_positions()}
    assert positions["MES"]["long_short"] == "Long"
    assert positions["MNQ"]["long_short"] == "Short"


def test_position_update_refreshes_cached_snapshot() -> None:
    provider = NinjaTraderPositionProvider(cache_ttl=30.0)
    provider.apply_event(
        {
            "type": "connection.status",
            "ts": "2026-03-11T18:01:00Z",
            "payload": {"status": "connected", "connection_id": "nt-live"},
        }
    )
    provider.apply_event(
        {
            "type": "positions.snapshot",
            "ts": "2026-03-11T18:01:01Z",
            "payload": {"positions": [{"symbol": "MES", "quantity": 2, "average_price": 6000.5}]},
        }
    )
    provider.apply_event(
        {
            "type": "position.update",
            "ts": "2026-03-11T18:01:02Z",
            "payload": {"symbol": "MES", "quantity": 1, "average_price": 6001.25},
        }
    )

    positions = provider.get_positions_cached()
    assert positions[0]["quantity"] == 1
    assert positions[0]["average_price"] == 6001.25


def test_disconnected_state_invalidates_cache_fail_closed() -> None:
    provider = NinjaTraderPositionProvider(cache_ttl=30.0)
    provider.apply_event(
        {
            "type": "connection.status",
            "ts": "2026-03-11T18:02:00Z",
            "payload": {"status": "connected", "connection_id": "nt-live"},
        }
    )
    provider.apply_event(
        {
            "type": "positions.snapshot",
            "ts": "2026-03-11T18:02:01Z",
            "payload": {"positions": [{"symbol": "MES", "quantity": 1, "average_price": 6000.0}]},
        }
    )
    provider.apply_event(
        {
            "type": "connection.status",
            "ts": "2026-03-11T18:02:02Z",
            "payload": {"status": "disconnected", "connection_id": "nt-live"},
        }
    )

    with pytest.raises(RuntimeError, match="not healthy"):
        provider.get_positions_cached()
