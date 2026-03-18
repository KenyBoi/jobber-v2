from __future__ import annotations

import pytest

from services.unified_backend.routers.websocket import (
    _build_ninjatrader_bridge_message,
    _send_ninjatrader_bridge_event,
)


class _FakeWebSocket:
    def __init__(self) -> None:
        self.messages: list[dict] = []

    async def send_json(self, payload: dict) -> None:
        self.messages.append(payload)


def test_build_ninjatrader_order_event_hoists_top_level_fields() -> None:
    message = _build_ninjatrader_bridge_message(
        {
            "type": "order.accepted",
            "timestamp_utc": "2026-03-11T20:00:00Z",
            "source": "ninjatrader",
            "symbol": "MES",
            "order_id": "NT-100",
            "status": "accepted",
        }
    )

    assert message["type"] == "order.accepted"
    assert message["symbol"] == "MES"
    assert message["payload"]["order_id"] == "NT-100"
    assert message["payload"]["status"] == "accepted"


def test_build_ninjatrader_execution_message_preserves_payload() -> None:
    message = _build_ninjatrader_bridge_message(
        {
            "type": "execution.fill",
            "ts": "2026-03-11T20:01:00Z",
            "src": "ninjatrader",
            "symbol": "MNQ",
            "payload": {
                "order_id": "NT-200",
                "fill_price": 21001.25,
                "filled_contracts": 1,
            },
        }
    )

    assert message["type"] == "execution.fill"
    assert message["payload"]["fill_price"] == 21001.25
    assert message["payload"]["filled_contracts"] == 1


@pytest.mark.asyncio
async def test_send_ninjatrader_bridge_event_uses_normalized_message() -> None:
    ws = _FakeWebSocket()

    await _send_ninjatrader_bridge_event(
        ws,
        {
            "type": "position.update",
            "timestamp_utc": "2026-03-11T20:02:00Z",
            "source": "ninjatrader",
            "payload": {"symbol": "MES", "quantity": 2},
        },
    )

    assert ws.messages[0]["type"] == "position.update"
    assert ws.messages[0]["payload"]["quantity"] == 2


def test_build_ninjatrader_bridge_message_rejects_unknown_type() -> None:
    with pytest.raises(ValueError, match="Unsupported NinjaTrader bridge event type"):
        _build_ninjatrader_bridge_message({"type": "mystery.event"})
