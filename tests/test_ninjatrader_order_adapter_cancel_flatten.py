from __future__ import annotations

import json

import pytest

from brokers.ninjatrader.connection_manager import NinjaTraderConnectionManager
from brokers.ninjatrader.order_adapter import NinjaTraderOrderAdapter


@pytest.fixture(autouse=True)
def _clear_claimed_instances() -> None:
    NinjaTraderConnectionManager._claimed_instances.clear()


class _RecordingTransport:
    def __init__(self, manager: NinjaTraderConnectionManager, response) -> None:
        self._manager = manager
        self._response = response
        self.messages: list[dict] = []

    def send(self, message: str) -> None:
        payload = json.loads(message)
        self.messages.append(payload)
        if self._response is not None:
            self._manager.resolve_response(payload["message_id"], self._response)


class _StaticSymbolMapper:
    def resolve(self, normalized_symbol: str) -> str:
        return f"{normalized_symbol} 03-26"


def _connected_manager() -> NinjaTraderConnectionManager:
    manager = NinjaTraderConnectionManager()
    manager.start_session(session_id="session-1")
    manager.mark_connected(transport=object())
    return manager


def test_cancel_order_emits_cancel_envelope_and_returns_true_on_ack() -> None:
    manager = _connected_manager()
    transport = _RecordingTransport(manager, {"response_type": "ACK", "payload": {"status": "Accepted"}})
    adapter = NinjaTraderOrderAdapter(
        {},
        connection_manager=manager,
        symbol_mapper=_StaticSymbolMapper(),
        transport=transport,
    )

    result = adapter.cancel_order("NT-42")

    assert result is True
    sent = transport.messages[0]
    assert sent["message_type"] == "CANCEL"
    assert sent["payload"] == {"order_id": "NT-42"}


def test_cancel_order_fails_closed_on_timeout() -> None:
    manager = _connected_manager()
    adapter = NinjaTraderOrderAdapter(
        {"order_timeout_seconds": 0.01},
        connection_manager=manager,
        symbol_mapper=_StaticSymbolMapper(),
        transport=_RecordingTransport(manager, None),
    )

    assert adapter.cancel_order("NT-99") is False


def test_flatten_all_emits_canonical_envelope_and_returns_true_on_ack() -> None:
    manager = _connected_manager()
    transport = _RecordingTransport(manager, {"payload": {"status": "Flattening"}})
    adapter = NinjaTraderOrderAdapter(
        {"account": "Sim101"},
        connection_manager=manager,
        symbol_mapper=_StaticSymbolMapper(),
        transport=transport,
    )

    result = adapter.flatten_all()

    assert result is True
    sent = transport.messages[0]
    assert sent["message_type"] == "FLATTEN_ALL"
    assert sent["payload"] == {"account": "Sim101"}


def test_flatten_all_fails_closed_when_bridge_is_disconnected() -> None:
    manager = NinjaTraderConnectionManager()
    manager.start_session(session_id="session-2")
    adapter = NinjaTraderOrderAdapter(
        {},
        connection_manager=manager,
        symbol_mapper=_StaticSymbolMapper(),
        transport=_RecordingTransport(manager, {"response_type": "ACK", "payload": {"status": "Accepted"}}),
    )

    assert adapter.flatten_all() is False
