from __future__ import annotations

import json
import time

import pytest

from brokers.ninjatrader.bridge_protocol import OrderAckResponse, OrderRejectResponse
from brokers.ninjatrader.connection_manager import NinjaTraderConnectionManager
from brokers.ninjatrader.order_adapter import NinjaTraderOrderAdapter
from futures_order_models import (
    ExecutionFailureReason,
    ExecutionStatus,
    FuturesOrderRequest,
)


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


def _build_request(**overrides) -> FuturesOrderRequest:
    payload = {
        "symbol": "MESH26",
        "side": "BUY",
        "contracts": 2.0,
        "order_type": "MARKET",
        "limit_price": None,
        "reduce_only": False,
        "normalized_symbol": "MES",
        "timestamp": time.time(),
        "stop_price": None,
    }
    payload.update(overrides)
    return FuturesOrderRequest(**payload)


def _connected_manager() -> NinjaTraderConnectionManager:
    manager = NinjaTraderConnectionManager()
    manager.start_session(session_id="session-1")
    manager.mark_connected(transport=object())
    return manager


def test_submit_order_emits_canonical_market_command_and_maps_ack() -> None:
    manager = _connected_manager()
    response = OrderAckResponse(
        order_id="NT-100",
        instrument="MES 03-26",
        action="Buy",
        quantity=2,
        status="Accepted",
    )
    transport = _RecordingTransport(manager, response)
    adapter = NinjaTraderOrderAdapter(
        {"account": "Sim101"},
        connection_manager=manager,
        symbol_mapper=_StaticSymbolMapper(),
        transport=transport,
    )

    result = adapter.submit_order(_build_request())

    assert result.status == ExecutionStatus.ACCEPTED
    assert result.order_id == "NT-100"
    assert result.trading_symbol == "MES 03-26"
    sent = transport.messages[0]
    assert sent["message_type"] == "ORDER"
    assert sent["payload"]["instrument"] == "MES 03-26"
    assert sent["payload"]["action"] == "Buy"
    assert sent["payload"]["order_type"] == "Market"
    assert sent["payload"]["quantity"] == 2
    assert sent["payload"]["account"] == "Sim101"


def test_submit_order_rejects_invalid_limit_request_fail_closed() -> None:
    manager = _connected_manager()
    adapter = NinjaTraderOrderAdapter(
        {},
        connection_manager=manager,
        symbol_mapper=_StaticSymbolMapper(),
        transport=_RecordingTransport(manager, None),
    )

    result = adapter.submit_order(_build_request(order_type="LIMIT"))

    assert result.status == ExecutionStatus.REJECTED
    assert result.failure_reason == ExecutionFailureReason.INVALID_ORDER_TYPE
    assert "limit_price" in str(result.failure_detail)


def test_submit_order_marks_ack_timeout_as_failed_network_error() -> None:
    manager = _connected_manager()
    adapter = NinjaTraderOrderAdapter(
        {"order_timeout_seconds": 0.01},
        connection_manager=manager,
        symbol_mapper=_StaticSymbolMapper(),
        transport=_RecordingTransport(manager, None),
    )

    result = adapter.submit_order(_build_request())

    assert result.status == ExecutionStatus.FAILED
    assert result.failure_reason == ExecutionFailureReason.NETWORK_ERROR
    assert result.poll_timeout is True


def test_submit_order_maps_reject_payload_to_rejected_result() -> None:
    manager = _connected_manager()
    response = OrderRejectResponse(
        order_id="NT-404",
        instrument="MES 03-26",
        action="Buy",
        reason="Account blocked",
        error_code="AUTH_DENIED",
    )
    adapter = NinjaTraderOrderAdapter(
        {},
        connection_manager=manager,
        symbol_mapper=_StaticSymbolMapper(),
        transport=_RecordingTransport(manager, response),
    )

    result = adapter.submit_order(_build_request())

    assert result.status == ExecutionStatus.REJECTED
    assert result.order_id == "NT-404"
    assert result.failure_reason == ExecutionFailureReason.API_ERROR
    assert result.failure_detail == "Account blocked"
