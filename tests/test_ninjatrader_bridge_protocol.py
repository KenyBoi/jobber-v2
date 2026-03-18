from __future__ import annotations

import json

import pytest

from brokers.ninjatrader.bridge_protocol import (
    CommandType,
    MessageEnvelope,
    MessageParser,
    OrderAction,
    OrderType,
    ResponseType,
    build_cancel_order,
    build_limit_order,
    build_market_order,
)


def test_message_envelope_roundtrip_preserves_fields() -> None:
    envelope = MessageEnvelope.create(
        message_type=CommandType.HEARTBEAT.value,
        message_id="msg-001",
        payload={"client_timestamp": "2026-03-11T12:00:00Z"},
    )

    parsed = MessageEnvelope.from_json(envelope.to_json())

    assert parsed.protocol_version == envelope.protocol_version
    assert parsed.message_type == CommandType.HEARTBEAT.value
    assert parsed.message_id == "msg-001"
    assert parsed.payload == {"client_timestamp": "2026-03-11T12:00:00Z"}


def test_build_market_order_emits_expected_command_payload() -> None:
    payload = json.loads(
        build_market_order(
            instrument="MES 03-26",
            action=OrderAction.BUY.value,
            quantity=2,
            message_id="market-001",
            account="Sim101",
        )
    )

    assert payload["message_type"] == CommandType.ORDER.value
    assert payload["message_id"] == "market-001"
    assert payload["payload"]["instrument"] == "MES 03-26"
    assert payload["payload"]["action"] == OrderAction.BUY.value
    assert payload["payload"]["order_type"] == OrderType.MARKET.value
    assert payload["payload"]["quantity"] == 2
    assert payload["payload"]["account"] == "Sim101"
    assert "limit_price" not in payload["payload"]


def test_build_limit_order_includes_limit_price() -> None:
    payload = json.loads(
        build_limit_order(
            instrument="MNQ 03-26",
            action=OrderAction.SELL.value,
            quantity=1,
            limit_price=21000.25,
            message_id="limit-001",
        )
    )

    assert payload["message_type"] == CommandType.ORDER.value
    assert payload["payload"]["order_type"] == OrderType.LIMIT.value
    assert payload["payload"]["limit_price"] == 21000.25
    assert payload["payload"]["action"] == OrderAction.SELL.value


def test_build_cancel_order_emits_cancel_command() -> None:
    payload = json.loads(build_cancel_order(order_id="NT-42", message_id="cancel-001"))

    assert payload["message_type"] == CommandType.CANCEL.value
    assert payload["message_id"] == "cancel-001"
    assert payload["payload"] == {"order_id": "NT-42"}


def test_message_parser_rejects_unknown_message_type() -> None:
    envelope = MessageEnvelope.create(
        message_type="UNKNOWN",
        message_id="reject-001",
        payload={"status": "bad"},
    )

    with pytest.raises(ValueError, match="Unknown message type"):
        MessageParser.parse(envelope.to_json())


def test_message_parser_parses_ack_response() -> None:
    envelope = MessageEnvelope.create(
        message_type=ResponseType.ACK.value,
        message_id="ack-001",
        payload={
            "order_id": "NT-100",
            "instrument": "MES 03-26",
            "action": OrderAction.BUY.value,
            "quantity": 1,
            "status": "Accepted",
        },
    )

    response_type, response = MessageParser.parse(envelope.to_json())

    assert response_type == ResponseType.ACK
    assert response.order_id == "NT-100"
    assert response.instrument == "MES 03-26"
    assert response.status == "Accepted"
