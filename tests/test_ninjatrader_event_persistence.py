from __future__ import annotations

import json

from brokers.ninjatrader.event_router import NinjaTraderEventRouter


class FailingAuditWriter:
    def append(self, event: dict[str, object]) -> bool:
        return False


def _read_jsonl(path) -> list[dict[str, object]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def test_order_event_is_persisted_to_jsonl(tmp_path) -> None:
    audit_log_path = tmp_path / "ninjatrader_audit.jsonl"
    router = NinjaTraderEventRouter(audit_log_path=audit_log_path)

    routed = router.route(
        {
            "type": "order.accepted",
            "ts": "2026-03-11T18:00:00Z",
            "mode": "paper",
            "payload": {
                "order_id": "ord-001",
                "client_order_id": "intent-001",
                "symbol": "MES",
            },
        }
    )

    assert routed.websocket_event is not None
    assert routed.websocket_event["type"] == "order.accepted"
    records = _read_jsonl(audit_log_path)
    assert len(records) == 1
    assert records[0]["type"] == "order.accepted"
    assert records[0]["mode"] == "paper"
    assert records[0]["payload"]["order_id"] == "ord-001"


def test_execution_event_is_persisted_and_exposed_in_memory(tmp_path) -> None:
    audit_log_path = tmp_path / "ninjatrader_audit.jsonl"
    router = NinjaTraderEventRouter(audit_log_path=audit_log_path)

    router.route(
        {
            "type": "execution.update",
            "ts": "2026-03-11T18:01:00Z",
            "src": "ninjatrader-addon",
            "payload": {
                "execution_id": "exec-123",
                "order_id": "ord-001",
                "filled_quantity": 1,
            },
        }
    )

    persisted = router.get_persisted_audit_events()
    assert len(persisted) == 1
    assert persisted[0]["type"] == "execution.update"
    assert persisted[0]["source"] == "ninjatrader-addon"

    records = _read_jsonl(audit_log_path)
    assert records[0]["payload"]["execution_id"] == "exec-123"


def test_system_error_persistence_fails_closed_when_writer_rejects_event() -> None:
    router = NinjaTraderEventRouter(audit_writer=FailingAuditWriter())

    try:
        router.route(
            {
                "type": "system.error",
                "ts": "2026-03-11T18:02:00Z",
                "payload": {
                    "code": "BridgeDown",
                    "message": "Bridge connection lost",
                },
            }
        )
    except RuntimeError as exc:
        assert "system.error" in str(exc)
    else:
        raise AssertionError("Expected system.error persistence failure to raise RuntimeError")
