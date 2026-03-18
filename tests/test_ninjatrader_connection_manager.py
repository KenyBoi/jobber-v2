from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from brokers.ninjatrader.connection_manager import (
    ConnectionHealth,
    NinjaTraderConnectionManager,
)


@pytest.fixture(autouse=True)
def _clear_claimed_instances() -> None:
    NinjaTraderConnectionManager._claimed_instances.clear()


def test_start_session_claims_single_instance_key() -> None:
    primary = NinjaTraderConnectionManager(instance_key="paper-1")
    secondary = NinjaTraderConnectionManager(instance_key="paper-1")

    session_id = primary.start_session()

    assert session_id
    with pytest.raises(RuntimeError, match="already has an active session"):
        secondary.start_session()

    primary.stop()


def test_register_request_and_resolve_response_roundtrip() -> None:
    manager = NinjaTraderConnectionManager()
    manager.start_session(session_id="session-1")
    manager.mark_connected(transport=object())

    request_id, future = manager.register_request("msg-42")

    assert request_id == "msg-42"
    assert manager.resolve_response("msg-42", {"status": "ok"}) is True
    assert future.result() == {"status": "ok"}
    assert manager.snapshot().pending_request_count == 0


def test_mark_disconnected_fails_pending_requests_fail_closed() -> None:
    manager = NinjaTraderConnectionManager()
    manager.start_session()
    manager.mark_connected(transport=object())
    _, future = manager.register_request("msg-99")

    manager.mark_disconnected(reason="bridge lost")

    with pytest.raises(RuntimeError, match="bridge lost"):
        future.result()
    assert manager.snapshot().health == ConnectionHealth.DISCONNECTED


def test_stale_heartbeat_marks_session_unhealthy_and_reconnectable() -> None:
    manager = NinjaTraderConnectionManager(staleness_threshold_seconds=60.0)
    manager.start_session()
    manager.mark_connected(transport=object())

    stale_now = datetime.now(timezone.utc) + timedelta(seconds=61)

    assert manager.evaluate_health(now=stale_now) == ConnectionHealth.STALE
    assert manager.should_reconnect(now=stale_now) is True


def test_next_reconnect_delay_uses_exponential_backoff_and_resets_on_connect() -> None:
    manager = NinjaTraderConnectionManager(reconnect_interval_seconds=5.0)
    manager.start_session()

    assert manager.next_reconnect_delay_seconds() == 5.0
    assert manager.next_reconnect_delay_seconds() == 10.0
    assert manager.next_reconnect_delay_seconds() == 20.0
    assert manager.next_reconnect_delay_seconds() == 40.0

    manager.mark_connected(transport=object())
    assert manager.snapshot().reconnect_attempts == 0
