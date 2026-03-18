from __future__ import annotations

from datetime import timedelta

import pytest

from brokers.ninjatrader.connection_manager import (
    ConnectionHealth,
    NinjaTraderConnectionManager,
)


@pytest.fixture(autouse=True)
def _clear_claimed_instances() -> None:
    NinjaTraderConnectionManager._claimed_instances.clear()


def test_snapshot_exposes_operator_visible_health_timestamps() -> None:
    manager = NinjaTraderConnectionManager()
    manager.start_session(session_id="session-1")
    manager.mark_connected(transport=object())

    snapshot = manager.snapshot()

    assert snapshot.health == ConnectionHealth.HEALTHY
    assert snapshot.last_connected_at is not None
    assert snapshot.last_healthy_at == snapshot.last_connected_at
    assert snapshot.last_health_transition_at == snapshot.last_connected_at
    assert snapshot.last_unhealthy_at is None


def test_stale_heartbeat_records_failure_metrics_once_per_transition() -> None:
    manager = NinjaTraderConnectionManager(staleness_threshold_seconds=60.0)
    manager.start_session()
    manager.mark_connected(transport=object())

    initial = manager.snapshot()
    assert initial.last_heartbeat_ack_at is not None
    stale_at = initial.last_heartbeat_ack_at + timedelta(seconds=61)

    assert manager.evaluate_health(now=stale_at) == ConnectionHealth.STALE
    assert manager.evaluate_health(now=stale_at + timedelta(seconds=5)) == ConnectionHealth.STALE

    snapshot = manager.snapshot()
    assert snapshot.heartbeat_failures == 1
    assert snapshot.last_heartbeat_failure_at == stale_at
    assert snapshot.last_unhealthy_at == stale_at
    assert snapshot.last_health_transition_at == stale_at


def test_reconnect_metrics_track_totals_separately_from_active_backoff() -> None:
    manager = NinjaTraderConnectionManager(reconnect_interval_seconds=5.0)
    manager.start_session()
    manager.mark_connected(transport=object())

    manager.mark_disconnected(reason="bridge lost")
    disconnected = manager.snapshot()

    assert disconnected.last_disconnected_at is not None
    assert disconnected.last_unhealthy_at == disconnected.last_disconnected_at
    assert disconnected.reconnect_attempts_total == 0
    assert disconnected.reconnect_successes == 0

    assert manager.next_reconnect_delay_seconds() == 5.0
    assert manager.next_reconnect_delay_seconds() == 10.0

    reconnecting = manager.snapshot()
    assert reconnecting.reconnect_attempts == 2
    assert reconnecting.reconnect_attempts_total == 2

    manager.mark_connected(transport=object())
    reconnected = manager.snapshot()

    assert reconnected.reconnect_attempts == 0
    assert reconnected.reconnect_attempts_total == 2
    assert reconnected.reconnect_successes == 1
    assert reconnected.last_connected_at is not None
    assert reconnected.last_healthy_at == reconnected.last_connected_at
