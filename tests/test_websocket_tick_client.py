#!/usr/bin/env python3
"""
Tests for websocket_tick_client.py - WebSocket tick streaming client.

Tests cover:
- TickBuffer: bounded buffering, eviction, drain operations
- RealTimeBarAggregator: tick-to-bar aggregation, bucket boundaries
- WebSocketTickClient: configuration, state management, parse logic
- Fallback detection
"""

import time
from datetime import datetime, timezone, timedelta
from unittest.mock import MagicMock, patch

import pytest

from websocket_tick_client import (
    AggregatedBar,
    ConnectionState,
    RawTick,
    RealTimeBarAggregator,
    TickBuffer,
    TickClientStats,
    WebSocketTickClient,
    WebSocketTickClientConfig,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_tick(
    symbol: str = "MNQ",
    price: float = 21000.0,
    size: int = 1,
    ts: datetime | None = None,
) -> RawTick:
    if ts is None:
        ts = datetime.now(timezone.utc)
    return RawTick(
        symbol=symbol,
        price=price,
        size=size,
        timestamp_utc=ts,
        ts_local_ns=time.monotonic_ns(),
    )


# ---------------------------------------------------------------------------
# TickBuffer Tests
# ---------------------------------------------------------------------------

class TestTickBuffer:
    def test_append_and_count(self):
        buf = TickBuffer("MNQ", max_size=100)
        assert buf.count == 0
        tick = _make_tick()
        buf.append(tick)
        assert buf.count == 1
        assert buf.total_received == 1

    def test_bounded_eviction(self):
        buf = TickBuffer("MNQ", max_size=3)
        for i in range(5):
            buf.append(_make_tick(price=100.0 + i))
        assert buf.count == 3
        assert buf.total_received == 5
        assert buf.evicted == 2

    def test_drain_all(self):
        buf = TickBuffer("MNQ", max_size=10)
        for _ in range(5):
            buf.append(_make_tick())
        ticks = buf.drain_all()
        assert len(ticks) == 5
        assert buf.count == 0

    def test_drain_since(self):
        now = datetime(2026, 2, 12, 10, 0, 0, tzinfo=timezone.utc)
        buf = TickBuffer("MNQ", max_size=100)
        for i in range(5):
            ts = now + timedelta(seconds=i)
            buf.append(_make_tick(ts=ts))

        # Drain since second 2
        since = now + timedelta(seconds=2)
        ticks = buf.drain_since(since)
        assert len(ticks) == 3  # seconds 2, 3, 4

    def test_last_tick_ts(self):
        ts = datetime(2026, 2, 12, 12, 0, 0, tzinfo=timezone.utc)
        buf = TickBuffer("MNQ", max_size=10)
        assert buf.last_tick_ts is None
        buf.append(_make_tick(ts=ts))
        assert buf.last_tick_ts == ts


# ---------------------------------------------------------------------------
# RealTimeBarAggregator Tests
# ---------------------------------------------------------------------------

class TestRealTimeBarAggregator:
    def test_single_tick_no_bar_emitted(self):
        agg = RealTimeBarAggregator("MNQ", interval_secs=1)
        ts = datetime(2026, 2, 12, 10, 0, 0, tzinfo=timezone.utc)
        result = agg.process_tick(_make_tick(price=100.0, ts=ts))
        # First tick starts a bar, nothing emitted yet
        assert result is None
        assert agg.bars_emitted == 0

    def test_bar_emitted_on_bucket_change(self):
        agg = RealTimeBarAggregator("MNQ", interval_secs=1)
        ts1 = datetime(2026, 2, 12, 10, 0, 0, tzinfo=timezone.utc)
        ts2 = datetime(2026, 2, 12, 10, 0, 0, 500000, tzinfo=timezone.utc)
        ts3 = datetime(2026, 2, 12, 10, 0, 1, tzinfo=timezone.utc)  # New second

        agg.process_tick(_make_tick(price=100.0, size=1, ts=ts1))
        agg.process_tick(_make_tick(price=101.0, size=2, ts=ts2))

        # ts3 crosses into a new bucket, should emit the first bar
        bar = agg.process_tick(_make_tick(price=102.0, size=3, ts=ts3))
        assert bar is not None
        assert bar.open == 100.0
        assert bar.close == 101.0
        assert bar.high == 101.0
        assert bar.low == 100.0
        assert bar.volume == 3  # 1 + 2
        assert bar.tick_count == 2
        assert bar.bar_type == "1s"
        assert agg.bars_emitted == 1

    def test_ohlcv_correctness(self):
        agg = RealTimeBarAggregator("MNQ", interval_secs=5)
        base_ts = datetime(2026, 2, 12, 10, 0, 0, tzinfo=timezone.utc)

        ticks = [
            (100.0, 1, 0.0),
            (105.0, 2, 0.5),
            (98.0, 3, 1.0),
            (102.0, 1, 2.0),
        ]
        for price, size, offset in ticks:
            ts = base_ts + timedelta(seconds=offset)
            agg.process_tick(_make_tick(price=price, size=size, ts=ts))

        # Trigger new bucket
        bar = agg.process_tick(
            _make_tick(price=110.0, ts=base_ts + timedelta(seconds=5))
        )
        assert bar is not None
        assert bar.open == 100.0
        assert bar.high == 105.0
        assert bar.low == 98.0
        assert bar.close == 102.0
        assert bar.volume == 7  # 1+2+3+1
        assert bar.tick_count == 4

    def test_flush_emits_current_bar(self):
        agg = RealTimeBarAggregator("MNQ", interval_secs=1)
        ts = datetime(2026, 2, 12, 10, 0, 0, tzinfo=timezone.utc)
        agg.process_tick(_make_tick(price=100.0, ts=ts))
        bar = agg.flush()
        assert bar is not None
        assert bar.open == 100.0
        assert bar.close == 100.0
        assert agg.bars_emitted == 1

    def test_flush_none_when_empty(self):
        agg = RealTimeBarAggregator("MNQ", interval_secs=1)
        assert agg.flush() is None

    def test_on_bar_callback(self):
        bars_received = []
        agg = RealTimeBarAggregator(
            "MNQ", interval_secs=1, on_bar=lambda b: bars_received.append(b)
        )
        base = datetime(2026, 2, 12, 10, 0, 0, tzinfo=timezone.utc)
        agg.process_tick(_make_tick(price=100.0, ts=base))
        agg.process_tick(
            _make_tick(price=101.0, ts=base + timedelta(seconds=1))
        )
        assert len(bars_received) == 1
        assert bars_received[0].open == 100.0


# ---------------------------------------------------------------------------
# WebSocketTickClient Tests
# ---------------------------------------------------------------------------

class TestWebSocketTickClientConfig:
    def test_default_config(self):
        cfg = WebSocketTickClientConfig(symbols=["MNQ", "MES"])
        assert len(cfg.symbols) == 2
        assert cfg.initial_backoff_secs == 1.0
        assert cfg.max_backoff_secs == 32.0
        assert cfg.bar_interval_secs == 1

    def test_ws_url_template(self):
        cfg = WebSocketTickClientConfig(symbols=["MNQ"])
        url = cfg.ws_url_template.format(symbol="MNQ")
        assert "MNQ" in url
        assert url.startswith("wss://")


class TestWebSocketTickClientParsing:
    """Test the _parse_tick method."""

    def _make_client(self):
        cfg = WebSocketTickClientConfig(symbols=["MNQ"])
        return WebSocketTickClient(
            config=cfg,
            get_token_func=lambda: "test_token",
        )

    def test_parse_valid_tick(self):
        client = self._make_client()
        data = {
            "Symbol": "MNQ",
            "Last": 21050.25,
            "Volume": 5,
            "TradeTime": "2026-02-12T10:00:00Z",
        }
        tick = client._parse_tick("MNQ", data)
        assert tick is not None
        assert tick.symbol == "MNQ"
        assert tick.price == 21050.25
        assert tick.size == 5

    def test_parse_heartbeat_returns_none(self):
        client = self._make_client()
        # Empty message (heartbeat)
        assert client._parse_tick("MNQ", {}) is None
        # Explicit heartbeat
        assert client._parse_tick("MNQ", {"Type": "Heartbeat"}) is None
        assert client._parse_tick("MNQ", {"Heartbeat": True}) is None

    def test_parse_symbol_mismatch_returns_none(self):
        client = self._make_client()
        data = {"Symbol": "MES", "Last": 5000.0, "Volume": 1}
        tick = client._parse_tick("MNQ", data)
        assert tick is None

    def test_parse_invalid_price_returns_none(self):
        client = self._make_client()
        data = {"Symbol": "MNQ", "Last": -1, "Volume": 1}
        tick = client._parse_tick("MNQ", data)
        assert tick is None

    def test_parse_no_price_returns_none(self):
        """Quote-only message with no Last/Close returns None."""
        client = self._make_client()
        data = {"Symbol": "MNQ", "Bid": 5000.0, "Ask": 5001.0}
        tick = client._parse_tick("MNQ", data)
        assert tick is None

    def test_parse_with_l1_data(self):
        client = self._make_client()
        data = {
            "Symbol": "MNQ",
            "Last": 21050.25,
            "Volume": 3,
            "TradeTime": "2026-02-12T10:00:00Z",
            "Bid": 21050.0,
            "Ask": 21050.50,
        }
        tick = client._parse_tick("MNQ", data)
        assert tick is not None
        assert tick.bid_price == 21050.0
        assert tick.ask_price == 21050.50

    def test_parse_alternative_key_names(self):
        """Test flexible key name support."""
        client = self._make_client()
        data = {
            "symbol": "MNQ",
            "close": 21050.25,
            "volume": 2,
            "timestamp": "2026-02-12T10:00:00+00:00",
        }
        tick = client._parse_tick("MNQ", data)
        assert tick is not None
        assert tick.price == 21050.25
        assert tick.size == 2


class TestWebSocketTickClientState:
    def test_initial_state(self):
        cfg = WebSocketTickClientConfig(symbols=["MNQ"])
        client = WebSocketTickClient(
            config=cfg,
            get_token_func=lambda: "test_token",
        )
        assert client.stats.connection_state == ConnectionState.DISCONNECTED
        assert not client.is_connected
        assert client.should_use_fallback

    def test_buffers_created_per_symbol(self):
        cfg = WebSocketTickClientConfig(symbols=["MNQ", "MES"])
        client = WebSocketTickClient(
            config=cfg,
            get_token_func=lambda: "test_token",
        )
        assert "MNQ" in client._buffers
        assert "MES" in client._buffers

    def test_aggregators_created_per_symbol(self):
        cfg = WebSocketTickClientConfig(symbols=["MNQ", "MES"])
        client = WebSocketTickClient(
            config=cfg,
            get_token_func=lambda: "test_token",
        )
        assert "MNQ" in client._aggregators
        assert "MES" in client._aggregators

    def test_get_status(self):
        cfg = WebSocketTickClientConfig(symbols=["MNQ"])
        client = WebSocketTickClient(
            config=cfg,
            get_token_func=lambda: "test_token",
        )
        status = client.get_status()
        assert "connection_state" in status
        assert "ticks_received" in status
        assert "per_symbol" in status
        assert "MNQ" in status["per_symbol"]

    def test_should_use_fallback_states(self):
        cfg = WebSocketTickClientConfig(symbols=["MNQ"])
        client = WebSocketTickClient(
            config=cfg,
            get_token_func=lambda: "test_token",
        )
        # Default: DISCONNECTED -> should fallback
        assert client.should_use_fallback

        # Simulate CONNECTED
        client.stats.connection_state = ConnectionState.CONNECTED
        assert not client.should_use_fallback

        # Simulate FALLBACK
        client.stats.connection_state = ConnectionState.FALLBACK
        assert client.should_use_fallback

        # Simulate FAILED
        client.stats.connection_state = ConnectionState.FAILED
        assert client.should_use_fallback

        # Simulate RECONNECTING (should NOT fallback yet)
        client.stats.connection_state = ConnectionState.RECONNECTING
        assert not client.should_use_fallback


class TestTickClientStats:
    def test_avg_latency_none_when_no_data(self):
        stats = TickClientStats()
        assert stats.avg_latency_ms is None

    def test_avg_latency_calculation(self):
        stats = TickClientStats()
        stats.latency_sum_ms = 150.0
        stats.latency_count = 3
        assert stats.avg_latency_ms == pytest.approx(50.0)

    def test_uptime_zero_when_not_connected(self):
        stats = TickClientStats()
        assert stats.uptime_secs == 0.0


class TestAggregatedBar:
    def test_to_dict(self):
        bar = AggregatedBar(
            symbol="MNQ",
            bar_type="1s",
            start_ts=datetime(2026, 2, 12, 10, 0, 0, tzinfo=timezone.utc),
            end_ts=datetime(2026, 2, 12, 10, 0, 0, 500000, tzinfo=timezone.utc),
            open=100.0,
            high=105.0,
            low=98.0,
            close=102.0,
            volume=10,
            tick_count=4,
        )
        d = bar.to_dict()
        assert d["symbol"] == "MNQ"
        assert d["bar_type"] == "1s"
        assert d["open"] == 100.0
        assert d["high"] == 105.0
        assert d["low"] == 98.0
        assert d["close"] == 102.0
        assert d["volume"] == 10
        assert d["tick_count"] == 4
        assert "start_ts_exchange" in d
        assert "end_ts_exchange" in d


class TestGapDetection:
    def test_gap_detected(self):
        cfg = WebSocketTickClientConfig(
            symbols=["MNQ"],
            max_tick_gap_secs=2.0,
        )
        client = WebSocketTickClient(
            config=cfg,
            get_token_func=lambda: "test_token",
        )

        # Add a first tick to buffer
        base_ts = datetime(2026, 2, 12, 10, 0, 0, tzinfo=timezone.utc)
        tick1 = _make_tick(ts=base_ts)
        client._buffers["MNQ"].append(tick1)

        # Tick with 5s gap should trigger gap detection
        tick2 = _make_tick(ts=base_ts + timedelta(seconds=5))
        client._detect_gap("MNQ", tick2)
        assert client.stats.gap_count == 1

    def test_no_gap_within_threshold(self):
        cfg = WebSocketTickClientConfig(
            symbols=["MNQ"],
            max_tick_gap_secs=5.0,
        )
        client = WebSocketTickClient(
            config=cfg,
            get_token_func=lambda: "test_token",
        )

        base_ts = datetime(2026, 2, 12, 10, 0, 0, tzinfo=timezone.utc)
        tick1 = _make_tick(ts=base_ts)
        client._buffers["MNQ"].append(tick1)

        tick2 = _make_tick(ts=base_ts + timedelta(seconds=3))
        client._detect_gap("MNQ", tick2)
        assert client.stats.gap_count == 0


class TestLatencyTracking:
    def test_latency_recorded(self):
        cfg = WebSocketTickClientConfig(symbols=["MNQ"])
        client = WebSocketTickClient(
            config=cfg,
            get_token_func=lambda: "test_token",
        )
        # Create a tick with timestamp 100ms in the past
        ts = datetime.now(timezone.utc) - timedelta(milliseconds=100)
        tick = _make_tick(ts=ts)
        client._record_latency(tick)
        assert client.stats.latency_count == 1
        # Latency should be approximately 100ms (with some tolerance)
        assert client.stats.latency_sum_ms >= 50  # Allow for timing variance
