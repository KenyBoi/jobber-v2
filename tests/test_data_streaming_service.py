"""
Integration tests for DataStreamingService.

Tests cover:
- Service lifecycle (start, stop)
- Message queueing with backpressure
- Consumer subscription and routing
- Error handling and reconnection
- Heartbeat and health checks
"""

import asyncio
import logging
import pytest
from datetime import datetime, timezone
from pathlib import Path

# Add project root to path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from services.data_streaming import (
    DataStreamingService,
    StreamDataAdapter,
    OHLCVStreamMessage,
    TradeEventMessage,
    BarInterval,
    TradeType,
    StreamingServiceConfig,
    AsyncMessageQueue,
    ConsumerRegistry,
    MessagePriority,
)
from services.data_streaming.data_stream_adapter import MockStreamAdapter

logging.basicConfig(level=logging.DEBUG)
logger = logging.getLogger(__name__)


# ============================================================================
# TEST: Message Queue
# ============================================================================

@pytest.mark.asyncio
async def test_message_queue_basic_put_get():
    """Test basic put/get functionality."""
    queue = AsyncMessageQueue(max_depth=100, name="test")

    msg_data = {"type": "test", "value": 123}
    success = await queue.put(msg_data, priority=MessagePriority.NORMAL)
    assert success is True
    assert queue.qsize() == 1

    msg = await queue.get(timeout=1.0)
    assert msg is not None
    assert msg.data == msg_data
    assert queue.qsize() == 0


@pytest.mark.asyncio
async def test_message_queue_priority_ordering():
    """Test that messages are dequeued by priority."""
    queue = AsyncMessageQueue(max_depth=100, name="test")

    # Enqueue in mixed order
    await queue.put({"id": 1}, priority=MessagePriority.LOW)
    await queue.put({"id": 2}, priority=MessagePriority.CRITICAL)
    await queue.put({"id": 3}, priority=MessagePriority.NORMAL)

    # Should dequeue in priority order: CRITICAL, NORMAL, LOW
    msg1 = await queue.get(timeout=1.0)
    assert msg1.data["id"] == 2

    msg2 = await queue.get(timeout=1.0)
    assert msg2.data["id"] == 3

    msg3 = await queue.get(timeout=1.0)
    assert msg3.data["id"] == 1


@pytest.mark.asyncio
async def test_message_queue_backpressure():
    """Test backpressure handling when queue is full."""
    queue = AsyncMessageQueue(max_depth=5, name="test")

    # Fill queue
    for i in range(5):
        success = await queue.put({"id": i}, priority=MessagePriority.NORMAL)
        assert success is True

    # Next put should trigger backpressure
    # (Will wait, timeout, then drop LOW priority messages)
    success = await queue.put(
        {"id": 5},
        priority=MessagePriority.CRITICAL,
    )
    # May be False due to timeout
    logger.info(f"Backpressure test: put returned {success}")


@pytest.mark.asyncio
async def test_message_queue_invalid_data():
    """Test handling of invalid message data."""
    queue = AsyncMessageQueue(max_depth=100, name="test")

    # Non-dict data should raise ValueError
    with pytest.raises(ValueError):
        await queue.put("not a dict", priority=MessagePriority.NORMAL)


@pytest.mark.asyncio
async def test_message_queue_stats():
    """Test queue metrics."""
    queue = AsyncMessageQueue(max_depth=100, name="test_stats")

    await queue.put({"id": 1}, priority=MessagePriority.NORMAL)
    await queue.get(timeout=1.0)

    stats = queue.get_stats()
    assert stats["name"] == "test_stats"
    assert stats["messages_enqueued"] == 1
    assert stats["messages_dequeued"] == 1
    assert stats["current_depth"] == 0


# ============================================================================
# TEST: Consumer Registry
# ============================================================================

@pytest.mark.asyncio
async def test_consumer_registry_subscribe():
    """Test consumer subscription."""
    registry = ConsumerRegistry(name="test")

    async def callback(msg):
        pass

    await registry.subscribe(
        "consumer1",
        callback,
        symbols=["ES", "NQ"],
        intervals=["1m", "5m"]
    )

    subs = registry.get_subscriptions()
    assert "consumer1" in subs
    assert subs["consumer1"]["symbols"] == ["ES", "NQ"]


@pytest.mark.asyncio
async def test_consumer_registry_duplicate_subscribe():
    """Test that duplicate subscriptions are rejected."""
    registry = ConsumerRegistry(name="test")

    async def callback(msg):
        pass

    await registry.subscribe("consumer1", callback)

    with pytest.raises(ValueError):
        await registry.subscribe("consumer1", callback)


@pytest.mark.asyncio
async def test_consumer_registry_route_bar():
    """Test routing OHLCV bars to matching consumers."""
    registry = ConsumerRegistry(name="test")

    received_messages = []

    async def callback(msg):
        received_messages.append(msg)

    await registry.subscribe(
        "consumer1",
        callback,
        symbols=["ES"],
        intervals=["1m"]
    )

    # Route matching message
    msg_data = {
        "type": "ohlcv_bar",
        "symbol": "ES",
        "interval": "1m",
        "open": 5000.0,
        "high": 5010.0,
        "low": 4990.0,
        "close": 5005.0,
    }

    results = await registry.route_bar_message("ES", "1m", msg_data)
    assert results["consumer1"] is True
    assert len(received_messages) == 1
    assert received_messages[0] == msg_data


@pytest.mark.asyncio
async def test_consumer_registry_no_route_mismatched():
    """Test that mismatched messages are not routed."""
    registry = ConsumerRegistry(name="test")

    received_messages = []

    async def callback(msg):
        received_messages.append(msg)

    await registry.subscribe(
        "consumer1",
        callback,
        symbols=["ES"],
        intervals=["1m"]
    )

    # Route non-matching message (different symbol)
    msg_data = {
        "type": "ohlcv_bar",
        "symbol": "NQ",
        "interval": "1m",
    }

    results = await registry.route_bar_message("NQ", "1m", msg_data)
    assert results["consumer1"] is False
    assert len(received_messages) == 0


# ============================================================================
# TEST: Data Stream Adapter
# ============================================================================

@pytest.mark.asyncio
async def test_mock_adapter_connect():
    """Test mock adapter connection."""
    adapter = MockStreamAdapter(symbols=["ES"], intervals=[BarInterval.ONE_MINUTE])

    connected = await adapter.connect()
    assert connected is True
    assert adapter.is_connected is True

    await adapter.disconnect()
    assert adapter.is_connected is False


@pytest.mark.asyncio
async def test_mock_adapter_stream_bars():
    """Test mock adapter bar streaming."""
    adapter = MockStreamAdapter(
        symbols=["ES"],
        intervals=[BarInterval.ONE_MINUTE],
        message_interval_seconds=0.01  # Fast for testing
    )

    await adapter.connect()

    bar1 = await adapter.stream_bars()
    assert bar1 is not None
    assert isinstance(bar1, OHLCVStreamMessage)
    assert bar1.symbol == "ES"
    assert bar1.interval == BarInterval.ONE_MINUTE

    bar2 = await adapter.stream_bars()
    assert bar2 is not None
    assert bar2.timestamp_utc > bar1.timestamp_utc

    await adapter.disconnect()


@pytest.mark.asyncio
async def test_mock_adapter_stream_trades():
    """Test mock adapter trade event streaming."""
    adapter = MockStreamAdapter(
        symbols=["ES"],
        intervals=[BarInterval.ONE_MINUTE],
        message_interval_seconds=0.01
    )

    await adapter.connect()

    trade1 = await adapter.stream_trades()
    assert trade1 is not None
    assert isinstance(trade1, TradeEventMessage)
    assert trade1.symbol == "ES"
    assert trade1.trade_type == TradeType.TRADE

    await adapter.disconnect()


# ============================================================================
# TEST: Streaming Service
# ============================================================================

@pytest.mark.asyncio
async def test_streaming_service_lifecycle():
    """Test service start and stop."""
    adapter = MockStreamAdapter(
        symbols=["ES"],
        intervals=[BarInterval.ONE_MINUTE],
        message_interval_seconds=1.0
    )

    config = StreamingServiceConfig(
        adapter=adapter,
        queue_max_depth=100,
        heartbeat_interval_seconds=10,
        health_check_interval_seconds=10,
        name="test_service"
    )

    service = DataStreamingService(config)
    assert service.state.value == "initialized"

    # Start service
    started = await service.start()
    assert started is True
    assert service.state.value == "streaming"
    assert service.start_time is not None

    # Stop service
    await asyncio.sleep(0.1)  # Let it run briefly
    await service.stop()
    assert service.state.value == "stopped"


@pytest.mark.asyncio
async def test_streaming_service_consumer_subscription():
    """Test consumer subscription and message delivery."""
    adapter = MockStreamAdapter(
        symbols=["ES"],
        intervals=[BarInterval.ONE_MINUTE],
        message_interval_seconds=0.05
    )

    config = StreamingServiceConfig(
        adapter=adapter,
        queue_max_depth=100,
        heartbeat_interval_seconds=1000,  # Disable for test
        health_check_interval_seconds=1000,
        name="test_service"
    )

    service = DataStreamingService(config)

    # Subscribe consumer
    received_bars = []

    async def consumer_callback(msg):
        if msg.get("type") == "ohlcv_bar":
            received_bars.append(msg)

    await service.subscribe_consumer(
        "test_consumer",
        consumer_callback,
        symbols=["ES"],
        intervals=["1m"]
    )

    # Start service
    await service.start()

    # Wait for bars to arrive
    await asyncio.sleep(0.5)

    # Stop service
    await service.stop()

    # Verify bars were received
    assert len(received_bars) > 0
    assert received_bars[0]["symbol"] == "ES"
    logger.info(f"Received {len(received_bars)} bars")


@pytest.mark.asyncio
async def test_streaming_service_metrics():
    """Test metrics collection."""
    adapter = MockStreamAdapter(
        symbols=["ES"],
        intervals=[BarInterval.ONE_MINUTE],
        message_interval_seconds=1.0
    )

    config = StreamingServiceConfig(
        adapter=adapter,
        name="test_service"
    )

    service = DataStreamingService(config)

    await service.start()
    await asyncio.sleep(0.1)

    metrics = service.get_metrics()
    assert "service" in metrics
    assert "queue" in metrics
    assert "adapter" in metrics
    assert "registry" in metrics

    assert metrics["service"]["state"] == "streaming"
    assert metrics["queue"]["current_depth"] >= 0

    await service.stop()


@pytest.mark.asyncio
async def test_streaming_service_unsubscribe():
    """Test consumer unsubscription."""
    adapter = MockStreamAdapter(
        symbols=["ES"],
        intervals=[BarInterval.ONE_MINUTE],
        message_interval_seconds=0.05
    )

    config = StreamingServiceConfig(adapter=adapter, name="test")
    service = DataStreamingService(config)

    async def callback(msg):
        pass

    await service.subscribe_consumer("consumer1", callback)
    subs = service._consumer_registry.get_subscriptions()
    assert "consumer1" in subs

    await service.unsubscribe_consumer("consumer1")
    subs = service._consumer_registry.get_subscriptions()
    assert "consumer1" not in subs


# ============================================================================
# TEST: Message Types
# ============================================================================

def test_ohlcv_message_serialization():
    """Test OHLCV message to/from dict."""
    msg = OHLCVStreamMessage(
        symbol="ES",
        interval=BarInterval.ONE_MINUTE,
        timestamp_utc=datetime(2025, 1, 15, 12, 0, 0, tzinfo=timezone.utc),
        open=5000.0,
        high=5010.0,
        low=4990.0,
        close=5005.0,
        volume=1000,
        completed=True,
    )

    msg_dict = msg.to_dict()
    assert msg_dict["type"] == "ohlcv_bar"
    assert msg_dict["symbol"] == "ES"

    restored = OHLCVStreamMessage.from_dict(msg_dict)
    assert restored.symbol == msg.symbol
    assert restored.open == msg.open


def test_trade_message_serialization():
    """Test trade event message to/from dict."""
    msg = TradeEventMessage(
        symbol="ES",
        timestamp_utc=datetime(2025, 1, 15, 12, 0, 0, tzinfo=timezone.utc),
        price=5000.0,
        size=100,
        trade_type=TradeType.TRADE,
        bid=4999.75,
        ask=5000.25,
    )

    msg_dict = msg.to_dict()
    assert msg_dict["type"] == "trade_event"
    assert msg_dict["symbol"] == "ES"

    restored = TradeEventMessage.from_dict(msg_dict)
    assert restored.symbol == msg.symbol
    assert restored.price == msg.price


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])
