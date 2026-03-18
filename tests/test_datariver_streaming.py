"""
Tests for DataRiver Wire Protocol v1 streaming support.

Tests the backend WebSocket endpoint's ability to:
- Accept subscribe/unsubscribe requests
- Stream market.tick events  
- Handle multiple simultaneous subscriptions
- Clean up on disconnect
"""

import asyncio
import json
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

# Test that we can import the streaming components
from services.data_hub import DeterministicTickGenerator, StreamManager
from services.unified_backend.routers.websocket import (
    _streaming_requests,
    _handle_subscribe_market_data,
    _handle_unsubscribe_market_data,
    _stream_market_ticks,
    set_streaming_service,
)


class MockWebSocket:
    """Mock WebSocket for testing."""
    
    def __init__(self):
        self.sent_messages = []
        self.closed = False
    
    async def send_json(self, data):
        """Record sent JSON message."""
        self.sent_messages.append(data)
        if self.closed:
            raise RuntimeError("WebSocket connection closed")
    
    async def receive_text(self):
        """Not implemented for this mock."""
        raise NotImplementedError("Use MockWebSocket for testing handlers only")


@pytest.fixture(autouse=True)
def reset_streaming_runtime():
    """Reset shared streaming runtime globals between tests."""
    set_streaming_service(None)
    _streaming_requests.clear()
    yield
    set_streaming_service(None)
    _streaming_requests.clear()


def _make_mock_streaming_service(symbols: list[str] | None = None):
    adapter = SimpleNamespace(name="mock", symbols=symbols or ["ES", "NQ", "CL"])
    config = SimpleNamespace(adapter=adapter)
    return SimpleNamespace(
        config=config,
        subscribe_consumer=AsyncMock(),
        unsubscribe_consumer=AsyncMock(),
    )


def test_tick_generator_deterministic():
    """Test that tick generator produces deterministic sequences."""
    gen1 = DeterministicTickGenerator(
        symbol="ES",
        start_price=5234.50,
        seed=42
    )
    gen2 = DeterministicTickGenerator(
        symbol="ES",
        start_price=5234.50,
        seed=42
    )
    
    # Generate sequences with same seed
    ticks1 = gen1.next_ticks(10)
    ticks2 = gen2.next_ticks(10)
    
    # Should be identical
    assert len(ticks1) == len(ticks2)
    for t1, t2 in zip(ticks1, ticks2):
        assert t1.symbol == t2.symbol
        assert t1.bid == t2.bid
        assert t1.ask == t2.ask
        assert t1.price == t2.price


def test_tick_generator_fields():
    """Test that tick generator produces valid tick data."""
    gen = DeterministicTickGenerator(
        symbol="NQ",
        start_price=12000.00,
        seed=12345
    )
    
    tick = gen.next_tick()
    
    # Verify all fields are present and valid
    assert tick.symbol == "NQ"
    assert tick.bid > 0
    assert tick.ask > tick.bid
    assert tick.bid_size > 0
    assert tick.ask_size > 0
    assert tick.price > 0
    assert tick.volume >= 0
    assert tick.timestamp is not None
    assert tick.timestamp.tzinfo is not None  # Should be UTC


def test_stream_manager_subscribe():
    """Test subscription management."""
    manager = StreamManager()
    
    # Subscribe to symbols
    success, msg = manager.subscribe(["ES", "NQ"])
    assert success
    assert "ES" in manager.get_subscriptions()
    assert "NQ" in manager.get_subscriptions()
    
    # Check individual subscription
    assert manager.is_subscribed_to("ES")
    assert not manager.is_subscribed_to("CL")


def test_stream_manager_unsubscribe():
    """Test unsubscription management."""
    manager = StreamManager()
    
    # Subscribe then unsubscribe
    manager.subscribe(["ES", "NQ", "CL"])
    success, msg = manager.unsubscribe(["ES"])
    assert success
    assert not manager.is_subscribed_to("ES")
    assert manager.is_subscribed_to("NQ")
    assert manager.is_subscribed_to("CL")


def test_stream_manager_invalid_subscribe():
    """Test validation of subscribe requests."""
    manager = StreamManager()
    
    # Empty list
    success, msg = manager.subscribe([])
    assert not success
    
    # Invalid symbol (None in list)
    success, msg = manager.subscribe([None])
    assert not success


@pytest.mark.asyncio
async def test_handle_subscribe_market_data():
    """Test subscribe_market_data action handler."""
    ws = MockWebSocket()
    manager = StreamManager()
    message = {
        "type": "request",
        "action": "subscribe_market_data",
        "symbols": ["ES", "NQ"],
        "stream": "ticks"
    }
    
    await _handle_subscribe_market_data(ws, manager, message)
    
    # Verify response was sent
    assert len(ws.sent_messages) > 0
    response = ws.sent_messages[0]
    assert response["type"] == "response"
    assert response["action"] == "subscribe_market_data"
    assert response["status"] == "accepted"
    assert set(response["symbols"]) == {"ES", "NQ"}
    
    # Verify subscriptions were recorded
    assert manager.is_subscribed_to("ES")
    assert manager.is_subscribed_to("NQ")


@pytest.mark.asyncio
async def test_handle_subscribe_invalid_symbols():
    """Test subscribe_market_data with invalid symbols."""
    ws = MockWebSocket()
    manager = StreamManager()
    message = {
        "type": "request",
        "action": "subscribe_market_data",
        "symbols": [],  # Invalid: empty
    }
    
    await _handle_subscribe_market_data(ws, manager, message)
    
    # Should get rejection
    response = ws.sent_messages[0]
    assert response["status"] == "rejected"


@pytest.mark.asyncio
async def test_handle_unsubscribe_market_data():
    """Test unsubscribe_market_data action handler."""
    ws = MockWebSocket()
    manager = StreamManager()
    
    # First subscribe
    manager.subscribe(["ES", "NQ"])
    ws.sent_messages.clear()
    
    # Now unsubscribe
    message = {
        "type": "request",
        "action": "unsubscribe_market_data",
        "symbols": ["ES"]
    }
    
    await _handle_unsubscribe_market_data(ws, manager, message)
    
    # Verify response
    response = ws.sent_messages[0]
    assert response["type"] == "response"
    assert response["status"] == "accepted"
    
    # Verify unsubscription
    assert not manager.is_subscribed_to("ES")
    assert manager.is_subscribed_to("NQ")


@pytest.mark.asyncio
async def test_handle_subscribe_market_data_rejects_bars_without_shared_runtime():
    """Bar subscriptions must fail closed when no shared runtime is attached."""
    ws = MockWebSocket()
    manager = StreamManager()
    message = {
        "type": "request",
        "action": "subscribe_market_data",
        "symbols": ["ES"],
        "stream": "bars",
        "intervals": ["1m"],
    }

    await _handle_subscribe_market_data(ws, manager, message)

    response = ws.sent_messages[0]
    assert response["status"] == "rejected"
    assert "shared streaming service" in response["message"]
    assert manager.get_subscriptions() == []


@pytest.mark.asyncio
async def test_handle_subscribe_market_data_merges_active_runtime_shape():
    """A second subscribe call should preserve the existing bar shape."""
    ws = MockWebSocket()
    manager = StreamManager(connection_id="merge-test")
    service = _make_mock_streaming_service()
    set_streaming_service(service)

    await _handle_subscribe_market_data(
        ws,
        manager,
        {
            "type": "request",
            "action": "subscribe_market_data",
            "symbols": ["ES"],
            "stream": "bars",
            "intervals": ["1m"],
        },
    )
    await _handle_subscribe_market_data(
        ws,
        manager,
        {
            "type": "request",
            "action": "subscribe_market_data",
            "symbols": ["NQ"],
            "stream": "ticks",
        },
    )

    subscribe_call = service.subscribe_consumer.await_args_list[-1]
    assert subscribe_call.kwargs["symbols"] == ["ES", "NQ"]
    assert subscribe_call.kwargs["intervals"] == ["1m"]
    assert subscribe_call.kwargs["include_trades"] is True
    assert set(manager.get_subscriptions()) == {"ES", "NQ"}


@pytest.mark.asyncio
async def test_handle_unsubscribe_market_data_preserves_active_runtime_shape():
    """Partial unsubscribe should not silently downgrade remaining bar subscriptions."""
    ws = MockWebSocket()
    manager = StreamManager(connection_id="unsubscribe-shape")
    service = _make_mock_streaming_service()
    set_streaming_service(service)

    await _handle_subscribe_market_data(
        ws,
        manager,
        {
            "type": "request",
            "action": "subscribe_market_data",
            "symbols": ["ES", "NQ"],
            "stream": "bars",
            "intervals": ["1m"],
        },
    )
    service.subscribe_consumer.reset_mock()
    ws.sent_messages.clear()

    await _handle_unsubscribe_market_data(
        ws,
        manager,
        {
            "type": "request",
            "action": "unsubscribe_market_data",
            "symbols": ["ES"],
        },
    )

    response = ws.sent_messages[0]
    assert response["status"] == "accepted"
    subscribe_call = service.subscribe_consumer.await_args
    assert subscribe_call.kwargs["symbols"] == ["NQ"]
    assert subscribe_call.kwargs["intervals"] == ["1m"]
    assert subscribe_call.kwargs["include_trades"] is False
    assert manager.get_subscriptions() == ["NQ"]


@pytest.mark.asyncio
async def test_stream_market_ticks():
    """Test that market ticks are streamed correctly."""
    ws = MockWebSocket()
    manager = StreamManager()
    manager.subscribe(["ES"])
    
    # Run streaming for a short time
    streaming_task = asyncio.create_task(_stream_market_ticks(ws, manager))
    await asyncio.sleep(0.2)  # Let it stream for 200ms
    streaming_task.cancel()
    
    try:
        await streaming_task
    except asyncio.CancelledError:
        pass
    
    # Should have streamed multiple ticks
    tick_messages = [
        msg for msg in ws.sent_messages
        if msg.get("type") == "market.tick"
    ]
    assert len(tick_messages) > 0
    
    # Verify tick message format
    for tick_msg in tick_messages:
        assert tick_msg["v"] == 1
        assert tick_msg["type"] == "market.tick"
        assert tick_msg["symbol"] == "ES"
        assert "ts" in tick_msg
        assert "src" in tick_msg
        assert "mode" in tick_msg
        assert "payload" in tick_msg
        
        # Verify payload
        payload = tick_msg["payload"]
        assert "bid" in payload
        assert "ask" in payload
        assert "price" in payload
        assert "bidSize" in payload
        assert "askSize" in payload
        assert "volume" in payload


@pytest.mark.asyncio
async def test_stream_market_ticks_unsubscribed():
    """Test that unsubscribed symbols don't receive ticks."""
    ws = MockWebSocket()
    manager = StreamManager()
    manager.subscribe(["ES"])
    manager.unsubscribe(["ES"])  # Subscribe then unsubscribe
    
    # Run streaming
    streaming_task = asyncio.create_task(_stream_market_ticks(ws, manager))
    await asyncio.sleep(0.2)
    streaming_task.cancel()
    
    try:
        await streaming_task
    except asyncio.CancelledError:
        pass
    
    # Should NOT have streamed any ticks
    tick_messages = [
        msg for msg in ws.sent_messages
        if msg.get("type") == "market.tick"
    ]
    assert len(tick_messages) == 0


def test_tick_data_to_dict():
    """Test TickData serialization."""
    gen = DeterministicTickGenerator(
        symbol="ES",
        start_price=5234.50,
        seed=99
    )
    tick = gen.next_tick()
    
    tick_dict = tick.to_dict()
    
    # Verify dict has correct keys
    assert "bid" in tick_dict
    assert "ask" in tick_dict
    assert "bidSize" in tick_dict
    assert "askSize" in tick_dict
    assert "price" in tick_dict
    assert "volume" in tick_dict
    
    # Verify values are correct types
    assert isinstance(tick_dict["bid"], float)
    assert isinstance(tick_dict["ask"], float)
    assert isinstance(tick_dict["bidSize"], int)
    assert isinstance(tick_dict["askSize"], int)
    assert isinstance(tick_dict["price"], float)
    assert isinstance(tick_dict["volume"], int)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
