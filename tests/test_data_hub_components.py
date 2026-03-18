"""
Tests for DataRiver data hub components (tick generator and stream manager).

These tests focus on the core streaming infrastructure without importing
the full backend (which has other Pydantic issues).
"""

import pytest
from datetime import datetime, timezone

from services.data_hub import (
    DeterministicTickGenerator,
    StreamManager,
    TickData,
    get_global_stream_registry,
)


# ==============================================================================
# Tick Generator Tests
# ==============================================================================

def test_tick_data_creation():
    """Test basic TickData creation."""
    ts = datetime.now(timezone.utc)
    tick = TickData(
        symbol="ES",
        timestamp=ts,
        price=5234.60,
        bid=5234.50,
        ask=5234.75,
        bid_size=50,
        ask_size=45,
        volume=1250000,
    )
    
    assert tick.symbol == "ES"
    assert tick.price == 5234.60
    assert tick.bid == 5234.50
    assert tick.ask == 5234.75


def test_tick_data_mid_price():
    """Test TickData can calculate mid price from bid/ask."""
    tick = TickData(
        symbol="ES",
        timestamp=datetime.now(timezone.utc),
        price=100.0,
        bid=99.5,
        ask=100.5,
        bid_size=10,
        ask_size=10,
        volume=1000,
    )
    
    # Mid price should be (bid + ask) / 2
    mid = (tick.bid + tick.ask) / 2
    assert mid == 100.0


def test_tick_data_spread():
    """Test TickData can calculate bid-ask spread."""
    tick = TickData(
        symbol="ES",
        timestamp=datetime.now(timezone.utc),
        price=100.0,
        bid=99.5,
        ask=100.5,
        bid_size=10,
        ask_size=10,
        volume=1000,
    )
    
    # Spread should be ask - bid
    spread = tick.ask - tick.bid
    assert spread == 1.0


def test_tick_data_to_dict():
    """Test TickData dict serialization."""
    tick = TickData(
        symbol="ES",
        timestamp=datetime.now(timezone.utc),
        price=5234.60,
        bid=5234.50,
        ask=5234.75,
        bid_size=50,
        ask_size=45,
        volume=1250000,
    )
    
    tick_dict = tick.to_dict()
    
    assert tick_dict["bid"] == 5234.50
    assert tick_dict["ask"] == 5234.75
    assert tick_dict["bidSize"] == 50
    assert tick_dict["askSize"] == 45
    assert tick_dict["price"] == 5234.60
    assert tick_dict["volume"] == 1250000


def test_tick_generator_deterministic():
    """Test that tick generator produces deterministic sequences with seeding."""
    # Generate first sequence with seed=42
    gen1 = DeterministicTickGenerator(
        symbol="ES",
        start_price=5234.50,
        volatility=0.01,
        seed=42
    )
    ticks1 = gen1.next_ticks(10)
    
    # Generate second sequence with same seed=42 (will reset random state)
    gen2 = DeterministicTickGenerator(
        symbol="ES",
        start_price=5234.50,
        volatility=0.01,
        seed=42
    )
    ticks2 = gen2.next_ticks(10)
    
    # Should be identical since both start from same seed
    assert len(ticks1) == len(ticks2) == 10
    for t1, t2 in zip(ticks1, ticks2):
        assert t1.symbol == t2.symbol == "ES"
        assert t1.bid == t2.bid, f"Bid mismatch: {t1.bid} != {t2.bid}"
        assert t1.ask == t2.ask, f"Ask mismatch: {t1.ask} != {t2.ask}"
        assert t1.price == t2.price, f"Price mismatch: {t1.price} != {t2.price}"


def test_tick_generator_fields():
    """Test that tick generator produces valid tick data."""
    gen = DeterministicTickGenerator(
        symbol="NQ",
        start_price=12000.00,
        volatility=0.01,
        bid_ask_spread=0.50,
        bid_ask_size=(50, 50),
        seed=12345
    )
    
    tick = gen.next_tick()
    
    # Verify all fields are present and valid
    assert tick.symbol == "NQ"
    assert tick.bid > 0
    assert tick.ask > tick.bid
    assert tick.ask - tick.bid == pytest.approx(0.50, abs=0.01)  # Within rounding
    assert tick.bid_size == 50
    assert tick.ask_size == 50
    assert tick.price > 0
    assert tick.volume >= 0
    assert tick.timestamp is not None
    assert tick.timestamp.tzinfo is not None  # Should be UTC


def test_tick_generator_multiple_symbols():
    """Test tick generator with different symbols."""
    gen_es = DeterministicTickGenerator(symbol="ES", start_price=5234.0, seed=1)
    gen_nq = DeterministicTickGenerator(symbol="NQ", start_price=12000.0, seed=2)
    
    tick_es = gen_es.next_tick()
    tick_nq = gen_nq.next_tick()
    
    assert tick_es.symbol == "ES"
    assert tick_nq.symbol == "NQ"
    # Different seeds should produce different prices
    assert tick_es.price != tick_nq.price


def test_tick_generator_reset():
    """Test tick generator reset functionality."""
    gen = DeterministicTickGenerator(
        symbol="ES",
        start_price=5234.50,
        seed=99
    )
    
    # Generate first tick
    tick1_before = gen.next_tick()
    
    # Reset with same seed
    gen.reset(start_price=5234.50, seed=99)
    tick1_after = gen.next_tick()
    
    # Should be identical after reset
    assert tick1_before.bid == tick1_after.bid
    assert tick1_before.ask == tick1_after.ask
    assert tick1_before.price == tick1_after.price


# ==============================================================================
# Stream Manager Tests
# ==============================================================================

def test_stream_manager_creation():
    """Test StreamManager creation and unique IDs."""
    mgr1 = StreamManager()
    mgr2 = StreamManager()
    
    # Should have different IDs
    assert mgr1.connection_id != mgr2.connection_id
    
    # Can create with custom ID
    mgr3 = StreamManager(connection_id="custom-123")
    assert mgr3.connection_id == "custom-123"


def test_stream_manager_subscribe():
    """Test subscription management."""
    manager = StreamManager()
    
    # Subscribe to symbols
    success, msg = manager.subscribe(["ES", "NQ"])
    assert success
    assert "Subscriptions updated" in msg
    
    # Verify subscriptions
    subs = manager.get_subscriptions()
    assert set(subs) == {"ES", "NQ"}
    
    # Check individual subscriptions
    assert manager.is_subscribed_to("ES")
    assert manager.is_subscribed_to("NQ")
    assert not manager.is_subscribed_to("CL")


def test_stream_manager_unsubscribe():
    """Test unsubscription management."""
    manager = StreamManager()
    
    # Subscribe then unsubscribe
    manager.subscribe(["ES", "NQ", "CL"])
    success, msg = manager.unsubscribe(["ES"])
    assert success
    
    # Verify state
    assert not manager.is_subscribed_to("ES")
    assert manager.is_subscribed_to("NQ")
    assert manager.is_subscribed_to("CL")


def test_stream_manager_should_receive_tick():
    """Test tick delivery logic."""
    manager = StreamManager()
    manager.subscribe(["ES"])
    
    # Should receive ES ticks
    assert manager.should_receive_tick("ES")
    
    # Should not receive for unsubscribed symbol
    assert not manager.should_receive_tick("NQ")


def test_stream_manager_invalid_subscribe():
    """Test validation of subscribe requests."""
    manager = StreamManager()
    
    # Empty list
    success, msg = manager.subscribe([])
    assert not success
    assert "No symbols provided" in msg
    
    # Invalid symbol (None in list)
    success, msg = manager.subscribe([None])
    assert not success
    assert "Invalid symbols" in msg


def test_stream_manager_clear_subscriptions():
    """Test clearing subscriptions."""
    manager = StreamManager()
    manager.subscribe(["ES", "NQ"])
    assert len(manager.get_subscriptions()) == 2
    
    # Clear
    manager.clear_subscriptions()
    assert len(manager.get_subscriptions()) == 0
    assert not manager.is_subscribed_to("ES")


def test_stream_manager_batch_operations():
    """Test multiple subscriptions and unsubscriptions."""
    manager = StreamManager()
    
    # Subscribe to many symbols
    symbols = ["ES", "NQ", "CL", "GC", "SI"]
    success, msg = manager.subscribe(symbols)
    assert success
    assert len(manager.get_subscriptions()) == 5
    
    # Unsubscribe some
    manager.unsubscribe(["CL", "GC"])
    assert len(manager.get_subscriptions()) == 3
    assert set(manager.get_subscriptions()) == {"ES", "NQ", "SI"}


# ==============================================================================
# Global Stream Registry Tests
# ==============================================================================

def test_global_stream_registry():
    """Test global stream registry functionality."""
    registry = get_global_stream_registry()
    
    # Clear any existing state
    initial_count = registry.connection_count()
    
    # Add connection
    manager = StreamManager()
    registry.add_connection(manager.connection_id, manager)
    assert registry.connection_count() >= initial_count + 1
    
    # Update subscriptions
    registry.update_subscriptions(
        manager.connection_id,
        add_symbols=["ES", "NQ"]
    )
    
    # Query
    connections_for_es = registry.get_connections_for_symbol("ES")
    assert manager.connection_id in connections_for_es
    
    # Remove connection
    registry.remove_connection(manager.connection_id)


def test_global_stream_registry_multi_connection():
    """Test registry with multiple connections."""
    registry = get_global_stream_registry()
    
    mgr1 = StreamManager()
    mgr2 = StreamManager()
    
    registry.add_connection(mgr1.connection_id, mgr1)
    registry.add_connection(mgr2.connection_id, mgr2)
    
    # Subscribe different symbols on each
    registry.update_subscriptions(mgr1.connection_id, add_symbols=["ES"])
    registry.update_subscriptions(mgr2.connection_id, add_symbols=["NQ"])
    
    # Query
    es_connections = registry.get_connections_for_symbol("ES")
    nq_connections = registry.get_connections_for_symbol("NQ")
    
    assert mgr1.connection_id in es_connections
    assert mgr2.connection_id not in es_connections
    
    assert mgr2.connection_id in nq_connections
    assert mgr1.connection_id not in nq_connections
    
    # Cleanup
    registry.remove_connection(mgr1.connection_id)
    registry.remove_connection(mgr2.connection_id)


# ==============================================================================
# Integration Tests
# ==============================================================================

def test_tick_generator_and_manager_integration():
    """Test tick generation with subscription management."""
    # Generate ticks
    gen = DeterministicTickGenerator(
        symbol="ES",
        start_price=5234.50,
        seed=777
    )
    
    # Create subscription manager
    manager = StreamManager()
    manager.subscribe(["ES"])
    
    # Generate and check ticks
    for _ in range(5):
        tick = gen.next_tick()
        
        # Should receive this tick
        assert manager.should_receive_tick(tick.symbol)
        
        # Tick should have valid data
        tick_dict = tick.to_dict()
        assert "bid" in tick_dict
        assert "ask" in tick_dict
        assert "price" in tick_dict
    
    # Unsubscribe
    manager.unsubscribe(["ES"])
    
    # Generate more ticks (won't be received)
    tick = gen.next_tick()
    assert not manager.should_receive_tick(tick.symbol)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
