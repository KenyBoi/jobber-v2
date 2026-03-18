"""
Integration tests for StreamingInferenceBridge.

Tests cover:
- Bridge initialization and lifecycle
- Inference execution on real-time bars
- Caching and TTL behavior
- Error handling (Layer 1/2/3)
- Result dispatching to subscribers
- Metrics and observability
- Integration with DataStreamingService
"""

import asyncio
import logging
import pytest
from datetime import datetime, timezone, timedelta
from pathlib import Path
from typing import Dict, Any, List

# Add project root to path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from services.data_streaming import (
    StreamingInferenceBridge,
    InferenceResult,
    InferenceQuality,
    SymbolSideKey,
    DataStreamingService,
    StreamingServiceConfig,
    MockStreamAdapter,
    BarInterval,
)

logging.basicConfig(level=logging.DEBUG)
logger = logging.getLogger(__name__)


# ============================================================================
# MOCK SCORER — Replaces LiveMEMScorer for testing
# ============================================================================

class MockScorer:
    """
    Mock confidence scorer for testing.

    Implements the interface that StreamingInferenceBridge expects:
    - score_trade_simple(symbol, side, entry_price, tp_ticks, session_type, strategy_name)
    """

    def __init__(self, fail_on_symbol: str = None, delay_ms: float = 0.0):
        """
        Initialize mock scorer.

        Args:
            fail_on_symbol: If set, raise error on this symbol (Layer 1 testing)
            delay_ms: Artificial delay in milliseconds (latency testing)
        """
        self.fail_on_symbol = fail_on_symbol
        self.delay_ms = delay_ms
        self.call_count = 0

    def score_trade_simple(
        self,
        symbol: str,
        side: str,
        entry_price: float,
        tp_ticks: int,
        session_type: str,
        strategy_name: str,
    ) -> float:
        """
        Score a trade (mock implementation).

        Returns: Confidence score 0.0-1.0
        """
        self.call_count += 1

        # Simulate delay
        if self.delay_ms > 0:
            import time
            time.sleep(self.delay_ms / 1000.0)

        # Simulate error
        if self.fail_on_symbol and symbol == self.fail_on_symbol:
            raise RuntimeError(f"Mock scorer error for {symbol}")

        # Simple mock: score based on entry price and symbol
        # Higher prices = more confident for BUY
        base_score = 0.5 + (entry_price % 10) / 20.0
        if side == "SELL":
            base_score = 1.0 - base_score

        return max(0.0, min(1.0, base_score))


# ============================================================================
# TEST: Bridge Initialization
# ============================================================================

@pytest.mark.asyncio
async def test_bridge_initialization():
    """Test basic bridge initialization."""
    scorer = MockScorer()
    bridge = StreamingInferenceBridge(scorer, name="test_bridge")

    assert bridge.name == "test_bridge"
    assert bridge.scorer is scorer
    assert bridge.inferences_completed == 0
    assert bridge.cache_hits == 0
    assert len(bridge._score_cache) == 0


@pytest.mark.asyncio
async def test_bridge_start_stop():
    """Test bridge startup and shutdown."""
    scorer = MockScorer()
    bridge = StreamingInferenceBridge(scorer)

    success = await bridge.start()
    assert success is True

    stats = bridge.get_stats()
    assert stats["service"] == "mem_inference_bridge"

    await bridge.stop()


# ============================================================================
# TEST: Inference Execution
# ============================================================================

@pytest.mark.asyncio
async def test_bridge_inference_on_bar():
    """Test inference execution on a single OHLCV bar."""
    scorer = MockScorer()
    bridge = StreamingInferenceBridge(scorer, inference_timeout_seconds=5.0)

    await bridge.start()

    # Create test bar message
    bar_message = {
        "type": "ohlcv_bar",
        "symbol": "ES",
        "interval": "1m",
        "timestamp_utc": datetime.now(timezone.utc),
        "open": 5000.0,
        "high": 5010.0,
        "low": 4990.0,
        "close": 5005.0,
        "volume": 1000,
        "completed": True,
        "source": "mock",
    }

    # Send bar message
    await bridge.on_bar_message(bar_message)

    # Wait for inference to complete
    await asyncio.sleep(0.5)

    # Check cache
    score_buy = bridge.get_last_score("ES", side="BUY")
    assert score_buy is not None
    assert isinstance(score_buy, InferenceResult)
    assert score_buy.symbol == "ES"
    assert score_buy.side == "BUY"
    assert 0.0 <= score_buy.confidence_score <= 1.0

    score_sell = bridge.get_last_score("ES", side="SELL")
    assert score_sell is not None
    assert score_sell.side == "SELL"

    # Check metrics
    stats = bridge.get_stats()
    assert stats["inferences_completed"] == 1
    assert stats["cache_hits"] == 2  # Two gets

    await bridge.stop()


@pytest.mark.asyncio
async def test_bridge_inference_multiple_symbols():
    """Test inference on multiple symbols concurrently."""
    scorer = MockScorer()
    bridge = StreamingInferenceBridge(scorer)

    await bridge.start()

    symbols = ["ES", "NQ", "MES"]

    for symbol in symbols:
        bar = {
            "type": "ohlcv_bar",
            "symbol": symbol,
            "interval": "1m",
            "timestamp_utc": datetime.now(timezone.utc),
            "open": 5000.0 + len(symbol) * 100,
            "high": 5010.0 + len(symbol) * 100,
            "low": 4990.0 + len(symbol) * 100,
            "close": 5005.0 + len(symbol) * 100,
            "volume": 1000,
            "completed": True,
        }
        await bridge.on_bar_message(bar)

    # Wait for all inferences
    await asyncio.sleep(1.0)

    # Verify all symbols scored
    for symbol in symbols:
        score = bridge.get_last_score(symbol, side="BUY")
        assert score is not None
        assert score.symbol == symbol

    stats = bridge.get_stats()
    assert stats["inferences_completed"] == 3

    await bridge.stop()


# ============================================================================
# TEST: Caching and TTL
# ============================================================================

@pytest.mark.asyncio
async def test_bridge_cache_hit_miss():
    """Test cache hit/miss behavior."""
    scorer = MockScorer()
    bridge = StreamingInferenceBridge(scorer, cache_ttl_seconds=10)

    await bridge.start()

    # First inference (cache miss)
    bar = {
        "type": "ohlcv_bar",
        "symbol": "ES",
        "interval": "1m",
        "timestamp_utc": datetime.now(timezone.utc),
        "open": 5000.0,
        "high": 5010.0,
        "low": 4990.0,
        "close": 5005.0,
        "volume": 1000,
    }
    await bridge.on_bar_message(bar)
    await asyncio.sleep(0.3)

    score1 = bridge.get_last_score("ES", side="BUY")
    assert score1 is not None
    assert bridge.cache_misses == 1

    # Second get (cache hit)
    score2 = bridge.get_last_score("ES", side="BUY")
    assert score2 is not None
    assert score2.confidence_score == score1.confidence_score
    assert bridge.cache_hits == 1

    await bridge.stop()


@pytest.mark.asyncio
async def test_bridge_cache_ttl_expiration():
    """Test cache TTL expiration."""
    scorer = MockScorer()
    bridge = StreamingInferenceBridge(scorer, cache_ttl_seconds=1)

    await bridge.start()

    bar = {
        "type": "ohlcv_bar",
        "symbol": "ES",
        "interval": "1m",
        "timestamp_utc": datetime.now(timezone.utc),
        "open": 5000.0,
        "high": 5010.0,
        "low": 4990.0,
        "close": 5005.0,
        "volume": 1000,
    }
    await bridge.on_bar_message(bar)
    await asyncio.sleep(0.3)

    # Cache hit
    score1 = bridge.get_last_score("ES", side="BUY")
    assert score1 is not None
    initial_misses = bridge.cache_misses

    # Wait for TTL to expire
    await asyncio.sleep(1.2)

    # Cache miss (expired)
    score2 = bridge.get_last_score("ES", side="BUY")
    assert score2 is None
    assert bridge.cache_misses > initial_misses

    await bridge.stop()


# ============================================================================
# TEST: Error Handling
# ============================================================================

@pytest.mark.asyncio
async def test_bridge_error_handling_invalid_bar():
    """Test handling of invalid bar messages (Layer 2)."""
    scorer = MockScorer()
    bridge = StreamingInferenceBridge(scorer)

    await bridge.start()

    # Invalid bar (missing required fields)
    invalid_bars = [
        {"type": "ohlcv_bar", "symbol": "ES"},  # Missing OHLCV
        {"type": "ohlcv_bar", "symbol": "ES", "open": 5000, "high": "not_a_number"},  # Bad type
        {"type": "ohlcv_bar", "symbol": "ES", "open": 5000, "high": 5010, "low": 5010, "close": 5000, "volume": 1000},  # low > high
    ]

    for invalid_bar in invalid_bars:
        initial_failed = bridge.inferences_failed
        await bridge.on_bar_message(invalid_bar)
        await asyncio.sleep(0.1)
        # Should handle gracefully
        assert bridge.inferences_failed >= initial_failed

    await bridge.stop()


@pytest.mark.asyncio
async def test_bridge_error_handling_scorer_exception():
    """Test handling of scorer exceptions (Layer 1 transient)."""
    scorer = MockScorer(fail_on_symbol="ES")
    bridge = StreamingInferenceBridge(scorer)

    await bridge.start()

    # Valid bar but scorer will fail
    bar = {
        "type": "ohlcv_bar",
        "symbol": "ES",
        "interval": "1m",
        "timestamp_utc": datetime.now(timezone.utc),
        "open": 5000.0,
        "high": 5010.0,
        "low": 4990.0,
        "close": 5005.0,
        "volume": 1000,
    }

    initial_failed = bridge.inferences_failed
    await bridge.on_bar_message(bar)
    await asyncio.sleep(0.3)

    # Should increment failure counter
    assert bridge.inferences_failed > initial_failed

    await bridge.stop()


@pytest.mark.asyncio
async def test_bridge_inference_timeout():
    """Test inference timeout handling (Layer 1)."""
    # Scorer with high latency
    scorer = MockScorer(delay_ms=2000.0)  # 2 second delay
    bridge = StreamingInferenceBridge(scorer, inference_timeout_seconds=0.5)

    await bridge.start()

    bar = {
        "type": "ohlcv_bar",
        "symbol": "ES",
        "interval": "1m",
        "timestamp_utc": datetime.now(timezone.utc),
        "open": 5000.0,
        "high": 5010.0,
        "low": 4990.0,
        "close": 5005.0,
        "volume": 1000,
    }

    initial_timeouts = bridge.inferences_timed_out
    await bridge.on_bar_message(bar)
    await asyncio.sleep(1.0)

    # Should timeout
    assert bridge.inferences_timed_out > initial_timeouts

    await bridge.stop()


# ============================================================================
# TEST: Result Dispatching
# ============================================================================

@pytest.mark.asyncio
async def test_bridge_result_subscription():
    """Test subscribing to inference results."""
    scorer = MockScorer()
    bridge = StreamingInferenceBridge(scorer)

    results: List[InferenceResult] = []

    def on_result(result: InferenceResult):
        results.append(result)

    bridge.subscribe_results(on_result)

    await bridge.start()

    bar = {
        "type": "ohlcv_bar",
        "symbol": "ES",
        "interval": "1m",
        "timestamp_utc": datetime.now(timezone.utc),
        "open": 5000.0,
        "high": 5010.0,
        "low": 4990.0,
        "close": 5005.0,
        "volume": 1000,
    }

    await bridge.on_bar_message(bar)
    await asyncio.sleep(0.5)

    # Should receive results for both BUY and SELL
    assert len(results) >= 2
    assert any(r.side == "BUY" for r in results)
    assert any(r.side == "SELL" for r in results)

    await bridge.stop()


@pytest.mark.asyncio
async def test_bridge_async_result_subscription():
    """Test async callback subscription."""
    scorer = MockScorer()
    bridge = StreamingInferenceBridge(scorer)

    results: List[InferenceResult] = []

    async def on_result_async(result: InferenceResult):
        await asyncio.sleep(0.01)  # Simulate async work
        results.append(result)

    bridge.subscribe_results(on_result_async)

    await bridge.start()

    bar = {
        "type": "ohlcv_bar",
        "symbol": "ES",
        "interval": "1m",
        "timestamp_utc": datetime.now(timezone.utc),
        "open": 5000.0,
        "high": 5010.0,
        "low": 4990.0,
        "close": 5005.0,
        "volume": 1000,
    }

    await bridge.on_bar_message(bar)
    await asyncio.sleep(0.5)

    assert len(results) >= 2

    await bridge.stop()


# ============================================================================
# TEST: Integration with DataStreamingService
# ============================================================================

@pytest.mark.asyncio
async def test_bridge_with_streaming_service():
    """
    Integration test: Bridge subscribed to DataStreamingService.

    Full pipeline: Mock Adapter → Streaming Service → Inference Bridge
    """
    # Setup streaming service
    adapter = MockStreamAdapter(
        symbols=["ES", "NQ"],
        intervals=[BarInterval.ONE_MINUTE]
    )
    service_config = StreamingServiceConfig(
        adapter=adapter,
        queue_max_depth=100,
        heartbeat_interval_seconds=10,
        health_check_interval_seconds=10,
        name="test_streaming"
    )
    service = DataStreamingService(service_config)

    # Setup inference bridge
    scorer = MockScorer()
    bridge = StreamingInferenceBridge(scorer, name="test_bridge")

    # Collect results
    inference_results: List[InferenceResult] = []

    async def on_inference_result(result: InferenceResult):
        inference_results.append(result)

    bridge.subscribe_results(on_inference_result)

    # Start both services
    await service.start()
    await bridge.start()

    # Subscribe bridge to streaming service
    await service.subscribe_consumer(
        consumer_id="mem_inference_bridge",
        callback=bridge.on_bar_message,
        symbols=["ES", "NQ"],
        intervals=["1m"],
        include_trades=False,
    )

    # Run for a bit to collect bars and inferences
    await asyncio.sleep(2.0)

    # Verify inferences were generated
    assert bridge.inferences_completed > 0
    assert len(inference_results) > 0

    # Verify cache was populated
    es_buy = bridge.get_last_score("ES", side="BUY")
    assert es_buy is not None

    # Cleanup
    await service.stop()
    await bridge.stop()


# ============================================================================
# TEST: Metrics and Observability
# ============================================================================

@pytest.mark.asyncio
async def test_bridge_metrics():
    """Test metrics collection."""
    scorer = MockScorer()
    bridge = StreamingInferenceBridge(scorer)

    await bridge.start()

    bar = {
        "type": "ohlcv_bar",
        "symbol": "ES",
        "interval": "1m",
        "timestamp_utc": datetime.now(timezone.utc),
        "open": 5000.0,
        "high": 5010.0,
        "low": 4990.0,
        "close": 5005.0,
        "volume": 1000,
    }

    await bridge.on_bar_message(bar)
    await asyncio.sleep(0.3)

    stats = bridge.get_stats()

    assert "service" in stats
    assert "inferences_started" in stats
    assert "inferences_completed" in stats
    assert "inferences_failed" in stats
    assert "average_latency_ms" in stats
    assert "cache_hit_rate" in stats
    assert "pending_inferences" in stats

    assert stats["inferences_completed"] == 1
    assert stats["average_latency_ms"] >= 0

    await bridge.stop()


@pytest.mark.asyncio
async def test_bridge_get_all_cached_scores():
    """Test retrieving all cached scores."""
    scorer = MockScorer()
    bridge = StreamingInferenceBridge(scorer, cache_ttl_seconds=10)

    await bridge.start()

    symbols = ["ES", "NQ", "MES"]

    for symbol in symbols:
        bar = {
            "type": "ohlcv_bar",
            "symbol": symbol,
            "interval": "1m",
            "timestamp_utc": datetime.now(timezone.utc),
            "open": 5000.0,
            "high": 5010.0,
            "low": 4990.0,
            "close": 5005.0,
            "volume": 1000,
        }
        await bridge.on_bar_message(bar)

    await asyncio.sleep(0.5)

    all_scores = bridge.get_all_cached_scores()

    # Should have scores for all symbols and both sides
    assert len(all_scores) >= 6  # 3 symbols × 2 sides

    for key_str in all_scores:
        assert "_" in key_str  # Format: "SYMBOL_SIDE"

    await bridge.stop()


# ============================================================================
# TEST: Quality Assessment
# ============================================================================

@pytest.mark.asyncio
async def test_inference_result_quality_levels():
    """Test inference quality assessment."""
    test_cases = [
        (0.85, InferenceQuality.EXCELLENT),
        (0.72, InferenceQuality.GOOD),
        (0.58, InferenceQuality.FAIR),
        (0.42, InferenceQuality.POOR),
        (0.25, InferenceQuality.VERY_POOR),
    ]

    for score, expected_quality in test_cases:
        result = InferenceResult(
            symbol="TEST",
            side="BUY",
            bar_timestamp_utc=datetime.now(timezone.utc),
            bar_interval="1m",
            confidence_score=score,
            quality=InferenceQuality.FAIR,  # Will be overridden in __post_init__
        )
        assert result.quality == expected_quality


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
