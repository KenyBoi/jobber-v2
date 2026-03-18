#!/usr/bin/env python3
"""
Unit and Integration Tests for Client-Side Idempotency Tracking

Tests verify:
1. IdempotencyCache correctly hashes intents
2. Duplicate detection works within TTL window
3. Expired entries are evicted
4. Cache size is bounded
5. Integration with execute_intent_to_broker prevents duplicate submissions
"""

import pytest
import time
from dataclasses import dataclass
from unittest.mock import Mock, patch
from orders.idempotency_cache import IdempotencyCache


@dataclass
class MockIntent:
    """Mock intent object matching the interface of real Intent"""
    symbol: str
    side: str
    contracts: int
    strategy_name: str = "test_strategy"
    order_type: str = "MARKET"
    limit_price: float = None
    stop_price: float = None
    order_id: str = None


class TestIdempotencyCacheHashIntent:
    """Test the hash_intent static method"""

    def test_hash_intent_same_intent_same_hash(self):
        """Same intent content produces same hash"""
        intent1 = MockIntent(symbol="NQ", side="BUY", contracts=1)
        intent2 = MockIntent(symbol="NQ", side="BUY", contracts=1)

        hash1 = IdempotencyCache.hash_intent(intent1)
        hash2 = IdempotencyCache.hash_intent(intent2)

        assert hash1 == hash2, "Same intent should produce same hash"
        assert len(hash1) == 64, "SHA256 hex should be 64 characters"

    def test_hash_intent_different_symbol(self):
        """Different symbol produces different hash"""
        intent1 = MockIntent(symbol="NQ", side="BUY", contracts=1)
        intent2 = MockIntent(symbol="MES", side="BUY", contracts=1)

        hash1 = IdempotencyCache.hash_intent(intent1)
        hash2 = IdempotencyCache.hash_intent(intent2)

        assert hash1 != hash2, "Different symbols should produce different hashes"

    def test_hash_intent_different_side(self):
        """Different side produces different hash"""
        intent1 = MockIntent(symbol="NQ", side="BUY", contracts=1)
        intent2 = MockIntent(symbol="NQ", side="SELL", contracts=1)

        hash1 = IdempotencyCache.hash_intent(intent1)
        hash2 = IdempotencyCache.hash_intent(intent2)

        assert hash1 != hash2, "Different sides should produce different hashes"

    def test_hash_intent_different_contracts(self):
        """Different contract count produces different hash"""
        intent1 = MockIntent(symbol="NQ", side="BUY", contracts=1)
        intent2 = MockIntent(symbol="NQ", side="BUY", contracts=2)

        hash1 = IdempotencyCache.hash_intent(intent1)
        hash2 = IdempotencyCache.hash_intent(intent2)

        assert hash1 != hash2, "Different contract counts should produce different hashes"

    def test_hash_intent_missing_attributes(self):
        """Hash handles missing attributes gracefully"""
        intent = Mock()
        hash_result = IdempotencyCache.hash_intent(intent)
        assert isinstance(hash_result, str)
        assert len(hash_result) == 64, "Should still produce valid hash"


class TestIdempotencyCacheCheckAndRecord:
    """Test the check_and_record deduplication method"""

    def test_check_and_record_new_intent_allowed(self):
        """New intent is allowed and recorded"""
        cache = IdempotencyCache(ttl_seconds=60)
        intent = MockIntent(symbol="NQ", side="BUY", contracts=1)
        intent_hash = IdempotencyCache.hash_intent(intent)

        result = cache.check_and_record(intent_hash)

        assert result is True, "New intent should be allowed"
        assert intent_hash in cache.cache, "Intent should be recorded in cache"

    def test_check_and_record_duplicate_rejected(self):
        """Duplicate intent within TTL is rejected"""
        cache = IdempotencyCache(ttl_seconds=60)
        intent = MockIntent(symbol="NQ", side="BUY", contracts=1)
        intent_hash = IdempotencyCache.hash_intent(intent)

        result1 = cache.check_and_record(intent_hash)
        assert result1 is True

        result2 = cache.check_and_record(intent_hash)
        assert result2 is False, "Duplicate intent should be rejected"

    def test_check_and_record_ttl_expiration(self):
        """Expired entries are evicted and allow re-submission"""
        cache = IdempotencyCache(ttl_seconds=1)
        intent = MockIntent(symbol="NQ", side="BUY", contracts=1)
        intent_hash = IdempotencyCache.hash_intent(intent)

        result1 = cache.check_and_record(intent_hash)
        assert result1 is True

        time.sleep(1.1)

        result2 = cache.check_and_record(intent_hash)
        assert result2 is True, "Expired entry should allow re-submission"

    def test_check_and_record_cache_size_bounded(self):
        """Cache size is bounded and evicts oldest entries on overflow"""
        cache = IdempotencyCache(ttl_seconds=60, max_size=3)

        hashes = []
        for i in range(3):
            intent = MockIntent(symbol=f"SYM{i}", side="BUY", contracts=1)
            intent_hash = IdempotencyCache.hash_intent(intent)
            cache.check_and_record(intent_hash)
            hashes.append(intent_hash)

        assert len(cache.cache) == 3

        intent4 = MockIntent(symbol="SYM4", side="BUY", contracts=1)
        hash4 = IdempotencyCache.hash_intent(intent4)
        cache.check_and_record(hash4)

        assert len(cache.cache) <= cache.max_size
        assert hashes[0] not in cache.cache, "Oldest entry should be evicted"


class TestIdempotencyCacheStats:
    """Test cache statistics method"""

    def test_get_cache_stats(self):
        """Cache stats reflect current state"""
        cache = IdempotencyCache(ttl_seconds=60, max_size=100)
        intent = MockIntent(symbol="NQ", side="BUY", contracts=1)
        intent_hash = IdempotencyCache.hash_intent(intent)

        cache.check_and_record(intent_hash)

        stats = cache.get_cache_stats()

        assert stats["size"] == 1
        assert stats["max_size"] == 100
        assert stats["ttl_seconds"] == 60


class TestIntegrationWithExecuteIntent:
    """Integration tests: verify idempotency cache in execute_intent_to_broker"""

    @patch('orders.tradestation_executor._execute_intent_to_broker_impl')
    @patch('orders.tradestation_executor.OTEL_AVAILABLE', False)
    @patch('orders.tradestation_executor.LANGFUSE_AVAILABLE', False)
    def test_duplicate_intent_rejected_without_broker_call(self, mock_impl):
        """Duplicate intent is rejected before broker submission"""
        from orders.tradestation_executor import execute_intent_to_broker, _idempotency_cache

        _idempotency_cache.clear()

        intent = MockIntent(symbol="NQ", side="BUY", contracts=1)
        mock_impl.return_value = True

        result1 = execute_intent_to_broker(intent)
        assert result1 is True
        assert mock_impl.call_count == 1

        result2 = execute_intent_to_broker(intent)
        assert result2 is False, "Duplicate should be rejected"
        assert mock_impl.call_count == 1

    @patch('orders.tradestation_executor._execute_intent_to_broker_impl')
    @patch('orders.tradestation_executor.OTEL_AVAILABLE', False)
    @patch('orders.tradestation_executor.LANGFUSE_AVAILABLE', False)
    def test_different_intent_allowed(self, mock_impl):
        """Different intents are both allowed and submitted"""
        from orders.tradestation_executor import execute_intent_to_broker, _idempotency_cache

        _idempotency_cache.clear()

        intent1 = MockIntent(symbol="NQ", side="BUY", contracts=1)
        intent2 = MockIntent(symbol="MES", side="BUY", contracts=1)
        mock_impl.return_value = True

        result1 = execute_intent_to_broker(intent1)
        result2 = execute_intent_to_broker(intent2)

        assert result1 is True
        assert result2 is True
        assert mock_impl.call_count == 2

    @patch('orders.tradestation_executor._execute_intent_to_broker_impl')
    @patch('orders.tradestation_executor.OTEL_AVAILABLE', False)
    @patch('orders.tradestation_executor.LANGFUSE_AVAILABLE', False)
    def test_duplicate_within_10_seconds_rejected(self, mock_impl):
        """Integration: submit same intent twice within 10s → second rejected"""
        from orders.tradestation_executor import execute_intent_to_broker, _idempotency_cache

        _idempotency_cache.clear()

        intent = MockIntent(symbol="NQ", side="BUY", contracts=1)
        mock_impl.return_value = True

        result1 = execute_intent_to_broker(intent)
        assert result1 is True
        assert mock_impl.call_count == 1

        result2 = execute_intent_to_broker(intent)
        assert result2 is False, "Second submission within TTL should be rejected"
        assert mock_impl.call_count == 1

        intent3 = MockIntent(symbol="MGC", side="BUY", contracts=1)
        result3 = execute_intent_to_broker(intent3)
        assert result3 is True
        assert mock_impl.call_count == 2


class TestIdempotencyCacheEdgeCases:
    """Edge case tests"""

    def test_cache_with_zero_ttl(self):
        """Cache with 0 TTL immediately expires entries"""
        cache = IdempotencyCache(ttl_seconds=0)
        intent = MockIntent(symbol="NQ", side="BUY", contracts=1)
        intent_hash = IdempotencyCache.hash_intent(intent)

        cache.check_and_record(intent_hash)
        time.sleep(0.01)

        result = cache.check_and_record(intent_hash)
        assert result is True, "Zero TTL should expire immediately"

    def test_cache_with_large_max_size(self):
        """Cache handles large max_size without issue"""
        cache = IdempotencyCache(ttl_seconds=60, max_size=10000)

        for i in range(100):
            intent = MockIntent(symbol=f"SYM{i}", side="BUY", contracts=1)
            intent_hash = IdempotencyCache.hash_intent(intent)
            cache.check_and_record(intent_hash)

        assert len(cache.cache) == 100
        assert len(cache.cache) <= cache.max_size

    def test_concurrent_hash_calls(self):
        """hash_intent is deterministic across calls"""
        intent = MockIntent(symbol="NQ", side="BUY", contracts=1)

        hashes = [IdempotencyCache.hash_intent(intent) for _ in range(10)]

        assert len(set(hashes)) == 1, "hash_intent should be deterministic"
