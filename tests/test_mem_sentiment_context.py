#!/usr/bin/env python3
"""
MEM SENTIMENT CONTEXT TESTS — Unit and Integration Tests

Tests for:
- MEMEventWithContext immutability
- MEM event sentiment ledger
- Observer pattern (sentiment attachment at write-time)
- Replay determinism
- MEM purity (detection not influenced by sentiment)

Design principle:
- MEM remembers WHAT happened (price-derived)
- Sentiment records the ENVIRONMENT (metadata only)
- They must never argue
"""

import json
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from mem_event_context import (
    MEMEventWithContext,
    create_mem_event_with_context,
    generate_event_id,
)
from mem_event_sentiment_ledger import MEMEventSentimentLedger
from mem_event_sentiment_writer import MEMEventSentimentWriter
from mem_interface import MEMInterface, ConfirmedEvent
from sentiment_context import SentimentContext, SentimentRegime
from sentiment_provider import SentimentProvider
from sentiment_ledger import SentimentLedger


class TestMEMEventWithContext:
    """Test immutable MEMEventWithContext dataclass."""

    def test_frozen_immutability(self):
        """Verify context cannot be modified after creation."""
        event = create_mem_event_with_context(
            event_type="HH_CONFIRMED",
            price=4500.0,
            timestamp=datetime.now(timezone.utc),
            bar_index=42,
            symbol="ES",
            session_id="test_session",
        )

        with pytest.raises(AttributeError):
            event.price = 4600.0  # Should fail - frozen

    def test_validation_price_positive(self):
        """Test price must be positive."""
        with pytest.raises(ValueError, match="price must be positive"):
            create_mem_event_with_context(
                event_type="HH_CONFIRMED",
                price=-100.0,  # Invalid
                timestamp=datetime.now(timezone.utc),
                bar_index=42,
                symbol="ES",
                session_id="test_session",
            )

    def test_validation_sentiment_score_range(self):
        """Test sentiment score must be in [-1.0, 1.0]."""
        with pytest.raises(ValueError, match="sentiment_score must be in"):
            create_mem_event_with_context(
                event_type="HH_CONFIRMED",
                price=4500.0,
                timestamp=datetime.now(timezone.utc),
                bar_index=42,
                symbol="ES",
                session_id="test_session",
                sentiment_score=1.5,  # Invalid
            )

    def test_validation_sentiment_regime(self):
        """Test sentiment regime must be valid."""
        with pytest.raises(ValueError, match="sentiment_regime must be one of"):
            create_mem_event_with_context(
                event_type="HH_CONFIRMED",
                price=4500.0,
                timestamp=datetime.now(timezone.utc),
                bar_index=42,
                symbol="ES",
                session_id="test_session",
                sentiment_regime="INVALID",  # Invalid
            )

    def test_has_sentiment_with_context(self):
        """Test has_sentiment() returns True when sentiment attached."""
        event = create_mem_event_with_context(
            event_type="HH_CONFIRMED",
            price=4500.0,
            timestamp=datetime.now(timezone.utc),
            bar_index=42,
            symbol="ES",
            session_id="test_session",
            sentiment_score=-0.5,
            sentiment_regime="RISK_OFF",
            sentiment_confidence=0.8,
        )
        assert event.has_sentiment() is True

    def test_has_sentiment_without_context(self):
        """Test has_sentiment() returns False when no sentiment."""
        event = create_mem_event_with_context(
            event_type="HH_CONFIRMED",
            price=4500.0,
            timestamp=datetime.now(timezone.utc),
            bar_index=42,
            symbol="ES",
            session_id="test_session",
        )
        assert event.has_sentiment() is False

    def test_to_dict_and_from_dict(self):
        """Test serialization round-trip."""
        original = create_mem_event_with_context(
            event_type="HL_CONFIRMED",
            price=4450.0,
            timestamp=datetime(2026, 1, 27, 12, 0, 0, tzinfo=timezone.utc),
            bar_index=10,
            symbol="NQ",
            session_id="session_001",
            sentiment_score=0.6,
            sentiment_regime="RISK_ON",
            sentiment_confidence=0.85,
        )

        data = original.to_dict()
        restored = MEMEventWithContext.from_dict(data)

        assert restored.event_type == original.event_type
        assert restored.price == original.price
        assert restored.symbol == original.symbol
        assert restored.sentiment_score == original.sentiment_score
        assert restored.sentiment_regime == original.sentiment_regime


class TestGenerateEventId:
    """Test deterministic event ID generation."""

    def test_deterministic_id(self):
        """Same inputs should produce same ID."""
        ts = datetime(2026, 1, 27, 12, 0, 0, tzinfo=timezone.utc)

        id1 = generate_event_id("ES", "HH_CONFIRMED", ts)
        id2 = generate_event_id("ES", "HH_CONFIRMED", ts)

        assert id1 == id2

    def test_different_symbols_different_ids(self):
        """Different symbols should produce different IDs."""
        ts = datetime(2026, 1, 27, 12, 0, 0, tzinfo=timezone.utc)

        id_es = generate_event_id("ES", "HH_CONFIRMED", ts)
        id_nq = generate_event_id("NQ", "HH_CONFIRMED", ts)

        assert id_es != id_nq


class TestMEMEventSentimentLedger:
    """Test JSONL ledger for MEM events with sentiment."""

    def test_log_event_with_sentiment(self):
        """Test logging event with sentiment context."""
        with tempfile.TemporaryDirectory() as tmpdir:
            ledger_path = Path(tmpdir) / "mem_events.jsonl"
            ledger = MEMEventSentimentLedger(ledger_path=ledger_path)

            # Create a mock ConfirmedEvent
            event = ConfirmedEvent(
                event_type="HH_CONFIRMED",
                price=4500.0,
                timestamp=datetime.now(timezone.utc),
                bar_index=42,
            )

            # Create a mock SentimentContext
            sentiment = SentimentContext(
                score=-0.5,
                magnitude=0.8,
                regime=SentimentRegime.RISK_OFF,
                confidence=0.75,
                timestamp_utc="2026-01-27T12:00:00+00:00",
                raw_inputs_hash="abc123",
                session_id="test_session",
                run_id="test_run",
                source="mock",
                cache_hit=False,
            )

            # Log the event
            logged = ledger.log_event(
                event=event,
                symbol="ES",
                session_id="test_session",
                sentiment=sentiment,
            )

            # Verify
            assert logged.event_type == "HH_CONFIRMED"
            assert logged.sentiment_score == -0.5
            assert logged.sentiment_regime == "RISK_OFF"

            # Read back
            records = ledger.get_all_records()
            assert len(records) == 1
            assert records[0].sentiment_regime == "RISK_OFF"

    def test_log_event_without_sentiment(self):
        """Test logging event without sentiment context."""
        with tempfile.TemporaryDirectory() as tmpdir:
            ledger_path = Path(tmpdir) / "mem_events.jsonl"
            ledger = MEMEventSentimentLedger(ledger_path=ledger_path)

            event = ConfirmedEvent(
                event_type="LL_CONFIRMED",
                price=4400.0,
                timestamp=datetime.now(timezone.utc),
                bar_index=50,
            )

            # Log without sentiment
            logged = ledger.log_event(
                event=event,
                symbol="ES",
                session_id="test_session",
                sentiment=None,
            )

            assert logged.has_sentiment() is False
            assert logged.sentiment_score is None

    def test_get_events_by_regime(self):
        """Test clustering events by sentiment regime."""
        with tempfile.TemporaryDirectory() as tmpdir:
            ledger_path = Path(tmpdir) / "mem_events.jsonl"
            ledger = MEMEventSentimentLedger(ledger_path=ledger_path)

            # Log events with different regimes
            for regime, score in [("RISK_ON", 0.6), ("RISK_OFF", -0.5), ("RISK_ON", 0.7)]:
                event = ConfirmedEvent(
                    event_type="HH_CONFIRMED",
                    price=4500.0,
                    timestamp=datetime.now(timezone.utc),
                    bar_index=42,
                )
                sentiment = SentimentContext(
                    score=score,
                    magnitude=0.8,
                    regime=SentimentRegime(regime),
                    confidence=0.75,
                    timestamp_utc="2026-01-27T12:00:00+00:00",
                    raw_inputs_hash="abc",
                    session_id="s",
                    run_id="r",
                    source="mock",
                    cache_hit=False,
                )
                ledger.log_event(event, "ES", "test_session", sentiment)

            # Query by regime
            risk_on_events = ledger.get_events_by_regime("RISK_ON")
            risk_off_events = ledger.get_events_by_regime("RISK_OFF")

            assert len(risk_on_events) == 2
            assert len(risk_off_events) == 1


class TestMEMEventSentimentWriter:
    """Test observer that attaches sentiment at write-time."""

    def test_observer_fires_after_event_creation(self):
        """Verify observer is called after MEM event is created."""
        with tempfile.TemporaryDirectory() as tmpdir:
            # Setup
            sentiment_ledger = SentimentLedger(
                ledger_path=Path(tmpdir) / "sentiment.jsonl"
            )
            sentiment_provider = SentimentProvider(
                sentiment_ledger=sentiment_ledger,
                use_mock=True,
            )
            mem_ledger = MEMEventSentimentLedger(
                ledger_path=Path(tmpdir) / "mem_events.jsonl"
            )

            writer = MEMEventSentimentWriter(
                sentiment_provider=sentiment_provider,
                ledger=mem_ledger,
                headlines_source=lambda: "Markets rally amid optimism",
                session_id="test_session",
                run_id="test_run",
                symbol="ES",
            )

            # Create MEM interface and record event with observer
            mem = MEMInterface(symbol="ES")
            mem.record_event(
                event_type="HH_CONFIRMED",
                price=4500.0,
                timestamp=datetime.now(timezone.utc),
                bar_index=42,
                observer=writer.on_event_recorded,
            )

            # Verify event was logged to MEM ledger with sentiment
            records = mem_ledger.get_all_records()
            assert len(records) == 1
            assert records[0].event_type == "HH_CONFIRMED"
            assert records[0].has_sentiment() is True

    def test_observer_does_not_influence_mem_detection(self):
        """Verify observer has no return value and cannot influence MEM."""
        with tempfile.TemporaryDirectory() as tmpdir:
            sentiment_ledger = SentimentLedger(
                ledger_path=Path(tmpdir) / "sentiment.jsonl"
            )
            sentiment_provider = SentimentProvider(
                sentiment_ledger=sentiment_ledger,
                use_mock=True,
            )
            mem_ledger = MEMEventSentimentLedger(
                ledger_path=Path(tmpdir) / "mem_events.jsonl"
            )

            writer = MEMEventSentimentWriter(
                sentiment_provider=sentiment_provider,
                ledger=mem_ledger,
                headlines_source=lambda: "Markets crash amid panic",  # RISK_OFF
                session_id="test_session",
                run_id="test_run",
                symbol="ES",
            )

            # Create MEM interface
            mem = MEMInterface(symbol="ES")

            # Record event - MEM detection is NOT influenced by sentiment
            mem.record_event(
                event_type="HH_CONFIRMED",  # This is price-derived
                price=4500.0,
                timestamp=datetime.now(timezone.utc),
                bar_index=42,
                observer=writer.on_event_recorded,
            )

            # MEM events are stored independently of sentiment
            assert len(mem.get_confirmed_events()) == 1
            mem_event = mem.get_confirmed_events()[0]

            # MEM event has NO sentiment fields (it's pure)
            assert not hasattr(mem_event, "sentiment_score")
            assert not hasattr(mem_event, "sentiment_regime")


class TestMEMInterfaceObserverCallback:
    """Test MEMInterface observer callback integration."""

    def test_record_event_without_observer(self):
        """Test record_event works without observer (backward compatible)."""
        mem = MEMInterface(symbol="ES")

        mem.record_event(
            event_type="HH_CONFIRMED",
            price=4500.0,
            timestamp=datetime.now(timezone.utc),
            bar_index=42,
            # No observer
        )

        assert len(mem.get_confirmed_events()) == 1

    def test_record_event_with_observer(self):
        """Test record_event fires observer after creation."""
        mem = MEMInterface(symbol="ES")
        observer_called = []

        def mock_observer(event):
            observer_called.append(event)

        mem.record_event(
            event_type="HL_CONFIRMED",
            price=4450.0,
            timestamp=datetime.now(timezone.utc),
            bar_index=10,
            observer=mock_observer,
        )

        # Observer was called
        assert len(observer_called) == 1
        assert observer_called[0].event_type == "HL_CONFIRMED"

        # Event was still recorded in MEM
        assert len(mem.get_confirmed_events()) == 1


class TestReplayDeterminism:
    """Test replay produces identical sentiment attachment."""

    def test_same_headlines_same_sentiment(self):
        """Same headlines text should produce same cached sentiment."""
        with tempfile.TemporaryDirectory() as tmpdir:
            sentiment_ledger = SentimentLedger(
                ledger_path=Path(tmpdir) / "sentiment.jsonl"
            )
            sentiment_provider = SentimentProvider(
                sentiment_ledger=sentiment_ledger,
                use_mock=True,
            )

            # First call
            ctx1 = sentiment_provider.get_sentiment(
                text="Markets crash amid fears",
                session_id="replay_test",
                run_id="run_001",
            )

            # Second call (same text + session = cache hit)
            ctx2 = sentiment_provider.get_sentiment(
                text="Markets crash amid fears",
                session_id="replay_test",
                run_id="run_001",
            )

            # Same result
            assert ctx2.cache_hit is True
            assert ctx2.score == ctx1.score
            assert ctx2.regime == ctx1.regime


class TestMEMPurity:
    """Test MEM detection is not influenced by sentiment."""

    def test_mem_events_have_no_sentiment_fields(self):
        """Verify ConfirmedEvent has no sentiment fields."""
        event = ConfirmedEvent(
            event_type="HH_CONFIRMED",
            price=4500.0,
            timestamp=datetime.now(timezone.utc),
            bar_index=42,
        )

        # ConfirmedEvent should NOT have sentiment fields
        assert not hasattr(event, "sentiment_score")
        assert not hasattr(event, "sentiment_regime")
        assert not hasattr(event, "sentiment_confidence")

    def test_mem_interface_does_not_read_sentiment(self):
        """Verify MEMInterface has no sentiment-related methods."""
        mem = MEMInterface(symbol="ES")

        # MEMInterface should NOT have sentiment methods
        assert not hasattr(mem, "get_sentiment")
        assert not hasattr(mem, "set_sentiment")
        assert not hasattr(mem, "sentiment_provider")


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
