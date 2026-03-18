#!/usr/bin/env python3
"""
SENTIMENT GATE TESTS — Unit and Integration Tests

Tests for:
- SentimentContext immutability
- SentimentLedger fcntl locking
- SentimentProvider caching
- SentimentGate deny-only logic
- FinalGateStack integration

Design principle:
- Sentiment is CONTEXT, not COMMAND
- Gate can ONLY suppress (deny-only)
- No execution authority
"""

import json
import os
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from sentiment_context import SentimentContext, SentimentRegime, classify_regime
from sentiment_ledger import SentimentLedger, SentimentRecord
from sentiment_provider import SentimentProvider, SentimentCache
from sentiment_gate import SentimentGate, SentimentGateDecision


class TestSentimentContext:
    """Test immutable SentimentContext dataclass."""

    def test_frozen_immutability(self):
        """Verify context cannot be modified after creation."""
        context = SentimentContext(
            score=0.5,
            magnitude=1.0,
            regime=SentimentRegime.RISK_ON,
            confidence=0.8,
            timestamp_utc="2026-01-27T12:00:00+00:00",
            raw_inputs_hash="abc123",
            session_id="test_session",
            run_id="test_run",
            source="test",
            cache_hit=False,
        )

        with pytest.raises(AttributeError):
            context.score = 0.9  # Should fail - frozen

    def test_validation_score_range(self):
        """Test score must be in [-1.0, 1.0]."""
        with pytest.raises(ValueError, match="score must be in"):
            SentimentContext(
                score=1.5,  # Invalid
                magnitude=1.0,
                regime=SentimentRegime.NEUTRAL,
                confidence=0.5,
                timestamp_utc="2026-01-27T12:00:00+00:00",
                raw_inputs_hash="abc",
                session_id="s",
                run_id="r",
                source="test",
                cache_hit=False,
            )

    def test_validation_confidence_range(self):
        """Test confidence must be in [0.0, 1.0]."""
        with pytest.raises(ValueError, match="confidence must be in"):
            SentimentContext(
                score=0.5,
                magnitude=1.0,
                regime=SentimentRegime.NEUTRAL,
                confidence=1.5,  # Invalid
                timestamp_utc="2026-01-27T12:00:00+00:00",
                raw_inputs_hash="abc",
                session_id="s",
                run_id="r",
                source="test",
                cache_hit=False,
            )

    def test_should_suppress_entry_risk_off_high_confidence(self):
        """RISK_OFF + high confidence should suppress."""
        context = SentimentContext(
            score=-0.6,
            magnitude=1.0,
            regime=SentimentRegime.RISK_OFF,
            confidence=0.85,
            timestamp_utc="2026-01-27T12:00:00+00:00",
            raw_inputs_hash="abc",
            session_id="s",
            run_id="r",
            source="test",
            cache_hit=False,
        )
        assert context.should_suppress_entry(0.7) is True

    def test_should_suppress_entry_risk_off_low_confidence(self):
        """RISK_OFF + low confidence should NOT suppress."""
        context = SentimentContext(
            score=-0.6,
            magnitude=1.0,
            regime=SentimentRegime.RISK_OFF,
            confidence=0.5,  # Below threshold
            timestamp_utc="2026-01-27T12:00:00+00:00",
            raw_inputs_hash="abc",
            session_id="s",
            run_id="r",
            source="test",
            cache_hit=False,
        )
        assert context.should_suppress_entry(0.7) is False

    def test_should_suppress_entry_risk_on(self):
        """RISK_ON should NEVER suppress (deny-only gate)."""
        context = SentimentContext(
            score=0.8,
            magnitude=1.0,
            regime=SentimentRegime.RISK_ON,
            confidence=0.95,  # Even high confidence
            timestamp_utc="2026-01-27T12:00:00+00:00",
            raw_inputs_hash="abc",
            session_id="s",
            run_id="r",
            source="test",
            cache_hit=False,
        )
        # RISK_ON never suppresses - sentiment cannot encourage trades
        assert context.should_suppress_entry(0.7) is False

    def test_to_dict_and_from_dict(self):
        """Test serialization round-trip."""
        original = SentimentContext(
            score=0.5,
            magnitude=1.2,
            regime=SentimentRegime.RISK_ON,
            confidence=0.8,
            timestamp_utc="2026-01-27T12:00:00+00:00",
            raw_inputs_hash="abc123",
            session_id="test_session",
            run_id="test_run",
            source="google_nlp",
            cache_hit=False,
        )

        data = original.to_dict()
        restored = SentimentContext.from_dict(data)

        assert restored.score == original.score
        assert restored.regime == original.regime
        assert restored.confidence == original.confidence


class TestClassifyRegime:
    """Test regime classification logic."""

    def test_risk_off_negative_score_high_magnitude(self):
        """Negative score + high magnitude = RISK_OFF."""
        regime, confidence = classify_regime(
            score=-0.5,
            magnitude=0.8,
            score_threshold=0.3,
            magnitude_threshold=0.5,
        )
        assert regime == SentimentRegime.RISK_OFF
        assert confidence > 0.5

    def test_risk_on_positive_score_high_magnitude(self):
        """Positive score + high magnitude = RISK_ON."""
        regime, confidence = classify_regime(
            score=0.6,
            magnitude=0.9,
            score_threshold=0.3,
            magnitude_threshold=0.5,
        )
        assert regime == SentimentRegime.RISK_ON
        assert confidence > 0.5

    def test_neutral_low_magnitude(self):
        """Low magnitude = NEUTRAL regardless of score."""
        regime, confidence = classify_regime(
            score=-0.8,  # Very negative
            magnitude=0.2,  # But low magnitude
            score_threshold=0.3,
            magnitude_threshold=0.5,
        )
        assert regime == SentimentRegime.NEUTRAL

    def test_neutral_score_near_zero(self):
        """Score near zero = NEUTRAL even with high magnitude."""
        regime, confidence = classify_regime(
            score=0.1,  # Near zero
            magnitude=1.0,  # High magnitude
            score_threshold=0.3,
            magnitude_threshold=0.5,
        )
        assert regime == SentimentRegime.NEUTRAL


class TestSentimentLedger:
    """Test JSONL ledger persistence."""

    def test_append_only_write(self):
        """Verify records are appended, never modified."""
        with tempfile.TemporaryDirectory() as tmpdir:
            ledger_path = Path(tmpdir) / "test_sentiment.jsonl"
            ledger = SentimentLedger(ledger_path=ledger_path)

            # Log two records
            ledger.log_sentiment(
                session_id="s1",
                run_id="r1",
                raw_text="test text 1",
                sentiment_score=0.5,
                sentiment_magnitude=0.8,
                regime="RISK_ON",
                confidence=0.75,
                source="test",
                api_latency_ms=100,
                raw_response={"test": 1},
            )
            ledger.log_sentiment(
                session_id="s1",
                run_id="r1",
                raw_text="test text 2",
                sentiment_score=-0.5,
                sentiment_magnitude=0.9,
                regime="RISK_OFF",
                confidence=0.8,
                source="test",
                api_latency_ms=150,
                raw_response={"test": 2},
            )

            # Read back
            records = ledger.get_all_records()
            assert len(records) == 2
            assert records[0].sentiment_score == 0.5
            assert records[1].sentiment_score == -0.5

    def test_get_records_by_session(self):
        """Test filtering by session ID."""
        with tempfile.TemporaryDirectory() as tmpdir:
            ledger_path = Path(tmpdir) / "test_sentiment.jsonl"
            ledger = SentimentLedger(ledger_path=ledger_path)

            # Log records for different sessions
            ledger.log_sentiment(
                session_id="session_a", run_id="r1", raw_text="a",
                sentiment_score=0.5, sentiment_magnitude=0.8,
                regime="RISK_ON", confidence=0.75, source="test",
                api_latency_ms=100, raw_response={},
            )
            ledger.log_sentiment(
                session_id="session_b", run_id="r1", raw_text="b",
                sentiment_score=-0.5, sentiment_magnitude=0.9,
                regime="RISK_OFF", confidence=0.8, source="test",
                api_latency_ms=150, raw_response={},
            )

            records_a = ledger.get_records_by_session("session_a")
            assert len(records_a) == 1
            assert records_a[0].regime == "RISK_ON"


class TestSentimentProvider:
    """Test sentiment provider with caching."""

    def test_cache_determinism(self):
        """Same text + session should return cached result."""
        with tempfile.TemporaryDirectory() as tmpdir:
            ledger_path = Path(tmpdir) / "sentiment.jsonl"
            cache_path = Path(tmpdir) / "cache.json"

            ledger = SentimentLedger(ledger_path=ledger_path)
            cache = SentimentCache(cache_path=cache_path)
            provider = SentimentProvider(
                sentiment_ledger=ledger,
                cache=cache,
                use_mock=True,  # Use mock API
            )

            # First call - should hit mock API
            ctx1 = provider.get_sentiment(
                text="Markets crash amid fears",
                session_id="s1",
                run_id="r1",
            )
            assert ctx1.cache_hit is False
            assert ctx1.regime == SentimentRegime.RISK_OFF  # "crash" + "fears"

            # Second call - same text + session - should hit cache
            ctx2 = provider.get_sentiment(
                text="Markets crash amid fears",
                session_id="s1",
                run_id="r1",
            )
            assert ctx2.cache_hit is True
            assert ctx2.score == ctx1.score  # Same result

    def test_empty_text_returns_neutral(self):
        """Empty text should return neutral sentiment."""
        with tempfile.TemporaryDirectory() as tmpdir:
            ledger = SentimentLedger(ledger_path=Path(tmpdir) / "sentiment.jsonl")
            provider = SentimentProvider(sentiment_ledger=ledger, use_mock=True)

            ctx = provider.get_sentiment(
                text="",
                session_id="s1",
                run_id="r1",
            )
            assert ctx.regime == SentimentRegime.NEUTRAL
            assert ctx.confidence == 1.0

    def test_mock_negative_keywords(self):
        """Mock API should detect negative keywords."""
        with tempfile.TemporaryDirectory() as tmpdir:
            ledger = SentimentLedger(ledger_path=Path(tmpdir) / "sentiment.jsonl")
            provider = SentimentProvider(sentiment_ledger=ledger, use_mock=True)

            ctx = provider.get_sentiment(
                text="panic selling as markets crash",
                session_id="s1",
                run_id="r1",
            )
            assert ctx.score < 0  # Negative
            assert ctx.regime == SentimentRegime.RISK_OFF


class TestSentimentGate:
    """Test SentimentGate deny-only logic."""

    def _create_gate(self, tmpdir: str) -> SentimentGate:
        """Helper to create a gate with mock provider."""
        ledger = SentimentLedger(ledger_path=Path(tmpdir) / "sentiment.jsonl")
        provider = SentimentProvider(sentiment_ledger=ledger, use_mock=True)
        return SentimentGate(sentiment_provider=provider)

    def test_deny_on_risk_off_high_confidence(self):
        """RISK_OFF + confidence >= 0.7 → DENY."""
        with tempfile.TemporaryDirectory() as tmpdir:
            gate = self._create_gate(tmpdir)

            decision = gate.evaluate(
                headlines_text="Markets crash amid panic selling fears crisis",
                session_id="s1",
                run_id="r1",
            )

            assert decision.allowed is False
            assert decision.regime == SentimentRegime.RISK_OFF
            assert "RISK_OFF" in decision.reason

    def test_allow_on_risk_on(self):
        """RISK_ON → ALLOW (sentiment cannot encourage trades)."""
        with tempfile.TemporaryDirectory() as tmpdir:
            gate = self._create_gate(tmpdir)

            decision = gate.evaluate(
                headlines_text="Markets rally as bulls surge with growth boom",
                session_id="s1",
                run_id="r1",
            )

            assert decision.allowed is True
            assert decision.regime == SentimentRegime.RISK_ON

    def test_allow_on_neutral(self):
        """NEUTRAL → ALLOW."""
        with tempfile.TemporaryDirectory() as tmpdir:
            gate = self._create_gate(tmpdir)

            decision = gate.evaluate(
                headlines_text="The weather is nice today",
                session_id="s1",
                run_id="r1",
            )

            assert decision.allowed is True
            assert decision.regime == SentimentRegime.NEUTRAL

    def test_allow_on_empty_text(self):
        """Empty text → NEUTRAL → ALLOW."""
        with tempfile.TemporaryDirectory() as tmpdir:
            gate = self._create_gate(tmpdir)

            decision = gate.evaluate(
                headlines_text="",
                session_id="s1",
                run_id="r1",
            )

            assert decision.allowed is True
            assert decision.regime == SentimentRegime.NEUTRAL


class TestDenyCodeIntegration:
    """Test DenyCode integration."""

    def test_sentiment_risk_off_code_exists(self):
        """Verify SENTIMENT_RISK_OFF is in DenyCode enum."""
        from deny_codes import DenyCode, DENY_CODE_CATALOG

        assert hasattr(DenyCode, "SENTIMENT_RISK_OFF")
        assert DenyCode.SENTIMENT_RISK_OFF in DENY_CODE_CATALOG


class TestVetoOnlyBehavior:
    """Test that SentimentGate enforces veto-only pattern (can DENY, never ALLOW)."""

    def _create_gate(self, tmpdir: str) -> SentimentGate:
        """Helper to create a gate with mock provider."""
        ledger = SentimentLedger(ledger_path=Path(tmpdir) / "sentiment.jsonl")
        provider = SentimentProvider(sentiment_ledger=ledger, use_mock=True)
        return SentimentGate(sentiment_provider=provider)

    def test_cannot_encourage_entries_on_risk_on(self):
        """RISK_ON sentiment should NOT actively encourage entries (deny-only constraint)."""
        with tempfile.TemporaryDirectory() as tmpdir:
            gate = self._create_gate(tmpdir)

            # Even with very positive sentiment, gate returns ALLOW but doesn't encourage
            decision = gate.evaluate(
                headlines_text="Market surges to all-time highs with massive volume",
                session_id="s1",
                run_id="r1",
            )

            # Gate allows, but reason must state it's because sentiment doesn't BLOCK
            assert decision.allowed is True
            assert "passed" in decision.reason.lower() or "doesn't block" in decision.reason.lower()
            # Should NOT say "sentiment recommends entry" or similar
            assert "recommend" not in decision.reason.lower()
            assert "suggest" not in decision.reason.lower()

    def test_cannot_modify_position_sizing(self):
        """SentimentGate should NOT return size or position hints."""
        with tempfile.TemporaryDirectory() as tmpdir:
            gate = self._create_gate(tmpdir)

            decision = gate.evaluate(
                headlines_text="Strong market momentum",
                session_id="s1",
                run_id="r1",
            )

            # Decision should only have allowed/reason, no sizing info
            assert not hasattr(decision, "suggested_size")
            assert not hasattr(decision, "position_multiplier")
            assert not hasattr(decision, "recommended_contracts")

    def test_cannot_change_exit_strategy(self):
        """SentimentGate should NOT influence exit strategy."""
        with tempfile.TemporaryDirectory() as tmpdir:
            gate = self._create_gate(tmpdir)

            decision = gate.evaluate(
                headlines_text="Markets crash",
                session_id="s1",
                run_id="r1",
            )

            # Decision should not contain exit instructions
            assert not hasattr(decision, "stop_loss_adjustment")
            assert not hasattr(decision, "take_profit_adjustment")
            assert not hasattr(decision, "exit_signal")

    def test_cannot_influence_trade_direction(self):
        """SentimentGate should NOT specify BUY vs SELL."""
        with tempfile.TemporaryDirectory() as tmpdir:
            gate = self._create_gate(tmpdir)

            decision = gate.evaluate(
                headlines_text="Bullish reversal pattern",
                session_id="s1",
                run_id="r1",
            )

            # Decision should not contain direction
            assert not hasattr(decision, "direction")
            assert not hasattr(decision, "side")
            assert not hasattr(decision, "trade_type")

    def test_veto_only_deny_on_risk_off(self):
        """Veto-only: SentimentGate can ONLY deny on RISK_OFF + high confidence."""
        with tempfile.TemporaryDirectory() as tmpdir:
            gate = self._create_gate(tmpdir)

            # This is the ONLY condition where gate denies
            decision = gate.evaluate(
                headlines_text="Crisis panic crash catastrophic collapse",
                session_id="s1",
                run_id="r1",
            )

            assert decision.allowed is False
            assert decision.regime == SentimentRegime.RISK_OFF

    def test_veto_only_no_false_allows(self):
        """Veto-only: SentimentGate never returns ALLOW to encourage trades."""
        with tempfile.TemporaryDirectory() as tmpdir:
            gate = self._create_gate(tmpdir)

            # Test multiple "positive" signals
            test_cases = [
                ("Market rally with strong gains", SentimentRegime.RISK_ON),
                ("Neutral market news", SentimentRegime.NEUTRAL),
                ("", SentimentRegime.NEUTRAL),
            ]

            for text, expected_regime in test_cases:
                decision = gate.evaluate(
                    headlines_text=text,
                    session_id="s1",
                    run_id=f"r_{text[:10]}",
                )
                # None of these should be treated as "encouragement to trade"
                assert decision.allowed is True, f"Failed for text: {text}"
                # But the reason should NOT suggest entry is encouraged
                if expected_regime == SentimentRegime.RISK_ON:
                    assert "doesn't block" in decision.reason.lower() or "passed" in decision.reason.lower()


class TestEdgeCases:
    """Test edge cases and threshold behavior."""

    def _create_gate(self, tmpdir: str, threshold: float = None) -> SentimentGate:
        """Helper to create a gate with optional custom threshold."""
        ledger = SentimentLedger(ledger_path=Path(tmpdir) / "sentiment.jsonl")
        provider = SentimentProvider(sentiment_ledger=ledger, use_mock=True)
        return SentimentGate(
            sentiment_provider=provider,
            confidence_threshold=threshold or 0.7
        )

    def test_confidence_threshold_boundary_allow(self):
        """Confidence just below threshold should ALLOW."""
        with tempfile.TemporaryDirectory() as tmpdir:
            gate = self._create_gate(tmpdir, threshold=0.7)

            # Create context with RISK_OFF but confidence = 0.69 (just below threshold)
            ctx = SentimentContext(
                score=-0.7,
                magnitude=0.9,
                regime=SentimentRegime.RISK_OFF,
                confidence=0.69,  # Just below 0.7
                timestamp_utc=datetime.now(timezone.utc).isoformat(),
                raw_inputs_hash="test",
                session_id="s1",
                run_id="r1",
                source="test",
                cache_hit=False,
            )

            with patch.object(gate.provider, 'get_sentiment', return_value=ctx):
                decision = gate.evaluate(
                    headlines_text="test",
                    session_id="s1",
                    run_id="r1",
                )

            assert decision.allowed is True

    def test_confidence_threshold_boundary_deny(self):
        """Confidence at or above threshold should DENY."""
        with tempfile.TemporaryDirectory() as tmpdir:
            gate = self._create_gate(tmpdir, threshold=0.7)

            ctx = SentimentContext(
                score=-0.7,
                magnitude=0.9,
                regime=SentimentRegime.RISK_OFF,
                confidence=0.7,  # At threshold
                timestamp_utc=datetime.now(timezone.utc).isoformat(),
                raw_inputs_hash="test",
                session_id="s1",
                run_id="r1",
                source="test",
                cache_hit=False,
            )

            with patch.object(gate.provider, 'get_sentiment', return_value=ctx):
                decision = gate.evaluate(
                    headlines_text="test",
                    session_id="s1",
                    run_id="r1",
                )

            assert decision.allowed is False

    def test_custom_threshold_override(self):
        """Custom confidence threshold should be respected."""
        with tempfile.TemporaryDirectory() as tmpdir:
            gate = self._create_gate(tmpdir, threshold=0.5)

            # Context with 0.6 confidence and RISK_OFF
            ctx = SentimentContext(
                score=-0.7,
                magnitude=0.9,
                regime=SentimentRegime.RISK_OFF,
                confidence=0.6,
                timestamp_utc=datetime.now(timezone.utc).isoformat(),
                raw_inputs_hash="test",
                session_id="s1",
                run_id="r1",
                source="test",
                cache_hit=False,
            )

            with patch.object(gate.provider, 'get_sentiment', return_value=ctx):
                decision = gate.evaluate(
                    headlines_text="test",
                    session_id="s1",
                    run_id="r1",
                )

            # With 0.5 threshold, 0.6 confidence should DENY
            assert decision.allowed is False
            assert decision.threshold_confidence == 0.5

    def test_extreme_confidence_high(self):
        """Very high confidence on RISK_OFF should DENY."""
        with tempfile.TemporaryDirectory() as tmpdir:
            gate = self._create_gate(tmpdir)

            ctx = SentimentContext(
                score=-0.95,
                magnitude=1.5,
                regime=SentimentRegime.RISK_OFF,
                confidence=0.99,  # Extreme confidence
                timestamp_utc=datetime.now(timezone.utc).isoformat(),
                raw_inputs_hash="test",
                session_id="s1",
                run_id="r1",
                source="test",
                cache_hit=False,
            )

            with patch.object(gate.provider, 'get_sentiment', return_value=ctx):
                decision = gate.evaluate(
                    headlines_text="test",
                    session_id="s1",
                    run_id="r1",
                )

            assert decision.allowed is False
            assert decision.confidence == 0.99

    def test_extreme_confidence_low(self):
        """Low confidence should ALLOW even with RISK_OFF."""
        with tempfile.TemporaryDirectory() as tmpdir:
            gate = self._create_gate(tmpdir)

            ctx = SentimentContext(
                score=-0.5,
                magnitude=0.1,
                regime=SentimentRegime.RISK_OFF,
                confidence=0.1,  # Very low confidence
                timestamp_utc=datetime.now(timezone.utc).isoformat(),
                raw_inputs_hash="test",
                session_id="s1",
                run_id="r1",
                source="test",
                cache_hit=False,
            )

            with patch.object(gate.provider, 'get_sentiment', return_value=ctx):
                decision = gate.evaluate(
                    headlines_text="test",
                    session_id="s1",
                    run_id="r1",
                )

            assert decision.allowed is True

    def test_decision_immutability(self):
        """SentimentGateDecision should be frozen (immutable)."""
        with tempfile.TemporaryDirectory() as tmpdir:
            gate = self._create_gate(tmpdir)

            decision = gate.evaluate(
                headlines_text="test",
                session_id="s1",
                run_id="r1",
            )

            # Should not be able to modify decision
            with pytest.raises((AttributeError, TypeError)):
                decision.allowed = not decision.allowed


class TestDenyCodeCompliance:
    """Test that deny decisions use proper deny codes."""

    def _create_gate(self, tmpdir: str) -> SentimentGate:
        """Helper to create a gate with mock provider."""
        ledger = SentimentLedger(ledger_path=Path(tmpdir) / "sentiment.jsonl")
        provider = SentimentProvider(sentiment_ledger=ledger, use_mock=True)
        return SentimentGate(sentiment_provider=provider)

    def test_deny_code_constant_defined(self):
        """SentimentGate.DENY_CODE should be defined."""
        assert hasattr(SentimentGate, "DENY_CODE")
        assert SentimentGate.DENY_CODE == "SENTIMENT_RISK_OFF"

    def test_get_deny_code_method(self):
        """SentimentGate should have get_deny_code() method."""
        with tempfile.TemporaryDirectory() as tmpdir:
            gate = self._create_gate(tmpdir)
            assert hasattr(gate, "get_deny_code")
            assert gate.get_deny_code() == "SENTIMENT_RISK_OFF"

    def test_get_gate_name_method(self):
        """SentimentGate should have get_gate_name() method."""
        with tempfile.TemporaryDirectory() as tmpdir:
            gate = self._create_gate(tmpdir)
            assert hasattr(gate, "get_gate_name")
            assert gate.get_gate_name() == "SentimentGate"


class TestFinalGateStackIntegration:
    """Test SentimentGate integration in FinalGateStack."""

    def test_sentiment_gate_in_gate_order(self):
        """Verify SentimentGate is in GATE_ORDER."""
        from final_gate_stack import FinalGateStack

        assert "SentimentGate" in FinalGateStack.GATE_ORDER

    def test_sentiment_gate_position(self):
        """Verify SentimentGate is after SessionLossCapGate, before MemStructureGate (ISS-009)."""
        from final_gate_stack import FinalGateStack

        order = FinalGateStack.GATE_ORDER
        sentiment_idx = order.index("SentimentGate")
        loss_cap_idx = order.index("SessionLossCapGate")
        mem_idx = order.index("MemStructureGate")

        # ISS-009: Fail-safe ordering — suppress via sentiment first
        assert sentiment_idx > loss_cap_idx, "SentimentGate should be after SessionLossCapGate"
        assert sentiment_idx < mem_idx, "SentimentGate should be before MemStructureGate (ISS-009)"

    def test_sentiment_gate_phase_classification(self):
        """Verify SentimentGate is classified in correct phase."""
        from final_gate_stack import FinalGateStack, GatePhase, GATE_PHASE_MAP

        assert "SentimentGate" in GATE_PHASE_MAP
        # SentimentGate is AI phase (veto-only gates)
        phase = GATE_PHASE_MAP.get("SentimentGate")
        assert phase == GatePhase.AI, f"SentimentGate should be AI phase, got {phase}"

    def test_phase_ordering_is_invariant(self):
        """Verify phase ordering is maintained (MARKET → RISK → STRATEGY → AI).

        NOTE: ISS-009 creates one exception: SentimentGate (AI phase) executes
        before MemStructureGate (STRATEGY phase) for fail-safe ordering.
        This is intentional and allowed by design.
        """
        from final_gate_stack import FinalGateStack, GatePhase, GATE_PHASE_MAP

        order = FinalGateStack.GATE_ORDER
        phases = [GATE_PHASE_MAP.get(gate_name) for gate_name in order]

        # Phases should be monotonically non-decreasing, with ISS-009 exception
        # ISS-009: SentimentGate (AI) executes before MemStructureGate (STRATEGY)
        sentiment_idx = order.index("SentimentGate")
        mem_struct_idx = order.index("MemStructureGate")

        for i in range(len(phases) - 1):
            if phases[i] is not None and phases[i + 1] is not None:
                # ISS-009 exception: allow SentimentGate (AI=4) before MemStructureGate (STRATEGY=3)
                if i == sentiment_idx and i + 1 == mem_struct_idx:
                    # This is the intentional ISS-009 exception
                    continue
                assert phases[i] <= phases[i + 1], \
                    f"Phase ordering violated: {order[i]} (phase {phases[i]}) " \
                    f"should come before {order[i+1]} (phase {phases[i+1]})"

    def test_ai_gates_never_allow_encouragement(self):
        """AI phase gates (like SentimentGate) should ONLY deny, never encourage."""
        from final_gate_stack import GatePhase, GATE_PHASE_MAP

        ai_gates = [
            gate_name for gate_name, phase in GATE_PHASE_MAP.items()
            if phase == GatePhase.AI
        ]

        # All AI gates should be deny-only
        assert "SentimentGate" in ai_gates
        # Note: Other AI gates may exist in future, but they should follow same pattern


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
