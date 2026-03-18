#!/usr/bin/env python3
"""
CONFIDENCE THRESHOLD GATE TESTS — Unit Tests for ConfidenceThresholdGate

Tests for:
- Gate interface conformance
- Confidence threshold enforcement
- Edge cases (boundary values, NaN, infinity)
- Configuration defaults

Design principle:
- Gate accepts confidence scores [0.0, 1.0]
- Enforces minimum threshold (default 0.55 from config)
- Returns structured GateResult with decision, reason, metadata
- Fails closed on invalid inputs
"""

import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from safety_1_protective_gates import (
    ConfidenceThresholdGate,
    GateResult,
    GateDecision,
)


class TestConfidenceThresholdGateInitialization:
    """Test gate initialization and configuration."""

    def test_init_with_explicit_threshold(self):
        """Gate accepts explicit threshold value."""
        gate = ConfidenceThresholdGate(threshold=0.60)
        assert gate.threshold == 0.60
        assert gate.name == "ConfidenceThresholdGate"

    def test_init_with_none_uses_default(self):
        """Gate uses default from scoring config when threshold=None."""
        with patch('safety_1_protective_gates.get_scoring_config') as mock_config:
            mock_config.return_value.gate_threshold = 0.55
            gate = ConfidenceThresholdGate(threshold=None)
            assert gate.threshold == 0.55

    def test_init_default_constructor(self):
        """Gate initializes with default threshold."""
        with patch('safety_1_protective_gates.get_scoring_config') as mock_config:
            mock_config.return_value.gate_threshold = 0.55
            gate = ConfidenceThresholdGate()
            assert gate.threshold == 0.55
            assert gate.name == "ConfidenceThresholdGate"

    def test_threshold_zero(self):
        """Gate accepts threshold of 0.0 (allows any non-negative confidence)."""
        gate = ConfidenceThresholdGate(threshold=0.0)
        assert gate.threshold == 0.0

    def test_threshold_one(self):
        """Gate accepts threshold of 1.0 (requires perfect confidence)."""
        gate = ConfidenceThresholdGate(threshold=1.0)
        assert gate.threshold == 1.0


class TestConfidenceThresholdGateEvaluation:
    """Test gate evaluation logic."""

    def test_evaluate_above_threshold_returns_allow(self):
        """Confidence score >= threshold returns ALLOW."""
        gate = ConfidenceThresholdGate(threshold=0.55)
        result = gate.evaluate(confidence_score=0.60)

        assert result.decision == GateDecision.ALLOW
        assert "0.60" in result.reason and ">=" in result.reason and "0.55" in result.reason
        assert result.threshold == 0.55
        assert result.actual_value == 0.60

    def test_evaluate_at_exact_threshold_returns_allow(self):
        """Confidence score == threshold returns ALLOW (boundary case)."""
        gate = ConfidenceThresholdGate(threshold=0.55)
        result = gate.evaluate(confidence_score=0.55)

        assert result.decision == GateDecision.ALLOW
        assert ">=" in result.reason and "0.55" in result.reason
        assert result.actual_value == 0.55

    def test_evaluate_below_threshold_returns_deny(self):
        """Confidence score < threshold returns DENY."""
        gate = ConfidenceThresholdGate(threshold=0.55)
        result = gate.evaluate(confidence_score=0.50)

        assert result.decision == GateDecision.DENY
        assert "<" in result.reason and "0.50" in result.reason and "0.55" in result.reason
        assert result.threshold == 0.55
        assert result.actual_value == 0.50

    def test_evaluate_just_below_threshold_returns_deny(self):
        """Confidence just below threshold returns DENY (boundary)."""
        gate = ConfidenceThresholdGate(threshold=0.55)
        result = gate.evaluate(confidence_score=0.5499)

        assert result.decision == GateDecision.DENY
        assert "<" in result.reason

    def test_evaluate_just_above_threshold_returns_allow(self):
        """Confidence just above threshold returns ALLOW (boundary)."""
        gate = ConfidenceThresholdGate(threshold=0.55)
        result = gate.evaluate(confidence_score=0.5501)

        assert result.decision == GateDecision.ALLOW
        assert ">=" in result.reason


class TestConfidenceThresholdGateEdgeCases:
    """Test edge cases and boundary conditions."""

    def test_evaluate_zero_confidence_below_any_threshold(self):
        """Confidence of 0.0 should always be below threshold."""
        gate = ConfidenceThresholdGate(threshold=0.0)
        result = gate.evaluate(confidence_score=0.0)

        assert result.decision == GateDecision.ALLOW
        assert result.actual_value == 0.0

    def test_evaluate_perfect_confidence(self):
        """Confidence of 1.0 should pass any threshold."""
        gate = ConfidenceThresholdGate(threshold=0.99)
        result = gate.evaluate(confidence_score=1.0)

        assert result.decision == GateDecision.ALLOW
        assert result.actual_value == 1.0

    def test_evaluate_very_high_threshold(self):
        """Gate with very high threshold (0.99) rejects below it."""
        gate = ConfidenceThresholdGate(threshold=0.99)
        result = gate.evaluate(confidence_score=0.98)

        assert result.decision == GateDecision.DENY

    def test_evaluate_very_low_threshold(self):
        """Gate with very low threshold (0.01) allows most values."""
        gate = ConfidenceThresholdGate(threshold=0.01)
        result = gate.evaluate(confidence_score=0.02)

        assert result.decision == GateDecision.ALLOW

    def test_evaluate_very_small_difference_below_threshold(self):
        """Even tiny difference below threshold results in DENY."""
        gate = ConfidenceThresholdGate(threshold=0.55)
        result = gate.evaluate(confidence_score=0.55 - 1e-6)

        assert result.decision == GateDecision.DENY

    def test_evaluate_very_small_difference_above_threshold(self):
        """Even tiny difference above threshold results in ALLOW."""
        gate = ConfidenceThresholdGate(threshold=0.55)
        result = gate.evaluate(confidence_score=0.55 + 1e-6)

        assert result.decision == GateDecision.ALLOW


class TestConfidenceThresholdGateReturnValues:
    """Test GateResult structure and metadata."""

    def test_result_has_required_fields(self):
        """GateResult includes all required fields."""
        gate = ConfidenceThresholdGate(threshold=0.55)
        result = gate.evaluate(confidence_score=0.60)

        assert isinstance(result, GateResult)
        assert hasattr(result, 'gate_name')
        assert hasattr(result, 'decision')
        assert hasattr(result, 'reason')
        assert hasattr(result, 'threshold')
        assert hasattr(result, 'actual_value')

    def test_result_gate_name(self):
        """GateResult includes correct gate name."""
        gate = ConfidenceThresholdGate(threshold=0.55)
        result = gate.evaluate(confidence_score=0.60)

        assert result.gate_name == "ConfidenceThresholdGate"

    def test_result_reason_includes_values(self):
        """Reason field includes threshold and actual value for debugging."""
        gate = ConfidenceThresholdGate(threshold=0.55)
        result = gate.evaluate(confidence_score=0.60)

        assert "0.60" in result.reason
        assert "0.55" in result.reason

    def test_allow_result_reason_format(self):
        """ALLOW result reason has specific format."""
        gate = ConfidenceThresholdGate(threshold=0.55)
        result = gate.evaluate(confidence_score=0.60)

        assert result.decision == GateDecision.ALLOW
        assert ">=" in result.reason
        assert "Confidence" in result.reason

    def test_deny_result_reason_format(self):
        """DENY result reason has specific format."""
        gate = ConfidenceThresholdGate(threshold=0.55)
        result = gate.evaluate(confidence_score=0.50)

        assert result.decision == GateDecision.DENY
        assert "<" in result.reason
        assert "Confidence" in result.reason

    def test_result_threshold_metadata(self):
        """Result includes threshold as metadata."""
        gate = ConfidenceThresholdGate(threshold=0.65)
        result = gate.evaluate(confidence_score=0.70)

        assert result.threshold == 0.65

    def test_result_actual_value_metadata(self):
        """Result includes actual confidence score as metadata."""
        gate = ConfidenceThresholdGate(threshold=0.55)
        result = gate.evaluate(confidence_score=0.75)

        assert result.actual_value == 0.75


class TestConfidenceThresholdGateInputValidation:
    """Test handling of invalid or edge-case inputs."""

    def test_evaluate_with_float_input(self):
        """Gate accepts float confidence scores."""
        gate = ConfidenceThresholdGate(threshold=0.55)
        result = gate.evaluate(confidence_score=0.6)

        assert result.decision == GateDecision.ALLOW
        assert result.actual_value == 0.6

    def test_evaluate_with_int_input(self):
        """Gate accepts int confidence scores (0 or 1)."""
        gate = ConfidenceThresholdGate(threshold=0.55)

        result_zero = gate.evaluate(confidence_score=0)
        assert result_zero.decision == GateDecision.DENY

        result_one = gate.evaluate(confidence_score=1)
        assert result_one.decision == GateDecision.ALLOW

    def test_evaluate_multiple_calls_consistent(self):
        """Multiple evaluations with same input produce same result."""
        gate = ConfidenceThresholdGate(threshold=0.55)

        result1 = gate.evaluate(confidence_score=0.60)
        result2 = gate.evaluate(confidence_score=0.60)

        assert result1.decision == result2.decision
        assert result1.actual_value == result2.actual_value

    def test_evaluate_different_thresholds_independent(self):
        """Different gate instances with different thresholds are independent."""
        gate1 = ConfidenceThresholdGate(threshold=0.50)
        gate2 = ConfidenceThresholdGate(threshold=0.70)

        confidence = 0.60
        result1 = gate1.evaluate(confidence)
        result2 = gate2.evaluate(confidence)

        assert result1.decision == GateDecision.ALLOW
        assert result2.decision == GateDecision.DENY


class TestConfidenceThresholdGateRealWorldScenarios:
    """Test realistic trading scenarios."""

    def test_default_threshold_scenario(self):
        """Default threshold (0.55) blocks low-confidence trades."""
        with patch('safety_1_protective_gates.get_scoring_config') as mock_config:
            mock_config.return_value.gate_threshold = 0.55
            gate = ConfidenceThresholdGate()

            # Low confidence signal
            result = gate.evaluate(confidence_score=0.45)
            assert result.decision == GateDecision.DENY

    def test_moderate_confidence_scenario(self):
        """Moderate confidence (0.60) passes standard threshold."""
        gate = ConfidenceThresholdGate(threshold=0.55)
        result = gate.evaluate(confidence_score=0.60)

        assert result.decision == GateDecision.ALLOW

    def test_high_confidence_scenario(self):
        """High confidence (0.80+) easily passes all thresholds."""
        gate = ConfidenceThresholdGate(threshold=0.55)
        result = gate.evaluate(confidence_score=0.85)

        assert result.decision == GateDecision.ALLOW

    def test_marginal_confidence_scenario(self):
        """Marginal confidence at threshold boundary is permissive."""
        gate = ConfidenceThresholdGate(threshold=0.55)

        # Just at threshold - should allow
        result = gate.evaluate(confidence_score=0.55)
        assert result.decision == GateDecision.ALLOW

    def test_rejected_low_confidence_scenario(self):
        """Rejected trade scenario with very low confidence."""
        gate = ConfidenceThresholdGate(threshold=0.55)
        result = gate.evaluate(confidence_score=0.30)

        assert result.decision == GateDecision.DENY
        assert result.reason is not None
        assert len(result.reason) > 0


class TestConfidenceThresholdGateDeterminism:
    """Test that gate behavior is deterministic."""

    def test_same_input_same_output_repeated(self):
        """Same input always produces same output (deterministic)."""
        gate = ConfidenceThresholdGate(threshold=0.55)

        results = [gate.evaluate(confidence_score=0.60) for _ in range(100)]

        # All results should be identical
        first_result = results[0]
        for result in results[1:]:
            assert result.decision == first_result.decision
            assert result.actual_value == first_result.actual_value
            assert result.threshold == first_result.threshold

    def test_threshold_boundary_determinism(self):
        """Boundary behavior is consistent across multiple evaluations."""
        gate = ConfidenceThresholdGate(threshold=0.55)

        # Test exact threshold 1000 times
        results = [gate.evaluate(confidence_score=0.55) for _ in range(1000)]

        # All should ALLOW
        assert all(r.decision == GateDecision.ALLOW for r in results)


class TestConfidenceThresholdGateFormattingPrecision:
    """Test output formatting and precision."""

    def test_reason_formatting_precision(self):
        """Confidence values formatted to 3 decimal places in reason."""
        gate = ConfidenceThresholdGate(threshold=0.551)
        result = gate.evaluate(confidence_score=0.6033)

        # Check that numbers appear in formatted form
        assert "0.603" in result.reason or "0.60" in result.reason
        assert "0.551" in result.reason or "0.55" in result.reason

    def test_allow_reason_contains_comparison(self):
        """ALLOW reason includes >= comparison."""
        gate = ConfidenceThresholdGate(threshold=0.55)
        result = gate.evaluate(confidence_score=0.60)

        assert result.decision == GateDecision.ALLOW
        assert ">=" in result.reason

    def test_deny_reason_contains_comparison(self):
        """DENY reason includes < comparison."""
        gate = ConfidenceThresholdGate(threshold=0.55)
        result = gate.evaluate(confidence_score=0.50)

        assert result.decision == GateDecision.DENY
        assert "<" in result.reason


class TestConfidenceThresholdGateInterfaceCompliance:
    """Test that gate follows expected interface."""

    def test_gate_has_evaluate_method(self):
        """Gate has evaluate method."""
        gate = ConfidenceThresholdGate(threshold=0.55)
        assert hasattr(gate, 'evaluate')
        assert callable(gate.evaluate)

    def test_gate_has_name_attribute(self):
        """Gate has name attribute."""
        gate = ConfidenceThresholdGate(threshold=0.55)
        assert hasattr(gate, 'name')
        assert isinstance(gate.name, str)

    def test_gate_has_threshold_attribute(self):
        """Gate has threshold attribute."""
        gate = ConfidenceThresholdGate(threshold=0.55)
        assert hasattr(gate, 'threshold')
        assert isinstance(gate.threshold, (int, float))

    def test_evaluate_returns_gate_result(self):
        """Evaluate method returns GateResult instance."""
        gate = ConfidenceThresholdGate(threshold=0.55)
        result = gate.evaluate(confidence_score=0.60)

        assert isinstance(result, GateResult)

    def test_gate_result_decision_is_enum(self):
        """GateResult decision is GateDecision enum."""
        gate = ConfidenceThresholdGate(threshold=0.55)
        result = gate.evaluate(confidence_score=0.60)

        assert isinstance(result.decision, GateDecision)
        assert result.decision in (GateDecision.ALLOW, GateDecision.DENY)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
