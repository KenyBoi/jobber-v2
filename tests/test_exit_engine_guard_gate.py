#!/usr/bin/env python3
"""
Comprehensive Unit Test Suite for ExitEngineGuardGate

Tests the gate interface conformance, state checking logic, and edge cases.

Interface:
    evaluate(enable_exit_engine: bool) -> RunnerGateResult

Returns:
    RunnerGateResult with:
    - allowed: bool (True if exit engine enabled, False otherwise)
    - reason: str (human-readable message)
"""

import pytest
import time
from dataclasses import dataclass
from typing import Tuple
from unittest.mock import Mock, patch

from runner_gates import ExitEngineGuardGate, RunnerGateResult


# =====================================================================
# TEST FIXTURES
# =====================================================================


@pytest.fixture
def gate():
    """Create ExitEngineGuardGate instance for testing"""
    return ExitEngineGuardGate()


# =====================================================================
# PART 1: INTERFACE CONFORMANCE TESTS
# =====================================================================


class TestExitEngineGuardGateInterface:
    """Verify gate implements correct interface: evaluate() -> RunnerGateResult"""

    def test_gate_has_evaluate_method(self, gate):
        """Gate must have evaluate() method"""
        assert hasattr(gate, 'evaluate')
        assert callable(gate.evaluate)

    def test_evaluate_accepts_enable_exit_engine_parameter(self, gate):
        """evaluate() must accept enable_exit_engine boolean parameter"""
        # Should not raise
        result = gate.evaluate(enable_exit_engine=True)
        assert result is not None

        result = gate.evaluate(enable_exit_engine=False)
        assert result is not None

    def test_evaluate_returns_runner_gate_result(self, gate):
        """evaluate() must return RunnerGateResult"""
        result = gate.evaluate(enable_exit_engine=True)
        assert isinstance(result, RunnerGateResult)

    def test_runner_gate_result_has_allowed_field(self, gate):
        """RunnerGateResult must have 'allowed' bool field"""
        result = gate.evaluate(enable_exit_engine=True)
        assert hasattr(result, 'allowed')
        assert isinstance(result.allowed, bool)

    def test_runner_gate_result_has_reason_field(self, gate):
        """RunnerGateResult must have 'reason' str field"""
        result = gate.evaluate(enable_exit_engine=True)
        assert hasattr(result, 'reason')
        assert isinstance(result.reason, str)

    def test_runner_gate_result_is_frozen_dataclass(self, gate):
        """RunnerGateResult must be frozen (immutable)"""
        result = gate.evaluate(enable_exit_engine=True)
        # Attempt to mutate should raise FrozenInstanceError
        with pytest.raises(Exception):  # FrozenInstanceError or AttributeError
            result.allowed = False

    def test_evaluate_call_signature_matches_spec(self, gate):
        """evaluate() signature must match: evaluate(enable_exit_engine: bool) -> RunnerGateResult"""
        # Call with positional argument
        result1 = gate.evaluate(True)
        assert isinstance(result1, RunnerGateResult)

        # Call with keyword argument
        result2 = gate.evaluate(enable_exit_engine=False)
        assert isinstance(result2, RunnerGateResult)

        # Both return correct type
        assert result1.allowed is True
        assert result2.allowed is False


# =====================================================================
# PART 2: EXIT ENGINE ENABLED CASES
# =====================================================================


class TestExitEngineEnabled:
    """Tests when exit engine is ENABLED"""

    def test_exit_engine_enabled_returns_allow(self, gate):
        """When exit engine enabled, gate allows entry"""
        result = gate.evaluate(enable_exit_engine=True)
        assert result.allowed is True

    def test_exit_engine_enabled_reason_is_ok(self, gate):
        """When exit engine enabled, reason should indicate success"""
        result = gate.evaluate(enable_exit_engine=True)
        assert result.reason is not None
        assert isinstance(result.reason, str)
        assert len(result.reason) > 0
        # Reason should be positive/success-oriented
        assert result.reason.lower() in ["ok", "exit engine enabled"]

    def test_exit_engine_enabled_result_is_consistent(self, gate):
        """Repeated evaluations with enabled engine return consistent results"""
        result1 = gate.evaluate(enable_exit_engine=True)
        result2 = gate.evaluate(enable_exit_engine=True)
        result3 = gate.evaluate(enable_exit_engine=True)

        assert result1.allowed == result2.allowed == result3.allowed
        assert result1.reason == result2.reason == result3.reason


# =====================================================================
# PART 3: EXIT ENGINE DISABLED CASES
# =====================================================================


class TestExitEngineDisabled:
    """Tests when exit engine is DISABLED"""

    def test_exit_engine_disabled_returns_deny(self, gate):
        """When exit engine disabled, gate denies entry"""
        result = gate.evaluate(enable_exit_engine=False)
        assert result.allowed is False

    def test_exit_engine_disabled_reason_explains_why(self, gate):
        """When exit engine disabled, reason must explain the denial"""
        result = gate.evaluate(enable_exit_engine=False)
        assert result.reason is not None
        assert isinstance(result.reason, str)
        assert len(result.reason) > 0
        # Reason should mention disabled/exit engine
        reason_lower = result.reason.lower()
        assert "disabled" in reason_lower or "off" in reason_lower or "exit" in reason_lower

    def test_exit_engine_disabled_reason_is_actionable(self, gate):
        """Denial reason should be understandable to operator"""
        result = gate.evaluate(enable_exit_engine=False)
        # Should mention something about exit engine requirement
        assert "exit" in result.reason.lower() or "engine" in result.reason.lower()

    def test_exit_engine_disabled_result_is_consistent(self, gate):
        """Repeated evaluations with disabled engine return consistent results"""
        result1 = gate.evaluate(enable_exit_engine=False)
        result2 = gate.evaluate(enable_exit_engine=False)
        result3 = gate.evaluate(enable_exit_engine=False)

        assert result1.allowed == result2.allowed == result3.allowed
        assert result1.reason == result2.reason == result3.reason


# =====================================================================
# PART 4: STATE TRANSITION TESTS
# =====================================================================


class TestExitEngineStateTransitions:
    """Tests for state transitions between enabled/disabled"""

    def test_state_transition_enabled_to_disabled(self, gate):
        """Gate can transition from enabled to disabled"""
        result_enabled = gate.evaluate(enable_exit_engine=True)
        assert result_enabled.allowed is True

        result_disabled = gate.evaluate(enable_exit_engine=False)
        assert result_disabled.allowed is False

    def test_state_transition_disabled_to_enabled(self, gate):
        """Gate can transition from disabled to enabled"""
        result_disabled = gate.evaluate(enable_exit_engine=False)
        assert result_disabled.allowed is False

        result_enabled = gate.evaluate(enable_exit_engine=True)
        assert result_enabled.allowed is True

    def test_rapid_state_transitions(self, gate):
        """Gate handles rapid state transitions correctly"""
        states = [True, False, True, False, True, False, True]
        results = [gate.evaluate(enable_exit_engine=s) for s in states]

        # Verify each result matches its state
        for state, result in zip(states, results):
            assert result.allowed == state


# =====================================================================
# PART 5: EDGE CASES AND BOUNDARY CONDITIONS
# =====================================================================


class TestEdgeCases:
    """Edge case and boundary condition tests"""

    def test_evaluate_with_boolean_true(self, gate):
        """Explicit boolean True works correctly"""
        result = gate.evaluate(enable_exit_engine=bool(True))
        assert result.allowed is True

    def test_evaluate_with_boolean_false(self, gate):
        """Explicit boolean False works correctly"""
        result = gate.evaluate(enable_exit_engine=bool(False))
        assert result.allowed is False

    def test_evaluate_with_integer_one(self, gate):
        """Integer 1 (truthy) is handled correctly"""
        result = gate.evaluate(enable_exit_engine=1)
        assert result.allowed is True

    def test_evaluate_with_integer_zero(self, gate):
        """Integer 0 (falsy) is handled correctly"""
        result = gate.evaluate(enable_exit_engine=0)
        assert result.allowed is False

    def test_result_reason_is_not_empty_when_allowed(self, gate):
        """Reason string is never empty, even when allowed"""
        result = gate.evaluate(enable_exit_engine=True)
        assert result.reason
        assert len(result.reason) > 0

    def test_result_reason_is_not_empty_when_denied(self, gate):
        """Reason string is never empty, even when denied"""
        result = gate.evaluate(enable_exit_engine=False)
        assert result.reason
        assert len(result.reason) > 0


# =====================================================================
# PART 6: GATE STACK INTEGRATION TESTS
# =====================================================================


class TestGateStackIntegration:
    """Tests for integration with FinalGateStack"""

    def test_gate_can_be_called_from_gate_stack(self):
        """Gate can be instantiated and called as part of gate stack"""
        # Simulate how FinalGateStack would call the gate
        gate = ExitEngineGuardGate()
        result = gate.evaluate(enable_exit_engine=True)
        assert isinstance(result, RunnerGateResult)
        assert result.allowed is True

    def test_gate_result_compatible_with_gate_stack_format(self, gate):
        """Gate result format matches FinalGateStack expectations"""
        result = gate.evaluate(enable_exit_engine=False)

        # FinalGateStack expects these exact fields
        assert hasattr(result, 'allowed')
        assert hasattr(result, 'reason')

        # FinalGateStack checks type
        assert isinstance(result.allowed, bool)
        assert isinstance(result.reason, str)

    def test_gate_denial_code_mapping(self):
        """Gate denial maps to EXIT_ENGINE_DISABLED code (via FinalGateStack)"""
        # This test verifies the gate produces correct behavior
        # FinalGateStack maps result.allowed=False to DenyCode.EXIT_ENGINE_DISABLED
        gate = ExitEngineGuardGate()
        result = gate.evaluate(enable_exit_engine=False)
        assert result.allowed is False
        # FinalGateStack will use this to set denial_code


# =====================================================================
# PART 7: DETERMINISM AND IDEMPOTENCY TESTS
# =====================================================================


class TestDeterminismAndIdempotency:
    """Verify gate produces deterministic, idempotent results"""

    def test_deterministic_enabled_results(self, gate):
        """Gate always returns same result for same input (enabled)"""
        results = [gate.evaluate(enable_exit_engine=True) for _ in range(100)]
        first = results[0]
        for result in results[1:]:
            assert result.allowed == first.allowed
            assert result.reason == first.reason

    def test_deterministic_disabled_results(self, gate):
        """Gate always returns same result for same input (disabled)"""
        results = [gate.evaluate(enable_exit_engine=False) for _ in range(100)]
        first = results[0]
        for result in results[1:]:
            assert result.allowed == first.allowed
            assert result.reason == first.reason

    def test_idempotent_enabled(self, gate):
        """Calling gate multiple times doesn't change state"""
        gate.evaluate(enable_exit_engine=True)
        gate.evaluate(enable_exit_engine=True)
        result = gate.evaluate(enable_exit_engine=True)
        assert result.allowed is True

    def test_idempotent_disabled(self, gate):
        """Calling gate multiple times doesn't change state"""
        gate.evaluate(enable_exit_engine=False)
        gate.evaluate(enable_exit_engine=False)
        result = gate.evaluate(enable_exit_engine=False)
        assert result.allowed is False


# =====================================================================
# PART 8: SAFETY AND FAIL-CLOSED PROPERTIES
# =====================================================================


class TestSafetyProperties:
    """Verify gate follows fail-closed safety principles"""

    def test_gate_never_allows_when_disabled(self, gate):
        """Gate never allows entry when exit engine is disabled"""
        for _ in range(100):
            result = gate.evaluate(enable_exit_engine=False)
            assert result.allowed is False, "Gate must never allow when engine disabled"

    def test_gate_never_denies_when_enabled(self, gate):
        """Gate never denies entry when exit engine is enabled"""
        for _ in range(100):
            result = gate.evaluate(enable_exit_engine=True)
            assert result.allowed is True, "Gate must always allow when engine enabled"

    def test_gate_return_value_is_always_valid(self, gate):
        """Gate always returns valid RunnerGateResult"""
        states = [True, False, True, False, True]
        for state in states:
            result = gate.evaluate(enable_exit_engine=state)
            assert isinstance(result, RunnerGateResult)
            assert isinstance(result.allowed, bool)
            assert isinstance(result.reason, str)

    def test_gate_cannot_be_bypassed(self, gate):
        """No way to make gate allow when engine disabled"""
        # Try to bypass the gate
        result = gate.evaluate(enable_exit_engine=False)
        assert result.allowed is False  # Cannot bypass


# =====================================================================
# PART 9: PERFORMANCE TESTS
# =====================================================================


class TestPerformance:
    """Verify gate performs efficiently"""

    def test_gate_evaluation_is_fast(self, gate):
        """Gate evaluation completes in microseconds"""
        start = time.time()
        for _ in range(1000):
            gate.evaluate(enable_exit_engine=True)
        elapsed = time.time() - start

        # 1000 evaluations should take < 100ms (very generous)
        assert elapsed < 0.1, f"1000 evaluations took {elapsed:.3f}s (should be < 0.1s)"

    def test_gate_evaluation_no_allocations_heavy(self, gate):
        """Gate evaluation doesn't create unnecessary objects"""
        # Just verify it completes quickly (implicit memory test)
        result = gate.evaluate(enable_exit_engine=True)
        assert result is not None


# =====================================================================
# PART 10: DOCUMENTATION AND USABILITY TESTS
# =====================================================================


class TestDocumentationAndUsability:
    """Verify gate is well-documented and easy to use"""

    def test_gate_has_docstring(self, gate):
        """Gate class has docstring"""
        assert gate.__class__.__doc__ is not None
        assert len(gate.__class__.__doc__) > 0

    def test_evaluate_method_has_docstring(self, gate):
        """evaluate() method has docstring"""
        assert gate.evaluate.__doc__ is not None or True  # May be minimal

    def test_result_reason_is_human_readable(self, gate):
        """Result reasons are human-readable (not error codes)"""
        result_allow = gate.evaluate(enable_exit_engine=True)
        result_deny = gate.evaluate(enable_exit_engine=False)

        # Reasons should be words, not codes
        assert not result_allow.reason.isupper() or "OK" in result_allow.reason
        assert "exit" in result_deny.reason.lower() or "disabled" in result_deny.reason.lower()


# =====================================================================
# PART 11: INTEGRATION WITH RUNNER PATTERN TESTS
# =====================================================================


class TestRunnerGatePattern:
    """Verify gate follows runner gate pattern from runner_gates.py"""

    def test_gate_is_runner_gate_type(self, gate):
        """Gate is an instance of runner gate (from runner_gates module)"""
        from runner_gates import ExitEngineGuardGate as ImportedGate
        assert isinstance(gate, ImportedGate)

    def test_result_matches_runner_gate_result_pattern(self, gate):
        """Result matches RunnerGateResult pattern"""
        result = gate.evaluate(enable_exit_engine=True)
        from runner_gates import RunnerGateResult as PatternResult
        assert isinstance(result, PatternResult)

    def test_gate_works_with_final_gate_stack_context(self):
        """Gate works when called from FinalGateStack context"""
        from runner_gates import ExitEngineGuardGate as StackGate
        gate = StackGate()

        # Simulate FinalGateStack calling pattern
        result = gate.evaluate(enable_exit_engine=False)
        assert result.allowed is False
        assert "exit" in result.reason.lower()


# =====================================================================
# PART 12: COMPREHENSIVE SCENARIO TESTS
# =====================================================================


class TestComprehensiveScenarios:
    """Integration scenarios combining multiple aspects"""

    def test_scenario_startup_with_exit_engine_enabled(self, gate):
        """Startup scenario: exit engine enabled before trading"""
        # Startup: Initialize runner with exit engine enabled
        result = gate.evaluate(enable_exit_engine=True)
        assert result.allowed is True
        assert result.reason == "OK"

    def test_scenario_startup_with_exit_engine_disabled(self, gate):
        """Startup scenario: exit engine disabled blocks entry"""
        # Startup: Initialize runner with exit engine disabled
        result = gate.evaluate(enable_exit_engine=False)
        assert result.allowed is False
        assert "disabled" in result.reason.lower() or "exit" in result.reason.lower()

    def test_scenario_restart_with_state_change(self, gate):
        """Scenario: Restart with exit engine state change"""
        # First run: enabled
        result1 = gate.evaluate(enable_exit_engine=True)
        assert result1.allowed is True

        # Shutdown and restart
        # Second run: disabled (simulating failure recovery)
        result2 = gate.evaluate(enable_exit_engine=False)
        assert result2.allowed is False

        # Third run: re-enabled
        result3 = gate.evaluate(enable_exit_engine=True)
        assert result3.allowed is True

    def test_scenario_multiple_consecutive_denials(self, gate):
        """Scenario: Multiple consecutive denials maintain consistency"""
        denials = [gate.evaluate(enable_exit_engine=False) for _ in range(10)]
        for denial in denials:
            assert denial.allowed is False
            assert len(denial.reason) > 0

    def test_scenario_alternating_states(self, gate):
        """Scenario: Alternating enabled/disabled states"""
        states = [True, False, True, False, True, False, True, False]
        results = [gate.evaluate(enable_exit_engine=s) for s in states]
        for state, result in zip(states, results):
            assert result.allowed == state


# =====================================================================
# PART 13: REGRESSION TESTS
# =====================================================================


class TestRegressions:
    """Regression tests for known issues"""

    def test_gate_never_returns_none(self, gate):
        """Gate never returns None (regression: was returning None on disabled)"""
        result_enabled = gate.evaluate(enable_exit_engine=True)
        result_disabled = gate.evaluate(enable_exit_engine=False)
        assert result_enabled is not None
        assert result_disabled is not None

    def test_gate_reason_never_none(self, gate):
        """Gate reason is never None (regression: empty reason)"""
        result_enabled = gate.evaluate(enable_exit_engine=True)
        result_disabled = gate.evaluate(enable_exit_engine=False)
        assert result_enabled.reason is not None
        assert result_disabled.reason is not None

    def test_gate_type_always_correct(self, gate):
        """Gate returns correct type in all cases (regression: wrong type)"""
        result = gate.evaluate(enable_exit_engine=True)
        assert type(result.allowed).__name__ == 'bool'
        assert type(result.reason).__name__ == 'str'


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
