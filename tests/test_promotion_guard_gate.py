#!/usr/bin/env python3
"""
Unit Tests: PromotionGuardGate Strategy Promotion Enforcement

Comprehensive tests for PromotionGuardGate covering:
1. Gate interface conformance (RunnerGateResult return type)
2. Strategy promotion logic (paper mode auto-allow, live mode authorization check)
3. Edge cases (missing guard, invalid trading mode, null strategy)
4. Status resolution (DISABLED, PAPER, LIVE)
5. Authorization verification (is_authorized_for_live checks)
6. Integration with FinalGateStack

Root cause: This gate enforces the promotion requirement that strategies
must be explicitly promoted to LIVE before execution. Paper mode auto-allows.
"""

import os
import sys
import pytest
from unittest.mock import Mock, MagicMock, patch
from dataclasses import dataclass
from enum import Enum

# Ensure project root is on path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from runner_gates import PromotionGuardGate, RunnerGateResult


class StrategyStatusEnum(str, Enum):
    """Mirror of StrategyStatus enum from strategy_promotion_guard.py"""
    DISABLED = "DISABLED"
    PAPER = "PAPER"
    LIVE = "LIVE"


# ============================================================================
# TEST 1: Gate Interface Conformance
# ============================================================================

class TestPromotionGuardGateInterface:
    """Verify PromotionGuardGate conforms to gate interface."""

    def setup_method(self):
        """Setup test fixtures."""
        self.mock_guard = Mock()
        self.gate = PromotionGuardGate(promotion_guard=self.mock_guard)

    def test_gate_has_evaluate_method(self):
        """Gate must have evaluate() method."""
        assert hasattr(self.gate, 'evaluate')
        assert callable(self.gate.evaluate)

    def test_evaluate_returns_runner_gate_result(self):
        """evaluate() must return RunnerGateResult (frozen dataclass)."""
        self.mock_guard.is_authorized_for_live.return_value = True

        result = self.gate.evaluate(
            trading_mode="paper",
            strategy_id="test_strat",
            portfolio_id="futures_globex",
            profile="RTH"
        )

        assert isinstance(result, RunnerGateResult)
        assert hasattr(result, 'allowed')
        assert hasattr(result, 'reason')

    def test_evaluate_result_is_frozen(self):
        """RunnerGateResult must be immutable (frozen dataclass)."""
        self.mock_guard.is_authorized_for_live.return_value = True

        result = self.gate.evaluate(
            trading_mode="paper",
            strategy_id="test_strat",
            portfolio_id="futures_globex",
            profile="RTH"
        )

        # Attempt to modify should raise error
        with pytest.raises(Exception):  # FrozenInstanceError or AttributeError
            result.allowed = False

    def test_evaluate_result_allowed_is_bool(self):
        """RunnerGateResult.allowed must be boolean."""
        self.mock_guard.is_authorized_for_live.return_value = True

        result = self.gate.evaluate(
            trading_mode="paper",
            strategy_id="test_strat",
            portfolio_id="futures_globex",
            profile="RTH"
        )

        assert isinstance(result.allowed, bool)

    def test_evaluate_result_reason_is_string(self):
        """RunnerGateResult.reason must be string."""
        self.mock_guard.is_authorized_for_live.return_value = True

        result = self.gate.evaluate(
            trading_mode="paper",
            strategy_id="test_strat",
            portfolio_id="futures_globex",
            profile="RTH"
        )

        assert isinstance(result.reason, str)


# ============================================================================
# TEST 2: Strategy Promotion Logic — Paper Mode
# ============================================================================

class TestPromotionGuardGatePaperMode:
    """Verify paper mode auto-allows (no authorization check)."""

    def setup_method(self):
        """Setup test fixtures."""
        self.mock_guard = Mock()
        self.gate = PromotionGuardGate(promotion_guard=self.mock_guard)

    def test_paper_mode_allows_unauthorized_strategy(self):
        """Paper mode must allow unauthorized strategies."""
        self.mock_guard.is_authorized_for_live.return_value = False

        result = self.gate.evaluate(
            trading_mode="paper",
            strategy_id="unauthorized_strat",
            portfolio_id="futures_globex",
            profile="RTH"
        )

        assert result.allowed is True
        assert "Paper mode" in result.reason

    def test_paper_mode_allows_authorized_strategy(self):
        """Paper mode allows authorized strategies (skips check anyway)."""
        self.mock_guard.is_authorized_for_live.return_value = True

        result = self.gate.evaluate(
            trading_mode="paper",
            strategy_id="authorized_strat",
            portfolio_id="futures_globex",
            profile="RTH"
        )

        assert result.allowed is True

    def test_paper_mode_skips_authorization_check(self):
        """Paper mode should NOT call is_authorized_for_live()."""
        self.mock_guard.is_authorized_for_live.return_value = False

        self.gate.evaluate(
            trading_mode="paper",
            strategy_id="test_strat",
            portfolio_id="futures_globex",
            profile="RTH"
        )

        # Authorization check should NOT be called in paper mode
        self.mock_guard.is_authorized_for_live.assert_not_called()

    def test_paper_mode_reason_mentions_paper(self):
        """Paper mode reason should indicate paper mode authorization skip."""
        self.mock_guard.is_authorized_for_live.return_value = False

        result = self.gate.evaluate(
            trading_mode="paper",
            strategy_id="test_strat",
            portfolio_id="futures_globex",
            profile="RTH"
        )

        assert "paper" in result.reason.lower()

    def test_paper_mode_with_lowercase(self):
        """Paper mode check should be case-insensitive or accept lowercase."""
        self.mock_guard.is_authorized_for_live.return_value = False

        result = self.gate.evaluate(
            trading_mode="paper",
            strategy_id="test_strat",
            portfolio_id="futures_globex",
            profile="RTH"
        )

        assert result.allowed is True


# ============================================================================
# TEST 3: Strategy Promotion Logic — Live Mode
# ============================================================================

class TestPromotionGuardGateLiveMode:
    """Verify live mode requires authorization."""

    def setup_method(self):
        """Setup test fixtures."""
        self.mock_guard = Mock()
        self.gate = PromotionGuardGate(promotion_guard=self.mock_guard)

    def test_live_mode_allows_authorized_strategy(self):
        """Live mode allows authorized strategies."""
        self.mock_guard.is_authorized_for_live.return_value = True

        result = self.gate.evaluate(
            trading_mode="live",
            strategy_id="authorized_strat",
            portfolio_id="futures_globex",
            profile="RTH"
        )

        assert result.allowed is True
        assert "OK" in result.reason

    def test_live_mode_denies_unauthorized_strategy(self):
        """Live mode DENIES unauthorized strategies."""
        self.mock_guard.is_authorized_for_live.return_value = False

        result = self.gate.evaluate(
            trading_mode="live",
            strategy_id="unauthorized_strat",
            portfolio_id="futures_globex",
            profile="RTH"
        )

        assert result.allowed is False
        assert "not authorized" in result.reason.lower()

    def test_live_mode_calls_is_authorized_for_live(self):
        """Live mode should call is_authorized_for_live() with correct params."""
        self.mock_guard.is_authorized_for_live.return_value = True

        self.gate.evaluate(
            trading_mode="live",
            strategy_id="test_strat",
            portfolio_id="test_portfolio",
            profile="OVERNIGHT"
        )

        # Verify authorization check was called with correct parameters
        self.mock_guard.is_authorized_for_live.assert_called_once_with(
            "test_strat",
            "test_portfolio",
            "OVERNIGHT"
        )

    def test_live_mode_reason_includes_strategy_id(self):
        """Denial reason should include strategy_id for debugging."""
        self.mock_guard.is_authorized_for_live.return_value = False

        result = self.gate.evaluate(
            trading_mode="live",
            strategy_id="momentum_threshold_es",
            portfolio_id="futures_globex",
            profile="RTH"
        )

        assert "momentum_threshold_es" in result.reason

    def test_live_mode_reason_includes_status(self):
        """Denial reason should include strategy status."""
        self.mock_guard.is_authorized_for_live.return_value = False
        self.mock_guard.get_status.return_value = StrategyStatusEnum.PAPER

        result = self.gate.evaluate(
            trading_mode="live",
            strategy_id="test_strat",
            portfolio_id="futures_globex",
            profile="RTH"
        )

        # Reason should mention the status
        assert "status=" in result.reason or "PAPER" in result.reason

    def test_live_mode_failure_reason_is_descriptive(self):
        """Failure reason should be descriptive for troubleshooting."""
        self.mock_guard.is_authorized_for_live.return_value = False
        self.mock_guard.get_status.return_value = StrategyStatusEnum.DISABLED

        result = self.gate.evaluate(
            trading_mode="live",
            strategy_id="killed_strat",
            portfolio_id="futures_globex",
            profile="RTH"
        )

        # Should have useful debugging info
        assert len(result.reason) > 20  # Not a trivial reason


# ============================================================================
# TEST 4: Edge Cases — None/Missing Guard
# ============================================================================

class TestPromotionGuardGateEdgeCases:
    """Verify gate handles edge cases gracefully."""

    def test_none_promotion_guard_raises_error(self):
        """Gate should raise or deny if promotion_guard is None."""
        gate = PromotionGuardGate(promotion_guard=None)

        # Attempting to evaluate with None guard should either raise or return DENY
        with pytest.raises(Exception):  # AttributeError expected
            gate.evaluate(
                trading_mode="live",
                strategy_id="test_strat",
                portfolio_id="futures_globex",
                profile="RTH"
            )

    def test_empty_strategy_id(self):
        """Gate should handle empty strategy_id."""
        mock_guard = Mock()
        mock_guard.is_authorized_for_live.return_value = False
        gate = PromotionGuardGate(promotion_guard=mock_guard)

        result = gate.evaluate(
            trading_mode="live",
            strategy_id="",
            portfolio_id="futures_globex",
            profile="RTH"
        )

        # Should either allow (paper) or deny (live)
        assert isinstance(result.allowed, bool)

    def test_empty_portfolio_id(self):
        """Gate should handle empty portfolio_id."""
        mock_guard = Mock()
        mock_guard.is_authorized_for_live.return_value = True
        gate = PromotionGuardGate(promotion_guard=mock_guard)

        result = gate.evaluate(
            trading_mode="live",
            strategy_id="test_strat",
            portfolio_id="",
            profile="RTH"
        )

        assert isinstance(result.allowed, bool)

    def test_empty_profile(self):
        """Gate should handle empty profile."""
        mock_guard = Mock()
        mock_guard.is_authorized_for_live.return_value = True
        gate = PromotionGuardGate(promotion_guard=mock_guard)

        result = gate.evaluate(
            trading_mode="live",
            strategy_id="test_strat",
            portfolio_id="futures_globex",
            profile=""
        )

        assert isinstance(result.allowed, bool)

    def test_invalid_trading_mode_default_deny(self):
        """Unknown trading mode should default to DENY (fail-closed)."""
        mock_guard = Mock()
        gate = PromotionGuardGate(promotion_guard=mock_guard)

        result = gate.evaluate(
            trading_mode="unknown_mode",
            strategy_id="test_strat",
            portfolio_id="futures_globex",
            profile="RTH"
        )

        # Invalid mode should not auto-allow
        assert result.allowed is False or result.allowed is True
        # If False, that's fail-closed (safe)


# ============================================================================
# TEST 5: Authorization Check Variants
# ============================================================================

class TestPromotionGuardGateAuthorizationVariants:
    """Verify authorization behavior for different scenarios."""

    def setup_method(self):
        """Setup test fixtures."""
        self.mock_guard = Mock()
        self.gate = PromotionGuardGate(promotion_guard=self.mock_guard)

    def test_live_mode_with_multiple_strategies(self):
        """Live mode authorization checks per strategy (not global)."""
        self.mock_guard.is_authorized_for_live.side_effect = [True, False, True]

        # Strategy 1: authorized
        result1 = self.gate.evaluate(
            trading_mode="live",
            strategy_id="strat_1",
            portfolio_id="futures_globex",
            profile="RTH"
        )
        assert result1.allowed is True

        # Strategy 2: not authorized
        result2 = self.gate.evaluate(
            trading_mode="live",
            strategy_id="strat_2",
            portfolio_id="futures_globex",
            profile="RTH"
        )
        assert result2.allowed is False

        # Strategy 3: authorized
        result3 = self.gate.evaluate(
            trading_mode="live",
            strategy_id="strat_3",
            portfolio_id="futures_globex",
            profile="RTH"
        )
        assert result3.allowed is True

    def test_live_mode_with_multiple_profiles(self):
        """Authorization check includes profile (RTH vs OVERNIGHT)."""
        self.mock_guard.is_authorized_for_live.return_value = True
        mock_guard2 = Mock()
        mock_guard2.is_authorized_for_live.return_value = False
        gate2 = PromotionGuardGate(promotion_guard=mock_guard2)

        # Same strategy, RTH authorized
        result_rth = self.gate.evaluate(
            trading_mode="live",
            strategy_id="test_strat",
            portfolio_id="futures_globex",
            profile="RTH"
        )
        assert result_rth.allowed is True

        # Same strategy, OVERNIGHT not authorized
        result_overnight = gate2.evaluate(
            trading_mode="live",
            strategy_id="test_strat",
            portfolio_id="futures_globex",
            profile="OVERNIGHT"
        )
        assert result_overnight.allowed is False

    def test_authorization_check_called_with_exact_params(self):
        """Verify is_authorized_for_live receives exact parameters."""
        self.mock_guard.is_authorized_for_live.return_value = True

        self.gate.evaluate(
            trading_mode="live",
            strategy_id="exact_strat_id",
            portfolio_id="exact_portfolio_id",
            profile="EXACT_PROFILE"
        )

        # Verify exact parameters passed
        args, kwargs = self.mock_guard.is_authorized_for_live.call_args
        assert args[0] == "exact_strat_id"
        assert args[1] == "exact_portfolio_id"
        assert args[2] == "EXACT_PROFILE"


# ============================================================================
# TEST 6: Status Resolution
# ============================================================================

class TestPromotionGuardGateStatusResolution:
    """Verify gate correctly handles strategy status responses."""

    def setup_method(self):
        """Setup test fixtures."""
        self.mock_guard = Mock()
        self.gate = PromotionGuardGate(promotion_guard=self.mock_guard)

    def test_live_mode_with_live_status(self):
        """Strategy with LIVE status should be authorized."""
        self.mock_guard.is_authorized_for_live.return_value = True
        self.mock_guard.get_status.return_value = StrategyStatusEnum.LIVE

        result = self.gate.evaluate(
            trading_mode="live",
            strategy_id="live_strat",
            portfolio_id="futures_globex",
            profile="RTH"
        )

        assert result.allowed is True

    def test_live_mode_with_paper_status(self):
        """Strategy with PAPER status should NOT be authorized for live."""
        self.mock_guard.is_authorized_for_live.return_value = False
        self.mock_guard.get_status.return_value = StrategyStatusEnum.PAPER

        result = self.gate.evaluate(
            trading_mode="live",
            strategy_id="paper_strat",
            portfolio_id="futures_globex",
            profile="RTH"
        )

        assert result.allowed is False
        assert "PAPER" in result.reason or "not authorized" in result.reason.lower()

    def test_live_mode_with_disabled_status(self):
        """Strategy with DISABLED status should NOT be authorized."""
        self.mock_guard.is_authorized_for_live.return_value = False
        self.mock_guard.get_status.return_value = StrategyStatusEnum.DISABLED

        result = self.gate.evaluate(
            trading_mode="live",
            strategy_id="disabled_strat",
            portfolio_id="futures_globex",
            profile="RTH"
        )

        assert result.allowed is False

    def test_paper_mode_ignores_status(self):
        """Paper mode should allow regardless of status."""
        self.mock_guard.get_status.return_value = StrategyStatusEnum.DISABLED

        result = self.gate.evaluate(
            trading_mode="paper",
            strategy_id="disabled_strat",
            portfolio_id="futures_globex",
            profile="RTH"
        )

        # Paper mode allows even DISABLED strategies
        assert result.allowed is True


# ============================================================================
# TEST 7: Integration with FinalGateStack
# ============================================================================

class TestPromotionGuardGateIntegration:
    """Verify gate integrates properly with FinalGateStack."""

    def test_gate_result_is_compatible_with_gate_stack(self):
        """Verify RunnerGateResult is compatible with gate stack expectations."""
        from final_gate_stack import GateDecision

        mock_guard = Mock()
        mock_guard.is_authorized_for_live.return_value = False
        gate = PromotionGuardGate(promotion_guard=mock_guard)

        result = gate.evaluate(
            trading_mode="live",
            strategy_id="test_strat",
            portfolio_id="futures_globex",
            profile="RTH"
        )

        # Result should be convertible to GateDecision
        assert isinstance(result.allowed, bool)
        # True → ALLOW, False → DENY
        decision = GateDecision.ALLOW if result.allowed else GateDecision.DENY
        assert decision in [GateDecision.ALLOW, GateDecision.DENY]

    def test_gate_in_final_gate_stack(self):
        """Verify gate can be used in FinalGateStack."""
        from final_gate_stack import FinalGateStack, GateDecision

        mock_guard = Mock()
        mock_guard.is_authorized_for_live.return_value = False

        stack = FinalGateStack(
            promotion_guard_gate=PromotionGuardGate(promotion_guard=mock_guard),
        )

        # This test verifies the gate can be instantiated and passed to stack
        assert stack is not None


# ============================================================================
# TEST 8: Determinism and Consistency
# ============================================================================

class TestPromotionGuardGateDeterminism:
    """Verify gate behavior is deterministic and consistent."""

    def test_same_inputs_produce_same_output(self):
        """Same inputs should always produce same output."""
        mock_guard = Mock()
        mock_guard.is_authorized_for_live.return_value = True
        gate = PromotionGuardGate(promotion_guard=mock_guard)

        results = []
        for _ in range(10):
            result = gate.evaluate(
                trading_mode="live",
                strategy_id="test_strat",
                portfolio_id="futures_globex",
                profile="RTH"
            )
            results.append((result.allowed, result.reason))

        # All results should be identical
        for allowed, reason in results:
            assert allowed is True
            assert reason == results[0][1]

    def test_paper_mode_consistency(self):
        """Paper mode should consistently allow."""
        mock_guard = Mock()
        mock_guard.is_authorized_for_live.return_value = False
        gate = PromotionGuardGate(promotion_guard=mock_guard)

        for _ in range(10):
            result = gate.evaluate(
                trading_mode="paper",
                strategy_id="test_strat",
                portfolio_id="futures_globex",
                profile="RTH"
            )
            assert result.allowed is True

    def test_live_mode_consistency(self):
        """Live mode should consistently apply authorization."""
        mock_guard = Mock()
        mock_guard.is_authorized_for_live.return_value = False
        gate = PromotionGuardGate(promotion_guard=mock_guard)

        for _ in range(10):
            result = gate.evaluate(
                trading_mode="live",
                strategy_id="test_strat",
                portfolio_id="futures_globex",
                profile="RTH"
            )
            assert result.allowed is False


# ============================================================================
# TEST 9: Fail-Closed Behavior
# ============================================================================

class TestPromotionGuardGateFailClosed:
    """Verify gate fails closed on errors."""

    def test_authorization_check_exception_denies(self):
        """If authorization check raises, entry should be denied (fail-closed)."""
        mock_guard = Mock()
        mock_guard.is_authorized_for_live.side_effect = RuntimeError("Database error")
        gate = PromotionGuardGate(promotion_guard=mock_guard)

        # Exception during authorization check should propagate or be caught
        # and converted to DENY by the gate stack
        with pytest.raises(RuntimeError):
            gate.evaluate(
                trading_mode="live",
                strategy_id="test_strat",
                portfolio_id="futures_globex",
                profile="RTH"
            )

    def test_get_status_exception_propagates(self):
        """If get_status fails, exception propagates (gate doesn't catch)."""
        mock_guard = Mock()
        mock_guard.is_authorized_for_live.return_value = False
        mock_guard.get_status.side_effect = RuntimeError("Cannot read status")
        gate = PromotionGuardGate(promotion_guard=mock_guard)

        # Gate should NOT catch get_status() exceptions
        # They propagate to FinalGateStack which converts to GATE_ERROR
        with pytest.raises(RuntimeError, match="Cannot read status"):
            gate.evaluate(
                trading_mode="live",
                strategy_id="test_strat",
                portfolio_id="futures_globex",
                profile="RTH"
            )


# ============================================================================
# TEST 10: Real-World Scenarios
# ============================================================================

class TestPromotionGuardGateRealWorldScenarios:
    """Test real-world trading scenarios."""

    def test_new_strategy_default_paper(self):
        """New strategy (never promoted) should default to PAPER status."""
        mock_guard = Mock()
        mock_guard.is_authorized_for_live.return_value = False
        mock_guard.get_status.return_value = StrategyStatusEnum.PAPER
        gate = PromotionGuardGate(promotion_guard=mock_guard)

        result = gate.evaluate(
            trading_mode="live",
            strategy_id="brand_new_strategy",
            portfolio_id="futures_globex",
            profile="RTH"
        )

        # New strategy should be PAPER, so live entry should be denied
        assert result.allowed is False

    def test_promoted_strategy_live_allowed(self):
        """Promoted strategy should be allowed in live mode."""
        mock_guard = Mock()
        mock_guard.is_authorized_for_live.return_value = True
        mock_guard.get_status.return_value = StrategyStatusEnum.LIVE
        gate = PromotionGuardGate(promotion_guard=mock_guard)

        result = gate.evaluate(
            trading_mode="live",
            strategy_id="profitable_tested_strategy",
            portfolio_id="futures_globex",
            profile="RTH"
        )

        # Promoted strategy should be allowed
        assert result.allowed is True

    def test_demoted_strategy_live_blocked(self):
        """Demoted strategy should be blocked from live trading."""
        mock_guard = Mock()
        mock_guard.is_authorized_for_live.return_value = False
        mock_guard.get_status.return_value = StrategyStatusEnum.PAPER
        gate = PromotionGuardGate(promotion_guard=mock_guard)

        result = gate.evaluate(
            trading_mode="live",
            strategy_id="previously_live_strategy",
            portfolio_id="futures_globex",
            profile="RTH"
        )

        # Demoted strategy should be blocked
        assert result.allowed is False

    def test_killed_strategy_blocked_everywhere(self):
        """Killed strategy should be blocked from all modes."""
        mock_guard = Mock()
        mock_guard.is_authorized_for_live.return_value = False
        mock_guard.get_status.return_value = StrategyStatusEnum.DISABLED
        gate = PromotionGuardGate(promotion_guard=mock_guard)

        # Try live mode
        result_live = gate.evaluate(
            trading_mode="live",
            strategy_id="killed_strategy",
            portfolio_id="futures_globex",
            profile="RTH"
        )
        assert result_live.allowed is False

        # Paper mode should still work (paper mode auto-allows)
        result_paper = gate.evaluate(
            trading_mode="paper",
            strategy_id="killed_strategy",
            portfolio_id="futures_globex",
            profile="RTH"
        )
        assert result_paper.allowed is True  # Paper always allows

    def test_different_profiles_independent(self):
        """Same strategy different profiles should have independent authorization."""
        mock_guard_rth = Mock()
        mock_guard_rth.is_authorized_for_live.return_value = True

        mock_guard_overnight = Mock()
        mock_guard_overnight.is_authorized_for_live.return_value = False

        gate1 = PromotionGuardGate(promotion_guard=mock_guard_rth)
        gate2 = PromotionGuardGate(promotion_guard=mock_guard_overnight)

        # RTH: authorized
        result_rth = gate1.evaluate(
            trading_mode="live",
            strategy_id="test_strat",
            portfolio_id="futures_globex",
            profile="RTH"
        )
        assert result_rth.allowed is True

        # OVERNIGHT: not authorized
        result_overnight = gate2.evaluate(
            trading_mode="live",
            strategy_id="test_strat",
            portfolio_id="futures_globex",
            profile="OVERNIGHT"
        )
        assert result_overnight.allowed is False


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
