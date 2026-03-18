#!/usr/bin/env python3
"""
Integration Tests for Gate Unification (PR #5)

Verifies:
- FinalGateStack is the single admission authority
- No inline gates remain in runner
- Exception handling produces DENY (fail-closed)
- Config-disabled gates are true no-ops
- Standalone gate unit tests for all 4 new gates
- Phase ordering invariant (MARKET → RISK → STRATEGY → AI)
- AI gates veto-only semantics
- FuturesRiskGate deny code propagation
- Portfolio snapshot and trade intent builders
- All 11 gates produce proper deny codes
"""

import sys
import os
import pytest
from unittest.mock import Mock, patch, MagicMock
from dataclasses import FrozenInstanceError

# Ensure project root is on path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from final_gate_stack import (
    FinalGateStack,
    GateDecision,
    GateEvaluationResult,
    FinalGateStackDecision,
    GateMetadata,
    GatePhase,
    GATE_METADATA,
    GATE_PHASE_MAP,
)
from deny_codes import DenyCode
from runner_gates import (
    PositionLimitGate,
    ExitEngineGuardGate,
    ProtectionPolicyGate,
    PromotionGuardGate,
    RunnerGateResult,
    build_portfolio_snapshot,
    build_trade_intent,
)


# ── Helpers ──────────────────────────────────────────────────────────


def _make_runner_gate_result(allowed, reason="OK"):
    result = Mock()
    result.allowed = allowed
    result.reason = reason
    return result


def _build_stack_with_new_gates(**overrides):
    """Build FinalGateStack with only the 4 new runner gates (all ALLOW by default)."""
    defaults = {
        "position_limit_gate": Mock(evaluate=Mock(return_value=_make_runner_gate_result(True))),
        "exit_engine_guard_gate": Mock(evaluate=Mock(return_value=_make_runner_gate_result(True))),
        "protection_policy_gate": Mock(evaluate=Mock(return_value=_make_runner_gate_result(True))),
        "promotion_guard_gate": Mock(evaluate=Mock(return_value=_make_runner_gate_result(True))),
    }
    defaults.update(overrides)
    return FinalGateStack(**defaults)


# =====================================================================
# TEST 1: FinalGateStack.evaluate_admission called for every intent
# =====================================================================


def test_gate_stack_always_invoked():
    """Every intent must pass through FinalGateStack.evaluate_admission"""
    stack = _build_stack_with_new_gates()
    decision = stack.evaluate_admission(
        strategy_name="TestStrategy",
        position_ledger=Mock(),
        max_contracts_per_strategy=1,
        enable_exit_engine=True,
        trading_mode="paper",
        strategy_id="test_id",
        portfolio_id="futures_globex",
        profile="RTH",
    )
    assert decision.status == GateDecision.ALLOW
    assert len(decision.gates_evaluated) == 4  # all 4 new gates evaluated


# =====================================================================
# TEST 2: No inline gates remain in run_futures_strategies.py
# =====================================================================


def test_no_inline_gates_in_runner():
    """run_futures_strategies.py must not contain old inline gate patterns"""
    runner_path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "run_futures_strategies.py",
    )
    with open(runner_path, "r", encoding="utf-8") as f:
        content = f.read()

    # Old patterns that should be gone
    assert "_check_protection_policy" not in content, \
        "_check_protection_policy method should be removed"
    assert "exit_engine_guard" not in content or "ExitEngineGuardGate" in content, \
        "Inline exit_engine_guard logic should be replaced by ExitEngineGuardGate"


# =====================================================================
# TEST 3: Gate exception produces DENY with GATE_EVALUATION_ERROR
# =====================================================================


def test_gate_exception_produces_error():
    """A gate that throws must produce ERROR (not DENY) with GATE_EVALUATION_ERROR code"""
    bad_gate = Mock(evaluate=Mock(side_effect=RuntimeError("kaboom")))
    stack = FinalGateStack(position_limit_gate=bad_gate)

    decision = stack.evaluate_admission()

    assert decision.status == GateDecision.ERROR
    assert decision.blocking_gate == "PositionLimitGate"
    assert decision.blocking_code == DenyCode.GATE_EVALUATION_ERROR.value
    assert "kaboom" in decision.blocking_reason


# =====================================================================
# TEST 4: Current config denies all (protection policy is primary brake)
# =====================================================================


def test_current_config_denies_all():
    """With ProtectionPolicyGate denying, all intents are denied"""
    stack = _build_stack_with_new_gates(
        protection_policy_gate=Mock(
            evaluate=Mock(return_value=_make_runner_gate_result(False, "broker protection unavailable"))
        ),
    )
    decision = stack.evaluate_admission(
        strategy_name="TestStrategy",
        position_ledger=Mock(),
        enable_exit_engine=True,
    )
    assert decision.status == GateDecision.DENY
    assert decision.blocking_gate == "ProtectionPolicyGate"
    assert decision.blocking_code == DenyCode.PROTECTION_POLICY_DENIED.value


# =====================================================================
# TEST 5: Every DENY has a non-None deny_code
# =====================================================================


def test_deny_code_always_present_on_deny():
    """Every gate DENY must produce a non-None blocking_code"""
    test_cases = [
        ("position_limit_gate", "POSITION_LIMIT_EXCEEDED"),
        ("exit_engine_guard_gate", "EXIT_ENGINE_DISABLED"),
        ("protection_policy_gate", "PROTECTION_POLICY_DENIED"),
        ("promotion_guard_gate", "PROMOTION_NOT_AUTHORIZED"),
    ]

    for gate_kwarg, expected_code in test_cases:
        override = {
            gate_kwarg: Mock(
                evaluate=Mock(return_value=_make_runner_gate_result(False, "denied"))
            )
        }
        stack = FinalGateStack(**override)
        decision = stack.evaluate_admission()

        assert decision.status == GateDecision.DENY, f"{gate_kwarg} should deny"
        assert decision.blocking_code is not None, f"{gate_kwarg} deny must have code"
        assert decision.blocking_code == expected_code, \
            f"{gate_kwarg}: expected {expected_code}, got {decision.blocking_code}"


# =====================================================================
# TEST 6: Disabled gate is a no-op (never called, not DENY)
# =====================================================================


def test_disabled_gate_is_noop():
    """A disabled gate should never be called and should not produce DENY"""
    gate_config = {
        "PositionLimitGate": {"enabled": False},
        "ExitEngineGuardGate": {"enabled": True},
    }
    pos_gate = Mock(evaluate=Mock(return_value=_make_runner_gate_result(False, "should not run")))
    exit_gate = Mock(evaluate=Mock(return_value=_make_runner_gate_result(True)))

    stack = FinalGateStack(
        position_limit_gate=pos_gate,
        exit_engine_guard_gate=exit_gate,
        gate_config=gate_config,
    )
    decision = stack.evaluate_admission(enable_exit_engine=True)

    pos_gate.evaluate.assert_not_called()
    exit_gate.evaluate.assert_called_once()
    assert decision.status == GateDecision.ALLOW


# =====================================================================
# TEST 7: PositionLimitGate standalone
# =====================================================================


def test_position_limit_gate_standalone():
    """PositionLimitGate denies when contracts >= max"""
    gate = PositionLimitGate()

    # Mock ledger with 1 open position (1 contract)
    mock_position = Mock(contracts=1)
    mock_ledger = Mock()
    mock_ledger.get_active_positions.return_value = [mock_position]

    result = gate.evaluate(
        strategy_name="TestStrat",
        position_ledger=mock_ledger,
        max_contracts_per_strategy=1,
    )
    assert result.allowed is False
    assert "limit hit" in result.reason.lower() or "1/1" in result.reason

    # Now with no positions — should allow
    mock_ledger.get_active_positions.return_value = []
    result = gate.evaluate(
        strategy_name="TestStrat",
        position_ledger=mock_ledger,
        max_contracts_per_strategy=1,
    )
    assert result.allowed is True


# =====================================================================
# TEST 8: ExitEngineGuardGate standalone
# =====================================================================


def test_exit_engine_gate_standalone():
    """ExitEngineGuardGate denies when exit engine is disabled"""
    gate = ExitEngineGuardGate()

    result = gate.evaluate(enable_exit_engine=False)
    assert result.allowed is False
    assert "disabled" in result.reason.lower()

    result = gate.evaluate(enable_exit_engine=True)
    assert result.allowed is True


# =====================================================================
# TEST 9: ProtectionPolicyGate fail-closed (exception = DENY)
# =====================================================================


def test_protection_policy_gate_fail_closed():
    """ProtectionPolicyGate exception propagates to FinalGateStack as ERROR (fail-closed)"""
    # ProtectionPolicyGate does NOT catch exceptions internally.
    # When wrapped in FinalGateStack, exceptions become GATE_ERROR (not DENY).
    bad_gate = Mock(evaluate=Mock(side_effect=RuntimeError("broker API down")))
    stack = FinalGateStack(protection_policy_gate=bad_gate)

    decision = stack.evaluate_admission()

    assert decision.status == GateDecision.ERROR
    assert decision.blocking_gate == "ProtectionPolicyGate"
    assert decision.blocking_code == DenyCode.GATE_EVALUATION_ERROR.value
    assert "broker API down" in decision.blocking_reason


# =====================================================================
# TEST 10: PromotionGuardGate paper mode auto-allows
# =====================================================================


def test_promotion_guard_paper_mode_allows():
    """Paper mode skips authorization check entirely"""
    mock_guard = Mock()
    gate = PromotionGuardGate(promotion_guard=mock_guard)

    result = gate.evaluate(
        trading_mode="paper",
        strategy_id="test_strat",
        portfolio_id="futures_globex",
        profile="RTH",
    )
    assert result.allowed is True
    # Promotion guard should NOT have been called in paper mode
    mock_guard.is_authorized_for_live.assert_not_called()


def test_promotion_guard_live_mode_denies_unauthorized():
    """Live mode denies when strategy is not authorized"""
    mock_guard = Mock()
    mock_guard.is_authorized_for_live.return_value = False
    mock_status = Mock()
    mock_status.value = "CANDIDATE"
    mock_guard.get_status.return_value = mock_status

    gate = PromotionGuardGate(promotion_guard=mock_guard)

    result = gate.evaluate(
        trading_mode="live",
        strategy_id="test_strat",
        portfolio_id="futures_globex",
        profile="RTH",
    )
    assert result.allowed is False
    assert "not authorized" in result.reason.lower()


# =====================================================================
# TEST 11: GateMetadata is informational
# =====================================================================


def test_gate_metadata_covers_all_gates():
    """Every gate in GATE_ORDER has metadata"""
    for gate_name in FinalGateStack.GATE_ORDER:
        assert gate_name in GATE_METADATA, f"Missing metadata for {gate_name}"
        meta = GATE_METADATA[gate_name]
        assert isinstance(meta, GateMetadata)
        assert meta.scope in ("UNIVERSAL", "STRATEGY")
        assert meta.layer in ("FAST_CHECK", "SESSION", "RISK", "CAPITAL")


# =====================================================================
# TEST 12: RunnerGateResult is frozen
# =====================================================================


def test_runner_gate_result_is_frozen():
    """RunnerGateResult should be immutable"""
    result = RunnerGateResult(allowed=True, reason="OK")
    with pytest.raises(FrozenInstanceError):
        result.allowed = False


# =====================================================================
# TEST 13: DenyCode enum has all 5 new codes
# =====================================================================


def test_new_deny_codes_exist():
    """All 5 Phase 11 deny codes must exist"""
    assert DenyCode.POSITION_LIMIT_EXCEEDED.value == "POSITION_LIMIT_EXCEEDED"
    assert DenyCode.EXIT_ENGINE_DISABLED.value == "EXIT_ENGINE_DISABLED"
    assert DenyCode.PROTECTION_POLICY_DENIED.value == "PROTECTION_POLICY_DENIED"
    assert DenyCode.PROMOTION_NOT_AUTHORIZED.value == "PROMOTION_NOT_AUTHORIZED"
    assert DenyCode.GATE_EVALUATION_ERROR.value == "GATE_EVALUATION_ERROR"


# =====================================================================
# TEST 14: Phase ordering invariant — valid order passes
# =====================================================================


def test_phase_ordering_valid():
    """GATE_ORDER must satisfy phase monotonicity (with ISS-009 exception)"""
    # Should not raise — the class-level GATE_ORDER is valid
    stack = FinalGateStack()
    order = stack.get_gate_order()
    phases = [GATE_PHASE_MAP[g] for g in order]
    # ISS-009: SentimentGate (AI) is allowed before MemStructureGate (STRATEGY)
    allowed_exceptions = {("SentimentGate", "MemStructureGate")}
    # Phase values must be non-decreasing (except ISS-009 exceptions)
    for i in range(1, len(phases)):
        if (order[i - 1], order[i]) in allowed_exceptions:
            continue
        assert phases[i] >= phases[i - 1], (
            f"Phase ordering violation at index {i}: "
            f"{order[i]} (phase {phases[i]}) < {order[i-1]} (phase {phases[i-1]})"
        )


# =====================================================================
# TEST 15: Phase ordering invariant — exact snapshot
# =====================================================================


def test_phase_ordering_exact_snapshot():
    """GATE_ORDER must match the exact phase-ordered sequence"""
    expected = [
        # MARKET
        "BrokerPositionPreCheckGate",
        "PositionLimitGate",
        "ExitEngineGuardGate",
        "ProtectionPolicyGate",
        "SessionTimeGate",
        "RthForceFlat",
        # RISK
        "PortfolioCapitalGate",
        "SessionLossCapGate",
        "FuturesRiskGate",
        # STRATEGY
        "PromotionGuardGate",
        # AI (ISS-009: SentimentGate before MemStructureGate)
        "SentimentGate",
        # STRATEGY continued
        "MemStructureGate",
    ]
    assert FinalGateStack.GATE_ORDER == expected


# =====================================================================
# TEST 16: Phase ordering violation raises ValueError
# =====================================================================


def test_phase_ordering_violation_raises():
    """Placing a STRATEGY gate before a MARKET gate must raise ValueError"""
    original = list(FinalGateStack.GATE_ORDER)
    try:
        # Swap PromotionGuardGate (STRATEGY) before PositionLimitGate (MARKET)
        FinalGateStack.GATE_ORDER = [
            "PromotionGuardGate",
            "PositionLimitGate",
            "ExitEngineGuardGate",
            "ProtectionPolicyGate",
            "SessionTimeGate",
            "RthForceFlat",
            "PortfolioCapitalGate",
            "SessionLossCapGate",
            "FuturesRiskGate",
            "MemStructureGate",
            "SentimentGate",
        ]
        with pytest.raises(ValueError, match="phase ordering violation"):
            FinalGateStack()
    finally:
        FinalGateStack.GATE_ORDER = original


# =====================================================================
# TEST 17: Every gate has a phase assignment
# =====================================================================


def test_every_gate_has_phase():
    """Every gate in GATE_ORDER must have an entry in GATE_PHASE_MAP"""
    for gate_name in FinalGateStack.GATE_ORDER:
        assert gate_name in GATE_PHASE_MAP, f"Missing phase for {gate_name}"
        assert isinstance(GATE_PHASE_MAP[gate_name], GatePhase)


# =====================================================================
# TEST 18: GatePhase values are ordered integers
# =====================================================================


def test_gate_phase_ordering():
    """GatePhase values must be monotonically increasing"""
    assert GatePhase.MARKET < GatePhase.RISK
    assert GatePhase.RISK < GatePhase.STRATEGY
    assert GatePhase.STRATEGY < GatePhase.AI


# =====================================================================
# TEST 19: AI gate veto-only — DENY is honored
# =====================================================================


def test_ai_gate_deny_is_honored():
    """AI gate (SentimentGate) DENY vetoes admission"""
    # Create a sentiment gate that denies
    sentiment_gate = Mock()
    sentiment_result = Mock()
    sentiment_result.allowed = False
    sentiment_result.reason = "RISK_OFF detected"
    sentiment_result.regime = Mock(value="RISK_OFF")
    sentiment_result.confidence = 0.95
    sentiment_result.sentiment_score = -0.8
    sentiment_gate.evaluate.return_value = sentiment_result

    stack = FinalGateStack(sentiment_gate=sentiment_gate)
    decision = stack.evaluate_admission()

    assert decision.status == GateDecision.DENY
    assert decision.blocking_gate == "SentimentGate"
    assert decision.blocking_code == DenyCode.SENTIMENT_RISK_OFF.value


# =====================================================================
# TEST 20: AI gate veto-only — ALLOW is ignored (pass-through)
# =====================================================================


def test_ai_gate_allow_is_ignored():
    """AI gate ALLOW is treated as pass-through, not approval"""
    # Create sentiment gate that returns ALLOW
    sentiment_gate = Mock()
    sentiment_result = Mock()
    sentiment_result.allowed = True
    sentiment_result.reason = "NEUTRAL"
    sentiment_result.regime = Mock(value="NEUTRAL")
    sentiment_result.confidence = 0.5
    sentiment_result.sentiment_score = 0.1
    sentiment_gate.evaluate.return_value = sentiment_result

    stack = FinalGateStack(sentiment_gate=sentiment_gate)
    decision = stack.evaluate_admission()

    # AI ALLOW is ignored — stack should still ALLOW (no blocker)
    assert decision.status == GateDecision.ALLOW
    # But SentimentGate should NOT appear in gates_evaluated
    # because AI ALLOW is skipped (continue, not appended)
    gate_names = [g.gate_name for g in decision.gates_evaluated]
    assert "SentimentGate" not in gate_names


# =====================================================================
# TEST 21: FuturesRiskGate deny has proper deny code
# =====================================================================


def test_futures_risk_gate_deny_code():
    """FuturesRiskGate denial propagates violating_rule as deny_code"""
    risk_gate = Mock()
    risk_result = Mock()
    risk_result.decision_type = Mock(value="block")
    risk_result.reason = "Contract cap exceeded"
    risk_result.violating_rule = "CONTRACT_CAP_EXCEEDED"
    risk_gate.evaluate_intent.return_value = risk_result

    stack = FinalGateStack(futures_risk_gate=risk_gate)
    decision = stack.evaluate_admission(
        intent=Mock(), portfolio_snapshot=Mock(), is_exit=False
    )

    assert decision.status == GateDecision.DENY
    assert decision.blocking_gate == "FuturesRiskGate"
    assert decision.blocking_code == "CONTRACT_CAP_EXCEEDED"


# =====================================================================
# TEST 22: FuturesRiskGate deny without violating_rule falls back
# =====================================================================


def test_futures_risk_gate_deny_fallback():
    """FuturesRiskGate deny without violating_rule gets GATE_EVALUATION_ERROR"""
    risk_gate = Mock()
    risk_result = Mock()
    risk_result.decision_type = Mock(value="block")
    risk_result.reason = "Unknown risk issue"
    risk_result.violating_rule = None
    risk_gate.evaluate_intent.return_value = risk_result

    stack = FinalGateStack(futures_risk_gate=risk_gate)
    decision = stack.evaluate_admission(
        intent=Mock(), portfolio_snapshot=Mock(), is_exit=False
    )

    assert decision.status == GateDecision.DENY
    assert decision.blocking_gate == "FuturesRiskGate"
    assert decision.blocking_code == DenyCode.GATE_EVALUATION_ERROR.value


# =====================================================================
# TEST 23: Legacy gate deny codes — all use DenyCode enum values
# =====================================================================


def test_legacy_gate_deny_codes():
    """All legacy gates produce deny codes matching DenyCode enum values"""
    test_cases = [
        # (gate_kwarg, gate_factory, expected_deny_code)
        (
            "session_time_gate",
            lambda: Mock(evaluate=Mock(return_value=Mock(
                decision=Mock(value="block"), reason="Outside trading hours"
            ))),
            DenyCode.DENIED_BY_TIME.value,
        ),
        (
            "rth_force_flat_gate",
            lambda: Mock(evaluate=Mock(return_value={
                "allowed": False, "reason": "RTH force flat"
            })),
            DenyCode.RTH_FORCE_FLAT_TRIGGERED.value,
        ),
        (
            "portfolio_capital_gate",
            lambda: Mock(evaluate=Mock(return_value={
                "allowed": False, "reason": "Insufficient capital"
            })),
            DenyCode.INSUFFICIENT_PORTFOLIO_CAPITAL.value,
        ),
        (
            "session_loss_cap_gate",
            lambda: Mock(evaluate=Mock(return_value={
                "allowed": False, "reason": "Loss cap exceeded"
            })),
            DenyCode.SESSION_LOSS_CAP_EXCEEDED.value,
        ),
        (
            "mem_structure_gate",
            lambda: Mock(evaluate=Mock(return_value={
                "allowed": False, "reason": "Duplicate MEM"
            })),
            DenyCode.DUPLICATE_SIGNAL_SAME_MEM.value,
        ),
    ]

    for gate_kwarg, gate_factory, expected_code in test_cases:
        stack = FinalGateStack(**{gate_kwarg: gate_factory()})
        decision = stack.evaluate_admission(
            intent=Mock(), timestamp_utc=1706745600,
            symbol="MES", portfolio_id="test",
            session_loss_tracker=Mock(),
            mem_structure_id="mem_1", session_id="sess_1",
        )
        assert decision.status == GateDecision.DENY, f"{gate_kwarg} should deny"
        assert decision.blocking_code == expected_code, (
            f"{gate_kwarg}: expected {expected_code}, got {decision.blocking_code}"
        )


# =====================================================================
# TEST 24: New deny codes exist in DenyCode enum
# =====================================================================


def test_phase_12_deny_codes_exist():
    """Phase 11/12 deny codes must all exist"""
    assert DenyCode.INSUFFICIENT_PORTFOLIO_CAPITAL.value == "INSUFFICIENT_PORTFOLIO_CAPITAL"
    assert DenyCode.RTH_FORCE_FLAT_TRIGGERED.value == "RTH_FORCE_FLAT_TRIGGERED"
    assert DenyCode.AI_GATE_ALLOW_VIOLATION.value == "AI_GATE_ALLOW_VIOLATION"


# =====================================================================
# TEST 25: Full 11-gate stack — all gates evaluated when all ALLOW
# =====================================================================


def _make_session_time_result(allowed):
    """Create a SessionTimeGate-compatible result with spec to avoid Mock attribute leaks."""
    result = Mock(spec=["decision", "reason"])
    result.decision = Mock(value="pass" if allowed else "block")
    result.reason = "OK" if allowed else "Outside hours"
    return result


def _make_full_stack():
    """Build a full 11-gate stack with all non-AI gates allowing and AI vetoing."""
    session_time = Mock(evaluate=Mock(return_value=_make_session_time_result(True)))
    rth_flat = Mock(evaluate=Mock(return_value={"allowed": True, "reason": "OK"}))
    portfolio_cap = Mock(evaluate=Mock(return_value={"allowed": True, "reason": "OK"}))
    session_loss = Mock(evaluate=Mock(return_value={"allowed": True, "reason": "OK"}))
    mem_structure = Mock(evaluate=Mock(return_value={"allowed": True, "reason": "OK"}))

    sentiment = Mock()
    sentiment_result = Mock()
    sentiment_result.allowed = False  # AI: only DENY is recorded
    sentiment_result.reason = "RISK_OFF"
    sentiment_result.regime = Mock(value="RISK_OFF")
    sentiment_result.confidence = 0.9
    sentiment_result.sentiment_score = -0.5
    sentiment.evaluate.return_value = sentiment_result

    risk_gate = Mock()
    risk_result = Mock(spec=["decision_type", "reason", "violating_rule"])
    risk_result.decision_type = Mock(value="allow")
    risk_result.reason = "OK"
    risk_result.violating_rule = None
    risk_gate.evaluate_intent.return_value = risk_result

    return FinalGateStack(
        position_limit_gate=Mock(evaluate=Mock(return_value=_make_runner_gate_result(True))),
        exit_engine_guard_gate=Mock(evaluate=Mock(return_value=_make_runner_gate_result(True))),
        protection_policy_gate=Mock(evaluate=Mock(return_value=_make_runner_gate_result(True))),
        promotion_guard_gate=Mock(evaluate=Mock(return_value=_make_runner_gate_result(True))),
        session_time_gate=session_time,
        rth_force_flat_gate=rth_flat,
        portfolio_capital_gate=portfolio_cap,
        session_loss_cap_gate=session_loss,
        mem_structure_gate=mem_structure,
        futures_risk_gate=risk_gate,
        sentiment_gate=sentiment,
    )


def test_full_stack_sentiment_vetoes():
    """Full 11-gate stack: SentimentGate veto blocks admission"""
    stack = _make_full_stack()
    decision = stack.evaluate_admission(
        strategy_name="Test", position_ledger=Mock(),
        max_contracts_per_strategy=5, enable_exit_engine=True,
        trading_mode="paper", strategy_id="test_id",
        portfolio_id="futures_globex", profile="RTH",
        intent=Mock(), symbol="MES", timestamp_utc=1706745600,
        session_loss_tracker=Mock(), mem_structure_id="mem_1",
        session_id="sess_1", portfolio_snapshot=Mock(), is_exit=False,
    )
    # SentimentGate denies with RISK_OFF -> whole stack DENY
    assert decision.status == GateDecision.DENY
    assert decision.blocking_gate == "SentimentGate"
    assert decision.blocking_code == DenyCode.SENTIMENT_RISK_OFF.value


# =====================================================================
# TEST 26: Full stack all allow (no AI veto)
# =====================================================================


def test_full_stack_all_allow():
    """Full 11-gate stack with AI gate allowing -> ALLOW"""
    session_time = Mock(evaluate=Mock(return_value=_make_session_time_result(True)))
    rth_flat = Mock(evaluate=Mock(return_value={"allowed": True, "reason": "OK"}))
    portfolio_cap = Mock(evaluate=Mock(return_value={"allowed": True, "reason": "OK"}))
    session_loss = Mock(evaluate=Mock(return_value={"allowed": True, "reason": "OK"}))
    mem_structure = Mock(evaluate=Mock(return_value={"allowed": True, "reason": "OK"}))

    sentiment = Mock()
    sentiment_result = Mock()
    sentiment_result.allowed = True  # AI ALLOW = pass-through (ignored)
    sentiment_result.reason = "NEUTRAL"
    sentiment_result.regime = Mock(value="NEUTRAL")
    sentiment_result.confidence = 0.5
    sentiment_result.sentiment_score = 0.1
    sentiment.evaluate.return_value = sentiment_result

    risk_gate = Mock()
    risk_result = Mock(spec=["decision_type", "reason", "violating_rule"])
    risk_result.decision_type = Mock(value="allow")
    risk_result.reason = "OK"
    risk_result.violating_rule = None
    risk_gate.evaluate_intent.return_value = risk_result

    stack = FinalGateStack(
        position_limit_gate=Mock(evaluate=Mock(return_value=_make_runner_gate_result(True))),
        exit_engine_guard_gate=Mock(evaluate=Mock(return_value=_make_runner_gate_result(True))),
        protection_policy_gate=Mock(evaluate=Mock(return_value=_make_runner_gate_result(True))),
        promotion_guard_gate=Mock(evaluate=Mock(return_value=_make_runner_gate_result(True))),
        session_time_gate=session_time,
        rth_force_flat_gate=rth_flat,
        portfolio_capital_gate=portfolio_cap,
        session_loss_cap_gate=session_loss,
        mem_structure_gate=mem_structure,
        futures_risk_gate=risk_gate,
        sentiment_gate=sentiment,
    )
    decision = stack.evaluate_admission(
        strategy_name="Test", position_ledger=Mock(),
        max_contracts_per_strategy=5, enable_exit_engine=True,
        trading_mode="paper", strategy_id="test_id",
        portfolio_id="futures_globex", profile="RTH",
        intent=Mock(), symbol="MES", timestamp_utc=1706745600,
        session_loss_tracker=Mock(), mem_structure_id="mem_1",
        session_id="sess_1", portfolio_snapshot=Mock(), is_exit=False,
    )
    assert decision.status == GateDecision.ALLOW
    # 10 non-AI gates evaluated + AI skipped (ALLOW ignored)
    assert len(decision.gates_evaluated) == 10


# =====================================================================
# TEST 27: MARKET gate deny short-circuits RISK/STRATEGY/AI
# =====================================================================


def test_market_gate_deny_shortcircuits():
    """MARKET phase deny prevents RISK/STRATEGY/AI gates from running"""
    # PositionLimitGate (MARKET) denies
    pos_gate = Mock(evaluate=Mock(return_value=_make_runner_gate_result(False, "limit hit")))
    # These should never be called
    risk_gate = Mock()
    promotion_gate = Mock()
    sentiment_gate = Mock()

    stack = FinalGateStack(
        position_limit_gate=pos_gate,
        futures_risk_gate=risk_gate,
        promotion_guard_gate=promotion_gate,
        sentiment_gate=sentiment_gate,
    )
    decision = stack.evaluate_admission(strategy_name="Test", position_ledger=Mock())

    assert decision.status == GateDecision.DENY
    assert decision.blocking_gate == "PositionLimitGate"
    # RISK/STRATEGY/AI gates should not have been called
    risk_gate.evaluate_intent.assert_not_called()
    promotion_gate.evaluate.assert_not_called()
    sentiment_gate.evaluate.assert_not_called()


# =====================================================================
# TEST 28: build_portfolio_snapshot produces correct structure
# =====================================================================


def test_build_portfolio_snapshot():
    """build_portfolio_snapshot constructs PortfolioSnapshot from ledger"""
    # Mock position
    mock_pos = Mock()
    mock_pos.symbol = "MES"
    mock_pos.contracts = 1
    mock_pos.side = "BUY"
    mock_pos.entry_price = 5000.0
    mock_pos.current_price = 5010.0

    # Mock ledger
    mock_ledger = Mock()
    mock_ledger.get_active_positions.return_value = [mock_pos]
    mock_ledger.POINT_VALUES = {"MES": 5.0}

    config = {"capital_total_usd": 1000}

    snapshot = build_portfolio_snapshot(mock_ledger, config)

    assert snapshot.account_equity == 1000
    assert len(snapshot.positions) == 1
    assert snapshot.positions[0].symbol == "MES"
    assert snapshot.positions[0].contracts == 1
    assert snapshot.positions[0].side == "LONG"
    assert snapshot.total_notional_exposure > 0
    assert snapshot.total_margin_used > 0
    assert snapshot.cash_available <= 1000


# =====================================================================
# TEST 29: build_portfolio_snapshot with no positions
# =====================================================================


def test_build_portfolio_snapshot_empty():
    """build_portfolio_snapshot handles empty portfolio"""
    mock_ledger = Mock()
    mock_ledger.get_active_positions.return_value = []
    mock_ledger.POINT_VALUES = {}

    config = {"capital_total_usd": 500}

    snapshot = build_portfolio_snapshot(mock_ledger, config)

    assert len(snapshot.positions) == 0
    assert snapshot.cash_available == 500
    assert snapshot.total_margin_used == 0.0
    assert snapshot.total_notional_exposure == 0.0


# =====================================================================
# TEST 30: build_trade_intent converts strategy intent
# =====================================================================


def test_build_trade_intent():
    """build_trade_intent converts a strategy intent to TradeIntent"""
    mock_intent = Mock()
    mock_intent.symbol = "MNQ"
    mock_intent.side = "SELL"
    mock_intent.contracts = 2
    mock_intent.order_type = "MARKET"
    mock_intent.limit_price = None

    trade_intent = build_trade_intent(mock_intent, strategy_name="TestStrat")

    assert trade_intent.symbol == "MNQ"
    assert trade_intent.side == "SELL"
    assert trade_intent.contracts == 2
    assert trade_intent.order_type == "MARKET"
    assert trade_intent.strategy_id == "TestStrat"
    assert trade_intent.timestamp > 0


# =====================================================================
# TEST 31: build_trade_intent handles missing attributes
# =====================================================================


def test_build_trade_intent_defaults():
    """build_trade_intent handles intents missing optional attributes"""
    # Intent without order_type and limit_price
    mock_intent = Mock(spec=["symbol", "side", "contracts"])
    mock_intent.symbol = "MES"
    mock_intent.side = "BUY"
    mock_intent.contracts = 1

    trade_intent = build_trade_intent(mock_intent)

    assert trade_intent.symbol == "MES"
    assert trade_intent.order_type == "MARKET"  # default
    assert trade_intent.limit_price is None  # default
    assert trade_intent.strategy_id == ""  # default


# =====================================================================
# TEST 32: build_portfolio_snapshot maps BUY→LONG, SELL→SHORT
# =====================================================================


def test_build_portfolio_snapshot_side_mapping():
    """build_portfolio_snapshot maps BUY→LONG and SELL→SHORT"""
    buy_pos = Mock(symbol="MES", contracts=1, side="BUY",
                   entry_price=5000.0, current_price=5010.0)
    sell_pos = Mock(symbol="MNQ", contracts=1, side="SELL",
                    entry_price=18000.0, current_price=17990.0)

    mock_ledger = Mock()
    mock_ledger.get_active_positions.return_value = [buy_pos, sell_pos]
    mock_ledger.POINT_VALUES = {"MES": 5.0, "MNQ": 2.0}

    snapshot = build_portfolio_snapshot(mock_ledger, {"capital_total_usd": 2000})

    assert snapshot.positions[0].side == "LONG"
    assert snapshot.positions[1].side == "SHORT"


# =====================================================================
# TEST 33: Gate exception at any position → DENY
# =====================================================================


def test_exception_at_any_gate_position_produces_error():
    """Exception at any gate position produces ERROR (not DENY) with GATE_EVALUATION_ERROR"""
    # Test with each gate type throwing
    gate_positions = [
        ("position_limit_gate", "PositionLimitGate"),
        ("exit_engine_guard_gate", "ExitEngineGuardGate"),
        ("protection_policy_gate", "ProtectionPolicyGate"),
    ]

    for kwarg, expected_name in gate_positions:
        bad_gate = Mock()
        bad_gate.evaluate = Mock(side_effect=RuntimeError(f"{expected_name} exploded"))
        stack = FinalGateStack(**{kwarg: bad_gate})
        decision = stack.evaluate_admission()

        assert decision.status == GateDecision.ERROR, f"{expected_name} exception should ERROR"
        assert decision.blocking_gate == expected_name
        assert decision.blocking_code == DenyCode.GATE_EVALUATION_ERROR.value
        assert "exploded" in decision.blocking_reason


# =====================================================================
# TEST 34: FuturesRiskGate exception → DENY
# =====================================================================


def test_futures_risk_gate_exception_error():
    """FuturesRiskGate exception produces ERROR (not DENY) with GATE_EVALUATION_ERROR"""
    risk_gate = Mock()
    risk_gate.evaluate_intent.side_effect = RuntimeError("risk engine crash")

    stack = FinalGateStack(futures_risk_gate=risk_gate)
    decision = stack.evaluate_admission(
        intent=Mock(), portfolio_snapshot=Mock(), is_exit=False
    )

    assert decision.status == GateDecision.ERROR
    assert decision.blocking_gate == "FuturesRiskGate"
    assert decision.blocking_code == DenyCode.GATE_EVALUATION_ERROR.value
    assert "risk engine crash" in decision.blocking_reason


# =====================================================================
# TEST 35: No inline gates remain in runner (extended)
# =====================================================================


def test_no_inline_gate_patterns_in_runner():
    """run_futures_strategies.py must not contain old inline gate logic"""
    runner_path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "run_futures_strategies.py",
    )
    with open(runner_path, "r", encoding="utf-8") as f:
        content = f.read()

    # These patterns indicate inline gate logic that should be in the stack
    forbidden = [
        "_check_protection_policy",
        "if not enable_exit_engine",  # should be in ExitEngineGuardGate
        "protection_check_passed",    # old inline variable
    ]
    for pattern in forbidden:
        assert pattern not in content, (
            f"Found inline gate pattern '{pattern}' in runner — "
            f"should be in FinalGateStack"
        )

    # Verify FinalGateStack IS referenced
    assert "gate_stack.evaluate_admission" in content, (
        "Runner must call gate_stack.evaluate_admission()"
    )
    assert "FinalGateStack" in content, (
        "Runner must import FinalGateStack"
    )


# =====================================================================
# TEST 36: Gate config defaults to all enabled
# =====================================================================


def test_gate_config_defaults_all_enabled():
    """When gate_config is None, all gates are enabled"""
    gate = Mock(evaluate=Mock(return_value=_make_runner_gate_result(True)))
    stack = FinalGateStack(
        position_limit_gate=gate,
        gate_config=None,  # no config = all enabled
    )
    decision = stack.evaluate_admission(
        strategy_name="Test", position_ledger=Mock(),
    )
    gate.evaluate.assert_called_once()
    assert decision.status == GateDecision.ALLOW


# =====================================================================
# TEST 37: GATE_PHASE_MAP covers exactly GATE_ORDER
# =====================================================================


def test_gate_phase_map_covers_gate_order():
    """GATE_PHASE_MAP must have entries for exactly the gates in GATE_ORDER"""
    gate_order_set = set(FinalGateStack.GATE_ORDER)
    phase_map_set = set(GATE_PHASE_MAP.keys())
    assert gate_order_set == phase_map_set, (
        f"Mismatch: in GATE_ORDER but not GATE_PHASE_MAP: {gate_order_set - phase_map_set}, "
        f"in GATE_PHASE_MAP but not GATE_ORDER: {phase_map_set - gate_order_set}"
    )


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
