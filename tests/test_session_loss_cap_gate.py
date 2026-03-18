#!/usr/bin/env python3
"""
Unit Tests for SessionLossCapGate — Loss Cap Enforcement at Admission

Comprehensive test suite covering:
1. Gate interface conformance: evaluate() returns SessionLossCapGateDecision
2. Daily loss cap tracking and enforcement
3. Denial when loss cap is exceeded
4. Edge cases (zero cap, unlimited cap, session boundaries)
5. Loss pattern detection (>2 consecutive losses)
6. Status transitions (GREEN → YELLOW → RED)
7. Determinism verification

Test structure:
- TestSessionLossCapGateInterfaceConformance: Interface compliance
- TestSessionLossCapEnforcement: Loss cap blocking logic
- TestSessionLossCapEdgeCases: Edge cases (zero cap, boundary conditions)
- TestSessionLossCapDeterminism: Reproducibility
"""

import pytest
from datetime import datetime, timedelta
from typing import Dict, Any

from session_loss_tracker import (
    SessionLossTracker,
    TradeResult,
    SessionLossStatus,
)
from session_loss_cap_gate import (
    SessionLossCapGate,
    SessionLossCapGateDecision,
)


# ========================================================================
# FIXTURES
# ========================================================================


@pytest.fixture
def session_start_utc() -> datetime:
    """Globex session start time (17:00 CT)."""
    return datetime.utcnow()


@pytest.fixture
def standard_tracker(session_start_utc: datetime) -> SessionLossTracker:
    """Standard crypto portfolio tracker with 2500 USD loss cap."""
    return SessionLossTracker(
        portfolio_id="TEST_CRYPTO_24H",
        session_start_timestamp_utc=session_start_utc,
        capital_allocated_usd=50000.0,
        max_loss_per_session_usd=2500.0,  # 5% of capital
        max_consecutive_losses=2,
    )


@pytest.fixture
def futures_tracker(session_start_utc: datetime) -> SessionLossTracker:
    """Futures portfolio with larger loss cap."""
    return SessionLossTracker(
        portfolio_id="TEST_FUTURES_RTH",
        session_start_timestamp_utc=session_start_utc,
        capital_allocated_usd=100000.0,
        max_loss_per_session_usd=5000.0,  # 5% of capital
        max_consecutive_losses=2,
    )


@pytest.fixture
def zero_cap_tracker(session_start_utc: datetime) -> SessionLossTracker:
    """Tracker with zero loss cap (fail-safe edge case)."""
    return SessionLossTracker(
        portfolio_id="TEST_ZERO_CAP",
        session_start_timestamp_utc=session_start_utc,
        capital_allocated_usd=50000.0,
        max_loss_per_session_usd=0.0,  # Zero cap
        max_consecutive_losses=2,
    )


@pytest.fixture
def session_loss_cap_gate() -> SessionLossCapGate:
    """Create gate instance."""
    return SessionLossCapGate()


# ========================================================================
# SECTION 1: INTERFACE CONFORMANCE
# ========================================================================


class TestSessionLossCapGateInterfaceConformance:
    """Verify SessionLossCapGate follows gate interface contract."""

    def test_evaluate_returns_session_loss_cap_gate_decision(
        self, session_loss_cap_gate, standard_tracker
    ):
        """evaluate() returns SessionLossCapGateDecision."""
        decision = session_loss_cap_gate.evaluate(standard_tracker)
        assert isinstance(decision, SessionLossCapGateDecision)

    def test_decision_has_required_fields(
        self, session_loss_cap_gate, standard_tracker
    ):
        """Decision has all required fields."""
        decision = session_loss_cap_gate.evaluate(standard_tracker)

        # Required fields
        assert hasattr(decision, "allowed")
        assert hasattr(decision, "reason")
        assert hasattr(decision, "portfolio_id")
        assert hasattr(decision, "status")
        assert hasattr(decision, "cumulative_loss_usd")
        assert hasattr(decision, "max_loss_cap_usd")
        assert hasattr(decision, "loss_utilization_pct")
        assert hasattr(decision, "consecutive_losses")
        assert hasattr(decision, "max_consecutive_losses")

    def test_allowed_field_is_boolean(
        self, session_loss_cap_gate, standard_tracker
    ):
        """'allowed' field is strictly boolean."""
        decision = session_loss_cap_gate.evaluate(standard_tracker)
        assert isinstance(decision.allowed, bool)
        assert decision.allowed is True or decision.allowed is False

    def test_reason_field_is_string(
        self, session_loss_cap_gate, standard_tracker
    ):
        """'reason' field is string."""
        decision = session_loss_cap_gate.evaluate(standard_tracker)
        assert isinstance(decision.reason, str)
        assert len(decision.reason) > 0

    def test_decision_is_immutable(
        self, session_loss_cap_gate, standard_tracker
    ):
        """Decision is frozen dataclass (immutable)."""
        decision = session_loss_cap_gate.evaluate(standard_tracker)

        with pytest.raises(Exception):  # FrozenInstanceError or AttributeError
            decision.allowed = False

    def test_decision_preserves_tracker_state(
        self, session_loss_cap_gate, standard_tracker, session_start_utc
    ):
        """Decision fields match tracker state (non-invasive)."""
        # Record a small loss
        trade = TradeResult(
            timestamp_utc=session_start_utc,
            symbol="BTCUSDT",
            side="BUY",
            entry_price=40000.0,
            exit_price=39000.0,
            position_size=1.0,
            pnl_usd=-1000.0,
            is_winning=False,
        )
        standard_tracker.record_trade(trade)

        # Evaluate (should not mutate tracker)
        decision = session_loss_cap_gate.evaluate(standard_tracker)

        # Verify tracker state unchanged
        assert standard_tracker.cumulative_loss_usd == 1000.0
        assert len(standard_tracker.trades) == 1

        # Verify decision reflects tracker state
        assert decision.cumulative_loss_usd == 1000.0
        assert decision.portfolio_id == standard_tracker.portfolio_id
        assert decision.status == standard_tracker.status


# ========================================================================
# SECTION 2: DAILY LOSS CAP TRACKING AND ENFORCEMENT
# ========================================================================


class TestSessionLossCapTracking:
    """Test daily loss cap tracking."""

    def test_tracks_cumulative_loss_correctly(
        self, session_loss_cap_gate, standard_tracker, session_start_utc
    ):
        """Gate tracks cumulative loss from tracker."""
        # Record three losing trades: -500, -300, -200 = -1000 total
        trades = [
            TradeResult(
                timestamp_utc=session_start_utc,
                symbol="BTCUSDT",
                side="BUY",
                entry_price=40000.0,
                exit_price=39500.0,
                position_size=1.0,
                pnl_usd=-500.0,
                is_winning=False,
            ),
            TradeResult(
                timestamp_utc=session_start_utc,
                symbol="ETHUSDT",
                side="BUY",
                entry_price=2000.0,
                exit_price=1700.0,
                position_size=1.0,
                pnl_usd=-300.0,
                is_winning=False,
            ),
            TradeResult(
                timestamp_utc=session_start_utc,
                symbol="DOGEUSDT",
                side="BUY",
                entry_price=0.1,
                exit_price=0.08,
                position_size=1.0,
                pnl_usd=-200.0,
                is_winning=False,
            ),
        ]

        for trade in trades:
            standard_tracker.record_trade(trade)

        decision = session_loss_cap_gate.evaluate(standard_tracker)
        assert decision.cumulative_loss_usd == 1000.0
        assert decision.allowed is True

    def test_utilization_percentage_calculated_correctly(
        self, session_loss_cap_gate, standard_tracker, session_start_utc
    ):
        """Loss utilization percentage is calculated correctly."""
        # Lose 1250 (50% of 2500 cap)
        trade = TradeResult(
            timestamp_utc=session_start_utc,
            symbol="BTCUSDT",
            side="BUY",
            entry_price=40000.0,
            exit_price=35000.0,
            position_size=1.0,
            pnl_usd=-1250.0,
            is_winning=False,
        )
        standard_tracker.record_trade(trade)

        decision = session_loss_cap_gate.evaluate(standard_tracker)
        assert decision.loss_utilization_pct == 50.0

    def test_utilization_at_80_percent_threshold(
        self, session_loss_cap_gate, standard_tracker, session_start_utc
    ):
        """Loss utilization at 80% triggers YELLOW status."""
        # Lose 2000 (80% of 2500 cap)
        trade = TradeResult(
            timestamp_utc=session_start_utc,
            symbol="BTCUSDT",
            side="BUY",
            entry_price=40000.0,
            exit_price=32000.0,
            position_size=1.0,
            pnl_usd=-2000.0,
            is_winning=False,
        )
        standard_tracker.record_trade(trade)

        decision = session_loss_cap_gate.evaluate(standard_tracker)
        assert decision.loss_utilization_pct == 80.0
        assert decision.status == SessionLossStatus.YELLOW
        assert decision.allowed is True  # Still allowed but warning


# ========================================================================
# SECTION 3: DENIAL WHEN LOSS CAP EXCEEDED
# ========================================================================


class TestSessionLossCapDenial:
    """Test gate denies trades when loss cap exceeded."""

    def test_deny_loss_cap_exactly_met(
        self, session_loss_cap_gate, standard_tracker, session_start_utc
    ):
        """Gate denies when loss exactly equals cap."""
        # Lose exactly 2500 (100% of cap)
        trade = TradeResult(
            timestamp_utc=session_start_utc,
            symbol="BTCUSDT",
            side="BUY",
            entry_price=40000.0,
            exit_price=10000.0,
            position_size=1.0,
            pnl_usd=-2500.0,
            is_winning=False,
        )
        standard_tracker.record_trade(trade)

        decision = session_loss_cap_gate.evaluate(standard_tracker)
        assert decision.allowed is False
        assert decision.status == SessionLossStatus.RED
        assert "Loss cap exceeded" in decision.reason

    def test_deny_loss_cap_exceeded(
        self, session_loss_cap_gate, standard_tracker, session_start_utc
    ):
        """Gate denies when loss exceeds cap."""
        # Lose 2600 (104% of 2500 cap)
        trade = TradeResult(
            timestamp_utc=session_start_utc,
            symbol="BTCUSDT",
            side="BUY",
            entry_price=40000.0,
            exit_price=9600.0,
            position_size=1.0,
            pnl_usd=-2600.0,
            is_winning=False,
        )
        standard_tracker.record_trade(trade)

        decision = session_loss_cap_gate.evaluate(standard_tracker)
        assert decision.allowed is False
        assert decision.loss_utilization_pct == 104.0
        assert "Loss cap exceeded" in decision.reason

    def test_deny_large_loss_exceeding_cap(
        self, session_loss_cap_gate, standard_tracker, session_start_utc
    ):
        """Gate denies when single trade loss exceeds cap."""
        # Lose 5000 (200% of 2500 cap) — catastrophic loss
        trade = TradeResult(
            timestamp_utc=session_start_utc,
            symbol="BTCUSDT",
            side="BUY",
            entry_price=40000.0,
            exit_price=0.0,  # Complete loss
            position_size=1.0,
            pnl_usd=-5000.0,
            is_winning=False,
        )
        standard_tracker.record_trade(trade)

        decision = session_loss_cap_gate.evaluate(standard_tracker)
        assert decision.allowed is False
        assert decision.loss_utilization_pct == 200.0


# ========================================================================
# SECTION 4: LOSS PATTERN DETECTION (>2 CONSECUTIVE LOSSES)
# ========================================================================


class TestSessionLossPatternDetection:
    """Test gate denies when loss pattern violated."""

    def test_allow_one_consecutive_loss(
        self, session_loss_cap_gate, standard_tracker, session_start_utc
    ):
        """Gate allows 1 consecutive loss."""
        trade = TradeResult(
            timestamp_utc=session_start_utc,
            symbol="BTCUSDT",
            side="BUY",
            entry_price=40000.0,
            exit_price=39000.0,
            position_size=1.0,
            pnl_usd=-1000.0,
            is_winning=False,
        )
        standard_tracker.record_trade(trade)

        decision = session_loss_cap_gate.evaluate(standard_tracker)
        assert decision.allowed is True
        assert decision.consecutive_losses == 1

    def test_allow_exactly_two_consecutive_losses(
        self, session_loss_cap_gate, standard_tracker, session_start_utc
    ):
        """Gate allows exactly 2 consecutive losses (max_consecutive_losses)."""
        for i in range(2):
            trade = TradeResult(
                timestamp_utc=session_start_utc,
                symbol=["BTCUSDT", "ETHUSDT"][i],
                side="BUY",
                entry_price=1000.0,
                exit_price=500.0,
                position_size=1.0,
                pnl_usd=-500.0,
                is_winning=False,
            )
            standard_tracker.record_trade(trade)

        decision = session_loss_cap_gate.evaluate(standard_tracker)
        assert decision.allowed is True
        assert decision.consecutive_losses == 2

    def test_deny_three_consecutive_losses(
        self, session_loss_cap_gate, standard_tracker, session_start_utc
    ):
        """Gate denies when >2 consecutive losses (3rd loss)."""
        for i in range(3):
            trade = TradeResult(
                timestamp_utc=session_start_utc,
                symbol=["BTCUSDT", "ETHUSDT", "DOGEUSDT"][i],
                side="BUY",
                entry_price=1000.0,
                exit_price=500.0,
                position_size=1.0,
                pnl_usd=-500.0,
                is_winning=False,
            )
            standard_tracker.record_trade(trade)

        decision = session_loss_cap_gate.evaluate(standard_tracker)
        assert decision.allowed is False
        assert decision.consecutive_losses == 3
        assert decision.status == SessionLossStatus.RED
        assert "Too many consecutive losses" in decision.reason

    def test_win_resets_consecutive_loss_counter(
        self, session_loss_cap_gate, standard_tracker, session_start_utc
    ):
        """Winning trade resets consecutive loss counter."""
        # Lose, lose, win, lose
        trades = [
            TradeResult(
                timestamp_utc=session_start_utc,
                symbol="BTCUSDT",
                side="BUY",
                entry_price=40000.0,
                exit_price=39000.0,
                position_size=1.0,
                pnl_usd=-1000.0,
                is_winning=False,
            ),
            TradeResult(
                timestamp_utc=session_start_utc,
                symbol="ETHUSDT",
                side="BUY",
                entry_price=2000.0,
                exit_price=1900.0,
                position_size=1.0,
                pnl_usd=-100.0,
                is_winning=False,
            ),
            TradeResult(
                timestamp_utc=session_start_utc,
                symbol="XRP",
                side="BUY",
                entry_price=2.0,
                exit_price=3.0,
                position_size=1.0,
                pnl_usd=500.0,
                is_winning=True,
            ),
            TradeResult(
                timestamp_utc=session_start_utc,
                symbol="DOGEUSDT",
                side="BUY",
                entry_price=0.1,
                exit_price=0.05,
                position_size=1.0,
                pnl_usd=-500.0,
                is_winning=False,
            ),
        ]

        for trade in trades:
            standard_tracker.record_trade(trade)

        decision = session_loss_cap_gate.evaluate(standard_tracker)
        # After: LOSS, LOSS, WIN (resets), LOSS -> 1 consecutive loss
        assert decision.consecutive_losses == 1
        assert decision.allowed is True


# ========================================================================
# SECTION 5: EDGE CASES
# ========================================================================


class TestSessionLossCapEdgeCases:
    """Test edge cases (zero cap, unlimited cap, boundaries)."""

    def test_zero_cap_blocks_any_loss(
        self, session_loss_cap_gate, zero_cap_tracker, session_start_utc
    ):
        """Tracker with zero cap blocks any loss immediately."""
        # Any loss exceeds zero cap
        trade = TradeResult(
            timestamp_utc=session_start_utc,
            symbol="BTCUSDT",
            side="BUY",
            entry_price=40000.0,
            exit_price=39999.0,
            position_size=1.0,
            pnl_usd=-1.0,
            is_winning=False,
        )
        zero_cap_tracker.record_trade(trade)

        decision = session_loss_cap_gate.evaluate(zero_cap_tracker)
        assert decision.allowed is False
        assert "Loss cap exceeded" in decision.reason

    def test_zero_cap_allows_winning_trades(
        self, session_loss_cap_gate, zero_cap_tracker, session_start_utc
    ):
        """Tracker with zero cap allows winning trades."""
        trade = TradeResult(
            timestamp_utc=session_start_utc,
            symbol="BTCUSDT",
            side="BUY",
            entry_price=40000.0,
            exit_price=41000.0,
            position_size=1.0,
            pnl_usd=1000.0,
            is_winning=True,
        )
        zero_cap_tracker.record_trade(trade)

        decision = session_loss_cap_gate.evaluate(zero_cap_tracker)
        assert decision.allowed is True

    def test_zero_utilization_on_no_trades(
        self, session_loss_cap_gate, standard_tracker
    ):
        """Loss utilization is 0% with no trades."""
        decision = session_loss_cap_gate.evaluate(standard_tracker)
        assert decision.loss_utilization_pct == 0.0
        assert decision.allowed is True

    def test_utilization_just_below_80_percent(
        self, session_loss_cap_gate, standard_tracker, session_start_utc
    ):
        """Status GREEN when utilization just below 80%."""
        # Lose 1999 (79.96% of 2500 cap)
        trade = TradeResult(
            timestamp_utc=session_start_utc,
            symbol="BTCUSDT",
            side="BUY",
            entry_price=40000.0,
            exit_price=32004.0,
            position_size=1.0,
            pnl_usd=-1999.0,
            is_winning=False,
        )
        standard_tracker.record_trade(trade)

        decision = session_loss_cap_gate.evaluate(standard_tracker)
        assert decision.status == SessionLossStatus.GREEN
        assert decision.loss_utilization_pct < 80.0
        assert decision.allowed is True

    def test_multiple_portfolios_independent(
        self,
        session_loss_cap_gate,
        standard_tracker,
        futures_tracker,
        session_start_utc,
    ):
        """Different portfolios have independent loss caps."""
        # Lose 1500 in crypto (60% of 2500)
        trade1 = TradeResult(
            timestamp_utc=session_start_utc,
            symbol="BTCUSDT",
            side="BUY",
            entry_price=40000.0,
            exit_price=34000.0,
            position_size=1.0,
            pnl_usd=-1500.0,
            is_winning=False,
        )
        standard_tracker.record_trade(trade1)

        # Lose 1500 in futures (30% of 5000)
        trade2 = TradeResult(
            timestamp_utc=session_start_utc,
            symbol="MES",
            side="BUY",
            entry_price=4000.0,
            exit_price=3700.0,
            position_size=1.0,
            pnl_usd=-1500.0,
            is_winning=False,
        )
        futures_tracker.record_trade(trade2)

        decision1 = session_loss_cap_gate.evaluate(standard_tracker)
        decision2 = session_loss_cap_gate.evaluate(futures_tracker)

        # Crypto: 60% (allowed, GREEN)
        assert decision1.allowed is True
        assert decision1.status == SessionLossStatus.GREEN
        assert decision1.loss_utilization_pct == 60.0

        # Futures: 30% (allowed, GREEN)
        assert decision2.allowed is True
        assert decision2.status == SessionLossStatus.GREEN
        assert decision2.loss_utilization_pct == 30.0


# ========================================================================
# SECTION 6: HALTED PORTFOLIO
# ========================================================================


class TestSessionLossCapHalted:
    """Test gate behavior with halted portfolios."""

    def test_deny_halted_portfolio(
        self, session_loss_cap_gate, standard_tracker
    ):
        """Gate denies all trades for halted portfolio."""
        # Manually halt portfolio
        standard_tracker.is_halted = True
        standard_tracker.halt_reason = "Manual halt for testing"

        decision = session_loss_cap_gate.evaluate(standard_tracker)
        assert decision.allowed is False
        assert "halted" in decision.reason.lower()

    def test_halt_set_by_loss_cap_breach(
        self, session_loss_cap_gate, standard_tracker, session_start_utc
    ):
        """Tracker sets halt flag when loss cap breached."""
        trade = TradeResult(
            timestamp_utc=session_start_utc,
            symbol="BTCUSDT",
            side="BUY",
            entry_price=40000.0,
            exit_price=9600.0,
            position_size=1.0,
            pnl_usd=-2600.0,
            is_winning=False,
        )
        standard_tracker.record_trade(trade)

        # Tracker should have halted itself
        assert standard_tracker.is_halted is True

        decision = session_loss_cap_gate.evaluate(standard_tracker)
        assert decision.allowed is False


# ========================================================================
# SECTION 7: DETERMINISM
# ========================================================================


class TestSessionLossCapDeterminism:
    """Test gate decisions are deterministic (same state → same decision)."""

    def test_same_tracker_state_same_decision(
        self, session_loss_cap_gate, standard_tracker, session_start_utc
    ):
        """Same tracker state produces identical decisions."""
        # Build tracker state
        trades = [
            TradeResult(
                timestamp_utc=session_start_utc,
                symbol="BTCUSDT",
                side="BUY",
                entry_price=40000.0,
                exit_price=39000.0,
                position_size=1.0,
                pnl_usd=-1000.0,
                is_winning=False,
            ),
            TradeResult(
                timestamp_utc=session_start_utc,
                symbol="ETHUSDT",
                side="BUY",
                entry_price=2000.0,
                exit_price=1800.0,
                position_size=1.0,
                pnl_usd=-200.0,
                is_winning=False,
            ),
        ]

        for trade in trades:
            standard_tracker.record_trade(trade)

        # Evaluate multiple times
        decision1 = session_loss_cap_gate.evaluate(standard_tracker)
        decision2 = session_loss_cap_gate.evaluate(standard_tracker)
        decision3 = session_loss_cap_gate.evaluate(standard_tracker)

        # All decisions should be identical
        assert decision1.allowed == decision2.allowed == decision3.allowed
        assert decision1.reason == decision2.reason == decision3.reason
        assert decision1.cumulative_loss_usd == decision2.cumulative_loss_usd == decision3.cumulative_loss_usd
        assert decision1.status == decision2.status == decision3.status

    def test_decision_fields_match_across_evaluations(
        self, session_loss_cap_gate, standard_tracker, session_start_utc
    ):
        """All decision fields are consistent across evaluations."""
        trade = TradeResult(
            timestamp_utc=session_start_utc,
            symbol="BTCUSDT",
            side="BUY",
            entry_price=40000.0,
            exit_price=35000.0,
            position_size=1.0,
            pnl_usd=-1250.0,
            is_winning=False,
        )
        standard_tracker.record_trade(trade)

        decision_a = session_loss_cap_gate.evaluate(standard_tracker)
        decision_b = session_loss_cap_gate.evaluate(standard_tracker)

        # All fields match
        assert decision_a.allowed == decision_b.allowed
        assert decision_a.reason == decision_b.reason
        assert decision_a.portfolio_id == decision_b.portfolio_id
        assert decision_a.status == decision_b.status
        assert decision_a.cumulative_loss_usd == decision_b.cumulative_loss_usd
        assert decision_a.max_loss_cap_usd == decision_b.max_loss_cap_usd
        assert decision_a.loss_utilization_pct == decision_b.loss_utilization_pct
        assert decision_a.consecutive_losses == decision_b.consecutive_losses
        assert decision_a.max_consecutive_losses == decision_b.max_consecutive_losses


# ========================================================================
# SECTION 8: INTEGRATION TESTS
# ========================================================================


class TestSessionLossCapGateIntegration:
    """Integration tests with realistic scenarios."""

    def test_realistic_crypto_trading_session(
        self, session_loss_cap_gate, standard_tracker, session_start_utc
    ):
        """Test realistic crypto trading session with mixed wins/losses."""
        trades = [
            ("BTCUSDT", 40000.0, 41000.0, 1000.0, True),   # Win
            ("ETHUSDT", 2000.0, 1800.0, -200.0, False),    # Loss
            ("XRP", 1.0, 1.5, 500.0, True),                # Win
            ("DOGEUSDT", 0.1, 0.08, -200.0, False),        # Loss
            ("SOLANA", 100.0, 95.0, -500.0, False),        # Loss
        ]

        for symbol, entry, exit_p, pnl, is_win in trades:
            trade = TradeResult(
                timestamp_utc=session_start_utc,
                symbol=symbol,
                side="BUY",
                entry_price=entry,
                exit_price=exit_p,
                position_size=1.0,
                pnl_usd=pnl,
                is_winning=is_win,
            )
            standard_tracker.record_trade(trade)

        decision = session_loss_cap_gate.evaluate(standard_tracker)

        # Session: +1000 -200 +500 -200 -500 = +600 cumulative PnL
        # Losses: -200 -200 -500 = -900 cumulative loss
        assert standard_tracker.cumulative_pnl_usd == 600.0
        assert standard_tracker.cumulative_loss_usd == 900.0
        assert decision.cumulative_loss_usd == 900.0
        assert decision.loss_utilization_pct == 36.0  # 900/2500
        assert decision.allowed is True
        assert decision.status == SessionLossStatus.GREEN

    def test_escalating_loss_pattern(
        self, session_loss_cap_gate, standard_tracker, session_start_utc
    ):
        """Test escalating loss pattern (GREEN → YELLOW → RED)."""
        # Scenario: -500 → -1000 → -2000 = -3500 total (exceeds 2500 cap)
        loss_amounts = [500.0, 1000.0, 2000.0]
        portfolio_status = []

        for i, loss in enumerate(loss_amounts):
            trade = TradeResult(
                timestamp_utc=session_start_utc + timedelta(minutes=i),
                symbol=["BTCUSDT", "ETHUSDT", "DOGEUSDT"][i],
                side="BUY",
                entry_price=1000.0,
                exit_price=1000.0 - loss,  # Price drop to create loss
                position_size=1.0,
                pnl_usd=-loss,
                is_winning=False,
            )
            standard_tracker.record_trade(trade)
            decision = session_loss_cap_gate.evaluate(standard_tracker)
            portfolio_status.append({
                "loss": loss,
                "total_loss": standard_tracker.cumulative_loss_usd,
                "status": decision.status,
                "allowed": decision.allowed,
            })

        # Verify status progression
        assert portfolio_status[0]["status"] == SessionLossStatus.GREEN
        assert portfolio_status[0]["allowed"] is True

        assert portfolio_status[1]["status"] == SessionLossStatus.YELLOW
        assert portfolio_status[1]["allowed"] is True  # Still allowed at YELLOW

        assert portfolio_status[2]["status"] == SessionLossStatus.RED
        assert portfolio_status[2]["allowed"] is False  # Blocked at RED
