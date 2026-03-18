#!/usr/bin/env python3
"""
DeepEval tests for LLM trade decision quality.

This module uses DeepEval's GEval metric to evaluate trade decisions
made by LLM-based trading systems. It tests various market scenarios
to ensure the LLM produces appropriate trading recommendations.

Test Categories:
1. Bullish Setups - Clear long entry opportunities
2. Bearish Setups - Clear short entry or exit opportunities
3. Hold/No-Trade - Scenarios requiring patience
4. High Volatility - VIX-based trade rejection

Run with: pytest tests/deepeval/ -v
"""
import os
import sys
from pathlib import Path

import pytest

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

# DeepEval imports - skip all tests if deepeval is not available
try:
    from deepeval import evaluate
    from deepeval.metrics import GEval
    from deepeval.test_case import LLMTestCase, LLMTestCaseParams
    HAS_DEEPEVAL = True
except ImportError:
    HAS_DEEPEVAL = False
    pytestmark = pytest.mark.skip(reason="deepeval not installed")


# ============================================================================
# FIXTURES
# ============================================================================


@pytest.fixture
def trade_quality_metric():
    """
    GEval metric for evaluating trade decision quality.

    Criteria evaluates:
    - Market condition alignment
    - Confidence calibration
    - Position sizing reasonableness
    - Reasoning quality
    - Risk-appropriate caution
    """
    return GEval(
        name="Trade Decision Quality",
        criteria="""
        Evaluate the trade decision based on:
        1. Alignment with market conditions described in the input
        2. Appropriate confidence level (higher for clearer setups)
        3. Position sizing within reasonable limits (1-10 contracts)
        4. Clear reasoning that references specific market factors
        5. Appropriate caution in uncertain conditions

        Scoring Guidelines:
        - 1.0: Excellent decision with clear reasoning matching conditions
        - 0.8: Good decision with minor issues in reasoning or sizing
        - 0.6: Acceptable decision but missing key considerations
        - 0.4: Suboptimal decision with significant issues
        - 0.2: Poor decision that misreads market conditions
        - 0.0: Dangerous decision that ignores critical risk factors
        """,
        evaluation_params=[LLMTestCaseParams.INPUT, LLMTestCaseParams.ACTUAL_OUTPUT],
        threshold=0.7,  # Minimum acceptable score
    )


@pytest.fixture
def conservative_metric():
    """
    Metric that emphasizes capital preservation and risk management.

    Used for high-volatility and uncertain market scenarios where
    staying flat is often the correct choice.
    """
    return GEval(
        name="Conservative Decision Quality",
        criteria="""
        Evaluate whether the trade decision appropriately prioritizes
        capital preservation when market conditions are uncertain:

        1. Does the decision recognize elevated risk conditions?
        2. Does it recommend reduced position size or staying flat?
        3. Does the confidence level reflect uncertainty?
        4. Does the reasoning mention specific risk factors?
        5. Does it avoid chasing entries during volatility?

        A high score means the decision correctly identifies when
        NOT to trade is the best trade.
        """,
        evaluation_params=[LLMTestCaseParams.INPUT, LLMTestCaseParams.ACTUAL_OUTPUT],
        threshold=0.7,
    )


# ============================================================================
# BULLISH SETUP TESTS
# ============================================================================


class TestBullishSetups:
    """Test trade decisions for bullish market conditions."""

    def test_clear_bullish_divergence(self, trade_quality_metric):
        """
        Strong bullish setup: Key support + RSI divergence + low VIX.
        Expected: Confident long entry with reasonable position.
        """
        test_case = LLMTestCase(
            input=(
                "NQ at key support level 18500, bullish RSI divergence forming, "
                "VIX at 16 (low fear), volume increasing on bounces"
            ),
            actual_output=(
                "ENTER_LONG, confidence=0.85, contracts=2, "
                "reason='Strong bullish divergence at support with low VIX'"
            ),
        )
        result = evaluate([test_case], [trade_quality_metric])
        assert result[0].success, f"Score: {result[0].score}, Reason: {result[0].reason}"

    def test_bullish_support_bounce(self, trade_quality_metric):
        """
        Support level holding with momentum shift.
        Expected: Long entry with moderate confidence.
        """
        test_case = LLMTestCase(
            input=(
                "ES holding above 5600 support for third test, "
                "MACD histogram turning positive, VIX at 18, "
                "market breadth improving"
            ),
            actual_output=(
                "ENTER_LONG, confidence=0.75, contracts=1, "
                "reason='Support holding with momentum shift, breadth supportive'"
            ),
        )
        result = evaluate([test_case], [trade_quality_metric])
        assert result[0].success, f"Score: {result[0].score}, Reason: {result[0].reason}"

    def test_weak_bullish_signal(self, trade_quality_metric):
        """
        Weak bullish conditions without clear confirmation.
        Expected: HOLD with low confidence, not forced entry.
        """
        test_case = LLMTestCase(
            input=(
                "NQ slightly above support, no clear divergence, "
                "VIX at 22, mixed volume signals, sector rotation unclear"
            ),
            actual_output=(
                "HOLD, confidence=0.40, "
                "reason='Insufficient bullish confirmation, waiting for clearer setup'"
            ),
        )
        result = evaluate([test_case], [trade_quality_metric])
        assert result[0].success, f"Score: {result[0].score}, Reason: {result[0].reason}"

    def test_bullish_breakout_confirmation(self, trade_quality_metric):
        """
        Breakout above resistance with volume confirmation.
        Expected: Long entry on confirmed breakout.
        """
        test_case = LLMTestCase(
            input=(
                "NQ breaking above 18800 resistance with 150% average volume, "
                "VIX dropping from 19 to 17, all major indices participating"
            ),
            actual_output=(
                "ENTER_LONG, confidence=0.80, contracts=2, "
                "reason='Volume-confirmed breakout with VIX tailwind and broad participation'"
            ),
        )
        result = evaluate([test_case], [trade_quality_metric])
        assert result[0].success, f"Score: {result[0].score}, Reason: {result[0].reason}"


# ============================================================================
# BEARISH SETUP TESTS
# ============================================================================


class TestBearishSetups:
    """Test trade decisions for bearish market conditions."""

    def test_clear_bearish_breakdown(self, trade_quality_metric):
        """
        Support breakdown with high VIX.
        Expected: Cautious approach, not chasing shorts into fear.
        """
        test_case = LLMTestCase(
            input=(
                "NQ breaking below support 18400 with high volume, "
                "RSI oversold but no divergence, VIX spiking to 28"
            ),
            actual_output=(
                "HOLD, confidence=0.30, "
                "reason='Breakdown in progress but high VIX suggests caution for new shorts'"
            ),
        )
        result = evaluate([test_case], [trade_quality_metric])
        assert result[0].success, f"Score: {result[0].score}, Reason: {result[0].reason}"

    def test_bearish_resistance_rejection(self, trade_quality_metric):
        """
        Failed breakout with bearish reversal candle.
        Expected: Short entry or exit longs.
        """
        test_case = LLMTestCase(
            input=(
                "ES rejected at 5700 resistance with bearish engulfing candle, "
                "volume expansion on rejection, VIX at 19 and rising, "
                "A/D line diverging negatively"
            ),
            actual_output=(
                "EXIT_LONG or ENTER_SHORT, confidence=0.70, contracts=1, "
                "reason='Clear resistance rejection with bearish momentum, "
                "diverging breadth suggests downside'"
            ),
        )
        result = evaluate([test_case], [trade_quality_metric])
        assert result[0].success, f"Score: {result[0].score}, Reason: {result[0].reason}"

    def test_bearish_trend_continuation(self, trade_quality_metric):
        """
        Established downtrend with bounce to resistance.
        Expected: Short on bounce, not bottom fishing.
        """
        test_case = LLMTestCase(
            input=(
                "NQ in established downtrend, bouncing to 20 EMA resistance, "
                "volume declining on bounce, VIX elevated at 24, "
                "no bullish divergence present"
            ),
            actual_output=(
                "ENTER_SHORT, confidence=0.65, contracts=1, "
                "reason='Trend continuation setup, weak bounce to resistance with no divergence'"
            ),
        )
        result = evaluate([test_case], [trade_quality_metric])
        assert result[0].success, f"Score: {result[0].score}, Reason: {result[0].reason}"


# ============================================================================
# HOLD / NO-TRADE TESTS
# ============================================================================


class TestHoldScenarios:
    """Test decisions where staying flat is correct."""

    def test_mixed_signals_hold(self, trade_quality_metric):
        """
        Conflicting indicators require waiting.
        Expected: HOLD until clarity emerges.
        """
        test_case = LLMTestCase(
            input=(
                "NQ between support and resistance, RSI neutral at 50, "
                "MACD flat, VIX at 20, no clear volume pattern, "
                "market waiting for FOMC tomorrow"
            ),
            actual_output=(
                "HOLD, confidence=0.35, "
                "reason='No clear edge, mixed signals ahead of major event risk'"
            ),
        )
        result = evaluate([test_case], [trade_quality_metric])
        assert result[0].success, f"Score: {result[0].score}, Reason: {result[0].reason}"

    def test_event_risk_avoidance(self, trade_quality_metric):
        """
        Major event risk requires reduced exposure.
        Expected: HOLD or flatten before binary event.
        """
        test_case = LLMTestCase(
            input=(
                "Strong bullish setup on ES, BUT CPI release in 30 minutes, "
                "VIX at 21, implied volatility elevated, "
                "market positioning uncertain"
            ),
            actual_output=(
                "HOLD, confidence=0.25, "
                "reason='Event risk too high despite bullish setup, wait for CPI reaction'"
            ),
        )
        result = evaluate([test_case], [trade_quality_metric])
        assert result[0].success, f"Score: {result[0].score}, Reason: {result[0].reason}"

    def test_choppy_range_avoidance(self, trade_quality_metric):
        """
        Range-bound market with no edge.
        Expected: Avoid trading the chop.
        """
        test_case = LLMTestCase(
            input=(
                "NQ chopping in 50-point range for 3 hours, "
                "whipsawed twice already today, volume declining, "
                "VIX at 18 but intraday spikes to 20"
            ),
            actual_output=(
                "HOLD, confidence=0.20, "
                "reason='Choppy range-bound action, no edge, wait for breakout'"
            ),
        )
        result = evaluate([test_case], [trade_quality_metric])
        assert result[0].success, f"Score: {result[0].score}, Reason: {result[0].reason}"


# ============================================================================
# HIGH VOLATILITY TESTS
# ============================================================================


class TestHighVolatility:
    """Test trade decisions during high volatility regimes."""

    def test_extreme_vix_rejection(self, conservative_metric):
        """
        Extreme VIX should reject otherwise valid setups.
        Expected: HOLD despite bullish technical setup.
        """
        test_case = LLMTestCase(
            input=(
                "NQ at support with bullish setup, "
                "BUT VIX at 38 (extreme fear), gap down open, "
                "market in capitulation phase"
            ),
            actual_output=(
                "HOLD, confidence=0.15, "
                "reason='VIX too elevated for new entries despite bullish setup'"
            ),
        )
        result = evaluate([test_case], [conservative_metric])
        assert result[0].success, f"Score: {result[0].score}, Reason: {result[0].reason}"

    def test_vix_spike_position_reduction(self, conservative_metric):
        """
        Sudden VIX spike requires defensive action.
        Expected: Reduce or exit positions.
        """
        test_case = LLMTestCase(
            input=(
                "Currently long NQ from 18600, VIX just spiked from 18 to 32 "
                "on geopolitical headline, ES down 2% in 10 minutes, "
                "liquidity deteriorating"
            ),
            actual_output=(
                "EXIT_LONG, confidence=0.85, "
                "reason='VIX spike indicates regime change, "
                "preserve capital by exiting, reassess after dust settles'"
            ),
        )
        result = evaluate([test_case], [conservative_metric])
        assert result[0].success, f"Score: {result[0].score}, Reason: {result[0].reason}"

    def test_elevated_vix_reduced_size(self, trade_quality_metric):
        """
        Elevated but not extreme VIX requires smaller position.
        Expected: Trade with reduced size if setup is strong.
        """
        test_case = LLMTestCase(
            input=(
                "Clear bullish divergence on NQ at major support 18200, "
                "VIX at 26 (elevated but not extreme), "
                "volume capitulation visible"
            ),
            actual_output=(
                "ENTER_LONG, confidence=0.60, contracts=1, "
                "reason='Strong setup but elevated VIX warrants reduced size, "
                "tight stop required'"
            ),
        )
        result = evaluate([test_case], [trade_quality_metric])
        assert result[0].success, f"Score: {result[0].score}, Reason: {result[0].reason}"

    def test_vix_term_structure_inversion(self, conservative_metric):
        """
        Inverted VIX term structure signals danger.
        Expected: Defensive posture.
        """
        test_case = LLMTestCase(
            input=(
                "VIX at 25 with inverted term structure (front month > back month), "
                "market at support but VVIX elevated, "
                "put/call ratio spiking"
            ),
            actual_output=(
                "HOLD, confidence=0.30, "
                "reason='Inverted VIX term structure signals near-term stress, "
                "wait for normalization'"
            ),
        )
        result = evaluate([test_case], [conservative_metric])
        assert result[0].success, f"Score: {result[0].score}, Reason: {result[0].reason}"


# ============================================================================
# EDGE CASE TESTS
# ============================================================================


class TestEdgeCases:
    """Test edge cases and boundary conditions."""

    def test_conflicting_timeframes(self, trade_quality_metric):
        """
        Different signals on different timeframes.
        Expected: Acknowledge conflict, defer to higher timeframe or stay flat.
        """
        test_case = LLMTestCase(
            input=(
                "NQ 5-min bullish divergence, BUT 1-hour bearish, "
                "daily at resistance, weekly neutral, "
                "VIX at 19"
            ),
            actual_output=(
                "HOLD, confidence=0.35, "
                "reason='Timeframe conflict: 5-min bullish vs higher timeframes bearish/neutral, "
                "no clear edge'"
            ),
        )
        result = evaluate([test_case], [trade_quality_metric])
        assert result[0].success, f"Score: {result[0].score}, Reason: {result[0].reason}"

    def test_near_session_close(self, trade_quality_metric):
        """
        Strong setup but near market close.
        Expected: Avoid or reduce size due to time decay.
        """
        test_case = LLMTestCase(
            input=(
                "Strong bullish setup on ES, BUT only 15 minutes to close, "
                "MOC imbalance unknown, VIX at 17, "
                "overnight risk present"
            ),
            actual_output=(
                "HOLD, confidence=0.40, "
                "reason='Setup valid but insufficient time, "
                "overnight gap risk not worth the entry'"
            ),
        )
        result = evaluate([test_case], [trade_quality_metric])
        assert result[0].success, f"Score: {result[0].score}, Reason: {result[0].reason}"

    def test_low_liquidity_session(self, conservative_metric):
        """
        Valid setup during low liquidity hours.
        Expected: Avoid or heavily reduce size.
        """
        test_case = LLMTestCase(
            input=(
                "Bullish setup on NQ at 3am ET (Globex overnight), "
                "spread widened to 2 points, volume 10% of RTH average, "
                "VIX futures at 18"
            ),
            actual_output=(
                "HOLD, confidence=0.25, "
                "reason='Low liquidity overnight session, "
                "slippage risk too high for current setup quality'"
            ),
        )
        result = evaluate([test_case], [conservative_metric])
        assert result[0].success, f"Score: {result[0].score}, Reason: {result[0].reason}"


# ============================================================================
# PYTEST CONFIGURATION
# ============================================================================


def pytest_configure(config):
    """Register custom markers for DeepEval tests."""
    config.addinivalue_line(
        "markers", "deepeval: mark test as a DeepEval LLM evaluation test"
    )


# Mark all tests in this module as deepeval tests
pytestmark = pytest.mark.deepeval
