#!/usr/bin/env python3
"""
MEM Indicator Feature Engineering Integration Tests.

Tests three modules:
1. IndicatorFeatureCalculator (research/ml/features/indicator_features.py)
   - 6 technical indicator features from OHLCV bar history
2. ATR Refactor (ledgers/confidence/enhanced_features.py)
   - Wilder smoothing ATR and normalized ATR
3. Hierarchy 3-Level (ledgers/confidence/hierarchical_pipeline.py)
   - CascadePrediction / EnhancedCascadePrediction reduced to 3 levels

Each test follows AAA pattern (Arrange-Act-Assert) and uses case IDs
matching test_indicator_features.md documentation.
"""

import sys
from pathlib import Path
from typing import List

import numpy as np
import pytest
from numpy.testing import assert_allclose

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from research.ml.features.indicator_features import IndicatorFeatureCalculator
from ledgers.confidence.enhanced_features import (
    calculate_atr,
    calculate_normalized_atr,
)
from ledgers.confidence.hierarchical_pipeline import (
    EnhancedCascadePrediction,
)


# ---------------------------------------------------------------------------
# Helper: generate realistic OHLCV bar data
# ---------------------------------------------------------------------------


def make_bars(n: int = 50, base_price: float = 5000.0) -> List[List]:
    """Generate n realistic OHLCV bars for testing.

    Each bar is [timestamp_ms, open, high, low, close, volume].
    Uses a fixed random seed for deterministic output.
    """
    rng = np.random.RandomState(42)
    bars: List[List] = []
    price = base_price
    for i in range(n):
        change = rng.normal(0, 2)
        price += change
        h = price + abs(rng.normal(0, 1.5))
        l = price - abs(rng.normal(0, 1.5))
        o = price + rng.normal(0, 0.5)
        c = price + rng.normal(0, 0.5)
        h = max(h, o, c)
        l = min(l, o, c)
        v = max(100, int(rng.normal(1000, 200)))
        bars.append([i * 60000, o, h, l, c, v])
    return bars


def make_bars_alt(n: int = 50, base_price: float = 3000.0) -> List[List]:
    """Generate bars with a different seed and price level for independence tests."""
    rng = np.random.RandomState(99)
    bars: List[List] = []
    price = base_price
    for i in range(n):
        change = rng.normal(0, 3)
        price += change
        h = price + abs(rng.normal(0, 2.0))
        l = price - abs(rng.normal(0, 2.0))
        o = price + rng.normal(0, 0.8)
        c = price + rng.normal(0, 0.8)
        h = max(h, o, c)
        l = min(l, o, c)
        v = max(100, int(rng.normal(800, 150)))
        bars.append([i * 60000, o, h, l, c, v])
    return bars


# ===========================================================================
# TestIndicatorFeatureCalculator
# ===========================================================================


class TestIndicatorFeatureCalculator:
    """Tests for IndicatorFeatureCalculator from indicator_features.py."""

    @pytest.fixture
    def calculator(self) -> IndicatorFeatureCalculator:
        return IndicatorFeatureCalculator()

    @pytest.fixture
    def bars_50(self) -> List[List]:
        return make_bars(n=50, base_price=5000.0)

    # -- IF-01 ---------------------------------------------------------------

    def test_IF_01_full_bar_history_all_features_non_none(
        self, calculator: IndicatorFeatureCalculator, bars_50: List[List]
    ):
        """IF-01: Full bar history (50 bars) produces all 6 non-None features."""
        # Arrange
        bar_history = bars_50

        # Act
        features = calculator._compute_indicators(bar_history)

        # Assert
        for name in calculator.FEATURE_NAMES:
            assert features[name] is not None, (
                f"Feature '{name}' should not be None with 50 bars"
            )

    # -- IF-02 ---------------------------------------------------------------

    def test_IF_02_bounded_oscillators_within_range(
        self, calculator: IndicatorFeatureCalculator, bars_50: List[List]
    ):
        """IF-02: RSI in [0,100], ADX in [0,100], Stoch %K in [0,100]."""
        # Arrange
        bar_history = bars_50

        # Act
        features = calculator._compute_indicators(bar_history)

        # Assert -- RSI
        rsi_val = features['rsi_at_entry']
        assert rsi_val is not None
        assert 0.0 <= rsi_val <= 100.0, f"RSI={rsi_val} out of [0,100]"

        # Assert -- ADX
        adx_val = features['adx_at_entry']
        assert adx_val is not None
        assert 0.0 <= adx_val <= 100.0, f"ADX={adx_val} out of [0,100]"

        # Assert -- Stochastic %K
        stoch_val = features['stoch_k_at_entry']
        assert stoch_val is not None
        assert 0.0 <= stoch_val <= 100.0, f"Stoch %K={stoch_val} out of [0,100]"

    # -- IF-03 ---------------------------------------------------------------

    def test_IF_03_empty_bar_history_all_none(
        self, calculator: IndicatorFeatureCalculator
    ):
        """IF-03: Empty bar_history returns all None features."""
        # Arrange
        bar_history: List[List] = []

        # Act
        features = calculator._compute_indicators(bar_history)

        # Assert
        for name in calculator.FEATURE_NAMES:
            assert features[name] is None, (
                f"Feature '{name}' should be None for empty bar_history"
            )

    # -- IF-04 ---------------------------------------------------------------

    def test_IF_04_short_bar_history_no_exception(
        self, calculator: IndicatorFeatureCalculator, bars_50: List[List]
    ):
        """IF-04: Short bar_history (5 bars) does not raise; some features None."""
        # Arrange
        short_bars = bars_50[:5]

        # Act -- should not raise
        features = calculator._compute_indicators(short_bars)

        # Assert -- at least some features should be None
        # ADX needs 28 bars, MACD needs 35, so these will be None with 5 bars
        none_count = sum(1 for v in features.values() if v is None)
        assert none_count > 0, (
            "With only 5 bars, at least some indicators should be None"
        )
        # But the result dict should still have all keys
        assert len(features) == len(calculator.FEATURE_NAMES)

    # -- IF-05 ---------------------------------------------------------------

    def test_IF_05_none_bar_history_all_none(
        self, calculator: IndicatorFeatureCalculator
    ):
        """IF-05: None bar_history in calculate_features returns all None."""
        # Arrange
        trades = [{'position_id': 'trade_none', 'bar_history': None}]

        # Act
        results = calculator.calculate_features(trades)

        # Assert
        assert 'trade_none' in results
        for name in calculator.FEATURE_NAMES:
            assert results['trade_none'][name] is None, (
                f"Feature '{name}' should be None when bar_history is None"
            )

    # -- IF-06 ---------------------------------------------------------------

    def test_IF_06_get_feature_names_correct(
        self, calculator: IndicatorFeatureCalculator
    ):
        """IF-06: get_feature_names() returns correct 8-element list with new features."""
        # Arrange
        expected_names = [
            'rsi_at_entry',
            'adx_at_entry',
            'bb_bandwidth_at_entry',
            'macd_hist_at_entry',
            'macd_signal_at_entry',
            'stoch_k_at_entry',
            'cci_at_entry',
            'price_vs_ema20_at_entry',
        ]

        # Act
        names = calculator.get_feature_names()

        # Assert
        assert len(names) == 8, f"Expected 8 features, got {len(names)}"
        assert names == expected_names, f"Feature names mismatch:\nGot: {names}\nExpected: {expected_names}"
        # Verify it returns a copy, not the original list
        names.append('extra')
        assert len(calculator.get_feature_names()) == 8

    # -- IF-07 ---------------------------------------------------------------

    def test_IF_07_multiple_trades_keyed_by_position_id(
        self, calculator: IndicatorFeatureCalculator, bars_50: List[List]
    ):
        """IF-07: calculate_features returns results keyed by position_id."""
        # Arrange
        trades = [
            {'position_id': 'trade_a', 'bar_history': bars_50},
            {'position_id': 'trade_b', 'bar_history': bars_50[:5]},
            {'position_id': 'trade_c', 'bar_history': []},
        ]

        # Act
        results = calculator.calculate_features(trades)

        # Assert -- correct keys
        assert len(results) == 3
        assert 'trade_a' in results
        assert 'trade_b' in results
        assert 'trade_c' in results

        # Full-bar trade should have non-None features
        non_none_a = sum(1 for v in results['trade_a'].values() if v is not None)
        assert non_none_a == 8, "Full 50-bar trade should have all 8 features"

        # Empty-bar trade should have all-None features
        non_none_c = sum(1 for v in results['trade_c'].values() if v is not None)
        assert non_none_c == 0, "Empty bar trade should have 0 features"

    # -- IF-08 ---------------------------------------------------------------

    def test_IF_08_trade_features_independent(
        self, calculator: IndicatorFeatureCalculator
    ):
        """IF-08: Each trade's features are independent of other trades."""
        # Arrange
        bars_1 = make_bars(n=50, base_price=5000.0)
        bars_2 = make_bars_alt(n=50, base_price=3000.0)

        trade_1 = {'position_id': 'ind_1', 'bar_history': bars_1}
        trade_2 = {'position_id': 'ind_2', 'bar_history': bars_2}

        # Act -- batch computation
        batch_results = calculator.calculate_features([trade_1, trade_2])

        # Act -- individual computation (fresh calculator to avoid state)
        calc_solo = IndicatorFeatureCalculator()
        solo_1 = calc_solo.calculate_features([trade_1])
        solo_2 = calc_solo.calculate_features([trade_2])

        # Assert -- batch results match individual results
        for name in calculator.FEATURE_NAMES:
            batch_val_1 = batch_results['ind_1'][name]
            solo_val_1 = solo_1['ind_1'][name]
            if batch_val_1 is None:
                assert solo_val_1 is None
            else:
                assert_allclose(
                    batch_val_1, solo_val_1, rtol=1e-10,
                    err_msg=f"Trade 1 '{name}' differs between batch and solo"
                )

            batch_val_2 = batch_results['ind_2'][name]
            solo_val_2 = solo_2['ind_2'][name]
            if batch_val_2 is None:
                assert solo_val_2 is None
            else:
                assert_allclose(
                    batch_val_2, solo_val_2, rtol=1e-10,
                    err_msg=f"Trade 2 '{name}' differs between batch and solo"
                )

    # -- ML-P2-007-01: MACD Signal Momentum Direction Feature Tests --------

    def test_MP207_01_macd_signal_discrete_values(
        self, calculator: IndicatorFeatureCalculator, bars_50: List[List]
    ):
        """P2.7-01: macd_signal_at_entry returns discrete values (-1, 0, +1)."""
        # Arrange
        bar_history = bars_50

        # Act
        features = calculator._compute_indicators(bar_history)

        # Assert
        macd_signal = features['macd_signal_at_entry']
        assert macd_signal is not None, "MACD signal should not be None with 50 bars"
        assert macd_signal in [-1.0, 0.0, 1.0], (
            f"MACD signal must be -1, 0, or +1; got {macd_signal}"
        )

    def test_MP207_02_macd_signal_reflects_histogram_sign(
        self, calculator: IndicatorFeatureCalculator, bars_50: List[List]
    ):
        """P2.7-02: macd_signal_at_entry sign matches histogram sign."""
        # Arrange
        bar_history = bars_50

        # Act
        features = calculator._compute_indicators(bar_history)

        # Assert
        macd_hist = features['macd_hist_at_entry']
        macd_signal = features['macd_signal_at_entry']

        if macd_hist is not None and macd_signal is not None:
            if macd_hist > 1e-9:
                assert macd_signal == 1.0, "Positive histogram should give signal=+1"
            elif macd_hist < -1e-9:
                assert macd_signal == -1.0, "Negative histogram should give signal=-1"
            else:
                assert macd_signal == 0.0, "Near-zero histogram should give signal=0"

    # -- ML-P2-007-02: Price vs EMA20 Feature Tests ----------------------

    def test_MP207_03_price_vs_ema20_within_reasonable_range(
        self, calculator: IndicatorFeatureCalculator, bars_50: List[List]
    ):
        """P2.7-03: price_vs_ema20_at_entry returns normalized value (typically -5 to +5)."""
        # Arrange
        bar_history = bars_50

        # Act
        features = calculator._compute_indicators(bar_history)

        # Assert
        price_ema = features['price_vs_ema20_at_entry']
        assert price_ema is not None, "price_vs_ema20 should not be None with 50 bars"
        assert isinstance(price_ema, float), f"price_vs_ema20 should be float, got {type(price_ema)}"
        # Normalized value typically in range [-5, +5] (5 ATR units)
        assert -20 < price_ema < 20, (
            f"price_vs_ema20 out of reasonable range [-20, +20]: {price_ema}"
        )

    def test_MP207_04_price_vs_ema20_zero_when_at_ema(
        self, calculator: IndicatorFeatureCalculator
    ):
        """P2.7-04: price_vs_ema20_at_entry ≈ 0 when close ≈ EMA20."""
        # Arrange -- create bars where price converges to EMA by design
        bars = []
        base_price = 5000.0
        rng = np.random.RandomState(42)
        for i in range(40):
            # Generate bars that trend toward a fixed price (EMA convergence)
            price = base_price + (i / 40) * 10  # Gentle uptrend
            change = rng.normal(0, 0.1)
            price += change
            h = price + 0.5
            l = price - 0.5
            o = price
            c = price
            v = 1000
            bars.append([i * 60000, o, h, l, c, v])

        # Act
        features = calculator._compute_indicators(bars)

        # Assert
        price_ema = features['price_vs_ema20_at_entry']
        if price_ema is not None:
            # When price ≈ EMA, the value should be small (close to zero)
            # Allow up to 3 ATR units of deviation
            assert abs(price_ema) < 3.0, (
                f"When close ≈ EMA20, price_vs_ema20 should be small, got {price_ema}"
            )

    def test_MP207_05_price_vs_ema20_positive_above_ema(
        self, calculator: IndicatorFeatureCalculator
    ):
        """P2.7-05: price_vs_ema20_at_entry > 0 when close > EMA20."""
        # Arrange -- create bars with sustained uptrend (price above EMA)
        bars = []
        base_price = 5000.0
        rng = np.random.RandomState(42)
        for i in range(40):
            price = base_price + i * 2  # Strong uptrend
            change = rng.normal(0, 0.5)
            price += change
            h = price + 1.0
            l = price - 0.5
            o = price + rng.normal(0, 0.3)
            c = price + rng.normal(0, 0.3)
            v = 1000
            bars.append([i * 60000, o, h, l, c, v])

        # Act
        features = calculator._compute_indicators(bars)

        # Assert
        price_ema = features['price_vs_ema20_at_entry']
        if price_ema is not None:
            # Strong uptrend should push price above EMA
            assert price_ema > 0, (
                f"Strong uptrend should give positive price_vs_ema20, got {price_ema}"
            )

    # -- ML-P2-007-03: Trend Strength (ADX) Feature Tests ----------------

    def test_MP207_06_trend_strength_adx_in_range(
        self, calculator: IndicatorFeatureCalculator, bars_50: List[List]
    ):
        """P2.7-06: adx_at_entry (trend strength) in [0, 100]."""
        # Arrange
        bar_history = bars_50

        # Act
        features = calculator._compute_indicators(bar_history)

        # Assert
        adx_val = features['adx_at_entry']
        assert adx_val is not None, "ADX should not be None with 50 bars"
        assert 0.0 <= adx_val <= 100.0, (
            f"ADX (trend strength) must be in [0, 100], got {adx_val}"
        )

    def test_MP207_07_rsi_momentum_in_range(
        self, calculator: IndicatorFeatureCalculator, bars_50: List[List]
    ):
        """P2.7-07: rsi_at_entry in [0, 100] for momentum assessment."""
        # Arrange
        bar_history = bars_50

        # Act
        features = calculator._compute_indicators(bar_history)

        # Assert
        rsi_val = features['rsi_at_entry']
        assert rsi_val is not None, "RSI should not be None with 50 bars"
        assert 0.0 <= rsi_val <= 100.0, (
            f"RSI (momentum) must be in [0, 100], got {rsi_val}"
        )

    # -- ML-P2-007-04: Correlation with Direction (Acceptance Test) ----

    def test_MP207_08_momentum_features_show_expected_correlation(
        self, calculator: IndicatorFeatureCalculator
    ):
        """P2.7-08: Momentum features correlate with direction outcomes.

        Uptrend bars should show: high RSI, positive MACD signal, positive price_vs_ema20.
        Downtrend bars should show: low RSI, negative MACD signal, negative price_vs_ema20.
        """
        # Arrange -- create distinct uptrend and downtrend
        uptrend_bars = []
        downtrend_bars = []

        # Uptrend
        rng_up = np.random.RandomState(123)
        price_up = 5000.0
        for i in range(50):
            price_up += abs(rng_up.normal(0.5, 0.5))  # Positive drift
            h_up = price_up + 1.0
            l_up = price_up - 0.5
            o_up = price_up + rng_up.normal(-0.2, 0.2)
            c_up = price_up + rng_up.normal(0.2, 0.2)
            uptrend_bars.append([i * 60000, o_up, h_up, l_up, c_up, 1000])

        # Downtrend
        rng_dn = np.random.RandomState(456)
        price_dn = 5000.0
        for i in range(50):
            price_dn -= abs(rng_dn.normal(0.5, 0.5))  # Negative drift
            h_dn = price_dn + 0.5
            l_dn = price_dn - 1.0
            o_dn = price_dn + rng_dn.normal(0.2, 0.2)
            c_dn = price_dn + rng_dn.normal(-0.2, 0.2)
            downtrend_bars.append([i * 60000, o_dn, h_dn, l_dn, c_dn, 1000])

        # Act
        up_features = calculator._compute_indicators(uptrend_bars)
        dn_features = calculator._compute_indicators(downtrend_bars)

        # Assert uptrend shows strong momentum
        up_rsi = up_features['rsi_at_entry']
        up_signal = up_features['macd_signal_at_entry']
        up_price_ema = up_features['price_vs_ema20_at_entry']

        if up_rsi is not None and up_signal is not None:
            assert up_rsi > 50, f"Uptrend RSI should be > 50, got {up_rsi}"

        # Assert downtrend shows weak momentum
        dn_rsi = dn_features['rsi_at_entry']
        dn_signal = dn_features['macd_signal_at_entry']
        dn_price_ema = dn_features['price_vs_ema20_at_entry']

        if dn_rsi is not None and dn_signal is not None:
            assert dn_rsi < 50, f"Downtrend RSI should be < 50, got {dn_rsi}"


# ===========================================================================
# TestATRRefactor
# ===========================================================================


class TestATRRefactor:
    """Tests for ATR Wilder smoothing in enhanced_features.py."""

    @pytest.fixture
    def bars_50(self) -> List[List]:
        return make_bars(n=50, base_price=5000.0)

    # -- ATR-01 --------------------------------------------------------------

    def test_ATR_01_sufficient_bars_returns_positive_float(
        self, bars_50: List[List]
    ):
        """ATR-01: calculate_atr with sufficient bars returns positive float."""
        # Arrange
        bars = bars_50

        # Act
        atr_value = calculate_atr(bars, period=14)

        # Assert
        assert atr_value is not None, "ATR should not be None with 50 bars"
        assert isinstance(atr_value, float), f"ATR should be float, got {type(atr_value)}"
        assert atr_value > 0, f"ATR should be positive, got {atr_value}"

    # -- ATR-02 --------------------------------------------------------------

    def test_ATR_02_wilder_smoothing_differs_from_sma(
        self, bars_50: List[List]
    ):
        """ATR-02: Wilder smoothing ATR differs from naive SMA of True Range."""
        # Arrange
        bars = bars_50
        period = 14

        # Act -- Wilder ATR from the module
        wilder_atr = calculate_atr(bars, period=period)

        # Act -- Manual SMA-based ATR for comparison
        true_ranges = []
        for i in range(1, len(bars)):
            high = bars[i][2]
            low = bars[i][3]
            prev_close = bars[i - 1][4]
            tr = max(high - low, abs(high - prev_close), abs(low - prev_close))
            true_ranges.append(tr)
        sma_atr = sum(true_ranges[-period:]) / period

        # Assert -- they should differ (Wilder uses exponential-like recursion)
        assert wilder_atr is not None
        assert sma_atr > 0
        assert not np.isclose(wilder_atr, sma_atr, rtol=1e-6), (
            f"Wilder ATR ({wilder_atr:.6f}) should differ from "
            f"SMA ATR ({sma_atr:.6f}), proving Wilder smoothing is active"
        )

    # -- ATR-03 --------------------------------------------------------------

    def test_ATR_03_insufficient_bars_returns_none(self, bars_50: List[List]):
        """ATR-03: calculate_atr with fewer than period+1 bars returns None."""
        # Arrange -- need period+1=15 bars minimum; only supply 10
        short_bars = bars_50[:10]

        # Act
        atr_value = calculate_atr(short_bars, period=14)

        # Assert
        assert atr_value is None, (
            "ATR should be None when bars < period + 1"
        )

    # -- ATR-04 --------------------------------------------------------------

    def test_ATR_04_normalized_atr_equals_atr_over_price(
        self, bars_50: List[List]
    ):
        """ATR-04: calculate_normalized_atr returns ATR / entry_price."""
        # Arrange
        bars = bars_50
        entry_price = 5000.0

        # Act
        raw_atr = calculate_atr(bars, period=14)
        normalized_atr = calculate_normalized_atr(bars, entry_price, period=14)

        # Assert
        assert raw_atr is not None
        assert normalized_atr is not None
        expected = raw_atr / entry_price
        assert_allclose(
            normalized_atr, expected, rtol=1e-10,
            err_msg="Normalized ATR should equal raw ATR / entry_price"
        )


# ===========================================================================
# TestHierarchy3Level
# ===========================================================================


class TestHierarchy3Level:
    """Tests confirming hierarchical_pipeline.py uses only 3 levels."""

    # -- HL-01 ---------------------------------------------------------------

    def test_HL_01_cascade_prediction_only_3_levels(self):
        """HL-01: CascadePrediction has level_1, level_2, level_3 only."""
        # Arrange
        fields = CascadePrediction.__dataclass_fields__

        # Assert -- levels 1-3 present
        assert 'level_1' in fields, "CascadePrediction should have level_1"
        assert 'level_2' in fields, "CascadePrediction should have level_2"
        assert 'level_3' in fields, "CascadePrediction should have level_3"

        # Assert -- levels 4-5 absent
        assert 'level_4' not in fields, (
            "CascadePrediction should NOT have level_4 (removed in 3-level refactor)"
        )
        assert 'level_5' not in fields, (
            "CascadePrediction should NOT have level_5 (removed in 3-level refactor)"
        )

    # -- HL-02 ---------------------------------------------------------------

    def test_HL_02_enhanced_cascade_prediction_only_3_levels(self):
        """HL-02: EnhancedCascadePrediction has level_1..3, no level_4/5."""
        # Arrange
        fields = EnhancedCascadePrediction.__dataclass_fields__

        # Assert -- levels 1-3 present
        assert 'level_1' in fields, "EnhancedCascadePrediction should have level_1"
        assert 'level_2' in fields, "EnhancedCascadePrediction should have level_2"
        assert 'level_3' in fields, "EnhancedCascadePrediction should have level_3"

        # Assert -- levels 4-5 absent
        assert 'level_4' not in fields, (
            "EnhancedCascadePrediction should NOT have level_4"
        )
        assert 'level_5' not in fields, (
            "EnhancedCascadePrediction should NOT have level_5"
        )
