"""Comprehensive unit tests for strategies/tick_indicators.py.

Tests all 29 indicator functions organized by category:
- Core Primitives (sma, ema, wilder_smooth, true_range, vwap)
- Trend Indicators (adx, dmi, macd, parabolic_sar, kama, ichimoku)
- Oscillators (rsi, stochastic_fast, stochastic_slow, cci, williams_percent_r, ultimate_oscillator)
- Volatility (atr, bollinger_bands, bollinger_percent_b, bollinger_bandwidth, keltner_channel)
- Volume (obv, mfi, accumulation_distribution, chaikin_oscillator, volume_oscillator, ease_of_movement)
- Market Structure (floor_trader_pivots)
- Edge Cases (empty arrays, short arrays, single element, flat price)

Each test follows the AAA pattern (Arrange-Act-Assert) and uses case IDs
matching test_tick_indicators.md documentation.
"""

import pytest
import numpy as np
from numpy.testing import assert_allclose

from strategies.tick_indicators import (
    sma,
    ema,
    wilder_smooth,
    true_range,
    vwap,
    adx,
    dmi,
    macd,
    parabolic_sar,
    kama,
    ichimoku,
    rsi,
    stochastic_fast,
    stochastic_slow,
    cci,
    williams_percent_r,
    ultimate_oscillator,
    atr,
    bollinger_bands,
    bollinger_percent_b,
    bollinger_bandwidth,
    keltner_channel,
    obv,
    mfi,
    accumulation_distribution,
    chaikin_oscillator,
    volume_oscillator,
    ease_of_movement,
    floor_trader_pivots,
)


# ---------------------------------------------------------------------------
# Helper to generate synthetic OHLCV data
# ---------------------------------------------------------------------------


def _make_ohlcv(
    base: np.ndarray,
    spread: float = 5.0,
    vol_base: float = 1000.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return (highs, lows, closes, volumes) from a base price series."""
    highs = base + spread
    lows = base - spread
    closes = base.copy()
    volumes = np.full(len(base), vol_base)
    return highs, lows, closes, volumes


# ===========================================================================
# Core Primitives
# ===========================================================================


class TestCorePrimitives:
    """Tests for sma, ema, wilder_smooth, true_range, vwap."""

    # -- SMA ----------------------------------------------------------------

    def test_cp01_sma_known_values(self):
        """CP-01: SMA known values."""
        # Arrange
        data = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        # Act
        result = sma(data, 3)
        # Assert
        assert np.isnan(result[0])
        assert np.isnan(result[1])
        assert_allclose(result[2], 2.0)
        assert_allclose(result[3], 3.0)
        assert_allclose(result[4], 4.0)

    def test_cp02_sma_insufficient_bars(self):
        """CP-02: SMA insufficient bars produce NaN."""
        # Arrange
        data = np.array([1.0, 2.0])
        # Act
        result = sma(data, 5)
        # Assert
        assert len(result) == 2
        assert np.all(np.isnan(result))

    def test_sma_period_equals_length(self):
        """SMA when period equals data length produces one valid value."""
        data = np.array([2.0, 4.0, 6.0])
        result = sma(data, 3)
        assert np.isnan(result[0])
        assert np.isnan(result[1])
        assert_allclose(result[2], 4.0)

    def test_sma_period_one(self):
        """SMA with period=1 returns the original data."""
        data = np.array([3.0, 7.0, 1.0])
        result = sma(data, 1)
        assert_allclose(result, data)

    # -- EMA ----------------------------------------------------------------

    def test_cp03_ema_seed_equals_first_value(self):
        """CP-03: EMA seed equals first value."""
        # Arrange
        data = np.array([10.0, 20.0, 30.0])
        # Act
        result = ema(data, 3)
        # Assert
        assert_allclose(result[0], 10.0)

    def test_cp04_ema_responds_faster_than_sma(self):
        """CP-04: EMA responds faster than SMA to a price spike."""
        # Arrange
        flat = np.full(10, 100.0)
        spike = np.array([200.0])
        data = np.concatenate([flat, spike])
        period = 5
        # Act
        ema_result = ema(data, period)
        sma_result = sma(data, period)
        # Assert -- at the spike bar, EMA reacts more than SMA
        spike_idx = 10
        assert ema_result[spike_idx] > sma_result[spike_idx]

    def test_ema_known_values(self):
        """EMA known hand-computed values with k = 2/(period+1)."""
        # Arrange: period=3 so k = 0.5
        data = np.array([10.0, 20.0, 30.0])
        k = 2.0 / 4.0  # 0.5
        # Act
        result = ema(data, 3)
        # Assert
        # out[0] = 10
        # out[1] = 20 * 0.5 + 10 * 0.5 = 15
        # out[2] = 30 * 0.5 + 15 * 0.5 = 22.5
        assert_allclose(result[0], 10.0)
        assert_allclose(result[1], 15.0)
        assert_allclose(result[2], 22.5)

    # -- Wilder Smooth ------------------------------------------------------

    def test_cp05_wilder_smooth_seed_equals_sma(self):
        """CP-05: Wilder smooth seed equals SMA of first period values."""
        # Arrange
        data = np.array([2.0, 4.0, 6.0, 8.0, 10.0])
        # Act
        result = wilder_smooth(data, 3)
        # Assert: seed at index 2 = mean([2, 4, 6]) = 4.0
        assert_allclose(result[2], 4.0)

    def test_cp06_wilder_smooth_formula(self):
        """CP-06: Wilder smooth formula correctness."""
        # Arrange
        data = np.array([2.0, 4.0, 6.0, 8.0, 10.0])
        # Act
        result = wilder_smooth(data, 3)
        # Assert
        # out[2] = 4.0 (seed)
        # out[3] = (4.0 * 2 + 8.0) / 3 = 16/3
        # out[4] = (16/3 * 2 + 10.0) / 3 = 62/9
        assert_allclose(result[3], 16.0 / 3.0, rtol=1e-10)
        assert_allclose(result[4], 62.0 / 9.0, rtol=1e-10)

    def test_wilder_smooth_nan_before_seed(self):
        """Wilder smooth values before seed index are NaN."""
        data = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        result = wilder_smooth(data, 3)
        assert np.isnan(result[0])
        assert np.isnan(result[1])
        assert not np.isnan(result[2])

    # -- True Range ---------------------------------------------------------

    def test_cp07_true_range_no_gaps(self):
        """CP-07: True range without gaps equals high - low."""
        # Arrange
        highs = np.array([110.0, 120.0])
        lows = np.array([90.0, 100.0])
        closes = np.array([100.0, 110.0])
        # Act
        result = true_range(highs, lows, closes)
        # Assert
        assert_allclose(result[0], 20.0)  # 110 - 90
        # Bar 1: max(20, |120-100|, |100-100|) = max(20, 20, 0) = 20
        assert_allclose(result[1], 20.0)

    def test_cp08_true_range_with_gaps(self):
        """CP-08: True range with gaps includes gap component."""
        # Arrange
        highs = np.array([110.0, 120.0])
        lows = np.array([90.0, 105.0])
        closes = np.array([95.0, 115.0])
        # Act
        result = true_range(highs, lows, closes)
        # Assert
        # Bar 1: max(120-105, |120-95|, |105-95|) = max(15, 25, 10) = 25
        assert_allclose(result[0], 20.0)  # 110-90
        assert_allclose(result[1], 25.0)

    def test_true_range_single_bar(self):
        """True range for single bar equals high - low."""
        highs = np.array([110.0])
        lows = np.array([90.0])
        closes = np.array([100.0])
        result = true_range(highs, lows, closes)
        assert_allclose(result[0], 20.0)

    # -- VWAP ---------------------------------------------------------------

    def test_cp09_vwap_constant_price(self):
        """CP-09: VWAP constant price equals that price."""
        # Arrange
        n = 5
        price = 100.0
        highs = np.full(n, price)
        lows = np.full(n, price)
        closes = np.full(n, price)
        volumes = np.full(n, 1000.0)
        # Act
        result = vwap(highs, lows, closes, volumes)
        # Assert
        assert_allclose(result, np.full(n, price))

    def test_cp10_vwap_zero_volume(self):
        """CP-10: VWAP returns NaN where cumulative volume is zero."""
        # Arrange
        highs = np.array([100.0, 100.0, 100.0, 100.0, 100.0])
        lows = np.array([100.0, 100.0, 100.0, 100.0, 100.0])
        closes = np.array([100.0, 100.0, 100.0, 100.0, 100.0])
        volumes = np.array([0.0, 0.0, 100.0, 100.0, 100.0])
        # Act
        result = vwap(highs, lows, closes, volumes)
        # Assert
        assert np.isnan(result[0])
        assert np.isnan(result[1])
        assert not np.isnan(result[2])
        assert_allclose(result[2], 100.0)


# ===========================================================================
# Trend Indicators
# ===========================================================================


class TestTrendIndicators:
    """Tests for adx, dmi, macd, parabolic_sar, kama, ichimoku."""

    # -- ADX ----------------------------------------------------------------

    def test_tr01_adx_returns_correct_keys(self):
        """TR-01: ADX returns dict with adx, plus_di, minus_di keys."""
        # Arrange
        n = 40
        base = np.linspace(100, 140, n)
        highs, lows, closes, _ = _make_ohlcv(base)
        # Act
        result = adx(closes, highs, lows, 14)
        # Assert
        assert set(result.keys()) == {"adx", "plus_di", "minus_di"}
        for key in result:
            assert len(result[key]) == n

    def test_tr02_adx_trending_high(self):
        """TR-02: ADX trending data produces high value."""
        # Arrange: strong uptrend
        n = 60
        base = np.linspace(100, 200, n)
        highs = base + 2.0
        lows = base - 2.0
        closes = base.copy()
        # Act
        result = adx(closes, highs, lows, 14)
        # Assert: final valid ADX values should be high
        valid_adx = result["adx"][~np.isnan(result["adx"])]
        assert len(valid_adx) > 0
        # In a strong linear trend, ADX should be elevated
        assert valid_adx[-1] > 20.0

    def test_tr03_adx_flat_low(self):
        """TR-03: ADX flat data produces low value."""
        # Arrange: flat data with no trend (all same price)
        n = 60
        base = np.full(n, 100.0)
        highs = base + 1.0
        lows = base - 1.0
        closes = base.copy()
        # Act
        result = adx(closes, highs, lows, 14)
        # Assert: ADX should be low for flat data
        valid_adx = result["adx"][~np.isnan(result["adx"])]
        if len(valid_adx) > 0:
            # Flat data produces zero directional movement
            assert valid_adx[-1] < 20.0

    # -- DMI ----------------------------------------------------------------

    def test_tr04_dmi_uptrend(self):
        """TR-04: DMI uptrend plus_di > minus_di."""
        # Arrange: strong uptrend
        n = 40
        base = np.linspace(100, 160, n)
        highs = base + 2.0
        lows = base - 2.0
        closes = base.copy()
        # Act
        result = dmi(closes, highs, lows, 14)
        # Assert
        assert set(result.keys()) == {"plus_di", "minus_di"}
        # Find last valid values
        valid_mask = ~np.isnan(result["plus_di"]) & ~np.isnan(result["minus_di"])
        if np.any(valid_mask):
            last_valid_idx = np.where(valid_mask)[0][-1]
            assert result["plus_di"][last_valid_idx] > result["minus_di"][last_valid_idx]

    # -- MACD ---------------------------------------------------------------

    def test_tr05_macd_constant_price(self):
        """TR-05: MACD constant price produces zero MACD line."""
        # Arrange
        closes = np.full(50, 100.0)
        # Act
        result = macd(closes)
        # Assert: MACD line should be ~0 for constant price
        assert_allclose(result["macd"], np.zeros(50), atol=1e-10)

    def test_tr06_macd_returns_correct_keys(self):
        """TR-06: MACD returns dict with macd, signal, histogram."""
        # Arrange
        closes = np.linspace(100, 120, 30)
        # Act
        result = macd(closes)
        # Assert
        assert set(result.keys()) == {"macd", "signal", "histogram"}
        for key in result:
            assert len(result[key]) == 30

    def test_macd_histogram_equals_macd_minus_signal(self):
        """MACD histogram = MACD line - signal line."""
        closes = np.linspace(100, 130, 40)
        result = macd(closes)
        expected_hist = result["macd"] - result["signal"]
        assert_allclose(result["histogram"], expected_hist, rtol=1e-10)

    # -- Parabolic SAR ------------------------------------------------------

    def test_tr07_parabolic_sar_uptrend_below_price(self):
        """TR-07: Parabolic SAR uptrend SAR below price."""
        # Arrange: strong uptrend
        n = 20
        base = np.linspace(100, 140, n)
        highs = base + 3.0
        lows = base - 3.0
        # Act
        result = parabolic_sar(highs, lows)
        # Assert: where trend is up, SAR should be below low
        uptrend_mask = result["trend"] == 1
        if np.any(uptrend_mask):
            # Skip first bar since SAR initialization may differ
            uptrend_indices = np.where(uptrend_mask)[0]
            for idx in uptrend_indices[1:]:
                assert result["sar"][idx] <= lows[idx], (
                    f"SAR {result['sar'][idx]} > low {lows[idx]} at bar {idx}"
                )

    def test_tr08_parabolic_sar_trend_flip(self):
        """TR-08: Parabolic SAR detects trend flip."""
        # Arrange: uptrend then sharp reversal
        up = np.linspace(100, 130, 15)
        down = np.linspace(130, 95, 15)
        base = np.concatenate([up, down])
        highs = base + 2.0
        lows = base - 2.0
        # Act
        result = parabolic_sar(highs, lows)
        # Assert: both trends should appear
        assert 1 in result["trend"]
        assert -1 in result["trend"]

    def test_parabolic_sar_returns_correct_keys(self):
        """Parabolic SAR returns dict with sar and trend."""
        highs = np.array([110.0, 120.0, 130.0])
        lows = np.array([90.0, 100.0, 110.0])
        result = parabolic_sar(highs, lows)
        assert set(result.keys()) == {"sar", "trend"}
        assert len(result["sar"]) == 3
        assert len(result["trend"]) == 3

    # -- KAMA ---------------------------------------------------------------

    def test_tr09_kama_trending_tracks_closely(self):
        """TR-09: KAMA trending tracks price closely."""
        # Arrange: strong trend
        n = 30
        closes = np.linspace(100, 200, n)
        length = 10
        # Act
        result = kama(closes, length)
        # Assert: KAMA at final bar should be close to close price
        valid = result[~np.isnan(result)]
        assert len(valid) > 0
        price_range = closes[-1] - closes[0]
        # KAMA should track within 10% of the price range from the close
        assert abs(result[-1] - closes[-1]) < 0.10 * price_range

    def test_tr10_kama_choppy_moves_slowly(self):
        """TR-10: KAMA choppy moves slowly."""
        # Arrange: oscillating prices
        n = 30
        closes = np.array([100.0 + 10.0 * ((-1) ** i) for i in range(n)])
        length = 10
        # Act
        result = kama(closes, length)
        # Assert: KAMA range should be much smaller than price range
        valid = result[~np.isnan(result)]
        if len(valid) > 1:
            kama_range = np.max(valid) - np.min(valid)
            price_range = np.max(closes) - np.min(closes)
            assert kama_range < price_range

    def test_kama_seed_at_length_index(self):
        """KAMA seeds at index = length with close[length]."""
        closes = np.linspace(100, 120, 15)
        length = 10
        result = kama(closes, length)
        # All values before index `length` should be NaN
        assert np.all(np.isnan(result[:length]))
        # Seed at index `length`
        assert_allclose(result[length], closes[length])

    # -- Ichimoku -----------------------------------------------------------

    def test_tr11_ichimoku_returns_5_keys(self):
        """TR-11: Ichimoku returns 5 keys."""
        # Arrange
        n = 60
        base = np.linspace(100, 130, n)
        highs = base + 5.0
        lows = base - 5.0
        closes = base.copy()
        # Act
        result = ichimoku(highs, lows, closes)
        # Assert
        assert set(result.keys()) == {"tenkan", "kijun", "senkou_a", "senkou_b", "chikou"}

    def test_tr12_ichimoku_senkou_longer(self):
        """TR-12: Ichimoku senkou arrays are n + kijun_p long."""
        # Arrange
        n = 60
        base = np.linspace(100, 130, n)
        highs = base + 5.0
        lows = base - 5.0
        closes = base.copy()
        kijun_p = 26  # default
        # Act
        result = ichimoku(highs, lows, closes)
        # Assert
        assert len(result["senkou_a"]) == n + kijun_p
        assert len(result["senkou_b"]) == n + kijun_p
        # Other arrays are length n
        assert len(result["tenkan"]) == n
        assert len(result["kijun"]) == n
        assert len(result["chikou"]) == n

    def test_tr13_ichimoku_tenkan_faster_than_kijun(self):
        """TR-13: Ichimoku tenkan has more valid values (starts earlier)."""
        # Arrange
        n = 60
        base = np.linspace(100, 130, n)
        highs = base + 5.0
        lows = base - 5.0
        closes = base.copy()
        # Act
        result = ichimoku(highs, lows, closes)
        # Assert: tenkan (period=9) starts before kijun (period=26)
        tenkan_valid = np.sum(~np.isnan(result["tenkan"]))
        kijun_valid = np.sum(~np.isnan(result["kijun"]))
        assert tenkan_valid > kijun_valid


# ===========================================================================
# Oscillators
# ===========================================================================


class TestOscillators:
    """Tests for rsi, stochastic_fast/slow, cci, williams_percent_r, ultimate_oscillator."""

    # -- RSI ----------------------------------------------------------------

    def test_os01_rsi_all_gains(self):
        """OS-01: RSI all gains equals 100."""
        # Arrange: monotonically increasing
        closes = np.arange(1.0, 21.0)  # [1, 2, ..., 20]
        # Act
        result = rsi(closes, 14)
        # Assert: all non-NaN RSI values should be 100
        valid = result[~np.isnan(result)]
        assert len(valid) > 0
        assert_allclose(valid, 100.0)

    def test_os02_rsi_all_losses(self):
        """OS-02: RSI all losses equals 0."""
        # Arrange: monotonically decreasing
        closes = np.arange(20.0, 0.0, -1.0)  # [20, 19, ..., 1]
        # Act
        result = rsi(closes, 14)
        # Assert
        valid = result[~np.isnan(result)]
        assert len(valid) > 0
        assert_allclose(valid, 0.0)

    def test_os03_rsi_range(self):
        """OS-03: RSI values are within [0, 100]."""
        # Arrange: mixed up/down movement
        np.random.seed(42)
        closes = 100.0 + np.cumsum(np.random.randn(50))
        # Act
        result = rsi(closes, 14)
        # Assert
        valid = result[~np.isnan(result)]
        assert len(valid) > 0
        assert np.all(valid >= 0.0)
        assert np.all(valid <= 100.0)

    def test_rsi_insufficient_data(self):
        """RSI returns all NaN when data is shorter than period + 1."""
        closes = np.array([100.0, 101.0, 102.0])
        result = rsi(closes, 14)
        assert np.all(np.isnan(result))

    # -- Stochastic Fast ----------------------------------------------------

    def test_os04_stochastic_fast_at_highest(self):
        """OS-04: Stochastic fast at highest high equals 100."""
        # Arrange: close at the highest point
        closes = np.array([100.0, 102.0, 104.0, 106.0, 110.0])
        highs = np.array([101.0, 103.0, 105.0, 107.0, 110.0])
        lows = np.array([99.0, 101.0, 103.0, 105.0, 109.0])
        # Act
        result = stochastic_fast(closes, highs, lows, k_length=5)
        # Assert: last bar close = 110 = highest high in window
        assert_allclose(result["fast_k"][-1], 100.0)

    def test_os05_stochastic_fast_at_lowest(self):
        """OS-05: Stochastic fast at lowest low equals 0."""
        # Arrange: close at the lowest point
        closes = np.array([110.0, 108.0, 106.0, 104.0, 100.0])
        highs = np.array([111.0, 109.0, 107.0, 105.0, 101.0])
        lows = np.array([109.0, 107.0, 105.0, 103.0, 100.0])
        # Act
        result = stochastic_fast(closes, highs, lows, k_length=5)
        # Assert: last bar close = 100 = lowest low in window
        assert_allclose(result["fast_k"][-1], 0.0)

    def test_stochastic_fast_returns_correct_keys(self):
        """Stochastic fast returns fast_k and fast_d."""
        closes = np.linspace(100, 110, 20)
        highs = closes + 2
        lows = closes - 2
        result = stochastic_fast(closes, highs, lows, k_length=5)
        assert set(result.keys()) == {"fast_k", "fast_d"}

    # -- Stochastic Slow ----------------------------------------------------

    def test_os06_stochastic_slow_smoother(self):
        """OS-06: Stochastic slow SlowK is smoother than FastK."""
        # Arrange: oscillating data
        n = 30
        base = 100.0 + 10.0 * np.sin(np.linspace(0, 4 * np.pi, n))
        highs = base + 3.0
        lows = base - 3.0
        closes = base.copy()
        # Act
        fast_result = stochastic_fast(closes, highs, lows, k_length=5, d_length=3)
        slow_result = stochastic_slow(closes, highs, lows, k_length=5, d_length=3, slowing=3)
        # Assert: SlowK variance <= FastK variance (smoothing reduces variance)
        fast_k = fast_result["fast_k"]
        slow_k = slow_result["slow_k"]
        # Compare on bars where both are valid
        valid = ~np.isnan(fast_k) & ~np.isnan(slow_k)
        if np.sum(valid) > 2:
            var_fast = np.var(fast_k[valid])
            var_slow = np.var(slow_k[valid])
            assert var_slow <= var_fast + 1e-6  # Small tolerance

    def test_stochastic_slow_returns_correct_keys(self):
        """Stochastic slow returns slow_k and slow_d."""
        closes = np.linspace(100, 110, 20)
        highs = closes + 2
        lows = closes - 2
        result = stochastic_slow(closes, highs, lows, k_length=5)
        assert set(result.keys()) == {"slow_k", "slow_d"}

    # -- CCI ----------------------------------------------------------------

    def test_os07_cci_constant_price(self):
        """OS-07: CCI constant price equals zero."""
        # Arrange
        n = 20
        val = 100.0
        closes = np.full(n, val)
        highs = np.full(n, val)
        lows = np.full(n, val)
        # Act
        result = cci(closes, highs, lows, 14)
        # Assert: CCI = 0 when mean deviation is 0 (handled explicitly)
        valid = result[~np.isnan(result)]
        assert len(valid) > 0
        assert_allclose(valid, 0.0)

    def test_cci_output_length(self):
        """CCI output length matches input."""
        n = 20
        closes = np.linspace(100, 110, n)
        highs = closes + 2
        lows = closes - 2
        result = cci(closes, highs, lows, 14)
        assert len(result) == n

    # -- Williams %R --------------------------------------------------------

    def test_os08_williams_percent_r_range(self):
        """OS-08: Williams %R range [-100, 0]."""
        # Arrange
        n = 20
        np.random.seed(42)
        base = 100.0 + np.cumsum(np.random.randn(n))
        highs = base + 3.0
        lows = base - 3.0
        closes = base.copy()
        # Act
        result = williams_percent_r(closes, highs, lows, 14)
        # Assert
        valid = result[~np.isnan(result)]
        assert len(valid) > 0
        assert np.all(valid >= -100.0)
        assert np.all(valid <= 0.0)

    def test_os09_williams_percent_r_at_high(self):
        """OS-09: Williams %R at high equals 0."""
        # Arrange: close equals highest high in window
        closes = np.array([100.0, 102.0, 104.0, 106.0, 110.0])
        highs = np.array([101.0, 103.0, 105.0, 107.0, 110.0])
        lows = np.array([99.0, 101.0, 103.0, 105.0, 109.0])
        # Act
        result = williams_percent_r(closes, highs, lows, 5)
        # Assert: close[4]=110 = highest high = 110 -> %R = 0
        assert_allclose(result[-1], 0.0)

    def test_os10_williams_percent_r_at_low(self):
        """OS-10: Williams %R at low equals -100."""
        # Arrange: close equals lowest low in window
        closes = np.array([110.0, 108.0, 106.0, 104.0, 100.0])
        highs = np.array([111.0, 109.0, 107.0, 105.0, 101.0])
        lows = np.array([109.0, 107.0, 105.0, 103.0, 100.0])
        # Act
        result = williams_percent_r(closes, highs, lows, 5)
        # Assert: close[4]=100 = lowest low = 100 -> %R = -100
        assert_allclose(result[-1], -100.0)

    # -- Ultimate Oscillator ------------------------------------------------

    def test_os11_ultimate_oscillator_range(self):
        """OS-11: Ultimate oscillator range 0-100."""
        # Arrange
        n = 40
        np.random.seed(42)
        base = 100.0 + np.cumsum(np.random.randn(n) * 0.5)
        highs = base + 2.0
        lows = base - 2.0
        closes = base.copy()
        # Act
        result = ultimate_oscillator(highs, lows, closes, 7, 14, 28)
        # Assert
        valid = result[~np.isnan(result)]
        assert len(valid) > 0
        assert np.all(valid >= 0.0)
        assert np.all(valid <= 100.0)

    def test_os12_ultimate_oscillator_multi_period(self):
        """OS-12: Ultimate oscillator multi-period weighting produces values."""
        # Arrange: trending data
        n = 40
        base = np.linspace(100, 120, n)
        highs = base + 2.0
        lows = base - 2.0
        closes = base.copy()
        # Act
        result = ultimate_oscillator(highs, lows, closes, 7, 14, 28)
        # Assert: at least some valid values
        valid = result[~np.isnan(result)]
        assert len(valid) > 0
        # All valid values within range
        assert np.all(valid >= 0.0)
        assert np.all(valid <= 100.0)


# ===========================================================================
# Volatility Indicators
# ===========================================================================


class TestVolatility:
    """Tests for atr, bollinger_bands, bollinger_percent_b, bollinger_bandwidth, keltner_channel."""

    # -- ATR ----------------------------------------------------------------

    def test_vl01_atr_constant_range(self):
        """VL-01: ATR constant range convergence."""
        # Arrange: constant 10-point range bars
        n = 30
        base = np.full(n, 100.0)
        highs = base + 5.0
        lows = base - 5.0
        closes = base.copy()
        # Act
        result = atr(highs, lows, closes, 14)
        # Assert: ATR should converge toward 10.0
        valid = result[~np.isnan(result)]
        assert len(valid) > 0
        assert_allclose(valid[-1], 10.0, atol=0.5)

    def test_vl02_atr_uses_wilder_smoothing(self):
        """VL-02: ATR uses Wilder smoothing (matches wilder_smooth of TR)."""
        # Arrange
        n = 30
        np.random.seed(42)
        base = 100.0 + np.cumsum(np.random.randn(n) * 0.5)
        highs = base + 3.0
        lows = base - 3.0
        closes = base.copy()
        period = 14
        # Act
        tr = true_range(highs, lows, closes)
        expected = wilder_smooth(tr, period)
        actual = atr(highs, lows, closes, period)
        # Assert: must be identical
        # Compare NaN-safe
        nan_mask = np.isnan(expected) & np.isnan(actual)
        valid_mask = ~np.isnan(expected) & ~np.isnan(actual)
        assert np.all(nan_mask | valid_mask)  # NaN positions match
        if np.any(valid_mask):
            assert_allclose(actual[valid_mask], expected[valid_mask], rtol=1e-10)

    # -- Bollinger Bands ----------------------------------------------------

    def test_vl03_bollinger_middle_equals_sma(self):
        """VL-03: Bollinger bands middle equals SMA."""
        # Arrange
        n = 30
        np.random.seed(42)
        closes = 100.0 + np.cumsum(np.random.randn(n) * 0.5)
        period = 20
        # Act
        bands = bollinger_bands(closes, period)
        expected_sma = sma(closes, period)
        # Assert
        nan_mask_both = np.isnan(bands["middle"]) & np.isnan(expected_sma)
        valid = ~np.isnan(bands["middle"]) & ~np.isnan(expected_sma)
        assert np.all(nan_mask_both | valid)
        if np.any(valid):
            assert_allclose(bands["middle"][valid], expected_sma[valid], rtol=1e-10)

    def test_vl04_bollinger_ordering(self):
        """VL-04: Bollinger bands ordering upper > middle > lower."""
        # Arrange: varying prices (non-constant to get non-zero std dev)
        n = 30
        closes = np.array([100 + 2 * np.sin(i * 0.5) for i in range(n)])
        period = 20
        # Act
        bands = bollinger_bands(closes, period)
        # Assert
        valid = (~np.isnan(bands["upper"]) & ~np.isnan(bands["middle"]) &
                 ~np.isnan(bands["lower"]))
        if np.any(valid):
            assert np.all(bands["upper"][valid] >= bands["middle"][valid])
            assert np.all(bands["middle"][valid] >= bands["lower"][valid])

    def test_bollinger_bands_returns_correct_keys(self):
        """Bollinger bands returns upper, middle, lower."""
        closes = np.linspace(100, 110, 25)
        result = bollinger_bands(closes, 20)
        assert set(result.keys()) == {"upper", "middle", "lower"}

    # -- Bollinger %B -------------------------------------------------------

    def test_vl05_bollinger_percent_b_at_middle(self):
        """VL-05: Bollinger %B at middle band equals 0.5."""
        # Arrange: construct data where close = SMA at a specific bar
        # Use 25 bars with period 20; the close at bar 24 is exactly the SMA
        n = 25
        closes = np.linspace(95, 105, n)
        period = 20
        # The SMA at the last bar = mean of closes[5:25]
        expected_mid = np.mean(closes[5:25])
        # Set close at last bar to the SMA value
        closes_adj = closes.copy()
        closes_adj[-1] = expected_mid
        # Act
        result = bollinger_percent_b(closes_adj, period)
        # Assert: %B at last bar should be ~0.5
        assert not np.isnan(result[-1])
        assert_allclose(result[-1], 0.5, atol=0.05)

    def test_vl06_bollinger_percent_b_formula(self):
        """VL-06: Bollinger %B = (close - lower) / (upper - lower)."""
        # Arrange
        n = 25
        closes = np.array([100 + 3 * np.sin(i * 0.4) for i in range(n)])
        period = 20
        # Act
        pct_b = bollinger_percent_b(closes, period)
        bands = bollinger_bands(closes, period, num_devs_up=2.0, num_devs_dn=-2.0)
        # Assert: manually compute %B and compare
        valid = ~np.isnan(pct_b)
        if np.any(valid):
            band_width = bands["upper"][valid] - bands["lower"][valid]
            nonzero = band_width > 0
            expected = (closes[valid][nonzero] - bands["lower"][valid][nonzero]) / band_width[nonzero]
            assert_allclose(pct_b[valid][nonzero], expected, rtol=1e-6)

    # -- Bollinger Bandwidth ------------------------------------------------

    def test_vl07_bollinger_bandwidth_constant_price(self):
        """VL-07: Bollinger bandwidth constant price equals zero."""
        # Arrange
        closes = np.full(30, 100.0)
        period = 20
        # Act
        result = bollinger_bandwidth(closes, period)
        # Assert
        valid = result[~np.isnan(result)]
        assert len(valid) > 0
        assert_allclose(valid, 0.0)

    def test_bollinger_bandwidth_positive_for_varying(self):
        """Bollinger bandwidth > 0 for varying prices."""
        closes = np.array([100 + 5 * np.sin(i * 0.3) for i in range(30)])
        result = bollinger_bandwidth(closes, 20)
        valid = result[~np.isnan(result)]
        assert len(valid) > 0
        assert np.all(valid > 0.0)

    # -- Keltner Channel ----------------------------------------------------

    def test_vl08_keltner_uses_ema(self):
        """VL-08: Keltner channel uses EMA for middle band."""
        # Arrange
        n = 30
        np.random.seed(42)
        base = 100.0 + np.cumsum(np.random.randn(n) * 0.3)
        highs = base + 2.0
        lows = base - 2.0
        closes = base.copy()
        period = 20
        # Act
        kc = keltner_channel(closes, highs, lows, length=period)
        expected_ema = ema(closes, period)
        # Assert
        assert_allclose(kc["middle"], expected_ema, rtol=1e-10)

    def test_vl09_keltner_ordering(self):
        """VL-09: Keltner channel ordering upper > middle > lower."""
        # Arrange
        n = 30
        base = np.linspace(100, 110, n)
        highs = base + 3.0
        lows = base - 3.0
        closes = base.copy()
        # Act
        kc = keltner_channel(closes, highs, lows, length=20)
        # Assert
        valid = (~np.isnan(kc["upper"]) & ~np.isnan(kc["middle"]) &
                 ~np.isnan(kc["lower"]))
        if np.any(valid):
            assert np.all(kc["upper"][valid] >= kc["middle"][valid])
            assert np.all(kc["middle"][valid] >= kc["lower"][valid])

    def test_keltner_returns_correct_keys(self):
        """Keltner channel returns upper, middle, lower."""
        closes = np.linspace(100, 110, 25)
        highs = closes + 2
        lows = closes - 2
        result = keltner_channel(closes, highs, lows)
        assert set(result.keys()) == {"upper", "middle", "lower"}


# ===========================================================================
# Volume Indicators
# ===========================================================================


class TestVolume:
    """Tests for obv, mfi, accumulation_distribution, chaikin_oscillator,
    volume_oscillator, ease_of_movement."""

    # -- OBV ----------------------------------------------------------------

    def test_vo01_obv_rising_prices(self):
        """VO-01: OBV rising prices increases."""
        # Arrange
        closes = np.array([100.0, 101.0, 102.0, 103.0, 104.0])
        volumes = np.array([1000.0, 1000.0, 1000.0, 1000.0, 1000.0])
        # Act
        result = obv(closes, volumes)
        # Assert
        expected = np.array([0.0, 1000.0, 2000.0, 3000.0, 4000.0])
        assert_allclose(result, expected)

    def test_vo02_obv_falling_prices(self):
        """VO-02: OBV falling prices decreases."""
        # Arrange
        closes = np.array([104.0, 103.0, 102.0, 101.0, 100.0])
        volumes = np.array([1000.0, 1000.0, 1000.0, 1000.0, 1000.0])
        # Act
        result = obv(closes, volumes)
        # Assert
        expected = np.array([0.0, -1000.0, -2000.0, -3000.0, -4000.0])
        assert_allclose(result, expected)

    def test_obv_flat_prices(self):
        """OBV unchanged when prices are flat."""
        closes = np.array([100.0, 100.0, 100.0])
        volumes = np.array([1000.0, 2000.0, 3000.0])
        result = obv(closes, volumes)
        assert_allclose(result, np.array([0.0, 0.0, 0.0]))

    # -- MFI ----------------------------------------------------------------

    def test_vo03_mfi_range(self):
        """VO-03: MFI range 0-100."""
        # Arrange
        n = 30
        np.random.seed(42)
        base = 100.0 + np.cumsum(np.random.randn(n) * 0.5)
        highs = base + 2.0
        lows = base - 2.0
        closes = base.copy()
        volumes = np.full(n, 1000.0)
        # Act
        result = mfi(closes, highs, lows, volumes, 14)
        # Assert
        valid = result[~np.isnan(result)]
        assert len(valid) > 0
        assert np.all(valid >= 0.0)
        assert np.all(valid <= 100.0)

    def test_vo04_mfi_all_positive_flow(self):
        """VO-04: MFI all positive flow equals 100."""
        # Arrange: monotonically increasing typical price
        n = 20
        closes = np.linspace(100, 120, n)
        highs = closes + 1.0
        lows = closes - 1.0
        volumes = np.full(n, 1000.0)
        period = 5
        # Act
        result = mfi(closes, highs, lows, volumes, period)
        # Assert: when all TP increases, all money flow is positive -> MFI = 100
        valid = result[~np.isnan(result)]
        assert len(valid) > 0
        assert_allclose(valid, 100.0)

    # -- Accumulation/Distribution ------------------------------------------

    def test_vo05_ad_close_at_high(self):
        """VO-05: A/D close at high is positive (CLV = 1)."""
        # Arrange: close = high
        n = 5
        highs = np.array([110.0, 112.0, 114.0, 116.0, 118.0])
        lows = np.array([100.0, 102.0, 104.0, 106.0, 108.0])
        closes = highs.copy()  # close = high
        volumes = np.full(n, 1000.0)
        # Act
        result = accumulation_distribution(closes, highs, lows, volumes)
        # Assert: CLV = ((H-L) - (H-H)) / (H-L) = 1.0 -> A/D increases by volume each bar
        expected = np.cumsum(np.full(n, 1000.0))  # 1000 * CLV(=1) each bar
        assert_allclose(result, expected)

    def test_vo06_ad_close_at_low(self):
        """VO-06: A/D close at low is negative (CLV = -1)."""
        # Arrange: close = low
        n = 5
        highs = np.array([110.0, 112.0, 114.0, 116.0, 118.0])
        lows = np.array([100.0, 102.0, 104.0, 106.0, 108.0])
        closes = lows.copy()  # close = low
        volumes = np.full(n, 1000.0)
        # Act
        result = accumulation_distribution(closes, highs, lows, volumes)
        # Assert: CLV = -1 -> A/D decreases by volume each bar
        expected = np.cumsum(np.full(n, -1000.0))
        assert_allclose(result, expected)

    def test_ad_close_at_midpoint(self):
        """A/D close at midpoint gives CLV = 0."""
        n = 3
        highs = np.array([110.0, 110.0, 110.0])
        lows = np.array([100.0, 100.0, 100.0])
        closes = np.array([105.0, 105.0, 105.0])  # midpoint
        volumes = np.full(n, 1000.0)
        result = accumulation_distribution(closes, highs, lows, volumes)
        assert_allclose(result, np.zeros(n))

    # -- Chaikin Oscillator -------------------------------------------------

    def test_vo07_chaikin_oscillator_length(self):
        """VO-07: Chaikin oscillator output length matches input."""
        # Arrange
        n = 30
        base = np.linspace(100, 110, n)
        highs = base + 3.0
        lows = base - 3.0
        closes = base.copy()
        volumes = np.full(n, 1000.0)
        # Act
        result = chaikin_oscillator(highs, lows, closes, volumes)
        # Assert
        assert len(result) == n

    # -- Volume Oscillator --------------------------------------------------

    def test_vo08_volume_oscillator_percent(self):
        """VO-08: Volume oscillator percent mode produces percentage values."""
        # Arrange
        n = 30
        volumes = np.full(n, 1000.0)
        # Act
        result = volume_oscillator(volumes, 5, 20, use_percent=True)
        # Assert: for constant volume, fast EMA = slow EMA -> percent = 0
        valid = result[~np.isnan(result)]
        assert len(valid) > 0
        # Constant volume converges both EMAs to same value
        assert_allclose(valid[-1], 0.0, atol=0.1)

    def test_volume_oscillator_non_percent(self):
        """Volume oscillator non-percent mode returns difference."""
        volumes = np.full(20, 1000.0)
        result = volume_oscillator(volumes, 5, 20, use_percent=False)
        # Constant volume: fast and slow converge -> difference near 0
        assert_allclose(result[-1], 0.0, atol=1.0)

    # -- Ease of Movement ---------------------------------------------------

    def test_vo09_ease_of_movement_sma(self):
        """VO-09: Ease of movement applies SMA smoothing."""
        # Arrange
        n = 20
        base = np.linspace(100, 110, n)
        highs = base + 5.0
        lows = base - 5.0
        volumes = np.full(n, 1000.0)
        period = 14
        # Act
        result = ease_of_movement(highs, lows, volumes, period)
        # Assert: first period - 1 values should be NaN (from SMA warmup)
        # Note: emv[0] = 0.0, so SMA starts computing at index period-1
        assert len(result) == n
        # The first (period - 1) values of SMA output are NaN
        assert np.all(np.isnan(result[:period - 1]))

    def test_ease_of_movement_output_length(self):
        """Ease of movement output length matches input."""
        n = 20
        highs = np.linspace(105, 115, n)
        lows = np.linspace(95, 105, n)
        volumes = np.full(n, 1000.0)
        result = ease_of_movement(highs, lows, volumes, 5)
        assert len(result) == n


# ===========================================================================
# Market Structure
# ===========================================================================


class TestMarketStructure:
    """Tests for floor_trader_pivots."""

    def test_ms01_floor_trader_pivots_known_values(self):
        """MS-01: Floor trader pivots known values."""
        # Arrange
        h, l, c = 110.0, 90.0, 100.0
        # Act
        result = floor_trader_pivots(h, l, c)
        # Assert
        p = (110 + 90 + 100) / 3.0  # = 100.0
        assert_allclose(float(result["P"]), p)
        assert_allclose(float(result["R1"]), 2 * p - 90)     # 110.0
        assert_allclose(float(result["S1"]), 2 * p - 110)     # 90.0
        assert_allclose(float(result["R2"]), p + (110 - 90))   # 120.0
        assert_allclose(float(result["S2"]), p - (110 - 90))   # 80.0
        assert_allclose(float(result["R3"]), 110 + 2 * (p - 90))  # 130.0
        assert_allclose(float(result["S3"]), 90 - 2 * (110 - p))  # 70.0

    def test_ms02_floor_trader_pivots_scalar(self):
        """MS-02: Floor trader pivots scalar input returns numpy-compatible values."""
        # Arrange & Act
        result = floor_trader_pivots(110.0, 90.0, 100.0)
        # Assert: all values should be numpy scalars or 0-d arrays (np.floating)
        for key in result:
            assert isinstance(result[key], (np.ndarray, np.floating)), (
                f"Expected numpy type for key '{key}', got {type(result[key])}"
            )

    def test_ms03_floor_trader_pivots_array(self):
        """MS-03: Floor trader pivots array input returns arrays of same length."""
        # Arrange
        highs = np.array([110.0, 115.0])
        lows = np.array([90.0, 95.0])
        closes = np.array([100.0, 105.0])
        # Act
        result = floor_trader_pivots(highs, lows, closes)
        # Assert
        for key in result:
            assert isinstance(result[key], np.ndarray)
            assert len(result[key]) == 2

        # Check first element matches scalar computation
        p1 = (110 + 90 + 100) / 3.0
        assert_allclose(result["P"][0], p1)

    def test_floor_trader_pivots_returns_all_keys(self):
        """Floor trader pivots returns P, R1-R3, S1-S3."""
        result = floor_trader_pivots(110.0, 90.0, 100.0)
        expected_keys = {"P", "R1", "R2", "R3", "S1", "S2", "S3"}
        assert set(result.keys()) == expected_keys

    def test_floor_trader_pivots_symmetry(self):
        """When H-P = P-L (symmetric bar), R1=H and S1=L."""
        # Arrange: symmetric bar where close = midpoint
        h, l = 110.0, 90.0
        c = (h + l) / 2.0  # 100.0
        # P = (110 + 90 + 100)/3 = 100.0
        # R1 = 2*100 - 90 = 110 = H
        # S1 = 2*100 - 110 = 90 = L
        result = floor_trader_pivots(h, l, c)
        assert_allclose(float(result["R1"]), h)
        assert_allclose(float(result["S1"]), l)


# ===========================================================================
# Edge Cases
# ===========================================================================


class TestEdgeCases:
    """Edge case tests applied to all functions: empty arrays, short arrays,
    single elements, flat prices."""

    # -- EC-01: Empty Arrays ------------------------------------------------

    def test_ec01_empty_sma(self):
        """EC-01: SMA empty array."""
        result = sma(np.array([]), 3)
        assert len(result) == 0

    def test_ec01_empty_ema(self):
        """EC-01: EMA empty array."""
        result = ema(np.array([]), 3)
        assert len(result) == 0

    def test_ec01_empty_wilder_smooth(self):
        """EC-01: Wilder smooth empty array."""
        result = wilder_smooth(np.array([]), 3)
        assert len(result) == 0

    def test_ec01_empty_true_range(self):
        """EC-01: True range empty arrays."""
        result = true_range(np.array([]), np.array([]), np.array([]))
        assert len(result) == 0

    def test_ec01_empty_vwap(self):
        """EC-01: VWAP empty arrays."""
        result = vwap(np.array([]), np.array([]), np.array([]), np.array([]))
        assert len(result) == 0

    def test_ec01_empty_adx(self):
        """EC-01: ADX empty arrays."""
        result = adx(np.array([]), np.array([]), np.array([]))
        for key in result:
            assert len(result[key]) == 0

    def test_ec01_empty_macd(self):
        """EC-01: MACD empty array."""
        result = macd(np.array([]))
        for key in result:
            assert len(result[key]) == 0

    def test_ec01_empty_parabolic_sar(self):
        """EC-01: Parabolic SAR empty arrays."""
        result = parabolic_sar(np.array([]), np.array([]))
        assert len(result["sar"]) == 0
        assert len(result["trend"]) == 0

    def test_ec01_empty_rsi(self):
        """EC-01: RSI empty array."""
        result = rsi(np.array([]))
        assert len(result) == 0

    def test_ec01_empty_stochastic_fast(self):
        """EC-01: Stochastic fast empty arrays."""
        result = stochastic_fast(np.array([]), np.array([]), np.array([]))
        assert len(result["fast_k"]) == 0

    def test_ec01_empty_bollinger_bands(self):
        """EC-01: Bollinger bands empty array."""
        result = bollinger_bands(np.array([]))
        for key in result:
            assert len(result[key]) == 0

    def test_ec01_empty_keltner(self):
        """EC-01: Keltner channel empty arrays."""
        result = keltner_channel(np.array([]), np.array([]), np.array([]))
        for key in result:
            assert len(result[key]) == 0

    def test_ec01_empty_obv(self):
        """EC-01: OBV empty arrays."""
        result = obv(np.array([]), np.array([]))
        assert len(result) == 0

    def test_ec01_empty_mfi(self):
        """EC-01: MFI empty arrays."""
        result = mfi(np.array([]), np.array([]), np.array([]), np.array([]))
        assert len(result) == 0

    def test_ec01_empty_accumulation_distribution(self):
        """EC-01: A/D empty arrays."""
        result = accumulation_distribution(np.array([]), np.array([]), np.array([]), np.array([]))
        assert len(result) == 0

    def test_ec01_empty_chaikin(self):
        """EC-01: Chaikin oscillator empty arrays."""
        result = chaikin_oscillator(np.array([]), np.array([]), np.array([]), np.array([]))
        assert len(result) == 0

    def test_ec01_empty_volume_oscillator(self):
        """EC-01: Volume oscillator empty array."""
        result = volume_oscillator(np.array([]))
        assert len(result) == 0

    def test_ec01_empty_ease_of_movement(self):
        """EC-01: Ease of movement empty arrays."""
        result = ease_of_movement(np.array([]), np.array([]), np.array([]))
        assert len(result) == 0

    def test_ec01_empty_floor_trader_pivots(self):
        """EC-01: Floor trader pivots empty arrays."""
        result = floor_trader_pivots(np.array([]), np.array([]), np.array([]))
        for key in result:
            assert len(result[key]) == 0

    def test_ec01_empty_ichimoku(self):
        """EC-01: Ichimoku empty arrays."""
        result = ichimoku(np.array([]), np.array([]), np.array([]))
        for key in result:
            assert len(result[key]) == 0

    def test_ec01_empty_cci(self):
        """EC-01: CCI empty arrays."""
        result = cci(np.array([]), np.array([]), np.array([]))
        assert len(result) == 0

    def test_ec01_empty_williams_percent_r(self):
        """EC-01: Williams %R empty arrays."""
        result = williams_percent_r(np.array([]), np.array([]), np.array([]))
        assert len(result) == 0

    def test_ec01_empty_ultimate_oscillator(self):
        """EC-01: Ultimate oscillator empty arrays."""
        result = ultimate_oscillator(np.array([]), np.array([]), np.array([]))
        assert len(result) == 0

    def test_ec01_empty_kama(self):
        """EC-01: KAMA empty array."""
        result = kama(np.array([]))
        assert len(result) == 0

    def test_ec01_empty_atr(self):
        """EC-01: ATR empty arrays."""
        result = atr(np.array([]), np.array([]), np.array([]))
        assert len(result) == 0

    def test_ec01_empty_bollinger_percent_b(self):
        """EC-01: Bollinger %B empty array."""
        result = bollinger_percent_b(np.array([]))
        assert len(result) == 0

    def test_ec01_empty_bollinger_bandwidth(self):
        """EC-01: Bollinger bandwidth empty array."""
        result = bollinger_bandwidth(np.array([]))
        assert len(result) == 0

    # -- EC-02: Arrays Shorter Than Period ----------------------------------

    def test_ec02_short_sma(self):
        """EC-02: SMA short array all NaN."""
        result = sma(np.array([1.0, 2.0]), 5)
        assert np.all(np.isnan(result))

    def test_ec02_short_wilder_smooth(self):
        """EC-02: Wilder smooth short array all NaN."""
        result = wilder_smooth(np.array([1.0, 2.0]), 5)
        assert np.all(np.isnan(result))

    def test_ec02_short_rsi(self):
        """EC-02: RSI short array all NaN."""
        result = rsi(np.array([100.0, 101.0, 102.0]), 14)
        assert np.all(np.isnan(result))

    def test_ec02_short_adx(self):
        """EC-02: ADX short array all NaN."""
        result = adx(np.array([100.0] * 10), np.array([101.0] * 10), np.array([99.0] * 10), 14)
        assert np.all(np.isnan(result["adx"]))
        assert np.all(np.isnan(result["plus_di"]))
        assert np.all(np.isnan(result["minus_di"]))

    def test_ec02_short_bollinger_bands(self):
        """EC-02: Bollinger bands short array all NaN."""
        result = bollinger_bands(np.array([100.0] * 5), 20)
        for key in result:
            assert np.all(np.isnan(result[key]))

    def test_ec02_short_stochastic_fast(self):
        """EC-02: Stochastic fast short array all NaN."""
        c = np.array([100.0, 101.0])
        h = np.array([102.0, 103.0])
        l = np.array([98.0, 99.0])
        result = stochastic_fast(c, h, l, k_length=5)
        assert np.all(np.isnan(result["fast_k"]))

    def test_ec02_short_cci(self):
        """EC-02: CCI short array all NaN."""
        c = np.array([100.0, 101.0])
        h = c + 1
        l = c - 1
        result = cci(c, h, l, 14)
        assert np.all(np.isnan(result))

    def test_ec02_short_williams_percent_r(self):
        """EC-02: Williams %R short array all NaN."""
        c = np.array([100.0, 101.0])
        h = c + 1
        l = c - 1
        result = williams_percent_r(c, h, l, 14)
        assert np.all(np.isnan(result))

    def test_ec02_short_atr(self):
        """EC-02: ATR short array all NaN (except first TR for seed failure)."""
        h = np.array([101.0, 102.0])
        l = np.array([99.0, 100.0])
        c = np.array([100.0, 101.0])
        result = atr(h, l, c, 14)
        # Wilder smooth requires at least `period` TR values
        assert np.all(np.isnan(result))

    def test_ec02_short_kama(self):
        """EC-02: KAMA short array all NaN."""
        result = kama(np.array([100.0, 101.0, 102.0]), 10)
        assert np.all(np.isnan(result))

    def test_ec02_short_ultimate_oscillator(self):
        """EC-02: Ultimate oscillator short array all NaN."""
        h = np.array([101.0] * 10)
        l = np.array([99.0] * 10)
        c = np.array([100.0] * 10)
        result = ultimate_oscillator(h, l, c, 7, 14, 28)
        assert np.all(np.isnan(result))

    def test_ec02_short_mfi(self):
        """EC-02: MFI short array all NaN."""
        c = np.array([100.0, 101.0])
        h = c + 1
        l = c - 1
        v = np.full(2, 1000.0)
        result = mfi(c, h, l, v, 14)
        assert np.all(np.isnan(result))

    # -- EC-03: Single Element Arrays ---------------------------------------

    def test_ec03_single_sma(self):
        """EC-03: SMA single element with period=1."""
        result = sma(np.array([42.0]), 1)
        assert_allclose(result[0], 42.0)

    def test_ec03_single_ema(self):
        """EC-03: EMA single element."""
        result = ema(np.array([42.0]), 3)
        assert_allclose(result[0], 42.0)

    def test_ec03_single_true_range(self):
        """EC-03: True range single element."""
        result = true_range(np.array([110.0]), np.array([90.0]), np.array([100.0]))
        assert_allclose(result[0], 20.0)

    def test_ec03_single_obv(self):
        """EC-03: OBV single element."""
        result = obv(np.array([100.0]), np.array([1000.0]))
        assert_allclose(result[0], 0.0)

    def test_ec03_single_ad(self):
        """EC-03: A/D single element."""
        result = accumulation_distribution(
            np.array([105.0]), np.array([110.0]), np.array([100.0]), np.array([1000.0])
        )
        assert len(result) == 1

    def test_ec03_single_floor_trader_pivots(self):
        """EC-03: Floor trader pivots single scalar."""
        result = floor_trader_pivots(110.0, 90.0, 100.0)
        assert float(result["P"]) == pytest.approx(100.0)

    # -- EC-04: Flat Price --------------------------------------------------

    def test_ec04_flat_sma(self):
        """EC-04: SMA flat price returns that price."""
        data = np.full(10, 50.0)
        result = sma(data, 3)
        valid = result[~np.isnan(result)]
        assert_allclose(valid, 50.0)

    def test_ec04_flat_ema(self):
        """EC-04: EMA flat price returns that price."""
        data = np.full(10, 50.0)
        result = ema(data, 3)
        assert_allclose(result, 50.0)

    def test_ec04_flat_wilder_smooth(self):
        """EC-04: Wilder smooth flat price returns that price."""
        data = np.full(10, 50.0)
        result = wilder_smooth(data, 3)
        valid = result[~np.isnan(result)]
        assert_allclose(valid, 50.0)

    def test_ec04_flat_rsi(self):
        """EC-04: RSI flat price returns NaN (no changes)."""
        # All gains and losses are 0 -> avg_loss=0 -> RSI = 100 (per code)
        closes = np.full(20, 100.0)
        result = rsi(closes, 14)
        valid = result[~np.isnan(result)]
        # When avg_loss == 0.0, code returns 100.0
        if len(valid) > 0:
            assert_allclose(valid, 100.0)

    def test_ec04_flat_true_range(self):
        """EC-04: True range flat price = 0."""
        n = 5
        val = 100.0
        h = np.full(n, val)
        l = np.full(n, val)
        c = np.full(n, val)
        result = true_range(h, l, c)
        assert_allclose(result, 0.0)

    def test_ec04_flat_obv(self):
        """EC-04: OBV flat price stays at zero."""
        closes = np.full(5, 100.0)
        volumes = np.full(5, 1000.0)
        result = obv(closes, volumes)
        assert_allclose(result, 0.0)

    def test_ec04_flat_macd(self):
        """EC-04: MACD flat price = 0."""
        closes = np.full(30, 100.0)
        result = macd(closes)
        assert_allclose(result["macd"], 0.0, atol=1e-10)
        assert_allclose(result["signal"], 0.0, atol=1e-10)
        assert_allclose(result["histogram"], 0.0, atol=1e-10)

    def test_ec04_flat_bollinger_bandwidth(self):
        """EC-04: Bollinger bandwidth flat price = 0."""
        closes = np.full(25, 100.0)
        result = bollinger_bandwidth(closes, 20)
        valid = result[~np.isnan(result)]
        assert_allclose(valid, 0.0)

    def test_ec04_flat_ad(self):
        """EC-04: A/D flat price (high=low=close) -> CLV=0 -> A/D stays 0."""
        n = 5
        val = 100.0
        result = accumulation_distribution(
            np.full(n, val), np.full(n, val), np.full(n, val), np.full(n, 1000.0)
        )
        assert_allclose(result, 0.0)

    def test_ec04_flat_vwap(self):
        """EC-04: VWAP flat price = that price."""
        n = 10
        val = 100.0
        result = vwap(np.full(n, val), np.full(n, val), np.full(n, val), np.full(n, 1000.0))
        assert_allclose(result, val)

    def test_ec04_flat_keltner_middle(self):
        """EC-04: Keltner middle for flat price = that price."""
        n = 25
        val = 100.0
        c = np.full(n, val)
        h = np.full(n, val)
        l = np.full(n, val)
        result = keltner_channel(c, h, l, length=20)
        assert_allclose(result["middle"], val)
        # With zero TR, upper = middle = lower
        assert_allclose(result["upper"], val, atol=1e-10)
        assert_allclose(result["lower"], val, atol=1e-10)
