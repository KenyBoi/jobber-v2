# tick_indicators Unit Test Cases

## Test File

`tests/test_tick_indicators.py`

## Test Purpose

Verify correctness of all 29 shared indicator functions in `strategies/tick_indicators.py`.
These functions compute technical indicators for tick-based trading strategies and must produce
numerically accurate results matching TradeStation built-in formulas. Tests use small,
hand-calculable datasets to validate formulas, boundary behavior, and edge cases.

## Test Cases Overview

| Case ID | Feature Description | Test Type |
| ------- | ------------------- | --------- |
| CP-01 | SMA known values | Positive Test |
| CP-02 | SMA insufficient bars produce NaN | Boundary Test |
| CP-03 | EMA seed equals first value | Positive Test |
| CP-04 | EMA responds faster than SMA | Behavioral Test |
| CP-05 | Wilder smooth seed equals SMA of first period | Positive Test |
| CP-06 | Wilder smooth formula correctness | Positive Test |
| CP-07 | True range without gaps | Positive Test |
| CP-08 | True range with gaps | Positive Test |
| CP-09 | VWAP constant price | Positive Test |
| CP-10 | VWAP zero volume protection | Boundary Test |
| TR-01 | ADX returns correct keys | Structural Test |
| TR-02 | ADX trending data produces high value | Behavioral Test |
| TR-03 | ADX flat data produces low value | Behavioral Test |
| TR-04 | DMI uptrend plus_di > minus_di | Behavioral Test |
| TR-05 | MACD constant price produces zero | Positive Test |
| TR-06 | MACD returns correct keys | Structural Test |
| TR-07 | Parabolic SAR uptrend SAR below price | Behavioral Test |
| TR-08 | Parabolic SAR trend flip detection | Behavioral Test |
| TR-09 | KAMA trending tracks closely | Behavioral Test |
| TR-10 | KAMA choppy moves slowly | Behavioral Test |
| TR-11 | Ichimoku returns 5 keys | Structural Test |
| TR-12 | Ichimoku senkou arrays longer by kijun_p | Structural Test |
| TR-13 | Ichimoku tenkan faster than kijun | Behavioral Test |
| OS-01 | RSI all gains equals 100 | Positive Test |
| OS-02 | RSI all losses equals 0 | Positive Test |
| OS-03 | RSI range 0-100 | Boundary Test |
| OS-04 | Stochastic fast at highest high equals 100 | Positive Test |
| OS-05 | Stochastic fast at lowest low equals 0 | Positive Test |
| OS-06 | Stochastic slow smoother than fast | Behavioral Test |
| OS-07 | CCI constant price equals zero | Positive Test |
| OS-08 | Williams %R range [-100, 0] | Boundary Test |
| OS-09 | Williams %R at high equals 0 | Positive Test |
| OS-10 | Williams %R at low equals -100 | Positive Test |
| OS-11 | Ultimate oscillator range 0-100 | Boundary Test |
| OS-12 | Ultimate oscillator multi-period weighting | Behavioral Test |
| VL-01 | ATR constant range convergence | Positive Test |
| VL-02 | ATR uses Wilder smoothing | Behavioral Test |
| VL-03 | Bollinger bands middle equals SMA | Positive Test |
| VL-04 | Bollinger bands ordering upper > middle > lower | Structural Test |
| VL-05 | Bollinger %B at middle band equals 0.5 | Positive Test |
| VL-06 | Bollinger %B at upper equals 1.0 and lower equals 0.0 | Positive Test |
| VL-07 | Bollinger bandwidth constant price equals zero | Positive Test |
| VL-08 | Keltner channel uses EMA for middle | Behavioral Test |
| VL-09 | Keltner channel ordering upper > middle > lower | Structural Test |
| VO-01 | OBV rising prices increases | Positive Test |
| VO-02 | OBV falling prices decreases | Positive Test |
| VO-03 | MFI range 0-100 | Boundary Test |
| VO-04 | MFI all positive flow equals 100 | Positive Test |
| VO-05 | A/D close at high is positive | Positive Test |
| VO-06 | A/D close at low is negative | Positive Test |
| VO-07 | Chaikin oscillator output length | Structural Test |
| VO-08 | Volume oscillator percent mode | Positive Test |
| VO-09 | Ease of movement SMA smoothing | Behavioral Test |
| MS-01 | Floor trader pivots known values | Positive Test |
| MS-02 | Floor trader pivots scalar input | Positive Test |
| MS-03 | Floor trader pivots array input | Positive Test |
| EC-01 | Empty arrays return empty or all-NaN | Edge Case |
| EC-02 | Arrays shorter than period return all-NaN | Edge Case |
| EC-03 | Single element arrays | Edge Case |
| EC-04 | Flat price (all same value) | Edge Case |

## Detailed Test Steps

### CP-01: SMA Known Values

**Test Purpose**: Verify SMA computes correct moving average for hand-calculable data.

**Test Data Preparation**:
- Input: `[1.0, 2.0, 3.0, 4.0, 5.0]`, period = 3

**Test Steps**:
1. Call `sma(data, 3)`
2. Verify output values

**Expected Results**:
- `out[0]` = NaN, `out[1]` = NaN
- `out[2]` = 2.0, `out[3]` = 3.0, `out[4]` = 4.0

### CP-02: SMA Insufficient Bars

**Test Purpose**: Verify SMA returns all NaN when period exceeds data length.

**Test Data Preparation**:
- Input: `[1.0, 2.0]`, period = 5

**Test Steps**:
1. Call `sma(data, 5)`
2. Check all values are NaN

**Expected Results**:
- All output values are NaN

### CP-03: EMA Seed Equals First Value

**Test Purpose**: Verify EMA seeds with the first data point.

**Test Data Preparation**:
- Input: `[10.0, 20.0, 30.0]`, period = 3

**Test Steps**:
1. Call `ema(data, 3)`
2. Check `out[0]`

**Expected Results**:
- `out[0]` = 10.0 (the first value)

### CP-04: EMA Responds Faster Than SMA

**Test Purpose**: Verify EMA reacts more quickly to a price spike than SMA.

**Test Data Preparation**:
- Generate flat prices `[100]*10` then a spike to 200
- Compute both EMA and SMA with period=5

**Test Steps**:
1. Compute `ema(data, 5)` and `sma(data, 5)` after spike
2. Compare magnitude of response at spike index

**Expected Results**:
- EMA at spike bar > SMA at spike bar (EMA responds faster)

### CP-05: Wilder Smooth Seed Equals SMA

**Test Purpose**: Verify Wilder smoothing seeds with SMA of first period values.

**Test Data Preparation**:
- Input: `[2.0, 4.0, 6.0, 8.0, 10.0]`, period = 3

**Test Steps**:
1. Call `wilder_smooth(data, 3)`
2. Check seed value at index `period - 1`

**Expected Results**:
- `out[2]` = mean([2, 4, 6]) = 4.0

### CP-06: Wilder Smooth Formula

**Test Purpose**: Verify the recursive Wilder formula produces correct values.

**Test Data Preparation**:
- Input: `[2.0, 4.0, 6.0, 8.0, 10.0]`, period = 3

**Test Steps**:
1. Call `wilder_smooth(data, 3)`
2. Manually compute: `out[3] = (4.0 * 2 + 8.0) / 3 = 16/3`
3. `out[4] = (16/3 * 2 + 10.0) / 3 = 62/9`

**Expected Results**:
- `out[3]` = 16/3 approximately 5.3333
- `out[4]` = 62/9 approximately 6.8889

### CP-07: True Range Without Gaps

**Test Purpose**: Verify TR equals high - low when no gap exists.

**Test Data Preparation**:
- Highs: `[110, 120]`, Lows: `[90, 100]`, Closes: `[100, 110]`
- No gap (close[0] = 100 within bar 1 range [100, 120])

**Test Steps**:
1. Call `true_range(highs, lows, closes)`
2. Check `out[0]` and `out[1]`

**Expected Results**:
- `out[0]` = 110 - 90 = 20
- `out[1]` = max(20, |120-100|, |100-100|) = 20

### CP-08: True Range With Gaps

**Test Purpose**: Verify TR accounts for gap when previous close is outside current bar range.

**Test Data Preparation**:
- Highs: `[110, 120]`, Lows: `[90, 105]`, Closes: `[95, 115]`
- Gap up: close[0]=95, bar 1 range [105, 120]. |high-prev_close| = |120-95| = 25

**Test Steps**:
1. Call `true_range(highs, lows, closes)`
2. Check `out[1]` uses gap component

**Expected Results**:
- `out[1]` = max(15, 25, 10) = 25

### CP-09: VWAP Constant Price

**Test Purpose**: Verify VWAP equals the price when price is constant.

**Test Data Preparation**:
- Highs = Lows = Closes = `[100.0]*5`, Volumes = `[1000]*5`

**Test Steps**:
1. Call `vwap(highs, lows, closes, volumes)`

**Expected Results**:
- All VWAP values = 100.0

### CP-10: VWAP Zero Volume

**Test Purpose**: Verify VWAP returns NaN where cumulative volume is zero.

**Test Data Preparation**:
- Volumes = `[0, 0, 100, 100, 100]`

**Test Steps**:
1. Call `vwap(highs, lows, closes, volumes)`
2. Check first two values are NaN

**Expected Results**:
- `out[0]` = NaN, `out[1]` = NaN (cumulative volume = 0)
- `out[2]` onward: valid values

### TR-01: ADX Returns Correct Keys

**Test Purpose**: Verify ADX returns dict with `adx`, `plus_di`, `minus_di` keys.

**Test Data Preparation**:
- Generate 40 bars of trending data

**Test Steps**:
1. Call `adx(closes, highs, lows, 14)`
2. Check keys in result

**Expected Results**:
- Result has keys: `adx`, `plus_di`, `minus_di`
- Each value is ndarray of length 40

### TR-02: ADX Trending Data Produces High Value

**Test Purpose**: Verify ADX is high for a strong trend.

**Test Data Preparation**:
- Generate 60 bars of linearly increasing prices

**Test Steps**:
1. Call `adx(closes, highs, lows, 14)`
2. Check final ADX values

**Expected Results**:
- ADX values (where not NaN) > 25 (strong trend threshold)

### TR-03: ADX Flat Data Produces Low Value

**Test Purpose**: Verify ADX is low for flat/sideways data.

**Test Data Preparation**:
- Generate 60 bars of constant prices (small random noise)

**Test Steps**:
1. Call `adx(closes, highs, lows, 14)`
2. Check final ADX values

**Expected Results**:
- ADX values (where not NaN) < 20 (weak trend threshold)

### TR-04: DMI Uptrend

**Test Purpose**: Verify plus_di exceeds minus_di in an uptrend.

**Test Data Preparation**:
- Generate 40 bars of linearly increasing prices

**Test Steps**:
1. Call `dmi(closes, highs, lows, 14)`
2. Compare plus_di and minus_di at final bars

**Expected Results**:
- `plus_di[-1]` > `minus_di[-1]`

### TR-05: MACD Constant Price

**Test Purpose**: Verify MACD line is zero for constant prices (after convergence).

**Test Data Preparation**:
- Closes = `[100.0] * 50`

**Test Steps**:
1. Call `macd(closes)`
2. Check MACD line values

**Expected Results**:
- MACD line: all values very close to 0.0

### TR-06: MACD Returns Correct Keys

**Test Purpose**: Verify MACD returns dict with `macd`, `signal`, `histogram`.

**Test Data Preparation**:
- Any valid close array

**Test Steps**:
1. Call `macd(closes)`
2. Check keys

**Expected Results**:
- Result has keys: `macd`, `signal`, `histogram`

### TR-07: Parabolic SAR Uptrend

**Test Purpose**: Verify SAR is below price during an uptrend.

**Test Data Preparation**:
- Generate 20 bars of linearly increasing highs and lows

**Test Steps**:
1. Call `parabolic_sar(highs, lows)`
2. Check SAR vs lows for uptrend bars

**Expected Results**:
- For bars where `trend == 1`: SAR < low (SAR is below price)

### TR-08: Parabolic SAR Trend Flip

**Test Purpose**: Verify SAR detects trend reversal.

**Test Data Preparation**:
- Generate uptrend then downtrend data

**Test Steps**:
1. Call `parabolic_sar(highs, lows)`
2. Check trend array contains both 1 and -1

**Expected Results**:
- Trend array contains at least one `1` and at least one `-1`

### TR-09: KAMA Trending Tracks Closely

**Test Purpose**: Verify KAMA tracks a trending price closely.

**Test Data Preparation**:
- Linearly increasing prices over 30 bars

**Test Steps**:
1. Call `kama(closes, 10)`
2. Check KAMA is close to price at final bars

**Expected Results**:
- |KAMA[-1] - closes[-1]| < 5% of close range

### TR-10: KAMA Choppy Moves Slowly

**Test Purpose**: Verify KAMA moves slowly in choppy/oscillating markets.

**Test Data Preparation**:
- Alternating up/down prices (100, 110, 100, 110, ...) over 30 bars

**Test Steps**:
1. Call `kama(closes, 10)`
2. Compare KAMA range to price range

**Expected Results**:
- KAMA range (max - min) < price range (max - min) for valid bars

### TR-11: Ichimoku Returns 5 Keys

**Test Purpose**: Verify ichimoku returns all expected components.

**Test Data Preparation**:
- Generate 60 bars of data

**Test Steps**:
1. Call `ichimoku(highs, lows, closes)`
2. Check result keys

**Expected Results**:
- Keys: `tenkan`, `kijun`, `senkou_a`, `senkou_b`, `chikou`

### TR-12: Ichimoku Senkou Arrays Are Longer

**Test Purpose**: Verify senkou_a and senkou_b have length n + kijun_p.

**Test Data Preparation**:
- Generate 60 bars, kijun_p = 26 (default)

**Test Steps**:
1. Call `ichimoku(highs, lows, closes)`
2. Check senkou array lengths

**Expected Results**:
- `len(senkou_a)` = `len(senkou_b)` = 60 + 26 = 86

### TR-13: Ichimoku Tenkan Faster Than Kijun

**Test Purpose**: Verify tenkan (period=9) reacts before kijun (period=26).

**Test Data Preparation**:
- Generate 60 bars

**Test Steps**:
1. Call `ichimoku(highs, lows, closes)`
2. Count non-NaN entries in tenkan vs kijun

**Expected Results**:
- tenkan has more valid (non-NaN) values than kijun (starts producing values earlier)

### OS-01: RSI All Gains Equals 100

**Test Purpose**: Verify RSI = 100 when price only goes up.

**Test Data Preparation**:
- Closes: monotonically increasing `[1, 2, 3, ..., 20]`

**Test Steps**:
1. Call `rsi(closes, 14)`
2. Check valid RSI values

**Expected Results**:
- All non-NaN RSI values = 100.0

### OS-02: RSI All Losses Equals 0

**Test Purpose**: Verify RSI = 0 when price only goes down.

**Test Data Preparation**:
- Closes: monotonically decreasing `[20, 19, 18, ..., 1]`

**Test Steps**:
1. Call `rsi(closes, 14)`
2. Check valid RSI values

**Expected Results**:
- All non-NaN RSI values = 0.0

### OS-03: RSI Range 0-100

**Test Purpose**: Verify RSI values always fall within [0, 100].

**Test Data Preparation**:
- Random walk prices over 50 bars

**Test Steps**:
1. Call `rsi(closes, 14)`
2. Check all non-NaN values

**Expected Results**:
- 0.0 <= RSI <= 100.0 for all valid values

### OS-04: Stochastic Fast at Highest High

**Test Purpose**: Verify FastK = 100 when close is at the highest high.

**Test Data Preparation**:
- Closes at highest point of range at final bar

**Test Steps**:
1. Call `stochastic_fast(closes, highs, lows, 5)`
2. Check FastK at final bar

**Expected Results**:
- FastK at bar where close = highest high = 100.0

### OS-05: Stochastic Fast at Lowest Low

**Test Purpose**: Verify FastK = 0 when close is at the lowest low.

**Test Data Preparation**:
- Closes at lowest point of range at final bar

**Test Steps**:
1. Call `stochastic_fast(closes, highs, lows, 5)`
2. Check FastK at final bar

**Expected Results**:
- FastK at bar where close = lowest low = 0.0

### OS-06: Stochastic Slow Is Smoother

**Test Purpose**: Verify SlowK has less variance than FastK.

**Test Data Preparation**:
- Generate oscillating price data with 30 bars

**Test Steps**:
1. Call `stochastic_fast` and `stochastic_slow`
2. Compare variance of SlowK vs FastK (where both valid)

**Expected Results**:
- Variance of SlowK <= Variance of FastK

### OS-07: CCI Constant Price

**Test Purpose**: Verify CCI = 0 for constant price data.

**Test Data Preparation**:
- Highs = Lows = Closes = `[100.0] * 20`

**Test Steps**:
1. Call `cci(closes, highs, lows, 14)`
2. Check valid values

**Expected Results**:
- CCI = 0.0 for all valid bars (mean deviation = 0, handled as CCI = 0)

### OS-08: Williams %R Range

**Test Purpose**: Verify Williams %R values are within [-100, 0].

**Test Data Preparation**:
- Generate varying price data over 20 bars

**Test Steps**:
1. Call `williams_percent_r(closes, highs, lows, 14)`
2. Check non-NaN values

**Expected Results**:
- -100.0 <= %R <= 0.0 for all valid values

### OS-09: Williams %R at High

**Test Purpose**: Verify %R = 0 when close equals highest high.

**Test Data Preparation**:
- Close at highest high in the lookback window

**Test Steps**:
1. Call `williams_percent_r(closes, highs, lows, 5)`
2. Check value at that bar

**Expected Results**:
- %R = 0.0

### OS-10: Williams %R at Low

**Test Purpose**: Verify %R = -100 when close equals lowest low.

**Test Data Preparation**:
- Close at lowest low in the lookback window

**Test Steps**:
1. Call `williams_percent_r(closes, highs, lows, 5)`
2. Check value at that bar

**Expected Results**:
- %R = -100.0

### OS-11: Ultimate Oscillator Range

**Test Purpose**: Verify UO values are within [0, 100].

**Test Data Preparation**:
- Generate 40 bars of varying prices

**Test Steps**:
1. Call `ultimate_oscillator(highs, lows, closes)`
2. Check non-NaN values

**Expected Results**:
- 0.0 <= UO <= 100.0 for all valid values

### OS-12: Ultimate Oscillator Multi-Period Weighting

**Test Purpose**: Verify UO uses 4:2:1 weighting for fast:med:slow.

**Test Data Preparation**:
- Construct data where short-term and long-term trends diverge

**Test Steps**:
1. Call `ultimate_oscillator(highs, lows, closes, 7, 14, 28)`
2. Verify output is present and finite for sufficient data

**Expected Results**:
- At least one valid UO value exists (not all NaN)
- Values are finite and within [0, 100]

### VL-01: ATR Constant Range

**Test Purpose**: Verify ATR converges to the bar range for constant-range bars.

**Test Data Preparation**:
- Highs = base + 5, Lows = base - 5 (constant 10 range), Closes = base

**Test Steps**:
1. Call `atr(highs, lows, closes, 14)`
2. Check convergence toward 10

**Expected Results**:
- ATR converges toward 10.0 for bars past the warmup period

### VL-02: ATR Uses Wilder Smoothing

**Test Purpose**: Verify ATR uses wilder_smooth, not SMA or EMA.

**Test Data Preparation**:
- Compute true_range manually
- Compute wilder_smooth of true_range
- Compare with atr output

**Test Steps**:
1. `tr = true_range(highs, lows, closes)`
2. `expected = wilder_smooth(tr, period)`
3. `actual = atr(highs, lows, closes, period)`
4. Compare

**Expected Results**:
- `actual` matches `expected` exactly (nan-safe comparison)

### VL-03: Bollinger Bands Middle Equals SMA

**Test Purpose**: Verify middle band is the SMA of closes.

**Test Data Preparation**:
- Generate 30 bars of varying closes

**Test Steps**:
1. Call `bollinger_bands(closes, 20)`
2. Call `sma(closes, 20)`
3. Compare middle band with SMA

**Expected Results**:
- `bands['middle']` equals `sma(closes, 20)` exactly

### VL-04: Bollinger Bands Ordering

**Test Purpose**: Verify upper > middle > lower where bands are valid.

**Test Data Preparation**:
- Generate 30 bars of varying (non-constant) closes

**Test Steps**:
1. Call `bollinger_bands(closes, 20)`
2. Compare upper, middle, lower where not NaN

**Expected Results**:
- upper >= middle >= lower at all valid bars

### VL-05: Bollinger %B at Middle

**Test Purpose**: Verify %B = 0.5 when close equals the middle band.

**Test Data Preparation**:
- Generate data where close at a bar equals the SMA (middle band)

**Test Steps**:
1. Compute bollinger_bands to find middle value
2. Set close equal to middle
3. Recompute %B

**Expected Results**:
- %B approximately 0.5 at that bar

### VL-06: Bollinger %B at Extremes

**Test Purpose**: Verify %B = 1.0 at upper band and 0.0 at lower band.

**Test Data Preparation**:
- Compute bands, then fabricate close at upper and lower band values

**Test Steps**:
1. Check %B formula: (close - lower) / (upper - lower)
2. At upper band: %B = (upper - lower) / (upper - lower) = 1.0
3. At lower band: %B = (lower - lower) / (upper - lower) = 0.0

**Expected Results**:
- Conceptually verified via the formula in actual data

### VL-07: Bollinger Bandwidth Constant Price

**Test Purpose**: Verify bandwidth = 0 for constant prices.

**Test Data Preparation**:
- Closes = `[100.0] * 30`

**Test Steps**:
1. Call `bollinger_bandwidth(closes, 20)`

**Expected Results**:
- Bandwidth = 0.0 for all valid bars (std dev = 0)

### VL-08: Keltner Channel Uses EMA

**Test Purpose**: Verify Keltner middle band is EMA, not SMA.

**Test Data Preparation**:
- Generate 30 bars of data

**Test Steps**:
1. Call `keltner_channel(closes, highs, lows, 20)`
2. Call `ema(closes, 20)`
3. Compare middle with EMA

**Expected Results**:
- `keltner['middle']` equals `ema(closes, 20)` exactly

### VL-09: Keltner Channel Ordering

**Test Purpose**: Verify upper > middle > lower.

**Test Data Preparation**:
- Generate 30 bars of varying data

**Test Steps**:
1. Call `keltner_channel(closes, highs, lows, 20)`
2. Compare at valid bars

**Expected Results**:
- upper >= middle >= lower at all valid bars

### VO-01: OBV Rising Prices

**Test Purpose**: Verify OBV increases when prices rise.

**Test Data Preparation**:
- Closes: `[100, 101, 102, 103, 104]`, Volumes: `[1000]*5`

**Test Steps**:
1. Call `obv(closes, volumes)`
2. Check OBV is monotonically increasing

**Expected Results**:
- OBV: `[0, 1000, 2000, 3000, 4000]`

### VO-02: OBV Falling Prices

**Test Purpose**: Verify OBV decreases when prices fall.

**Test Data Preparation**:
- Closes: `[104, 103, 102, 101, 100]`, Volumes: `[1000]*5`

**Test Steps**:
1. Call `obv(closes, volumes)`
2. Check OBV is monotonically decreasing

**Expected Results**:
- OBV: `[0, -1000, -2000, -3000, -4000]`

### VO-03: MFI Range

**Test Purpose**: Verify MFI values are within [0, 100].

**Test Data Preparation**:
- Generate 30 bars of varying prices and volumes

**Test Steps**:
1. Call `mfi(closes, highs, lows, volumes, 14)`
2. Check non-NaN values

**Expected Results**:
- 0.0 <= MFI <= 100.0 for all valid values

### VO-04: MFI All Positive Flow

**Test Purpose**: Verify MFI = 100 when all money flow is positive.

**Test Data Preparation**:
- Monotonically increasing typical price with positive volume

**Test Steps**:
1. Call `mfi(closes, highs, lows, volumes, 5)`
2. Check valid MFI values

**Expected Results**:
- MFI = 100.0 (no negative money flow)

### VO-05: A/D Close at High

**Test Purpose**: Verify A/D is positive when close equals high.

**Test Data Preparation**:
- Close = High for all bars, Low < High, Volume > 0

**Test Steps**:
1. Call `accumulation_distribution(closes, highs, lows, volumes)`
2. Check A/D is monotonically increasing (positive accumulation)

**Expected Results**:
- CLV = 1.0 when close = high, so A/D increases each bar

### VO-06: A/D Close at Low

**Test Purpose**: Verify A/D is negative when close equals low.

**Test Data Preparation**:
- Close = Low for all bars, High > Low, Volume > 0

**Test Steps**:
1. Call `accumulation_distribution(closes, highs, lows, volumes)`
2. Check A/D is monotonically decreasing (distribution)

**Expected Results**:
- CLV = -1.0 when close = low, so A/D decreases each bar

### VO-07: Chaikin Oscillator Length

**Test Purpose**: Verify output length matches input length.

**Test Data Preparation**:
- Generate 30 bars of data

**Test Steps**:
1. Call `chaikin_oscillator(highs, lows, closes, volumes)`
2. Check output length

**Expected Results**:
- Output length = 30 (same as input)

### VO-08: Volume Oscillator Percent Mode

**Test Purpose**: Verify percent mode produces percentage values.

**Test Data Preparation**:
- Volumes with known EMA values

**Test Steps**:
1. Call `volume_oscillator(volumes, 5, 20, use_percent=True)`
2. Verify non-NaN values are percentages (can be > 100 or < -100)

**Expected Results**:
- Output values are finite numbers (percent mode produces valid values)

### VO-09: Ease of Movement SMA

**Test Purpose**: Verify ease_of_movement applies SMA smoothing.

**Test Data Preparation**:
- Generate 20 bars of data

**Test Steps**:
1. Call `ease_of_movement(highs, lows, volumes, 14)`
2. Verify first 13 values are NaN (SMA warmup)

**Expected Results**:
- First `period - 1` values include NaN (from SMA)

### MS-01: Floor Trader Pivots Known Values

**Test Purpose**: Verify pivot calculation with H=110, L=90, C=100.

**Test Data Preparation**:
- H=110, L=90, C=100

**Test Steps**:
1. Call `floor_trader_pivots(110, 90, 100)`
2. Compute expected: P = (110+90+100)/3 = 100
3. R1 = 2*100 - 90 = 110, S1 = 2*100 - 110 = 90

**Expected Results**:
- P = 100.0, R1 = 110.0, S1 = 90.0
- R2 = 100 + 20 = 120.0, S2 = 100 - 20 = 80.0
- R3 = 110 + 2*(100-90) = 130.0, S3 = 90 - 2*(110-100) = 70.0

### MS-02: Floor Trader Pivots Scalar Input

**Test Purpose**: Verify pivots work with scalar inputs.

**Test Steps**:
1. Call `floor_trader_pivots(110.0, 90.0, 100.0)`
2. Each value in result is a 0-d numpy array

**Expected Results**:
- All returned values are numpy arrays
- Scalar inputs produce 0-dimensional arrays

### MS-03: Floor Trader Pivots Array Input

**Test Purpose**: Verify pivots work with array inputs.

**Test Steps**:
1. Call `floor_trader_pivots(np.array([110, 115]), np.array([90, 95]), np.array([100, 105]))`
2. Each value in result is a 1-d numpy array of length 2

**Expected Results**:
- All returned arrays have length 2
- Values computed element-wise

### EC-01: Empty Arrays

**Test Purpose**: Verify all functions handle empty input gracefully.

**Test Steps**:
1. Call each function with empty numpy arrays
2. Check output is empty or all-NaN

**Expected Results**:
- No exceptions raised
- Output length is 0 or matches input length

### EC-02: Short Arrays

**Test Purpose**: Verify all functions handle arrays shorter than period.

**Test Steps**:
1. Call each function with data length < required period
2. Check output is all-NaN

**Expected Results**:
- No exceptions raised
- Output is all-NaN

### EC-03: Single Element

**Test Purpose**: Verify all functions handle single-element arrays.

**Test Steps**:
1. Call each function with length-1 arrays
2. Check output is valid or NaN (not exception)

**Expected Results**:
- No exceptions raised

### EC-04: Flat Price

**Test Purpose**: Verify all functions handle constant price data.

**Test Steps**:
1. Call each function with all values = 100.0
2. Check for reasonable output (no division by zero errors)

**Expected Results**:
- No exceptions raised
- Values are finite or NaN (not inf)

## Test Considerations

### Mock Strategy
No mocking is needed. All 29 functions are pure mathematical functions accepting numpy arrays
and returning numpy arrays or dicts. No external dependencies, no I/O, no state.

### Boundary Conditions
- Period = 0 or negative
- Data length exactly equals period
- Data length one less than period
- All NaN input (not tested here as functions assume numeric input)

### Float Comparison
All float assertions use `np.testing.assert_allclose(actual, expected, rtol=1e-6)` to handle
floating-point precision. NaN values are checked with `np.isnan()` before comparison.

### Performance
Tests use small arrays (5-60 elements) for hand-calculability. No performance testing needed
since these are unit tests validating correctness.
