# MEM Indicator Feature Engineering Unit Test Cases

## Test File

`tests/test_indicator_features.py`

## Test Purpose

Validates the MEM feature engineering integration across three modules:

1. **IndicatorFeatureCalculator** (`research/ml/features/indicator_features.py`) -- computes 6 technical indicator features (RSI, ADX, Bollinger Bandwidth, MACD Histogram, Stochastic %K, CCI) from OHLCV bar history at trade entry time.
2. **ATR Refactor** (`ledgers/confidence/enhanced_features.py`) -- calculate_atr uses Wilder smoothing (via `strategies.tick_indicators.atr`) instead of SMA, and calculate_normalized_atr divides by entry price.
3. **Hierarchy 3-Level** (`ledgers/confidence/hierarchical_pipeline.py`) -- confirms the CascadePrediction and EnhancedCascadePrediction dataclasses only reference 3 levels (level_1, level_2, level_3) with no vestigial level_4/level_5 references.

## Test Cases Overview

| Case ID | Feature Description                                          | Test Type      |
| ------- | ------------------------------------------------------------ | -------------- |
| IF-01   | Full bar history (50 bars) produces all 6 non-None features  | Positive Test  |
| IF-02   | RSI bounded 0-100, ADX bounded 0-100, Stoch %K bounded 0-100| Positive Test  |
| IF-03   | Empty bar_history returns all None features                  | Boundary Test  |
| IF-04   | Short bar_history (5 bars) does not raise, some features None| Boundary Test  |
| IF-05   | None bar_history returns all None features                   | Boundary Test  |
| IF-06   | get_feature_names() returns correct 6-element list           | Positive Test  |
| IF-07   | calculate_features with multiple trades keys by position_id  | Positive Test  |
| IF-08   | Each trade's features are independent of other trades        | Positive Test  |
| ATR-01  | calculate_atr with sufficient bars returns positive float    | Positive Test  |
| ATR-02  | Wilder smoothing differs from SMA-based ATR                  | Positive Test  |
| ATR-03  | calculate_atr with insufficient bars returns None            | Boundary Test  |
| ATR-04  | calculate_normalized_atr returns ATR / entry_price           | Positive Test  |
| HL-01   | CascadePrediction has only level_1, level_2, level_3         | Structural Test|
| HL-02   | EnhancedCascadePrediction has only 3 levels, no level_4/5   | Structural Test|

## Detailed Test Steps

### IF-01: Full bar history produces all 6 non-None features

**Test Purpose**: Verify that given 50+ realistic OHLCV bars, all 6 indicator features compute to non-None values.

**Test Data Preparation**:
- Generate 50 synthetic OHLCV bars using `make_bars(n=50, base_price=5000.0)` with np.random.seed(42)
- Create a single trade dict with `position_id='trade_full'` and the 50-bar history

**Test Steps**:
1. Instantiate `IndicatorFeatureCalculator()`
2. Call `_compute_indicators(bar_history)` with the 50-bar data
3. Assert each of the 6 feature values is not None

**Expected Results**:
- `rsi_at_entry` is not None
- `adx_at_entry` is not None
- `bb_bandwidth_at_entry` is not None
- `macd_hist_at_entry` is not None
- `stoch_k_at_entry` is not None
- `cci_at_entry` is not None

---

### IF-02: RSI, ADX, and Stoch %K are bounded

**Test Purpose**: Confirm that bounded oscillators stay within their theoretical ranges.

**Test Data Preparation**:
- Reuse the 50-bar data from IF-01

**Test Steps**:
1. Compute indicators for the 50-bar data
2. Assert `0 <= rsi_at_entry <= 100`
3. Assert `0 <= adx_at_entry <= 100`
4. Assert `0 <= stoch_k_at_entry <= 100`

**Expected Results**:
- All three bounded indicators are within [0, 100]

---

### IF-03: Empty bar_history returns all None

**Test Purpose**: Verify graceful degradation when bar_history is an empty list.

**Test Data Preparation**:
- Empty list `[]` as bar_history

**Test Steps**:
1. Call `_compute_indicators([])`
2. Assert all 6 feature values are None

**Expected Results**:
- All features are None, no exceptions raised

---

### IF-04: Short bar_history (5 bars) does not raise

**Test Purpose**: Verify that with only 5 bars (below the minimum for most indicators), no exception is raised and at least some features are None.

**Test Data Preparation**:
- First 5 bars from the 50-bar dataset

**Test Steps**:
1. Call `_compute_indicators(bar_history[:5])`
2. Assert no exception raised
3. Count non-None features -- should be less than 6

**Expected Results**:
- No exception raised
- Some features are None (MACD needs 35, ADX needs 28, etc.)

---

### IF-05: None bar_history returns all None

**Test Purpose**: Verify that passing None as bar_history yields all-None features.

**Test Data Preparation**:
- Create a trade with `bar_history=None`

**Test Steps**:
1. Call `calculate_features([{'position_id': 'trade_none', 'bar_history': None}])`
2. Assert all features for `'trade_none'` are None

**Expected Results**:
- All features are None, no exceptions raised

---

### IF-06: get_feature_names() returns correct list

**Test Purpose**: Verify the feature names list is correct and has exactly 6 entries.

**Test Steps**:
1. Call `calculator.get_feature_names()`
2. Assert length is 6
3. Assert each expected name is present

**Expected Results**:
- Returns `['rsi_at_entry', 'adx_at_entry', 'bb_bandwidth_at_entry', 'macd_hist_at_entry', 'stoch_k_at_entry', 'cci_at_entry']`

---

### IF-07: calculate_features with multiple trades keys by position_id

**Test Purpose**: Verify that calculate_features processes multiple trades and returns results keyed by each trade's position_id.

**Test Data Preparation**:
- 3 trades: one with 50 bars, one with 5 bars, one with empty bars

**Test Steps**:
1. Call `calculate_features(trades)`
2. Assert result has 3 keys
3. Assert each key matches a position_id from the input

**Expected Results**:
- Result dict has keys `'trade_a'`, `'trade_b'`, `'trade_c'`
- Full-bar trade has non-None features
- Empty-bar trade has all-None features

---

### IF-08: Each trade's features are independent

**Test Purpose**: Verify that computing features for one trade does not influence another trade's results.

**Test Data Preparation**:
- Two trades with different bar histories (different seeds/prices)

**Test Steps**:
1. Call `calculate_features(trades)` with both trades
2. Compute features individually for each trade
3. Assert results match between batch and individual computation

**Expected Results**:
- Features for trade_1 are identical whether computed alone or in batch
- Features for trade_2 are identical whether computed alone or in batch

---

### ATR-01: calculate_atr with sufficient bars returns positive float

**Test Purpose**: Verify calculate_atr returns a positive ATR value when given enough bars.

**Test Data Preparation**:
- 50 OHLCV bars from make_bars()

**Test Steps**:
1. Call `calculate_atr(bars, period=14)`
2. Assert result is not None
3. Assert result > 0
4. Assert result is a float

**Expected Results**:
- A positive float value representing ATR

---

### ATR-02: Wilder smoothing differs from SMA-based ATR

**Test Purpose**: Prove that calculate_atr uses Wilder smoothing by showing its value differs from a naive SMA of True Range.

**Test Data Preparation**:
- 50 OHLCV bars from make_bars()
- Manually compute SMA-based ATR for comparison

**Test Steps**:
1. Call `calculate_atr(bars, period=14)` for Wilder ATR
2. Manually compute True Ranges and take SMA of last 14 as SMA ATR
3. Assert Wilder ATR != SMA ATR (with tolerance)

**Expected Results**:
- The two values differ, proving Wilder smoothing is active

---

### ATR-03: calculate_atr with insufficient bars returns None

**Test Purpose**: Verify that fewer than `period + 1` bars returns None.

**Test Data Preparation**:
- Only 10 bars, period=14 (needs 15)

**Test Steps**:
1. Call `calculate_atr(bars[:10], period=14)`
2. Assert result is None

**Expected Results**:
- Returns None

---

### ATR-04: calculate_normalized_atr returns ATR / entry_price

**Test Purpose**: Verify normalization divides ATR by entry price correctly.

**Test Data Preparation**:
- 50 bars, entry_price=5000.0

**Test Steps**:
1. Call `calculate_atr(bars)` to get raw ATR
2. Call `calculate_normalized_atr(bars, entry_price=5000.0)`
3. Assert `normalized == atr / 5000.0`

**Expected Results**:
- `calculate_normalized_atr(bars, 5000.0) == calculate_atr(bars) / 5000.0`

---

### HL-01: CascadePrediction has only 3 levels

**Test Purpose**: Confirm the CascadePrediction dataclass has level_1, level_2, level_3 fields but NOT level_4 or level_5.

**Test Steps**:
1. Import CascadePrediction
2. Inspect `__dataclass_fields__`
3. Assert `'level_1'` in fields
4. Assert `'level_2'` in fields
5. Assert `'level_3'` in fields
6. Assert `'level_4'` NOT in fields
7. Assert `'level_5'` NOT in fields

**Expected Results**:
- Only 3 level fields exist

---

### HL-02: EnhancedCascadePrediction has only 3 levels

**Test Purpose**: Confirm the EnhancedCascadePrediction dataclass has level_1, level_2, level_3 but NOT level_4 or level_5.

**Test Steps**:
1. Import EnhancedCascadePrediction
2. Inspect `__dataclass_fields__`
3. Assert levels 1-3 present
4. Assert levels 4-5 absent

**Expected Results**:
- Only 3 level fields exist, no vestigial references

---

## Test Considerations

### Mock Strategy

- **No external dependencies mocked**: IndicatorFeatureCalculator uses pure numpy arrays and `strategies.tick_indicators` functions which are deterministic numerical computations. No network calls, no database access.
- **Synthetic bar data**: Use `make_bars()` helper with fixed seed for reproducibility.
- **ATR tests**: No mocking needed; `calculate_atr` calls `tick_indicators.atr` internally which is a pure function.

### Boundary Conditions

- Empty bar_history (`[]`)
- None bar_history
- Short bar_history (fewer than MIN_BARS=35)
- Single bar (length 1) -- rejected by `_extract_ohlcv_arrays` which requires `len >= 2`
- Bars with exactly the minimum count for each indicator (e.g., 15 for RSI, 28 for ADX)

### Asynchronous Operations

- None. All computations are synchronous numpy operations.

### Determinism

- All tests use `np.random.seed(42)` in the `make_bars()` helper to ensure reproducible test data.
