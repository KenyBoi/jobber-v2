from __future__ import annotations

import sys
import types

import pandas as pd

symbol_policy = types.ModuleType("services.data_hub.symbol_policy")
symbol_policy.CANONICAL_ANALYSIS_SYMBOLS = ("NQ", "CL", "GC", "ES")
symbol_policy.CANONICAL_CRYPTO_DATA_SYMBOLS = tuple()
symbol_policy.CANONICAL_DATAHUB_SYMBOLS = ("NQ", "CL", "GC", "ES")
symbol_policy.EXECUTION_SYMBOL_BY_ANALYSIS = {"NQ": "MNQ", "CL": "MCL", "GC": "MGC", "ES": "MES"}
symbol_policy.canonicalize_market_data_symbol = lambda symbol: str(symbol).upper()
symbol_policy.derive_execution_symbol = lambda symbol: symbol_policy.EXECUTION_SYMBOL_BY_ANALYSIS.get(
    str(symbol).upper(),
    str(symbol).upper(),
)
symbol_policy.extract_futures_root_symbol = lambda symbol: str(symbol).upper().lstrip("M")
symbol_policy.is_canonical_analysis_symbol = lambda symbol: str(symbol).upper() in symbol_policy.CANONICAL_ANALYSIS_SYMBOLS
symbol_policy.is_canonical_crypto_data_symbol = lambda symbol: False
symbol_policy.is_canonical_datahub_symbol = lambda symbol: str(symbol).upper() in symbol_policy.CANONICAL_DATAHUB_SYMBOLS
symbol_policy.parse_canonical_analysis_symbols = lambda value: [item.strip().upper() for item in str(value).split(",") if item.strip()]
symbol_policy.parse_canonical_datahub_symbols = symbol_policy.parse_canonical_analysis_symbols
symbol_policy.validate_canonical_analysis_symbol = lambda symbol: str(symbol).upper()
symbol_policy.validate_canonical_datahub_symbol = lambda symbol: str(symbol).upper()
sys.modules.setdefault("services.data_hub.symbol_policy", symbol_policy)

from strategies.strategy_builder_v1.algotrendy_seed_bridge import build_seed_specs
from strategies.strategy_builder_v1.indicator_registry import (
    INDICATOR_PARAMETER_REGISTRY,
    LARGE_TRIGGER_REGISTRY_KEY,
    MIDBAND_REGISTRY_KEY,
    OPTIONAL_FINESSE_SIGNAL_REGISTRY_KEY,
    STRUCTURE_CONTEXT_REGISTRY_KEY,
    build_seed_feature_frame,
)
from strategies.strategy_builder_v1.pattern_backtester import ExitRules, PatternBacktest
from strategies.strategy_builder_v1.pattern_definer import Condition, EntryType, Pattern
from strategies.strategy_builder_v1.profitability_analyzer import PatternScore


def _sample_bars(row_count: int = 60) -> pd.DataFrame:
    timestamps = pd.date_range("2026-01-01T00:00:00Z", periods=row_count, freq="min")
    closes = [15000.0 + (index * 0.5) for index in range(row_count)]
    return pd.DataFrame(
        {
            "timestamp_utc": timestamps,
            "open": closes,
            "high": [price + 1.0 for price in closes],
            "low": [price - 1.0 for price in closes],
            "close": [price + 0.25 for price in closes],
            "volume": [100 + (index % 5) for index in range(row_count)],
        }
    )


def test_indicator_parameter_registry_contains_seed_strategy_definitions():
    assert MIDBAND_REGISTRY_KEY in INDICATOR_PARAMETER_REGISTRY
    assert LARGE_TRIGGER_REGISTRY_KEY in INDICATOR_PARAMETER_REGISTRY
    assert STRUCTURE_CONTEXT_REGISTRY_KEY in INDICATOR_PARAMETER_REGISTRY
    assert OPTIONAL_FINESSE_SIGNAL_REGISTRY_KEY in INDICATOR_PARAMETER_REGISTRY

    assert INDICATOR_PARAMETER_REGISTRY[MIDBAND_REGISTRY_KEY].params["window"] == 20
    assert INDICATOR_PARAMETER_REGISTRY[LARGE_TRIGGER_REGISTRY_KEY].aliases == (
        "Large Trigger",
        "Large Trigger Outline",
        "Large Trigger Color",
    )
    assert INDICATOR_PARAMETER_REGISTRY[STRUCTURE_CONTEXT_REGISTRY_KEY].params["atr_period"] == 14
    assert INDICATOR_PARAMETER_REGISTRY[OPTIONAL_FINESSE_SIGNAL_REGISTRY_KEY].optional is True


def test_build_seed_feature_frame_uses_registry_windows():
    bars = _sample_bars()

    feature_frame = build_seed_feature_frame(bars, "NQ")

    assert not feature_frame.empty
    assert "MidBand" in feature_frame.columns
    assert "Large Trigger Average" in feature_frame.columns
    assert "MACD Line" in feature_frame.columns

    midband_window = INDICATOR_PARAMETER_REGISTRY[MIDBAND_REGISTRY_KEY].params["window"]
    large_trigger_window = INDICATOR_PARAMETER_REGISTRY[LARGE_TRIGGER_REGISTRY_KEY].params["window"]

    expected_midband = bars["close"].rolling(window=midband_window, min_periods=midband_window).mean().iloc[-1]
    expected_large_trigger = (
        bars["close"].rolling(window=large_trigger_window, min_periods=large_trigger_window).mean().iloc[-1]
    )

    assert feature_frame.iloc[-1]["MidBand"] == expected_midband
    assert feature_frame.iloc[-1]["Large Trigger Average"] == expected_large_trigger


def test_generated_seed_strategy_code_references_shared_indicator_registry():
    pattern = Pattern(
        conditions=[Condition(column="MidBand", operator=">", value="close")],
        entry_side=EntryType.LONG,
        name="MidBand > close (LONG)",
    )
    backtest = PatternBacktest(
        pattern=pattern,
        sample_size=42,
        optimal_exit_rules=ExitRules(4.0, 2.0, 10),
    )
    score = PatternScore(
        pattern_backtest=backtest,
        win_rate=0.8,
        profit_factor=2.0,
        expectancy=1.0,
        rank=1,
        approved=True,
    )

    specs = build_seed_specs(
        [score],
        symbol="NQ",
        timeframe="1m",
        datahub_days=1,
        source_label="datahub:test",
    )

    assert len(specs) == 1
    code = specs[0].code
    assert "from strategies.strategy_builder_v1.indicator_registry import (" in code
    assert "build_seed_feature_frame" in code
    assert "INDICATOR_PARAMETER_REGISTRY" in code
    assert "MIDBAND_REGISTRY_KEY" in code
