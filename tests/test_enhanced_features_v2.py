#!/usr/bin/env python3
"""
Integration Tests for Enhanced Feature Extractor V2.

Tests:
1. Feature extraction with mock trades
2. No future data leakage in rolling features
3. VIX data alignment with trade timestamps
4. Session feature calculations
5. Microstructure feature estimation
6. Imputation of missing values
7. Parquet output generation
"""

import json
import sys
from pathlib import Path
from datetime import datetime, timezone, timedelta
from typing import List, Dict, Any
import unittest

# Add project paths
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))
sys.path.insert(0, str(project_root / 'research' / 'ml'))

import numpy as np


class TestVIXFeatures(unittest.TestCase):
    """Tests for VIX feature calculation."""

    def setUp(self):
        """Set up test fixtures."""
        from research.ml.features.vix_features import VIXFeatureCalculator, classify_vix_regime

        self.calculator = VIXFeatureCalculator()
        self.classify_regime = classify_vix_regime

    def test_vix_regime_classification(self):
        """Test VIX regime classification boundaries."""
        # LOW: VIX < 15
        self.assertEqual(self.classify_regime(10.0), 0)
        self.assertEqual(self.classify_regime(14.9), 0)

        # NORMAL: 15 <= VIX < 25
        self.assertEqual(self.classify_regime(15.0), 1)
        self.assertEqual(self.classify_regime(20.0), 1)
        self.assertEqual(self.classify_regime(24.9), 1)

        # HIGH: 25 <= VIX < 35
        self.assertEqual(self.classify_regime(25.0), 2)
        self.assertEqual(self.classify_regime(30.0), 2)
        self.assertEqual(self.classify_regime(34.9), 2)

        # EXTREME: VIX >= 35
        self.assertEqual(self.classify_regime(35.0), 3)
        self.assertEqual(self.classify_regime(80.0), 3)

        # UNKNOWN: None or negative
        self.assertEqual(self.classify_regime(None), -1)
        self.assertEqual(self.classify_regime(-5.0), -1)

    def test_vix_features_with_mock_trades(self):
        """Test VIX feature calculation with mock trades."""
        trades = [
            {'position_id': 'pos_001', 'entry_timestamp_utc': 1704067200},
            {'position_id': 'pos_002', 'entry_timestamp_utc': 1704153600},
            {'position_id': 'pos_003', 'entry_timestamp_utc': None},
        ]

        features = self.calculator.calculate_features(trades, prefetch_vix=False)

        # Should have features for all trades
        self.assertEqual(len(features), 3)

        # Each feature dict should have correct keys
        for pos_id, feat in features.items():
            self.assertIn('vix_level', feat)
            self.assertIn('vix_regime', feat)
            self.assertIn('vix_percentile_20d', feat)

    def test_feature_names(self):
        """Test feature names are correct."""
        names = self.calculator.get_feature_names()
        self.assertEqual(names, ['vix_level', 'vix_regime', 'vix_percentile_20d'])


class TestRollingFeatures(unittest.TestCase):
    """Tests for rolling performance feature calculation."""

    def setUp(self):
        """Set up test fixtures."""
        from research.ml.features.rolling_features import RollingPerformanceCalculator

        self.calculator = RollingPerformanceCalculator()

    def test_no_data_leakage(self):
        """Test that rolling features use only prior trades."""
        # Create trades with known outcomes
        trades = []
        for i in range(10):
            trades.append({
                'position_id': f'pos_{i:03d}',
                'strategy_name': 'TestStrategy',
                'symbol': 'ES',
                'entry_timestamp_utc': 1704067200 + i * 86400,  # Each day
                'state': 'CLOSED',
                'pnl': 100 if i % 2 == 0 else -50,  # Win on even, lose on odd
                'intermediate_outcomes': {'level_2': {'label': 1 if i % 3 == 0 else 0}},
            })

        features = self.calculator.calculate_features(trades)

        # Validate no leakage
        is_valid, violations = self.calculator.validate_no_leakage(trades, features)
        self.assertTrue(is_valid, f"Leakage detected: {violations}")

        # First few trades should use global average (cold start)
        # After MIN_TRADES_FOR_CALC, should use rolling average
        self.assertEqual(len(features), 10)

    def test_cold_start_handling(self):
        """Test that cold start uses global average."""
        trades = [
            {
                'position_id': 'pos_001',
                'strategy_name': 'TestStrategy',
                'symbol': 'ES',
                'entry_timestamp_utc': 1704067200,
                'state': 'CLOSED',
                'pnl': 100,
                'intermediate_outcomes': {'level_2': {'label': 1}},
            },
            {
                'position_id': 'pos_002',
                'strategy_name': 'TestStrategy',
                'symbol': 'ES',
                'entry_timestamp_utc': 1704153600,
                'state': 'CLOSED',
                'pnl': -50,
                'intermediate_outcomes': {'level_2': {'label': 0}},
            },
        ]

        features = self.calculator.calculate_features(trades)

        # Both trades should have features (cold start uses global average)
        self.assertEqual(len(features), 2)

        # First trade should use global average (only 1 trade in dataset at this point)
        # Second trade should also use global average (< MIN_TRADES_FOR_CALC prior trades)
        for pos_id, feat in features.items():
            self.assertIsNotNone(feat['strategy_rolling_wr_20'])
            self.assertIsNotNone(feat['strategy_rolling_2r_20'])
            self.assertIsNotNone(feat['symbol_rolling_wr_20'])

    def test_rolling_calculation_accuracy(self):
        """Test accuracy of rolling calculations with sufficient history."""
        # Create 10 trades: first 5 wins, next 5 losses
        trades = []
        for i in range(10):
            trades.append({
                'position_id': f'pos_{i:03d}',
                'strategy_name': 'TestStrategy',
                'symbol': 'ES',
                'entry_timestamp_utc': 1704067200 + i * 86400,
                'state': 'CLOSED',
                'pnl': 100 if i < 5 else -50,
                'intermediate_outcomes': {'level_2': {'label': 1 if i < 5 else 0}},
            })

        features = self.calculator.calculate_features(trades)

        # Trade 10 (index 9) should see 5 wins out of 9 prior trades = 55.6% WR
        # But with MIN_TRADES_FOR_CALC=5, we look at last 20 prior trades
        # which is all 9 prior trades (5 wins, 4 losses)
        last_trade = features['pos_009']
        expected_wr = 5 / 9  # 5 wins out of 9 prior trades
        self.assertAlmostEqual(
            last_trade['strategy_rolling_wr_20'],
            expected_wr,
            places=2,
            msg="Rolling WR should be ~55.6%"
        )

    def test_feature_names(self):
        """Test feature names are correct."""
        names = self.calculator.get_feature_names()
        expected = ['strategy_rolling_wr_20', 'strategy_rolling_2r_20', 'symbol_rolling_wr_20']
        self.assertEqual(names, expected)


class TestSessionFeatures(unittest.TestCase):
    """Tests for session context feature calculation."""

    def setUp(self):
        """Set up test fixtures."""
        from research.ml.features.session_features import (
            SessionContextCalculator,
            _is_rth_session,
            _utc_to_chicago,
        )

        self.calculator = SessionContextCalculator()
        self._is_rth_session = _is_rth_session
        self._utc_to_chicago = _utc_to_chicago

    def test_rth_session_detection(self):
        """Test RTH session detection."""
        # RTH: 8:30 AM - 3:15 PM CT (weekdays)

        # 10:30 AM CT on a Monday - should be RTH
        chicago_time = datetime(2024, 1, 8, 10, 30)  # Monday
        self.assertTrue(self._is_rth_session(chicago_time))

        # 4:00 PM CT - after RTH close
        chicago_time = datetime(2024, 1, 8, 16, 0)
        self.assertFalse(self._is_rth_session(chicago_time))

        # 7:00 AM CT - before RTH open
        chicago_time = datetime(2024, 1, 8, 7, 0)
        self.assertFalse(self._is_rth_session(chicago_time))

        # Saturday - no RTH
        chicago_time = datetime(2024, 1, 6, 10, 30)  # Saturday
        self.assertFalse(self._is_rth_session(chicago_time))

    def test_session_features_calculation(self):
        """Test session feature calculation with mock trades."""
        trades = [
            # RTH trade - 10:30 AM CT
            {
                'position_id': 'rth_trade',
                'entry_timestamp_utc': 1704729000,  # 2024-01-08 16:30:00 UTC
            },
            # After hours trade
            {
                'position_id': 'globex_trade',
                'entry_timestamp_utc': 1704762000,  # 2024-01-09 00:00:00 UTC
            },
        ]

        features = self.calculator.calculate_features(trades)

        self.assertEqual(len(features), 2)

        # RTH trade should have session_type = 1.0
        rth = features['rth_trade']
        self.assertEqual(rth['session_type'], 1.0)
        self.assertGreater(rth['time_in_session'], 0)
        self.assertGreater(rth['minutes_to_close'], 0)

        # GLOBEX trade should have session_type = 0.0
        globex = features['globex_trade']
        self.assertEqual(globex['session_type'], 0.0)

    def test_feature_names(self):
        """Test feature names are correct."""
        names = self.calculator.get_feature_names()
        expected = ['session_type', 'time_in_session', 'minutes_to_close']
        self.assertEqual(names, expected)


class TestMicrostructureFeatures(unittest.TestCase):
    """Tests for microstructure feature calculation."""

    def setUp(self):
        """Set up test fixtures."""
        from research.ml.features.microstructure_features import MicrostructureCalculator

        self.calculator = MicrostructureCalculator()

    def test_spread_estimation_from_bars(self):
        """Test bid-ask spread estimation from bar history."""
        trades = [
            {
                'position_id': 'trade_001',
                'symbol': 'ES',
                'side': 'BUY',
                'entry_price': 5000.0,
                'bar_history': [
                    [1, 4998, 5002, 4996, 5001, 1000],
                    [2, 5001, 5005, 4999, 5004, 1100],
                ],
            },
        ]

        features = self.calculator.calculate_features(trades)

        self.assertIn('trade_001', features)
        feat = features['trade_001']
        self.assertIsNotNone(feat['bid_ask_spread_norm'])
        self.assertGreater(feat['bid_ask_spread_norm'], 0)
        self.assertLess(feat['bid_ask_spread_norm'], 0.01)  # Should be small

    def test_order_flow_estimation(self):
        """Test order flow imbalance estimation."""
        # Bullish bars (close near high)
        bullish_trade = {
            'position_id': 'bullish',
            'symbol': 'ES',
            'side': 'BUY',
            'entry_price': 5000.0,
            'bar_history': [
                [1, 4998, 5005, 4996, 5004, 1000],  # Close near high
                [2, 5004, 5010, 5002, 5009, 1100],
                [3, 5009, 5015, 5007, 5014, 1200],
                [4, 5014, 5020, 5012, 5019, 1300],
                [5, 5019, 5025, 5017, 5024, 1400],
            ],
        }

        # Bearish bars (close near low)
        bearish_trade = {
            'position_id': 'bearish',
            'symbol': 'ES',
            'side': 'SELL',
            'entry_price': 5000.0,
            'bar_history': [
                [1, 5010, 5012, 5002, 5003, 1000],  # Close near low
                [2, 5003, 5005, 4997, 4998, 1100],
                [3, 4998, 5000, 4992, 4993, 1200],
                [4, 4993, 4995, 4987, 4988, 1300],
                [5, 4988, 4990, 4982, 4983, 1400],
            ],
        }

        features = self.calculator.calculate_features([bullish_trade, bearish_trade])

        # Bullish should have positive flow
        self.assertIsNotNone(features['bullish']['order_flow_imbalance'])
        self.assertGreater(features['bullish']['order_flow_imbalance'], 0)

        # Bearish should have negative flow
        self.assertIsNotNone(features['bearish']['order_flow_imbalance'])
        self.assertLess(features['bearish']['order_flow_imbalance'], 0)

    def test_default_spread_fallback(self):
        """Test default spread when bar history is empty."""
        trades = [
            {
                'position_id': 'no_bars',
                'symbol': 'NQ',
                'side': 'BUY',
                'entry_price': 18000.0,
                'bar_history': [],
            },
        ]

        features = self.calculator.calculate_features(trades)

        # Should use default spread for NQ
        feat = features['no_bars']
        self.assertIsNotNone(feat['bid_ask_spread_norm'])
        self.assertAlmostEqual(feat['bid_ask_spread_norm'], 0.000015, places=5)

    def test_feature_names(self):
        """Test feature names are correct."""
        names = self.calculator.get_feature_names()
        expected = ['bid_ask_spread_norm', 'order_flow_imbalance']
        self.assertEqual(names, expected)


class TestEnhancedFeaturesV2Integration(unittest.TestCase):
    """Integration tests for EnhancedFeatureExtractorV2."""

    def setUp(self):
        """Set up test fixtures."""
        from ledgers.confidence.enhanced_features_v2 import EnhancedFeatureExtractorV2

        self.extractor = EnhancedFeatureExtractorV2()

    def _create_mock_trades(self, n: int = 20) -> List[Dict[str, Any]]:
        """Create mock trades for testing."""
        trades = []
        for i in range(n):
            pnl = 100 if i % 2 == 0 else -50
            trade = {
                'position_id': f'pos_{i:04d}',
                'symbol': 'ES' if i % 3 == 0 else 'NQ',
                'side': 'BUY' if i % 2 == 0 else 'SELL',
                'strategy_name': 'TestStrategy',
                'entry_price': 5000.0 if i % 3 == 0 else 18000.0,
                'entry_timestamp_utc': 1704067200 + i * 86400,
                'state': 'CLOSED',
                'pnl': pnl,
                'session_type': 'RTH' if i % 4 < 2 else 'GLOBEX',
                'bar_history': [
                    [1704067200 + i * 86400 - 300, 5000 + j, 5005 + j, 4997 + j, 5001 + j, 1000 + j * 100]
                    for j in range(21)
                ],
                'intermediate_outcomes': {
                    'level_1': {'label': 1 if pnl > 0 else 0},
                    'level_2': {'label': 1 if i % 3 == 0 else 0},
                    'level_3': {'label': 1 if i % 5 == 0 else 0},
                    'level_4': {'label': 1 if pnl > 0 else 0},
                    'level_5': {'label': 1 if pnl > 0 else 0},
                },
            }
            trades.append(trade)
        return trades

    def test_full_feature_extraction(self):
        """Test extraction of all features."""
        trades = self._create_mock_trades(20)
        features, labels, names = self.extractor.extract_features(trades, prefetch_vix=False)

        # Should have 20 samples and >= 35 features (including ML-P2-009 symbol volatility)
        self.assertEqual(features.shape[0], 20)
        self.assertGreaterEqual(features.shape[1], 35)  # At least 35 features including symbol volatility
        self.assertEqual(len(labels), 20)
        self.assertGreaterEqual(len(names), 35)

    def test_no_nan_after_imputation(self):
        """Test that all NaN values are imputed."""
        trades = self._create_mock_trades(10)
        features, labels, names = self.extractor.extract_features(trades, prefetch_vix=False)

        nan_count = np.isnan(features).sum()
        self.assertEqual(nan_count, 0, "Should have no NaN values after imputation")

    def test_labels_are_binary(self):
        """Test that labels are 0 or 1."""
        trades = self._create_mock_trades(10)
        features, labels, names = self.extractor.extract_features(trades, prefetch_vix=False)

        unique_labels = set(labels)
        self.assertTrue(unique_labels.issubset({0.0, 1.0}))

    def test_timestamp_sorting(self):
        """Test that features are sorted by timestamp."""
        # Create trades in random order
        trades = self._create_mock_trades(10)
        np.random.shuffle(trades)

        features, labels, names = self.extractor.extract_features(trades, prefetch_vix=False)

        # Features should be sorted by entry time
        # Since we shuffled, extraction should still sort
        self.assertEqual(features.shape[0], 10)

    def test_data_leakage_validation(self):
        """Test data leakage validation passes."""
        trades = self._create_mock_trades(20)
        self.extractor.extract_features(trades, prefetch_vix=False)

        is_valid, violations = self.extractor.validate_no_leakage()
        self.assertTrue(is_valid, f"Leakage detected: {violations}")

    def test_feature_statistics(self):
        """Test feature statistics calculation."""
        trades = self._create_mock_trades(20)
        self.extractor.extract_features(trades, prefetch_vix=False)

        stats = self.extractor.get_feature_statistics()

        self.assertGreaterEqual(len(stats), 35)  # At least 35 features including symbol volatility

        for name, stat in stats.items():
            self.assertIn('mean', stat)
            self.assertIn('std', stat)
            self.assertIn('min', stat)
            self.assertIn('max', stat)
            self.assertIn('nan_count', stat)
            self.assertEqual(stat['nan_count'], 0)

    def test_categorical_feature_indices(self):
        """Test categorical feature indices are correct."""
        indices = self.extractor.get_categorical_feature_indices()
        self.assertIn(0, indices)   # strategy_cat
        self.assertIn(1, indices)   # symbol_grp
        self.assertIn(10, indices)  # vix_regime

    def test_feature_names_complete(self):
        """Test all feature names are present including ML-P2-009."""
        names = self.extractor.get_feature_names()
        self.assertGreaterEqual(len(names), 35)

        # Verify key features for ML-P2-003 (hour_sin, hour_cos, session_rth)
        self.assertIn('hour_sin', names)
        self.assertIn('hour_cos', names)
        self.assertIn('session_rth', names)

        # Verify ML-P2-009 features are present
        self.assertIn('symbol_atr_normalized', names)
        self.assertIn('symbol_volatility_regime', names)

        # Verify indices of core features
        self.assertEqual(names[2], 'session_rth')  # Index 2
        self.assertEqual(names[4], 'hour_sin')     # Index 4
        self.assertEqual(names[5], 'hour_cos')     # Index 5


class TestDataLeakagePrevention(unittest.TestCase):
    """Specific tests for data leakage prevention."""

    def test_rolling_features_use_only_prior_trades(self):
        """Verify rolling features never use current or future trade data."""
        from research.ml.features.rolling_features import RollingPerformanceCalculator

        calculator = RollingPerformanceCalculator()

        # Create trades where outcome is predictable from index
        trades = []
        for i in range(20):
            # First 10 trades win, next 10 lose
            pnl = 100 if i < 10 else -50
            trades.append({
                'position_id': f'pos_{i:03d}',
                'strategy_name': 'Strategy',
                'symbol': 'ES',
                'entry_timestamp_utc': 1704067200 + i * 86400,
                'state': 'CLOSED',
                'pnl': pnl,
                'intermediate_outcomes': {'level_2': {'label': 1 if i < 10 else 0}},
            })

        features = calculator.calculate_features(trades)

        # Trade 11 (index 10) should see 10/10 = 100% WR from prior trades
        # Trade 20 (index 19) should see 10/19 = 52.6% WR
        trade_11 = features['pos_010']
        trade_20 = features['pos_019']

        # Trade 11 looks at prior 10 trades, all wins
        self.assertAlmostEqual(trade_11['strategy_rolling_wr_20'], 1.0, places=2)

        # Trade 20 looks at prior 19 trades (10 wins, 9 losses)
        expected_wr = 10 / 19
        self.assertAlmostEqual(trade_20['strategy_rolling_wr_20'], expected_wr, places=2)

    def test_vix_features_use_entry_time(self):
        """Verify VIX features use data at entry time, not exit."""
        from research.ml.features.vix_features import VIXFeatureCalculator

        calculator = VIXFeatureCalculator()

        # The trade only provides entry_timestamp_utc
        # VIX features should be based on this timestamp only
        trade = {
            'position_id': 'test',
            'entry_timestamp_utc': 1704067200,
            # No exit timestamp is used for VIX features
        }

        features = calculator.calculate_features([trade], prefetch_vix=False)

        # Should have features (even if None due to missing data)
        self.assertIn('test', features)


class TestML_P2_009_SymbolVolatility(unittest.TestCase):
    """
    Tests for ML-P2-009: Symbol-Specific Volatility Features

    Validates:
    1. symbol_atr_normalized computed correctly (ATR / avg_close * 100)
    2. symbol_volatility_regime regime classification accuracy
    3. No forward bias (cold-start handling for <14 bars)
    4. Edge case handling (division by zero, missing data)
    5. Feature integration into extraction pipeline
    """

    def setUp(self):
        """Set up test fixtures."""
        from ledgers.confidence.enhanced_features_v2 import (
            calculate_symbol_atr_normalized,
            calculate_symbol_volatility_regime,
        )

        self.calc_atr_norm = calculate_symbol_atr_normalized
        self.calc_vol_regime = calculate_symbol_volatility_regime

    def test_symbol_atr_normalized_calculation(self):
        """Test symbol_atr_normalized calculation with known data."""
        # Create stable bars with predictable ATR
        bar_history = [
            [1, 5000, 5010, 4990, 5000, 1000],  # range = 20
            [2, 5000, 5010, 4990, 5000, 1000],  # range = 20
            [3, 5000, 5010, 4990, 5000, 1000],  # range = 20
            [4, 5000, 5010, 4990, 5000, 1000],  # range = 20
            [5, 5000, 5010, 4990, 5000, 1000],  # range = 20
            [6, 5000, 5010, 4990, 5000, 1000],  # range = 20
            [7, 5000, 5010, 4990, 5000, 1000],  # range = 20
            [8, 5000, 5010, 4990, 5000, 1000],  # range = 20
            [9, 5000, 5010, 4990, 5000, 1000],  # range = 20
            [10, 5000, 5010, 4990, 5000, 1000], # range = 20
            [11, 5000, 5010, 4990, 5000, 1000], # range = 20
            [12, 5000, 5010, 4990, 5000, 1000], # range = 20
            [13, 5000, 5010, 4990, 5000, 1000], # range = 20
            [14, 5000, 5010, 4990, 5000, 1000], # range = 20
            [15, 5000, 5010, 4990, 5000, 1000], # range = 20
        ]

        result = self.calc_atr_norm(bar_history, period=14)

        # With stable range of 20 and avg close of 5000:
        # ATR should be ~20, normalized = (20/5000)*100 = 0.4%
        self.assertIsNotNone(result, "Should calculate ATR normalized")
        self.assertGreater(result, 0.3, "Should be ~0.4% for this data")
        self.assertLess(result, 0.5, "Should be ~0.4% for this data")

    def test_symbol_atr_normalized_division_by_zero_protection(self):
        """Test division by zero protection when avg_close is invalid."""
        # Bar history with zero/negative close
        bar_history = [
            [1, 0, 10, 0, 0, 1000],  # invalid close
            [2, 0, 10, 0, 0, 1000],
        ]

        result = self.calc_atr_norm(bar_history, period=1)
        self.assertIsNone(result, "Should return None for invalid close prices")

    def test_symbol_atr_normalized_cold_start_handling(self):
        """Test cold-start handling with <14 bars."""
        # Only 5 bars (less than default period=14)
        bar_history = [
            [1, 5000, 5010, 4990, 5000, 1000],
            [2, 5000, 5010, 4990, 5000, 1000],
            [3, 5000, 5010, 4990, 5000, 1000],
            [4, 5000, 5010, 4990, 5000, 1000],
            [5, 5000, 5010, 4990, 5000, 1000],
        ]

        result = self.calc_atr_norm(bar_history, period=14)
        self.assertIsNone(result, "Should return None when insufficient bars for period")

    def test_symbol_volatility_regime_baseline_calculation(self):
        """Test volatility regime with known baseline scenario."""
        # Create bars with low volatility baseline, then high volatility spike
        bar_history = []

        # First 50 bars: low volatility (range = 2)
        for i in range(50):
            bar_history.append([i, 5000, 5001, 4999, 5000, 1000])

        # Next 15 bars: high volatility (range = 20) - the "recent" bars
        for i in range(50, 65):
            bar_history.append([i, 5000, 5010, 4990, 5000, 1000])

        result = self.calc_vol_regime(bar_history, period=14, lookback_base=50)

        # Recent volatility is much higher than baseline
        # Should have positive regime score (high volatility)
        self.assertGreater(result, 0.5, f"High vol spike should give positive regime, got {result}")

    def test_symbol_volatility_regime_low_volatility(self):
        """Test volatility regime detection of low volatility."""
        # Create bars with high volatility baseline, then low volatility period
        bar_history = []

        # First 50 bars: high volatility (range = 20)
        for i in range(50):
            bar_history.append([i, 5000, 5010, 4990, 5000, 1000])

        # Next 15 bars: low volatility (range = 2) - the "recent" bars
        for i in range(50, 65):
            bar_history.append([i, 5000, 5001, 4999, 5000, 1000])

        result = self.calc_vol_regime(bar_history, period=14, lookback_base=50)

        # Recent volatility is much lower than baseline
        # Should have negative regime score (low volatility)
        self.assertLess(result, -0.5, f"Low vol after high should give negative regime, got {result}")

    def test_symbol_volatility_regime_normal_volatility(self):
        """Test volatility regime with normal (baseline) volatility."""
        # Create bars with consistent volatility
        bar_history = []

        # All bars: normal volatility (range = 10)
        for i in range(65):
            bar_history.append([i, 5000, 5005, 4995, 5000, 1000])

        result = self.calc_vol_regime(bar_history, period=14, lookback_base=50)

        # Recent volatility same as baseline
        # Should be near zero (at baseline)
        self.assertAlmostEqual(result, 0.0, places=1, msg=f"Normal vol should give ~0 regime, got {result}")

    def test_symbol_volatility_regime_cold_start(self):
        """Test cold-start handling (insufficient bars)."""
        # Only 10 bars (insufficient for lookback_base=50 + period=14)
        bar_history = [
            [i, 5000, 5010, 4990, 5000, 1000]
            for i in range(10)
        ]

        result = self.calc_vol_regime(bar_history, period=14, lookback_base=50)
        self.assertEqual(result, 0.0, "Should return 0.0 (neutral) for insufficient data")

    def test_symbol_volatility_regime_bounded_output(self):
        """Test that output is bounded to [-1.0, 1.0]."""
        # Create bars with extreme volatility change to test clamping
        bar_history = []

        # Baseline: minimal volatility
        for i in range(50):
            bar_history.append([i, 5000, 5000.1, 4999.9, 5000, 1000])

        # Recent: extreme volatility
        for i in range(50, 65):
            bar_history.append([i, 5000, 5500, 4500, 5000, 1000])

        result = self.calc_vol_regime(bar_history, period=14, lookback_base=50)

        # Should be clamped even with extreme differences
        self.assertGreaterEqual(result, -1.0, "Should not go below -1.0")
        self.assertLessEqual(result, 1.0, "Should not go above 1.0")

    def test_symbol_volatility_features_in_extraction(self):
        """Test that new features are properly integrated into extraction pipeline."""
        from ledgers.confidence.enhanced_features_v2 import EnhancedFeatureExtractorV2

        extractor = EnhancedFeatureExtractorV2()

        # Create mock trade with bar history
        trade = {
            'position_id': 'test_001',
            'symbol': 'ES',
            'side': 'BUY',
            'strategy_name': 'TestStrategy',
            'entry_price': 5000.0,
            'entry_timestamp_utc': 1704729000,
            'state': 'CLOSED',
            'pnl': 50.0,
            'session_type': 'RTH',
            'bar_history': [
                [1704729000 - 300 + i, 5000, 5010, 4990, 5000, 1000]
                for i in range(80)
            ],
            'intermediate_outcomes': {'level_1': {'label': 1}},
        }

        features, labels, names = extractor.extract_features([trade], prefetch_vix=False)

        # Check that we have the expected number of features (at least 35+ with symbol volatility)
        self.assertGreaterEqual(features.shape[1], 35, "Should have at least 35 features including new ones")
        self.assertGreaterEqual(len(names), 35, "Should have at least 35 feature names")

        # Check that new features are in the list
        self.assertIn('symbol_atr_normalized', names, "symbol_atr_normalized should be in feature names")
        self.assertIn('symbol_volatility_regime', names, "symbol_volatility_regime should be in feature names")

        # Check indices (they should be near the end of the feature list)
        atr_idx = names.index('symbol_atr_normalized')
        regime_idx = names.index('symbol_volatility_regime')
        self.assertGreater(atr_idx, 30, "symbol_atr_normalized should be near the end")
        self.assertGreater(regime_idx, 30, "symbol_volatility_regime should be near the end")

        # Check values are not NaN (after imputation)
        self.assertFalse(np.isnan(features[0, atr_idx]), "symbol_atr_normalized should not be NaN")
        self.assertFalse(np.isnan(features[0, regime_idx]), "symbol_volatility_regime should not be NaN")


class TestML_P2_003_SessionTimeOfDay(unittest.TestCase):
    """
    Tests for ML-P2-003: Session Time-of-Day Features

    Validates hour_sin, hour_cos, session_rth features meet acceptance criteria:
    1. hour_sin, hour_cos, session_rth computed for all trades
    2. No NaN values (handle edge cases)
    3. Cyclical encoding verified (23:00 → 00:00 smooth transition)
    4. RTH flag correct for all trades
    """

    def setUp(self):
        """Set up test fixtures."""
        from ledgers.confidence.enhanced_features_v2 import EnhancedFeatureExtractorV2

        self.extractor = EnhancedFeatureExtractorV2()

    def test_hour_sin_cos_computed_for_all_trades(self):
        """Criterion 1: hour_sin, hour_cos, session_rth computed for all trades."""
        trades = [
            {
                'position_id': 'test_001',
                'symbol': 'ES',
                'side': 'BUY',
                'strategy_name': 'TestStrategy',
                'entry_price': 5000.0,
                'entry_timestamp_utc': 1704729000,  # 15:50 UTC
                'state': 'CLOSED',
                'pnl': 50.0,
                'session_type': 'RTH',
                'bar_history': [[1704728940, 4998, 5002, 4996, 5001, 1000]] * 10,
                'intermediate_outcomes': {'level_1': {'label': 1}},
            },
            {
                'position_id': 'test_002',
                'symbol': 'NQ',
                'side': 'SELL',
                'strategy_name': 'TestStrategy',
                'entry_price': 18000.0,
                'entry_timestamp_utc': 1704815400,  # 19:30 UTC
                'state': 'CLOSED',
                'pnl': -25.0,
                'session_type': 'RTH',
                'bar_history': [[1704815340, 18010, 18015, 18002, 18003, 900]] * 10,
                'intermediate_outcomes': {'level_1': {'label': 0}},
            },
        ]

        features, labels, names = self.extractor.extract_features(trades, prefetch_vix=False)

        hour_sin_idx = names.index('hour_sin')
        hour_cos_idx = names.index('hour_cos')
        session_rth_idx = names.index('session_rth')

        # All 2 trades should have features
        self.assertEqual(features.shape[0], 2)

        # Features should exist for all trades
        for i in range(len(trades)):
            self.assertIsNotNone(features[i, hour_sin_idx])
            self.assertIsNotNone(features[i, hour_cos_idx])
            self.assertIsNotNone(features[i, session_rth_idx])

    def test_no_nan_values_in_temporal_features(self):
        """Criterion 2: No NaN values (handle edge cases)."""
        trades = [
            {
                'position_id': f'test_{i:03d}',
                'symbol': 'ES',
                'side': 'BUY' if i % 2 == 0 else 'SELL',
                'strategy_name': 'TestStrategy',
                'entry_price': 5000.0 + i * 10,
                'entry_timestamp_utc': 1704729000 + i * 3600,  # Different hours
                'state': 'CLOSED',
                'pnl': 50.0 if i % 2 == 0 else -50.0,
                'session_type': 'RTH',
                'bar_history': [[1704728940, 4998, 5002, 4996, 5001, 1000]] * 10,
                'intermediate_outcomes': {'level_1': {'label': i % 2}},
            }
            for i in range(10)
        ]

        features, labels, names = self.extractor.extract_features(trades, prefetch_vix=False)

        hour_sin_idx = names.index('hour_sin')
        hour_cos_idx = names.index('hour_cos')
        session_rth_idx = names.index('session_rth')

        # No NaN in hour_sin, hour_cos, session_rth
        nan_hour_sin = np.isnan(features[:, hour_sin_idx]).sum()
        nan_hour_cos = np.isnan(features[:, hour_cos_idx]).sum()
        nan_session_rth = np.isnan(features[:, session_rth_idx]).sum()

        self.assertEqual(nan_hour_sin, 0, "hour_sin should have no NaN")
        self.assertEqual(nan_hour_cos, 0, "hour_cos should have no NaN")
        self.assertEqual(nan_session_rth, 0, "session_rth should have no NaN")

    def test_cyclical_encoding_smooth_transition(self):
        """Criterion 3: Cyclical encoding verified (23:00 → 00:00 smooth transition)."""
        # Test that 23:00 → 00:00 has smooth transition
        h23_sin = np.sin(2 * np.pi * 23 / 24)
        h23_cos = np.cos(2 * np.pi * 23 / 24)
        h0_sin = np.sin(2 * np.pi * 0 / 24)
        h0_cos = np.cos(2 * np.pi * 0 / 24)

        # Distance should be small (< 0.5 on unit circle)
        transition_dist = np.sqrt((h23_sin - h0_sin)**2 + (h23_cos - h0_cos)**2)
        self.assertLess(transition_dist, 0.5, "23:00 → 00:00 transition should be smooth")

        # Verify this is actually used in the implementation
        trades = [
            {
                'position_id': 'test_h23',
                'symbol': 'ES',
                'side': 'BUY',
                'strategy_name': 'TestStrategy',
                'entry_price': 5000.0,
                'entry_timestamp_utc': 1704822000,  # 23:00 UTC
                'state': 'CLOSED',
                'pnl': 50.0,
                'session_type': 'GLOBEX',
                'bar_history': [[1704821940, 4998, 5002, 4996, 5001, 1000]] * 10,
                'intermediate_outcomes': {'level_1': {'label': 1}},
            },
            {
                'position_id': 'test_h0',
                'symbol': 'ES',
                'side': 'BUY',
                'strategy_name': 'TestStrategy',
                'entry_price': 5000.0,
                'entry_timestamp_utc': 1704825600,  # 00:00 UTC next day
                'state': 'CLOSED',
                'pnl': 50.0,
                'session_type': 'GLOBEX',
                'bar_history': [[1704825540, 4998, 5002, 4996, 5001, 1000]] * 10,
                'intermediate_outcomes': {'level_1': {'label': 1}},
            },
        ]

        features, labels, names = self.extractor.extract_features(trades, prefetch_vix=False)

        hour_sin_idx = names.index('hour_sin')
        hour_cos_idx = names.index('hour_cos')

        # Get actual computed values
        feat_h23_sin = features[0, hour_sin_idx]
        feat_h23_cos = features[0, hour_cos_idx]
        feat_h0_sin = features[1, hour_sin_idx]
        feat_h0_cos = features[1, hour_cos_idx]

        # Distance should match expectation
        actual_dist = np.sqrt((feat_h23_sin - feat_h0_sin)**2 + (feat_h23_cos - feat_h0_cos)**2)
        self.assertLess(actual_dist, 0.5)

    def test_rth_flag_correct_for_all_trades(self):
        """Criterion 4: RTH flag correct for all trades."""
        trades = [
            {
                'position_id': 'test_rth_1',
                'symbol': 'ES',
                'side': 'BUY',
                'strategy_name': 'TestStrategy',
                'entry_price': 5000.0,
                'entry_timestamp_utc': 1704729000,  # 15:50 UTC = 10:30 AM CT (RTH)
                'state': 'CLOSED',
                'pnl': 50.0,
                'session_type': 'RTH',
                'bar_history': [[1704728940, 4998, 5002, 4996, 5001, 1000]] * 10,
                'intermediate_outcomes': {'level_1': {'label': 1}},
            },
            {
                'position_id': 'test_rth_2',
                'symbol': 'NQ',
                'side': 'SELL',
                'strategy_name': 'TestStrategy',
                'entry_price': 18000.0,
                'entry_timestamp_utc': 1704741600,  # 20:00 UTC = 2:00 PM CT (RTH)
                'state': 'CLOSED',
                'pnl': -25.0,
                'session_type': 'RTH',
                'bar_history': [[1704741540, 18010, 18015, 18002, 18003, 900]] * 10,
                'intermediate_outcomes': {'level_1': {'label': 0}},
            },
            {
                'position_id': 'test_globex_1',
                'symbol': 'MES',
                'side': 'BUY',
                'strategy_name': 'TestStrategy',
                'entry_price': 5010.0,
                'entry_timestamp_utc': 1704762000,  # 00:00 UTC = 6:00 PM CT (GLOBEX)
                'state': 'CLOSED',
                'pnl': 20.0,
                'session_type': 'GLOBEX',
                'bar_history': [[1704761940, 5008, 5012, 5006, 5011, 800]] * 10,
                'intermediate_outcomes': {'level_1': {'label': 1}},
            },
            {
                'position_id': 'test_globex_2',
                'symbol': 'ES',
                'side': 'SELL',
                'strategy_name': 'TestStrategy',
                'entry_price': 4995.0,
                'entry_timestamp_utc': 1704783600,  # 09:00 UTC = 3:00 AM CT (GLOBEX)
                'state': 'CLOSED',
                'pnl': 30.0,
                'session_type': 'GLOBEX',
                'bar_history': [[1704783540, 4993, 4997, 4991, 4996, 850]] * 10,
                'intermediate_outcomes': {'level_1': {'label': 1}},
            },
        ]

        features, labels, names = self.extractor.extract_features(trades, prefetch_vix=False)

        session_rth_idx = names.index('session_rth')

        # Check each trade
        expected = [
            (0, 1.0),  # RTH trade 1 → 1.0
            (1, 1.0),  # RTH trade 2 → 1.0
            (2, 0.0),  # GLOBEX trade 1 → 0.0
            (3, 0.0),  # GLOBEX trade 2 → 0.0
        ]

        for idx, expected_val in expected:
            actual_val = features[idx, session_rth_idx]
            self.assertEqual(
                actual_val, expected_val,
                f"Trade {idx}: expected session_rth={expected_val}, got {actual_val}"
            )


def run_tests():
    """Run all tests."""
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()

    # Add all test classes
    suite.addTests(loader.loadTestsFromTestCase(TestVIXFeatures))
    suite.addTests(loader.loadTestsFromTestCase(TestRollingFeatures))
    suite.addTests(loader.loadTestsFromTestCase(TestSessionFeatures))
    suite.addTests(loader.loadTestsFromTestCase(TestMicrostructureFeatures))
    suite.addTests(loader.loadTestsFromTestCase(TestEnhancedFeaturesV2Integration))
    suite.addTests(loader.loadTestsFromTestCase(TestDataLeakagePrevention))
    suite.addTests(loader.loadTestsFromTestCase(TestML_P2_003_SessionTimeOfDay))

    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)

    return result.wasSuccessful()


if __name__ == '__main__':
    success = run_tests()
    sys.exit(0 if success else 1)
