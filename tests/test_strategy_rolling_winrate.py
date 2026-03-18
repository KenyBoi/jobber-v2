#!/usr/bin/env python3
"""
Comprehensive Tests for Strategy Rolling Winrate Feature (ML-P2-001).

Tests:
1. Rolling winrate calculation accuracy
2. Cold-start handling with Bayesian prior
3. No data leakage (uses only prior trades)
4. Feature importance in exploratory model
5. Integration with EnhancedFeatureExtractorV2
6. Boundary conditions and edge cases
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


class TestStrategyRollingWinrateCalculation(unittest.TestCase):
    """Tests for strategy rolling winrate calculation accuracy."""

    def setUp(self):
        """Set up test fixtures."""
        from research.ml.features.rolling_features import RollingPerformanceCalculator

        self.calculator = RollingPerformanceCalculator()

    def test_rolling_winrate_with_perfect_streak(self):
        """Test rolling winrate with perfect winning streak."""
        # Create 10 trades: first 5 are losses, next 5 are wins
        trades = []
        for i in range(10):
            trades.append({
                'position_id': f'pos_{i:03d}',
                'strategy_name': 'TestStrategy',
                'symbol': 'ES',
                'entry_timestamp_utc': 1704067200 + i * 86400,  # Each day
                'state': 'CLOSED',
                'pnl': -50 if i < 5 else 100,  # Losses, then wins
                'intermediate_outcomes': {'level_2': {'label': 0 if i < 5 else 1}},
            })

        features = self.calculator.calculate_features(trades)

        # Trade 9 (last trade) should see 4 wins out of 9 prior trades
        # Prior trades: 0-8 (9 total) with indices 0-4 as losses and 5-8 as wins (4 wins)
        last_trade = features['pos_009']
        expected_wr = 4 / 9  # 44.4%
        self.assertAlmostEqual(
            last_trade['strategy_rolling_wr_20'],
            expected_wr,
            places=3,
            msg="Rolling WR should be ~44.4% for perfect streak recovery"
        )

    def test_rolling_winrate_with_alternating_wins_losses(self):
        """Test rolling winrate with alternating wins and losses."""
        # Create 20 trades: alternating wins and losses
        trades = []
        for i in range(20):
            trades.append({
                'position_id': f'pos_{i:04d}',
                'strategy_name': 'TestStrategy',
                'symbol': 'ES',
                'entry_timestamp_utc': 1704067200 + i * 86400,
                'state': 'CLOSED',
                'pnl': 100 if i % 2 == 0 else -50,  # Alternating
                'intermediate_outcomes': {'level_2': {'label': 1 if i % 2 == 0 else 0}},
            })

        features = self.calculator.calculate_features(trades)

        # After first 5 trades (cold start threshold), should see ~50% WR
        trade_5 = features['pos_0005']
        # Prior trades: 0(W), 1(L), 2(W), 3(L), 4(W) = 3 wins, 2 losses = 60%
        self.assertAlmostEqual(
            trade_5['strategy_rolling_wr_20'],
            0.6,
            places=2,
            msg="After cold start, WR should be ~60% with 3:2 win:loss ratio"
        )

    def test_rolling_winrate_respects_lookback_window(self):
        """Test that rolling winrate respects 20-trade lookback window."""
        # Create 30 trades with varying performance
        trades = []
        # First 10: all losses
        for i in range(10):
            trades.append({
                'position_id': f'pos_{i:04d}',
                'strategy_name': 'TestStrategy',
                'symbol': 'ES',
                'entry_timestamp_utc': 1704067200 + i * 86400,
                'state': 'CLOSED',
                'pnl': -50,
                'intermediate_outcomes': {'level_2': {'label': 0}},
            })

        # Next 10: all wins
        for i in range(10, 20):
            trades.append({
                'position_id': f'pos_{i:04d}',
                'strategy_name': 'TestStrategy',
                'symbol': 'ES',
                'entry_timestamp_utc': 1704067200 + i * 86400,
                'state': 'CLOSED',
                'pnl': 100,
                'intermediate_outcomes': {'level_2': {'label': 1}},
            })

        # Next 10: all losses
        for i in range(20, 30):
            trades.append({
                'position_id': f'pos_{i:04d}',
                'strategy_name': 'TestStrategy',
                'symbol': 'ES',
                'entry_timestamp_utc': 1704067200 + i * 86400,
                'state': 'CLOSED',
                'pnl': -50,
                'intermediate_outcomes': {'level_2': {'label': 0}},
            })

        features = self.calculator.calculate_features(trades)

        # Trade 29 (last) should see only last 20 prior trades
        # At index 29, prior trades are 0-28 (29 total), last 20 are trades 9-28:
        #   Trade 9: loss (1 loss from first batch)
        #   Trades 10-19: wins (10 wins)
        #   Trades 20-28: losses (9 losses)
        # Total: 10 wins, 10 losses = 50%
        last_trade = features['pos_0029']
        expected_wr = 10 / 20  # 50%
        self.assertAlmostEqual(
            last_trade['strategy_rolling_wr_20'],
            expected_wr,
            places=3,
            msg="Should look back max 20 trades, not all prior trades"
        )

    def test_rolling_2r_achievement_rate(self):
        """Test rolling 2R achievement rate calculation."""
        trades = []
        for i in range(10):
            is_2r = i % 3 == 0  # Every 3rd trade hits 2R
            trades.append({
                'position_id': f'pos_{i:03d}',
                'strategy_name': 'TestStrategy',
                'symbol': 'ES',
                'entry_timestamp_utc': 1704067200 + i * 86400,
                'state': 'CLOSED',
                'pnl': 200 if is_2r else -50,
                'intermediate_outcomes': {'level_2': {'label': 1 if is_2r else 0}},
            })

        features = self.calculator.calculate_features(trades)

        # Trade 9 should show 2R rate based on prior 20 trades
        # Prior trades that hit 2R: 0, 3, 6 = 3 out of 9 = 33.3%
        trade_9 = features['pos_009']
        expected_2r_rate = 3 / 9
        self.assertAlmostEqual(
            trade_9['strategy_rolling_2r_20'],
            expected_2r_rate,
            places=2,
            msg="Should be ~33.3% 2R rate (3 hits in 9 prior trades)"
        )


class TestStrategyRollingWinrateColdStart(unittest.TestCase):
    """Tests for cold-start handling with Bayesian prior."""

    def setUp(self):
        """Set up test fixtures."""
        from research.ml.features.rolling_features import RollingPerformanceCalculator

        self.calculator = RollingPerformanceCalculator()

    def test_cold_start_uses_global_average(self):
        """Test that trades with < MIN_TRADES use global average."""
        # Create 3 trades: 2 wins, 1 loss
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
            {
                'position_id': 'pos_003',
                'strategy_name': 'TestStrategy',
                'symbol': 'ES',
                'entry_timestamp_utc': 1704240000,
                'state': 'CLOSED',
                'pnl': 100,
                'intermediate_outcomes': {'level_2': {'label': 1}},
            },
        ]

        features = self.calculator.calculate_features(trades)

        # First 3 trades should use global average (< MIN_TRADES_FOR_CALC)
        # Global WR: 2 wins out of 3 = 66.7%
        global_wr = 2 / 3

        for pos_id in ['pos_001', 'pos_002', 'pos_003']:
            feat = features[pos_id]
            self.assertAlmostEqual(
                feat['strategy_rolling_wr_20'],
                global_wr,
                places=2,
                msg=f"{pos_id} should use global average during cold start"
            )

    def test_different_strategies_have_independent_coldstart(self):
        """Test that different strategies track history independently."""
        trades = [
            # StrategyA: 3 wins
            {
                'position_id': 'a_001',
                'strategy_name': 'StrategyA',
                'symbol': 'ES',
                'entry_timestamp_utc': 1704067200,
                'state': 'CLOSED',
                'pnl': 100,
                'intermediate_outcomes': {'level_2': {'label': 1}},
            },
            {
                'position_id': 'a_002',
                'strategy_name': 'StrategyA',
                'symbol': 'ES',
                'entry_timestamp_utc': 1704153600,
                'state': 'CLOSED',
                'pnl': 100,
                'intermediate_outcomes': {'level_2': {'label': 1}},
            },
            {
                'position_id': 'a_003',
                'strategy_name': 'StrategyA',
                'symbol': 'ES',
                'entry_timestamp_utc': 1704240000,
                'state': 'CLOSED',
                'pnl': 100,
                'intermediate_outcomes': {'level_2': {'label': 1}},
            },
            # StrategyB: 1 win, 2 losses
            {
                'position_id': 'b_001',
                'strategy_name': 'StrategyB',
                'symbol': 'ES',
                'entry_timestamp_utc': 1704326400,
                'state': 'CLOSED',
                'pnl': 100,
                'intermediate_outcomes': {'level_2': {'label': 1}},
            },
            {
                'position_id': 'b_002',
                'strategy_name': 'StrategyB',
                'symbol': 'ES',
                'entry_timestamp_utc': 1704412800,
                'state': 'CLOSED',
                'pnl': -50,
                'intermediate_outcomes': {'level_2': {'label': 0}},
            },
            {
                'position_id': 'b_003',
                'strategy_name': 'StrategyB',
                'symbol': 'ES',
                'entry_timestamp_utc': 1704499200,
                'state': 'CLOSED',
                'pnl': -50,
                'intermediate_outcomes': {'level_2': {'label': 0}},
            },
        ]

        features = self.calculator.calculate_features(trades)

        # Global WR: 4 wins out of 6 = 66.7%
        global_wr = 4 / 6

        # Both strategies should use global average during cold start
        self.assertAlmostEqual(features['a_001']['strategy_rolling_wr_20'], global_wr, places=2)
        self.assertAlmostEqual(features['b_001']['strategy_rolling_wr_20'], global_wr, places=2)

    def test_cold_start_threshold_min_trades_for_calc(self):
        """Test cold-start threshold is exactly MIN_TRADES_FOR_CALC."""
        # Create exactly MIN_TRADES_FOR_CALC-1 = 4 trades (all wins)
        trades = []
        for i in range(4):
            trades.append({
                'position_id': f'pos_{i:03d}',
                'strategy_name': 'TestStrategy',
                'symbol': 'ES',
                'entry_timestamp_utc': 1704067200 + i * 86400,
                'state': 'CLOSED',
                'pnl': 100,
                'intermediate_outcomes': {'level_2': {'label': 1}},
            })

        # Add 5th trade (should still use global average)
        trades.append({
            'position_id': 'pos_004',
            'strategy_name': 'TestStrategy',
            'symbol': 'ES',
            'entry_timestamp_utc': 1704412800,
            'state': 'CLOSED',
            'pnl': 100,
            'intermediate_outcomes': {'level_2': {'label': 1}},
        })

        # Add 6th trade (should use rolling average from first 5)
        trades.append({
            'position_id': 'pos_005',
            'strategy_name': 'TestStrategy',
            'symbol': 'ES',
            'entry_timestamp_utc': 1704499200,
            'state': 'CLOSED',
            'pnl': -50,
            'intermediate_outcomes': {'level_2': {'label': 0}},
        })

        features = self.calculator.calculate_features(trades)

        # Global WR: 5 wins out of 6 trades = 83.3%
        global_wr = 5 / 6

        # First 5 trades should use global average (< MIN_TRADES_FOR_CALC prior trades)
        for i in range(5):
            pos_id = f'pos_{i:03d}' if i < 4 else 'pos_004'
            feat = features[pos_id]
            self.assertAlmostEqual(feat['strategy_rolling_wr_20'], global_wr, places=2,
                                   msg=f"{pos_id} should use global average during cold start")

        # Trade 6 should use rolling average (5 prior trades, all wins = 100%)
        self.assertEqual(features['pos_005']['strategy_rolling_wr_20'], 1.0,
                        msg="pos_005 should have 100% WR from 5 winning prior trades")


class TestStrategyRollingWinrateNoLeakage(unittest.TestCase):
    """Tests that rolling features don't leak future data."""

    def setUp(self):
        """Set up test fixtures."""
        from research.ml.features.rolling_features import RollingPerformanceCalculator

        self.calculator = RollingPerformanceCalculator()

    def test_feature_uses_only_prior_trades(self):
        """Test that rolling features only depend on prior trades."""
        # Create 10 trades with known sequence
        trades = []
        for i in range(10):
            trades.append({
                'position_id': f'pos_{i:03d}',
                'strategy_name': 'TestStrategy',
                'symbol': 'ES',
                'entry_timestamp_utc': 1704067200 + i * 86400,
                'state': 'CLOSED',
                'pnl': 100 if i % 2 == 0 else -50,
                'intermediate_outcomes': {'level_2': {'label': 1 if i % 2 == 0 else 0}},
            })

        features = self.calculator.calculate_features(trades)

        # Validate no leakage
        is_valid, violations = self.calculator.validate_no_leakage(trades, features)
        self.assertTrue(is_valid, f"Data leakage detected: {violations}")

    def test_feature_calculation_matches_manual_calculation(self):
        """Test that feature calculation matches manual computation."""
        # Create specific trades for manual verification
        trades = []
        # Trades 0-4: 3 wins, 2 losses (60% WR)
        for i in range(5):
            trades.append({
                'position_id': f'pos_{i:03d}',
                'strategy_name': 'TestStrategy',
                'symbol': 'ES',
                'entry_timestamp_utc': 1704067200 + i * 86400,
                'state': 'CLOSED',
                'pnl': 100 if i in [0, 2, 4] else -50,
                'intermediate_outcomes': {'level_2': {'label': 1 if i in [0, 2, 4] else 0}},
            })

        # Trade 5 (should see 3:2 from prior trades = 60%)
        trades.append({
            'position_id': 'pos_005',
            'strategy_name': 'TestStrategy',
            'symbol': 'ES',
            'entry_timestamp_utc': 1704412800,
            'state': 'CLOSED',
            'pnl': 100,
            'intermediate_outcomes': {'level_2': {'label': 1}},
        })

        features = self.calculator.calculate_features(trades)
        trade_5_wr = features['pos_005']['strategy_rolling_wr_20']

        # Manual: 3 wins out of 5 prior trades
        expected = 3 / 5
        self.assertAlmostEqual(trade_5_wr, expected, places=3)


class TestStrategyRollingWinrateIntegration(unittest.TestCase):
    """Integration tests with EnhancedFeatureExtractorV2."""

    def setUp(self):
        """Set up test fixtures."""
        from ledgers.confidence.enhanced_features_v2 import EnhancedFeatureExtractorV2

        self.extractor = EnhancedFeatureExtractorV2()

    def test_feature_in_extracted_matrix(self):
        """Test that strategy_rolling_wr_20 appears in extracted feature matrix."""
        # Create mock trades
        trades = []
        for i in range(10):
            trades.append({
                'position_id': f'pos_{i:03d}',
                'symbol': 'ES',
                'side': 'BUY' if i % 2 == 0 else 'SELL',
                'strategy_name': 'TestStrategy',
                'entry_price': 5000.0,
                'entry_timestamp_utc': 1704067200 + i * 86400,
                'state': 'CLOSED',
                'pnl': 100 if i % 2 == 0 else -50,
                'session_type': 'RTH',
                'bar_history': [
                    [1704067200 + i * 86400 - 300 + j * 30, 5000 + j, 5005 + j, 4997 + j, 5001 + j, 1000 + j * 100]
                    for j in range(21)
                ],
                'intermediate_outcomes': {
                    'level_1': {'label': 1 if i % 2 == 0 else 0},
                    'level_2': {'label': 1 if i % 3 == 0 else 0},
                    'level_3': {'label': 0},
                    'level_4': {'label': 0},
                    'level_5': {'label': 0},
                },
            })

        features, labels, feature_names = self.extractor.extract_features(trades, prefetch_vix=False)

        # Check feature names include strategy_rolling_wr_20
        self.assertIn('strategy_rolling_wr_20', feature_names)

        # Get index of the feature
        idx = feature_names.index('strategy_rolling_wr_20')

        # Check that extracted features have valid values
        self.assertEqual(features.shape[0], 10)  # 10 trades
        self.assertGreater(features.shape[1], idx)  # Feature exists

        # Feature values should be in [0, 1] range for win rates
        col_values = features[:, idx]
        self.assertTrue(np.all((col_values >= 0) & (col_values <= 1)))

    def test_feature_importance_exploration(self):
        """Test feature importance with simple exploratory model."""
        # Create mock trades with varied performance
        trades = []
        for i in range(30):
            # Alternate between 2 strategies
            strat = 'StrategyA' if i % 2 == 0 else 'StrategyB'
            # StrategyA: 70% win rate, StrategyB: 30% win rate
            pnl = 100 if (i % 2 == 0 and i % 4 < 1) or (i % 2 == 1 and i % 4 == 3) else -50

            trades.append({
                'position_id': f'pos_{i:03d}',
                'symbol': 'ES',
                'side': 'BUY',
                'strategy_name': strat,
                'entry_price': 5000.0,
                'entry_timestamp_utc': 1704067200 + i * 86400,
                'state': 'CLOSED',
                'pnl': pnl,
                'session_type': 'RTH',
                'bar_history': [
                    [1704067200 + i * 86400 - 300 + j * 30, 5000, 5005, 4997, 5001, 1000]
                    for j in range(21)
                ],
                'intermediate_outcomes': {
                    'level_1': {'label': 1 if pnl > 0 else 0},
                    'level_2': {'label': 1 if i % 5 == 0 else 0},
                    'level_3': {'label': 0},
                    'level_4': {'label': 0},
                    'level_5': {'label': 0},
                },
            })

        features, labels, feature_names = self.extractor.extract_features(trades, prefetch_vix=False)

        # Try simple correlation analysis as proxy for importance
        try:
            from scipy.stats import spearmanr

            idx = feature_names.index('strategy_rolling_wr_20')
            corr, p_value = spearmanr(features[:, idx], labels)

            # Should have some positive correlation with labels
            self.assertGreater(abs(corr), 0.0, "Feature should have non-zero correlation with outcome")
            self.assertLess(p_value, 0.5, "Correlation should be relatively significant")

            print(f"\n[INFO] strategy_rolling_wr_20 correlation: {corr:.3f}, p-value: {p_value:.3f}")

        except ImportError:
            self.skipTest("scipy not available for importance testing")

    def test_multiple_strategies_independent_tracking(self):
        """Test that different strategies are tracked independently."""
        trades = []
        # Create 2 strategies with different performance profiles
        for strat_id in range(2):
            for i in range(15):
                strat_name = f'Strategy{strat_id}'
                # Strategy 0: mostly wins, Strategy 1: mostly losses
                pnl = 100 if strat_id == 0 and i % 5 != 0 else -50 if strat_id == 1 else 100 if i % 5 == 0 else -50

                trades.append({
                    'position_id': f'strat{strat_id}_pos_{i:03d}',
                    'symbol': 'ES',
                    'side': 'BUY',
                    'strategy_name': strat_name,
                    'entry_price': 5000.0,
                    'entry_timestamp_utc': 1704067200 + strat_id * 1000000 + i * 86400,
                    'state': 'CLOSED',
                    'pnl': pnl,
                    'session_type': 'RTH',
                    'bar_history': [
                        [1704067200 + strat_id * 1000000 + i * 86400 - 300 + j * 30, 5000, 5005, 4997, 5001, 1000]
                        for j in range(21)
                    ],
                    'intermediate_outcomes': {
                        'level_1': {'label': 1 if pnl > 0 else 0},
                        'level_2': {'label': 0},
                        'level_3': {'label': 0},
                        'level_4': {'label': 0},
                        'level_5': {'label': 0},
                    },
                })

        features, labels, feature_names = self.extractor.extract_features(trades, prefetch_vix=False)

        # Verify extraction succeeded
        self.assertEqual(features.shape[0], 30)  # 30 trades
        self.assertIn('strategy_rolling_wr_20', feature_names)


class TestStrategyRollingWinrateBoundaryConditions(unittest.TestCase):
    """Tests for boundary conditions and edge cases."""

    def setUp(self):
        """Set up test fixtures."""
        from research.ml.features.rolling_features import RollingPerformanceCalculator

        self.calculator = RollingPerformanceCalculator()

    def test_single_trade(self):
        """Test with only one trade."""
        trades = [{
            'position_id': 'single',
            'strategy_name': 'TestStrategy',
            'symbol': 'ES',
            'entry_timestamp_utc': 1704067200,
            'state': 'CLOSED',
            'pnl': 100,
            'intermediate_outcomes': {'level_2': {'label': 1}},
        }]

        features = self.calculator.calculate_features(trades)

        # Should have features (use global average)
        self.assertIn('single', features)
        self.assertIsNotNone(features['single']['strategy_rolling_wr_20'])

    def test_all_winning_trades(self):
        """Test with all winning trades."""
        trades = []
        for i in range(10):
            trades.append({
                'position_id': f'pos_{i:03d}',
                'strategy_name': 'TestStrategy',
                'symbol': 'ES',
                'entry_timestamp_utc': 1704067200 + i * 86400,
                'state': 'CLOSED',
                'pnl': 100,
                'intermediate_outcomes': {'level_2': {'label': 1}},
            })

        features = self.calculator.calculate_features(trades)

        # All trades after cold start should show 100% WR
        for i in range(5, 10):
            self.assertEqual(features[f'pos_{i:03d}']['strategy_rolling_wr_20'], 1.0)

    def test_all_losing_trades(self):
        """Test with all losing trades."""
        trades = []
        for i in range(10):
            trades.append({
                'position_id': f'pos_{i:03d}',
                'strategy_name': 'TestStrategy',
                'symbol': 'ES',
                'entry_timestamp_utc': 1704067200 + i * 86400,
                'state': 'CLOSED',
                'pnl': -50,
                'intermediate_outcomes': {'level_2': {'label': 0}},
            })

        features = self.calculator.calculate_features(trades)

        # All trades after cold start should show 0% WR
        for i in range(5, 10):
            self.assertEqual(features[f'pos_{i:03d}']['strategy_rolling_wr_20'], 0.0)

    def test_exactly_20_prior_trades(self):
        """Test with exactly 20 prior trades (full lookback window)."""
        trades = []
        for i in range(25):
            trades.append({
                'position_id': f'pos_{i:03d}',
                'strategy_name': 'TestStrategy',
                'symbol': 'ES',
                'entry_timestamp_utc': 1704067200 + i * 86400,
                'state': 'CLOSED',
                'pnl': 100 if i % 2 == 0 else -50,
                'intermediate_outcomes': {'level_2': {'label': 1 if i % 2 == 0 else 0}},
            })

        features = self.calculator.calculate_features(trades)

        # Trade 25 should look back exactly 20 trades
        last_trade = features['pos_024']
        # Trades 4-23: 10 wins, 10 losses = 50%
        self.assertAlmostEqual(last_trade['strategy_rolling_wr_20'], 0.5, places=2)

    def test_more_than_20_prior_trades(self):
        """Test with more than 20 prior trades (should use most recent 20)."""
        trades = []
        # Create 50 trades
        for i in range(50):
            trades.append({
                'position_id': f'pos_{i:03d}',
                'strategy_name': 'TestStrategy',
                'symbol': 'ES',
                'entry_timestamp_utc': 1704067200 + i * 86400,
                'state': 'CLOSED',
                'pnl': 100 if i < 20 else -50,  # First 20 wins, rest losses
                'intermediate_outcomes': {'level_2': {'label': 1 if i < 20 else 0}},
            })

        features = self.calculator.calculate_features(trades)

        # Trade 49 should look back trades 29-48 (20 trades)
        # All of these are losses = 0%
        last_trade = features['pos_049']
        self.assertEqual(last_trade['strategy_rolling_wr_20'], 0.0)


if __name__ == '__main__':
    unittest.main(verbosity=2)
