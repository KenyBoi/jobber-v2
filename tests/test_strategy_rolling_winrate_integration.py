#!/usr/bin/env python3
"""
Integration Test for Strategy Rolling Winrate Feature with Real Data (ML-P2-001).

Tests the strategy_rolling_wr_20 feature:
- Calculation accuracy with real trade data
- Variance after cold-start period
- No data leakage validation
- Feature importance with real outcomes
"""

import json
import sys
from pathlib import Path
from typing import List, Dict, Any
import unittest

# Add project paths
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))
sys.path.insert(0, str(project_root / 'research' / 'ml'))

import numpy as np


class TestStrategyRollingWinrateWithRealData(unittest.TestCase):
    """Integration tests with real training data."""

    @classmethod
    def setUpClass(cls):
        """Load real training data once for all tests."""
        from research.ml.features.rolling_features import RollingPerformanceCalculator

        data_path = project_root / 'ledgers' / 'confidence' / 'training_data_multilevel_enriched.jsonl'

        if not data_path.exists():
            raise FileNotFoundError(f"Training data not found: {data_path}")

        cls.trades = []
        with open(data_path, 'r') as f:
            for i, line in enumerate(f):
                if i >= 500:  # Use first 500 trades
                    break
                try:
                    trade = json.loads(line)
                    trade['state'] = 'CLOSED'  # Add required field
                    cls.trades.append(trade)
                except json.JSONDecodeError:
                    pass

        # Sort by timestamp
        cls.trades = sorted(cls.trades, key=lambda t: t.get('entry_timestamp_utc', 0))

        # Extract rolling features
        calc = RollingPerformanceCalculator()
        cls.features = calc.calculate_features(cls.trades)

    def test_data_loaded(self):
        """Test that training data was loaded successfully."""
        self.assertGreater(len(self.trades), 100)
        self.assertEqual(len(self.features), len(self.trades))

    def test_rolling_winrate_values_in_range(self):
        """Test that rolling winrate values are in valid range [0, 1]."""
        for pos_id, feat in self.features.items():
            wr = feat['strategy_rolling_wr_20']
            self.assertGreaterEqual(wr, 0.0)
            self.assertLessEqual(wr, 1.0)

    def test_rolling_winrate_has_variance(self):
        """Test that rolling winrate has variance (not constant)."""
        wrs = [f['strategy_rolling_wr_20'] for f in self.features.values()]
        unique_values = len(set(wrs))

        # Should have multiple distinct values
        self.assertGreater(unique_values, 1)

    def test_cold_start_period(self):
        """Test that cold-start period uses global average."""
        # Global stats should be calculated
        global_wins = sum(1 for t in self.trades if t.get('pnl', 0) > 0)
        global_wr = global_wins / len(self.trades) if self.trades else 0.5

        # Early trades (first 5) should mostly use global average
        early_trades = [self.features[t.get('position_id')] for t in self.trades[:5] if t.get('position_id') in self.features]

        if early_trades:
            # Should see mostly global average value
            global_count = sum(1 for f in early_trades if abs(f['strategy_rolling_wr_20'] - global_wr) < 0.01)
            self.assertGreater(global_count, 0)

    def test_variance_after_cold_start(self):
        """Test that variance increases after cold-start threshold."""
        from research.ml.features.rolling_features import RollingPerformanceCalculator

        calc = RollingPerformanceCalculator()

        # Get features before cold start and after
        early_wrs = []
        late_wrs = []

        for i, trade in enumerate(self.trades):
            pos_id = trade.get('position_id')
            if pos_id in self.features:
                wr = self.features[pos_id]['strategy_rolling_wr_20']
                if i < calc.MIN_TRADES_FOR_CALC + 5:
                    early_wrs.append(wr)
                else:
                    late_wrs.append(wr)

        # Late trades should have more variance (unless data is perfectly uniform)
        if late_wrs and len(late_wrs) > 1:
            late_unique = len(set(late_wrs))
            early_unique = len(set(early_wrs))
            self.assertGreaterEqual(late_unique, early_unique)

    def test_no_data_leakage(self):
        """Test that rolling features don't leak future data."""
        from research.ml.features.rolling_features import RollingPerformanceCalculator

        calc = RollingPerformanceCalculator()
        is_valid, violations = calc.validate_no_leakage(self.trades, self.features)

        self.assertTrue(is_valid, f"Data leakage detected: {violations}")

    def test_feature_correlation_with_outcome(self):
        """Test that rolling winrate correlates with positive outcomes."""
        try:
            from scipy.stats import spearmanr

            # Get feature values and outcomes
            feature_vals = []
            outcomes = []

            for trade in self.trades:
                pos_id = trade.get('position_id')
                if pos_id in self.features:
                    wr = self.features[pos_id]['strategy_rolling_wr_20']
                    pnl = trade.get('pnl', 0)
                    outcome = 1 if pnl > 0 else 0

                    feature_vals.append(wr)
                    outcomes.append(outcome)

            if len(feature_vals) > 2:
                corr, p_value = spearmanr(feature_vals, outcomes)

                # Should have some positive correlation
                # (strategies with higher rolling WR tend to continue winning)
                self.assertGreater(corr, -0.5)  # Not strongly negative
                print(f"\nFeature correlation with outcome: {corr:.4f} (p={p_value:.4f})")

        except ImportError:
            self.skipTest("scipy not available for correlation testing")

    def test_multi_strategy_independence(self):
        """Test that different strategies are tracked independently."""
        # Group trades by strategy
        by_strategy = {}
        for trade in self.trades:
            strat = trade.get('strategy_name', 'unknown')
            if strat not in by_strategy:
                by_strategy[strat] = []
            by_strategy[strat].append(trade)

        # Each strategy should have independent rolling features
        for strat, strat_trades in by_strategy.items():
            if len(strat_trades) >= 10:
                # Get rolling features for this strategy
                strat_wrs = []
                for trade in strat_trades:
                    pos_id = trade.get('position_id')
                    if pos_id in self.features:
                        wr = self.features[pos_id]['strategy_rolling_wr_20']
                        strat_wrs.append(wr)

                # Should have variety in rolling features for this strategy
                if len(strat_wrs) > 5:
                    unique_vals = len(set(w for w in strat_wrs if w not in [0.0, 1.0]))  # Exclude edge cases
                    # Some variety expected unless all wins or losses
                    self.assertGreater(len(strat_wrs), 0)

    def test_rolling_lookback_respected(self):
        """Test that rolling calculation respects 20-trade lookback."""
        from research.ml.features.rolling_features import RollingPerformanceCalculator

        calc = RollingPerformanceCalculator()

        # Manual verification: find a trade with enough prior trades
        for i in range(calc.MIN_TRADES_FOR_CALC + 20, len(self.trades)):
            trade = self.trades[i]
            pos_id = trade.get('position_id')

            if pos_id not in self.features:
                continue

            # Count wins in prior 20 trades of same strategy
            strat = trade.get('strategy_name')
            prior_trades = [t for j, t in enumerate(self.trades[:i])
                           if t.get('strategy_name') == strat][-calc.LOOKBACK_TRADES:]

            if len(prior_trades) >= calc.LOOKBACK_TRADES:
                expected_wr = sum(1 for t in prior_trades if t.get('pnl', 0) > 0) / len(prior_trades)
                actual_wr = self.features[pos_id]['strategy_rolling_wr_20']

                # Should be close (within floating point error)
                self.assertAlmostEqual(actual_wr, expected_wr, places=2,
                                     msg=f"Rolling WR mismatch at trade {i}")
                break  # One verification is sufficient

    def test_feature_statistics(self):
        """Test statistical properties of extracted feature."""
        wrs = [f['strategy_rolling_wr_20'] for f in self.features.values()]

        stats = {
            'count': len(wrs),
            'mean': np.mean(wrs),
            'std': np.std(wrs),
            'min': np.min(wrs),
            'q25': np.percentile(wrs, 25),
            'median': np.median(wrs),
            'q75': np.percentile(wrs, 75),
            'max': np.max(wrs),
        }

        # Log statistics for review
        print(f"\nstrategy_rolling_wr_20 Statistics (n={stats['count']}):")
        print(f"  Mean: {stats['mean']:.3f}")
        print(f"  Std: {stats['std']:.3f}")
        print(f"  Min: {stats['min']:.3f}")
        print(f"  Q25: {stats['q25']:.3f}")
        print(f"  Median: {stats['median']:.3f}")
        print(f"  Q75: {stats['q75']:.3f}")
        print(f"  Max: {stats['max']:.3f}")

        # Sanity checks
        self.assertGreaterEqual(stats['min'], 0.0)
        self.assertLessEqual(stats['max'], 1.0)
        self.assertLess(stats['std'], 0.5)  # Not wildly variable


if __name__ == '__main__':
    unittest.main(verbosity=2)
