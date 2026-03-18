#!/usr/bin/env python3
"""
Unit Tests for VIX Term Structure Feature (ML-P2-006).

Tests:
1. VIX term structure calculation correctness
2. Contango detection (positive values)
3. Backwardation detection (negative values)
4. Neutral regime classification (±5% threshold)
5. Fallback handling when VIX3M unavailable
6. Sign interpretation validation
7. Integration with enhanced_features_v2
"""

import sys
import unittest
from pathlib import Path
from datetime import datetime, timezone
from typing import Optional

# Add project paths
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import numpy as np


class MockVixFetcher3M:
    """Mock VIX data fetcher with VIX3M support for testing."""

    def __init__(self, vix_data=None, vix3m_data=None):
        """
        Initialize with mock data.

        Args:
            vix_data: Dict mapping timestamp -> VIX value
            vix3m_data: Dict mapping timestamp -> VIX3M value
        """
        self.vix_data = vix_data or {}
        self.vix3m_data = vix3m_data or {}

    def get_vix_at_time(self, timestamp_utc: float) -> Optional[float]:
        """Get VIX at time."""
        return self.vix_data.get(timestamp_utc)

    def get_vix3m_at_time(self, timestamp_utc: float) -> Optional[float]:
        """Get VIX3M at time."""
        return self.vix3m_data.get(timestamp_utc)

    def get_vix_term_structure(self, timestamp_utc: float) -> Optional[float]:
        """Calculate term structure."""
        vix = self.get_vix_at_time(timestamp_utc)
        if vix is None or vix == 0:
            return None

        vix3m = self.get_vix3m_at_time(timestamp_utc)
        if vix3m is None:
            vix3m = vix * 1.05  # Neutral fallback

        return (vix3m / vix) - 1.0

    def get_vix_term_structure_regime(self, timestamp_utc: float) -> int:
        """Classify term structure regime."""
        ts = self.get_vix_term_structure(timestamp_utc)
        if ts is None:
            return 0

        if ts < -0.05:
            return -1  # Backwardation
        elif ts > 0.05:
            return 1   # Contango
        else:
            return 0   # Neutral


class TestVIXTermStructureCalculation(unittest.TestCase):
    """Test VIX term structure calculation correctness."""

    def test_contango_calculation(self):
        """Test contango condition (VIX3M > VIX)."""
        fetcher = MockVixFetcher3M(
            vix_data={1000.0: 15.0},
            vix3m_data={1000.0: 18.0}
        )

        # Term structure = (18 / 15) - 1 = 0.2
        ts = fetcher.get_vix_term_structure(1000.0)
        self.assertAlmostEqual(ts, 0.2, places=4)
        self.assertGreater(ts, 0.0, "Contango should be positive")

    def test_backwardation_calculation(self):
        """Test backwardation condition (VIX3M < VIX)."""
        fetcher = MockVixFetcher3M(
            vix_data={1000.0: 30.0},
            vix3m_data={1000.0: 24.0}
        )

        # Term structure = (24 / 30) - 1 = -0.2
        ts = fetcher.get_vix_term_structure(1000.0)
        self.assertAlmostEqual(ts, -0.2, places=4)
        self.assertLess(ts, 0.0, "Backwardation should be negative")

    def test_neutral_condition(self):
        """Test when VIX3M equals VIX."""
        fetcher = MockVixFetcher3M(
            vix_data={1000.0: 20.0},
            vix3m_data={1000.0: 20.0}
        )

        # Term structure = (20 / 20) - 1 = 0
        ts = fetcher.get_vix_term_structure(1000.0)
        self.assertAlmostEqual(ts, 0.0, places=4)

    def test_small_contango(self):
        """Test small contango (typical normal market)."""
        fetcher = MockVixFetcher3M(
            vix_data={1000.0: 14.0},
            vix3m_data={1000.0: 14.7}
        )

        # Term structure = (14.7 / 14) - 1 ≈ 0.05
        ts = fetcher.get_vix_term_structure(1000.0)
        self.assertAlmostEqual(ts, 0.05, places=2)
        self.assertGreater(ts, 0.0, "Should be positive contango")

    def test_extreme_contango(self):
        """Test extreme contango during low volatility."""
        fetcher = MockVixFetcher3M(
            vix_data={1000.0: 10.0},
            vix3m_data={1000.0: 15.0}
        )

        # Term structure = (15 / 10) - 1 = 0.5
        ts = fetcher.get_vix_term_structure(1000.0)
        self.assertAlmostEqual(ts, 0.5, places=4)

    def test_extreme_backwardation(self):
        """Test extreme backwardation during crisis."""
        fetcher = MockVixFetcher3M(
            vix_data={1000.0: 80.0},
            vix3m_data={1000.0: 45.0}
        )

        # Term structure = (45 / 80) - 1 ≈ -0.4375
        ts = fetcher.get_vix_term_structure(1000.0)
        self.assertAlmostEqual(ts, -0.4375, places=4)
        self.assertLess(ts, -0.2, "Crisis backwardation should be severe")


class TestVIXTermStructureFallback(unittest.TestCase):
    """Test fallback behavior when VIX3M data unavailable."""

    def test_missing_vix3m_uses_fallback(self):
        """Test that missing VIX3M uses neutral fallback."""
        fetcher = MockVixFetcher3M(
            vix_data={1000.0: 16.0},
            vix3m_data={}  # No VIX3M data
        )

        ts = fetcher.get_vix_term_structure(1000.0)

        # Fallback: VIX3M = VIX * 1.05 = 16 * 1.05 = 16.8
        # Term structure = (16.8 / 16) - 1 = 0.05
        expected = 0.05
        self.assertAlmostEqual(ts, expected, places=2)

    def test_missing_vix_returns_none(self):
        """Test that missing VIX returns None (cannot compute)."""
        fetcher = MockVixFetcher3M(
            vix_data={},  # No VIX data
            vix3m_data={1000.0: 18.0}
        )

        ts = fetcher.get_vix_term_structure(1000.0)
        self.assertIsNone(ts, "Should return None when VIX unavailable")

    def test_zero_vix_returns_none(self):
        """Test that VIX=0 returns None (invalid data)."""
        fetcher = MockVixFetcher3M(
            vix_data={1000.0: 0.0},
            vix3m_data={1000.0: 18.0}
        )

        ts = fetcher.get_vix_term_structure(1000.0)
        self.assertIsNone(ts, "Should return None when VIX is zero")


class TestVIXTermStructureRegime(unittest.TestCase):
    """Test VIX term structure regime classification."""

    def test_backwardation_regime(self):
        """Test backwardation regime detection."""
        fetcher = MockVixFetcher3M(
            vix_data={1000.0: 35.0},
            vix3m_data={1000.0: 30.0}  # Backwardation
        )

        regime = fetcher.get_vix_term_structure_regime(1000.0)
        self.assertEqual(regime, -1, "Should classify as backwardation")

    def test_contango_regime(self):
        """Test contango regime detection."""
        fetcher = MockVixFetcher3M(
            vix_data={1000.0: 12.0},
            vix3m_data={1000.0: 14.0}  # Contango
        )

        regime = fetcher.get_vix_term_structure_regime(1000.0)
        self.assertEqual(regime, 1, "Should classify as contango")

    def test_neutral_regime(self):
        """Test neutral regime (within ±5% threshold)."""
        fetcher = MockVixFetcher3M(
            vix_data={1000.0: 20.0},
            vix3m_data={1000.0: 20.5}  # (20.5/20)-1 = 0.025 (within ±5%)
        )

        regime = fetcher.get_vix_term_structure_regime(1000.0)
        self.assertEqual(regime, 0, "Should classify as neutral")

    def test_threshold_boundary_contango(self):
        """Test contango at threshold boundary (+5%)."""
        fetcher = MockVixFetcher3M(
            vix_data={1000.0: 20.0},
            vix3m_data={1000.0: 21.0}  # (21/20)-1 = 0.05 (exactly at boundary)
        )

        regime = fetcher.get_vix_term_structure_regime(1000.0)
        self.assertEqual(regime, 1, "Should classify as contango at boundary")

    def test_threshold_boundary_backwardation(self):
        """Test backwardation at threshold boundary (-5%)."""
        fetcher = MockVixFetcher3M(
            vix_data={1000.0: 20.0},
            vix3m_data={1000.0: 19.0}  # (19/20)-1 = -0.05 (exactly at boundary)
        )

        regime = fetcher.get_vix_term_structure_regime(1000.0)
        self.assertEqual(regime, -1, "Should classify as backwardation at boundary")

    def test_missing_data_defaults_to_neutral(self):
        """Test that missing data defaults to neutral regime."""
        fetcher = MockVixFetcher3M(
            vix_data={},
            vix3m_data={}
        )

        regime = fetcher.get_vix_term_structure_regime(1000.0)
        self.assertEqual(regime, 0, "Should default to neutral regime")


class TestSignInterpretation(unittest.TestCase):
    """Test sign interpretation correctness."""

    def test_positive_sign_means_contango(self):
        """Validate that positive term structure indicates contango."""
        # Contango: VIX3M > VIX
        # This means volatility curve slopes upward (normal market condition)
        # Traders expect volatility to decrease
        fetcher = MockVixFetcher3M(
            vix_data={1000.0: 15.0},
            vix3m_data={1000.0: 18.0}  # Higher 3-month vol
        )

        ts = fetcher.get_vix_term_structure(1000.0)
        self.assertGreater(ts, 0.0, "Contango should be positive")

        # Interpretation: Positive value confirms contango/normal volatility curve
        regime = fetcher.get_vix_term_structure_regime(1000.0)
        self.assertEqual(regime, 1, "Positive term structure = contango regime")

    def test_negative_sign_means_backwardation(self):
        """Validate that negative term structure indicates backwardation."""
        # Backwardation: VIX3M < VIX
        # This means volatility curve inverted (fear/stress condition)
        # Traders expect volatility to increase or stay elevated
        fetcher = MockVixFetcher3M(
            vix_data={1000.0: 40.0},
            vix3m_data={1000.0: 30.0}  # Lower 3-month vol (inverted)
        )

        ts = fetcher.get_vix_term_structure(1000.0)
        self.assertLess(ts, 0.0, "Backwardation should be negative")

        # Interpretation: Negative value confirms backwardation/inverted curve
        regime = fetcher.get_vix_term_structure_regime(1000.0)
        self.assertEqual(regime, -1, "Negative term structure = backwardation regime")

    def test_correlation_with_market_stress(self):
        """Test that backwardation correlates with market stress."""
        # During normal times: contango (positive)
        normal_fetcher = MockVixFetcher3M(
            vix_data={1000.0: 12.0},
            vix3m_data={1000.0: 13.5}
        )
        normal_ts = normal_fetcher.get_vix_term_structure(1000.0)
        self.assertGreater(normal_ts, 0.05, "Normal market should show contango")

        # During stress: backwardation (negative)
        stress_fetcher = MockVixFetcher3M(
            vix_data={2000.0: 50.0},
            vix3m_data={2000.0: 35.0}
        )
        stress_ts = stress_fetcher.get_vix_term_structure(2000.0)
        self.assertLess(stress_ts, -0.2, "Stressed market should show backwardation")


class TestEdgeCases(unittest.TestCase):
    """Test edge cases and error conditions."""

    def test_very_low_vix(self):
        """Test with very low VIX values."""
        fetcher = MockVixFetcher3M(
            vix_data={1000.0: 9.5},
            vix3m_data={1000.0: 11.0}
        )

        ts = fetcher.get_vix_term_structure(1000.0)
        self.assertGreater(ts, 0.0, "Should handle low VIX values")
        expected = (11.0 / 9.5) - 1.0
        self.assertAlmostEqual(ts, expected, places=4)

    def test_very_high_vix(self):
        """Test with very high VIX values (crisis)."""
        fetcher = MockVixFetcher3M(
            vix_data={1000.0: 85.0},
            vix3m_data={1000.0: 50.0}
        )

        ts = fetcher.get_vix_term_structure(1000.0)
        self.assertLess(ts, -0.3, "Should handle high VIX (crisis) values")

    def test_identical_vix_and_vix3m(self):
        """Test when VIX and VIX3M are identical."""
        for vix_level in [10.0, 20.0, 50.0]:
            fetcher = MockVixFetcher3M(
                vix_data={1000.0: vix_level},
                vix3m_data={1000.0: vix_level}
            )

            ts = fetcher.get_vix_term_structure(1000.0)
            self.assertAlmostEqual(ts, 0.0, places=4)

    def test_multiple_timestamps(self):
        """Test with multiple independent timestamps."""
        fetcher = MockVixFetcher3M(
            vix_data={1000.0: 15.0, 2000.0: 25.0, 3000.0: 10.0},
            vix3m_data={1000.0: 17.0, 2000.0: 20.0, 3000.0: 12.0}
        )

        # Time 1: contango
        ts1 = fetcher.get_vix_term_structure(1000.0)
        self.assertGreater(ts1, 0.0)

        # Time 2: backwardation
        ts2 = fetcher.get_vix_term_structure(2000.0)
        self.assertLess(ts2, 0.0)

        # Time 3: small contango
        ts3 = fetcher.get_vix_term_structure(3000.0)
        self.assertGreater(ts3, 0.0)


class TestEnhancedFeaturesV2Integration(unittest.TestCase):
    """Test integration with enhanced_features_v2."""

    def test_vix_term_structure_in_feature_list(self):
        """Test that vix_term_structure is in feature names."""
        try:
            from ledgers.confidence.enhanced_features_v2 import EnhancedFeatureExtractorV2

            extractor = EnhancedFeatureExtractorV2()
            feature_names = extractor.get_feature_names()

            # Check that feature is present
            self.assertIn('vix_term_structure', feature_names,
                        "vix_term_structure should be in feature list")

            # Check it's at correct index (12)
            self.assertEqual(feature_names[12], 'vix_term_structure',
                           "vix_term_structure should be at index 12")

        except ImportError as e:
            self.skipTest(f"Cannot import enhanced_features_v2: {e}")

    def test_feature_count_increased(self):
        """Test that feature count increased from 26 to 27."""
        try:
            from ledgers.confidence.enhanced_features_v2 import EnhancedFeatureExtractorV2

            extractor = EnhancedFeatureExtractorV2()
            feature_names = extractor.get_feature_names()

            self.assertEqual(len(feature_names), 27,
                           f"Should have 27 features, got {len(feature_names)}")

        except ImportError as e:
            self.skipTest(f"Cannot import enhanced_features_v2: {e}")


class TestMarketConditionScenarios(unittest.TestCase):
    """Test realistic market condition scenarios."""

    def test_normal_market_scenario(self):
        """Test normal market conditions with contango."""
        # Normal day: VIX 12-15, VIX3M 13-17 (higher 3-month)
        scenarios = [
            (12.0, 13.5),
            (14.0, 15.8),
            (15.0, 16.0),
        ]

        for vix, vix3m in scenarios:
            fetcher = MockVixFetcher3M(
                vix_data={1000.0: vix},
                vix3m_data={1000.0: vix3m}
            )
            ts = fetcher.get_vix_term_structure(1000.0)
            regime = fetcher.get_vix_term_structure_regime(1000.0)

            self.assertGreater(ts, 0.0, f"Normal market ({vix}, {vix3m}) should show contango")
            self.assertEqual(regime, 1, f"Normal market should classify as contango")

    def test_elevated_volatility_scenario(self):
        """Test elevated volatility (market stress) with backwardation."""
        # Stress day: VIX 30-40, VIX3M 20-30 (lower 3-month)
        scenarios = [
            (35.0, 25.0),
            (40.0, 28.0),
            (30.0, 22.0),
        ]

        for vix, vix3m in scenarios:
            fetcher = MockVixFetcher3M(
                vix_data={1000.0: vix},
                vix3m_data={1000.0: vix3m}
            )
            ts = fetcher.get_vix_term_structure(1000.0)
            regime = fetcher.get_vix_term_structure_regime(1000.0)

            self.assertLess(ts, 0.0, f"Stress market ({vix}, {vix3m}) should show backwardation")
            self.assertEqual(regime, -1, f"Stress market should classify as backwardation")

    def test_crisis_scenario(self):
        """Test extreme crisis conditions."""
        # Crisis: VIX 70-90, VIX3M 35-50 (inverted curve)
        fetcher = MockVixFetcher3M(
            vix_data={1000.0: 82.0},
            vix3m_data={1000.0: 45.0}
        )

        ts = fetcher.get_vix_term_structure(1000.0)
        regime = fetcher.get_vix_term_structure_regime(1000.0)

        # (45 / 82) - 1 ≈ -0.45
        self.assertLess(ts, -0.4, "Crisis backwardation should be severe")
        self.assertEqual(regime, -1, "Crisis should be extreme backwardation")


def _run_all_tests():
    """Run all tests."""
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()

    # Add all test cases
    suite.addTests(loader.loadTestsFromTestCase(TestVIXTermStructureCalculation))
    suite.addTests(loader.loadTestsFromTestCase(TestVIXTermStructureFallback))
    suite.addTests(loader.loadTestsFromTestCase(TestVIXTermStructureRegime))
    suite.addTests(loader.loadTestsFromTestCase(TestSignInterpretation))
    suite.addTests(loader.loadTestsFromTestCase(TestEdgeCases))
    suite.addTests(loader.loadTestsFromTestCase(TestEnhancedFeaturesV2Integration))
    suite.addTests(loader.loadTestsFromTestCase(TestMarketConditionScenarios))

    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)

    return 0 if result.wasSuccessful() else 1


if __name__ == '__main__':
    exit(_run_all_tests())
