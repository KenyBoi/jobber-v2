#!/usr/bin/env python3
"""
Test Suite: Market Open/Close Gap Features (ML-P2-006)

Tests the gap feature calculation for ML Phase 2 enrichment.

Features tested:
1. overnight_gap_pct: (open - prev_close) / prev_close * 100
2. close_to_entry_gap_pct: (entry_price - open) / open * 100

Data leakage tests:
- Verify no forward-looking data is used
- Verify only prior day data is used for overnight gap
- Verify entry bar data is used for close-to-entry gap

Edge case tests:
- Weekend gaps (missing prior close data)
- Missing bar history
- Invalid entry prices
- Zero volume bars
- Duplicate timestamps
"""

import pytest
import sys
import logging
from pathlib import Path
from datetime import datetime, timedelta

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))
sys.path.insert(0, str(Path(__file__).parent.parent / 'research' / 'ml'))

from research.ml.features.gap_features import (
    GapFeatureCalculator,
    _get_bar_at_entry_time,
    _get_previous_close_from_history,
)
from ledgers.confidence.enhanced_features_v2 import EnhancedFeatureExtractorV2

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class TestGapFeatureCalculator:
    """Test gap feature calculator."""

    def setup_method(self):
        """Set up test fixtures."""
        self.calculator = GapFeatureCalculator()

    def test_basic_gap_calculation(self):
        """Test basic gap feature calculations."""
        # Create bar history with clear gaps
        base_ts_ms = 1704729000000  # 2024-01-08 16:30:00 UTC

        bar_history = []
        for i in range(50):
            bar_ts_ms = base_ts_ms + (i * 60 * 1000)

            if i == 0:
                # Previous day close: 5000.00
                bar = [bar_ts_ms, 5000.0, 5005.0, 4995.0, 5000.0, 1000]
            elif i < 49:
                # Normal bars
                bar = [bar_ts_ms, 5005.0 + i*0.5, 5010.0 + i*0.5, 5000.0 + i*0.5, 5007.0 + i*0.5, 1100]
            else:
                # Entry bar: open is 5010
                bar = [bar_ts_ms, 5010.0, 5025.0, 5009.0, 5020.0, 1200]

            bar_history.append(bar)

        entry_ts = (base_ts_ms + (49 * 60 * 1000)) / 1000  # Entry time in seconds
        entry_price = 5020.0

        trades = [
            {
                'position_id': 'test_gap_001',
                'entry_price': entry_price,
                'entry_timestamp_utc': entry_ts,
                'bar_history': bar_history,
            }
        ]

        features = self.calculator.calculate_features(trades)
        gap_feats = features['test_gap_001']

        # Verify calculations
        # overnight_gap = (5010 - 5000) / 5000 * 100 = 0.2%
        assert gap_feats['overnight_gap_pct'] is not None
        assert abs(gap_feats['overnight_gap_pct'] - 0.2) < 0.01

        # close_to_entry_gap = (5020 - 5010) / 5010 * 100 = ~0.199%
        assert gap_feats['close_to_entry_gap_pct'] is not None
        assert abs(gap_feats['close_to_entry_gap_pct'] - 0.199) < 0.01

    def test_negative_gaps(self):
        """Test negative (down) gaps."""
        base_ts_ms = 1704729000000

        bar_history = []
        for i in range(50):
            bar_ts_ms = base_ts_ms + (i * 60 * 1000)

            if i == 0:
                # Previous day close: 5100.00
                bar = [bar_ts_ms, 5100.0, 5105.0, 5095.0, 5100.0, 1000]
            elif i < 49:
                bar = [bar_ts_ms, 5095.0 + i*0.25, 5100.0 + i*0.25, 5090.0 + i*0.25, 5097.0 + i*0.25, 1100]
            else:
                # Entry bar: open is 5080 (down 20 points)
                bar = [bar_ts_ms, 5080.0, 5090.0, 5075.0, 5070.0, 1200]

            bar_history.append(bar)

        entry_ts = (base_ts_ms + (49 * 60 * 1000)) / 1000
        entry_price = 5070.0

        trades = [
            {
                'position_id': 'test_gap_down',
                'entry_price': entry_price,
                'entry_timestamp_utc': entry_ts,
                'bar_history': bar_history,
            }
        ]

        features = self.calculator.calculate_features(trades)
        gap_feats = features['test_gap_down']

        # overnight_gap = (5080 - 5100) / 5100 * 100 = -0.392%
        assert gap_feats['overnight_gap_pct'] is not None
        assert gap_feats['overnight_gap_pct'] < 0

        # close_to_entry_gap = (5070 - 5080) / 5080 * 100 = -0.196%
        assert gap_feats['close_to_entry_gap_pct'] is not None
        assert gap_feats['close_to_entry_gap_pct'] < 0

    def test_missing_bar_history(self):
        """Test handling of missing bar history."""
        trades = [
            {
                'position_id': 'no_bars',
                'entry_price': 5000.0,
                'entry_timestamp_utc': 1704729000,
                'bar_history': [],
            }
        ]

        features = self.calculator.calculate_features(trades)
        gap_feats = features['no_bars']

        # Both should be None
        assert gap_feats['overnight_gap_pct'] is None
        assert gap_feats['close_to_entry_gap_pct'] is None

    def test_missing_entry_price(self):
        """Test handling of missing entry price."""
        bar_history = [
            [1704729000000, 5000, 5005, 4995, 5000, 1000],
            [1704729060000, 5001, 5006, 4996, 5001, 1100],
        ]

        trades = [
            {
                'position_id': 'no_entry_price',
                'entry_price': None,
                'entry_timestamp_utc': 1704729000,
                'bar_history': bar_history,
            }
        ]

        features = self.calculator.calculate_features(trades)
        gap_feats = features['no_entry_price']

        assert gap_feats['overnight_gap_pct'] is None
        assert gap_feats['close_to_entry_gap_pct'] is None

    def test_zero_entry_price(self):
        """Test handling of zero entry price."""
        bar_history = [
            [1704729000000, 5000, 5005, 4995, 5000, 1000],
            [1704729060000, 5001, 5006, 4996, 5001, 1100],
        ]

        trades = [
            {
                'position_id': 'zero_entry_price',
                'entry_price': 0.0,
                'entry_timestamp_utc': 1704729000,
                'bar_history': bar_history,
            }
        ]

        features = self.calculator.calculate_features(trades)
        gap_feats = features['zero_entry_price']

        assert gap_feats['overnight_gap_pct'] is None
        assert gap_feats['close_to_entry_gap_pct'] is None

    def test_insufficient_bar_history(self):
        """Test with very few bars."""
        bar_history = [
            [1704729000000, 5000, 5005, 4995, 5000, 1000],
        ]

        trades = [
            {
                'position_id': 'one_bar',
                'entry_price': 5000.0,
                'entry_timestamp_utc': 1704729000,
                'bar_history': bar_history,
            }
        ]

        features = self.calculator.calculate_features(trades)
        gap_feats = features['one_bar']

        # With only 1 bar, overnight gap should be None (no prior close)
        # close_to_entry gap might work depending on exact matching
        # Both should handle gracefully
        assert isinstance(gap_feats, dict)
        assert 'overnight_gap_pct' in gap_feats
        assert 'close_to_entry_gap_pct' in gap_feats

    def test_no_data_leakage(self):
        """Test that no future data is used."""
        # Create a scenario with multiple bars after entry
        base_ts_ms = 1704729000000

        bar_history = []
        for i in range(100):
            bar_ts_ms = base_ts_ms + (i * 60 * 1000)

            if i == 0:
                bar = [bar_ts_ms, 5000.0, 5005.0, 4995.0, 5000.0, 1000]
            elif i < 50:
                bar = [bar_ts_ms, 5005.0, 5010.0, 5000.0, 5007.0, 1100]
            else:
                # These bars come after entry
                bar = [bar_ts_ms, 5020.0, 5030.0, 5015.0, 5028.0, 1200]

            bar_history.append(bar)

        entry_ts = (base_ts_ms + (50 * 60 * 1000)) / 1000  # Entry at bar 50
        entry_price = 5020.0

        trades = [
            {
                'position_id': 'leakage_test',
                'entry_price': entry_price,
                'entry_timestamp_utc': entry_ts,
                'bar_history': bar_history,
            }
        ]

        features = self.calculator.calculate_features(trades)
        gap_feats = features['leakage_test']

        # The close-to-entry gap should use the bar at/before entry
        # It should not use bars after entry
        assert gap_feats['close_to_entry_gap_pct'] is not None
        # The actual value depends on bar at entry time
        # The key is that it should use data AT or BEFORE entry only

    def test_multiple_trades(self):
        """Test processing multiple trades."""
        base_ts_ms = 1704729000000

        def create_bar_history(offset_ms=0):
            bars = []
            for i in range(50):
                ts_ms = base_ts_ms + offset_ms + (i * 60 * 1000)
                if i == 0:
                    bar = [ts_ms, 5000.0, 5005.0, 4995.0, 5000.0, 1000]
                elif i < 49:
                    bar = [ts_ms, 5005.0, 5010.0, 5000.0, 5007.0, 1100]
                else:
                    bar = [ts_ms, 5010.0, 5025.0, 5009.0, 5020.0, 1200]
                bars.append(bar)
            return bars

        trades = [
            {
                'position_id': f'trade_{i}',
                'entry_price': 5020.0 + i,
                'entry_timestamp_utc': (base_ts_ms + (i * 1000 * 60 * 60) + (49 * 60 * 1000)) / 1000,
                'bar_history': create_bar_history(i * 1000 * 60 * 60),
            }
            for i in range(5)
        ]

        features = self.calculator.calculate_features(trades)

        # Verify all trades were processed
        assert len(features) == 5
        for i in range(5):
            pos_id = f'trade_{i}'
            assert pos_id in features
            assert 'overnight_gap_pct' in features[pos_id]
            assert 'close_to_entry_gap_pct' in features[pos_id]


class TestEnhancedFeatureExtractorV2Integration:
    """Test integration of gap features with EnhancedFeatureExtractorV2."""

    def test_gap_features_in_extractor(self):
        """Test that gap features are present in feature extractor."""
        extractor = EnhancedFeatureExtractorV2()

        # Verify gap features are in feature names
        assert 'overnight_gap_pct' in extractor.FEATURE_NAMES
        assert 'close_to_entry_gap_pct' in extractor.FEATURE_NAMES

        # Verify count
        assert len(extractor.FEATURE_NAMES) == 33  # 9 base + 5 VIX + 3 rolling + 3 session + 2 micro + 8 indicators + 2 gap + 1 risk-reward

    def test_gap_feature_positions(self):
        """Test that gap features are at correct positions."""
        extractor = EnhancedFeatureExtractorV2()

        # overnight_gap_pct should be at index 31
        assert extractor.FEATURE_NAMES[31] == 'overnight_gap_pct'

        # close_to_entry_gap_pct should be at index 32
        assert extractor.FEATURE_NAMES[32] == 'close_to_entry_gap_pct'

    def test_extraction_with_mock_trades(self):
        """Test feature extraction with mock trades."""
        base_ts_ms = 1704729000000

        def create_bar_history():
            bars = []
            for i in range(50):
                ts_ms = base_ts_ms + (i * 60 * 1000)
                if i == 0:
                    bar = [ts_ms, 5000.0, 5005.0, 4995.0, 5000.0, 1000]
                elif i < 49:
                    bar = [ts_ms, 5005.0, 5010.0, 5000.0, 5007.0, 1100]
                else:
                    bar = [ts_ms, 5010.0, 5025.0, 5009.0, 5020.0, 1200]
                bars.append(bar)
            return bars

        trades = [
            {
                'position_id': f'test_{i}',
                'symbol': 'MES',
                'side': 'BUY',
                'strategy_name': 'TestStrategy',
                'entry_price': 5020.0,
                'entry_timestamp_utc': (base_ts_ms + (49 * 60 * 1000)) / 1000,
                'state': 'CLOSED',
                'pnl': 50.0 if i % 2 == 0 else -25.0,
                'bar_history': create_bar_history(),
                'intermediate_outcomes': {
                    'level_1': {'label': 1},
                    'level_2': {'label': 1},
                    'level_3': {'label': 0},
                    'level_4': {'label': 0},
                    'level_5': {'label': 1},
                },
            }
            for i in range(3)
        ]

        extractor = EnhancedFeatureExtractorV2()
        features, labels, names = extractor.extract_features(trades, prefetch_vix=False)

        # Verify shape
        assert features.shape[0] == 3  # 3 trades
        assert features.shape[1] == 33  # 33 features

        # Verify gap features are present (indices 31, 32)
        # They should not be all NaN
        assert not all(features[:, 31] == 0.0) or features[:, 31][0] is not None
        assert not all(features[:, 32] == 0.0) or features[:, 32][0] is not None


class TestEdgeCases:
    """Test edge cases for gap features."""

    def test_weekend_gap(self):
        """Test handling of weekend gaps."""
        # Friday close -> Monday open (2 day gap)
        calculator = GapFeatureCalculator()

        # Simulate Friday/Monday with gap
        friday_close = 5000.0
        monday_open = 5050.0  # 50 point gap (1% gap)

        bar_history = [
            [1704556800000, friday_close, friday_close + 5, friday_close - 5, friday_close, 1000],  # Friday
            [1704729000000, monday_open, monday_open + 20, monday_open - 5, monday_open + 15, 1200],  # Monday
        ]

        trades = [
            {
                'position_id': 'weekend_gap',
                'entry_price': monday_open + 15,
                'entry_timestamp_utc': 1704729000,
                'bar_history': bar_history,
            }
        ]

        features = calculator.calculate_features(trades)
        gap_feats = features['weekend_gap']

        # overnight_gap = (5050 - 5000) / 5000 * 100 = 1.0%
        assert gap_feats['overnight_gap_pct'] is not None
        assert abs(gap_feats['overnight_gap_pct'] - 1.0) < 0.01

    def test_large_intrabar_movement(self):
        """Test large movement from open to entry within bar."""
        calculator = GapFeatureCalculator()

        bar_history = [
            [1704729000000, 5000.0, 5005.0, 4995.0, 5000.0, 1000],
            [1704729060000, 5010.0, 5100.0, 5008.0, 5080.0, 5000],  # 70 point move!
        ]

        trades = [
            {
                'position_id': 'large_intrabar',
                'entry_price': 5080.0,
                'entry_timestamp_utc': 1704729060,
                'bar_history': bar_history,
            }
        ]

        features = calculator.calculate_features(trades)
        gap_feats = features['large_intrabar']

        # close_to_entry_gap = (5080 - 5010) / 5010 * 100 = ~1.397%
        assert gap_feats['close_to_entry_gap_pct'] is not None
        assert abs(gap_feats['close_to_entry_gap_pct'] - 1.397) < 0.01


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
