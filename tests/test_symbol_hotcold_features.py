#!/usr/bin/env python3
"""
Unit tests for symbol_hot_cold_indicator feature (ML-P2-004).

Tests the SymbolHotColdCalculator implementation for:
- Hot streak detection (3+ consecutive wins) → +1.0
- Cold streak detection (3+ consecutive losses) → -1.0
- Mixed pattern → 0.0
- Cold-start (< 5 prior trades) → 0.0
- No data leakage (uses only prior trades)
"""

import pytest
from research.ml.features.symbol_hotcold_features import SymbolHotColdCalculator


class TestSymbolHotColdCalculator:
    """Test suite for SymbolHotColdCalculator."""

    @pytest.fixture
    def calculator(self):
        """Create a calculator instance for tests."""
        return SymbolHotColdCalculator()

    def test_hot_streak_detection(self, calculator):
        """Test detection of hot streak (3+ consecutive wins)."""
        trades = [
            # ES: 5 wins in a row
            {'position_id': 'es_001', 'symbol': 'ES', 'entry_timestamp_utc': 1, 'state': 'CLOSED', 'pnl': 50},
            {'position_id': 'es_002', 'symbol': 'ES', 'entry_timestamp_utc': 2, 'state': 'CLOSED', 'pnl': 100},
            {'position_id': 'es_003', 'symbol': 'ES', 'entry_timestamp_utc': 3, 'state': 'CLOSED', 'pnl': 75},
            {'position_id': 'es_004', 'symbol': 'ES', 'entry_timestamp_utc': 4, 'state': 'CLOSED', 'pnl': 50},
            {'position_id': 'es_005', 'symbol': 'ES', 'entry_timestamp_utc': 5, 'state': 'CLOSED', 'pnl': 100},
            # After 5 wins, next trade should have HOT indicator
            {'position_id': 'es_006', 'symbol': 'ES', 'entry_timestamp_utc': 6, 'state': 'CLOSED', 'pnl': 50},
        ]

        features = calculator.calculate_features(trades)

        # First 5 trades should be cold-start (0.0)
        assert features['es_001']['symbol_hot_cold_indicator'] == 0.0
        assert features['es_002']['symbol_hot_cold_indicator'] == 0.0
        assert features['es_003']['symbol_hot_cold_indicator'] == 0.0
        assert features['es_004']['symbol_hot_cold_indicator'] == 0.0
        assert features['es_005']['symbol_hot_cold_indicator'] == 0.0
        # 6th trade should detect hot streak
        assert features['es_006']['symbol_hot_cold_indicator'] == 1.0

    def test_cold_streak_detection(self, calculator):
        """Test detection of cold streak (3+ consecutive losses)."""
        trades = [
            # NQ: 5 losses in a row
            {'position_id': 'nq_001', 'symbol': 'NQ', 'entry_timestamp_utc': 1, 'state': 'CLOSED', 'pnl': -50},
            {'position_id': 'nq_002', 'symbol': 'NQ', 'entry_timestamp_utc': 2, 'state': 'CLOSED', 'pnl': -100},
            {'position_id': 'nq_003', 'symbol': 'NQ', 'entry_timestamp_utc': 3, 'state': 'CLOSED', 'pnl': -75},
            {'position_id': 'nq_004', 'symbol': 'NQ', 'entry_timestamp_utc': 4, 'state': 'CLOSED', 'pnl': -50},
            {'position_id': 'nq_005', 'symbol': 'NQ', 'entry_timestamp_utc': 5, 'state': 'CLOSED', 'pnl': -100},
            # After 5 losses, next trade should have COLD indicator
            {'position_id': 'nq_006', 'symbol': 'NQ', 'entry_timestamp_utc': 6, 'state': 'CLOSED', 'pnl': -50},
        ]

        features = calculator.calculate_features(trades)

        # First 5 trades should be cold-start (0.0)
        assert features['nq_001']['symbol_hot_cold_indicator'] == 0.0
        assert features['nq_002']['symbol_hot_cold_indicator'] == 0.0
        assert features['nq_003']['symbol_hot_cold_indicator'] == 0.0
        assert features['nq_004']['symbol_hot_cold_indicator'] == 0.0
        assert features['nq_005']['symbol_hot_cold_indicator'] == 0.0
        # 6th trade should detect cold streak
        assert features['nq_006']['symbol_hot_cold_indicator'] == -1.0

    def test_mixed_pattern(self, calculator):
        """Test mixed pattern (wins and losses alternating)."""
        trades = [
            # MGC: alternating wins and losses
            {'position_id': 'mgc_001', 'symbol': 'MGC', 'entry_timestamp_utc': 1, 'state': 'CLOSED', 'pnl': 100},
            {'position_id': 'mgc_002', 'symbol': 'MGC', 'entry_timestamp_utc': 2, 'state': 'CLOSED', 'pnl': -50},
            {'position_id': 'mgc_003', 'symbol': 'MGC', 'entry_timestamp_utc': 3, 'state': 'CLOSED', 'pnl': 75},
            {'position_id': 'mgc_004', 'symbol': 'MGC', 'entry_timestamp_utc': 4, 'state': 'CLOSED', 'pnl': -25},
            {'position_id': 'mgc_005', 'symbol': 'MGC', 'entry_timestamp_utc': 5, 'state': 'CLOSED', 'pnl': 150},
            # After mixed pattern, next trade should have MIXED indicator (0.0)
            {'position_id': 'mgc_006', 'symbol': 'MGC', 'entry_timestamp_utc': 6, 'state': 'CLOSED', 'pnl': 50},
        ]

        features = calculator.calculate_features(trades)

        # First 5 trades should be cold-start (0.0)
        for i in range(1, 6):
            assert features[f'mgc_{i:03d}']['symbol_hot_cold_indicator'] == 0.0
        # 6th trade should have mixed indicator (0.0)
        assert features['mgc_006']['symbol_hot_cold_indicator'] == 0.0

    def test_cold_start_handling(self, calculator):
        """Test cold-start handling (< 5 prior trades)."""
        trades = [
            {'position_id': 'pos_001', 'symbol': 'CL', 'entry_timestamp_utc': 1, 'state': 'CLOSED', 'pnl': 50},
            {'position_id': 'pos_002', 'symbol': 'CL', 'entry_timestamp_utc': 2, 'state': 'CLOSED', 'pnl': 100},
            {'position_id': 'pos_003', 'symbol': 'CL', 'entry_timestamp_utc': 3, 'state': 'CLOSED', 'pnl': 75},
        ]

        features = calculator.calculate_features(trades)

        # All trades should be cold-start
        assert features['pos_001']['symbol_hot_cold_indicator'] == 0.0
        assert features['pos_002']['symbol_hot_cold_indicator'] == 0.0
        assert features['pos_003']['symbol_hot_cold_indicator'] == 0.0

    def test_multiple_symbols_independence(self, calculator):
        """Test that symbols are tracked independently."""
        trades = [
            # ES: 5 wins
            {'position_id': 'es_001', 'symbol': 'ES', 'entry_timestamp_utc': 1, 'state': 'CLOSED', 'pnl': 50},
            {'position_id': 'es_002', 'symbol': 'ES', 'entry_timestamp_utc': 2, 'state': 'CLOSED', 'pnl': 100},
            {'position_id': 'es_003', 'symbol': 'ES', 'entry_timestamp_utc': 3, 'state': 'CLOSED', 'pnl': 75},
            {'position_id': 'es_004', 'symbol': 'ES', 'entry_timestamp_utc': 4, 'state': 'CLOSED', 'pnl': 50},
            {'position_id': 'es_005', 'symbol': 'ES', 'entry_timestamp_utc': 5, 'state': 'CLOSED', 'pnl': 100},
            {'position_id': 'es_006', 'symbol': 'ES', 'entry_timestamp_utc': 6, 'state': 'CLOSED', 'pnl': 50},
            # NQ: 5 losses (starting at same timestamp as ES)
            {'position_id': 'nq_001', 'symbol': 'NQ', 'entry_timestamp_utc': 2, 'state': 'CLOSED', 'pnl': -100},
            {'position_id': 'nq_002', 'symbol': 'NQ', 'entry_timestamp_utc': 3, 'state': 'CLOSED', 'pnl': -75},
            {'position_id': 'nq_003', 'symbol': 'NQ', 'entry_timestamp_utc': 4, 'state': 'CLOSED', 'pnl': -50},
            {'position_id': 'nq_004', 'symbol': 'NQ', 'entry_timestamp_utc': 5, 'state': 'CLOSED', 'pnl': -100},
            {'position_id': 'nq_005', 'symbol': 'NQ', 'entry_timestamp_utc': 7, 'state': 'CLOSED', 'pnl': -50},
            {'position_id': 'nq_006', 'symbol': 'NQ', 'entry_timestamp_utc': 8, 'state': 'CLOSED', 'pnl': -50},
        ]

        features = calculator.calculate_features(trades)

        # ES should show hot (3+ consecutive wins in last 5)
        assert features['es_006']['symbol_hot_cold_indicator'] == 1.0
        # NQ should show cold (3+ consecutive losses in last 5)
        assert features['nq_006']['symbol_hot_cold_indicator'] == -1.0

    def test_no_data_leakage(self, calculator):
        """Test that no data leakage occurs (uses only prior trades)."""
        trades = [
            # Create a sequence where future knowledge would matter
            {'position_id': 'pos_001', 'symbol': 'TEST', 'entry_timestamp_utc': 1, 'state': 'CLOSED', 'pnl': 100},
            {'position_id': 'pos_002', 'symbol': 'TEST', 'entry_timestamp_utc': 2, 'state': 'CLOSED', 'pnl': 100},
            {'position_id': 'pos_003', 'symbol': 'TEST', 'entry_timestamp_utc': 3, 'state': 'CLOSED', 'pnl': 100},
            {'position_id': 'pos_004', 'symbol': 'TEST', 'entry_timestamp_utc': 4, 'state': 'CLOSED', 'pnl': -100},  # Break pattern
            {'position_id': 'pos_005', 'symbol': 'TEST', 'entry_timestamp_utc': 5, 'state': 'CLOSED', 'pnl': -100},
            {'position_id': 'pos_006', 'symbol': 'TEST', 'entry_timestamp_utc': 6, 'state': 'CLOSED', 'pnl': 100},  # Win after losses
        ]

        features = calculator.calculate_features(trades)
        is_valid, violations = calculator.validate_no_leakage(trades, features)

        assert is_valid, f"Data leakage violations: {violations}"
        # pos_003 should show cold-start (only 3 prior trades)
        assert features['pos_003']['symbol_hot_cold_indicator'] == 0.0
        # pos_004 should show cold-start (only 4 prior trades, need 5 for calculation)
        assert features['pos_004']['symbol_hot_cold_indicator'] == 0.0
        # pos_005 should show hot (last 5 prior = 004, 003, 002, 001 with 1 loss and 3 wins = not 3+ consecutive)
        # Actually: pos_005 looks at prior 5: pos_004(-), pos_003(+), pos_002(+), pos_001(+) = 4 trades
        # still only 4, so cold-start
        assert features['pos_005']['symbol_hot_cold_indicator'] == 0.0
        # pos_006 should show hot (last 5 prior: pos_005(-), pos_004(-), pos_003(+), pos_002(+), pos_001(+))
        # Pattern: loss, loss, win, win, win = 3 consecutive wins at the end -> HOT
        assert features['pos_006']['symbol_hot_cold_indicator'] == 1.0

    def test_feature_value_range(self, calculator):
        """Test that feature values are in the correct range [-1.0, 0.0, 1.0]."""
        trades = [
            {'position_id': f'pos_{i:03d}', 'symbol': 'RANGE', 'entry_timestamp_utc': i, 'state': 'CLOSED', 'pnl': 100 if i % 2 else -100}
            for i in range(1, 21)  # 20 trades
        ]

        features = calculator.calculate_features(trades)

        for position_id, feature_dict in features.items():
            value = feature_dict['symbol_hot_cold_indicator']
            assert value in [-1.0, 0.0, 1.0], f"Invalid value {value} for {position_id}"

    def test_lookback_window_size(self, calculator):
        """Test that the lookback window uses exactly 5 prior trades."""
        trades = [
            # Create a pattern where exactly 5 prior trades are wins
            {'position_id': 'win_001', 'symbol': 'LOOKBACK', 'entry_timestamp_utc': 1, 'state': 'CLOSED', 'pnl': -100},  # Loss
            {'position_id': 'win_002', 'symbol': 'LOOKBACK', 'entry_timestamp_utc': 2, 'state': 'CLOSED', 'pnl': 100},   # Win
            {'position_id': 'win_003', 'symbol': 'LOOKBACK', 'entry_timestamp_utc': 3, 'state': 'CLOSED', 'pnl': 100},   # Win
            {'position_id': 'win_004', 'symbol': 'LOOKBACK', 'entry_timestamp_utc': 4, 'state': 'CLOSED', 'pnl': 100},   # Win
            {'position_id': 'win_005', 'symbol': 'LOOKBACK', 'entry_timestamp_utc': 5, 'state': 'CLOSED', 'pnl': 100},   # Win
            {'position_id': 'win_006', 'symbol': 'LOOKBACK', 'entry_timestamp_utc': 6, 'state': 'CLOSED', 'pnl': 100},   # Win
            # Last 5 trades: win_006, win_005, win_004, win_003, win_002 = all wins -> HOT
            {'position_id': 'check_001', 'symbol': 'LOOKBACK', 'entry_timestamp_utc': 7, 'state': 'CLOSED', 'pnl': -100},
        ]

        features = calculator.calculate_features(trades)

        # check_001 should see hot (last 5 prior: all wins)
        assert features['check_001']['symbol_hot_cold_indicator'] == 1.0


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
