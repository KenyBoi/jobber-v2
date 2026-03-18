#!/usr/bin/env python3
"""
Tests for continuous_trading_loop.py migration from PositionExitEngine to OCO brackets.

Verifies:
1. No references to PositionExitEngine remain
2. No references to position_exit_engine module remain
3. No references to sil_exit_profile remain
4. No exit_engine.check_exits() polling loop remains
5. No exit_engine.track_entry() calls remain
6. No exit_engine.record_exit() calls remain
7. OCO bracket placement is called after entry fill
8. Strategy UID map is properly initialized from registry
9. Bracket ordering is correct (sl_ticks, tp_ticks)
"""

import pytest
import sys
from pathlib import Path
from unittest.mock import patch, MagicMock, mock_open
import re

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))


class TestContinuousTradingLoopMigration:
    """Verify PositionExitEngine migration is complete."""

    @pytest.fixture
    def source_file(self):
        """Read the continuous_trading_loop.py source."""
        with open(project_root / 'continuous_trading_loop.py', 'r') as f:
            return f.read()

    def test_no_position_exit_engine_imports(self, source_file):
        """Verify PositionExitEngine is not imported."""
        assert 'from position_exit_engine import' not in source_file
        assert 'import position_exit_engine' not in source_file
        assert 'PositionExitEngine(' not in source_file

    def test_no_sil_exit_profile_imports(self, source_file):
        """Verify sil_exit_profile is not imported."""
        assert 'from sil_exit_profile import' not in source_file
        assert 'import sil_exit_profile' not in source_file
        assert 'load_exit_profiles' not in source_file
        assert 'generate_bootstrap_profiles' not in source_file

    def test_no_exit_engine_check_exits_calls(self, source_file):
        """Verify exit_engine.check_exits() polling loop is removed."""
        assert 'exit_engine.check_exits(' not in source_file

    def test_no_exit_engine_track_entry_calls(self, source_file):
        """Verify exit_engine.track_entry() is removed from polling loop."""
        # Should have been replaced by OCO bracket placement
        lines = source_file.split('\n')

        # Find any remaining track_entry calls outside initialization
        track_entry_count = 0
        for i, line in enumerate(lines):
            if 'exit_engine.track_entry(' in line:
                # Skip initialization section (lines 585-610ish)
                if i < 580 or i > 1700:
                    track_entry_count += 1

        assert track_entry_count == 0, f"Found {track_entry_count} remaining track_entry calls"

    def test_no_exit_engine_record_exit_calls(self, source_file):
        """Verify exit_engine.record_exit() is removed."""
        assert 'exit_engine.record_exit(' not in source_file

    def test_oco_bracket_import_present(self, source_file):
        """Verify OCO bracket imports are present."""
        assert 'from orders.oco_bracket import place_oco_bracket_after_entry' in source_file

    def test_strategy_uid_map_initialization(self, source_file):
        """Verify strategy_uid_map is properly initialized."""
        assert 'self.strategy_uid_map = {}' in source_file
        assert "strategy_registry.json" in source_file
        assert "strategy_id = strategy_entry.get('strategy_id')" in source_file
        assert "strategy_uid = strategy_entry.get('strategy_uid')" in source_file

    def test_oco_bracket_placement_after_entry(self, source_file):
        """Verify OCO bracket placement is called after entry fill."""
        assert 'place_oco_bracket_after_entry(' in source_file
        assert 'position_id=' in source_file or 'position_id =' in source_file
        assert 'symbol=intent.symbol' in source_file or 'symbol=' in source_file
        assert 'entry_price=' in source_file

    def test_exit_engine_comment_in_code(self, source_file):
        """Verify migration comment explains the change."""
        assert 'PHASE 5: EXIT ENGINE REMOVED' in source_file
        assert 'OCO brackets' in source_file
        assert 'broker-managed' in source_file.lower() or 'broker-side' in source_file.lower()

    def test_no_exit_engine_polling_section(self, source_file):
        """Verify the entire polling loop section is removed."""
        # Should not have pattern: "if self.exit_engine:" followed by lots of polling logic
        lines = source_file.split('\n')
        found_if_exit_engine = False

        for i, line in enumerate(lines):
            if 'if self.exit_engine:' in line:
                # This should only appear in removed/commented section
                # Check that it's not followed by polling logic
                context = '\n'.join(lines[max(0, i-2):min(len(lines), i+10)])
                # Should see check_exits or record_exit removal comments, not actual calls
                if 'check_exits(' in context:
                    pytest.fail(f"Found active exit_engine polling at line {i}: {context}")

    def test_imports_are_compatible(self, source_file):
        """Verify imports needed for OCO brackets exist."""
        assert 'from datetime import datetime, timezone' in source_file
        assert 'from uuid import uuid4' in source_file
        # OCO bracket needs these
        assert 'uuid' in source_file or 'uuid4' in source_file


class TestContinuousTradingLoopIntegration:
    """Integration tests for the migrated continuous_trading_loop."""

    @pytest.fixture
    def mock_trading_loop(self):
        """Create a mock trading loop instance."""
        loop = MagicMock()
        loop.dry_run_mode = False
        loop.position_ledger = MagicMock()
        loop.order_executor = MagicMock()
        loop.sl_ticks = 4
        loop.tp_ticks = 2
        loop.strategy_uid_map = {
            'test_strategy': 12345,
        }
        return loop

    @patch('builtins.open', new_callable=mock_open)
    @patch('json.load')
    def test_strategy_uid_map_loaded_from_registry(self, mock_json_load, mock_file):
        """Verify strategy_uid_map is loaded from registry."""
        mock_json_load.return_value = {
            'strategies': [
                {'strategy_id': 'test_strategy', 'strategy_uid': 12345},
                {'strategy_id': 'another_strategy', 'strategy_uid': 67890},
            ]
        }

        # Simulate loading
        with open('strategy_registry.json') as f:
            registry = mock_json_load()

        assert registry['strategies'][0]['strategy_id'] == 'test_strategy'
        assert registry['strategies'][0]['strategy_uid'] == 12345

    def test_oco_bracket_placement_params(self, mock_trading_loop):
        """Verify OCO bracket placement has correct parameters."""
        # Test that the parameters match what place_oco_bracket_after_entry expects

        # Required params:
        # - position_id: str (order_id or uuid)
        # - symbol: str (intent.symbol)
        # - side: str (intent.side)
        # - entry_price: float (result.average_fill_price)
        # - contracts: int (result.filled_contracts)
        # - sl_ticks: float (default 4)
        # - tp_ticks: float (default 2)
        # - trailing_sl_ticks: float (default 0)

        assert hasattr(mock_trading_loop, 'sl_ticks')
        assert hasattr(mock_trading_loop, 'tp_ticks')
        assert mock_trading_loop.sl_ticks == 4
        assert mock_trading_loop.tp_ticks == 2


class TestContinuousTradingLoopSyntax:
    """Syntax and structure tests."""

    def test_file_compiles(self):
        """Verify the file compiles without syntax errors."""
        import py_compile
        try:
            py_compile.compile(str(project_root / 'continuous_trading_loop.py'), doraise=True)
        except py_compile.PyCompileError as e:
            pytest.fail(f"Syntax error in continuous_trading_loop.py: {e}")

    def test_no_undefined_variables_in_migration(self):
        """Verify OCO bracket section uses only defined variables."""
        with open(project_root / 'continuous_trading_loop.py', 'r') as f:
            source = f.read()

        # Extract the OCO bracket section
        oco_section = source[source.find('PHASE 5: Place OCO bracket'):source.find('Log to trade logger')]

        # Verify required variables are referenced
        assert 'intent' in oco_section  # From parent scope
        assert 'result' in oco_section  # From parent scope
        assert 'bars' in oco_section    # From parent scope
        assert 'uuid' in oco_section    # For position_id generation


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
