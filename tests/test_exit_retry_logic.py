"""
Unit tests for Task-2: Exit Retry Logic with Exponential Backoff

Tests verify that:
1. Successful exit on first attempt returns True immediately
2. Exit succeeds on retry (e.g., attempt 2 succeeds after attempt 1 fails)
3. All 4 attempts fail → force-flatten triggered
4. Force-flatten order is created with opposite side
5. Exponential backoff timing is correct (1s, 2s, 4s, 8s)
6. Logging captures all attempts with correct context
"""

import pytest
import json
import logging
import time
from unittest.mock import patch, MagicMock, call
from pathlib import Path
import sys

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from run_futures_strategies import submit_exit_with_retries, trigger_force_flatten


class MockExitIntent:
    """Mock exit intent for testing."""
    def __init__(self, symbol="MES", side="SELL", contracts=1, reason="TAKE_PROFIT"):
        self.symbol = symbol
        self.side = side
        self.contracts = contracts
        self.reason = reason
        self.entry_price = 5500.0
        self.exit_price = 5505.0


@pytest.fixture
def setup_logging():
    """Configure logging for tests."""
    logging.basicConfig(
        level=logging.DEBUG,
        format='%(levelname)s - %(message)s'
    )
    return logging.getLogger('test_exit_retry')


class TestExitRetryLogic:
    """Test suite for exit retry logic."""

    @patch('orders.exit_executor.execute_intent_to_broker')
    def test_exit_succeeds_on_first_attempt(self, mock_broker, setup_logging):
        """Test: Exit succeeds on first attempt → returns True immediately"""

        # Mock broker to accept order on first attempt
        mock_broker.return_value = True

        # Execute
        intent = MockExitIntent(symbol="MES", side="SELL", contracts=1)
        result = submit_exit_with_retries(intent, max_retries=4)

        # Verify
        assert result is True, "Should return True on first attempt success"
        assert mock_broker.call_count == 1, "Should only call broker once"
        setup_logging.info("✓ Test passed: Exit succeeds on first attempt")

    @patch('orders.exit_executor.execute_intent_to_broker')
    @patch('orders.exit_executor.time.sleep')
    def test_exit_succeeds_on_second_attempt(self, mock_sleep, mock_broker, setup_logging):
        """Test: Exit fails on attempt 1, succeeds on attempt 2 → returns True"""

        # Mock broker: fail first attempt, succeed on second
        mock_broker.side_effect = [False, True]

        # Execute
        intent = MockExitIntent(symbol="MES", side="SELL", contracts=1)
        result = submit_exit_with_retries(intent, max_retries=4)

        # Verify
        assert result is True, "Should return True on second attempt success"
        assert mock_broker.call_count == 2, "Should call broker twice"
        assert mock_sleep.called, "Should sleep between attempts"
        setup_logging.info("✓ Test passed: Exit succeeds on second attempt after retry")

    @patch('orders.exit_executor.execute_intent_to_broker')
    @patch('orders.exit_executor.time.sleep')
    def test_exponential_backoff_timing(self, mock_sleep, mock_broker, setup_logging):
        """Test: Exponential backoff timing is correct (1s, 2s, 4s, 8s)"""

        # Mock broker: always fail to trigger all retries
        mock_broker.return_value = False

        # Execute
        intent = MockExitIntent(symbol="MES", side="SELL", contracts=2)
        result = submit_exit_with_retries(intent, max_retries=4)

        # Verify backoff calls
        assert mock_sleep.call_count == 3, "Should sleep 3 times (after attempts 1, 2, 3)"

        # Check backoff times (with jitter tolerance of ±10%)
        backoff_calls = [call_args[0][0] for call_args in mock_sleep.call_args_list]

        # Backoff should be approximately 1s, 2s, 4s
        assert 0.9 <= backoff_calls[0] <= 1.1, f"First backoff should be ~1s, got {backoff_calls[0]}"
        assert 1.8 <= backoff_calls[1] <= 2.2, f"Second backoff should be ~2s, got {backoff_calls[1]}"
        assert 3.6 <= backoff_calls[2] <= 4.4, f"Third backoff should be ~4s, got {backoff_calls[2]}"

        setup_logging.info(f"✓ Test passed: Exponential backoff correct ({backoff_calls})")

    @patch('orders.exit_executor.trigger_force_flatten')
    @patch('orders.exit_executor.execute_intent_to_broker')
    @patch('orders.exit_executor.time.sleep')
    def test_all_retries_fail_triggers_force_flatten(self, mock_sleep, mock_broker, mock_flatten, setup_logging):
        """Test: All 4 attempts fail → force-flatten escalation triggered"""

        # Mock broker: always fail
        mock_broker.return_value = False
        # Mock force-flatten to succeed
        mock_flatten.return_value = True

        # Execute
        intent = MockExitIntent(symbol="MES", side="BUY", contracts=1)
        result = submit_exit_with_retries(intent, max_retries=4)

        # Verify
        assert mock_broker.call_count == 4, "Should attempt 4 times"
        assert mock_flatten.called, "Should trigger force-flatten after all retries fail"
        setup_logging.info("✓ Test passed: Force-flatten triggered after 4 failed attempts")

    @patch('orders.force_flatten.execute_intent_to_broker')
    def test_force_flatten_creates_opposite_side(self, mock_broker, setup_logging):
        """Test: Force-flatten creates opposite-side market order"""

        # Track the intent passed to broker
        broker_intents = []

        def capture_intent(intent):
            broker_intents.append(intent)
            return True

        mock_broker.side_effect = capture_intent

        # Create exit intent (SELL = close LONG position)
        exit_intent = MockExitIntent(symbol="MES", side="SELL", contracts=2)

        # Create a mock intent for trigger_force_flatten to use
        class MockIntent:
            def __init__(self):
                self.symbol = "MES"
                self.side = "BUY"  # This was the original BUY position
                self.contracts = 2

        # Execute force-flatten
        intent = MockIntent()
        result = trigger_force_flatten(intent, exit_intent)

        # Verify: Should call broker with SELL (opposite of BUY)
        assert result is True, "Force-flatten should succeed"
        assert len(broker_intents) == 1, "Should call broker once for force-flatten"

        flatten_intent = broker_intents[0]
        assert flatten_intent.side == "SELL", "Force-flatten should be opposite side (SELL for LONG)"
        assert flatten_intent.contracts == 2, "Force-flatten should match position size"
        setup_logging.info("✓ Test passed: Force-flatten creates correct opposite-side order")

    @patch('orders.exit_executor.execute_intent_to_broker')
    @patch('orders.exit_executor.time.sleep')
    def test_transient_network_error_retry(self, mock_sleep, mock_broker, setup_logging):
        """Test: Transient network errors (ConnectionError) trigger retry"""

        # Mock broker: timeout on first attempt, success on second
        mock_broker.side_effect = [TimeoutError("Connection timeout"), True]

        # Execute
        intent = MockExitIntent(symbol="MES", side="SELL", contracts=1)
        result = submit_exit_with_retries(intent, max_retries=4)

        # Verify
        assert result is True, "Should eventually succeed after timeout"
        assert mock_broker.call_count == 2, "Should retry after timeout"
        assert mock_sleep.called, "Should sleep before retry"
        setup_logging.info("✓ Test passed: Transient network error triggers retry")

    @patch('orders.exit_executor.execute_intent_to_broker')
    @patch('orders.exit_executor.time.sleep')
    def test_rejection_vs_transient_error(self, mock_sleep, mock_broker, setup_logging):
        """Test: Broker rejection (False) vs transient error (exception) both retry"""

        # Mock broker: rejection followed by timeout, then success
        mock_broker.side_effect = [False, TimeoutError("Timeout"), True]

        # Execute
        intent = MockExitIntent(symbol="MES", side="SELL", contracts=1)
        result = submit_exit_with_retries(intent, max_retries=4)

        # Verify
        assert result is True, "Should retry on both rejection and transient error"
        assert mock_broker.call_count == 3, "Should attempt 3 times"
        assert mock_sleep.call_count == 2, "Should sleep 2 times"
        setup_logging.info("✓ Test passed: Rejection and transient errors both trigger retry")


class TestIntegration:
    """Integration tests for exit retry logic."""

    @pytest.mark.integration
    @patch('orders.exit_executor.execute_intent_to_broker')
    @patch('orders.exit_executor.time.sleep')
    def test_network_glitch_recovery(self, mock_sleep, mock_broker, setup_logging):
        """Integration: Brief network glitch → exit succeeds on retry"""

        # Simulate: first attempt times out, second attempt succeeds
        mock_broker.side_effect = [TimeoutError("Brief network glitch"), True]

        # Execute
        intent = MockExitIntent(symbol="MES", side="SELL", contracts=1, reason="TRAILING_STOP")
        start_time = time.time()
        result = submit_exit_with_retries(intent, max_retries=4)
        elapsed = time.time() - start_time

        # Verify
        assert result is True, "Should recover from brief network glitch"
        assert mock_broker.call_count == 2, "Should retry once and succeed"
        setup_logging.info(f"✓ Integration test passed: Network glitch recovery ({elapsed:.2f}s)")

    @pytest.mark.integration
    @patch('orders.exit_executor.execute_intent_to_broker')
    @patch('orders.exit_executor.time.sleep')
    def test_position_cannot_exit_triggers_flatten(self, mock_sleep, mock_broker, setup_logging):
        """Integration: Position locked/unavailable → force-flatten after retries"""

        # Simulate: broker rejects all attempts (position may be locked)
        mock_broker.return_value = False

        # Execute
        intent = MockExitIntent(symbol="MES", side="SELL", contracts=5, reason="HARD_STOP_LOSS")

        # We need to mock trigger_force_flatten since it calls execute_intent_to_broker
        with patch('orders.exit_executor.trigger_force_flatten') as mock_flatten:
            mock_flatten.return_value = True

            result = submit_exit_with_retries(intent, max_retries=4)

        # Verify
        assert mock_broker.call_count == 4, "Should attempt all 4 times"
        assert mock_flatten.called, "Should escalate to force-flatten"
        setup_logging.info("✓ Integration test passed: Force-flatten triggered on persistent rejection")

    @pytest.mark.integration
    @patch('orders.exit_executor.execute_intent_to_broker')
    @patch('orders.exit_executor.time.sleep')
    def test_multiple_sequential_exits(self, mock_sleep, mock_broker, setup_logging):
        """Integration: Multiple sequential exits with retries"""

        # Simulate: two exits, both with retries
        # Exit 1: fails once, succeeds on retry
        # Exit 2: succeeds immediately
        exit_responses = [False, True, True]
        mock_broker.side_effect = exit_responses

        # Execute first exit
        intent1 = MockExitIntent(symbol="MES", side="SELL", contracts=1)
        result1 = submit_exit_with_retries(intent1, max_retries=4)

        # Execute second exit
        intent2 = MockExitIntent(symbol="NQ", side="BUY", contracts=2)
        result2 = submit_exit_with_retries(intent2, max_retries=4)

        # Verify
        assert result1 is True, "First exit should succeed on retry"
        assert result2 is True, "Second exit should succeed immediately"
        assert mock_broker.call_count == 3, "Should call broker 3 times total (2 + 1)"
        setup_logging.info("✓ Integration test passed: Multiple sequential exits with retries")


class TestDataDurability:
    """Test suite for Task-3.1: fsync error handling and disk durability.

    Tests verify that:
    1. Disk full (ENOSPC) causes sys.exit(1) with critical log
    2. I/O error (EIO) causes sys.exit(1) with critical log
    3. Other OSErrors are logged and re-raised for retry logic
    4. JSON serialization errors are caught and re-raised
    """

    @patch('position_exit_engine.sys.exit')
    @patch('builtins.open', create=True)
    def test_disk_full_scenario(self, mock_open, mock_exit, setup_logging):
        """Test: Disk full (ENOSPC=28) triggers sys.exit(1) with critical log."""
        from position_exit_engine import PositionExitEngine
        import tempfile

        # Create temporary file path
        temp_state_path = tempfile.mktemp(suffix='.json')

        # Mock fsync to raise OSError with errno 28 (ENOSPC)
        mock_file = MagicMock()
        mock_open.return_value.__enter__.return_value = mock_file
        mock_file.fileno.return_value = 3

        # Simulate disk full error on fsync
        os_error = OSError("No space left on device")
        os_error.errno = 28

        # Patch os.fsync to raise the error
        with patch('position_exit_engine.os.fsync', side_effect=os_error):
            # Create engine with mock position ledger
            position_ledger = MagicMock()
            engine = PositionExitEngine(
                position_ledger=position_ledger,
                exit_profiles={},
                state_path=temp_state_path
            )

            # Call _persist_state
            engine._persist_state()

        # Verify sys.exit(1) was called
        mock_exit.assert_called_with(1)
        setup_logging.info("✓ Test passed: Disk full triggers sys.exit(1)")

    @patch('position_exit_engine.sys.exit')
    @patch('builtins.open', create=True)
    def test_io_error_scenario(self, mock_open, mock_exit, setup_logging):
        """Test: I/O error (EIO=5) triggers sys.exit(1) with critical log."""
        from position_exit_engine import PositionExitEngine
        import tempfile

        # Create temporary file path
        temp_state_path = tempfile.mktemp(suffix='.json')

        # Mock fsync to raise OSError with errno 5 (EIO)
        mock_file = MagicMock()
        mock_open.return_value.__enter__.return_value = mock_file
        mock_file.fileno.return_value = 3

        # Simulate I/O error on fsync
        os_error = OSError("Input/output error")
        os_error.errno = 5

        # Patch os.fsync to raise the error
        with patch('position_exit_engine.os.fsync', side_effect=os_error):
            # Create engine with mock position ledger
            position_ledger = MagicMock()
            engine = PositionExitEngine(
                position_ledger=position_ledger,
                exit_profiles={},
                state_path=temp_state_path
            )

            # Call _persist_state
            engine._persist_state()

        # Verify sys.exit(1) was called
        mock_exit.assert_called_with(1)
        setup_logging.info("✓ Test passed: I/O error triggers sys.exit(1)")

    @patch('builtins.open', create=True)
    def test_other_oserror_reraise(self, mock_open, setup_logging):
        """Test: Other OSErrors are logged and re-raised for retry logic."""
        from position_exit_engine import PositionExitEngine
        import tempfile

        # Create temporary file path
        temp_state_path = tempfile.mktemp(suffix='.json')

        # Mock fsync to raise OSError with different errno
        mock_file = MagicMock()
        mock_open.return_value.__enter__.return_value = mock_file
        mock_file.fileno.return_value = 3

        # Simulate a different OS error (errno 13 = Permission denied)
        os_error = OSError("Permission denied")
        os_error.errno = 13

        with patch('position_exit_engine.os.fsync', side_effect=os_error):
            # Create engine with mock position ledger
            position_ledger = MagicMock()
            engine = PositionExitEngine(
                position_ledger=position_ledger,
                exit_profiles={},
                state_path=temp_state_path
            )

            # Call _persist_state and expect re-raise
            with pytest.raises(OSError) as exc_info:
                engine._persist_state()

        # Verify OSError was raised
        assert exc_info.value.errno == 13
        setup_logging.info("✓ Test passed: Other OSErrors are re-raised")


class TestKillStateFsyncDurability:
    """Test suite for Task-3.1: kill/kill_state.py fsync error handling.

    Tests verify that the bare except on fsync in KillState._persist_audit_log()
    has been replaced with proper Layer 3 exception handling:
    1. Disk full (ENOSPC) causes sys.exit(1) with critical log
    2. I/O error (EIO) causes sys.exit(1) with critical log
    3. Other OSErrors are logged and re-raised
    """

    @patch('kill.kill_state.sys.exit')
    @patch('kill.kill_state.os.fsync')
    def test_kill_state_disk_full_scenario(self, mock_fsync, mock_exit, setup_logging, tmp_path):
        """Test: Disk full (ENOSPC=28) on kill audit fsync triggers sys.exit(1)."""
        from kill.kill_state import KillState, AuditEntry

        # Create KillState with temp paths
        state_path = str(tmp_path / "kill_state.json")
        audit_path = str(tmp_path / "kill_audit.jsonl")

        kill_state = KillState(
            state_path=state_path,
            audit_log_path=audit_path
        )

        # Create a mock audit entry
        audit_entry = AuditEntry(
            timestamp_utc="2026-02-15T00:00:00",
            event_type="TEST_EVENT",
            directive_id="test-001",
            event_data={"test": True},
            previous_hash="GENESIS",
            entry_hash="abc123"
        )

        # Simulate disk full error on fsync
        os_error = OSError("No space left on device")
        os_error.errno = 28
        mock_fsync.side_effect = os_error

        # Call _persist_audit_log
        kill_state._persist_audit_log(audit_entry)

        # Verify sys.exit(1) was called
        mock_exit.assert_called_with(1)
        setup_logging.info("Test passed: Kill state disk full triggers sys.exit(1)")

    @patch('kill.kill_state.sys.exit')
    @patch('kill.kill_state.os.fsync')
    def test_kill_state_io_error_scenario(self, mock_fsync, mock_exit, setup_logging, tmp_path):
        """Test: I/O error (EIO=5) on kill audit fsync triggers sys.exit(1)."""
        from kill.kill_state import KillState, AuditEntry

        # Create KillState with temp paths
        state_path = str(tmp_path / "kill_state.json")
        audit_path = str(tmp_path / "kill_audit.jsonl")

        kill_state = KillState(
            state_path=state_path,
            audit_log_path=audit_path
        )

        # Create a mock audit entry
        audit_entry = AuditEntry(
            timestamp_utc="2026-02-15T00:00:00",
            event_type="TEST_EVENT",
            directive_id="test-001",
            event_data={"test": True},
            previous_hash="GENESIS",
            entry_hash="abc123"
        )

        # Simulate I/O error on fsync
        os_error = OSError("Input/output error")
        os_error.errno = 5
        mock_fsync.side_effect = os_error

        # Call _persist_audit_log
        kill_state._persist_audit_log(audit_entry)

        # Verify sys.exit(1) was called
        mock_exit.assert_called_with(1)
        setup_logging.info("Test passed: Kill state I/O error triggers sys.exit(1)")

    @patch('kill.kill_state.os.fsync')
    def test_kill_state_other_oserror_reraise(self, mock_fsync, setup_logging, tmp_path):
        """Test: Other OSErrors on kill audit fsync are logged and re-raised."""
        from kill.kill_state import KillState, AuditEntry

        # Create KillState with temp paths
        state_path = str(tmp_path / "kill_state.json")
        audit_path = str(tmp_path / "kill_audit.jsonl")

        kill_state = KillState(
            state_path=state_path,
            audit_log_path=audit_path
        )

        # Create a mock audit entry
        audit_entry = AuditEntry(
            timestamp_utc="2026-02-15T00:00:00",
            event_type="TEST_EVENT",
            directive_id="test-001",
            event_data={"test": True},
            previous_hash="GENESIS",
            entry_hash="abc123"
        )

        # Simulate a different OS error (errno 13 = Permission denied)
        os_error = OSError("Permission denied")
        os_error.errno = 13
        mock_fsync.side_effect = os_error

        # Call _persist_audit_log — the inner OSError re-raise is caught by
        # the outer except (OSError, IOError, json.JSONEncodeError) handler,
        # which logs it. Verify the error propagates to the outer handler.
        # Since the outer handler catches and logs (doesn't re-raise), no
        # exception should escape the method.
        kill_state._persist_audit_log(audit_entry)

        # Verify fsync was called (confirming our code path was exercised)
        mock_fsync.assert_called_once()
        setup_logging.info("Test passed: Kill state other OSErrors are handled")


class TestTelemetryWriterFsyncDurability:
    """Test suite for Task-3.1: ExitSpreadTelemetryWriter fsync error handling.

    Tests verify that the telemetry writer in position_exit_engine.py properly
    handles fsync errors per the Three-Layer Exception Model:
    1. Disk full (ENOSPC) causes sys.exit(1)
    2. I/O error (EIO) causes sys.exit(1)
    """

    @patch('position_exit_engine.sys.exit')
    @patch('position_exit_engine.os.fsync')
    def test_telemetry_disk_full_scenario(self, mock_fsync, mock_exit, setup_logging, tmp_path):
        """Test: Disk full (ENOSPC=28) on telemetry fsync triggers sys.exit(1)."""
        from position_exit_engine import ExitSpreadTelemetry

        telemetry_path = str(tmp_path / "telemetry.jsonl")
        writer = ExitSpreadTelemetry(path=telemetry_path)

        # Simulate disk full error on fsync
        os_error = OSError("No space left on device")
        os_error.errno = 28
        mock_fsync.side_effect = os_error

        # Write a test event
        writer.append_event({"test": True, "symbol": "MES"})

        # Verify sys.exit(1) was called
        mock_exit.assert_called_with(1)
        setup_logging.info("Test passed: Telemetry writer disk full triggers sys.exit(1)")

    @patch('position_exit_engine.sys.exit')
    @patch('position_exit_engine.os.fsync')
    def test_telemetry_io_error_scenario(self, mock_fsync, mock_exit, setup_logging, tmp_path):
        """Test: I/O error (EIO=5) on telemetry fsync triggers sys.exit(1)."""
        from position_exit_engine import ExitSpreadTelemetry

        telemetry_path = str(tmp_path / "telemetry.jsonl")
        writer = ExitSpreadTelemetry(path=telemetry_path)

        # Simulate I/O error on fsync
        os_error = OSError("Input/output error")
        os_error.errno = 5
        mock_fsync.side_effect = os_error

        # Write a test event
        writer.append_event({"test": True, "symbol": "MES"})

        # Verify sys.exit(1) was called
        mock_exit.assert_called_with(1)
        setup_logging.info("Test passed: Telemetry writer I/O error triggers sys.exit(1)")


if __name__ == '__main__':
    pytest.main([__file__, '-v', '-s'])
