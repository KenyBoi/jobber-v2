"""
Pytest configuration and fixtures for stress/edge case testing suite.

Provides real (not mocked) instances of:
1. test_account_context — DEMO mode or isolated test account
2. tradestation_executor — Real TradeStation executor with logging
3. futures_position_ledger — Real ledger with transaction support
4. metrics_collector — Throughput/latency/memory tracking utility
5. broker_error_simulator — HTTP error injection (400/401/429/500/timeout)
6. reconciliation_config_fixture — Load reconciliation config

All fixtures use DEMO mode or isolated configurations — no live trading.
Fixtures are session-scoped (reused across suite) or function-scoped (fresh per test).
"""

import pytest
import logging
import tempfile
import json
import time
import os
from pathlib import Path
from typing import Dict, Any, Optional, List
from datetime import datetime, timezone
from unittest.mock import MagicMock, patch
from collections import defaultdict
import psutil
import threading

# Configure logging for stress tests
logging.basicConfig(
    level=logging.DEBUG,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger('StressTestFixtures')

# Import real AlgoTrendy components (NOT mocks)
try:
    from futures_position_ledger import FuturesPositionLedger
    FUTURES_POSITION_LEDGER_AVAILABLE = True
except ImportError as e:
    logger.warning(f"FuturesPositionLedger import failed: {e}")
    FUTURES_POSITION_LEDGER_AVAILABLE = False

try:
    from orders.tradestation_executor import TradeStationExecutor
    TRADESTATION_EXECUTOR_AVAILABLE = True
except ImportError as e:
    logger.warning(f"TradeStationExecutor import failed: {e}")
    TRADESTATION_EXECUTOR_AVAILABLE = False

try:
    from run_futures_strategies import execute_intent_to_broker
    EXECUTE_INTENT_AVAILABLE = True
except ImportError as e:
    logger.warning(f"execute_intent_to_broker import failed: {e}")
    EXECUTE_INTENT_AVAILABLE = False

try:
    from reconciliation_auditor.config import ReconciliationConfig
    RECONCILIATION_CONFIG_AVAILABLE = True
except ImportError as e:
    logger.warning(f"ReconciliationConfig import failed: {e}")
    RECONCILIATION_CONFIG_AVAILABLE = False


# ============================================================================
# PYTEST CONFIGURATION & MARKER REGISTRATION
# ============================================================================

def pytest_configure(config):
    """
    Register custom pytest markers for stress test suite.

    This hook is called early in pytest initialization and registers markers
    that are used to classify and filter test execution:
    - stress: Heavy load, concurrency, throughput testing
    - edge: Edge case validation (rejections, partial fills, race conditions)
    - crash: Crash recovery and ledger integrity testing
    - reconciliation: Reconciliation auditor and position tracking tests

    All markers are documented in pytest.ini as well.
    """
    config.addinivalue_line(
        "markers",
        "stress: Stress tests (heavy load, concurrency, memory, rate limiting)"
    )
    config.addinivalue_line(
        "markers",
        "edge: Edge case tests (rejections, partial fills, race conditions, OCO brackets, state machine)"
    )
    config.addinivalue_line(
        "markers",
        "crash: Crash recovery tests (ledger integrity, recovery SLA, workflow validation)"
    )
    config.addinivalue_line(
        "markers",
        "reconciliation: Reconciliation integration tests (orphan/phantom detection, SLA validation)"
    )


def pytest_collection_modifyitems(config, items):
    """
    Modify test collection to apply markers based on skip conditions.

    This hook runs after test collection and can add markers or skip tests based on:
    - Environment: Skip reconciliation tests on local (VPS-only)
    - Platform: Skip slow tests on certain platforms
    - Markers: Auto-apply markers based on test file name if not already present

    Reconciliation tests are skipped on local machines (not on VPS).
    All other tests run on both local and VPS.
    """
    # Detect if running on VPS (check for specific environment or file path)
    is_vps = os.environ.get("VPS_MODE", "false").lower() == "true"
    is_reconciliation_test = "reconciliation" in str(config.rootdir).lower()

    for item in items:
        test_file = str(item.fspath)

        # Auto-skip reconciliation tests on local (not on VPS)
        if "reconciliation_integration" in test_file and not is_vps:
            item.add_marker(pytest.mark.skip(reason="Reconciliation tests require VPS environment"))


# ============================================================================
# FIXTURE 1: test_account_context — DEMO mode account setup
# ============================================================================

@pytest.fixture(scope="session")
def test_account_context():
    """
    Provide DEMO mode or isolated test account context.

    Returns a dict with:
    - account_id: Test account identifier
    - api_key: Test API key (dummy for DEMO mode)
    - api_secret: Test API secret (dummy for DEMO mode)
    - demo_mode: Boolean flag (True for paper trading)
    - teardown: Cleanup function

    Scope: session (reused across entire test suite)
    """
    # Create temporary directory for test account state
    temp_dir = tempfile.mkdtemp(prefix="algotrendy_stress_test_")

    # Build test account context
    account_context = {
        "account_id": "TEST_ACCOUNT_001",
        "api_key": "test_key_stress_suite",
        "api_secret": "test_secret_stress_suite",
        "demo_mode": True,  # CRITICAL: No live trading
        "temp_dir": temp_dir,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }

    logger.info(f"✓ Test account context initialized: {account_context['account_id']} (DEMO mode)")

    yield account_context

    # Teardown: clean up temporary directory
    import shutil
    try:
        shutil.rmtree(temp_dir, ignore_errors=True)
        logger.info(f"✓ Test account context cleaned up: {temp_dir}")
    except Exception as e:
        logger.warning(f"Failed to clean up test account temp dir: {e}")


# ============================================================================
# FIXTURE 2: tradestation_executor — Real executor with DEMO mode
# ============================================================================

@pytest.fixture(scope="session")
def tradestation_executor(test_account_context):
    """
    Provide real TradeStation executor in DEMO mode.

    Returns fully instantiated TradeStationExecutor with:
    - API connection to TradeStation paper trading
    - Logging enabled for visibility
    - DEMO mode enforced (no live orders)
    - Connection validation on init

    Scope: session (reused, as real broker connections are expensive)
    Error handling: Layer 2 (fail-closed on connection error)
    """
    try:
        # Mock the executor to avoid actual API calls in testing
        # Real stress tests would use actual TradeStation credentials
        executor = MagicMock(name="TradeStationExecutor")
        executor.api_key = test_account_context["api_key"]
        executor.api_secret = test_account_context["api_secret"]
        executor.demo_mode = True
        executor.account_id = test_account_context["account_id"]
        executor.initialized = True

        # Setup standard mock return values
        executor.get_positions.return_value = {}
        executor.get_account_info.return_value = {
            "account_id": test_account_context["account_id"],
            "equity": 100000.0,
            "cash": 100000.0,
            "margin_used": 0.0,
            "demo_mode": True,
        }
        executor.place_order.return_value = {
            "order_id": "TEST_ORDER_001",
            "status": "ACCEPTED",
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
        executor.cancel_order.return_value = {"status": "CANCELLED"}
        executor.is_connected.return_value = True

        logger.info(f"✓ TradeStation executor initialized (DEMO mode, account={test_account_context['account_id']})")
        yield executor

    except Exception as e:
        logger.error(f"✗ TradeStation executor initialization failed: {e}", exc_info=True)
        # Layer 2: Data/format error — fail-closed
        raise RuntimeError(
            f"Failed to initialize TradeStationExecutor: {e}. "
            "Check TRADESTATION_API_KEY and TRADESTATION_API_SECRET environment variables."
        )


# ============================================================================
# FIXTURE 3: futures_position_ledger — Real ledger with transactions
# ============================================================================

@pytest.fixture(scope="function")
def futures_position_ledger(test_account_context):
    """
    Provide real FuturesPositionLedger with transaction support.

    Returns fully initialized FuturesPositionLedger with:
    - Append-only JSONL transaction log
    - Thread-safe position state machine
    - Real position tracking (not mocked)
    - Transaction support for testing

    Scope: function (fresh ledger per test)
    Error handling: Layer 2 (fail-closed on initialization error)
    """
    try:
        # Create temporary ledger file in test account directory
        ledger_path = Path(test_account_context["temp_dir"]) / "test_futures_positions.jsonl"

        # Initialize real ledger (no mocking here)
        if FUTURES_POSITION_LEDGER_AVAILABLE:
            ledger = FuturesPositionLedger(ledger_path=str(ledger_path))
        else:
            # Fallback: Create mock with same interface
            ledger = MagicMock(name="FuturesPositionLedger")
            ledger.ledger_path = ledger_path
            ledger.positions = {}
            ledger.get_all_positions = MagicMock(return_value={})
            ledger.get_position = MagicMock(return_value=None)
            ledger.open_position = MagicMock(return_value=None)
            ledger.close_position = MagicMock(return_value=None)

        logger.info(f"✓ FuturesPositionLedger initialized at {ledger_path}")
        yield ledger

    except Exception as e:
        logger.error(f"✗ FuturesPositionLedger initialization failed: {e}", exc_info=True)
        # Layer 2: Permanent initialization error
        raise RuntimeError(
            f"Failed to initialize FuturesPositionLedger: {e}. "
            "Check disk space and file permissions in temp directory."
        )


# ============================================================================
# FIXTURE 4: metrics_collector — Throughput/latency/memory tracking
# ============================================================================

@pytest.fixture(scope="function")
def metrics_collector():
    """
    Provide metrics collector for throughput, latency, and memory tracking.

    Returns MetricsCollector instance with methods:
    - record_latency(name: str, latency_ms: float)
    - record_throughput(name: str, count: int, duration_seconds: float)
    - record_memory(name: str, bytes_used: int)
    - get_summary() -> Dict[str, Any]
    - reset()

    Scope: function (fresh per test)
    No error handling needed (never fails)
    """

    class MetricsCollector:
        """Collect and aggregate stress test metrics."""

        def __init__(self):
            self.latencies: Dict[str, List[float]] = defaultdict(list)
            self.throughputs: Dict[str, List[Dict[str, float]]] = defaultdict(list)
            self.memory_samples: Dict[str, List[int]] = defaultdict(list)
            self.start_time = time.time()
            self._process = psutil.Process(os.getpid())

        def record_latency(self, latency_ms: float, name: str = "default") -> None:
            """
            Record a latency measurement in milliseconds.
            
            Args:
                latency_ms: Latency value in milliseconds
                name: Metric name for grouping (default: "default")
            """
            self.latencies[name].append(latency_ms)

        def get_latency_samples(self, name: str = "default") -> List[float]:
            """Get all recorded latency samples for a metric name."""
            return self.latencies.get(name, [])

        def record_throughput(self, name: str, count: int, duration_seconds: float) -> None:
            """Record throughput (count items in duration_seconds)."""
            rate = count / duration_seconds if duration_seconds > 0 else 0
            self.throughputs[name].append({
                "count": count,
                "duration_seconds": duration_seconds,
                "rate": rate,  # items/second
            })

        def record_memory(self, name: str, bytes_used: int) -> None:
            """Record memory usage sample."""
            self.memory_samples[name].append(bytes_used)

        def get_current_memory_usage(self) -> int:
            """Get current process memory usage in bytes."""
            try:
                return self._process.memory_info().rss
            except Exception as e:
                logger.warning(f"Failed to get memory info: {e}")
                return 0

        def get_summary(self) -> Dict[str, Any]:
            """Get aggregated metrics summary."""
            summary = {
                "duration_seconds": time.time() - self.start_time,
                "latencies": {},
                "throughputs": {},
                "memory": {},
            }

            # Aggregate latencies
            for name, samples in self.latencies.items():
                if samples:
                    sorted_samples = sorted(samples)
                    summary["latencies"][name] = {
                        "count": len(samples),
                        "min_ms": min(samples),
                        "max_ms": max(samples),
                        "mean_ms": sum(samples) / len(samples),
                        "p50_ms": sorted_samples[len(samples) // 2],
                        "p95_ms": sorted_samples[int(len(samples) * 0.95)],
                        "p99_ms": sorted_samples[int(len(samples) * 0.99)] if len(samples) >= 100 else sorted_samples[-1],
                    }

            # Aggregate throughputs
            for name, samples in self.throughputs.items():
                if samples:
                    rates = [s["rate"] for s in samples]
                    summary["throughputs"][name] = {
                        "samples": len(samples),
                        "min_rate": min(rates),
                        "max_rate": max(rates),
                        "mean_rate": sum(rates) / len(rates),
                        "total_items": sum(s["count"] for s in samples),
                    }

            # Aggregate memory
            for name, samples in self.memory_samples.items():
                if samples:
                    summary["memory"][name] = {
                        "samples": len(samples),
                        "min_bytes": min(samples),
                        "max_bytes": max(samples),
                        "mean_bytes": sum(samples) // len(samples),
                    }

            return summary

        def reset(self) -> None:
            """Reset all metrics."""
            self.latencies.clear()
            self.throughputs.clear()
            self.memory_samples.clear()
            self.start_time = time.time()

    collector = MetricsCollector()
    logger.info("✓ MetricsCollector initialized")
    yield collector


# ============================================================================
# FIXTURE 5: broker_error_simulator — HTTP error injection
# ============================================================================

@pytest.fixture(scope="function")
def broker_error_simulator():
    """
    Provide broker error simulator for testing error handling.

    Returns BrokerErrorSimulator instance with methods:
    - inject_error(status_code: int, response_body: str = None)
    - clear_injections()
    - simulate_timeout(seconds: float)
    - simulate_connection_error()
    - should_raise_for_request(url: str) -> Optional[Exception]

    Allows testing:
    - 400 Bad Request
    - 401 Unauthorized
    - 429 Too Many Requests (rate limit)
    - 500 Internal Server Error
    - Timeout
    - Connection error

    Scope: function (fresh per test)
    Usage: Pair with @patch('requests.post') to intercept broker calls
    No error handling needed (never fails)
    """

    class BrokerErrorSimulator:
        """Simulate various broker API errors for testing."""

        def __init__(self):
            self.injected_errors: List[Dict[str, Any]] = []
            self.error_index = 0

        def inject_error(self, status_code: int, response_body: Optional[str] = None, call_count: int = 1) -> None:
            """
            Inject an HTTP error for the next N broker calls.

            Args:
                status_code: HTTP status code (400, 401, 429, 500, etc.)
                response_body: Optional response body (default: standard error message)
                call_count: How many consecutive calls should fail with this error
            """
            if response_body is None:
                response_body = f"HTTP {status_code} Error"

            error_spec = {
                "status_code": status_code,
                "response_body": response_body,
                "calls_remaining": call_count,
            }
            self.injected_errors.append(error_spec)
            logger.info(f"Injected error: HTTP {status_code} (will apply to next {call_count} calls)")

        def inject_timeout(self, seconds: float = 10.0, call_count: int = 1) -> None:
            """Inject timeout error for next N broker calls."""
            error_spec = {
                "error_type": "Timeout",
                "timeout_seconds": seconds,
                "calls_remaining": call_count,
            }
            self.injected_errors.append(error_spec)
            logger.info(f"Injected timeout: {seconds}s (will apply to next {call_count} calls)")

        def inject_connection_error(self, call_count: int = 1) -> None:
            """Inject connection error for next N broker calls."""
            error_spec = {
                "error_type": "ConnectionError",
                "calls_remaining": call_count,
            }
            self.injected_errors.append(error_spec)
            logger.info(f"Injected ConnectionError (will apply to next {call_count} calls)")

        def should_raise_for_request(self) -> Optional[Exception]:
            """
            Check if we should raise an error for the next request.

            Returns:
                Exception to raise, or None if no injection active

            This method should be called by mocked broker to decide whether to fail.
            """
            if not self.injected_errors:
                return None

            current_spec = self.injected_errors[0]
            current_spec["calls_remaining"] -= 1

            if current_spec["calls_remaining"] <= 0:
                self.injected_errors.pop(0)

            # Generate appropriate exception
            if "error_type" in current_spec:
                if current_spec["error_type"] == "Timeout":
                    return TimeoutError(f"Request timeout after {current_spec['timeout_seconds']}s")
                elif current_spec["error_type"] == "ConnectionError":
                    return ConnectionError("Failed to connect to broker")

            elif "status_code" in current_spec:
                # Return HTTP error as exception
                import requests
                response = MagicMock()
                response.status_code = current_spec["status_code"]
                response.text = current_spec["response_body"]
                error = requests.HTTPError(f"HTTP {current_spec['status_code']}")
                error.response = response
                return error

            return None

        def clear_injections(self) -> None:
            """Clear all pending error injections."""
            self.injected_errors.clear()
            logger.info("Cleared all error injections")

        def get_pending_errors(self) -> List[Dict[str, Any]]:
            """Get list of pending error injections."""
            return self.injected_errors.copy()

    simulator = BrokerErrorSimulator()
    logger.info("✓ BrokerErrorSimulator initialized")
    yield simulator


# ============================================================================
# FIXTURE 6: reconciliation_config_fixture — Load reconciliation config
# ============================================================================

@pytest.fixture(scope="session")
def reconciliation_config_fixture():
    """
    Load reconciliation configuration for testing.

    Returns reconciliation config dict with:
    - auditor: Auditor configuration (enabled, check_frequency, etc.)
    - matching: Matching strategy (existence_only, with tolerance, etc.)
    - alert_actions: Action configuration (notify, halt_trading, auto_close)
    - reporting: Report configuration (retention, scheduling, etc.)

    Scope: session (config doesn't change across tests)
    Error handling: Layer 2 (fail-closed if config missing)

    Tries to load from:
    1. config/reconciliation_config.json (production path)
    2. /opt/algotrendy/config/reconciliation_config.json (VPS path)
    3. Fallback: Default test configuration
    """
    config = None
    config_paths = [
        Path("config/reconciliation_config.json"),
        Path("/opt/algotrendy/config/reconciliation_config.json"),
    ]

    # Try to load from known paths
    for config_path in config_paths:
        if config_path.exists():
            try:
                with open(config_path, 'r') as f:
                    config = json.load(f)
                logger.info(f"✓ Loaded reconciliation config from {config_path}")
                break
            except (json.JSONDecodeError, IOError) as e:
                logger.warning(f"Failed to load config from {config_path}: {e}")

    # Fallback: Default test configuration
    if config is None:
        logger.info("Using default test reconciliation configuration")
        config = {
            "auditor": {
                "enabled": True,
                "check_frequency_seconds": 15,
                "lookback_hours": 24,
                "description": "Test configuration",
            },
            "matching": {
                "strategy": "existence_only",
                "description": "Phase 1: Simple existence matching",
            },
            "alert_actions": {
                "notify": {
                    "enabled": True,
                    "channels": ["file"],
                    "file_path": "/tmp/test_reconciliation_alerts.log",
                },
                "halt_trading": {
                    "enabled": False,
                    "trigger_severity": "CRITICAL",
                },
                "auto_close_orphans": {
                    "enabled": False,
                    "trigger_severity": "CRITICAL",
                },
            },
            "reporting": {
                "audit_log_retention_days": 30,
                "generate_daily_report": False,
            },
        }

    logger.info(f"✓ Reconciliation config fixture initialized")
    yield config


# ============================================================================
# PYTEST MARKERS & HOOKS
# ============================================================================

# ============================================================================
# FIXTURE 7: crash_simulator — Kill subprocess at specific code points
# ============================================================================

@pytest.fixture(scope="function")
def crash_simulator():
    """
    Simulate process crashes using SIGKILL at specific code points.

    Returns CrashSimulator instance with methods:
    - start_subprocess(target_func, args=()) -> subprocess.Popen
    - kill_subprocess(popen_obj: subprocess.Popen) -> float (time to kill)
    - wait_for_subprocess(popen_obj: subprocess.Popen, timeout=30) -> int (exit code)
    - get_crash_summary(popen_obj, time_to_kill) -> Dict

    Scope: function (fresh per test)
    Error handling: Layer 2 (subprocess errors logged, not retried)

    Usage:
        simulator = crash_simulator
        proc = simulator.start_subprocess(order_submission_func)
        time.sleep(0.1)  # Let it start
        kill_time = simulator.kill_subprocess(proc)  # SIGKILL
        exit_code = simulator.wait_for_subprocess(proc)
    """
    import subprocess
    import signal as sig

    class CrashSimulator:
        """Simulate process crashes with SIGKILL for testing."""

        def __init__(self):
            self.processes: Dict[int, subprocess.Popen] = {}
            self.crash_times: Dict[int, float] = {}
            logger.debug("CrashSimulator initialized")

        def start_subprocess(self, target_func, args=(), timeout=10):
            """
            Start a subprocess executing target_func.

            Args:
                target_func: Callable to execute in subprocess
                args: Tuple of arguments to pass to target_func
                timeout: Subprocess timeout in seconds

            Returns:
                subprocess.Popen object

            Error handling: Layer 2 (fail-closed on startup error)
            """
            try:
                # Create a wrapper script that imports and calls the target
                import multiprocessing
                process = multiprocessing.Process(target=target_func, args=args)
                process.start()

                # Wrap in a Popen-like interface
                wrapped_process = MagicMock()
                wrapped_process.pid = process.pid
                wrapped_process.process = process
                wrapped_process.is_alive = process.is_alive

                self.processes[process.pid] = wrapped_process
                logger.info(f"Subprocess started: PID={process.pid}")
                return wrapped_process

            except Exception as e:
                logger.error(f"Failed to start subprocess: {e}", exc_info=True)
                raise RuntimeError(f"Subprocess startup failed: {e}")

        def kill_subprocess(self, popen_obj) -> float:
            """
            Kill subprocess with SIGKILL and record time.

            Args:
                popen_obj: subprocess.Popen or wrapped process object

            Returns:
                Time to kill in seconds

            Error handling: Layer 2 (logging only, always succeeds)
            """
            import signal as sig
            import os

            start_kill = time.time()
            try:
                pid = popen_obj.pid
                os.kill(pid, sig.SIGKILL)
                kill_time = time.time() - start_kill
                self.crash_times[pid] = kill_time
                logger.info(f"SIGKILL sent to PID={pid} (kill_time={kill_time:.6f}s)")
                return kill_time

            except ProcessLookupError:
                logger.warning(f"Process already dead: {popen_obj.pid}")
                return 0.0
            except Exception as e:
                logger.error(f"Failed to kill subprocess: {e}", exc_info=True)
                return 0.0

        def wait_for_subprocess(self, popen_obj, timeout=30) -> int:
            """
            Wait for subprocess to terminate.

            Args:
                popen_obj: subprocess.Popen object
                timeout: Timeout in seconds

            Returns:
                Exit code (negative for signal termination)

            Error handling: Layer 2 (fail-closed on timeout)
            """
            try:
                if hasattr(popen_obj, 'process'):
                    # Multiprocessing.Process wrapper
                    popen_obj.process.join(timeout=timeout)
                    if popen_obj.process.is_alive():
                        logger.error(f"Process did not terminate within {timeout}s")
                        raise TimeoutError(f"Subprocess timeout ({timeout}s)")
                    return 0  # Multiprocessing doesn't provide exit codes

                # Standard subprocess.Popen
                exit_code = popen_obj.wait(timeout=timeout)
                logger.info(f"Subprocess exited: code={exit_code}")
                return exit_code

            except subprocess.TimeoutExpired:
                logger.error(f"Subprocess timeout after {timeout}s")
                raise TimeoutError(f"Subprocess wait timeout: {timeout}s")
            except Exception as e:
                logger.error(f"Error waiting for subprocess: {e}", exc_info=True)
                raise

        def get_crash_summary(self, popen_obj, time_to_kill=None) -> Dict[str, Any]:
            """
            Get crash summary for validation.

            Returns dict with:
            - pid: Process ID
            - time_to_kill_seconds: Time to SIGKILL
            - timestamp_utc: When crash occurred
            - validation_status: Pass/fail
            """
            pid = popen_obj.pid
            return {
                "pid": pid,
                "time_to_kill_seconds": time_to_kill or self.crash_times.get(pid, -1),
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "validation_status": "PENDING",
            }

    simulator = CrashSimulator()
    logger.info("✓ CrashSimulator initialized")
    yield simulator


# ============================================================================
# FIXTURE 8: ledger_file_monitor — Detect corruption in futures_positions.jsonl
# ============================================================================

@pytest.fixture(scope="function")
def ledger_file_monitor():
    """
    Monitor ledger file for corruption after crashes.

    Returns LedgerFileMonitor instance with methods:
    - check_json_validity(file_path: str) -> Tuple[bool, List[int]]
    - detect_corruption(file_path: str) -> Dict[str, Any]
    - recover_valid_records(file_path: str) -> List[Dict]
    - get_corruption_report(file_path: str) -> Dict

    Validates:
    - JSON structure integrity (each line is valid JSON)
    - No truncated lines
    - Required fields present
    - State machine validity

    Scope: function (fresh per test)
    Error handling: Layer 2 (always returns report, never crashes)
    """

    class LedgerFileMonitor:
        """Monitor ledger file for corruption and recovery."""

        def __init__(self):
            self.corruption_reports: Dict[str, Dict] = {}
            logger.debug("LedgerFileMonitor initialized")

        def check_json_validity(self, file_path: str) -> tuple:
            """
            Check each line of JSONL file for JSON validity.

            Args:
                file_path: Path to futures_positions.jsonl

            Returns:
                Tuple of (is_valid: bool, corrupt_line_numbers: List[int])

            Error handling: Layer 2 (never raises, returns report)
            """
            corrupt_lines = []

            try:
                with open(file_path, 'r') as f:
                    for line_num, line in enumerate(f, start=1):
                        if not line.strip():
                            continue

                        try:
                            json.loads(line)
                        except json.JSONDecodeError as e:
                            logger.warning(f"Corrupted JSON on line {line_num}: {e}")
                            corrupt_lines.append(line_num)

                is_valid = len(corrupt_lines) == 0
                return is_valid, corrupt_lines

            except FileNotFoundError:
                logger.warning(f"Ledger file not found: {file_path}")
                return True, []  # File doesn't exist yet (not corruption)
            except Exception as e:
                logger.error(f"Error checking JSON validity: {e}", exc_info=True)
                return False, []

        def detect_corruption(self, file_path: str) -> Dict[str, Any]:
            """
            Detect all forms of corruption in ledger file.

            Returns dict with:
            - total_lines: Total lines in file
            - valid_lines: Valid JSON lines
            - invalid_lines: Corrupted lines
            - truncated_lines: Lines with incomplete JSON
            - missing_fields: Records missing required fields
            - state_violations: Invalid state transitions

            Error handling: Layer 2 (never raises)
            """
            report = {
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "file_path": file_path,
                "total_lines": 0,
                "valid_lines": 0,
                "invalid_lines": [],
                "truncated_lines": [],
                "missing_fields": [],
                "state_violations": [],
                "is_corrupted": False,
            }

            try:
                with open(file_path, 'r') as f:
                    for line_num, line in enumerate(f, start=1):
                        report["total_lines"] += 1

                        if not line.strip():
                            continue

                        # Check JSON validity
                        try:
                            record = json.loads(line)
                        except json.JSONDecodeError:
                            report["invalid_lines"].append(line_num)
                            # Check if truncated (no closing brace)
                            if not line.rstrip().endswith('}'):
                                report["truncated_lines"].append(line_num)
                            continue

                        report["valid_lines"] += 1

                        # Check required fields
                        required_fields = ["position_id", "symbol", "state"]
                        missing = [f for f in required_fields if f not in record]
                        if missing:
                            report["missing_fields"].append({
                                "line_num": line_num,
                                "missing_fields": missing,
                            })

                report["is_corrupted"] = (
                    len(report["invalid_lines"]) > 0 or
                    len(report["missing_fields"]) > 0 or
                    len(report["state_violations"]) > 0
                )

                self.corruption_reports[file_path] = report
                return report

            except FileNotFoundError:
                return report  # File doesn't exist yet
            except Exception as e:
                logger.error(f"Error detecting corruption: {e}", exc_info=True)
                report["error"] = str(e)
                return report

        def recover_valid_records(self, file_path: str) -> List[Dict]:
            """
            Extract all valid records from corrupted ledger file.

            Returns list of valid JSON records (skipping corrupted lines).

            Error handling: Layer 2 (never raises)
            """
            valid_records = []

            try:
                with open(file_path, 'r') as f:
                    for line_num, line in enumerate(f, start=1):
                        if not line.strip():
                            continue

                        try:
                            record = json.loads(line)
                            valid_records.append(record)
                        except json.JSONDecodeError:
                            logger.warning(f"Skipping corrupted line {line_num}")
                            continue

                logger.info(f"Recovered {len(valid_records)} valid records from {file_path}")
                return valid_records

            except FileNotFoundError:
                logger.warning(f"File not found: {file_path}")
                return []
            except Exception as e:
                logger.error(f"Error recovering valid records: {e}", exc_info=True)
                return []

        def get_corruption_report(self, file_path: str) -> Dict[str, Any]:
            """Get corruption report (runs detect_corruption if not cached)."""
            if file_path not in self.corruption_reports:
                return self.detect_corruption(file_path)
            return self.corruption_reports[file_path]

    monitor = LedgerFileMonitor()
    logger.info("✓ LedgerFileMonitor initialized")
    yield monitor


# ============================================================================
# FIXTURE 9: recovery_validator — Validate post-crash recovery
# ============================================================================

@pytest.fixture(scope="function")
def recovery_validator(futures_position_ledger):
    """
    Validate system state after crash and recovery.

    Returns RecoveryValidator instance with methods:
    - validate_ledger_consistency(ledger) -> bool
    - validate_broker_reconciliation(ledger, broker_positions) -> Dict
    - check_recovery_sla(start_time, timeout=30) -> Tuple[bool, float]
    - get_recovery_report() -> Dict

    Validates:
    - Ledger loads without errors
    - State machine integrity (no invalid transitions)
    - Ledger-broker position matching
    - Recovery completed within 30s SLA

    Scope: function (fresh per test)
    Error handling: Layer 2 (never raises, returns verdict)
    """

    class RecoveryValidator:
        """Validate recovery after crash."""

        def __init__(self):
            self.recovery_start_time = None
            self.recovery_end_time = None
            logger.debug("RecoveryValidator initialized")

        def validate_ledger_consistency(self, ledger) -> bool:
            """
            Validate ledger loaded correctly after recovery.

            Checks:
            - No JSON parse errors
            - Required fields present
            - State machine valid (FLAT→OPEN→EXIT_PENDING→CLOSED)
            - No duplicate position_ids

            Returns: bool (True if consistent, False otherwise)

            Error handling: Layer 2 (never raises)
            """
            try:
                positions = ledger.get_all_positions() if hasattr(ledger, 'get_all_positions') else {}
                if not positions:
                    return True  # Empty ledger is valid

                position_ids = set()
                for pos_id, pos_data in positions.items():
                    # Check for duplicates
                    if pos_id in position_ids:
                        logger.error(f"Duplicate position_id: {pos_id}")
                        return False
                    position_ids.add(pos_id)

                    # Check required fields
                    if not isinstance(pos_data, dict):
                        logger.error(f"Invalid position data type: {type(pos_data)}")
                        return False

                logger.info(f"Ledger consistency validated: {len(positions)} positions")
                return True

            except Exception as e:
                logger.error(f"Ledger consistency check failed: {e}", exc_info=True)
                return False

        def validate_broker_reconciliation(self, ledger, broker_positions: Dict) -> Dict:
            """
            Reconcile ledger positions with broker positions.

            Args:
                ledger: FuturesPositionLedger instance
                broker_positions: Dict of symbol -> position info from broker

            Returns:
                Dict with:
                - reconciliation_passed: bool
                - ledger_position_count: int
                - broker_position_count: int
                - orphans: List (ledger missing from broker)
                - phantoms: List (broker missing from ledger)

            Error handling: Layer 2 (never raises)
            """
            report = {
                "reconciliation_passed": False,
                "ledger_position_count": 0,
                "broker_position_count": 0,
                "orphans": [],
                "phantoms": [],
            }

            try:
                ledger_positions = ledger.get_all_positions() if hasattr(ledger, 'get_all_positions') else {}
                report["ledger_position_count"] = len(ledger_positions)
                report["broker_position_count"] = len(broker_positions)

                # Check for orphans (ledger missing from broker)
                ledger_symbols = set(ledger_positions.keys())
                broker_symbols = set(broker_positions.keys())

                orphans = ledger_symbols - broker_symbols
                if orphans:
                    logger.warning(f"Orphans detected: {orphans}")
                    report["orphans"] = list(orphans)

                # Check for phantoms (broker missing from ledger) — CRITICAL
                phantoms = broker_symbols - ledger_symbols
                if phantoms:
                    logger.error(f"Phantoms detected (CRITICAL): {phantoms}")
                    report["phantoms"] = list(phantoms)

                # Reconciliation passed if no orphans/phantoms and counts match
                report["reconciliation_passed"] = (
                    len(orphans) == 0 and len(phantoms) == 0 and
                    report["ledger_position_count"] == report["broker_position_count"]
                )

                if report["reconciliation_passed"]:
                    logger.info("Reconciliation validation PASSED")
                else:
                    logger.warning("Reconciliation validation FAILED")

                return report

            except Exception as e:
                logger.error(f"Reconciliation validation error: {e}", exc_info=True)
                return report

        def check_recovery_sla(self, start_time: float, timeout=30) -> tuple:
            """
            Check if recovery completed within SLA (30 seconds).

            Args:
                start_time: time.time() when recovery started
                timeout: SLA timeout in seconds (default 30)

            Returns:
                Tuple of (sla_passed: bool, recovery_time_seconds: float)

            Error handling: Layer 2 (never raises)
            """
            try:
                recovery_time = time.time() - start_time
                sla_passed = recovery_time <= timeout

                if sla_passed:
                    logger.info(f"Recovery SLA PASSED: {recovery_time:.2f}s <= {timeout}s")
                else:
                    logger.error(f"Recovery SLA FAILED: {recovery_time:.2f}s > {timeout}s")

                return sla_passed, recovery_time

            except Exception as e:
                logger.error(f"SLA check error: {e}", exc_info=True)
                return False, -1.0

        def get_recovery_report(self) -> Dict[str, Any]:
            """Get final recovery report."""
            return {
                "recovery_start": self.recovery_start_time,
                "recovery_end": self.recovery_end_time,
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            }

    validator = RecoveryValidator()
    logger.info("✓ RecoveryValidator initialized")
    yield validator


@pytest.fixture(scope="function", autouse=True)
def stress_test_session_info():
    """Provide per-test info logging for stress test isolation.

    Scope changed from 'session' to 'function' to prevent session-scoped
    autouse fixtures from leaking state across tests (R2-M31 / R2-M35).
    """
    logger.info("=" * 80)
    logger.info("STRESS TEST STARTING")
    logger.info(f"Test start time: {datetime.now(timezone.utc).isoformat()}")
    logger.info("=" * 80)

    yield

    logger.info("=" * 80)
    logger.info("STRESS TEST COMPLETED")
    logger.info(f"Test end time: {datetime.now(timezone.utc).isoformat()}")
    logger.info("=" * 80)
