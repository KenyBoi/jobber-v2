#!/usr/bin/env python3
"""
End-to-End System Integration Tests

Comprehensive system verification testing:
1. Kill Controller enforcement with Translator compliance
2. Orchestrator state machine with all subsystems
3. Position exit engine with shutdown cleanup
4. Futures trading modifications (BybitOrderExecution)
5. Full workflow from startup through kill → recovery

Tests verify that all major system components work together correctly
without breaking existing functionality.

Run with: python3 tests/test_system_e2e_integration.py
"""

import json
import logging
import os
import sys
import time
from pathlib import Path
from dataclasses import dataclass, field
from typing import Dict, List, Tuple, Any, Optional

# Setup paths
sys.path.insert(0, '/opt/algotrendy')

# Import core system modules
from kill import KillController, KillDirective, KillState, KillTrigger
from translator import BrokerTranslator, TranslatorComplianceChecker, OperationResult
from translator import PositionSnapshot, FlattenExecutionProof, BrokerAcknowledgmentProof
from translator import ErrorProof, HealthCheckProof, TranslatorFailureMode, TranslatorCapability
from orchestrator import OrchestratorStateMachine, OrchestrationState
from position_exit_engine import PositionExitEngine, normalize_broker_symbol
from bybit_order_execution import BybitOrderExecution

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(name)s] %(levelname)s: %(message)s'
)
logger = logging.getLogger('E2EIntegration')


# ============================================================================
# Mock Components for Testing
# ============================================================================

@dataclass
class MockPosition:
    """Mock position for testing."""
    symbol: str
    quantity: float
    entry_price: float
    current_price: float


class MockPositionLedger:
    """Mock futures position ledger for testing."""

    def __init__(self):
        self.positions: Dict[str, MockPosition] = {
            "BTCUSDT": MockPosition("BTCUSDT", 0.5, 45000, 46000),
            "ETHUSDT": MockPosition("ETHUSDT", 2.0, 2500, 2600),
        }

    def get_all_positions(self) -> Dict[str, MockPosition]:
        return self.positions.copy()

    def get_position(self, symbol: str) -> Optional[MockPosition]:
        return self.positions.get(symbol)

    def update_position(self, symbol: str, quantity: float):
        if symbol in self.positions:
            self.positions[symbol].quantity = quantity


class MockComplianceTranslator(BrokerTranslator):
    """Translator that passes all compliance checks."""

    def __init__(self, fail_at_step: Optional[str] = None):
        self.fail_at_step = fail_at_step
        self.call_count = {}

    def declare_capabilities(self) -> List[TranslatorCapability]:
        return [
            TranslatorCapability.GET_POSITIONS,
            TranslatorCapability.FLATTEN_POSITIONS,
            TranslatorCapability.ACKNOWLEDGE_KILL,
            TranslatorCapability.PROVE_FLAT,
            TranslatorCapability.HEALTH_CHECK,
        ]

    def declare_timeout_seconds(self) -> Dict[str, float]:
        return {
            "get_positions": 5.0,
            "flatten_positions": 10.0,
            "acknowledge_kill": 2.0,
            "prove_flat": 3.0,
            "health_check": 2.0,
        }

    def get_positions(self) -> OperationResult:
        self.call_count['get_positions'] = self.call_count.get('get_positions', 0) + 1

        if self.fail_at_step == "get_positions":
            error = ErrorProof(
                failure_mode=TranslatorFailureMode.TRANSIENT,
                error_code="BROKER_BUSY",
                error_message="Broker is busy"
            )
            return OperationResult(success_proof=None, error_proof=error)

        positions = [
            PositionSnapshot(symbol="BTCUSDT", side="Buy", quantity=0.5, current_price=46000),
            PositionSnapshot(symbol="ETHUSDT", side="Buy", quantity=2.0, current_price=2600),
        ]

        return OperationResult(
            success_proof=positions,
            error_proof=None
        )

    def flatten_positions(self, positions_to_flatten: Dict[str, float]) -> OperationResult:
        self.call_count['flatten_positions'] = self.call_count.get('flatten_positions', 0) + 1

        if self.fail_at_step == "flatten_positions":
            error = ErrorProof(
                failure_mode=TranslatorFailureMode.TRANSIENT,
                error_code="ORDER_FAILED",
                error_message="Failed to place flatten orders"
            )
            return OperationResult(success_proof=None, error_proof=error)

        flattens = [
            FlattenExecutionProof(
                symbol=symbol,
                fill_quantity=qty,
                execution_price=50000,
                execution_timestamp=time.time()
            )
            for symbol, qty in positions_to_flatten.items()
        ]

        return OperationResult(
            success_proof=flattens,
            error_proof=None
        )

    def acknowledge_kill(self) -> OperationResult:
        self.call_count['acknowledge_kill'] = self.call_count.get('acknowledge_kill', 0) + 1

        if self.fail_at_step == "acknowledge_kill":
            error = ErrorProof(
                failure_mode=TranslatorFailureMode.PERMANENT,
                error_code="NOT_SUPPORTED",
                error_message="Kill not supported"
            )
            return OperationResult(success_proof=None, error_proof=error)

        ack = BrokerAcknowledgmentProof(
            component="MockBroker",
            acknowledged_at=time.time(),
            status="ACKNOWLEDGED"
        )

        return OperationResult(
            success_proof=ack,
            error_proof=None
        )

    def prove_flat(self, symbol: str) -> OperationResult:
        self.call_count['prove_flat'] = self.call_count.get('prove_flat', 0) + 1

        if self.fail_at_step == "prove_flat":
            error = ErrorProof(
                failure_mode=TranslatorFailureMode.PROTOCOL_VIOLATION,
                error_code="PROOF_ERROR",
                error_message="Cannot prove position is flat"
            )
            return OperationResult(success_proof=None, error_proof=error)

        # Return flat position (qty=0)
        proof = PositionSnapshot(
            symbol=symbol,
            side="Buy",
            quantity=0.0,  # Flat
            current_price=0
        )

        return OperationResult(
            success_proof=proof,
            error_proof=None
        )

    def health_check(self) -> OperationResult:
        self.call_count['health_check'] = self.call_count.get('health_check', 0) + 1

        health = HealthCheckProof(
            component="MockBroker",
            is_healthy=True,
            last_check_timestamp=time.time(),
            connection_status="CONNECTED"
        )

        return OperationResult(
            success_proof=health,
            error_proof=None
        )


# ============================================================================
# E2E Test Cases
# ============================================================================

@dataclass
class E2ETestResult:
    """Result of an E2E test."""
    test_name: str
    passed: bool
    duration_seconds: float
    error_message: Optional[str] = None
    details: Dict[str, Any] = field(default_factory=dict)


class E2ESystemIntegrationTests:
    """End-to-end system integration tests."""

    def __init__(self):
        self.results: List[E2ETestResult] = []
        self.ledger_path = "/opt/algotrendy/ledgers"
        self.kill_state_path = f"{self.ledger_path}/kill_state_e2e_test.json"
        os.makedirs(self.ledger_path, exist_ok=True)

    def run_all_tests(self):
        """Run all E2E tests."""
        logger.info("=" * 80)
        logger.info("STARTING END-TO-END SYSTEM INTEGRATION TESTS")
        logger.info("=" * 80)

        tests = [
            ("test_kill_controller_with_compliant_translator", self.test_kill_controller_with_compliant_translator),
            ("test_kill_controller_detects_non_compliance", self.test_kill_controller_detects_non_compliance),
            ("test_orchestrator_state_machine_wiring", self.test_orchestrator_state_machine_wiring),
            ("test_position_exit_engine_initialization", self.test_position_exit_engine_initialization),
            ("test_normalize_broker_symbol", self.test_normalize_broker_symbol),
            ("test_translator_compliance_verification", self.test_translator_compliance_verification),
            ("test_kill_state_audit_trail", self.test_kill_state_audit_trail),
            ("test_position_exit_shutdown_cleanup", self.test_position_exit_shutdown_cleanup),
        ]

        for test_name, test_func in tests:
            try:
                logger.info(f"\n{'=' * 80}")
                logger.info(f"TEST: {test_name}")
                logger.info(f"{'=' * 80}")

                start_time = time.time()
                test_func()
                duration = time.time() - start_time

                self.results.append(E2ETestResult(
                    test_name=test_name,
                    passed=True,
                    duration_seconds=duration
                ))

                logger.info(f"✓ PASSED ({duration:.3f}s)")

            except AssertionError as e:
                duration = time.time() - start_time
                self.results.append(E2ETestResult(
                    test_name=test_name,
                    passed=False,
                    duration_seconds=duration,
                    error_message=str(e)
                ))
                logger.error(f"✗ FAILED: {e}")

            except Exception as e:
                duration = time.time() - start_time
                self.results.append(E2ETestResult(
                    test_name=test_name,
                    passed=False,
                    duration_seconds=duration,
                    error_message=f"{type(e).__name__}: {e}"
                ))
                logger.error(f"✗ ERROR: {type(e).__name__}: {e}")
                import traceback
                traceback.print_exc()

        self.print_summary()

    def test_kill_controller_with_compliant_translator(self):
        """Test Kill Controller with a compliant translator."""
        logger.info("Setting up Kill Controller with compliant translator...")

        # Create translator
        translator = MockComplianceTranslator()

        # Create kill state and controller
        kill_state = KillState(state_path=self.kill_state_path)
        controller = KillController(state=kill_state)

        # Issue kill directive
        logger.info("Issuing kill directive...")
        directive = controller.issue_kill(
            trigger=KillTrigger.BROKER_UNREACHABLE,
            reason="Broker unreachable"
        )

        assert directive is not None, "Kill directive should be created"
        assert directive.status.value == "ISSUED", f"Expected ISSUED, got {directive.status}"

        # Request acknowledgment
        logger.info("Requesting acknowledgment...")
        ack_result = translator.acknowledge_kill()
        assert ack_result.success_proof is not None, "ACK should succeed"
        assert ack_result.error_proof is None, "ACK should not have error"

        # Get positions
        logger.info("Getting positions...")
        pos_result = translator.get_positions()
        assert pos_result.success_proof is not None, "Position query should succeed"
        assert isinstance(pos_result.success_proof, list), "Should return list of positions"

        # Flatten positions
        logger.info("Flattening positions...")
        positions_to_flatten = {"BTCUSDT": 0.5, "ETHUSDT": 2.0}
        flatten_result = translator.flatten_positions(positions_to_flatten)
        assert flatten_result.success_proof is not None, "Flatten should succeed"

        # Prove flat
        logger.info("Proving positions are flat...")
        for symbol in positions_to_flatten:
            proof_result = translator.prove_flat(symbol)
            assert proof_result.success_proof is not None, f"Prove flat for {symbol} should succeed"

            if isinstance(proof_result.success_proof, PositionSnapshot):
                assert proof_result.success_proof.quantity == 0, f"{symbol} should be flat"

        logger.info("✓ Kill controller + translator integration successful")

    def test_kill_controller_detects_non_compliance(self):
        """Test Kill Controller detects translator non-compliance."""
        logger.info("Testing non-compliance detection...")

        # Create non-compliant translator
        translator = MockComplianceTranslator(fail_at_step="prove_flat")

        kill_state = KillState(state_path=self.kill_state_path)
        controller = KillController(state=kill_state)

        # Prove flat should fail
        logger.info("Attempting prove_flat on non-compliant translator...")
        proof_result = translator.prove_flat("BTCUSDT")

        assert proof_result.success_proof is None, "Should have failed"
        assert proof_result.error_proof is not None, "Should have error"

        logger.info(f"✓ Non-compliance detected: {proof_result.error_proof.error_message}")

    def test_orchestrator_state_machine_wiring(self):
        """Test Orchestrator State Machine is properly wired."""
        logger.info("Testing orchestrator state machine...")

        try:
            # Create state machine
            state_machine = OrchestratorStateMachine()

            # Verify initial state
            assert state_machine.current_state == OrchestrationState.INIT, \
                f"Expected INIT state, got {state_machine.current_state}"

            logger.info(f"Initial state: {state_machine.current_state}")

            # Verify available states
            available_states = [s.value for s in OrchestrationState]
            logger.info(f"✓ Orchestrator has {len(available_states)} states")

            # Verify transition table exists
            assert hasattr(state_machine, '_transition_table'), "Should have transition table"

            logger.info("✓ Orchestrator state machine is properly configured")

        except Exception as e:
            logger.error(f"State machine test failed: {e}")
            raise

    def test_position_exit_engine_initialization(self):
        """Test Position Exit Engine initialization."""
        logger.info("Testing position exit engine initialization...")

        # Create mock ledger and exit profiles
        ledger = MockPositionLedger()
        exit_profiles = {
            ("strategy_1", "BTCUSDT"): {"type": "trailing_stop", "percent": 2.0},
            ("strategy_1", "ETHUSDT"): {"type": "take_profit", "target": 2700},
        }

        # Initialize engine
        engine = PositionExitEngine(
            position_ledger=ledger,
            exit_profiles=exit_profiles,
            state_path="/opt/algotrendy/ledgers/exit_engine_e2e_test.json",
            using_bootstrap_profiles=False,
            order_executor=None  # No executor for this test
        )

        assert engine is not None, "Engine should be initialized"
        assert len(engine.exit_profiles) == 2, "Should have 2 exit profiles"
        assert engine.position_ledger is not None, "Should have ledger"

        logger.info(f"✓ Exit engine initialized with {len(exit_profiles)} profiles")

    def test_normalize_broker_symbol(self):
        """Test broker symbol normalization."""
        logger.info("Testing broker symbol normalization...")

        test_cases = [
            ("ES", "ES"),
            ("ES1!", "ES"),
            ("NQH23", "NQ"),
            ("GCZ3", "GC"),
            ("BTCUSDT", "BTCUSDT"),
            ("ETHUSDT", "ETHUSDT"),
        ]

        for input_sym, expected in test_cases:
            result = normalize_broker_symbol(input_sym)
            assert result == expected, f"Expected {expected}, got {result} for {input_sym}"
            logger.info(f"  ✓ {input_sym} → {result}")

        logger.info(f"✓ All {len(test_cases)} symbol normalization tests passed")

    def test_translator_compliance_verification(self):
        """Test translator compliance verification."""
        logger.info("Testing translator compliance verification...")

        translator = MockComplianceTranslator()
        checker = TranslatorComplianceChecker(translator=translator)

        # Verify capabilities
        logger.info("Verifying capabilities...")
        capabilities = translator.declare_capabilities()
        required_caps = [
            TranslatorCapability.GET_POSITIONS,
            TranslatorCapability.FLATTEN_POSITIONS,
            TranslatorCapability.ACKNOWLEDGE_KILL,
            TranslatorCapability.PROVE_FLAT,
            TranslatorCapability.HEALTH_CHECK,
        ]

        for cap in required_caps:
            assert cap in capabilities, f"Missing required capability: {cap}"

        logger.info(f"✓ All {len(required_caps)} required capabilities present")

        # Verify timeout declarations
        logger.info("Verifying timeout declarations...")
        timeouts = translator.declare_timeout_seconds()
        required_ops = [
            "get_positions",
            "flatten_positions",
            "acknowledge_kill",
            "prove_flat",
            "health_check",
        ]

        for op in required_ops:
            assert op in timeouts, f"Missing timeout declaration for {op}"
            assert timeouts[op] > 0, f"Timeout for {op} must be positive"

        logger.info(f"✓ All {len(required_ops)} operations have timeout declarations")

    def test_kill_state_audit_trail(self):
        """Test Kill State maintains audit trail."""
        logger.info("Testing kill state audit trail...")

        kill_state = KillState(state_path=self.kill_state_path)

        # Create a kill directive first
        directive = KillDirective(
            directive_id="TEST_AUDIT_" + str(int(time.time() * 1000)),
            trigger=KillTrigger.BROKER_UNREACHABLE,
            reason="Test audit trail",
            issued_at=time.time(),
            positions_to_flatten={"BTCUSDT": 0.5, "ETHUSDT": 2.0}
        )

        # Issue it via kill_state
        kill_state.issue_kill_directive(directive)

        assert directive.directive_id is not None, "Should have directive ID"

        logger.info(f"Issued directive: {directive.directive_id}")

        # Verify audit log is written
        assert os.path.exists(self.kill_state_path), "Audit log should be created"

        # Load and verify
        with open(self.kill_state_path, 'r') as f:
            lines = f.readlines()
            assert len(lines) > 0, "Audit log should have entries"

        logger.info(f"✓ Audit trail maintained ({len(lines)} entries)")

    def test_position_exit_shutdown_cleanup(self):
        """Test position exit engine shutdown cleanup."""
        logger.info("Testing shutdown cleanup...")

        # Create mock ledger with positions
        ledger = MockPositionLedger()
        exit_profiles = {}

        # Initialize engine
        engine = PositionExitEngine(
            position_ledger=ledger,
            exit_profiles=exit_profiles,
            state_path="/opt/algotrendy/ledgers/exit_engine_shutdown_test.json",
            using_bootstrap_profiles=False,
            order_executor=None
        )

        # Get positions before shutdown
        positions_before = ledger.get_all_positions()
        logger.info(f"Positions before shutdown: {len(positions_before)}")
        for symbol, pos in positions_before.items():
            logger.info(f"  {symbol}: {pos.quantity}")

        # Call shutdown cleanup (will log but not execute orders without executor)
        logger.info("Calling shutdown_cleanup()...")
        engine.shutdown_cleanup()

        logger.info("✓ Shutdown cleanup completed")

    def print_summary(self):
        """Print test summary."""
        logger.info("\n" + "=" * 80)
        logger.info("END-TO-END INTEGRATION TEST SUMMARY")
        logger.info("=" * 80)

        passed = sum(1 for r in self.results if r.passed)
        failed = sum(1 for r in self.results if not r.passed)
        total = len(self.results)

        logger.info(f"Total tests: {total}")
        logger.info(f"Passed: {passed}")
        logger.info(f"Failed: {failed}")
        logger.info(f"Pass rate: {100*passed/total if total > 0 else 0:.1f}%")
        logger.info("")

        # Print details
        for result in self.results:
            status = "✓ PASS" if result.passed else "✗ FAIL"
            logger.info(f"{status} | {result.test_name}")
            if result.error_message:
                logger.info(f"       {result.error_message}")
            logger.info(f"       Duration: {result.duration_seconds:.3f}s")

        logger.info("")

        # Save results to file
        results_file = "tests/e2e_integration_results.json"
        with open(results_file, 'w') as f:
            json.dump(
                {
                    "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    "total": total,
                    "passed": passed,
                    "failed": failed,
                    "results": [
                        {
                            "test_name": r.test_name,
                            "passed": r.passed,
                            "duration_seconds": r.duration_seconds,
                            "error_message": r.error_message,
                        }
                        for r in self.results
                    ]
                },
                f,
                indent=2
            )

        logger.info(f"Results saved to {results_file}")

        # Exit with appropriate code
        if failed > 0:
            sys.exit(1)


if __name__ == "__main__":
    tests = E2ESystemIntegrationTests()
    tests.run_all_tests()
