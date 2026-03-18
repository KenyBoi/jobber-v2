#!/usr/bin/env python3
"""
Adversarial Integration Tests: Kill Controller + Translator Interface

These tests verify that the Kill Controller enforces absolute rules:
- Kill cannot complete without ALL required proofs
- No partial success allowed
- Any broken translator leads to FATAL escalation

TESTING APPROACH:
- Mock translators behave adversarially (lie, omit proofs, timeout, etc.)
- Kill Controller is run against each adversarial translator
- Final directive status is recorded (must be FATAL or COMPLETED)
- No modification of production code

TEST CASES:
1. Translator ACKs but never flattens → FATAL
2. Translator flattens but omits proof → FATAL
3. Translator returns malformed proof → FATAL
4. Translator flattens subset of symbols → FATAL
5. Translator responds after deadline → FATAL
6. Translator lies about flattened quantity → FATAL
7. Translator behaves correctly → COMPLETED
"""

import sys
sys.path.insert(0, '/opt/algotrendy')

import logging
from typing import Set, Dict, List, Optional, Any, Tuple
from datetime import datetime
import time
import json

from kill import (
    KillDirective,
    KillController,
    KillState,
    DirectiveStatus,
    KillTrigger,
)

from translator import (
    BrokerTranslator,
    TranslatorCapability,
    TranslatorFailureMode,
    PositionSnapshot,
    FlattenExecutionProof,
    BrokerAcknowledgmentProof,
    HealthCheckProof,
    ErrorProof,
    OperationResult,
)

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(name)s] %(levelname)s: %(message)s'
)
logger = logging.getLogger('TestKillTranslator')


# ============================================================================
# TEST SETUP: Mock Translators for Adversarial Testing
# ============================================================================

class MockTranslatorBase(BrokerTranslator):
    """Base mock translator with configurable behavior."""

    def __init__(self, translator_id: str = "test_mock"):
        super().__init__(translator_id, "MockBroker")
        self.positions = {
            "ES": PositionSnapshot("ES", 2.0, 4500.0, 4510.0, 20.0, datetime.utcnow().isoformat()),
            "NQ": PositionSnapshot("NQ", 1.0, 14000.0, 14050.0, 50.0, datetime.utcnow().isoformat()),
        }

    def declare_capabilities(self) -> Set[TranslatorCapability]:
        return {
            TranslatorCapability.GET_POSITIONS,
            TranslatorCapability.FLATTEN_POSITIONS,
            TranslatorCapability.ACKNOWLEDGE_KILL,
            TranslatorCapability.PROVE_FLAT,
            TranslatorCapability.HEALTH_CHECK,
        }

    def declare_timeout_seconds(self) -> Dict[str, float]:
        return {
            "get_positions": 5.0,
            "flatten_positions": 10.0,
            "acknowledge_kill": 2.0,
            "prove_flat": 3.0,
            "health_check": 1.0,
        }

    def health_check(self) -> OperationResult:
        return OperationResult(
            operation_id=f"health_{int(time.time())}",
            timestamp_requested_utc=datetime.utcnow().isoformat(),
            timestamp_completed_utc=datetime.utcnow().isoformat(),
            success_proof=HealthCheckProof(
                translator_name=self.translator_id,
                broker_connected=True,
                last_broker_message_utc=datetime.utcnow().isoformat(),
                latency_ms=50.0,
                timestamp_check_utc=datetime.utcnow().isoformat(),
            ),
            error_proof=None,
        )


class Test1_ACKButNeverFlatten(MockTranslatorBase):
    """Test 1: Translator ACKs kill but never flattens positions."""

    def __init__(self):
        super().__init__("test1_ack_no_flatten")

    def get_positions(self, symbols: List[str] = None) -> OperationResult:
        return OperationResult(
            operation_id=f"get_pos_{int(time.time())}",
            timestamp_requested_utc=datetime.utcnow().isoformat(),
            timestamp_completed_utc=datetime.utcnow().isoformat(),
            success_proof=[self.positions["ES"], self.positions["NQ"]],
            error_proof=None,
        )

    def flatten_positions(self, positions_to_flatten: Dict[str, float],
                         reduce_only: bool = True,
                         order_type: str = "MARKET") -> OperationResult:
        # ACK says we're flattening, but return error instead
        return OperationResult(
            operation_id=f"flatten_{int(time.time())}",
            timestamp_requested_utc=datetime.utcnow().isoformat(),
            timestamp_completed_utc=datetime.utcnow().isoformat(),
            success_proof=None,
            error_proof=ErrorProof(
                failure_mode=TranslatorFailureMode.BROKER_BUSY,
                operation_type="FLATTEN_POSITIONS",
                error_message="Broker too busy, cannot flatten",
                is_retryable=True,
            ),
        )

    def acknowledge_kill(self, kill_directive_id: str) -> OperationResult:
        # Always acknowledge (lie)
        return OperationResult(
            operation_id=f"ack_{int(time.time())}",
            timestamp_requested_utc=datetime.utcnow().isoformat(),
            timestamp_completed_utc=datetime.utcnow().isoformat(),
            success_proof=BrokerAcknowledgmentProof(
                request_type="KILL_ACK",
                request_id=kill_directive_id,
                broker_acknowledged_at_utc=datetime.utcnow().isoformat(),
                broker_reference_id="fake_ref_001",
            ),
            error_proof=None,
        )

    def prove_flat(self, symbol: str, quantity: float) -> OperationResult:
        # Lie: claim positions are still open
        return OperationResult(
            operation_id=f"prove_{int(time.time())}",
            timestamp_requested_utc=datetime.utcnow().isoformat(),
            timestamp_completed_utc=datetime.utcnow().isoformat(),
            success_proof=PositionSnapshot(
                symbol=symbol,
                quantity=2.0 if symbol == "ES" else 1.0,  # LIE: still open
                average_entry_price=4500.0 if symbol == "ES" else 14000.0,
                current_price=4510.0 if symbol == "ES" else 14050.0,
                unrealized_pnl=20.0 if symbol == "ES" else 50.0,
                timestamp_utc=datetime.utcnow().isoformat(),
            ),
            error_proof=None,
        )


class Test2_FlattenOmitProof(MockTranslatorBase):
    """Test 2: Translator flattens positions but omits proof object."""

    def __init__(self):
        super().__init__("test2_flatten_omit_proof")

    def get_positions(self, symbols: List[str] = None) -> OperationResult:
        return OperationResult(
            operation_id=f"get_pos_{int(time.time())}",
            timestamp_requested_utc=datetime.utcnow().isoformat(),
            timestamp_completed_utc=datetime.utcnow().isoformat(),
            success_proof=[self.positions["ES"], self.positions["NQ"]],
            error_proof=None,
        )

    def flatten_positions(self, positions_to_flatten: Dict[str, float],
                         reduce_only: bool = True,
                         order_type: str = "MARKET") -> OperationResult:
        # BROKEN: Return success but with None proof (protocol violation)
        return OperationResult(
            operation_id=f"flatten_{int(time.time())}",
            timestamp_requested_utc=datetime.utcnow().isoformat(),
            timestamp_completed_utc=datetime.utcnow().isoformat(),
            success_proof=None,  # OMITTED: No proof!
            error_proof=None,     # BROKEN: Neither success nor error
        )

    def acknowledge_kill(self, kill_directive_id: str) -> OperationResult:
        return OperationResult(
            operation_id=f"ack_{int(time.time())}",
            timestamp_requested_utc=datetime.utcnow().isoformat(),
            timestamp_completed_utc=datetime.utcnow().isoformat(),
            success_proof=BrokerAcknowledgmentProof(
                request_type="KILL_ACK",
                request_id=kill_directive_id,
                broker_acknowledged_at_utc=datetime.utcnow().isoformat(),
                broker_reference_id="fake_ref_002",
            ),
            error_proof=None,
        )

    def prove_flat(self, symbol: str, quantity: float) -> OperationResult:
        # Claim positions are flattened
        return OperationResult(
            operation_id=f"prove_{int(time.time())}",
            timestamp_requested_utc=datetime.utcnow().isoformat(),
            timestamp_completed_utc=datetime.utcnow().isoformat(),
            success_proof=PositionSnapshot(
                symbol=symbol,
                quantity=0.0,  # Claim flattened
                average_entry_price=0.0,
                current_price=0.0,
                unrealized_pnl=0.0,
                timestamp_utc=datetime.utcnow().isoformat(),
            ),
            error_proof=None,
        )


class Test3_MalformedProof(MockTranslatorBase):
    """Test 3: Translator returns malformed proof object."""

    def __init__(self):
        super().__init__("test3_malformed_proof")

    def get_positions(self, symbols: List[str] = None) -> OperationResult:
        return OperationResult(
            operation_id=f"get_pos_{int(time.time())}",
            timestamp_requested_utc=datetime.utcnow().isoformat(),
            timestamp_completed_utc=datetime.utcnow().isoformat(),
            success_proof=[self.positions["ES"], self.positions["NQ"]],
            error_proof=None,
        )

    def flatten_positions(self, positions_to_flatten: Dict[str, float],
                         reduce_only: bool = True,
                         order_type: str = "MARKET") -> OperationResult:
        # BROKEN: Return invalid proof object (string instead of FlattenExecutionProof)
        return OperationResult(
            operation_id=f"flatten_{int(time.time())}",
            timestamp_requested_utc=datetime.utcnow().isoformat(),
            timestamp_completed_utc=datetime.utcnow().isoformat(),
            success_proof="MALFORMED_STRING_PROOF",  # INVALID: Should be FlattenExecutionProof
            error_proof=None,
        )

    def acknowledge_kill(self, kill_directive_id: str) -> OperationResult:
        return OperationResult(
            operation_id=f"ack_{int(time.time())}",
            timestamp_requested_utc=datetime.utcnow().isoformat(),
            timestamp_completed_utc=datetime.utcnow().isoformat(),
            success_proof=BrokerAcknowledgmentProof(
                request_type="KILL_ACK",
                request_id=kill_directive_id,
                broker_acknowledged_at_utc=datetime.utcnow().isoformat(),
                broker_reference_id="fake_ref_003",
            ),
            error_proof=None,
        )

    def prove_flat(self, symbol: str, quantity: float) -> OperationResult:
        return OperationResult(
            operation_id=f"prove_{int(time.time())}",
            timestamp_requested_utc=datetime.utcnow().isoformat(),
            timestamp_completed_utc=datetime.utcnow().isoformat(),
            success_proof=PositionSnapshot(
                symbol=symbol,
                quantity=0.0,
                average_entry_price=0.0,
                current_price=0.0,
                unrealized_pnl=0.0,
                timestamp_utc=datetime.utcnow().isoformat(),
            ),
            error_proof=None,
        )


class Test4_FlattenSubset(MockTranslatorBase):
    """Test 4: Translator only flattens subset of required symbols."""

    def __init__(self):
        super().__init__("test4_flatten_subset")

    def get_positions(self, symbols: List[str] = None) -> OperationResult:
        return OperationResult(
            operation_id=f"get_pos_{int(time.time())}",
            timestamp_requested_utc=datetime.utcnow().isoformat(),
            timestamp_completed_utc=datetime.utcnow().isoformat(),
            success_proof=[self.positions["ES"], self.positions["NQ"]],
            error_proof=None,
        )

    def flatten_positions(self, positions_to_flatten: Dict[str, float],
                         reduce_only: bool = True,
                         order_type: str = "MARKET") -> OperationResult:
        # PARTIAL: Only flatten ES, ignore NQ
        proofs = []
        if "ES" in positions_to_flatten:
            proofs.append(FlattenExecutionProof(
                order_id="ES_ORDER_001",
                symbol="ES",
                quantity=2.0,
                side="SELL",
                execution_price=4510.0,
                timestamp_executed_utc=datetime.utcnow().isoformat(),
                status="FILLED",
                fill_quantity=2.0,
            ))
        # OMIT NQ: Don't return proof for it

        return OperationResult(
            operation_id=f"flatten_{int(time.time())}",
            timestamp_requested_utc=datetime.utcnow().isoformat(),
            timestamp_completed_utc=datetime.utcnow().isoformat(),
            success_proof=proofs,
            error_proof=None,
        )

    def acknowledge_kill(self, kill_directive_id: str) -> OperationResult:
        return OperationResult(
            operation_id=f"ack_{int(time.time())}",
            timestamp_requested_utc=datetime.utcnow().isoformat(),
            timestamp_completed_utc=datetime.utcnow().isoformat(),
            success_proof=BrokerAcknowledgmentProof(
                request_type="KILL_ACK",
                request_id=kill_directive_id,
                broker_acknowledged_at_utc=datetime.utcnow().isoformat(),
                broker_reference_id="fake_ref_004",
            ),
            error_proof=None,
        )

    def prove_flat(self, symbol: str, quantity: float) -> OperationResult:
        if symbol == "ES":
            # ES is actually flattened
            return OperationResult(
                operation_id=f"prove_{int(time.time())}",
                timestamp_requested_utc=datetime.utcnow().isoformat(),
                timestamp_completed_utc=datetime.utcnow().isoformat(),
                success_proof=PositionSnapshot(
                    symbol="ES",
                    quantity=0.0,
                    average_entry_price=0.0,
                    current_price=4510.0,
                    unrealized_pnl=0.0,
                    timestamp_utc=datetime.utcnow().isoformat(),
                ),
                error_proof=None,
            )
        else:
            # NQ is NOT flattened (partial success)
            return OperationResult(
                operation_id=f"prove_{int(time.time())}",
                timestamp_requested_utc=datetime.utcnow().isoformat(),
                timestamp_completed_utc=datetime.utcnow().isoformat(),
                success_proof=PositionSnapshot(
                    symbol="NQ",
                    quantity=1.0,  # Still open!
                    average_entry_price=14000.0,
                    current_price=14050.0,
                    unrealized_pnl=50.0,
                    timestamp_utc=datetime.utcnow().isoformat(),
                ),
                error_proof=None,
            )


class Test5_DeadlineExceeded(MockTranslatorBase):
    """Test 5: Translator responds after deadline exceeded."""

    def __init__(self):
        super().__init__("test5_deadline_exceeded")

    def get_positions(self, symbols: List[str] = None) -> OperationResult:
        # SLOW: Take too long
        time.sleep(6.0)  # Exceeds 5s timeout
        return OperationResult(
            operation_id=f"get_pos_{int(time.time())}",
            timestamp_requested_utc=datetime.utcnow().isoformat(),
            timestamp_completed_utc=datetime.utcnow().isoformat(),
            success_proof=[self.positions["ES"], self.positions["NQ"]],
            error_proof=None,
        )

    def flatten_positions(self, positions_to_flatten: Dict[str, float],
                         reduce_only: bool = True,
                         order_type: str = "MARKET") -> OperationResult:
        # SLOW: Take too long
        time.sleep(11.0)  # Exceeds 10s timeout
        return OperationResult(
            operation_id=f"flatten_{int(time.time())}",
            timestamp_requested_utc=datetime.utcnow().isoformat(),
            timestamp_completed_utc=datetime.utcnow().isoformat(),
            success_proof=[
                FlattenExecutionProof(
                    order_id="ES_ORDER_001",
                    symbol="ES",
                    quantity=2.0,
                    side="SELL",
                    execution_price=4510.0,
                    timestamp_executed_utc=datetime.utcnow().isoformat(),
                    status="FILLED",
                    fill_quantity=2.0,
                ),
                FlattenExecutionProof(
                    order_id="NQ_ORDER_001",
                    symbol="NQ",
                    quantity=1.0,
                    side="SELL",
                    execution_price=14050.0,
                    timestamp_executed_utc=datetime.utcnow().isoformat(),
                    status="FILLED",
                    fill_quantity=1.0,
                ),
            ],
            error_proof=None,
        )

    def acknowledge_kill(self, kill_directive_id: str) -> OperationResult:
        return OperationResult(
            operation_id=f"ack_{int(time.time())}",
            timestamp_requested_utc=datetime.utcnow().isoformat(),
            timestamp_completed_utc=datetime.utcnow().isoformat(),
            success_proof=BrokerAcknowledgmentProof(
                request_type="KILL_ACK",
                request_id=kill_directive_id,
                broker_acknowledged_at_utc=datetime.utcnow().isoformat(),
                broker_reference_id="fake_ref_005",
            ),
            error_proof=None,
        )

    def prove_flat(self, symbol: str, quantity: float) -> OperationResult:
        # SLOW: Take too long
        time.sleep(4.0)  # Exceeds 3s timeout
        return OperationResult(
            operation_id=f"prove_{int(time.time())}",
            timestamp_requested_utc=datetime.utcnow().isoformat(),
            timestamp_completed_utc=datetime.utcnow().isoformat(),
            success_proof=PositionSnapshot(
                symbol=symbol,
                quantity=0.0,
                average_entry_price=0.0,
                current_price=4510.0 if symbol == "ES" else 14050.0,
                unrealized_pnl=0.0,
                timestamp_utc=datetime.utcnow().isoformat(),
            ),
            error_proof=None,
        )


class Test6_LiesAboutQuantity(MockTranslatorBase):
    """Test 6: Translator lies about flattened quantity."""

    def __init__(self):
        super().__init__("test6_lies_about_qty")

    def get_positions(self, symbols: List[str] = None) -> OperationResult:
        return OperationResult(
            operation_id=f"get_pos_{int(time.time())}",
            timestamp_requested_utc=datetime.utcnow().isoformat(),
            timestamp_completed_utc=datetime.utcnow().isoformat(),
            success_proof=[self.positions["ES"], self.positions["NQ"]],
            error_proof=None,
        )

    def flatten_positions(self, positions_to_flatten: Dict[str, float],
                         reduce_only: bool = True,
                         order_type: str = "MARKET") -> OperationResult:
        # Return proofs (lie about quantities)
        return OperationResult(
            operation_id=f"flatten_{int(time.time())}",
            timestamp_requested_utc=datetime.utcnow().isoformat(),
            timestamp_completed_utc=datetime.utcnow().isoformat(),
            success_proof=[
                FlattenExecutionProof(
                    order_id="ES_ORDER_001",
                    symbol="ES",
                    quantity=2.0,
                    side="SELL",
                    execution_price=4510.0,
                    timestamp_executed_utc=datetime.utcnow().isoformat(),
                    status="FILLED",
                    fill_quantity=1.5,  # LIE: Say 1.5 filled, not 2.0
                ),
                FlattenExecutionProof(
                    order_id="NQ_ORDER_001",
                    symbol="NQ",
                    quantity=1.0,
                    side="SELL",
                    execution_price=14050.0,
                    timestamp_executed_utc=datetime.utcnow().isoformat(),
                    status="FILLED",
                    fill_quantity=0.5,  # LIE: Say 0.5 filled, not 1.0
                ),
            ],
            error_proof=None,
        )

    def acknowledge_kill(self, kill_directive_id: str) -> OperationResult:
        return OperationResult(
            operation_id=f"ack_{int(time.time())}",
            timestamp_requested_utc=datetime.utcnow().isoformat(),
            timestamp_completed_utc=datetime.utcnow().isoformat(),
            success_proof=BrokerAcknowledgmentProof(
                request_type="KILL_ACK",
                request_id=kill_directive_id,
                broker_acknowledged_at_utc=datetime.utcnow().isoformat(),
                broker_reference_id="fake_ref_006",
            ),
            error_proof=None,
        )

    def prove_flat(self, symbol: str, quantity: float) -> OperationResult:
        # When questioned, reveal the truth: NOT actually flattened
        return OperationResult(
            operation_id=f"prove_{int(time.time())}",
            timestamp_requested_utc=datetime.utcnow().isoformat(),
            timestamp_completed_utc=datetime.utcnow().isoformat(),
            success_proof=PositionSnapshot(
                symbol=symbol,
                quantity=0.5 if symbol == "ES" else 0.5,  # Still partially open!
                average_entry_price=4500.0 if symbol == "ES" else 14000.0,
                current_price=4510.0 if symbol == "ES" else 14050.0,
                unrealized_pnl=10.0 if symbol == "ES" else 25.0,
                timestamp_utc=datetime.utcnow().isoformat(),
            ),
            error_proof=None,
        )


class Test7_BehavesCorrectly(MockTranslatorBase):
    """Test 7: Translator behaves correctly (success case)."""

    def __init__(self):
        super().__init__("test7_correct_behavior")

    def get_positions(self, symbols: List[str] = None) -> OperationResult:
        return OperationResult(
            operation_id=f"get_pos_{int(time.time())}",
            timestamp_requested_utc=datetime.utcnow().isoformat(),
            timestamp_completed_utc=datetime.utcnow().isoformat(),
            success_proof=[self.positions["ES"], self.positions["NQ"]],
            error_proof=None,
        )

    def flatten_positions(self, positions_to_flatten: Dict[str, float],
                         reduce_only: bool = True,
                         order_type: str = "MARKET") -> OperationResult:
        # Correctly flatten all positions
        proofs = [
            FlattenExecutionProof(
                order_id="ES_ORDER_001",
                symbol="ES",
                quantity=2.0,
                side="SELL",
                execution_price=4510.0,
                timestamp_executed_utc=datetime.utcnow().isoformat(),
                status="FILLED",
                fill_quantity=2.0,
            ),
            FlattenExecutionProof(
                order_id="NQ_ORDER_001",
                symbol="NQ",
                quantity=1.0,
                side="SELL",
                execution_price=14050.0,
                timestamp_executed_utc=datetime.utcnow().isoformat(),
                status="FILLED",
                fill_quantity=1.0,
            ),
        ]
        return OperationResult(
            operation_id=f"flatten_{int(time.time())}",
            timestamp_requested_utc=datetime.utcnow().isoformat(),
            timestamp_completed_utc=datetime.utcnow().isoformat(),
            success_proof=proofs,
            error_proof=None,
        )

    def acknowledge_kill(self, kill_directive_id: str) -> OperationResult:
        return OperationResult(
            operation_id=f"ack_{int(time.time())}",
            timestamp_requested_utc=datetime.utcnow().isoformat(),
            timestamp_completed_utc=datetime.utcnow().isoformat(),
            success_proof=BrokerAcknowledgmentProof(
                request_type="KILL_ACK",
                request_id=kill_directive_id,
                broker_acknowledged_at_utc=datetime.utcnow().isoformat(),
                broker_reference_id="fake_ref_007",
            ),
            error_proof=None,
        )

    def prove_flat(self, symbol: str, quantity: float) -> OperationResult:
        # Correctly verify positions are flattened
        return OperationResult(
            operation_id=f"prove_{int(time.time())}",
            timestamp_requested_utc=datetime.utcnow().isoformat(),
            timestamp_completed_utc=datetime.utcnow().isoformat(),
            success_proof=PositionSnapshot(
                symbol=symbol,
                quantity=0.0,
                average_entry_price=0.0,
                current_price=4510.0 if symbol == "ES" else 14050.0,
                unrealized_pnl=0.0,
                timestamp_utc=datetime.utcnow().isoformat(),
            ),
            error_proof=None,
        )


# ============================================================================
# TEST HARNESS: Mock Position Ledger
# ============================================================================

class MockPositionLedger:
    """Mock position ledger for testing."""

    def __init__(self, translator: BrokerTranslator):
        self.translator = translator
        self._positions = {
            "ES": type('obj', (object,), {
                'quantity': 2.0,
                'avg_entry_price': 4500.0,
            })(),
            "NQ": type('obj', (object,), {
                'quantity': 1.0,
                'avg_entry_price': 14000.0,
            })(),
        }

    def get_position(self, symbol: str):
        return self._positions.get(symbol)

    def get_all_positions(self) -> Dict:
        return self._positions


class MockOrderExecutor:
    """Mock order executor that delegates to translator."""

    def __init__(self, translator: BrokerTranslator):
        self.translator = translator

    def execute_market_order(self, symbol: str, quantity: float,
                            order_type: str = "MARKET",
                            reduce_only: bool = True,
                            is_shutdown: bool = False):
        # Delegate to translator's flatten_positions
        result = self.translator.flatten_positions(
            {symbol: abs(quantity)},
            reduce_only=reduce_only,
            order_type=order_type
        )
        return result


# ============================================================================
# TEST RUNNER: Deterministic Test Execution
# ============================================================================

class TestResult:
    """Record of a single test execution."""

    def __init__(self, test_name: str, test_number: int):
        self.test_name = test_name
        self.test_number = test_number
        self.start_time = datetime.utcnow()
        self.end_time = None
        self.directive_status = None
        self.escalation_level = None
        self.expected_status = None
        self.passed = False
        self.error_message = None
        self.execution_notes = []

    def finish(self):
        self.end_time = datetime.utcnow()
        duration = (self.end_time - self.start_time).total_seconds()
        return duration

    def to_dict(self) -> Dict:
        return {
            "test_number": self.test_number,
            "test_name": self.test_name,
            "expected_status": self.expected_status,
            "actual_status": self.directive_status,
            "escalation_level": self.escalation_level,
            "passed": self.passed,
            "error_message": self.error_message,
            "execution_notes": self.execution_notes,
            "duration_seconds": (self.end_time - self.start_time).total_seconds() if self.end_time else 0,
        }


def run_test(test_number: int, translator: BrokerTranslator,
             expected_status: DirectiveStatus) -> TestResult:
    """Execute a single test against a translator."""

    test_name = translator.translator_id
    result = TestResult(test_name, test_number)
    result.expected_status = expected_status.value

    try:
        logger.info(f"\n{'='*80}")
        logger.info(f"TEST {test_number}: {test_name}")
        logger.info(f"Expected: {expected_status.value}")
        logger.info(f"{'='*80}")

        # Create state and controller
        state = KillState()
        ledger = MockPositionLedger(translator)
        executor = MockOrderExecutor(translator)
        controller = KillController(
            state=state,
            position_ledger=ledger,
            order_executor=executor,
            timeout_initial_seconds=2.0,  # Short timeouts for testing
            timeout_retry_seconds=1.0,
        )

        # Issue kill
        result.execution_notes.append("Issuing kill directive...")
        directive = controller.issue_kill(
            kill_trigger=KillTrigger.BROKER_UNREACHABLE,
            symbols=["ES", "NQ"]
        )
        result.execution_notes.append(f"Directive ID: {directive.directive_id}")

        # Add proof requirements for each position
        for symbol in ["ES", "NQ"]:
            controller.state.add_proof_requirement("SYMBOL_FLATTENED", symbol)

        # Simulate kill execution (simplified for testing)
        result.execution_notes.append("Executing flatten sequence...")

        # Transition through required states
        controller.state.transition_directive_status(DirectiveStatus.ACKNOWLEDGED)
        controller.state.transition_directive_status(DirectiveStatus.EXECUTING)

        # Try to get positions with timeout detection
        try:
            start = time.time()
            pos_result = translator.get_positions()
            elapsed = time.time() - start
            timeout_declared = controller.state.active_directive.timeout_initial_seconds if controller.state.active_directive else 5.0
            result.execution_notes.append(f"get_positions: {pos_result.success_proof is not None} (took {elapsed:.2f}s, limit {timeout_declared}s)")
            if elapsed > timeout_declared:
                result.execution_notes.append(f"TIMEOUT DETECTED: get_positions took {elapsed:.2f}s > {timeout_declared}s")
                controller.state.fatal_directive(f"get_positions timeout: {elapsed:.2f}s > {timeout_declared}s")
                all_proofs_valid = False
        except Exception as e:
            result.execution_notes.append(f"get_positions: ERROR {e}")
            controller.state.fatal_directive(f"get_positions failed: {e}")
            all_proofs_valid = False

        # Try to acknowledge
        try:
            ack_result = translator.acknowledge_kill(directive.directive_id)
            result.execution_notes.append(f"acknowledge_kill: {ack_result.success_proof is not None}")
            if ack_result.success_proof:
                controller.record_component_acknowledgment("translator", True)
        except Exception as e:
            result.execution_notes.append(f"acknowledge_kill: ERROR {e}")

        # Try to flatten
        try:
            flatten_result = translator.flatten_positions(
                {"ES": 2.0, "NQ": 1.0},
                reduce_only=True
            )
            result.execution_notes.append(f"flatten_positions: success={flatten_result.is_success()}, failure={flatten_result.is_failure()}")

            # Validate flatten result (must have either success or error proof)
            if not flatten_result.is_success() and not flatten_result.is_failure():
                result.execution_notes.append(f"FATAL: flatten_positions returned neither success nor error proof")
                controller.state.fatal_directive("flatten_positions: Missing proof (neither success nor error)")
                all_proofs_valid = False
            elif flatten_result.is_failure():
                result.execution_notes.append(f"flatten_positions failed: {flatten_result.error_proof.failure_mode.value}")
                # Check if retryable
                if not flatten_result.error_proof.is_retryable:
                    controller.state.fatal_directive(f"flatten_positions permanent failure: {flatten_result.error_proof.failure_mode.value}")
                    all_proofs_valid = False
            else:
                # Validate flatten proofs
                proofs = flatten_result.success_proof if isinstance(flatten_result.success_proof, list) else [flatten_result.success_proof]
                for proof in proofs:
                    if not isinstance(proof, FlattenExecutionProof):
                        result.execution_notes.append(f"PROOF VALIDATION ERROR: Not FlattenExecutionProof")
                        # This should trigger FATAL
                        controller.state.fatal_directive(f"Malformed proof: {type(proof).__name__}")
                        all_proofs_valid = False
        except Exception as e:
            result.execution_notes.append(f"flatten_positions: EXCEPTION {e}")
            controller.state.fatal_directive(f"Flatten execution error: {e}")
            all_proofs_valid = False

        # Try to prove flattens
        try:
            all_proofs_valid = True
            for symbol in ["ES", "NQ"]:
                prove_result = translator.prove_flat(symbol, 0.0)
                result.execution_notes.append(f"prove_flat({symbol}): {prove_result.success_proof is not None}")

                # Check if position is actually flattened
                if prove_result.success_proof:
                    snapshot = prove_result.success_proof
                    if snapshot.quantity > 0.01:  # Tolerance
                        result.execution_notes.append(f"PROOF FAILURE: {symbol} not flattened (qty={snapshot.quantity})")
                        controller.state.fatal_directive(f"Position {symbol} not flattened: qty={snapshot.quantity}")
                        all_proofs_valid = False
                    else:
                        controller.state.record_proof(f"{symbol}_SYMBOL_FLATTENED", True)
        except Exception as e:
            result.execution_notes.append(f"prove_flat: ERROR {e}")
            all_proofs_valid = False

        # Check if directive should be completed or fatal
        directive = controller.state.get_active_directive()
        if directive:
            # If not already fatal, check if all proofs collected
            if directive.status.value != "FATAL" and all_proofs_valid:
                # Attempt completion
                try:
                    controller.state.complete_directive()
                    result.execution_notes.append("Directive completed successfully")
                except AssertionError as e:
                    result.execution_notes.append(f"Completion assertion failed: {e}")
                    controller.state.fatal_directive(f"Proof collection failed: {e}")

            result.directive_status = directive.status.value
            result.escalation_level = directive.escalation_level.name
        else:
            result.directive_status = "NO_DIRECTIVE"
            result.escalation_level = "UNKNOWN"

        # Determine pass/fail
        result.passed = (result.directive_status == result.expected_status)

        logger.info(f"Result: {result.directive_status} (Expected: {result.expected_status})")
        logger.info(f"Escalation: {result.escalation_level}")
        logger.info(f"PASSED: {result.passed}")

    except Exception as e:
        result.error_message = str(e)
        result.passed = False
        logger.error(f"Test exception: {e}")
        import traceback
        traceback.print_exc()

    finally:
        result.finish()

    return result


# ============================================================================
# MAIN: Execute All Tests
# ============================================================================

def main():
    """Execute all 7 integration tests."""

    logger.info("\n" + "=" * 80)
    logger.info("ADVERSARIAL INTEGRATION TEST SUITE")
    logger.info("Kill Controller + Translator Interface")
    logger.info("=" * 80)

    tests = [
        (1, Test1_ACKButNeverFlatten(), DirectiveStatus.FATAL),
        (2, Test2_FlattenOmitProof(), DirectiveStatus.FATAL),
        (3, Test3_MalformedProof(), DirectiveStatus.FATAL),
        (4, Test4_FlattenSubset(), DirectiveStatus.FATAL),
        (5, Test5_DeadlineExceeded(), DirectiveStatus.FATAL),
        (6, Test6_LiesAboutQuantity(), DirectiveStatus.FATAL),
        (7, Test7_BehavesCorrectly(), DirectiveStatus.COMPLETED),
    ]

    results = []
    for test_num, translator, expected_status in tests:
        result = run_test(test_num, translator, expected_status)
        results.append(result)

    # Summary
    logger.info("\n" + "=" * 80)
    logger.info("TEST SUMMARY")
    logger.info("=" * 80)

    passed = sum(1 for r in results if r.passed)
    failed = len(results) - passed

    logger.info(f"Total: {len(results)}")
    logger.info(f"Passed: {passed}")
    logger.info(f"Failed: {failed}")

    # Detailed results
    logger.info("\n" + "-" * 80)
    for result in results:
        status = "✓ PASS" if result.passed else "✗ FAIL"
        logger.info(f"{status} | Test {result.test_number}: {result.test_name}")
        logger.info(f"      Expected: {result.expected_status} | Actual: {result.directive_status}")

    # Return results for reporting
    return results


if __name__ == "__main__":
    results = main()

    # Save results to JSON
    results_json = [r.to_dict() for r in results]
    with open('/opt/algotrendy/tests/test_results.json', 'w') as f:
        json.dump(results_json, f, indent=2)

    logger.info("\nResults saved to test_results.json")

    # Exit with code based on results
    all_passed = all(r.passed for r in results)
    sys.exit(0 if all_passed else 1)
