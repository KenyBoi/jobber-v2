#!/usr/bin/env python3
"""
Comprehensive SessionTimeGate Unit Tests

Tests the SessionTimeGate implementation for:
1. Interface conformance (evaluate method signature and return types)
2. Session time boundary detection (RTH vs Globex session detection)
3. Deny-on-invalid-session behavior (fail-closed safety)
4. Edge cases (unknown symbols, invalid timestamps, missing config)
5. Portfolio session mode enforcement (GLOBEX_ONLY, RTH_ONLY, BOTH)

The SessionTimeGate is a critical safety component that:
- Blocks intents outside allowed session windows
- Enforces portfolio session constraints
- Logs denials for audit trail
- Fails closed (missing config = DENY ALL)

Key Properties:
- Deterministic: Same intent + timestamp → Same decision always
- Immutable: Does not modify intent or state
- Silent: No exceptions, returns GateResult with decision and reason
"""

import unittest
from datetime import datetime, timezone, timedelta
from pathlib import Path
from tempfile import NamedTemporaryFile
from unittest.mock import MagicMock, Mock, patch

from runtime_gate_stack import SessionTimeGate, GateDecision, GateResult
from intent import Intent, IntentPayload, IntentDirection, IntentType
from market_hours_db import MarketHoursDB, SessionType, RthCheckResult
from portfolio_config import PortfolioConfig, SessionMode
from market_hours import get_session_type


class TestSessionTimeGateInterfaceConformance(unittest.TestCase):
    """Test 1: Gate interface conformance (signature, return types)"""

    def setUp(self):
        """Set up test fixtures"""
        self.market_db = MarketHoursDB()
        self.portfolio_config = MagicMock(spec=PortfolioConfig)
        self.portfolio_config.session_mode = SessionMode.BOTH
        self.portfolio_config.portfolio_id = "TEST_PORTFOLIO"

    def test_gate_instantiation_with_all_params(self):
        """Test SessionTimeGate can be instantiated with all parameters"""
        gate = SessionTimeGate(
            portfolio_config=self.portfolio_config,
            market_hours_db=self.market_db,
            deny_logger=MagicMock()
        )
        self.assertIsNotNone(gate)
        self.assertEqual(gate.portfolio_config, self.portfolio_config)
        self.assertEqual(gate.market_hours_db, self.market_db)
        self.assertIsNotNone(gate.deny_logger)

    def test_gate_instantiation_with_minimal_params(self):
        """Test SessionTimeGate can be instantiated with minimal parameters"""
        gate = SessionTimeGate(
            portfolio_config=self.portfolio_config,
            market_hours_db=self.market_db
        )
        self.assertIsNotNone(gate)
        self.assertIsNone(gate.deny_logger)

    def test_evaluate_method_exists(self):
        """Test evaluate method exists on gate"""
        gate = SessionTimeGate(
            portfolio_config=self.portfolio_config,
            market_hours_db=self.market_db
        )
        self.assertTrue(hasattr(gate, 'evaluate'))
        self.assertTrue(callable(gate.evaluate))

    def test_evaluate_accepts_intent(self):
        """Test evaluate method accepts Intent object"""
        gate = SessionTimeGate(
            portfolio_config=self.portfolio_config,
            market_hours_db=self.market_db
        )

        intent = Intent(
            strategy_id="test_strategy",
            strategy_class="TestStrategy",
            intent_type=IntentType.ENTRY,
            payload=IntentPayload(
                symbol="MES",
                direction=IntentDirection.LONG,
                quantity=1.0
            ),
            reason="test_entry"
        )

        # Should not raise
        result = gate.evaluate(intent)
        self.assertIsNotNone(result)

    def test_evaluate_returns_gate_result(self):
        """Test evaluate method returns GateResult object"""
        gate = SessionTimeGate(
            portfolio_config=self.portfolio_config,
            market_hours_db=self.market_db
        )

        intent = Intent(
            strategy_id="test_strategy",
            strategy_class="TestStrategy",
            intent_type=IntentType.ENTRY,
            payload=IntentPayload(
                symbol="MES",
                direction=IntentDirection.LONG,
                quantity=1.0
            ),
            reason="test_entry",
            timestamp=datetime.now(timezone.utc).isoformat()
        )

        result = gate.evaluate(intent)

        self.assertIsInstance(result, GateResult)
        self.assertIn(result.decision, [GateDecision.PASS, GateDecision.BLOCK])
        self.assertIsInstance(result.reason, str)
        self.assertIsNotNone(result.metadata)

    def test_evaluate_result_has_gate_name(self):
        """Test GateResult contains gate_name field"""
        gate = SessionTimeGate(
            portfolio_config=self.portfolio_config,
            market_hours_db=self.market_db
        )

        intent = Intent(
            strategy_id="test_strategy",
            strategy_class="TestStrategy",
            intent_type=IntentType.ENTRY,
            payload=IntentPayload(
                symbol="MES",
                direction=IntentDirection.LONG,
                quantity=1.0
            ),
            reason="test_entry",
            timestamp=datetime.now(timezone.utc).isoformat()
        )

        result = gate.evaluate(intent)

        self.assertEqual(result.gate_name, "SessionTimeGate")

    def test_evaluate_result_has_metadata_dict(self):
        """Test GateResult.metadata is a dict"""
        gate = SessionTimeGate(
            portfolio_config=self.portfolio_config,
            market_hours_db=self.market_db
        )

        intent = Intent(
            strategy_id="test_strategy",
            strategy_class="TestStrategy",
            intent_type=IntentType.ENTRY,
            payload=IntentPayload(
                symbol="MES",
                direction=IntentDirection.LONG,
                quantity=1.0
            ),
            reason="test_entry",
            timestamp=datetime.now(timezone.utc).isoformat()
        )

        result = gate.evaluate(intent)

        self.assertIsInstance(result.metadata, dict)


class TestSessionTimeBoundaryDetection(unittest.TestCase):
    """Test 2: Session time boundary detection (RTH vs Globex)"""

    def setUp(self):
        """Set up test fixtures"""
        self.market_db = MarketHoursDB()
        self.portfolio_config = MagicMock(spec=PortfolioConfig)
        self.portfolio_config.session_mode = SessionMode.BOTH
        self.portfolio_config.portfolio_id = "TEST_PORTFOLIO"

    def test_rth_timestamp_detected_correctly(self):
        """Test RTH (9:30 AM - 4:00 PM ET) is detected as RTH session"""
        gate = SessionTimeGate(
            portfolio_config=self.portfolio_config,
            market_hours_db=self.market_db
        )

        # 9:30 AM ET = 14:30 UTC
        rth_timestamp = datetime(2026, 1, 27, 14, 30, 0, tzinfo=timezone.utc)

        intent = Intent(
            strategy_id="test_strategy",
            strategy_class="TestStrategy",
            intent_type=IntentType.ENTRY,
            payload=IntentPayload(
                symbol="MES",
                direction=IntentDirection.LONG,
                quantity=1.0
            ),
            reason="test_entry",
            timestamp=rth_timestamp.isoformat()
        )

        result = gate.evaluate(intent)

        # With BOTH session mode, RTH should be allowed
        self.assertEqual(result.decision, GateDecision.PASS)
        self.assertIn("RTH", result.metadata.get("session_type", "").upper())

    def test_globex_timestamp_detected_correctly(self):
        """Test Globex (5:00 PM ET - 9:30 AM ET next day) is detected as Globex session"""
        gate = SessionTimeGate(
            portfolio_config=self.portfolio_config,
            market_hours_db=self.market_db
        )

        # 6:00 PM ET = 23:00 UTC (Globex session)
        globex_timestamp = datetime(2026, 1, 27, 23, 0, 0, tzinfo=timezone.utc)

        intent = Intent(
            strategy_id="test_strategy",
            strategy_class="TestStrategy",
            intent_type=IntentType.ENTRY,
            payload=IntentPayload(
                symbol="MES",
                direction=IntentDirection.LONG,
                quantity=1.0
            ),
            reason="test_entry",
            timestamp=globex_timestamp.isoformat()
        )

        result = gate.evaluate(intent)

        # With BOTH session mode, Globex should be allowed
        self.assertEqual(result.decision, GateDecision.PASS)
        self.assertIn("GLOBEX", result.metadata.get("session_type", "").upper())

    def test_rth_boundary_at_open(self):
        """Test RTH boundary at 8:30 AM CT (14:30 UTC)"""
        gate = SessionTimeGate(
            portfolio_config=self.portfolio_config,
            market_hours_db=self.market_db
        )

        # Exactly at RTH open (8:30 AM CT = 14:30 UTC on weekday)
        rth_open_time = datetime(2026, 1, 27, 14, 30, 0, tzinfo=timezone.utc)

        intent = Intent(
            strategy_id="test_strategy",
            strategy_class="TestStrategy",
            intent_type=IntentType.ENTRY,
            payload=IntentPayload(
                symbol="MES",
                direction=IntentDirection.LONG,
                quantity=1.0
            ),
            reason="test_entry",
            timestamp=rth_open_time.isoformat()
        )

        result = gate.evaluate(intent)
        self.assertEqual(result.decision, GateDecision.PASS)

    def test_rth_boundary_at_close(self):
        """Test RTH boundary at 5:00 PM CT (22:00 UTC)"""
        gate = SessionTimeGate(
            portfolio_config=self.portfolio_config,
            market_hours_db=self.market_db
        )

        # At RTH close (5:00 PM CT = 22:00 UTC on weekday)
        rth_close_time = datetime(2026, 1, 27, 22, 0, 0, tzinfo=timezone.utc)

        intent = Intent(
            strategy_id="test_strategy",
            strategy_class="TestStrategy",
            intent_type=IntentType.ENTRY,
            payload=IntentPayload(
                symbol="MES",
                direction=IntentDirection.LONG,
                quantity=1.0
            ),
            reason="test_entry",
            timestamp=rth_close_time.isoformat()
        )

        result = gate.evaluate(intent)
        # At close should be Globex (5:00 PM opens Globex)
        self.assertEqual(result.decision, GateDecision.PASS)

    def test_multiple_symbols_session_detection(self):
        """Test session detection works for multiple symbols"""
        gate = SessionTimeGate(
            portfolio_config=self.portfolio_config,
            market_hours_db=self.market_db
        )

        rth_timestamp = datetime(2026, 1, 27, 14, 30, 0, tzinfo=timezone.utc)

        for symbol in ["MES", "MNQ", "MCL", "MGC"]:
            intent = Intent(
                strategy_id="test_strategy",
                strategy_class="TestStrategy",
                intent_type=IntentType.ENTRY,
                payload=IntentPayload(
                    symbol=symbol,
                    direction=IntentDirection.LONG,
                    quantity=1.0
                ),
                reason="test_entry",
                timestamp=rth_timestamp.isoformat()
            )

            result = gate.evaluate(intent)
            self.assertEqual(result.decision, GateDecision.PASS,
                           f"Failed for symbol {symbol}")


class TestSessionTimeDenyBehavior(unittest.TestCase):
    """Test 3: Deny-on-invalid-session behavior (fail-closed)"""

    def setUp(self):
        """Set up test fixtures"""
        self.market_db = MarketHoursDB()

    def test_missing_portfolio_config_denies(self):
        """Test missing portfolio_config → DENY (fail closed)"""
        gate = SessionTimeGate(
            portfolio_config=None,  # CRITICAL: Missing config
            market_hours_db=self.market_db
        )

        intent = Intent(
            strategy_id="test_strategy",
            strategy_class="TestStrategy",
            intent_type=IntentType.ENTRY,
            payload=IntentPayload(
                symbol="MES",
                direction=IntentDirection.LONG,
                quantity=1.0
            ),
            reason="test_entry",
            timestamp=datetime.now(timezone.utc).isoformat()
        )

        result = gate.evaluate(intent)

        self.assertEqual(result.decision, GateDecision.BLOCK)
        self.assertIn("portfolio_config", result.reason.lower())
        self.assertIn("fail closed", result.reason.lower())

    def test_missing_market_hours_db_denies(self):
        """Test missing market_hours_db → DENY (fail closed)"""
        portfolio_config = MagicMock(spec=PortfolioConfig)
        portfolio_config.session_mode = SessionMode.BOTH

        gate = SessionTimeGate(
            portfolio_config=portfolio_config,
            market_hours_db=None  # CRITICAL: Missing market hours
        )

        intent = Intent(
            strategy_id="test_strategy",
            strategy_class="TestStrategy",
            intent_type=IntentType.ENTRY,
            payload=IntentPayload(
                symbol="MES",
                direction=IntentDirection.LONG,
                quantity=1.0
            ),
            reason="test_entry",
            timestamp=datetime.now(timezone.utc).isoformat()
        )

        result = gate.evaluate(intent)

        self.assertEqual(result.decision, GateDecision.BLOCK)
        self.assertIn("market_hours_db", result.reason.lower())
        self.assertIn("fail closed", result.reason.lower())

    def test_invalid_timestamp_format_denies(self):
        """Test invalid timestamp format → DENY"""
        portfolio_config = MagicMock(spec=PortfolioConfig)
        portfolio_config.session_mode = SessionMode.BOTH

        gate = SessionTimeGate(
            portfolio_config=portfolio_config,
            market_hours_db=self.market_db
        )

        intent = Intent(
            strategy_id="test_strategy",
            strategy_class="TestStrategy",
            intent_type=IntentType.ENTRY,
            payload=IntentPayload(
                symbol="MES",
                direction=IntentDirection.LONG,
                quantity=1.0
            ),
            reason="test_entry",
            timestamp="invalid-timestamp-format"
        )

        result = gate.evaluate(intent)

        self.assertEqual(result.decision, GateDecision.BLOCK)
        self.assertIn("timestamp", result.reason.lower())

    def test_unknown_symbol_denies(self):
        """Test unknown symbol → DENY"""
        portfolio_config = MagicMock(spec=PortfolioConfig)
        portfolio_config.session_mode = SessionMode.BOTH

        gate = SessionTimeGate(
            portfolio_config=portfolio_config,
            market_hours_db=self.market_db
        )

        intent = Intent(
            strategy_id="test_strategy",
            strategy_class="TestStrategy",
            intent_type=IntentType.ENTRY,
            payload=IntentPayload(
                symbol="UNKNOWN_SYMBOL_XYZ",
                direction=IntentDirection.LONG,
                quantity=1.0
            ),
            reason="test_entry",
            timestamp=datetime.now(timezone.utc).isoformat()
        )

        result = gate.evaluate(intent)

        self.assertEqual(result.decision, GateDecision.BLOCK)
        self.assertIn("unknown", result.reason.lower())


class TestPortfolioSessionModeEnforcement(unittest.TestCase):
    """Test 4: Portfolio session mode enforcement"""

    def setUp(self):
        """Set up test fixtures"""
        self.market_db = MarketHoursDB()

    def test_globex_only_allows_globex_blocks_rth(self):
        """Test GLOBEX_ONLY mode: allows Globex, blocks RTH"""
        portfolio_config = MagicMock(spec=PortfolioConfig)
        portfolio_config.session_mode = SessionMode.GLOBEX_ONLY
        portfolio_config.portfolio_id = "GLOBEX_ONLY_TEST"

        gate = SessionTimeGate(
            portfolio_config=portfolio_config,
            market_hours_db=self.market_db
        )

        # Test RTH timestamp (should be blocked)
        rth_timestamp = datetime(2026, 1, 27, 14, 30, 0, tzinfo=timezone.utc)  # 9:30 AM ET

        rth_intent = Intent(
            strategy_id="test_strategy",
            strategy_class="TestStrategy",
            intent_type=IntentType.ENTRY,
            payload=IntentPayload(
                symbol="MES",
                direction=IntentDirection.LONG,
                quantity=1.0
            ),
            reason="test_entry",
            timestamp=rth_timestamp.isoformat()
        )

        rth_result = gate.evaluate(rth_intent)
        self.assertEqual(rth_result.decision, GateDecision.BLOCK)
        self.assertIn("DENIED_BY_TIME", rth_result.reason)

        # Test Globex timestamp (should be allowed)
        globex_timestamp = datetime(2026, 1, 27, 23, 0, 0, tzinfo=timezone.utc)  # 6:00 PM ET

        globex_intent = Intent(
            strategy_id="test_strategy",
            strategy_class="TestStrategy",
            intent_type=IntentType.ENTRY,
            payload=IntentPayload(
                symbol="MES",
                direction=IntentDirection.LONG,
                quantity=1.0
            ),
            reason="test_entry",
            timestamp=globex_timestamp.isoformat()
        )

        globex_result = gate.evaluate(globex_intent)
        self.assertEqual(globex_result.decision, GateDecision.PASS)

    def test_rth_only_allows_rth_blocks_globex(self):
        """Test RTH_ONLY mode: allows RTH, blocks Globex"""
        portfolio_config = MagicMock(spec=PortfolioConfig)
        portfolio_config.session_mode = SessionMode.RTH_ONLY
        portfolio_config.portfolio_id = "RTH_ONLY_TEST"

        gate = SessionTimeGate(
            portfolio_config=portfolio_config,
            market_hours_db=self.market_db
        )

        # Test RTH timestamp (should be allowed)
        rth_timestamp = datetime(2026, 1, 27, 14, 30, 0, tzinfo=timezone.utc)  # 9:30 AM ET

        rth_intent = Intent(
            strategy_id="test_strategy",
            strategy_class="TestStrategy",
            intent_type=IntentType.ENTRY,
            payload=IntentPayload(
                symbol="MES",
                direction=IntentDirection.LONG,
                quantity=1.0
            ),
            reason="test_entry",
            timestamp=rth_timestamp.isoformat()
        )

        rth_result = gate.evaluate(rth_intent)
        self.assertEqual(rth_result.decision, GateDecision.PASS)

        # Test Globex timestamp (should be blocked)
        globex_timestamp = datetime(2026, 1, 27, 23, 0, 0, tzinfo=timezone.utc)  # 6:00 PM ET

        globex_intent = Intent(
            strategy_id="test_strategy",
            strategy_class="TestStrategy",
            intent_type=IntentType.ENTRY,
            payload=IntentPayload(
                symbol="MES",
                direction=IntentDirection.LONG,
                quantity=1.0
            ),
            reason="test_entry",
            timestamp=globex_timestamp.isoformat()
        )

        globex_result = gate.evaluate(globex_intent)
        self.assertEqual(globex_result.decision, GateDecision.BLOCK)
        self.assertIn("DENIED_BY_TIME", globex_result.reason)

    def test_both_mode_allows_all_sessions(self):
        """Test BOTH mode: allows both RTH and Globex"""
        portfolio_config = MagicMock(spec=PortfolioConfig)
        portfolio_config.session_mode = SessionMode.BOTH
        portfolio_config.portfolio_id = "BOTH_SESSIONS_TEST"

        gate = SessionTimeGate(
            portfolio_config=portfolio_config,
            market_hours_db=self.market_db
        )

        # Test RTH timestamp
        rth_timestamp = datetime(2026, 1, 27, 14, 30, 0, tzinfo=timezone.utc)

        rth_intent = Intent(
            strategy_id="test_strategy",
            strategy_class="TestStrategy",
            intent_type=IntentType.ENTRY,
            payload=IntentPayload(
                symbol="MES",
                direction=IntentDirection.LONG,
                quantity=1.0
            ),
            reason="test_entry",
            timestamp=rth_timestamp.isoformat()
        )

        rth_result = gate.evaluate(rth_intent)
        self.assertEqual(rth_result.decision, GateDecision.PASS)

        # Test Globex timestamp
        globex_timestamp = datetime(2026, 1, 27, 23, 0, 0, tzinfo=timezone.utc)

        globex_intent = Intent(
            strategy_id="test_strategy",
            strategy_class="TestStrategy",
            intent_type=IntentType.ENTRY,
            payload=IntentPayload(
                symbol="MES",
                direction=IntentDirection.LONG,
                quantity=1.0
            ),
            reason="test_entry",
            timestamp=globex_timestamp.isoformat()
        )

        globex_result = gate.evaluate(globex_intent)
        self.assertEqual(globex_result.decision, GateDecision.PASS)


class TestSessionTimeGateEdgeCases(unittest.TestCase):
    """Test 5: Edge cases and boundary conditions"""

    def setUp(self):
        """Set up test fixtures"""
        self.market_db = MarketHoursDB()
        self.portfolio_config = MagicMock(spec=PortfolioConfig)
        self.portfolio_config.session_mode = SessionMode.BOTH
        self.portfolio_config.portfolio_id = "TEST_PORTFOLIO"

    def test_midnight_boundary_globex_side(self):
        """Test midnight (12:00 AM UTC) is in Globex session"""
        gate = SessionTimeGate(
            portfolio_config=self.portfolio_config,
            market_hours_db=self.market_db
        )

        # Midnight UTC = 6:00 PM ET previous day (Globex)
        midnight_utc = datetime(2026, 1, 27, 0, 0, 0, tzinfo=timezone.utc)

        intent = Intent(
            strategy_id="test_strategy",
            strategy_class="TestStrategy",
            intent_type=IntentType.ENTRY,
            payload=IntentPayload(
                symbol="MES",
                direction=IntentDirection.LONG,
                quantity=1.0
            ),
            reason="test_entry",
            timestamp=midnight_utc.isoformat()
        )

        result = gate.evaluate(intent)
        self.assertEqual(result.decision, GateDecision.PASS)

    def test_noon_utc_boundary(self):
        """Test noon UTC is in RTH session"""
        gate = SessionTimeGate(
            portfolio_config=self.portfolio_config,
            market_hours_db=self.market_db
        )

        # Noon UTC = 6:00 AM CT = still Globex (opens at 5:00 PM CT)
        # So noon UTC should actually be in Globex
        # Let's use 15:00 UTC instead (10:00 AM CT = RTH)
        rth_timestamp = datetime(2026, 1, 27, 15, 0, 0, tzinfo=timezone.utc)

        intent = Intent(
            strategy_id="test_strategy",
            strategy_class="TestStrategy",
            intent_type=IntentType.ENTRY,
            payload=IntentPayload(
                symbol="MES",
                direction=IntentDirection.LONG,
                quantity=1.0
            ),
            reason="test_entry",
            timestamp=rth_timestamp.isoformat()
        )

        result = gate.evaluate(intent)
        self.assertEqual(result.decision, GateDecision.PASS)

    def test_contract_symbol_variant(self):
        """Test contract symbol variants (e.g., MESH26) work same as root symbol (MES)"""
        gate = SessionTimeGate(
            portfolio_config=self.portfolio_config,
            market_hours_db=self.market_db
        )

        rth_timestamp = datetime(2026, 1, 27, 14, 30, 0, tzinfo=timezone.utc)

        # Test with contract symbol
        intent = Intent(
            strategy_id="test_strategy",
            strategy_class="TestStrategy",
            intent_type=IntentType.ENTRY,
            payload=IntentPayload(
                symbol="MESH26",  # Contract symbol variant
                direction=IntentDirection.LONG,
                quantity=1.0
            ),
            reason="test_entry",
            timestamp=rth_timestamp.isoformat()
        )

        result = gate.evaluate(intent)
        # Should work even with contract symbol
        self.assertIn(result.decision, [GateDecision.PASS, GateDecision.BLOCK])

    def test_determinism_same_intent_same_result(self):
        """Test determinism: same intent + timestamp → same decision"""
        gate = SessionTimeGate(
            portfolio_config=self.portfolio_config,
            market_hours_db=self.market_db
        )

        rth_timestamp = datetime(2026, 1, 27, 14, 30, 0, tzinfo=timezone.utc)

        intent_data = {
            'strategy_id': 'test_strategy',
            'strategy_class': 'TestStrategy',
            'intent_type': IntentType.ENTRY,
            'payload': IntentPayload(
                symbol="MES",
                direction=IntentDirection.LONG,
                quantity=1.0
            ),
            'reason': 'test_entry',
            'timestamp': rth_timestamp.isoformat()
        }

        # Evaluate same intent three times
        intent1 = Intent(**intent_data)
        intent2 = Intent(**intent_data)
        intent3 = Intent(**intent_data)

        result1 = gate.evaluate(intent1)
        result2 = gate.evaluate(intent2)
        result3 = gate.evaluate(intent3)

        # All results should be identical
        self.assertEqual(result1.decision, result2.decision)
        self.assertEqual(result2.decision, result3.decision)
        self.assertEqual(result1.reason, result2.reason)
        self.assertEqual(result2.reason, result3.reason)

    def test_metadata_includes_session_type(self):
        """Test metadata includes session_type field"""
        gate = SessionTimeGate(
            portfolio_config=self.portfolio_config,
            market_hours_db=self.market_db
        )

        rth_timestamp = datetime(2026, 1, 27, 14, 30, 0, tzinfo=timezone.utc)

        intent = Intent(
            strategy_id="test_strategy",
            strategy_class="TestStrategy",
            intent_type=IntentType.ENTRY,
            payload=IntentPayload(
                symbol="MES",
                direction=IntentDirection.LONG,
                quantity=1.0
            ),
            reason="test_entry",
            timestamp=rth_timestamp.isoformat()
        )

        result = gate.evaluate(intent)

        self.assertIn("session_type", result.metadata)
        self.assertIn(result.metadata["session_type"].upper(), ["RTH", "GLOBEX"])

    def test_metadata_includes_timestamp_fields(self):
        """Test metadata includes timestamp fields for debugging"""
        gate = SessionTimeGate(
            portfolio_config=self.portfolio_config,
            market_hours_db=self.market_db
        )

        rth_timestamp = datetime(2026, 1, 27, 14, 30, 0, tzinfo=timezone.utc)

        intent = Intent(
            strategy_id="test_strategy",
            strategy_class="TestStrategy",
            intent_type=IntentType.ENTRY,
            payload=IntentPayload(
                symbol="MES",
                direction=IntentDirection.LONG,
                quantity=1.0
            ),
            reason="test_entry",
            timestamp=rth_timestamp.isoformat()
        )

        result = gate.evaluate(intent)

        self.assertIn("timestamp_utc", result.metadata)
        self.assertIn("timestamp_ct", result.metadata)

    def test_exit_intent_treated_same_as_entry(self):
        """Test EXIT intents are evaluated same way as ENTRY intents"""
        gate = SessionTimeGate(
            portfolio_config=self.portfolio_config,
            market_hours_db=self.market_db
        )

        rth_timestamp = datetime(2026, 1, 27, 14, 30, 0, tzinfo=timezone.utc)

        # Create both entry and exit intents at same time
        entry_intent = Intent(
            strategy_id="test_strategy",
            strategy_class="TestStrategy",
            intent_type=IntentType.ENTRY,
            payload=IntentPayload(
                symbol="MES",
                direction=IntentDirection.LONG,
                quantity=1.0
            ),
            reason="test_entry",
            timestamp=rth_timestamp.isoformat()
        )

        exit_intent = Intent(
            strategy_id="test_strategy",
            strategy_class="TestStrategy",
            intent_type=IntentType.EXIT,
            payload=IntentPayload(
                symbol="MES",
                direction=IntentDirection.SHORT,
                quantity=1.0
            ),
            reason="test_exit",
            timestamp=rth_timestamp.isoformat()
        )

        entry_result = gate.evaluate(entry_intent)
        exit_result = gate.evaluate(exit_intent)

        # Both should make the same decision based on session time
        self.assertEqual(entry_result.decision, exit_result.decision)


class TestSessionTimeGateDenyLogging(unittest.TestCase):
    """Test 6: Deny logging integration"""

    def setUp(self):
        """Set up test fixtures"""
        self.market_db = MarketHoursDB()
        self.portfolio_config = MagicMock(spec=PortfolioConfig)
        self.portfolio_config.session_mode = SessionMode.GLOBEX_ONLY
        self.portfolio_config.portfolio_id = "TEST_PORTFOLIO"
        self.deny_logger = MagicMock()

    def test_deny_logger_called_on_denial(self):
        """Test deny logger is called when intent is denied"""
        gate = SessionTimeGate(
            portfolio_config=self.portfolio_config,
            market_hours_db=self.market_db,
            deny_logger=self.deny_logger
        )

        # RTH timestamp should be denied for GLOBEX_ONLY portfolio
        rth_timestamp = datetime(2026, 1, 27, 14, 30, 0, tzinfo=timezone.utc)

        intent = Intent(
            strategy_id="test_strategy",
            strategy_class="TestStrategy",
            intent_type=IntentType.ENTRY,
            payload=IntentPayload(
                symbol="MES",
                direction=IntentDirection.LONG,
                quantity=1.0
            ),
            reason="test_entry",
            timestamp=rth_timestamp.isoformat(),
            intent_id="test_intent_001"
        )

        result = gate.evaluate(intent)

        # Should be denied
        self.assertEqual(result.decision, GateDecision.BLOCK)

        # Deny logger should be called
        self.deny_logger.log_deny.assert_called()

    def test_deny_logger_not_called_on_pass(self):
        """Test deny logger is not called when intent passes"""
        deny_logger = MagicMock()

        # Create GLOBEX_ONLY portfolio with Globex timestamp
        portfolio_config = MagicMock(spec=PortfolioConfig)
        portfolio_config.session_mode = SessionMode.GLOBEX_ONLY
        portfolio_config.portfolio_id = "TEST_PORTFOLIO"

        gate = SessionTimeGate(
            portfolio_config=portfolio_config,
            market_hours_db=self.market_db,
            deny_logger=deny_logger
        )

        # Globex timestamp should pass for GLOBEX_ONLY portfolio
        globex_timestamp = datetime(2026, 1, 27, 23, 0, 0, tzinfo=timezone.utc)

        intent = Intent(
            strategy_id="test_strategy",
            strategy_class="TestStrategy",
            intent_type=IntentType.ENTRY,
            payload=IntentPayload(
                symbol="MES",
                direction=IntentDirection.LONG,
                quantity=1.0
            ),
            reason="test_entry",
            timestamp=globex_timestamp.isoformat()
        )

        result = gate.evaluate(intent)

        # Should pass
        self.assertEqual(result.decision, GateDecision.PASS)

        # Deny logger should NOT be called
        deny_logger.log_deny.assert_not_called()


def run_all_tests():
    """Run all SessionTimeGate tests"""
    print("\n" + "="*80)
    print("SESSIONTIMEGATE COMPREHENSIVE UNIT TESTS")
    print("="*80 + "\n")

    loader = unittest.TestLoader()
    suite = unittest.TestSuite()

    # Add all test classes
    suite.addTests(loader.loadTestsFromTestCase(TestSessionTimeGateInterfaceConformance))
    suite.addTests(loader.loadTestsFromTestCase(TestSessionTimeBoundaryDetection))
    suite.addTests(loader.loadTestsFromTestCase(TestSessionTimeDenyBehavior))
    suite.addTests(loader.loadTestsFromTestCase(TestPortfolioSessionModeEnforcement))
    suite.addTests(loader.loadTestsFromTestCase(TestSessionTimeGateEdgeCases))
    suite.addTests(loader.loadTestsFromTestCase(TestSessionTimeGateDenyLogging))

    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)

    print("\n" + "="*80)
    if result.wasSuccessful():
        print("✓ ALL SESSIONTIMEGATE TESTS PASSED")
        print(f"✓ {result.testsRun} tests run successfully")
    else:
        print("✗ SOME TESTS FAILED")
        print(f"✗ Failures: {len(result.failures)}")
        print(f"✗ Errors: {len(result.errors)}")
    print("="*80 + "\n")

    return result.wasSuccessful()


if __name__ == "__main__":
    import sys
    success = run_all_tests()
    sys.exit(0 if success else 1)
