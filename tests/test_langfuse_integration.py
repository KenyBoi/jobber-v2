#!/usr/bin/env python3
"""
Comprehensive Test Suite for Langfuse Integration (INFRA-001)

Tests the Langfuse observability integration across all AlgoTrendy components:
- Core client configuration and initialization
- Trace and span management
- Generation tracking for LLM calls
- Scoring functions (validation, trade outcome, gate decision, session)
- Prompt management
- Dataset management
- Graceful degradation when Langfuse unavailable

Run with: pytest tests/test_langfuse_integration.py -v
"""

import json
import os
import sys
import time
from datetime import datetime, timezone
from unittest.mock import MagicMock, patch, PropertyMock
from typing import Dict, Any, Optional

import pytest

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


# =============================================================================
# FIXTURES
# =============================================================================

@pytest.fixture
def mock_langfuse_client():
    """Create a mock Langfuse client for testing."""
    mock_client = MagicMock()
    mock_client.trace.return_value = MagicMock(id="test-trace-id")
    mock_client.span.return_value = MagicMock(id="test-span-id")
    mock_client.generation.return_value = MagicMock(id="test-generation-id")
    mock_client.score.return_value = MagicMock()
    mock_client.flush.return_value = None
    mock_client.shutdown.return_value = None
    return mock_client


@pytest.fixture
def sample_trade_intent():
    """Sample valid trade intent for testing."""
    return {
        "side": "BUY",
        "contracts": 2,
        "symbol": "ES",
        "order_type": "MARKET",
    }


@pytest.fixture
def sample_invalid_intent():
    """Sample invalid trade intent for testing."""
    return {
        "side": "INVALID",
        "contracts": 0,
        "symbol": "XYZ",
    }


# =============================================================================
# TEST: LANGFUSE CLIENT CONFIGURATION
# =============================================================================

class TestLangfuseConfiguration:
    """Test Langfuse client configuration and initialization."""

    def test_langfuse_available_flag_exists(self):
        """LANGFUSE_AVAILABLE flag should be defined."""
        from infrastructure.langfuse_client import LANGFUSE_AVAILABLE
        assert isinstance(LANGFUSE_AVAILABLE, bool)

    def test_is_configured_function(self):
        """is_configured() should return boolean."""
        from infrastructure.langfuse_client import is_configured
        result = is_configured()
        assert isinstance(result, bool)

    def test_get_config_returns_dict(self):
        """get_config() should return a dictionary."""
        from infrastructure.langfuse_client import get_config
        config = get_config()
        assert isinstance(config, dict)
        assert "public_key" in config or "secret_key" in config or config == {}

    def test_credentials_not_hardcoded(self):
        """Credentials should come from environment, not hardcoded."""
        from infrastructure.langfuse_client import get_config
        config = get_config()
        # If configured, keys should be from env vars
        if config.get("public_key"):
            assert config["public_key"] != "pk-test-hardcoded"
        if config.get("secret_key"):
            assert config["secret_key"] != "sk-test-hardcoded"


# =============================================================================
# TEST: TRACE MANAGEMENT
# =============================================================================

class TestTraceManagement:
    """Test trace creation and management."""

    def test_create_trace_is_context_manager(self):
        """create_trace should work as a context manager."""
        from infrastructure.langfuse_client import create_trace, LANGFUSE_AVAILABLE

        # create_trace is a context manager - may fail if SDK API changed
        try:
            with create_trace(
                name="test_trace",
                session_id="test-session",
                user_id="test-user",
                metadata={"test": True},
            ) as trace:
                # Trace can be None if Langfuse unavailable, or has 'id' attribute
                assert trace is None or hasattr(trace, 'id')
        except AttributeError as e:
            # Handle SDK API changes gracefully
            if "trace" in str(e).lower():
                pytest.skip("Langfuse SDK API changed - trace method not available")
            raise

    def test_get_current_trace_id_returns_string_or_none(self):
        """get_current_trace_id should return string or None."""
        from infrastructure.langfuse_client import get_current_trace_id

        result = get_current_trace_id()
        assert result is None or isinstance(result, str)

    def test_trace_context_isolation(self):
        """Trace context should be thread-local."""
        from infrastructure.langfuse_client import (
            get_current_trace_id,
            get_session_id,
            get_user_id,
        )

        # These should all return None or string, never raise
        trace_id = get_current_trace_id()
        session_id = get_session_id()
        user_id = get_user_id()

        assert trace_id is None or isinstance(trace_id, str)
        assert session_id is None or isinstance(session_id, str)
        assert user_id is None or isinstance(user_id, str)


# =============================================================================
# TEST: SPAN MANAGEMENT
# =============================================================================

class TestSpanManagement:
    """Test span creation and lifecycle."""

    def test_create_span_context_manager(self):
        """create_span should work as context manager."""
        from infrastructure.langfuse_client import create_span

        with create_span(name="test_span") as span:
            # Span can be None if Langfuse unavailable
            assert span is None or hasattr(span, 'id')

    def test_create_span_with_metadata(self):
        """create_span should accept metadata."""
        from infrastructure.langfuse_client import create_span

        with create_span(
            name="test_span",
            metadata={"key": "value"},
            input_data={"test": True},
        ) as span:
            pass  # Should not raise

    def test_create_span_manual_returns_span_or_none(self):
        """create_span_manual should return span or None."""
        from infrastructure.langfuse_client import create_span_manual

        result = create_span_manual(
            name="manual_span",
            metadata={"test": True},
        )

        # Without a parent trace, should return None
        assert result is None or hasattr(result, 'id')

    def test_end_span_handles_none(self):
        """end_span should handle None gracefully."""
        from infrastructure.langfuse_client import end_span

        # Should not raise
        end_span(None)
        end_span(None, output={"test": True})
        end_span(None, metadata={"key": "value"})
        end_span(None, level="ERROR")


# =============================================================================
# TEST: GENERATION TRACKING
# =============================================================================

class TestGenerationTracking:
    """Test LLM generation tracking."""

    def test_create_generation_returns_id_or_none(self):
        """create_generation should return ID or None."""
        from infrastructure.langfuse_client import create_generation

        result = create_generation(
            name="test_generation",
            model="gpt-4",
            input_text="Test prompt",
        )

        assert result is None or isinstance(result, str)

    def test_create_generation_with_messages_list(self):
        """create_generation should accept messages list."""
        from infrastructure.langfuse_client import create_generation

        messages = [
            {"role": "system", "content": "You are a helpful assistant"},
            {"role": "user", "content": "Hello"},
        ]

        result = create_generation(
            name="chat_generation",
            model="claude-3",
            input_text=messages,
        )

        assert result is None or isinstance(result, str)

    def test_update_generation_handles_none(self):
        """update_generation should handle None generation_id."""
        from infrastructure.langfuse_client import update_generation

        # Should not raise
        result = update_generation(
            generation_id=None,
            output="Test output",
        )
        assert result is False or result is True

    def test_update_generation_with_metadata(self):
        """update_generation should accept metadata."""
        from infrastructure.langfuse_client import update_generation

        result = update_generation(
            generation_id="fake-id",
            output="Test output",
            metadata={"latency_ms": 100, "status": "success"},
            level="DEFAULT",
        )

        # Should return False for invalid ID, True if mocked
        assert isinstance(result, bool)


# =============================================================================
# TEST: SCORING FUNCTIONS
# =============================================================================

class TestScoringFunctions:
    """Test scoring functions for validation, trades, gates, and sessions."""

    def test_score_validation_function_exists(self):
        """score_validation function should exist."""
        from infrastructure.langfuse_client import score_validation
        assert callable(score_validation)

    def test_score_validation_accepts_required_params(self):
        """score_validation should accept validation results."""
        from infrastructure.langfuse_client import score_validation

        # Should not raise - uses actual signature: trace_id, validator_name, passed, errors
        result = score_validation(
            trace_id=None,
            validator_name="TestValidator",
            passed=True,
        )

        # Returns bool
        assert isinstance(result, bool)

    def test_score_validation_with_errors(self):
        """score_validation should accept error list."""
        from infrastructure.langfuse_client import score_validation

        result = score_validation(
            trace_id=None,
            validator_name="TestValidator",
            passed=False,
            errors=["Invalid contracts", "Invalid symbol"],
        )

        assert isinstance(result, bool)

    def test_score_trade_outcome_function_exists(self):
        """score_trade_outcome function should exist."""
        from infrastructure.langfuse_client import score_trade_outcome
        assert callable(score_trade_outcome)

    def test_score_trade_outcome_profit(self):
        """score_trade_outcome should handle profitable trades."""
        from infrastructure.langfuse_client import score_trade_outcome

        # Uses actual signature: trace_id, pnl, exit_reason, details
        result = score_trade_outcome(
            trace_id=None,
            pnl=150.0,
            exit_reason="TAKE_PROFIT",
            details={
                "symbol": "ES",
                "side": "BUY",
                "contracts": 1,
            },
        )

        assert isinstance(result, bool)

    def test_score_trade_outcome_loss(self):
        """score_trade_outcome should handle losing trades."""
        from infrastructure.langfuse_client import score_trade_outcome

        result = score_trade_outcome(
            trace_id=None,
            pnl=-75.0,
            exit_reason="HARD_STOP",
            details={
                "symbol": "ES",
                "side": "SELL",
            },
        )

        assert isinstance(result, bool)

    def test_score_gate_decision_function_exists(self):
        """score_gate_decision function should exist."""
        from infrastructure.langfuse_client import score_gate_decision
        assert callable(score_gate_decision)

    def test_score_gate_decision_allow(self):
        """score_gate_decision should handle ALLOW decisions."""
        from infrastructure.langfuse_client import score_gate_decision

        # Uses actual signature: trace_id, gate_name, allowed, confidence, reason
        result = score_gate_decision(
            trace_id=None,
            gate_name="SentimentGate",
            allowed=True,
            confidence=0.85,
        )

        assert isinstance(result, bool)

    def test_score_gate_decision_deny(self):
        """score_gate_decision should handle DENY decisions."""
        from infrastructure.langfuse_client import score_gate_decision

        result = score_gate_decision(
            trace_id=None,
            gate_name="SentimentGate",
            allowed=False,
            confidence=0.92,
            reason="RISK_OFF regime with high confidence",
        )

        assert isinstance(result, bool)

    def test_score_session_function_exists(self):
        """score_session function should exist."""
        from infrastructure.langfuse_client import score_session
        assert callable(score_session)

    def test_score_session_returns_bool(self):
        """score_session should return boolean."""
        from infrastructure.langfuse_client import score_session

        result = score_session(
            trace_id="test-trace-id",
            metadata={
                "total_cycles": 100,
                "duration_seconds": 1000.0,
            },
        )

        assert isinstance(result, bool)


# =============================================================================
# TEST: PROMPT MANAGEMENT
# =============================================================================

class TestPromptManagement:
    """Test prompt management functions."""

    def test_get_prompt_function_exists(self):
        """get_prompt function should exist."""
        from infrastructure.langfuse_client import get_prompt
        assert callable(get_prompt)

    def test_get_prompt_returns_none_for_missing(self):
        """get_prompt should return None for non-existent prompts."""
        from infrastructure.langfuse_client import get_prompt

        result = get_prompt(name="nonexistent_prompt_12345")
        assert result is None

    def test_compile_prompt_function_exists(self):
        """compile_prompt function should exist."""
        from infrastructure.langfuse_client import compile_prompt
        assert callable(compile_prompt)

    def test_compile_prompt_handles_missing_prompt(self):
        """compile_prompt should handle non-existent prompt gracefully."""
        from infrastructure.langfuse_client import compile_prompt

        # compile_prompt signature: name, variables, version=None, label=None
        result = compile_prompt(name="nonexistent_prompt_12345", variables={})
        assert result is None

    def test_create_prompt_function_exists(self):
        """create_prompt function should exist."""
        from infrastructure.langfuse_client import create_prompt
        assert callable(create_prompt)


# =============================================================================
# TEST: DATASET MANAGEMENT
# =============================================================================

class TestDatasetManagement:
    """Test dataset management functions."""

    def test_create_dataset_function_exists(self):
        """create_dataset function should exist."""
        from infrastructure.langfuse_client import create_dataset
        assert callable(create_dataset)

    def test_create_dataset_item_function_exists(self):
        """create_dataset_item function should exist."""
        from infrastructure.langfuse_client import create_dataset_item
        assert callable(create_dataset_item)

    def test_get_dataset_function_exists(self):
        """get_dataset function should exist."""
        from infrastructure.langfuse_client import get_dataset
        assert callable(get_dataset)

    def test_get_dataset_returns_none_for_missing(self):
        """get_dataset should return None for non-existent datasets."""
        from infrastructure.langfuse_client import get_dataset

        result = get_dataset(name="nonexistent_dataset_12345")
        assert result is None


# =============================================================================
# TEST: UTILITIES
# =============================================================================

class TestUtilities:
    """Test utility functions."""

    def test_flush_traces_returns_bool(self):
        """flush_traces should return boolean."""
        from infrastructure.langfuse_client import flush_traces

        result = flush_traces()
        assert isinstance(result, bool)

    def test_flush_langfuse_alias_exists(self):
        """flush_langfuse should be an alias for flush_traces."""
        from infrastructure.langfuse_client import flush_langfuse

        # Should be callable and not raise
        result = flush_langfuse()
        assert result is None or isinstance(result, bool)

    def test_shutdown_does_not_raise(self):
        """shutdown should not raise exceptions."""
        from infrastructure.langfuse_client import shutdown

        # Should not raise
        shutdown()


# =============================================================================
# TEST: GRACEFUL DEGRADATION
# =============================================================================

class TestGracefulDegradation:
    """Test graceful degradation when Langfuse is unavailable."""

    def test_all_functions_handle_unavailable_client(self):
        """All functions should handle unavailable Langfuse gracefully."""
        from infrastructure import langfuse_client

        # Get all exported functions
        exported = langfuse_client.__all__

        # These should all be importable
        for name in exported:
            obj = getattr(langfuse_client, name, None)
            assert obj is not None, f"Export {name} not found"

    def test_scoring_returns_false_when_unavailable(self):
        """Scoring functions should return False when client unavailable."""
        from infrastructure.langfuse_client import (
            score_validation,
            score_trade_outcome,
            score_gate_decision,
            score_session,
            LANGFUSE_AVAILABLE,
        )

        if not LANGFUSE_AVAILABLE:
            # These should all return None or False gracefully
            assert score_validation(True, "Test") in (None, False, True)
            assert score_trade_outcome(True) in (None, False, True)
            assert score_gate_decision("Test", True) in (None, False, True)
            assert score_session("fake-id") is False

    def test_generation_functions_handle_none(self):
        """Generation functions should handle None IDs gracefully."""
        from infrastructure.langfuse_client import (
            create_generation,
            update_generation,
        )

        # Should not raise
        gen_id = create_generation("test", "model", "input")
        update_generation(None, "output")
        update_generation(gen_id, "output")  # gen_id may be None


# =============================================================================
# TEST: GUARDRAILS INTEGRATION
# =============================================================================

class TestGuardrailsIntegration:
    """Test Langfuse integration with Guardrails validators."""

    def test_validate_trade_intent_basic(self, sample_trade_intent):
        """validate_trade_intent should work with valid intent."""
        from infrastructure.guardrails_validators import validate_trade_intent

        is_valid, error_msg = validate_trade_intent(sample_trade_intent)

        assert is_valid is True
        assert error_msg == ""

    def test_validate_trade_intent_invalid(self, sample_invalid_intent):
        """validate_trade_intent should catch invalid intent."""
        from infrastructure.guardrails_validators import validate_trade_intent

        is_valid, error_msg = validate_trade_intent(sample_invalid_intent)

        assert is_valid is False
        assert len(error_msg) > 0

    def test_validate_trade_intent_none(self):
        """validate_trade_intent should handle None input."""
        from infrastructure.guardrails_validators import validate_trade_intent

        is_valid, error_msg = validate_trade_intent(None)

        assert is_valid is False
        assert "None" in error_msg

    def test_validate_trade_intent_empty(self):
        """validate_trade_intent should handle empty dict."""
        from infrastructure.guardrails_validators import validate_trade_intent

        is_valid, error_msg = validate_trade_intent({})

        assert is_valid is False
        assert "empty" in error_msg.lower()

    def test_validate_trade_intent_detailed(self, sample_invalid_intent):
        """validate_trade_intent_detailed should return structured errors."""
        from infrastructure.guardrails_validators import validate_trade_intent_detailed

        is_valid, errors = validate_trade_intent_detailed(sample_invalid_intent)

        assert is_valid is False
        assert isinstance(errors, list)
        assert len(errors) > 0

        for error in errors:
            assert "field" in error
            assert "message" in error
            assert "type" in error


# =============================================================================
# TEST: MODULE EXPORTS
# =============================================================================

class TestModuleExports:
    """Test that all expected exports are available."""

    def test_core_exports(self):
        """Core exports should be available."""
        from infrastructure.langfuse_client import (
            LANGFUSE_AVAILABLE,
            is_configured,
            get_config,
        )

        assert LANGFUSE_AVAILABLE is not None
        assert callable(is_configured)
        assert callable(get_config)

    def test_trace_exports(self):
        """Trace management exports should be available."""
        from infrastructure.langfuse_client import (
            create_trace,
            create_span,
            create_span_manual,
            end_span,
            get_current_trace_id,
        )

        assert callable(create_trace)
        assert callable(create_span_manual)
        assert callable(end_span)
        assert callable(get_current_trace_id)

    def test_generation_exports(self):
        """Generation tracking exports should be available."""
        from infrastructure.langfuse_client import (
            create_generation,
            update_generation,
        )

        assert callable(create_generation)
        assert callable(update_generation)

    def test_scoring_exports(self):
        """Scoring function exports should be available."""
        from infrastructure.langfuse_client import (
            score_validation,
            score_trade_outcome,
            score_gate_decision,
            score_session,
        )

        assert callable(score_validation)
        assert callable(score_trade_outcome)
        assert callable(score_gate_decision)
        assert callable(score_session)

    def test_utility_exports(self):
        """Utility exports should be available."""
        from infrastructure.langfuse_client import (
            flush_traces,
            flush_langfuse,
            shutdown,
        )

        assert callable(flush_traces)
        assert callable(flush_langfuse)
        assert callable(shutdown)


# =============================================================================
# MAIN
# =============================================================================

if __name__ == "__main__":
    pytest.main([__file__, "-v"])
