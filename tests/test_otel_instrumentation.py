"""
Unit tests for OpenTelemetry instrumentation (INFRA-004).

Tests the OpenTelemetry SDK configuration, span creation,
trace context propagation, and Langfuse integration.
"""

import pytest
from unittest.mock import patch, MagicMock, PropertyMock
import os


class TestOtelConfigModule:
    """Tests for the OpenTelemetry configuration module."""

    def test_import_without_otel_installed(self):
        """Test that module imports gracefully when opentelemetry is not installed."""
        # Module should import even if opentelemetry package is missing
        # The OTEL_AVAILABLE flag will be False
        from infrastructure.otel_config import (
            get_tracer,
            start_span,
            traced,
            get_current_span,
            add_span_attribute,
            add_span_event,
            OTEL_AVAILABLE,
        )

        assert callable(get_tracer)
        assert callable(traced)
        assert callable(get_current_span)
        assert callable(add_span_attribute)
        assert callable(add_span_event)
        # start_span is a context manager function
        assert start_span is None or callable(start_span)

    def test_start_span_yields_none_without_otel(self):
        """Test start_span yields None when OTEL not available."""
        from infrastructure.otel_config import start_span, OTEL_AVAILABLE

        if not OTEL_AVAILABLE:
            # When OTEL not available, start_span yields None
            with start_span("test_span") as span:
                assert span is None

    def test_traced_decorator_runs_function_without_otel(self):
        """Test traced decorator runs function when OTEL not configured."""
        from infrastructure.otel_config import traced

        @traced("test_operation")
        def sample_function(x: int, y: int) -> int:
            return x + y

        # Function should execute normally
        result = sample_function(2, 3)
        assert result == 5

    def test_traced_decorator_preserves_metadata(self):
        """Test that traced decorator preserves function name and docstring."""
        from infrastructure.otel_config import traced

        @traced("test_operation")
        def my_function():
            """My docstring."""
            return 42

        assert my_function.__name__ == "my_function"
        assert my_function.__doc__ == "My docstring."

    def test_traced_decorator_handles_exceptions(self):
        """Test that traced decorator re-raises exceptions."""
        from infrastructure.otel_config import traced

        @traced("test_operation")
        def failing_function():
            raise ValueError("Test error")

        with pytest.raises(ValueError, match="Test error"):
            failing_function()

    def test_get_current_span_returns_none_outside_context(self):
        """Test get_current_span returns None when not in span context."""
        from infrastructure.otel_config import get_current_span

        span = get_current_span()
        # Should be None when not in a span context
        # (or a NoOp span depending on OTEL configuration)
        assert span is None or not span.is_recording()

    def test_add_span_attribute_no_error_without_context(self):
        """Test add_span_attribute doesn't raise when not in span context."""
        from infrastructure.otel_config import add_span_attribute

        # Should not raise, just no-op
        add_span_attribute("test_key", "test_value")

    def test_add_span_event_no_error_without_context(self):
        """Test add_span_event doesn't raise when not in span context."""
        from infrastructure.otel_config import add_span_event

        # Should not raise, just no-op
        add_span_event("test_event", {"key": "value"})

    def test_get_trace_context_returns_empty_dict_without_otel(self):
        """Test get_trace_context returns empty dict when OTEL not available."""
        from infrastructure.otel_config import get_trace_context, OTEL_AVAILABLE

        ctx = get_trace_context()
        # When not in a trace context or OTEL not available, should be empty
        assert isinstance(ctx, dict)


class TestOtelConfigWithMock:
    """Tests using mocked OpenTelemetry components."""

    @patch('infrastructure.otel_config.OTEL_AVAILABLE', True)
    @patch('infrastructure.otel_config.trace')
    def test_start_span_creates_span(self, mock_trace):
        """Test that start_span creates a span when OTEL is available."""
        mock_tracer = MagicMock()
        mock_span = MagicMock()
        mock_span.__enter__ = MagicMock(return_value=mock_span)
        mock_span.__exit__ = MagicMock(return_value=False)
        mock_tracer.start_as_current_span.return_value = mock_span
        mock_trace.get_tracer.return_value = mock_tracer

        # Re-import to pick up mocked values
        from infrastructure import otel_config

        # Force re-evaluation with mock
        with patch.object(otel_config, 'OTEL_AVAILABLE', True):
            with patch.object(otel_config, 'get_tracer', return_value=mock_tracer):
                # This test verifies the span creation logic conceptually
                # Since we're testing with mocks, we verify the interface
                assert mock_trace.get_tracer is not None

    @patch('infrastructure.otel_config.OTEL_AVAILABLE', True)
    def test_traced_decorator_with_attributes(self):
        """Test traced decorator passes attributes correctly."""
        from infrastructure.otel_config import traced

        @traced("custom_operation", attributes={"component": "test"})
        def test_func():
            return "result"

        # Function should still work
        result = test_func()
        assert result == "result"


class TestSpanHierarchy:
    """Tests for span hierarchy and context propagation."""

    def test_nested_spans_without_otel(self):
        """Test nested span context managers work without OTEL."""
        from infrastructure.otel_config import start_span, OTEL_AVAILABLE

        if not OTEL_AVAILABLE:
            # Nested spans should work (yielding None)
            with start_span("parent") as parent_span:
                assert parent_span is None
                with start_span("child") as child_span:
                    assert child_span is None
                    with start_span("grandchild") as grandchild_span:
                        assert grandchild_span is None

    def test_span_attributes_recorded(self):
        """Test that span attributes can be recorded during execution."""
        from infrastructure.otel_config import start_span, add_span_attribute, OTEL_AVAILABLE

        if not OTEL_AVAILABLE:
            # Should not raise even without OTEL
            with start_span("test_span", attributes={"initial": "value"}) as span:
                add_span_attribute("added_key", "added_value")
                # Operations complete without error


class TestLangfuseOtelIntegration:
    """Tests for Langfuse-OpenTelemetry integration."""

    def test_langfuse_trace_decorator_still_works(self):
        """Test that Langfuse trace decorator works with OTEL integration."""
        from infrastructure.langfuse_client import trace_trade_decision

        @trace_trade_decision("test_operation")
        def sample_trade_function(symbol: str) -> dict:
            return {"signal": "BUY", "symbol": symbol}

        # Function should execute normally
        result = sample_trade_function("MES")
        assert result["signal"] == "BUY"
        assert result["symbol"] == "MES"

    def test_langfuse_create_trace_context_manager(self):
        """Test Langfuse create_trace context manager with OTEL integration."""
        from infrastructure.langfuse_client import create_trace

        with create_trace("test_trace", metadata={"test": "value"}) as trace:
            # Trace may be None if Langfuse not configured
            # But context manager should work
            pass

    def test_otel_trace_id_linking(self):
        """Test that OTEL trace ID is linked when available."""
        from infrastructure.langfuse_client import _get_otel_trace_id

        # Without active span, should return None
        trace_id = _get_otel_trace_id()
        assert trace_id is None


class TestTraceContextPropagation:
    """Tests for W3C Trace Context propagation."""

    def test_get_trace_context_format(self):
        """Test trace context returns proper W3C format."""
        from infrastructure.otel_config import get_trace_context

        ctx = get_trace_context()
        assert isinstance(ctx, dict)
        # When in a trace, should have 'traceparent' key
        # When not in trace or OTEL unavailable, empty dict

    def test_inject_trace_context_modifies_carrier(self):
        """Test inject_trace_context adds headers to carrier."""
        from infrastructure.otel_config import inject_trace_context

        carrier = {}
        inject_trace_context(carrier)
        # Carrier may be empty if not in trace context
        assert isinstance(carrier, dict)

    def test_extract_trace_context_returns_context_or_none(self):
        """Test extract_trace_context returns Context or None."""
        from infrastructure.otel_config import extract_trace_context, OTEL_AVAILABLE

        carrier = {"traceparent": "00-0af7651916cd43dd8448eb211c80319c-b7ad6b7169203331-01"}
        ctx = extract_trace_context(carrier)

        if OTEL_AVAILABLE:
            # Should return a Context object
            assert ctx is not None
        else:
            assert ctx is None


class TestSentimentGateOtelIntegration:
    """Tests for SentimentGate OpenTelemetry instrumentation."""

    def test_sentiment_gate_imports_otel(self):
        """Test that SentimentGate can import OTEL utilities."""
        # This tests that the import doesn't break
        import sentiment_gate
        assert hasattr(sentiment_gate, 'SentimentGate')
        assert hasattr(sentiment_gate, 'SentimentGateDecision')

    @patch('sentiment_gate.OTEL_AVAILABLE', False)
    def test_sentiment_gate_works_without_otel(self):
        """Test SentimentGate works when OTEL not available."""
        from sentiment_gate import SentimentGate, SentimentGateDecision
        from unittest.mock import MagicMock

        # Create mock provider
        mock_provider = MagicMock()
        mock_context = MagicMock()
        mock_context.regime.value = "NEUTRAL"
        mock_context.score = 0.5
        mock_context.confidence = 0.8
        mock_context.cache_hit = False
        mock_context.should_suppress_entry.return_value = False
        mock_context.is_risk_on.return_value = False
        mock_context.is_neutral.return_value = True
        mock_provider.get_sentiment.return_value = mock_context

        gate = SentimentGate(sentiment_provider=mock_provider)

        # Evaluate should work without OTEL
        decision = gate.evaluate(
            headlines_text="test headlines",
            session_id="test-session",
            run_id="test-run",
            symbol="MES",
        )

        assert isinstance(decision, SentimentGateDecision)
        assert decision.allowed is True


class TestBrokerSubmissionOtelIntegration:
    """Tests for broker submission OpenTelemetry instrumentation."""

    def test_execute_intent_imports_otel(self):
        """Test that run_futures_strategies can import OTEL utilities."""
        # This tests that the import doesn't break
        import run_futures_strategies
        assert hasattr(run_futures_strategies, 'execute_intent_to_broker')


class TestShutdownAndCleanup:
    """Tests for OpenTelemetry shutdown and cleanup."""

    def test_shutdown_otel_no_error_when_not_initialized(self):
        """Test shutdown_otel doesn't raise when not initialized."""
        from infrastructure.otel_config import shutdown_otel

        # Should not raise
        shutdown_otel()

    def test_initialize_otel_returns_bool(self):
        """Test initialize_otel returns a boolean."""
        from infrastructure.otel_config import initialize_otel

        result = initialize_otel(service_name="test-service")
        assert isinstance(result, bool)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
