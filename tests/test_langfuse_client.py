"""
Unit tests for Langfuse observability client.

Tests the trace decorator, score tracking, and graceful degradation
when Langfuse is not available.
"""

import pytest
from unittest.mock import patch, MagicMock
import threading


class TestLangfuseClient:
    """Tests for the Langfuse client module."""

    def test_import_without_langfuse_installed(self):
        """Test that module imports gracefully when langfuse is not installed."""
        # Module should import even if langfuse package is missing
        # The warning will be logged but no exception raised
        from infrastructure.langfuse_client import (
            trace_trade_decision,
            score_submission,
            langfuse,
            flush_traces,
        )

        assert callable(trace_trade_decision)
        assert callable(score_submission)
        assert callable(langfuse)
        assert callable(flush_traces)

    def test_trace_decorator_without_langfuse(self):
        """Test trace decorator runs function when Langfuse not configured."""
        from infrastructure.langfuse_client import trace_trade_decision

        @trace_trade_decision("test_trace")
        def sample_function(x: int, y: int) -> int:
            return x + y

        # Function should execute normally
        result = sample_function(2, 3)
        assert result == 5

    def test_trace_decorator_preserves_function_metadata(self):
        """Test that the decorator preserves function name and docstring."""
        from infrastructure.langfuse_client import trace_trade_decision

        @trace_trade_decision("test_trace")
        def my_function():
            """My docstring."""
            return 42

        assert my_function.__name__ == "my_function"
        assert my_function.__doc__ == "My docstring."

    def test_trace_decorator_handles_exceptions(self):
        """Test that the decorator re-raises exceptions."""
        from infrastructure.langfuse_client import trace_trade_decision

        @trace_trade_decision("test_trace")
        def failing_function():
            raise ValueError("Test error")

        with pytest.raises(ValueError, match="Test error"):
            failing_function()

    def test_score_submission_without_trace_id(self):
        """Test score_submission returns False when no trace ID available."""
        from infrastructure.langfuse_client import score_submission

        result = score_submission(
            trace_id=None,
            success=True,
            details={"order_id": "123"}
        )

        # Should return False since no client configured and no trace_id
        assert result is False

    def test_get_current_trace_id_returns_none_outside_context(self):
        """Test get_current_trace_id returns None when not in trace context."""
        from infrastructure.langfuse_client import get_current_trace_id

        trace_id = get_current_trace_id()
        assert trace_id is None

    def test_flush_traces_succeeds_without_client(self):
        """Test flush_traces returns True when no client configured."""
        from infrastructure.langfuse_client import flush_traces

        result = flush_traces()
        assert result is True

    def test_create_generation_returns_none_without_client(self):
        """Test create_generation returns None when Langfuse not available."""
        from infrastructure.langfuse_client import create_generation

        gen_id = create_generation(
            name="test_gen",
            model="test-model",
            input_text="test input",
            output_text="test output",
        )

        assert gen_id is None

    def test_score_trade_outcome_returns_false_without_client(self):
        """Test score_trade_outcome returns False when no client."""
        from infrastructure.langfuse_client import score_trade_outcome

        result = score_trade_outcome(
            trace_id=None,
            pnl=100.0,
            exit_reason="TP",
            details={"symbol": "MES"}
        )

        assert result is False


class TestLangfuseClientWithMock:
    """Tests using mocked Langfuse client."""

    @patch('infrastructure.langfuse_client._get_langfuse')
    def test_trace_decorator_creates_trace(self, mock_get_langfuse):
        """Test that decorator creates a trace when Langfuse is available."""
        # Setup mock
        mock_client = MagicMock()
        mock_trace = MagicMock()
        mock_trace.id = "test-trace-id-123"
        mock_client.trace.return_value = mock_trace
        mock_get_langfuse.return_value = mock_client

        from infrastructure.langfuse_client import trace_trade_decision

        @trace_trade_decision("test_operation")
        def test_func():
            return "result"

        result = test_func()

        assert result == "result"
        mock_client.trace.assert_called_once()
        mock_trace.update.assert_called()

    @patch('infrastructure.langfuse_client._get_langfuse')
    def test_score_submission_records_score(self, mock_get_langfuse):
        """Test that score_submission records a score."""
        mock_client = MagicMock()
        mock_get_langfuse.return_value = mock_client

        from infrastructure.langfuse_client import score_submission

        result = score_submission(
            trace_id="test-trace-id",
            success=True,
            details={"order_id": "ORD123"}
        )

        assert result is True
        mock_client.score.assert_called_once_with(
            trace_id="test-trace-id",
            name="broker_submission",
            value=1.0,
            comment="{'order_id': 'ORD123'}"
        )

    @patch('infrastructure.langfuse_client._get_langfuse')
    def test_score_submission_failure(self, mock_get_langfuse):
        """Test that score_submission records failure correctly."""
        mock_client = MagicMock()
        mock_get_langfuse.return_value = mock_client

        from infrastructure.langfuse_client import score_submission

        result = score_submission(
            trace_id="test-trace-id",
            success=False,
            details={"error": "margin violation"}
        )

        assert result is True
        mock_client.score.assert_called_once()
        call_args = mock_client.score.call_args
        assert call_args.kwargs["value"] == 0.0

    @patch('infrastructure.langfuse_client._get_langfuse')
    def test_trace_decorator_error_handling(self, mock_get_langfuse):
        """Test that decorator records errors in trace."""
        mock_client = MagicMock()
        mock_trace = MagicMock()
        mock_trace.id = "test-trace-id"
        mock_client.trace.return_value = mock_trace
        mock_get_langfuse.return_value = mock_client

        from infrastructure.langfuse_client import trace_trade_decision

        @trace_trade_decision("error_test")
        def error_func():
            raise RuntimeError("Test error")

        with pytest.raises(RuntimeError):
            error_func()

        # Verify trace.update was called with error metadata
        update_calls = mock_trace.update.call_args_list
        assert len(update_calls) > 0
        last_call = update_calls[-1]
        metadata = last_call.kwargs.get("metadata", {})
        assert metadata.get("status") == "error"
        assert metadata.get("error_type") == "RuntimeError"


class TestCreateTrace:
    """Tests for the create_trace context manager."""

    def test_create_trace_yields_none_without_client(self):
        """Test create_trace yields None when Langfuse not available."""
        from infrastructure.langfuse_client import create_trace

        with create_trace("test_trace") as trace:
            assert trace is None

    @patch('infrastructure.langfuse_client._get_langfuse')
    def test_create_trace_yields_trace_object(self, mock_get_langfuse):
        """Test create_trace yields trace object when available."""
        mock_client = MagicMock()
        mock_trace = MagicMock()
        mock_trace.id = "ctx-trace-id"
        mock_client.trace.return_value = mock_trace
        mock_get_langfuse.return_value = mock_client

        from infrastructure.langfuse_client import create_trace, get_current_trace_id

        with create_trace("test_trace") as trace:
            assert trace is mock_trace
            # Note: can't easily test get_current_trace_id here due to module caching


class TestThreadSafety:
    """Tests for thread safety of trace context."""

    def test_thread_local_trace_context(self):
        """Test that trace context is thread-local."""
        from infrastructure.langfuse_client import _trace_context

        results = {}

        def thread_func(thread_id):
            _trace_context.trace_id = f"trace-{thread_id}"
            # Small delay to allow interleaving
            import time
            time.sleep(0.01)
            results[thread_id] = getattr(_trace_context, 'trace_id', None)

        threads = [
            threading.Thread(target=thread_func, args=(i,))
            for i in range(5)
        ]

        for t in threads:
            t.start()
        for t in threads:
            t.join()

        # Each thread should have its own trace_id
        for i in range(5):
            assert results[i] == f"trace-{i}"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
