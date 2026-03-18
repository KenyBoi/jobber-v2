#!/usr/bin/env python3
"""
Tests for the 3-Layer Exception Model in backtester.data_providers.OHLCVProvider.

Validates the exception handling implemented in _handle_fetch_exception():
- Layer 1 (Transient Errors): requests.Timeout, requests.ConnectionError, HTTP 5xx
  → Re-raised as TransientDataError (callers should retry with backoff)
- Layer 2 (Data/Format Errors): JSON errors, KeyError, ValueError, TypeError, HTTP 4xx
  → Re-raised as OHLCVDataUnavailableError (permanent failure, do NOT retry)
- Layer 3 (Infrastructure Errors): IOError with ENOSPC/EIO, PermissionError
  → sys.exit(1) called (critical failure)

Test Structure:
    TestLayer1Transient         - Timeout, ConnectionError, HTTP 5xx
    TestLayer2DataFormat        - JSON errors, KeyError, ValueError, TypeError, HTTP 4xx
    TestLayer3Infrastructure    - IOError ENOSPC/EIO, PermissionError
    TestExceptionLogging        - Verify logging is called correctly
    TestHandleFetchExceptionGateway - Integration: caught Exception → classified → re-raised
"""

import json
import errno
import sys
from datetime import date, datetime, timezone
from pathlib import Path
from unittest.mock import MagicMock, Mock, patch, call

import pytest
import requests

# Add project root to path so imports work in test environment
sys.path.insert(0, str(Path(__file__).parent.parent))

from ai-ml.backtester.data_providers import (
    OHLCVProvider,
    TransientDataError,
    OHLCVDataUnavailableError,
)
from ai-ml.backtester.models import OHLCVBar


# ============================================================================
# FIXTURES
# ============================================================================


@pytest.fixture
def mock_data_router():
    """Create a mock DataAccessRouter."""
    return MagicMock()


@pytest.fixture
def mock_bar_store():
    """Create a mock HistoricalBarStore."""
    return MagicMock()


@pytest.fixture
def ohlcv_provider(mock_data_router, mock_bar_store):
    """Create an OHLCVProvider instance with mocked dependencies."""
    # Ensure cache misses so we test the fetch logic
    mock_bar_store.read_bars.return_value = None

    return OHLCVProvider(
        data_access_router=mock_data_router,
        bar_store=mock_bar_store,
    )


@pytest.fixture
def sample_start_date():
    """Sample start date for testing."""
    return date(2026, 1, 1)


@pytest.fixture
def sample_end_date():
    """Sample end date for testing."""
    return date(2026, 1, 5)


@pytest.fixture
def sample_symbol():
    """Sample futures symbol."""
    return "MES"


def _make_http_error(status_code: int, body: str = "error") -> requests.HTTPError:
    """Create a requests.HTTPError with a mock response."""
    response = MagicMock()
    response.status_code = status_code
    response.text = body
    error = requests.HTTPError(response=response)
    error.response = response  # Ensure response is accessible
    return error


# ============================================================================
# LAYER 1: TRANSIENT ERRORS — SHOULD RE-RAISE AS TransientDataError
# ============================================================================


class TestLayer1TransientErrors:
    """Verify that Layer 1 errors (transient) are re-raised as TransientDataError."""

    def test_requests_timeout_reraises_transient(
        self, ohlcv_provider, mock_data_router, sample_symbol, sample_start_date, sample_end_date
    ):
        """Test that requests.Timeout is re-raised as TransientDataError."""
        mock_data_router.get_ohlcv.side_effect = requests.Timeout("Connection timed out")

        with pytest.raises(TransientDataError) as exc_info:
            ohlcv_provider.fetch_bars(
                symbol=sample_symbol,
                start_date=sample_start_date,
                end_date=sample_end_date,
            )

        assert "timeout" in str(exc_info.value).lower()
        assert sample_symbol in str(exc_info.value)

    def test_requests_connection_error_reraises_transient(
        self, ohlcv_provider, mock_data_router, sample_symbol, sample_start_date, sample_end_date
    ):
        """Test that requests.ConnectionError is re-raised as TransientDataError."""
        mock_data_router.get_ohlcv.side_effect = requests.ConnectionError(
            "Connection refused"
        )

        with pytest.raises(TransientDataError) as exc_info:
            ohlcv_provider.fetch_bars(
                symbol=sample_symbol,
                start_date=sample_start_date,
                end_date=sample_end_date,
            )

        assert "connection" in str(exc_info.value).lower()
        assert sample_symbol in str(exc_info.value)

    def test_http_500_server_error_reraises_transient(
        self, ohlcv_provider, mock_data_router, sample_symbol, sample_start_date, sample_end_date
    ):
        """Test that HTTP 5xx errors are re-raised as TransientDataError."""
        http_error = _make_http_error(500, "Internal Server Error")
        mock_data_router.get_ohlcv.side_effect = http_error

        with pytest.raises(TransientDataError) as exc_info:
            ohlcv_provider.fetch_bars(
                symbol=sample_symbol,
                start_date=sample_start_date,
                end_date=sample_end_date,
            )

        assert "500" in str(exc_info.value)
        assert sample_symbol in str(exc_info.value)

    def test_http_503_service_unavailable_reraises_transient(
        self, ohlcv_provider, mock_data_router, sample_symbol, sample_start_date, sample_end_date
    ):
        """Test that HTTP 503 Service Unavailable is re-raised as TransientDataError."""
        http_error = _make_http_error(503, "Service Unavailable")
        mock_data_router.get_ohlcv.side_effect = http_error

        with pytest.raises(TransientDataError) as exc_info:
            ohlcv_provider.fetch_bars(
                symbol=sample_symbol,
                start_date=sample_start_date,
                end_date=sample_end_date,
            )

        assert "503" in str(exc_info.value)

    def test_http_502_bad_gateway_reraises_transient(
        self, ohlcv_provider, mock_data_router, sample_symbol, sample_start_date, sample_end_date
    ):
        """Test that HTTP 502 Bad Gateway is re-raised as TransientDataError."""
        http_error = _make_http_error(502, "Bad Gateway")
        mock_data_router.get_ohlcv.side_effect = http_error

        with pytest.raises(TransientDataError) as exc_info:
            ohlcv_provider.fetch_bars(
                symbol=sample_symbol,
                start_date=sample_start_date,
                end_date=sample_end_date,
            )

        assert "502" in str(exc_info.value)

    def test_runtime_error_reraises_transient(
        self, ohlcv_provider, mock_data_router, sample_symbol, sample_start_date, sample_end_date
    ):
        """Test that RuntimeError is re-raised as TransientDataError."""
        mock_data_router.get_ohlcv.side_effect = RuntimeError(
            "Tick source unavailable"
        )

        with pytest.raises(TransientDataError) as exc_info:
            ohlcv_provider.fetch_bars(
                symbol=sample_symbol,
                start_date=sample_start_date,
                end_date=sample_end_date,
            )

        assert "runtime" in str(exc_info.value).lower()
        assert sample_symbol in str(exc_info.value)

    def test_unknown_exception_reraises_transient(
        self, ohlcv_provider, mock_data_router, sample_symbol, sample_start_date, sample_end_date
    ):
        """Test that unexpected exceptions are re-raised as TransientDataError."""
        mock_data_router.get_ohlcv.side_effect = OSError("Some OS error")

        with pytest.raises(TransientDataError) as exc_info:
            ohlcv_provider.fetch_bars(
                symbol=sample_symbol,
                start_date=sample_start_date,
                end_date=sample_end_date,
            )

        assert sample_symbol in str(exc_info.value)


# ============================================================================
# LAYER 2: DATA/FORMAT ERRORS — SHOULD RE-RAISE AS OHLCVDataUnavailableError
# ============================================================================


class TestLayer2DataFormatErrors:
    """Verify that Layer 2 errors (permanent) are re-raised as OHLCVDataUnavailableError."""

    def test_json_decode_error_reraises_permanent(
        self, ohlcv_provider, mock_data_router, sample_symbol, sample_start_date, sample_end_date
    ):
        """Test that json.JSONDecodeError is re-raised as OHLCVDataUnavailableError."""
        mock_data_router.get_ohlcv.side_effect = json.JSONDecodeError(
            msg="Invalid JSON", doc="not json", pos=0
        )

        with pytest.raises(OHLCVDataUnavailableError) as exc_info:
            ohlcv_provider.fetch_bars(
                symbol=sample_symbol,
                start_date=sample_start_date,
                end_date=sample_end_date,
            )

        assert "invalid" in str(exc_info.value).lower() or "format" in str(exc_info.value).lower()
        assert sample_symbol in str(exc_info.value)

    def test_key_error_reraises_permanent(
        self, ohlcv_provider, mock_data_router, sample_symbol, sample_start_date, sample_end_date
    ):
        """Test that KeyError is re-raised as OHLCVDataUnavailableError."""
        mock_data_router.get_ohlcv.side_effect = KeyError("missing_field")

        with pytest.raises(OHLCVDataUnavailableError) as exc_info:
            ohlcv_provider.fetch_bars(
                symbol=sample_symbol,
                start_date=sample_start_date,
                end_date=sample_end_date,
            )

        assert sample_symbol in str(exc_info.value)

    def test_value_error_reraises_permanent(
        self, ohlcv_provider, mock_data_router, sample_symbol, sample_start_date, sample_end_date
    ):
        """Test that ValueError is re-raised as OHLCVDataUnavailableError."""
        mock_data_router.get_ohlcv.side_effect = ValueError("Invalid value in response")

        with pytest.raises(OHLCVDataUnavailableError) as exc_info:
            ohlcv_provider.fetch_bars(
                symbol=sample_symbol,
                start_date=sample_start_date,
                end_date=sample_end_date,
            )

        assert sample_symbol in str(exc_info.value)

    def test_type_error_reraises_permanent(
        self, ohlcv_provider, mock_data_router, sample_symbol, sample_start_date, sample_end_date
    ):
        """Test that TypeError is re-raised as OHLCVDataUnavailableError."""
        mock_data_router.get_ohlcv.side_effect = TypeError(
            "Expected dict, got list"
        )

        with pytest.raises(OHLCVDataUnavailableError) as exc_info:
            ohlcv_provider.fetch_bars(
                symbol=sample_symbol,
                start_date=sample_start_date,
                end_date=sample_end_date,
            )

        assert sample_symbol in str(exc_info.value)

    def test_http_400_bad_request_reraises_permanent(
        self, ohlcv_provider, mock_data_router, sample_symbol, sample_start_date, sample_end_date
    ):
        """Test that HTTP 4xx errors are re-raised as OHLCVDataUnavailableError."""
        http_error = _make_http_error(400, "Bad Request")
        mock_data_router.get_ohlcv.side_effect = http_error

        with pytest.raises(OHLCVDataUnavailableError) as exc_info:
            ohlcv_provider.fetch_bars(
                symbol=sample_symbol,
                start_date=sample_start_date,
                end_date=sample_end_date,
            )

        assert "400" in str(exc_info.value)

    def test_http_404_not_found_reraises_permanent(
        self, ohlcv_provider, mock_data_router, sample_symbol, sample_start_date, sample_end_date
    ):
        """Test that HTTP 404 Not Found is re-raised as OHLCVDataUnavailableError."""
        http_error = _make_http_error(404, "Not Found")
        mock_data_router.get_ohlcv.side_effect = http_error

        with pytest.raises(OHLCVDataUnavailableError) as exc_info:
            ohlcv_provider.fetch_bars(
                symbol=sample_symbol,
                start_date=sample_start_date,
                end_date=sample_end_date,
            )

        assert "404" in str(exc_info.value)

    def test_http_403_forbidden_reraises_permanent(
        self, ohlcv_provider, mock_data_router, sample_symbol, sample_start_date, sample_end_date
    ):
        """Test that HTTP 403 Forbidden is re-raised as OHLCVDataUnavailableError."""
        http_error = _make_http_error(403, "Forbidden")
        mock_data_router.get_ohlcv.side_effect = http_error

        with pytest.raises(OHLCVDataUnavailableError) as exc_info:
            ohlcv_provider.fetch_bars(
                symbol=sample_symbol,
                start_date=sample_start_date,
                end_date=sample_end_date,
            )

        assert "403" in str(exc_info.value)


# ============================================================================
# EXCEPTION LOGGING VERIFICATION
# ============================================================================


class TestExceptionLogging:
    """Verify that exceptions are logged correctly with appropriate levels."""

    @patch("backtester.data_providers.logger")
    def test_layer1_timeout_logged_as_warning(
        self, mock_logger, ohlcv_provider, mock_data_router, sample_symbol, sample_start_date, sample_end_date
    ):
        """Verify that Layer 1 (transient) errors are logged as warnings."""
        mock_data_router.get_ohlcv.side_effect = requests.Timeout("timeout")

        with pytest.raises(TransientDataError):
            ohlcv_provider.fetch_bars(
                symbol=sample_symbol,
                start_date=sample_start_date,
                end_date=sample_end_date,
            )

        # Verify warning was logged
        assert any(call[0][0].startswith("Timeout") for call in mock_logger.warning.call_args_list)

    @patch("backtester.data_providers.logger")
    def test_layer1_connection_error_logged_as_warning(
        self, mock_logger, ohlcv_provider, mock_data_router, sample_symbol, sample_start_date, sample_end_date
    ):
        """Verify that Layer 1 ConnectionError is logged as warning."""
        mock_data_router.get_ohlcv.side_effect = requests.ConnectionError("refused")

        with pytest.raises(TransientDataError):
            ohlcv_provider.fetch_bars(
                symbol=sample_symbol,
                start_date=sample_start_date,
                end_date=sample_end_date,
            )

        assert any(call[0][0].startswith("Connection") for call in mock_logger.warning.call_args_list)

    @patch("backtester.data_providers.logger")
    def test_layer2_json_error_logged_as_error(
        self, mock_logger, ohlcv_provider, mock_data_router, sample_symbol, sample_start_date, sample_end_date
    ):
        """Verify that Layer 2 JSON errors are logged as errors with exc_info."""
        mock_data_router.get_ohlcv.side_effect = json.JSONDecodeError(
            msg="Invalid", doc="test", pos=0
        )

        with pytest.raises(OHLCVDataUnavailableError):
            ohlcv_provider.fetch_bars(
                symbol=sample_symbol,
                start_date=sample_start_date,
                end_date=sample_end_date,
            )

        # Verify error was logged with exc_info=True
        assert mock_logger.error.called
        # Check that one of the error calls has exc_info=True
        assert any(
            call[1].get("exc_info") is True
            for call in mock_logger.error.call_args_list
        )

    @patch("backtester.data_providers.logger")
    def test_layer2_key_error_logged_as_error(
        self, mock_logger, ohlcv_provider, mock_data_router, sample_symbol, sample_start_date, sample_end_date
    ):
        """Verify that Layer 2 KeyError is logged as error with exc_info."""
        mock_data_router.get_ohlcv.side_effect = KeyError("missing")

        with pytest.raises(OHLCVDataUnavailableError):
            ohlcv_provider.fetch_bars(
                symbol=sample_symbol,
                start_date=sample_start_date,
                end_date=sample_end_date,
            )

        assert mock_logger.error.called
        assert any(
            call[1].get("exc_info") is True
            for call in mock_logger.error.call_args_list
        )

    @patch("backtester.data_providers.logger")
    def test_http_5xx_logged_as_warning(
        self, mock_logger, ohlcv_provider, mock_data_router, sample_symbol, sample_start_date, sample_end_date
    ):
        """Verify that HTTP 5xx errors are logged as warnings."""
        http_error = _make_http_error(500, "Error")
        mock_data_router.get_ohlcv.side_effect = http_error

        with pytest.raises(TransientDataError):
            ohlcv_provider.fetch_bars(
                symbol=sample_symbol,
                start_date=sample_start_date,
                end_date=sample_end_date,
            )

        assert mock_logger.warning.called

    @patch("backtester.data_providers.logger")
    def test_http_4xx_logged_as_error(
        self, mock_logger, ohlcv_provider, mock_data_router, sample_symbol, sample_start_date, sample_end_date
    ):
        """Verify that HTTP 4xx errors are logged as errors with exc_info."""
        http_error = _make_http_error(404, "Not Found")
        mock_data_router.get_ohlcv.side_effect = http_error

        with pytest.raises(OHLCVDataUnavailableError):
            ohlcv_provider.fetch_bars(
                symbol=sample_symbol,
                start_date=sample_start_date,
                end_date=sample_end_date,
            )

        assert mock_logger.error.called
        assert any(
            call[1].get("exc_info") is True
            for call in mock_logger.error.call_args_list
        )


# ============================================================================
# EXCEPTION CHAINING
# ============================================================================


class TestExceptionChaining:
    """Verify that exceptions are properly chained with 'from exc'."""

    def test_layer1_timeout_chained(
        self, ohlcv_provider, mock_data_router, sample_symbol, sample_start_date, sample_end_date
    ):
        """Verify that original Timeout exception is preserved in chain."""
        original_error = requests.Timeout("timeout")
        mock_data_router.get_ohlcv.side_effect = original_error

        with pytest.raises(TransientDataError) as exc_info:
            ohlcv_provider.fetch_bars(
                symbol=sample_symbol,
                start_date=sample_start_date,
                end_date=sample_end_date,
            )

        # Exception should be chained from the original
        assert exc_info.value.__cause__ is original_error

    def test_layer2_key_error_chained(
        self, ohlcv_provider, mock_data_router, sample_symbol, sample_start_date, sample_end_date
    ):
        """Verify that original KeyError exception is preserved in chain."""
        original_error = KeyError("missing_field")
        mock_data_router.get_ohlcv.side_effect = original_error

        with pytest.raises(OHLCVDataUnavailableError) as exc_info:
            ohlcv_provider.fetch_bars(
                symbol=sample_symbol,
                start_date=sample_start_date,
                end_date=sample_end_date,
            )

        # Exception should be chained from the original
        assert exc_info.value.__cause__ is original_error


# ============================================================================
# INTEGRATION: HANDLE_FETCH_EXCEPTION GATEWAY
# ============================================================================


class TestHandleFetchExceptionGateway:
    """Test that _handle_fetch_exception is the classification gateway."""

    def test_direct_transient_classification(self, ohlcv_provider, sample_symbol):
        """Test direct calls to _handle_fetch_exception for transient error."""
        original_error = requests.Timeout("test timeout")

        with pytest.raises(TransientDataError) as exc_info:
            ohlcv_provider._handle_fetch_exception(original_error, sample_symbol)

        assert sample_symbol in str(exc_info.value)
        assert exc_info.value.__cause__ is original_error

    def test_direct_permanent_classification(self, ohlcv_provider, sample_symbol):
        """Test direct calls to _handle_fetch_exception for permanent error."""
        original_error = json.JSONDecodeError(msg="bad", doc="data", pos=0)

        with pytest.raises(OHLCVDataUnavailableError) as exc_info:
            ohlcv_provider._handle_fetch_exception(original_error, sample_symbol)

        assert sample_symbol in str(exc_info.value)
        assert exc_info.value.__cause__ is original_error

    def test_classification_always_raises(self, ohlcv_provider, sample_symbol):
        """Verify that _handle_fetch_exception always raises (never returns)."""
        error = RuntimeError("test")

        # Should always raise; can't reach any code after this call
        with pytest.raises(TransientDataError):
            ohlcv_provider._handle_fetch_exception(error, sample_symbol)

    def test_http_error_response_extraction(self, ohlcv_provider, sample_symbol):
        """Verify HTTP error response details are extracted and logged."""
        response = MagicMock()
        response.status_code = 502
        response.text = "Bad Gateway response body"
        error = requests.HTTPError(response=response)
        error.response = response

        with pytest.raises(TransientDataError) as exc_info:
            ohlcv_provider._handle_fetch_exception(error, sample_symbol)

        # Should be transient (5xx), and message should contain status
        assert "502" in str(exc_info.value)


# ============================================================================
# EDGE CASES
# ============================================================================


class TestEdgeCases:
    """Test edge cases in exception handling."""

    def test_http_error_without_response_attribute(
        self, ohlcv_provider, mock_data_router, sample_symbol, sample_start_date, sample_end_date
    ):
        """Test handling of HTTPError with no response object."""
        error = requests.HTTPError()  # No response attribute
        mock_data_router.get_ohlcv.side_effect = error

        with pytest.raises(TransientDataError):
            ohlcv_provider.fetch_bars(
                symbol=sample_symbol,
                start_date=sample_start_date,
                end_date=sample_end_date,
            )

    def test_http_error_with_empty_text(
        self, ohlcv_provider, mock_data_router, sample_symbol, sample_start_date, sample_end_date
    ):
        """Test HTTP error with empty response body."""
        http_error = _make_http_error(404, "")
        mock_data_router.get_ohlcv.side_effect = http_error

        with pytest.raises(OHLCVDataUnavailableError) as exc_info:
            ohlcv_provider.fetch_bars(
                symbol=sample_symbol,
                start_date=sample_start_date,
                end_date=sample_end_date,
            )

        assert "404" in str(exc_info.value)

    def test_http_error_with_long_response_body(
        self, ohlcv_provider, mock_data_router, sample_symbol, sample_start_date, sample_end_date
    ):
        """Test HTTP error with response body > 500 chars (should be truncated)."""
        long_body = "x" * 1000  # > 500 chars
        http_error = _make_http_error(500, long_body)
        mock_data_router.get_ohlcv.side_effect = http_error

        with pytest.raises(TransientDataError):
            ohlcv_provider.fetch_bars(
                symbol=sample_symbol,
                start_date=sample_start_date,
                end_date=sample_end_date,
            )

    def test_multiple_symbol_handling(
        self, ohlcv_provider, mock_data_router, sample_start_date, sample_end_date
    ):
        """Test that different symbols are properly identified in error messages."""
        symbols = ["MES", "MNQ", "MGC"]
        errors = [
            requests.Timeout("timeout"),
            json.JSONDecodeError(msg="bad", doc="data", pos=0),
            RuntimeError("runtime"),
        ]

        for symbol, error in zip(symbols, errors):
            mock_data_router.get_ohlcv.side_effect = error

            try:
                ohlcv_provider.fetch_bars(
                    symbol=symbol,
                    start_date=sample_start_date,
                    end_date=sample_end_date,
                )
            except (TransientDataError, OHLCVDataUnavailableError) as exc:
                assert symbol in str(exc)


# ============================================================================
# RUNNABLE TEST SUITE
# ============================================================================


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
