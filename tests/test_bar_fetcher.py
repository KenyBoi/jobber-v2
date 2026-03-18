"""Tests for backtester.bar_fetcher — TradeStationBarFetcher."""

from __future__ import annotations

from datetime import date, datetime, timezone
from unittest.mock import MagicMock, patch

import pytest
import requests

from ai-ml.backtester.bar_fetcher import (
    RateLimiter,
    TradeStationBarFetcher,
    _MAX_PAGES,
    resolve_front_month,
)


# ---------------------------------------------------------------------------
# Contract resolution
# ---------------------------------------------------------------------------


class TestResolveContract:
    """CME quarterly rollover resolution."""

    def test_q1_before_rollover(self):
        # Feb 1 → H (March) of same year
        assert resolve_front_month("MES", date(2026, 2, 1)) == "MESH26"

    def test_q1_after_rollover(self):
        # March 15 → M (June) since past rollover day 14
        assert resolve_front_month("MES", date(2026, 3, 15)) == "MESM26"

    def test_q1_on_rollover_day(self):
        # March 14 → still H (March), rollover is inclusive
        assert resolve_front_month("MES", date(2026, 3, 14)) == "MESH26"

    def test_q4_before_dec_rollover(self):
        # Dec 10 → Z (December) of same year
        assert resolve_front_month("MNQ", date(2025, 12, 10)) == "MNQZ25"

    def test_q4_after_dec_rollover(self):
        # Dec 15 → H (March) of NEXT year
        assert resolve_front_month("MNQ", date(2025, 12, 15)) == "MNQH26"

    def test_mid_year(self):
        # July 1 → U (September)
        assert resolve_front_month("MGC", date(2025, 7, 1)) == "MGCU25"

    def test_sep_after_rollover(self):
        # Sep 20 → Z (December)
        assert resolve_front_month("MCL", date(2025, 9, 20)) == "MCLZ25"

    def test_defaults_to_today(self):
        # Should not raise — just ensure it returns a valid string.
        result = resolve_front_month("MES")
        assert result.startswith("MES")
        assert len(result) >= 5


# ---------------------------------------------------------------------------
# Rate limiter
# ---------------------------------------------------------------------------


class TestRateLimiter:
    """Token bucket behaviour."""

    def test_immediate_acquire(self):
        limiter = RateLimiter(max_tokens=10, refill_rate=10.0)
        # Should not block — we have 10 tokens.
        limiter.acquire()
        # Internal state: 9 tokens left.

    def test_blocks_when_exhausted(self):
        # With 1 token and refill of 1000/sec, the second acquire should
        # succeed almost instantly but the bucket was genuinely empty.
        limiter = RateLimiter(max_tokens=1, refill_rate=1000.0)
        limiter.acquire()  # Consumes the 1 token.
        # Tokens are ~0 now, but refill_rate=1000/sec means 1ms refills it.
        limiter.acquire()  # Should succeed quickly without real delay.


# ---------------------------------------------------------------------------
# API response parsing
# ---------------------------------------------------------------------------


class TestBarParsing:
    """TradeStation bar dict → OHLCVBar."""

    def test_parse_standard_bar(self):
        raw = {
            "TimeStamp": "2025-06-15T10:00:00Z",
            "Open": 5000.25,
            "High": 5001.50,
            "Low": 4999.75,
            "Close": 5001.00,
            "TotalVolume": 1250,
        }
        bar = TradeStationBarFetcher._parse_bar(raw)
        assert bar is not None
        assert bar.open == 5000.25
        assert bar.close == 5001.00
        assert bar.volume == 1250.0
        assert bar.timestamp == datetime(2025, 6, 15, 10, 0, tzinfo=timezone.utc)

    def test_parse_missing_timestamp(self):
        raw = {"Open": 100, "High": 101, "Low": 99, "Close": 100}
        bar = TradeStationBarFetcher._parse_bar(raw)
        assert bar is None

    def test_parse_malformed_value(self):
        raw = {"TimeStamp": "2025-06-15T10:00:00Z", "Open": "not_a_number"}
        bar = TradeStationBarFetcher._parse_bar(raw)
        assert bar is None


# ---------------------------------------------------------------------------
# Fetcher integration (mocked HTTP)
# ---------------------------------------------------------------------------


def _make_mock_auth():
    auth = MagicMock()
    auth.get_access_token.return_value = "test-token-123"
    return auth


def _ts_response(bars: list[dict], next_token: str | None = None):
    """Build a mock Response matching TradeStation barcharts format."""
    resp = MagicMock(spec=requests.Response)
    resp.status_code = 200
    body = {"Bars": bars}
    if next_token:
        body["NextToken"] = next_token
    resp.json.return_value = body
    resp.raise_for_status = MagicMock()
    return resp


class TestFetchBars:
    """End-to-end fetch with mocked HTTP."""

    def test_single_page_fetch(self):
        session = MagicMock(spec=requests.Session)
        session.get.return_value = _ts_response([
            {"TimeStamp": "2025-06-15T10:00:00Z", "Open": 100, "High": 101,
             "Low": 99, "Close": 100, "TotalVolume": 500},
            {"TimeStamp": "2025-06-15T10:01:00Z", "Open": 100, "High": 102,
             "Low": 99, "Close": 101, "TotalVolume": 600},
        ])

        fetcher = TradeStationBarFetcher(
            _make_mock_auth(),
            session=session,
            rate_limiter=RateLimiter(max_tokens=100, refill_rate=100),
        )
        bars = fetcher.fetch_bars(
            "MES",
            date(2025, 6, 15),
            date(2025, 6, 15),
            auto_resolve=False,
        )
        assert len(bars) == 2
        assert bars[0].close == 100.0
        assert bars[1].close == 101.0

    def test_pagination(self):
        session = MagicMock(spec=requests.Session)
        # Page 1 returns a nextToken, page 2 returns no nextToken.
        session.get.side_effect = [
            _ts_response(
                [{"TimeStamp": "2025-06-15T10:00:00Z", "Open": 100, "High": 101,
                  "Low": 99, "Close": 100, "TotalVolume": 500}],
                next_token="page2-token",
            ),
            _ts_response(
                [{"TimeStamp": "2025-06-15T10:01:00Z", "Open": 100, "High": 102,
                  "Low": 99, "Close": 101, "TotalVolume": 600}],
            ),
        ]

        fetcher = TradeStationBarFetcher(
            _make_mock_auth(),
            session=session,
            rate_limiter=RateLimiter(max_tokens=100, refill_rate=100),
        )
        bars = fetcher.fetch_bars(
            "MES",
            date(2025, 6, 15),
            date(2025, 6, 15),
            auto_resolve=False,
        )
        assert len(bars) == 2
        assert session.get.call_count == 2

    def test_auto_resolve_applies(self):
        session = MagicMock(spec=requests.Session)
        session.get.return_value = _ts_response([])

        fetcher = TradeStationBarFetcher(
            _make_mock_auth(),
            session=session,
            rate_limiter=RateLimiter(max_tokens=100, refill_rate=100),
        )
        fetcher.fetch_bars("MES", date(2026, 2, 1), date(2026, 2, 1))

        # Should have resolved MES → MESH26.
        call_url = session.get.call_args[0][0]
        assert "MESH26" in call_url

    @patch("backtester.bar_fetcher.time.sleep")
    def test_retry_on_server_error(self, mock_sleep):
        session = MagicMock(spec=requests.Session)
        err_resp = MagicMock(spec=requests.Response)
        err_resp.status_code = 503
        err_resp.headers = {}

        ok_resp = _ts_response([
            {"TimeStamp": "2025-06-15T10:00:00Z", "Open": 100, "High": 101,
             "Low": 99, "Close": 100, "TotalVolume": 500},
        ])

        session.get.side_effect = [err_resp, ok_resp]

        fetcher = TradeStationBarFetcher(
            _make_mock_auth(),
            session=session,
            rate_limiter=RateLimiter(max_tokens=100, refill_rate=100),
            max_retries=3,
        )
        bars = fetcher.fetch_bars(
            "MES", date(2025, 6, 15), date(2025, 6, 15), auto_resolve=False
        )
        assert len(bars) == 1
        assert mock_sleep.called

    @patch("backtester.bar_fetcher.time.sleep")
    def test_raises_after_exhausted_retries(self, mock_sleep):
        session = MagicMock(spec=requests.Session)
        err_resp = MagicMock(spec=requests.Response)
        err_resp.status_code = 500
        err_resp.headers = {}
        session.get.return_value = err_resp

        fetcher = TradeStationBarFetcher(
            _make_mock_auth(),
            session=session,
            rate_limiter=RateLimiter(max_tokens=100, refill_rate=100),
            max_retries=2,
        )
        with pytest.raises(RuntimeError, match="after 2 retries"):
            fetcher.fetch_bars(
                "MES", date(2025, 6, 15), date(2025, 6, 15), auto_resolve=False
            )


# ---------------------------------------------------------------------------
# H1 — Pagination safety cap
# ---------------------------------------------------------------------------


class TestPaginationSafetyCap:
    """Verify _MAX_PAGES prevents runaway pagination loops."""

    def test_max_pages_constant_exists(self):
        assert _MAX_PAGES == 100

    def test_breaks_at_page_limit(self):
        """Pagination stops after _MAX_PAGES even if nextToken keeps coming."""
        session = MagicMock(spec=requests.Session)

        # Every response includes a nextToken, so pagination would loop forever
        # without the safety cap.
        bar_data = {
            "TimeStamp": "2025-06-15T10:00:00Z",
            "Open": 100, "High": 101, "Low": 99, "Close": 100,
            "TotalVolume": 500,
        }
        endless_resp = _ts_response([bar_data], next_token="keep-going")
        session.get.return_value = endless_resp

        fetcher = TradeStationBarFetcher(
            _make_mock_auth(),
            session=session,
            rate_limiter=RateLimiter(max_tokens=10000, refill_rate=10000),
        )
        bars = fetcher.fetch_bars(
            "MES", date(2025, 6, 15), date(2025, 6, 15), auto_resolve=False
        )

        # Should have stopped at _MAX_PAGES requests, not looped forever.
        assert session.get.call_count == _MAX_PAGES
        # Should still have collected bars from those pages.
        assert len(bars) == _MAX_PAGES


# ---------------------------------------------------------------------------
# M1 — Descriptive auth error messages
# ---------------------------------------------------------------------------


class TestAuthErrors:
    """HTTP 401/403 raise with descriptive logging (M1)."""

    @patch("backtester.bar_fetcher.time.sleep")
    def test_401_raises_http_error(self, mock_sleep):
        session = MagicMock(spec=requests.Session)
        auth_resp = MagicMock(spec=requests.Response)
        auth_resp.status_code = 401
        auth_resp.headers = {}
        auth_resp.raise_for_status.side_effect = requests.HTTPError(
            response=auth_resp
        )
        session.get.return_value = auth_resp

        fetcher = TradeStationBarFetcher(
            _make_mock_auth(),
            session=session,
            rate_limiter=RateLimiter(max_tokens=100, refill_rate=100),
            max_retries=1,
        )
        with pytest.raises(requests.HTTPError):
            fetcher.fetch_bars(
                "MES", date(2025, 6, 15), date(2025, 6, 15), auto_resolve=False
            )

    @patch("backtester.bar_fetcher.time.sleep")
    def test_403_raises_http_error(self, mock_sleep):
        session = MagicMock(spec=requests.Session)
        auth_resp = MagicMock(spec=requests.Response)
        auth_resp.status_code = 403
        auth_resp.headers = {}
        auth_resp.raise_for_status.side_effect = requests.HTTPError(
            response=auth_resp
        )
        session.get.return_value = auth_resp

        fetcher = TradeStationBarFetcher(
            _make_mock_auth(),
            session=session,
            rate_limiter=RateLimiter(max_tokens=100, refill_rate=100),
            max_retries=1,
        )
        with pytest.raises(requests.HTTPError):
            fetcher.fetch_bars(
                "MES", date(2025, 6, 15), date(2025, 6, 15), auto_resolve=False
            )


# ---------------------------------------------------------------------------
# M2 — Retry-After header parsing
# ---------------------------------------------------------------------------


class TestRetryAfterParsing:
    """Retry-After header safely handled when non-integer (M2)."""

    @patch("backtester.bar_fetcher.time.sleep")
    def test_rfc7231_date_header_falls_back_to_5(self, mock_sleep):
        """RFC 7231 date string in Retry-After should not crash."""
        session = MagicMock(spec=requests.Session)

        rate_resp = MagicMock(spec=requests.Response)
        rate_resp.status_code = 429
        rate_resp.headers = {"Retry-After": "Sun, 06 Nov 1994 08:49:37 GMT"}

        ok_resp = _ts_response([
            {"TimeStamp": "2025-06-15T10:00:00Z", "Open": 100, "High": 101,
             "Low": 99, "Close": 100, "TotalVolume": 500},
        ])
        session.get.side_effect = [rate_resp, ok_resp]

        fetcher = TradeStationBarFetcher(
            _make_mock_auth(),
            session=session,
            rate_limiter=RateLimiter(max_tokens=100, refill_rate=100),
            max_retries=3,
        )
        bars = fetcher.fetch_bars(
            "MES", date(2025, 6, 15), date(2025, 6, 15), auto_resolve=False
        )

        assert len(bars) == 1
        # Should have slept with fallback value 5.
        mock_sleep.assert_called_with(5)

    @patch("backtester.bar_fetcher.time.sleep")
    def test_integer_retry_after_still_works(self, mock_sleep):
        """Normal integer Retry-After header still parsed correctly."""
        session = MagicMock(spec=requests.Session)

        rate_resp = MagicMock(spec=requests.Response)
        rate_resp.status_code = 429
        rate_resp.headers = {"Retry-After": "10"}

        ok_resp = _ts_response([
            {"TimeStamp": "2025-06-15T10:00:00Z", "Open": 100, "High": 101,
             "Low": 99, "Close": 100, "TotalVolume": 500},
        ])
        session.get.side_effect = [rate_resp, ok_resp]

        fetcher = TradeStationBarFetcher(
            _make_mock_auth(),
            session=session,
            rate_limiter=RateLimiter(max_tokens=100, refill_rate=100),
            max_retries=3,
        )
        bars = fetcher.fetch_bars(
            "MES", date(2025, 6, 15), date(2025, 6, 15), auto_resolve=False
        )
        assert len(bars) == 1
        mock_sleep.assert_called_with(10)


# ---------------------------------------------------------------------------
# L1 — Session cleanup (close + context manager)
# ---------------------------------------------------------------------------


class TestSessionCleanup:
    """TradeStationBarFetcher supports close() and context manager (L1)."""

    def test_close_calls_session_close(self):
        session = MagicMock(spec=requests.Session)
        fetcher = TradeStationBarFetcher(
            _make_mock_auth(),
            session=session,
            rate_limiter=RateLimiter(max_tokens=100, refill_rate=100),
        )
        fetcher.close()
        session.close.assert_called_once()

    def test_context_manager_calls_close(self):
        session = MagicMock(spec=requests.Session)
        with TradeStationBarFetcher(
            _make_mock_auth(),
            session=session,
            rate_limiter=RateLimiter(max_tokens=100, refill_rate=100),
        ) as fetcher:
            assert fetcher is not None
        session.close.assert_called_once()

    def test_context_manager_calls_close_on_exception(self):
        session = MagicMock(spec=requests.Session)
        with pytest.raises(ValueError):
            with TradeStationBarFetcher(
                _make_mock_auth(),
                session=session,
                rate_limiter=RateLimiter(max_tokens=100, refill_rate=100),
            ):
                raise ValueError("test")
        session.close.assert_called_once()


# ---------------------------------------------------------------------------
# L3 — Reject bars with missing OHLCV fields
# ---------------------------------------------------------------------------


class TestBarFieldValidation:
    """Bars with missing required OHLCV price fields are rejected (L3)."""

    def test_missing_open_returns_none(self):
        raw = {
            "TimeStamp": "2025-06-15T10:00:00Z",
            "High": 101, "Low": 99, "Close": 100, "TotalVolume": 500,
        }
        assert TradeStationBarFetcher._parse_bar(raw) is None

    def test_missing_high_returns_none(self):
        raw = {
            "TimeStamp": "2025-06-15T10:00:00Z",
            "Open": 100, "Low": 99, "Close": 100, "TotalVolume": 500,
        }
        assert TradeStationBarFetcher._parse_bar(raw) is None

    def test_missing_low_returns_none(self):
        raw = {
            "TimeStamp": "2025-06-15T10:00:00Z",
            "Open": 100, "High": 101, "Close": 100, "TotalVolume": 500,
        }
        assert TradeStationBarFetcher._parse_bar(raw) is None

    def test_missing_close_returns_none(self):
        raw = {
            "TimeStamp": "2025-06-15T10:00:00Z",
            "Open": 100, "High": 101, "Low": 99, "TotalVolume": 500,
        }
        assert TradeStationBarFetcher._parse_bar(raw) is None

    def test_missing_volume_defaults_to_zero(self):
        """Volume is optional — should default to 0, not reject the bar."""
        raw = {
            "TimeStamp": "2025-06-15T10:00:00Z",
            "Open": 100, "High": 101, "Low": 99, "Close": 100,
        }
        bar = TradeStationBarFetcher._parse_bar(raw)
        assert bar is not None
        assert bar.volume == 0.0

    def test_lowercase_field_names_accepted(self):
        """TradeStation sometimes uses lowercase field names."""
        raw = {
            "TimeStamp": "2025-06-15T10:00:00Z",
            "open": 100, "high": 101, "low": 99, "close": 100,
            "volume": 500,
        }
        bar = TradeStationBarFetcher._parse_bar(raw)
        assert bar is not None
        assert bar.open == 100.0
        assert bar.volume == 500.0

    def test_all_ohlcv_fields_present_accepted(self):
        """Full bar with all fields should parse successfully."""
        raw = {
            "TimeStamp": "2025-06-15T10:00:00Z",
            "Open": 100.5, "High": 101.5, "Low": 99.5, "Close": 100.0,
            "TotalVolume": 1250,
        }
        bar = TradeStationBarFetcher._parse_bar(raw)
        assert bar is not None
        assert bar.open == 100.5
        assert bar.high == 101.5
        assert bar.low == 99.5
        assert bar.close == 100.0
        assert bar.volume == 1250.0
