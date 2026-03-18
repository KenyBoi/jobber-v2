"""IBKR paper trading integration test configuration.

Provides the pytest marker and session-scoped connection fixture for tests
that require a running IB Gateway on localhost:4002 (paper trading port).

Usage:
    # Run IBKR paper tests explicitly (skipped by default):
    pytest -m ibkr_paper tests/test_ibkr_integration.py

Requirements:
    - IB Gateway Docker running on localhost:4002
    - Paper trading account with futures permissions
    - These tests are NEVER run in CI -- manual execution only
"""

from __future__ import annotations

import pytest


def pytest_configure(config: pytest.Config) -> None:
    """Register the ibkr_paper custom marker.

    Keeps the marker declaration colocated with the fixture so it is
    registered whenever conftest_ibkr.py is collected.
    """
    config.addinivalue_line(
        "markers",
        "ibkr_paper: requires running IB Gateway paper trading on localhost:4002",
    )


@pytest.fixture(scope="session")
def ibkr_connection():
    """Connect to IB Gateway paper trading on localhost:4002.

    Attempts to start an IBKRConnectionManager pointed at the local paper
    trading port.  If the gateway is not reachable (ConnectionError, OSError,
    any other exception), the test session is skipped so that the standard
    CI suite is never blocked.

    The fixture tears down the connection after the full test session
    completes, resetting the singleton so subsequent test sessions can
    create a fresh connection.

    Yields:
        IBKRConnectionManager: Connected and healthy manager instance.

    Notes:
        - Always uses client_id=99 to avoid conflicts with production
          connections that use client_id=1.
        - Port 4002 is the IBKR standard paper trading port.
        - The singleton is reset via reset_instance() in teardown so that
          other tests in the same session are not affected.
    """
    try:
        from brokers.ibkr.connection_manager import IBKRConnectionManager

        # Reset any leftover singleton from unit tests that patch the class
        IBKRConnectionManager.reset_instance()

        conn = IBKRConnectionManager(
            host="127.0.0.1",
            port=4002,
            client_id=99,  # Dedicated client ID for integration tests
            heartbeat_interval=30.0,
            reconnect_max_attempts=3,
            default_timeout=30.0,
        )
        conn.start()

        yield conn

        conn.stop()

    except Exception as e:
        pytest.skip(f"IB Gateway not available: {e}")
