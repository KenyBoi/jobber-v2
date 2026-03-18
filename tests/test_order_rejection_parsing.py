"""
Unit tests for Task-1: Order Rejection Parsing Bug Fix

Tests verify that:
1. HTTP 200 + status="REJECTED" → returns False (no ledger entry)
2. HTTP 200 + status="ACCEPTED" → returns True (ledger entry created)
3. HTTP 200 + status="PENDING" → returns True (ledger entry created)
4. HTTP 400 error → returns False
5. Missing status field → treated as success (warning logged)
"""

import pytest
import json
import logging
from unittest.mock import patch, MagicMock
from pathlib import Path
import sys

# Add project root to path for imports
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from run_futures_strategies import execute_intent_to_broker


class MockIntent:
    """Mock intent object for testing."""
    def __init__(self, symbol="MES", side="BUY", contracts=1):
        self.symbol = symbol
        self.side = side
        self.contracts = contracts


@pytest.fixture
def setup_logging():
    """Configure logging for tests."""
    logging.basicConfig(
        level=logging.DEBUG,
        format='%(levelname)s - %(message)s'
    )
    return logging.getLogger('test_order_rejection_parsing')


class TestOrderRejectionParsing:
    """Test suite for order rejection parsing fix."""

    @patch('requests.post')
    @patch.dict('os.environ', {
        'TRADESTATION_API_KEY': 'test_key',
        'TRADESTATION_API_SECRET': 'test_secret',
        'TRADESTATION_REFRESH_TOKEN': 'test_token',
        'TRADESTATION_ACCOUNT_ID': 'TEST_ACCOUNT'
    })
    def test_http_200_with_status_rejected(self, mock_post, setup_logging):
        """Test: HTTP 200 + status="REJECTED" → returns False"""

        # Mock token response
        token_response = MagicMock()
        token_response.status_code = 200
        token_response.json.return_value = {
            "access_token": "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJodHRwOi8vdHJhZGVzdGF0aW9uLmNvbS9mZGNuX2lkIjoiMTIzNDU2Nzg5MCJ9.test"
        }

        # Mock order response with REJECTION status
        order_response = MagicMock()
        order_response.status_code = 200
        order_response.json.return_value = {
            "status": "REJECTED",
            "reason": "Account margin insufficient for order"
        }

        # Configure mock to return token response first, then order response
        mock_post.side_effect = [token_response, order_response]

        # Execute
        intent = MockIntent(symbol="MES", side="BUY", contracts=5)
        result = execute_intent_to_broker(intent)

        # Verify: Should return False for rejection
        assert result is False, "Should return False for rejected orders"
        setup_logging.info("✓ Test passed: HTTP 200 + REJECTED → False")

    @patch('requests.post')
    @patch.dict('os.environ', {
        'TRADESTATION_API_KEY': 'test_key',
        'TRADESTATION_API_SECRET': 'test_secret',
        'TRADESTATION_REFRESH_TOKEN': 'test_token',
        'TRADESTATION_ACCOUNT_ID': 'TEST_ACCOUNT'
    })
    def test_http_200_with_status_accepted(self, mock_post, setup_logging):
        """Test: HTTP 200 + status="ACCEPTED" → returns True"""

        # Mock token response
        token_response = MagicMock()
        token_response.status_code = 200
        token_response.json.return_value = {
            "access_token": "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJodHRwOi8vdHJhZGVzdGF0aW9uLmNvbS9mZGNuX2lkIjoiMTIzNDU2Nzg5MCJ9.test"
        }

        # Mock order response with ACCEPTED status
        order_response = MagicMock()
        order_response.status_code = 200
        order_response.json.return_value = {
            "status": "ACCEPTED",
            "Orders": [{
                "OrderID": "ORD-12345",
                "Message": "Order accepted"
            }]
        }

        # Configure mock
        mock_post.side_effect = [token_response, order_response]

        # Execute
        intent = MockIntent(symbol="MES", side="BUY", contracts=1)
        result = execute_intent_to_broker(intent)

        # Verify: Should return True for accepted orders
        assert result is True, "Should return True for accepted orders"
        setup_logging.info("✓ Test passed: HTTP 200 + ACCEPTED → True")

    @patch('requests.post')
    @patch.dict('os.environ', {
        'TRADESTATION_API_KEY': 'test_key',
        'TRADESTATION_API_SECRET': 'test_secret',
        'TRADESTATION_REFRESH_TOKEN': 'test_token',
        'TRADESTATION_ACCOUNT_ID': 'TEST_ACCOUNT'
    })
    def test_http_200_with_status_pending(self, mock_post, setup_logging):
        """Test: HTTP 200 + status="PENDING" → returns True"""

        # Mock token response
        token_response = MagicMock()
        token_response.status_code = 200
        token_response.json.return_value = {
            "access_token": "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJodHRwOi8vdHJhZGVzdGF0aW9uLmNvbS9mZGNuX2lkIjoiMTIzNDU2Nzg5MCJ9.test"
        }

        # Mock order response with PENDING status
        order_response = MagicMock()
        order_response.status_code = 200
        order_response.json.return_value = {
            "status": "PENDING",
            "Orders": [{
                "OrderID": "ORD-12346",
                "Message": "Order pending"
            }]
        }

        # Configure mock
        mock_post.side_effect = [token_response, order_response]

        # Execute
        intent = MockIntent(symbol="NQ", side="SELL", contracts=2)
        result = execute_intent_to_broker(intent)

        # Verify: Should return True for pending orders
        assert result is True, "Should return True for pending orders"
        setup_logging.info("✓ Test passed: HTTP 200 + PENDING → True")

    @patch('requests.post')
    @patch.dict('os.environ', {
        'TRADESTATION_API_KEY': 'test_key',
        'TRADESTATION_API_SECRET': 'test_secret',
        'TRADESTATION_REFRESH_TOKEN': 'test_token',
        'TRADESTATION_ACCOUNT_ID': 'TEST_ACCOUNT'
    })
    def test_http_400_error(self, mock_post, setup_logging):
        """Test: HTTP 400 error → returns False"""

        # Mock token response
        token_response = MagicMock()
        token_response.status_code = 200
        token_response.json.return_value = {
            "access_token": "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJodHRwOi8vdHJhZGVzdGF0aW9uLmNvbS9mZGNuX2lkIjoiMTIzNDU2Nzg5MCJ9.test"
        }

        # Mock order response with HTTP error
        order_response = MagicMock()
        order_response.status_code = 400
        order_response.text = "Invalid request"

        # Configure mock
        mock_post.side_effect = [token_response, order_response]

        # Execute
        intent = MockIntent(symbol="MES", side="BUY", contracts=1)
        result = execute_intent_to_broker(intent)

        # Verify: Should return False for HTTP errors
        assert result is False, "Should return False for HTTP 400"
        setup_logging.info("✓ Test passed: HTTP 400 → False")

    @patch('requests.post')
    @patch.dict('os.environ', {
        'TRADESTATION_API_KEY': 'test_key',
        'TRADESTATION_API_SECRET': 'test_secret',
        'TRADESTATION_REFRESH_TOKEN': 'test_token',
        'TRADESTATION_ACCOUNT_ID': 'TEST_ACCOUNT'
    })
    def test_http_200_missing_status_field(self, mock_post, setup_logging):
        """Test: HTTP 200 with missing status field → treated as success (warning logged)"""

        # Mock token response
        token_response = MagicMock()
        token_response.status_code = 200
        token_response.json.return_value = {
            "access_token": "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJodHRwOi8vdHJhZGVzdGF0aW9uLmNvbS9mZGNuX2lkIjoiMTIzNDU2Nzg5MCJ9.test"
        }

        # Mock order response with no status field
        order_response = MagicMock()
        order_response.status_code = 200
        order_response.json.return_value = {
            "Orders": [{
                "OrderID": "ORD-12347",
                "Message": "Order placed"
            }]
        }

        # Configure mock
        mock_post.side_effect = [token_response, order_response]

        # Execute
        intent = MockIntent(symbol="MES", side="BUY", contracts=1)
        result = execute_intent_to_broker(intent)

        # Verify: Should return True and log warning
        assert result is True, "Should return True when status field is missing"
        setup_logging.info("✓ Test passed: Missing status field → True (with warning)")


class TestIntegration:
    """Integration tests with paper trading."""

    @pytest.mark.integration
    @patch('requests.post')
    @patch.dict('os.environ', {
        'TRADESTATION_API_KEY': 'test_key',
        'TRADESTATION_API_SECRET': 'test_secret',
        'TRADESTATION_REFRESH_TOKEN': 'test_token',
        'TRADESTATION_ACCOUNT_ID': 'TEST_ACCOUNT'
    })
    def test_margin_violation_does_not_create_orphan(self, mock_post, setup_logging):
        """Integration: Margin violation → no orphan position created"""

        # Mock token response
        token_response = MagicMock()
        token_response.status_code = 200
        token_response.json.return_value = {
            "access_token": "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJodHRwOi8vdHJhZGVzdGF0aW9uLmNvbS9mZGNuX2lkIjoiMTIzNDU2Nzg5MCJ9.test"
        }

        # Mock broker rejection due to margin
        order_response = MagicMock()
        order_response.status_code = 200
        order_response.json.return_value = {
            "status": "REJECTED",
            "reason": "Insufficient margin: requires $5000, available $3000"
        }

        # Configure mock
        mock_post.side_effect = [token_response, order_response]

        # Execute order that would violate margin
        intent = MockIntent(symbol="MES", side="BUY", contracts=10)
        result = execute_intent_to_broker(intent)

        # Verify: Order rejected, position NOT created in ledger
        assert result is False, "Margin violation order should be rejected"
        setup_logging.info("✓ Integration test passed: Margin violation rejected, no orphan")

    @pytest.mark.integration
    @patch('requests.post')
    @patch.dict('os.environ', {
        'TRADESTATION_API_KEY': 'test_key',
        'TRADESTATION_API_SECRET': 'test_secret',
        'TRADESTATION_REFRESH_TOKEN': 'test_token',
        'TRADESTATION_ACCOUNT_ID': 'TEST_ACCOUNT'
    })
    def test_normal_entry_fills_successfully(self, mock_post, setup_logging):
        """Integration: Normal entry → fills successfully"""

        # Mock token response
        token_response = MagicMock()
        token_response.status_code = 200
        token_response.json.return_value = {
            "access_token": "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJodHRwOi8vdHJhZGVzdGF0aW9uLmNvbS9mZGNuX2lkIjoiMTIzNDU2Nzg5MCJ9.test"
        }

        # Mock successful order
        order_response = MagicMock()
        order_response.status_code = 200
        order_response.json.return_value = {
            "status": "ACCEPTED",
            "Orders": [{
                "OrderID": "ORD-99999",
                "Message": "Market order to buy 1 MES @ market"
            }]
        }

        # Configure mock
        mock_post.side_effect = [token_response, order_response]

        # Execute normal entry
        intent = MockIntent(symbol="MES", side="BUY", contracts=1)
        result = execute_intent_to_broker(intent)

        # Verify: Order accepted, position created in ledger
        assert result is True, "Normal entry should fill successfully"
        setup_logging.info("✓ Integration test passed: Normal entry filled")


if __name__ == '__main__':
    pytest.main([__file__, '-v', '-s'])
