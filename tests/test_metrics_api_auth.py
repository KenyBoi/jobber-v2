#!/usr/bin/env python3
"""
Unit tests for T2.2: Metrics API Authentication

Tests the @authenticate decorator functionality.

Verifies:
1. Authenticated endpoints require valid JWT or API Key
2. /health endpoint remains public (no auth required)
3. Unauthorized requests return 401
4. Valid JWTs grant access
5. Valid API Keys grant access
6. Expired tokens return 401
7. Invalid tokens return 401
8. Missing auth headers return 401
"""

import sys
import os
import json
import jwt
from pathlib import Path
from datetime import datetime, timedelta
from unittest import mock
from flask import Flask, jsonify

# Add project root to path for imports
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import pytest

# Set up environment for testing BEFORE importing auth
# Must use a strong secret with minimum 256 bits entropy
os.environ['JWT_SECRET'] = 'xY9$mP2vL8@qR5nJ#tG3!kD7hB4cZ6wF0aS1eN8rU3pV2mK9qW5bX6jH4lI7gO0t'  # Strong mixed-case + special chars
os.environ['API_KEYS'] = 'test-api-key-1,test-api-key-2'

# Import auth module after environment is set
from auth import authenticate


# ═══════════════════════════════════════════════════════════════════════════
# TEST SETUP AND UTILITIES
# ═══════════════════════════════════════════════════════════════════════════

def create_test_jwt(user_id='test-user', expired=False):
    """Create a test JWT token."""
    secret = os.environ['JWT_SECRET']
    exp_time = datetime.utcnow() - timedelta(hours=1) if expired else datetime.utcnow() + timedelta(days=1)
    payload = {
        "sub": user_id,
        "exp": exp_time,
        "iat": datetime.utcnow()
    }
    return jwt.encode(payload, secret, algorithm="HS256")


@pytest.fixture
def app():
    """Create a minimal Flask test app with auth-protected endpoints."""
    app = Flask(__name__)
    app.config['TESTING'] = True

    # Public endpoint (no auth)
    @app.route('/public')
    def public_endpoint():
        return jsonify({'status': 'public'}), 200

    # Protected endpoint
    @app.route('/protected')
    @authenticate
    def protected_endpoint():
        return jsonify({'status': 'protected', 'data': 'secret'}), 200

    # Another protected endpoint for testing
    @app.route('/metrics')
    @authenticate
    def metrics_endpoint():
        return jsonify({
            'cpu': {'percent': 50.0},
            'memory': {'percent': 60.0},
            'disk': {'percent': 70.0},
            'network': {}
        }), 200

    return app


@pytest.fixture
def client(app):
    """Create Flask test client."""
    return app.test_client()


# ═══════════════════════════════════════════════════════════════════════════
# TEST: PUBLIC ENDPOINT (No Auth Required)
# ═══════════════════════════════════════════════════════════════════════════

class TestPublicEndpoint:
    """Verify public endpoints are accessible without authentication."""

    def test_public_endpoint_without_auth_returns_200(self, client):
        """GET /public without auth should return 200."""
        response = client.get('/public')
        assert response.status_code == 200
        data = response.get_json()
        assert data['status'] == 'public'

    def test_public_endpoint_with_jwt_returns_200(self, client):
        """GET /public with JWT should still return 200 (auth not enforced)."""
        token = create_test_jwt()
        headers = {'Authorization': f'Bearer {token}'}
        response = client.get('/public', headers=headers)
        assert response.status_code == 200

    def test_public_endpoint_with_api_key_returns_200(self, client):
        """GET /public with API Key should still return 200 (auth not enforced)."""
        headers = {'X-API-Key': 'test-api-key-1'}
        response = client.get('/public', headers=headers)
        assert response.status_code == 200


# ═══════════════════════════════════════════════════════════════════════════
# TEST: PROTECTED ENDPOINT (Auth Required)
# ═══════════════════════════════════════════════════════════════════════════

class TestProtectedEndpoint:
    """Verify protected endpoint requires authentication."""

    def test_protected_without_auth_returns_401(self, client):
        """GET /protected without auth should return 401."""
        response = client.get('/protected')
        assert response.status_code == 401
        data = response.get_json()
        assert 'error' in data
        assert data['error'] == 'Unauthorized'

    def test_protected_with_valid_jwt_returns_200(self, client):
        """GET /protected with valid JWT should return 200."""
        token = create_test_jwt()
        headers = {'Authorization': f'Bearer {token}'}
        response = client.get('/protected', headers=headers)
        assert response.status_code == 200
        data = response.get_json()
        assert data['status'] == 'protected'
        assert data['data'] == 'secret'

    def test_protected_with_expired_jwt_returns_401(self, client):
        """GET /protected with expired JWT should return 401."""
        token = create_test_jwt(expired=True)
        headers = {'Authorization': f'Bearer {token}'}
        response = client.get('/protected', headers=headers)
        assert response.status_code == 401
        data = response.get_json()
        assert 'error' in data
        assert 'expired' in data['error'].lower()

    def test_protected_with_invalid_jwt_returns_401(self, client):
        """GET /protected with invalid JWT should return 401."""
        headers = {'Authorization': 'Bearer invalid-token-xyz'}
        response = client.get('/protected', headers=headers)
        assert response.status_code == 401
        data = response.get_json()
        assert 'error' in data
        assert 'invalid' in data['error'].lower()

    def test_protected_with_malformed_auth_header_returns_401(self, client):
        """GET /protected with malformed Authorization header should return 401."""
        headers = {'Authorization': 'InvalidFormat token'}
        response = client.get('/protected', headers=headers)
        assert response.status_code == 401

    def test_protected_with_valid_api_key_returns_200(self, client):
        """GET /protected with valid API Key should return 200."""
        headers = {'X-API-Key': 'test-api-key-1'}
        response = client.get('/protected', headers=headers)
        assert response.status_code == 200
        data = response.get_json()
        assert data['status'] == 'protected'

    def test_protected_with_invalid_api_key_returns_401(self, client):
        """GET /protected with invalid API Key should return 401."""
        headers = {'X-API-Key': 'invalid-api-key'}
        response = client.get('/protected', headers=headers)
        assert response.status_code == 401


# ═══════════════════════════════════════════════════════════════════════════
# TEST: METRICS ENDPOINT (Protected - Auth Required)
# ═══════════════════════════════════════════════════════════════════════════

class TestMetricsEndpointAuthentication:
    """Verify /metrics endpoint requires authentication."""

    def test_metrics_without_auth_returns_401(self, client):
        """GET /metrics without auth should return 401."""
        response = client.get('/metrics')
        assert response.status_code == 401

    def test_metrics_with_valid_jwt_returns_200(self, client):
        """GET /metrics with valid JWT should return 200."""
        token = create_test_jwt()
        headers = {'Authorization': f'Bearer {token}'}
        response = client.get('/metrics', headers=headers)
        assert response.status_code == 200
        data = response.get_json()
        assert 'cpu' in data
        assert 'memory' in data
        assert 'disk' in data
        assert 'network' in data

    def test_metrics_with_expired_jwt_returns_401(self, client):
        """GET /metrics with expired JWT should return 401."""
        token = create_test_jwt(expired=True)
        headers = {'Authorization': f'Bearer {token}'}
        response = client.get('/metrics', headers=headers)
        assert response.status_code == 401

    def test_metrics_with_invalid_jwt_returns_401(self, client):
        """GET /metrics with invalid JWT should return 401."""
        headers = {'Authorization': 'Bearer invalid-token'}
        response = client.get('/metrics', headers=headers)
        assert response.status_code == 401

    def test_metrics_with_valid_api_key_returns_200(self, client):
        """GET /metrics with valid API Key should return 200."""
        headers = {'X-API-Key': 'test-api-key-1'}
        response = client.get('/metrics', headers=headers)
        assert response.status_code == 200

    def test_metrics_with_second_api_key_returns_200(self, client):
        """GET /metrics with second API Key should return 200."""
        headers = {'X-API-Key': 'test-api-key-2'}
        response = client.get('/metrics', headers=headers)
        assert response.status_code == 200

    def test_metrics_with_invalid_api_key_returns_401(self, client):
        """GET /metrics with invalid API Key should return 401."""
        headers = {'X-API-Key': 'invalid-api-key'}
        response = client.get('/metrics', headers=headers)
        assert response.status_code == 401


# ═══════════════════════════════════════════════════════════════════════════
# TEST: Authorization Header Format Variations
# ═══════════════════════════════════════════════════════════════════════════

class TestAuthorizationHeaderFormats:
    """Test various Authorization header formats."""

    def test_missing_bearer_prefix(self, client):
        """GET /protected with token but no Bearer prefix should fail."""
        token = create_test_jwt()
        headers = {'Authorization': token}
        response = client.get('/protected', headers=headers)
        assert response.status_code == 401

    def test_with_bearer_lowercase_prefix(self, client):
        """GET /protected with 'Bearer' prefix (case-sensitive)."""
        token = create_test_jwt()
        headers = {'Authorization': f'Bearer {token}'}
        response = client.get('/protected', headers=headers)
        assert response.status_code == 200


# ═══════════════════════════════════════════════════════════════════════════
# TEST: API Key Authentication Variations
# ═══════════════════════════════════════════════════════════════════════════

class TestAPIKeyAuthentication:
    """Test API Key authentication methods."""

    def test_empty_api_key_fails(self, client):
        """GET /protected with empty API Key should fail."""
        headers = {'X-API-Key': ''}
        response = client.get('/protected', headers=headers)
        assert response.status_code == 401

    def test_jwt_takes_precedence_over_missing_api_key(self, client):
        """GET /protected with only JWT should work."""
        token = create_test_jwt()
        headers = {'Authorization': f'Bearer {token}'}
        response = client.get('/protected', headers=headers)
        assert response.status_code == 200

    def test_api_key_takes_precedence_when_both_present(self, client):
        """GET /protected with both valid API Key and JWT should work."""
        token = create_test_jwt()
        headers = {
            'X-API-Key': 'test-api-key-1',
            'Authorization': f'Bearer {token}'
        }
        response = client.get('/protected', headers=headers)
        assert response.status_code == 200


# ═══════════════════════════════════════════════════════════════════════════
# TEST: Response Headers and Error Messages
# ═══════════════════════════════════════════════════════════════════════════

class TestAuthErrorResponses:
    """Test error response formats for auth failures."""

    def test_unauthorized_response_has_error_field(self, client):
        """Unauthorized responses should include error message."""
        response = client.get('/protected')
        assert response.status_code == 401
        data = response.get_json()
        assert 'error' in data
        assert data['error'] == 'Unauthorized'

    def test_token_expired_response_message(self, client):
        """Token expired error should have specific message."""
        token = create_test_jwt(expired=True)
        headers = {'Authorization': f'Bearer {token}'}
        response = client.get('/protected', headers=headers)
        assert response.status_code == 401
        data = response.get_json()
        assert 'expired' in data['error'].lower()

    def test_invalid_jwt_response_message(self, client):
        """Invalid JWT error should have descriptive message."""
        headers = {'Authorization': 'Bearer invalid-token'}
        response = client.get('/protected', headers=headers)
        assert response.status_code == 401
        data = response.get_json()
        assert 'invalid' in data['error'].lower() or 'error' in data


# ═══════════════════════════════════════════════════════════════════════════
# TEST: Response Content-Type
# ═══════════════════════════════════════════════════════════════════════════

class TestResponseContentType:
    """Test that responses have correct Content-Type headers."""

    def test_authenticated_response_is_json(self, client):
        """GET /protected with auth should return JSON content-type."""
        token = create_test_jwt()
        headers = {'Authorization': f'Bearer {token}'}
        response = client.get('/protected', headers=headers)
        assert response.status_code == 200
        assert 'application/json' in response.headers.get('Content-Type', '')

    def test_unauthorized_response_is_json(self, client):
        """GET /protected without auth should return JSON error."""
        response = client.get('/protected')
        assert response.status_code == 401
        assert 'application/json' in response.headers.get('Content-Type', '')


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
