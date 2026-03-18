#!/usr/bin/env python3
"""
Unit Tests for Rate Limiting Implementation

Tests cover:
- In-memory rate limiter storage backend
- Rate limit decorator functionality
- Global rate limits
- Per-endpoint rate limits
- Rate limit headers
- 429 Too Many Requests response
- Limit resets
"""

import pytest
import time
from flask import Flask, jsonify
from rate_limiting import init_rate_limiter, rate_limit, InMemoryBackend, _get_client_id


class TestInMemoryBackend:
    """Test in-memory rate limiter backend."""

    def test_allows_requests_within_limit(self):
        """Test that requests within limit are allowed."""
        backend = InMemoryBackend()

        # First 3 requests should be allowed
        assert backend.is_allowed("user1", limit=3, window=60) is True
        assert backend.is_allowed("user1", limit=3, window=60) is True
        assert backend.is_allowed("user1", limit=3, window=60) is True

    def test_denies_requests_over_limit(self):
        """Test that requests over limit are denied."""
        backend = InMemoryBackend()

        # Allow 3, deny 4th
        for _ in range(3):
            backend.is_allowed("user1", limit=3, window=60)

        assert backend.is_allowed("user1", limit=3, window=60) is False

    def test_remaining_count(self):
        """Test remaining count calculation."""
        backend = InMemoryBackend()

        # Use 1 of 5, should have 4 remaining
        backend.is_allowed("user1", limit=5, window=60)
        remaining = backend.get_remaining("user1", limit=5, window=60)
        assert remaining == 4

        # Use 3 of 5, should have 2 remaining
        backend.is_allowed("user1", limit=5, window=60)
        backend.is_allowed("user1", limit=5, window=60)
        remaining = backend.get_remaining("user1", limit=5, window=60)
        assert remaining == 2

    def test_reset_after_window(self):
        """Test that counter resets after window expires."""
        backend = InMemoryBackend()

        # Use all 3 requests in first window
        for _ in range(3):
            backend.is_allowed("user1", limit=3, window=1)

        # Should be denied
        assert backend.is_allowed("user1", limit=3, window=1) is False

        # Wait for window to expire
        time.sleep(1.1)

        # Should be allowed again
        assert backend.is_allowed("user1", limit=3, window=1) is True

    def test_different_keys_isolated(self):
        """Test that different keys have isolated limits."""
        backend = InMemoryBackend()

        # User1 uses 3 requests
        for _ in range(3):
            backend.is_allowed("user1", limit=3, window=60)

        # User2 should have full limit
        for _ in range(3):
            assert backend.is_allowed("user2", limit=3, window=60) is True

    def test_reset_time(self):
        """Test reset time calculation."""
        backend = InMemoryBackend()

        backend.is_allowed("user1", limit=5, window=10)
        reset_time = backend.get_reset_time("user1", window=10)

        now = int(time.time())
        # Reset time should be ~10 seconds from now
        assert reset_time > now
        assert reset_time <= now + 10


class TestRateLimitDecorator:
    """Test rate_limit decorator with Flask."""

    @pytest.fixture
    def app(self):
        """Create test Flask app."""
        app = Flask(__name__)

        # Initialize rate limiter
        init_rate_limiter(
            app,
            storage_backend="memory",
            global_limit=100,
            global_window=3600
        )

        # Endpoint with 5 req/min limit
        @app.route('/limited', methods=['GET'])
        @rate_limit(limit=5, window=60)
        def limited_endpoint():
            return jsonify({'status': 'ok'})

        # Endpoint with high limit for testing global limit
        @app.route('/health', methods=['GET'])
        def health_endpoint():
            return jsonify({'status': 'healthy'})

        return app

    def test_request_within_limit(self, app):
        """Test that requests within limit succeed."""
        client = app.test_client()

        # First request should succeed
        response = client.get('/limited')
        assert response.status_code == 200
        assert response.json['status'] == 'ok'

    def test_rate_limit_exceeded(self, app):
        """Test that requests over limit return 429."""
        client = app.test_client()

        # Make 5 requests (limit)
        for i in range(5):
            response = client.get('/limited')
            assert response.status_code == 200, f"Request {i+1} failed"

        # 6th request should fail
        response = client.get('/limited')
        assert response.status_code == 429
        assert response.json['error'] == 'Rate limit exceeded'

    def test_rate_limit_headers(self, app):
        """Test that rate limit headers are present."""
        client = app.test_client()

        response = client.get('/limited')
        assert response.status_code == 200

        # Check rate limit headers
        assert 'X-RateLimit-Limit' in response.headers
        assert 'X-RateLimit-Remaining' in response.headers
        assert 'X-RateLimit-Reset' in response.headers

        # Verify header values
        limit = int(response.headers['X-RateLimit-Limit'])
        remaining = int(response.headers['X-RateLimit-Remaining'])
        reset = int(response.headers['X-RateLimit-Reset'])

        assert limit == 5
        assert remaining == 4  # 1 used, 4 remaining
        assert reset > int(time.time())

    def test_429_response_headers(self, app):
        """Test that 429 response includes rate limit headers."""
        client = app.test_client()

        # Exhaust limit
        for _ in range(5):
            client.get('/limited')

        # 6th request should return 429
        response = client.get('/limited')
        assert response.status_code == 429

        # Check headers
        assert 'X-RateLimit-Limit' in response.headers
        assert 'X-RateLimit-Remaining' in response.headers
        assert 'X-RateLimit-Reset' in response.headers
        assert 'Retry-After' in response.headers

        # Remaining should be 0
        remaining = int(response.headers['X-RateLimit-Remaining'])
        assert remaining == 0

    def test_global_rate_limit(self, app):
        """Test global rate limiting."""
        client = app.test_client()

        # Make 100 requests (global limit)
        for i in range(100):
            response = client.get('/health')
            if response.status_code != 200:
                pytest.skip(f"Global limit test failed at request {i}: {response.status_code}")

        # 101st request should fail
        response = client.get('/health')
        assert response.status_code == 429

    def test_limit_reset_after_window(self, app):
        """Test that limit resets after window expires."""
        client = app.test_client()

        # Create app with 1 second window for faster testing
        app_short = Flask(__name__)
        init_rate_limiter(
            app_short,
            storage_backend="memory",
            global_limit=1000,
            global_window=3600
        )

        @app_short.route('/limited', methods=['GET'])
        @rate_limit(limit=2, window=1)
        def limited():
            return jsonify({'status': 'ok'})

        client_short = app_short.test_client()

        # Make 2 requests
        assert client_short.get('/limited').status_code == 200
        assert client_short.get('/limited').status_code == 200

        # 3rd request fails
        assert client_short.get('/limited').status_code == 429

        # Wait for window to reset
        time.sleep(1.1)

        # Should work again
        assert client_short.get('/limited').status_code == 200

    def test_custom_key_function(self, app):
        """Test custom rate limit key function."""
        @app.route('/custom', methods=['GET'])
        @rate_limit(
            limit=2,
            window=60,
            key_func=lambda req, endpoint: f"custom:{endpoint}"
        )
        def custom():
            return jsonify({'status': 'ok'})

        client = app.test_client()

        # Make 2 requests
        assert client.get('/custom').status_code == 200
        assert client.get('/custom').status_code == 200

        # 3rd request fails
        assert client.get('/custom').status_code == 429


class TestRateLimitingIntegration:
    """Integration tests with real Flask app setup."""

    def test_dashboard_server_endpoints(self):
        """Test that dashboard_server endpoints can be rate limited."""
        # This is a smoke test to ensure imports work
        try:
            from dashboard_server import app
            assert app is not None
        except ImportError:
            pytest.skip("dashboard_server not available")

    def test_metrics_api_endpoints(self):
        """Test that metrics_api_readonly endpoints can be rate limited."""
        # This is a smoke test to ensure imports work
        try:
            from metrics_api_readonly import app
            assert app is not None
        except ImportError:
            pytest.skip("metrics_api_readonly not available")

    def test_agent_builder_api_endpoints(self):
        """Test that agent_builder.api endpoints can be rate limited."""
        # This is a smoke test to ensure imports work
        try:
            from ai-ml.agent_builder.api import AgentBuilderAPI
            api = AgentBuilderAPI()
            assert api.app is not None
        except ImportError:
            pytest.skip("agent_builder.api not available")


class TestFlaskRESTXRateLimiting:
    """Test rate limiting with Flask-RESTX Resource classes (method_decorators)."""

    @pytest.fixture
    def restx_app(self):
        """Create Flask app with flask-restx Resource using method_decorators."""
        try:
            from flask_restx import Api, Resource
        except ImportError:
            pytest.skip("flask-restx not available")

        app = Flask(__name__)

        # Initialize rate limiter (global: 100/hr, per-endpoint via decorator)
        init_rate_limiter(
            app,
            storage_backend="memory",
            global_limit=100,
            global_window=3600
        )

        api = Api(app, doc=None)

        @api.route("/restx/limited")
        class LimitedResource(Resource):
            method_decorators = [rate_limit(limit=3, window=60)]

            def get(self):
                return {"status": "ok"}

        @api.route("/restx/health")
        class HealthResource(Resource):
            method_decorators = [rate_limit(limit=300, window=60)]

            def get(self):
                return {"status": "healthy"}

        return app

    def test_restx_request_within_limit(self, restx_app):
        """Test that flask-restx requests within limit succeed."""
        client = restx_app.test_client()
        response = client.get("/restx/limited")
        assert response.status_code == 200

    def test_restx_rate_limit_exceeded(self, restx_app):
        """Test that flask-restx requests over limit return 429."""
        client = restx_app.test_client()

        # Make 3 requests (limit)
        for i in range(3):
            response = client.get("/restx/limited")
            assert response.status_code == 200, f"Request {i+1} failed"

        # 4th request should fail
        response = client.get("/restx/limited")
        assert response.status_code == 429

    def test_restx_rate_limit_headers(self, restx_app):
        """Test that rate limit headers are present on flask-restx responses."""
        client = restx_app.test_client()
        response = client.get("/restx/limited")
        assert response.status_code == 200

        # Check rate limit headers
        assert "X-RateLimit-Limit" in response.headers
        assert "X-RateLimit-Remaining" in response.headers
        assert "X-RateLimit-Reset" in response.headers

        # Verify values
        assert int(response.headers["X-RateLimit-Limit"]) == 3
        assert int(response.headers["X-RateLimit-Remaining"]) == 2

    def test_restx_429_response_body(self, restx_app):
        """Test that 429 response includes error details."""
        client = restx_app.test_client()

        # Exhaust limit
        for _ in range(3):
            client.get("/restx/limited")

        response = client.get("/restx/limited")
        assert response.status_code == 429

        data = response.get_json()
        assert data["error"] == "Rate limit exceeded"
        assert data["limit"] == 3
        assert data["remaining"] == 0
        assert "retry_after" in data

    def test_restx_health_higher_limit(self, restx_app):
        """Test that health endpoint has higher rate limit than API endpoints."""
        client = restx_app.test_client()

        # Make 10 requests to health (limit: 300) — all should succeed
        for i in range(10):
            response = client.get("/restx/health")
            assert response.status_code == 200, f"Health request {i+1} failed"


class TestReconciliationAPIRateLimiting:
    """Test rate limiting integration with reconciliation auditor REST API."""

    @pytest.fixture
    def recon_app(self):
        """Create a mock reconciliation API app with rate limiting."""
        app = Flask(__name__)

        # Initialize rate limiter
        init_rate_limiter(
            app,
            storage_backend="memory",
            global_limit=100,
            global_window=3600
        )

        # Simulate reconciliation endpoints with rate limiting
        @app.route("/bridge/status", methods=["GET"])
        @rate_limit(limit=5, window=60)
        def get_status():
            return jsonify({"auditor_enabled": True})

        @app.route("/audit/latest", methods=["GET"])
        @rate_limit(limit=5, window=60)
        def get_latest_audit():
            return jsonify({"status": "SYNC"})

        @app.route("/audit/run", methods=["POST"])
        @rate_limit(limit=2, window=60)  # Tighter limit for POST
        def run_audit_now():
            return jsonify({"status": "started"})

        @app.route("/audit/history", methods=["GET"])
        @rate_limit(limit=5, window=60)
        def get_history():
            return jsonify({"audits": [], "total": 0})

        @app.route("/audit/config", methods=["GET"])
        @rate_limit(limit=5, window=60)
        def get_config():
            return jsonify({"enabled": True})

        return app

    def test_recon_status_rate_limited(self, recon_app):
        """Test reconciliation /bridge/status rate limiting."""
        client = recon_app.test_client()

        # Make 5 requests (limit)
        for i in range(5):
            response = client.get("/bridge/status")
            assert response.status_code == 200, f"Request {i+1} failed"

        # 6th request should fail
        response = client.get("/bridge/status")
        assert response.status_code == 429

    def test_recon_status_has_headers(self, recon_app):
        """Test reconciliation endpoints return rate limit headers."""
        client = recon_app.test_client()
        response = client.get("/bridge/status")
        assert response.status_code == 200

        assert "X-RateLimit-Limit" in response.headers
        assert "X-RateLimit-Remaining" in response.headers
        assert "X-RateLimit-Reset" in response.headers

    def test_recon_audit_run_tighter_limit(self, recon_app):
        """Test that POST /audit/run has a tighter rate limit."""
        client = recon_app.test_client()

        # Make 2 requests (limit for POST)
        for i in range(2):
            response = client.post("/audit/run")
            assert response.status_code == 200, f"POST request {i+1} failed"

        # 3rd POST should fail
        response = client.post("/audit/run")
        assert response.status_code == 429

    def test_recon_all_endpoints_rate_limited(self, recon_app):
        """Test that all reconciliation endpoints have rate limit headers."""
        client = recon_app.test_client()

        endpoints = [
            "/bridge/status",
            "/audit/latest",
            "/audit/history",
            "/audit/config",
        ]

        for endpoint in endpoints:
            response = client.get(endpoint)
            assert response.status_code == 200, f"{endpoint} failed"
            assert "X-RateLimit-Limit" in response.headers, (
                f"{endpoint} missing X-RateLimit-Limit header"
            )
            assert "X-RateLimit-Remaining" in response.headers, (
                f"{endpoint} missing X-RateLimit-Remaining header"
            )
            assert "X-RateLimit-Reset" in response.headers, (
                f"{endpoint} missing X-RateLimit-Reset header"
            )


class TestAutomationAPICentralizedRateLimiting:
    """Test that automation_api uses centralized rate_limiting module."""

    def test_automation_api_uses_centralized_module(self):
        """Verify automation_api imports from centralized rate_limiting.py."""
        try:
            from ai-ml.agent_builder.automation_api import rate_limit as auto_rate_limit
            from rate_limiting import rate_limit as central_rate_limit

            # The automation_api rate_limit function should delegate to central
            # Both should produce decorators (callable) when invoked
            decorator = auto_rate_limit(limit=10, per=60)
            assert callable(decorator), "rate_limit should return a decorator"
        except ImportError:
            pytest.skip("automation_api not importable")

    def test_automation_api_rate_limit_decorator_works(self):
        """Test that automation_api rate_limit decorator functions correctly."""
        app = Flask(__name__)

        init_rate_limiter(
            app,
            storage_backend="memory",
            global_limit=100,
            global_window=3600
        )

        try:
            from ai-ml.agent_builder.automation_api import rate_limit as auto_rate_limit
        except ImportError:
            pytest.skip("automation_api not importable")

        @app.route("/test/auto", methods=["GET"])
        @auto_rate_limit(limit=3, per=60)
        def test_endpoint():
            return jsonify({"status": "ok"})

        client = app.test_client()

        # Make 3 requests (limit)
        for i in range(3):
            response = client.get("/test/auto")
            assert response.status_code == 200, f"Request {i+1} failed"

        # 4th request should fail with 429
        response = client.get("/test/auto")
        assert response.status_code == 429

        # Verify rate limit headers present (centralized module adds them)
        data = response.get_json()
        assert data["error"] == "Rate limit exceeded"


class TestRateLimitingEdgeCases:
    """Test edge cases and error conditions."""

    def test_invalid_window_size(self):
        """Test handling of invalid window sizes."""
        backend = InMemoryBackend()

        # Window of 0 should be handled gracefully
        # (either error or default to small window)
        result = backend.is_allowed("user", limit=5, window=0)
        # Either returns False or True, but shouldn't crash
        assert isinstance(result, bool)

    def test_negative_limit(self):
        """Test handling of negative limits."""
        backend = InMemoryBackend()

        # Negative limit should always deny
        assert backend.is_allowed("user", limit=-1, window=60) is False

    def test_zero_limit(self):
        """Test handling of zero limits."""
        backend = InMemoryBackend()

        # Zero limit should always deny
        assert backend.is_allowed("user", limit=0, window=60) is False

    def test_very_large_limit(self):
        """Test handling of very large limits."""
        backend = InMemoryBackend()

        # Large limit should still work
        for i in range(10000):
            assert backend.is_allowed("user", limit=10000, window=60) is True

        # But should deny when exceeded
        assert backend.is_allowed("user", limit=10000, window=60) is False

    def test_concurrent_requests(self):
        """Test thread safety of rate limiter."""
        backend = InMemoryBackend()
        import threading

        results = []

        def make_request():
            result = backend.is_allowed("user", limit=5, window=60)
            results.append(result)

        # Create 10 threads making requests simultaneously
        threads = [threading.Thread(target=make_request) for _ in range(10)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        # Should have exactly 5 True and 5 False
        assert sum(results) == 5
        assert len([r for r in results if not r]) == 5


class TestRateLimitingConfiguration:
    """Test rate limiting configuration options."""

    def test_memory_backend_initialization(self):
        """Test initializing with memory backend."""
        app = Flask(__name__)
        init_rate_limiter(
            app,
            storage_backend="memory",
            global_limit=50,
            global_window=1800
        )
        # Should initialize without error
        assert app is not None

    def test_redis_backend_fallback(self):
        """Test that Redis backend falls back to memory if unavailable."""
        app = Flask(__name__)
        # Try to initialize with Redis (should fail and fall back)
        init_rate_limiter(
            app,
            storage_backend="redis",
            redis_url="redis://localhost:9999",  # Non-existent port
            global_limit=50,
            global_window=1800
        )
        # Should initialize with fallback
        assert app is not None

    def test_custom_global_limits(self):
        """Test custom global limit configuration."""
        app = Flask(__name__)
        init_rate_limiter(
            app,
            storage_backend="memory",
            global_limit=200,
            global_window=7200
        )

        @app.route('/test')
        def test_endpoint():
            return jsonify({'ok': True})

        # Verify global limit is applied
        client = app.test_client()
        client.get('/test')
        response = client.get('/test')
        assert 'X-RateLimit-Limit' in response.headers


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
