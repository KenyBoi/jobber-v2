"""
Tests for T4.4: Security Headers Middleware (api_middleware.py)

Verifies that:
1. get_security_headers() returns all required OWASP headers
2. Strict CSP uses "default-src 'self'" only
3. Relaxed CSP allows inline scripts/styles
4. Flask integration applies headers to responses
5. FastAPI integration applies headers to responses
6. All required header names and values are correct
"""

import pytest
import sys
from pathlib import Path

# Add project root to path for imports
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from api_middleware import get_security_headers, apply_flask_security_headers


# ═══════════════════════════════════════════════════════════════════════════
# REQUIRED HEADER DEFINITIONS
# ═══════════════════════════════════════════════════════════════════════════

REQUIRED_HEADER_NAMES = {
    "X-Frame-Options",
    "X-Content-Type-Options",
    "X-XSS-Protection",
    "Strict-Transport-Security",
    "Referrer-Policy",
    "Content-Security-Policy",
    "Permissions-Policy",
}


# ═══════════════════════════════════════════════════════════════════════════
# UNIT TESTS: get_security_headers()
# ═══════════════════════════════════════════════════════════════════════════

class TestGetSecurityHeaders:
    """Tests for the header definition function."""

    def test_returns_all_required_headers(self):
        """All OWASP-required headers must be present."""
        headers = get_security_headers()
        assert REQUIRED_HEADER_NAMES == set(headers.keys())

    def test_x_frame_options_deny(self):
        """X-Frame-Options must be DENY to prevent clickjacking."""
        headers = get_security_headers()
        assert headers["X-Frame-Options"] == "DENY"

    def test_x_content_type_options_nosniff(self):
        """X-Content-Type-Options must be nosniff to prevent MIME sniffing."""
        headers = get_security_headers()
        assert headers["X-Content-Type-Options"] == "nosniff"

    def test_xss_protection_enabled(self):
        """X-XSS-Protection must enable XSS filter in block mode."""
        headers = get_security_headers()
        assert headers["X-XSS-Protection"] == "1; mode=block"

    def test_hsts_max_age(self):
        """HSTS must enforce HTTPS with 1-year max-age and includeSubDomains."""
        headers = get_security_headers()
        assert headers["Strict-Transport-Security"] == "max-age=31536000; includeSubDomains"

    def test_referrer_policy(self):
        """Referrer-Policy must use strict-origin-when-cross-origin."""
        headers = get_security_headers()
        assert headers["Referrer-Policy"] == "strict-origin-when-cross-origin"

    def test_permissions_policy_restrictive(self):
        """Permissions-Policy must deny geolocation, microphone, camera."""
        headers = get_security_headers()
        assert headers["Permissions-Policy"] == "geolocation=(), microphone=(), camera=()"

    def test_strict_csp_default(self):
        """Default CSP must be strict: only allow same-origin resources."""
        headers = get_security_headers()
        assert headers["Content-Security-Policy"] == "default-src 'self'"

    def test_strict_csp_explicit(self):
        """Explicit relaxed_csp=False must produce strict CSP."""
        headers = get_security_headers(relaxed_csp=False)
        assert headers["Content-Security-Policy"] == "default-src 'self'"

    def test_relaxed_csp(self):
        """Relaxed CSP must allow inline scripts and styles."""
        headers = get_security_headers(relaxed_csp=True)
        csp = headers["Content-Security-Policy"]
        assert "'unsafe-inline'" in csp
        assert "script-src" in csp
        assert "style-src" in csp


# ═══════════════════════════════════════════════════════════════════════════
# INTEGRATION TESTS: Flask
# ═══════════════════════════════════════════════════════════════════════════

class TestFlaskSecurityHeaders:
    """Tests that Flask integration injects headers into responses."""

    @pytest.fixture
    def flask_app(self):
        """Create a minimal Flask app with security headers."""
        from flask import Flask
        app = Flask(__name__)
        apply_flask_security_headers(app)

        @app.route("/test")
        def test_endpoint():
            return "ok"

        return app

    @pytest.fixture
    def flask_app_relaxed(self):
        """Create a Flask app with relaxed CSP."""
        from flask import Flask
        app = Flask(__name__)
        apply_flask_security_headers(app, relaxed_csp=True)

        @app.route("/test")
        def test_endpoint():
            return "ok"

        return app

    def test_headers_present_in_response(self, flask_app):
        """All security headers must appear in every Flask response."""
        with flask_app.test_client() as client:
            response = client.get("/test")
            for header_name in REQUIRED_HEADER_NAMES:
                assert header_name in response.headers, (
                    f"Missing header: {header_name}"
                )

    def test_strict_csp_in_response(self, flask_app):
        """Flask with strict CSP must return default-src 'self' only."""
        with flask_app.test_client() as client:
            response = client.get("/test")
            assert response.headers["Content-Security-Policy"] == "default-src 'self'"

    def test_relaxed_csp_in_response(self, flask_app_relaxed):
        """Flask with relaxed CSP must allow inline scripts/styles."""
        with flask_app_relaxed.test_client() as client:
            response = client.get("/test")
            csp = response.headers["Content-Security-Policy"]
            assert "'unsafe-inline'" in csp

    def test_x_frame_options_in_response(self, flask_app):
        """X-Frame-Options DENY must be set on Flask responses."""
        with flask_app.test_client() as client:
            response = client.get("/test")
            assert response.headers["X-Frame-Options"] == "DENY"

    def test_hsts_in_response(self, flask_app):
        """HSTS header must be set on Flask responses."""
        with flask_app.test_client() as client:
            response = client.get("/test")
            assert "max-age=31536000" in response.headers["Strict-Transport-Security"]


# ═══════════════════════════════════════════════════════════════════════════
# INTEGRATION TESTS: FastAPI
# ═══════════════════════════════════════════════════════════════════════════

class TestFastAPISecurityHeaders:
    """Tests that FastAPI integration injects headers into responses."""

    @pytest.fixture
    def fastapi_client(self):
        """Create a minimal FastAPI app with security headers."""
        from fastapi import FastAPI
        from fastapi.testclient import TestClient
        from api_middleware import SecurityHeadersMiddleware

        app = FastAPI()
        app.add_middleware(SecurityHeadersMiddleware)

        @app.get("/test")
        async def test_endpoint():
            return {"status": "ok"}

        return TestClient(app)

    @pytest.fixture
    def fastapi_client_relaxed(self):
        """Create a FastAPI app with relaxed CSP."""
        from fastapi import FastAPI
        from fastapi.testclient import TestClient
        from api_middleware import SecurityHeadersMiddleware

        app = FastAPI()
        app.add_middleware(SecurityHeadersMiddleware, relaxed_csp=True)

        @app.get("/test")
        async def test_endpoint():
            return {"status": "ok"}

        return TestClient(app)

    def test_headers_present_in_response(self, fastapi_client):
        """All security headers must appear in every FastAPI response."""
        response = fastapi_client.get("/test")
        for header_name in REQUIRED_HEADER_NAMES:
            assert header_name in response.headers, (
                f"Missing header: {header_name}"
            )

    def test_strict_csp_in_response(self, fastapi_client):
        """FastAPI with strict CSP must return default-src 'self' only."""
        response = fastapi_client.get("/test")
        assert response.headers["Content-Security-Policy"] == "default-src 'self'"

    def test_relaxed_csp_in_response(self, fastapi_client_relaxed):
        """FastAPI with relaxed CSP must allow inline scripts/styles."""
        response = fastapi_client_relaxed.get("/test")
        csp = response.headers["Content-Security-Policy"]
        assert "'unsafe-inline'" in csp

    def test_x_frame_options_in_response(self, fastapi_client):
        """X-Frame-Options DENY must be set on FastAPI responses."""
        response = fastapi_client.get("/test")
        assert response.headers["X-Frame-Options"] == "DENY"

    def test_hsts_in_response(self, fastapi_client):
        """HSTS header must be set on FastAPI responses."""
        response = fastapi_client.get("/test")
        assert "max-age=31536000" in response.headers["Strict-Transport-Security"]

    def test_response_body_unchanged(self, fastapi_client):
        """Middleware must not alter the response body."""
        response = fastapi_client.get("/test")
        assert response.status_code == 200
        assert response.json() == {"status": "ok"}
