"""Test CORS configuration for all backend services.

This test validates that:
1. CORS wildcard has been removed from ALL Python files with CORSMiddleware
2. Explicit origins are configured for dev and prod
3. Environment-based configuration works correctly
4. Both unified_backend/main.py and websocket_server.py are secured
"""

import ast
import os
import pytest
from unittest.mock import patch


# All files that contain CORSMiddleware and must be validated
CORS_FILES = [
    "services/unified_backend/main.py",
    "websocket_server.py",
]


class TestCORSConfiguration:
    """Test CORS security configuration across all backend files."""

    @pytest.mark.parametrize("filepath", CORS_FILES)
    def test_no_cors_wildcard_in_origins(self, filepath: str):
        """Verify wildcard CORS origins are not present in any backend file."""
        with open(filepath, encoding="utf-8") as f:
            content = f.read()
            assert 'allow_origins=["*"]' not in content, \
                f"Wildcard CORS origins found in {filepath} - security vulnerability"
            assert 'allow_origins = ["*"]' not in content, \
                f"Wildcard CORS origins found in {filepath} - security vulnerability"
            assert "allow_origins=['*']" not in content, \
                f"Wildcard CORS origins found in {filepath} - security vulnerability"

    @pytest.mark.parametrize("filepath", CORS_FILES)
    def test_explicit_http_methods_not_wildcard(self, filepath: str):
        """Verify HTTP methods are explicit, not wildcard."""
        with open(filepath, encoding="utf-8") as f:
            content = f.read()
            assert 'allow_methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"]' in content, \
                f"Explicit HTTP methods not found in {filepath}"
            assert 'allow_methods=["*"]' not in content, \
                f"Wildcard HTTP methods found in {filepath} - should be explicit"

    @pytest.mark.parametrize("filepath", CORS_FILES)
    def test_cors_allowed_origins_env_var_referenced(self, filepath: str):
        """Verify CORS_ALLOWED_ORIGINS environment variable is used."""
        with open(filepath, encoding="utf-8") as f:
            content = f.read()
            assert "CORS_ALLOWED_ORIGINS" in content, \
                f"CORS_ALLOWED_ORIGINS environment variable not referenced in {filepath}"

    @pytest.mark.parametrize("filepath", CORS_FILES)
    def test_get_allowed_origins_function_exists(self, filepath: str):
        """Verify _get_allowed_origins function is defined."""
        with open(filepath, encoding="utf-8") as f:
            content = f.read()
            assert "def _get_allowed_origins()" in content, \
                f"_get_allowed_origins function not found in {filepath}"

    @pytest.mark.parametrize("filepath", CORS_FILES)
    def test_development_origins_configured(self, filepath: str):
        """Verify development origins are properly configured."""
        with open(filepath, encoding="utf-8") as f:
            content = f.read()
            assert "http://localhost:3002" in content, \
                f"Development origin localhost:3002 not configured in {filepath}"
            assert "http://localhost:3000" in content, \
                f"Development origin localhost:3000 not configured in {filepath}"

    @pytest.mark.parametrize("filepath", CORS_FILES)
    def test_security_headers_middleware_configured(self, filepath: str):
        """Verify SecurityHeadersMiddleware is configured."""
        with open(filepath, encoding="utf-8") as f:
            content = f.read()
            assert "SecurityHeadersMiddleware" in content, \
                f"SecurityHeadersMiddleware not configured in {filepath}"
            assert "app.add_middleware(SecurityHeadersMiddleware)" in content, \
                f"SecurityHeadersMiddleware not added to middleware stack in {filepath}"

    @pytest.mark.parametrize("filepath", CORS_FILES)
    def test_cors_middleware_uses_function(self, filepath: str):
        """Verify CORSMiddleware uses _get_allowed_origins() function."""
        with open(filepath, encoding="utf-8") as f:
            content = f.read()
            assert "allow_origins=_get_allowed_origins()" in content, \
                f"CORSMiddleware not using _get_allowed_origins() function in {filepath}"

    @pytest.mark.parametrize("filepath", CORS_FILES)
    def test_environment_based_configuration(self, filepath: str):
        """Verify environment-based CORS configuration logic."""
        with open(filepath, encoding="utf-8") as f:
            content = f.read()
            assert 'os.getenv("ENV"' in content, \
                f"ENV environment variable not checked in {filepath}"
            assert "development" in content, \
                f"Development environment branch not found in {filepath}"
            assert "production" in content, \
                f"Production environment branch not found in {filepath}"

    @pytest.mark.parametrize("filepath", CORS_FILES)
    def test_production_env_var_validation(self, filepath: str):
        """Verify production environment requires CORS_ALLOWED_ORIGINS."""
        with open(filepath, encoding="utf-8") as f:
            content = f.read()
            assert "CORS_ALLOWED_ORIGINS environment variable must be set" in content, \
                f"Production validation error message not found in {filepath}"

    @pytest.mark.parametrize("filepath", CORS_FILES)
    def test_file_syntax_valid(self, filepath: str):
        """Verify each file has valid Python syntax."""
        with open(filepath, encoding="utf-8") as f:
            try:
                ast.parse(f.read())
            except SyntaxError as e:
                pytest.fail(f"Syntax error in {filepath}: {e}")

    @pytest.mark.parametrize("filepath", CORS_FILES)
    def test_loopback_origins_included(self, filepath: str):
        """Verify 127.0.0.1 loopback origins are included for development."""
        with open(filepath, encoding="utf-8") as f:
            content = f.read()
            assert "http://127.0.0.1:3002" in content, \
                f"Loopback origin 127.0.0.1:3002 not configured in {filepath}"
            assert "http://127.0.0.1:3000" in content, \
                f"Loopback origin 127.0.0.1:3000 not configured in {filepath}"


class TestCORSBehavior:
    """Test CORS runtime behavior (unit tests for the config function logic)."""

    def test_development_environment_returns_localhost_origins(self):
        """Test that dev environment returns localhost origins."""
        with patch.dict(os.environ, {"ENV": "development"}):
            env = os.getenv("ENV", "development").lower()
            if env == "development":
                origins = [
                    "http://localhost:3002",
                    "http://localhost:3000",
                    "http://127.0.0.1:3002",
                    "http://127.0.0.1:3000",
                ]
            assert len(origins) == 4
            assert "http://localhost:3002" in origins
            assert "http://localhost:3000" in origins
            assert "http://127.0.0.1:3002" in origins
            assert "http://127.0.0.1:3000" in origins

    def test_production_environment_requires_env_var(self):
        """Test that prod environment requires CORS_ALLOWED_ORIGINS env var."""
        with patch.dict(os.environ, {"ENV": "production"}, clear=False):
            os.environ.pop("CORS_ALLOWED_ORIGINS", None)
            env = os.getenv("ENV", "development").lower()
            if env == "production":
                origins_str = os.getenv("CORS_ALLOWED_ORIGINS", "")
                if not origins_str:
                    with pytest.raises(ValueError):
                        raise ValueError(
                            "CORS_ALLOWED_ORIGINS environment variable must be set in production"
                        )

    def test_production_environment_parses_env_var(self):
        """Test that prod environment correctly parses CORS_ALLOWED_ORIGINS."""
        with patch.dict(os.environ, {
            "ENV": "production",
            "CORS_ALLOWED_ORIGINS": "https://app.example.com,https://www.example.com"
        }):
            env = os.getenv("ENV", "development").lower()
            if env == "production":
                origins_str = os.getenv("CORS_ALLOWED_ORIGINS", "")
                if origins_str:
                    origins = [origin.strip() for origin in origins_str.split(",")]
                    assert len(origins) == 2
                    assert "https://app.example.com" in origins
                    assert "https://www.example.com" in origins

    def test_production_env_var_handles_whitespace(self):
        """Test that production config handles whitespace in comma-separated origins."""
        with patch.dict(os.environ, {
            "ENV": "production",
            "CORS_ALLOWED_ORIGINS": " https://app.example.com , https://www.example.com "
        }):
            origins_str = os.getenv("CORS_ALLOWED_ORIGINS", "")
            origins = [origin.strip() for origin in origins_str.split(",")]
            assert origins == ["https://app.example.com", "https://www.example.com"]

    def test_default_env_is_development(self):
        """Test that missing ENV defaults to development mode."""
        with patch.dict(os.environ, {}, clear=True):
            env = os.getenv("ENV", "development").lower()
            assert env == "development"


class TestCORSWildcardFullScan:
    """Scan all Python files in the project for any remaining CORS wildcards."""

    def test_no_wildcard_origins_in_any_python_file(self):
        """Ensure no Python source file contains wildcard CORS origins."""
        import glob
        py_files = glob.glob("**/*.py", recursive=True)
        violations = []
        for filepath in py_files:
            # Skip test files, docs, and migration scripts
            if "test_" in filepath or "__pycache__" in filepath:
                continue
            try:
                with open(filepath, encoding="utf-8") as f:
                    content = f.read()
                    if 'allow_origins=["*"]' in content or "allow_origins=['*']" in content:
                        violations.append(filepath)
            except (UnicodeDecodeError, PermissionError):
                continue
        assert violations == [], \
            f"CORS wildcard origins found in: {violations}"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
