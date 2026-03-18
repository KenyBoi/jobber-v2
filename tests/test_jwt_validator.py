#!/usr/bin/env python3
"""
Unit tests for T2.1: JWT Default Secret Fix (Fail-Closed)

Tests the core security functions in jwt_validator.py:
1. _calculate_entropy_bits() — Shannon entropy estimation
2. _validate_jwt_secret() — Secret validation with entropy check
3. get_secret() — Secret retrieval from env/file with validation
4. _initialize_jwt_secret() — App startup initialization

Acceptance Criteria:
- Missing JWT_SECRET -> RuntimeError raised
- Weak entropy secret -> RuntimeError raised
- Valid strong secret -> passes validation
- No default secret fallbacks anywhere in code
"""

import sys
import os
import math
import tempfile
from pathlib import Path
from unittest import mock

import pytest

# Add project root to path for imports
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

# Import the functions under test directly (not the module-level app startup)
# We import selectively to avoid triggering FastAPI app init side effects
from jwt_validator import (
    _calculate_entropy_bits,
    _validate_jwt_secret,
    get_secret,
    _initialize_jwt_secret,
    MIN_SECRET_ENTROPY_BITS,
)


# ═══════════════════════════════════════════════════════════════════════════
# TEST FIXTURES AND CONSTANTS
# ═══════════════════════════════════════════════════════════════════════════

# A cryptographically strong secret with mixed case + digits (high Shannon entropy)
# Must exceed 256 bits estimated entropy via _calculate_entropy_bits()
# Note: 64-char hex-only strings may fall below 256 bits due to limited charset (16 chars)
# so we use alphanumeric mixed-case for reliable entropy
STRONG_SECRET = "aB3cD7eF1gH5iJ9kL4mN8oP2qR6sT0uV4wX8yZ2aB6cD0eF4gH8iJ2kL6mN0oP4q"

# A mixed-case strong secret with special chars (very high entropy)
STRONG_MIXED_SECRET = "xY9$mP2vL8@qR5nJ#tG3!kD7hB4cZ6wF0aS1eN8rU3pV2mK9qW5bX6jH4lI7gO0t"

# Known weak secrets that must be rejected
WEAK_SECRETS = [
    "password",
    "secret",
    "changeme",
    "test",
    "12345678",
    "aabbccdd",
]

# Edge-case weak secrets
EDGE_WEAK_SECRETS = [
    "",           # empty
    "a",          # single char
    "aaaa",       # repeated single char
    "ab" * 4,     # short repeated pattern
]


@pytest.fixture(autouse=True)
def clean_jwt_state():
    """
    Reset the jwt_validator module's _VALIDATED_SECRET before each test
    to prevent state leakage between tests.
    """
    import jwt_validator
    jwt_validator._VALIDATED_SECRET = None
    yield
    jwt_validator._VALIDATED_SECRET = None


# ═══════════════════════════════════════════════════════════════════════════
# TEST: _calculate_entropy_bits()
# ═══════════════════════════════════════════════════════════════════════════

class TestCalculateEntropyBits:
    """Tests for the Shannon entropy estimation function."""

    def test_empty_string_returns_zero(self):
        """Empty string should have 0 bits of entropy."""
        assert _calculate_entropy_bits("") == 0.0

    def test_single_char_returns_zero(self):
        """A single character has zero Shannon entropy (no uncertainty)."""
        result = _calculate_entropy_bits("a")
        assert result == 0.0

    def test_repeated_char_returns_zero(self):
        """Repeated single character has zero Shannon entropy."""
        result = _calculate_entropy_bits("aaaaaaaaaa")
        assert result == 0.0

    def test_two_distinct_chars_has_positive_entropy(self):
        """Two distinct characters should produce positive entropy."""
        result = _calculate_entropy_bits("ab")
        assert result > 0.0

    def test_strong_hex_secret_has_high_entropy(self):
        """A 64-char hex string should have significant entropy."""
        result = _calculate_entropy_bits(STRONG_SECRET)
        # 64 hex chars with good distribution should exceed 256 bits
        assert result >= MIN_SECRET_ENTROPY_BITS, (
            f"Strong hex secret should have >= {MIN_SECRET_ENTROPY_BITS} bits, "
            f"got {result:.1f}"
        )

    def test_strong_mixed_secret_has_high_entropy(self):
        """A mixed-case + special chars secret should have high entropy."""
        result = _calculate_entropy_bits(STRONG_MIXED_SECRET)
        assert result >= MIN_SECRET_ENTROPY_BITS, (
            f"Strong mixed secret should have >= {MIN_SECRET_ENTROPY_BITS} bits, "
            f"got {result:.1f}"
        )

    def test_weak_password_has_low_entropy(self):
        """Common passwords should have entropy well below 256 bits."""
        for weak in WEAK_SECRETS:
            result = _calculate_entropy_bits(weak)
            assert result < MIN_SECRET_ENTROPY_BITS, (
                f"Weak secret '{weak}' should have < {MIN_SECRET_ENTROPY_BITS} bits, "
                f"got {result:.1f}"
            )

    def test_entropy_increases_with_length(self):
        """Longer secrets should generally have higher estimated entropy."""
        short = _calculate_entropy_bits("abcdef")
        long = _calculate_entropy_bits("abcdefghijklmnop")
        # Longer string with same character diversity should have more total entropy
        assert long > short

    def test_entropy_increases_with_diversity(self):
        """Secrets with more character diversity should have higher entropy."""
        low_diversity = _calculate_entropy_bits("abababababababab")
        high_diversity = _calculate_entropy_bits("aB1@cD2#eF3$gH4%")
        assert high_diversity > low_diversity

    def test_returns_float(self):
        """Entropy should always be returned as a float."""
        result = _calculate_entropy_bits("test")
        assert isinstance(result, float)


# ═══════════════════════════════════════════════════════════════════════════
# TEST: _validate_jwt_secret() — Core Validation
# ═══════════════════════════════════════════════════════════════════════════

class TestValidateJwtSecret:
    """Tests for the JWT secret validation function (fail-closed)."""

    def test_none_secret_raises_runtime_error(self):
        """None secret must raise RuntimeError (fail-closed)."""
        with pytest.raises(RuntimeError, match="JWT_SECRET is not configured"):
            _validate_jwt_secret(None)

    def test_empty_string_raises_runtime_error(self):
        """Empty string secret must raise RuntimeError (fail-closed)."""
        with pytest.raises(RuntimeError, match="JWT_SECRET is not configured"):
            _validate_jwt_secret("")

    def test_weak_secret_raises_runtime_error(self):
        """Weak secret with low entropy must raise RuntimeError."""
        with pytest.raises(RuntimeError, match="insufficient entropy"):
            _validate_jwt_secret("password")

    def test_short_secret_raises_runtime_error(self):
        """Short secret (below entropy threshold) must raise RuntimeError."""
        with pytest.raises(RuntimeError, match="insufficient entropy"):
            _validate_jwt_secret("short")

    def test_repeated_chars_raises_runtime_error(self):
        """Repeated characters have zero entropy, must be rejected."""
        with pytest.raises(RuntimeError, match="insufficient entropy"):
            _validate_jwt_secret("a" * 64)

    def test_strong_hex_secret_passes(self):
        """64-char hex secret with high entropy should pass validation."""
        result = _validate_jwt_secret(STRONG_SECRET)
        assert result == STRONG_SECRET

    def test_strong_mixed_secret_passes(self):
        """Mixed-case + special chars secret should pass validation."""
        result = _validate_jwt_secret(STRONG_MIXED_SECRET)
        assert result == STRONG_MIXED_SECRET

    def test_valid_secret_returns_same_string(self):
        """Validated secret should be returned unchanged."""
        result = _validate_jwt_secret(STRONG_SECRET)
        assert result is not None
        assert result == STRONG_SECRET

    def test_all_known_weak_secrets_rejected(self):
        """Every common weak secret must be rejected."""
        for weak in WEAK_SECRETS:
            with pytest.raises(RuntimeError):
                _validate_jwt_secret(weak)

    def test_error_message_includes_guidance(self):
        """Error messages should include remediation guidance."""
        with pytest.raises(RuntimeError) as exc_info:
            _validate_jwt_secret(None)
        error_msg = str(exc_info.value)
        # Must mention the env var name for operator to fix
        assert "JWT_SECRET" in error_msg

    def test_entropy_error_includes_actual_and_minimum(self):
        """Entropy error must show actual bits and minimum required."""
        with pytest.raises(RuntimeError) as exc_info:
            _validate_jwt_secret("weakpassword123")
        error_msg = str(exc_info.value)
        assert "bits" in error_msg
        assert str(MIN_SECRET_ENTROPY_BITS) in error_msg

    def test_openssl_rand_hex_48_rejected_for_low_diversity(self):
        """A hex-only secret (openssl rand -hex 48) is rejected by character diversity.

        Hex strings only use 16 characters (0-9, a-f) across 2 character classes
        (lowercase + digits). While Shannon entropy may be sufficient, the limited
        character set makes them vulnerable to targeted brute-force attacks.

        R2-L04: Character diversity check now requires either 4 character classes
        or >= 20 unique characters. Hex strings have at most 16 unique chars and
        2 classes, so they correctly fail.

        Recommendation: Use 'openssl rand -base64 48' or secrets.token_urlsafe(48)
        instead for secrets with proper character diversity.
        """
        import secrets
        hex_secret = secrets.token_hex(48)
        with pytest.raises(RuntimeError, match="character diversity"):
            _validate_jwt_secret(hex_secret)

    def test_token_urlsafe_48_passes(self):
        """A secret generated via secrets.token_urlsafe(48) should pass.

        Note: token_urlsafe(32) produces ~43 chars which may not exceed 256 bits.
        Using 48 bytes produces ~64 chars with high character diversity.
        """
        import secrets
        strong_secret = secrets.token_urlsafe(48)
        result = _validate_jwt_secret(strong_secret)
        assert result == strong_secret


# ═══════════════════════════════════════════════════════════════════════════
# TEST: get_secret() — Environment Variable and File Loading
# ═══════════════════════════════════════════════════════════════════════════

class TestGetSecret:
    """Tests for the secret retrieval function."""

    def test_jwt_secret_env_var_used(self):
        """JWT_SECRET env var should be the primary source."""
        with mock.patch.dict(os.environ, {
            "JWT_SECRET": STRONG_SECRET,
        }, clear=False):
            # Remove INTERNAL_JWT_SECRET if present
            os.environ.pop("INTERNAL_JWT_SECRET", None)
            result = get_secret()
            assert result == STRONG_SECRET

    def test_internal_jwt_secret_env_var_fallback(self):
        """INTERNAL_JWT_SECRET should be used if JWT_SECRET is not set."""
        with mock.patch.dict(os.environ, {
            "INTERNAL_JWT_SECRET": STRONG_SECRET,
        }, clear=False):
            os.environ.pop("JWT_SECRET", None)
            result = get_secret()
            assert result == STRONG_SECRET

    def test_jwt_secret_takes_precedence_over_internal(self):
        """JWT_SECRET should take precedence over INTERNAL_JWT_SECRET."""
        other_strong = "zZ8!nN3#bB7$hH2@fF6pJ1tT5wW9rR4mM0kK8lL3qQ7pP2vV6xX1yY4uU7iI0oO5"
        with mock.patch.dict(os.environ, {
            "JWT_SECRET": STRONG_SECRET,
            "INTERNAL_JWT_SECRET": other_strong,
        }, clear=False):
            result = get_secret()
            assert result == STRONG_SECRET

    def test_missing_all_sources_raises_runtime_error(self):
        """No env vars and no file should raise RuntimeError."""
        with mock.patch.dict(os.environ, {}, clear=True):
            # Also mock the file read to simulate missing file
            with mock.patch("builtins.open", side_effect=FileNotFoundError):
                with pytest.raises(RuntimeError, match="JWT secret not configured"):
                    get_secret()

    def test_file_fallback_with_strong_secret(self):
        """Secret file should be used when env vars are not set."""
        with mock.patch.dict(os.environ, {}, clear=True):
            mock_file = mock.mock_open(read_data=STRONG_SECRET + "\n")
            with mock.patch("builtins.open", mock_file):
                result = get_secret()
                assert result == STRONG_SECRET

    def test_file_with_weak_secret_raises_runtime_error(self):
        """Secret file with weak secret should raise RuntimeError."""
        with mock.patch.dict(os.environ, {}, clear=True):
            mock_file = mock.mock_open(read_data="password\n")
            with mock.patch("builtins.open", mock_file):
                with pytest.raises(RuntimeError, match="insufficient entropy"):
                    get_secret()

    def test_weak_env_var_raises_runtime_error(self):
        """Even if JWT_SECRET is set, weak value should raise RuntimeError."""
        with mock.patch.dict(os.environ, {
            "JWT_SECRET": "password",
        }, clear=False):
            os.environ.pop("INTERNAL_JWT_SECRET", None)
            with pytest.raises(RuntimeError, match="insufficient entropy"):
                get_secret()


# ═══════════════════════════════════════════════════════════════════════════
# TEST: _initialize_jwt_secret() — App Startup Initialization
# ═══════════════════════════════════════════════════════════════════════════

class TestInitializeJwtSecret:
    """Tests for the app startup initialization function."""

    def test_initialize_with_valid_secret_sets_global(self):
        """Initialization with valid secret should set _VALIDATED_SECRET."""
        import jwt_validator
        with mock.patch.dict(os.environ, {
            "JWT_SECRET": STRONG_SECRET,
        }, clear=False):
            _initialize_jwt_secret()
            assert jwt_validator._VALIDATED_SECRET == STRONG_SECRET

    def test_initialize_without_secret_raises_runtime_error(self):
        """Initialization without secret should raise RuntimeError."""
        with mock.patch.dict(os.environ, {}, clear=True):
            with mock.patch("builtins.open", side_effect=FileNotFoundError):
                with pytest.raises(RuntimeError):
                    _initialize_jwt_secret()

    def test_initialize_called_once_only(self):
        """Second call to _initialize_jwt_secret should not re-validate."""
        import jwt_validator
        with mock.patch.dict(os.environ, {
            "JWT_SECRET": STRONG_SECRET,
        }, clear=False):
            _initialize_jwt_secret()
            first_secret = jwt_validator._VALIDATED_SECRET

            # Second call should be a no-op (already initialized)
            _initialize_jwt_secret()
            assert jwt_validator._VALIDATED_SECRET == first_secret


# ═══════════════════════════════════════════════════════════════════════════
# TEST: No Default Secret Fallbacks in Source Code
# ═══════════════════════════════════════════════════════════════════════════

class TestNoDefaultSecretFallbacks:
    """
    Verify that no default secret fallback patterns exist in production code.
    This is a code-scanning test that catches regressions.
    """

    PRODUCTION_FILES = [
        project_root / "jwt_validator.py",
        project_root / "auth.py",
        project_root / "indexer_staging" / "auth.py",
    ]

    BANNED_PATTERNS = [
        'or "default-secret-change-me"',
        "or 'default-secret-change-me'",
        'or "default-secret',
        "or 'default-secret",
        '"default-secret-change-me"',
        "'default-secret-change-me'",
    ]

    def test_no_default_secret_in_jwt_validator(self):
        """jwt_validator.py must not contain default secret fallbacks."""
        content = (project_root / "jwt_validator.py").read_text(encoding="utf-8")
        for pattern in self.BANNED_PATTERNS:
            assert pattern not in content, (
                f"Found banned pattern '{pattern}' in jwt_validator.py"
            )

    def test_no_default_secret_in_auth(self):
        """auth.py must not contain default secret fallbacks."""
        content = (project_root / "auth.py").read_text(encoding="utf-8")
        for pattern in self.BANNED_PATTERNS:
            assert pattern not in content, (
                f"Found banned pattern '{pattern}' in auth.py"
            )

    def test_no_default_secret_in_indexer_auth(self):
        """indexer_staging/auth.py must not contain default secret fallbacks."""
        content = (project_root / "indexer_staging" / "auth.py").read_text(encoding="utf-8")
        for pattern in self.BANNED_PATTERNS:
            assert pattern not in content, (
                f"Found banned pattern '{pattern}' in indexer_staging/auth.py"
            )

    def test_jwt_validator_has_fail_closed_docstring(self):
        """jwt_validator.py docstring should declare fail-closed security model."""
        content = (project_root / "jwt_validator.py").read_text(encoding="utf-8")
        assert "Fail-Closed" in content or "fail-closed" in content, (
            "jwt_validator.py should document fail-closed security model"
        )

    def test_all_auth_files_use_validate_jwt_secret(self):
        """All auth files must call _validate_jwt_secret for secret validation."""
        for filepath in self.PRODUCTION_FILES:
            content = filepath.read_text(encoding="utf-8")
            assert "_validate_jwt_secret" in content, (
                f"{filepath.name} must use _validate_jwt_secret() for validation"
            )


# ═══════════════════════════════════════════════════════════════════════════
# TEST: auth.py Fail-Closed Behavior
# ═══════════════════════════════════════════════════════════════════════════

class TestAuthModuleFailClosed:
    """
    Verify that auth.py raises RuntimeError at import time
    when JWT_SECRET is not configured.
    """

    def test_auth_module_fails_without_jwt_secret(self):
        """
        Importing auth.py without JWT_SECRET set should raise RuntimeError.
        auth.py validates at module level, so re-importing without the env var
        should fail.
        """
        # Remove auth from sys.modules to force re-import
        modules_to_remove = [m for m in sys.modules if m.startswith("auth") and m != "auth"]
        if "auth" in sys.modules:
            saved_module = sys.modules.pop("auth")
        else:
            saved_module = None

        # Also remove security_event_logger since auth.py imports it
        saved_sec_logger = sys.modules.pop("security_event_logger", None)

        try:
            with mock.patch.dict(os.environ, {}, clear=True):
                with pytest.raises(RuntimeError, match="JWT_SECRET is not configured"):
                    import importlib
                    importlib.import_module("auth")
        finally:
            # Restore original module state
            if saved_module is not None:
                sys.modules["auth"] = saved_module
            if saved_sec_logger is not None:
                sys.modules["security_event_logger"] = saved_sec_logger


# ═══════════════════════════════════════════════════════════════════════════
# TEST: MIN_SECRET_ENTROPY_BITS Constant
# ═══════════════════════════════════════════════════════════════════════════

class TestSecurityConstants:
    """Verify security constants are correctly defined."""

    def test_min_entropy_is_256_bits(self):
        """Minimum entropy must be 256 bits (32 bytes)."""
        assert MIN_SECRET_ENTROPY_BITS == 256

    def test_min_entropy_is_integer(self):
        """MIN_SECRET_ENTROPY_BITS should be an integer."""
        assert isinstance(MIN_SECRET_ENTROPY_BITS, int)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
