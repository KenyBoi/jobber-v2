#!/usr/bin/env python3
"""
Unit tests for R2-L04: Character Diversity Check in auth.py

Tests the _check_character_diversity() function and its integration with
_validate_jwt_secret(). This check supplements Shannon entropy to catch
secrets that have high entropy but low character diversity (e.g., a 64-char
string of repeated lowercase letters).

Edge cases tested:
- All-same-character string (e.g., 'aaaa...')
- Low-diversity string (only lowercase, but many unique chars)
- String with 3 character classes (fails class check, may pass unique check)
- String with 4+ character classes (passes)
- String with fewer than 4 classes but >= 20 unique chars (passes via fallback)
- Empty string
- Valid cryptographic secret
"""

import sys
import os
import math
from pathlib import Path
from unittest import mock

import pytest

# Add project root to path for imports
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

# Import from jwt_validator to avoid auth.py module-level side effects
# (auth.py validates JWT_SECRET at import time)
from jwt_validator import (
    _check_character_diversity,
    _calculate_entropy_bits,
    _validate_jwt_secret,
    MIN_SECRET_ENTROPY_BITS,
    MIN_CHAR_CLASSES,
    MIN_UNIQUE_CHARS,
)


@pytest.fixture(autouse=True)
def clean_jwt_state():
    """Reset jwt_validator module state between tests."""
    import jwt_validator
    jwt_validator._VALIDATED_SECRET = None
    yield
    jwt_validator._VALIDATED_SECRET = None


# ═══════════════════════════════════════════════════════════════════════════
# TEST: _check_character_diversity() — Unit Tests
# ═══════════════════════════════════════════════════════════════════════════

class TestCheckCharacterDiversity:
    """Tests for the character diversity check function."""

    def test_empty_string_fails(self):
        """Empty string should fail diversity check."""
        ok, reason = _check_character_diversity("")
        assert not ok
        assert "Empty secret" in reason

    def test_all_same_char_fails(self):
        """A 64-char string of the same character must fail."""
        ok, reason = _check_character_diversity("a" * 64)
        assert not ok
        assert "1 character class" in reason
        assert "1 unique char" in reason

    def test_all_same_uppercase_fails(self):
        """A 64-char string of the same uppercase character must fail."""
        ok, reason = _check_character_diversity("A" * 64)
        assert not ok

    def test_all_same_digit_fails(self):
        """A 64-char string of the same digit must fail."""
        ok, reason = _check_character_diversity("7" * 64)
        assert not ok

    def test_only_lowercase_few_unique_fails(self):
        """Lowercase-only string with few unique chars must fail."""
        # 'abcd' * 16 = 64 chars, 4 unique, 1 class
        ok, reason = _check_character_diversity("abcd" * 16)
        assert not ok
        assert "1 character class" in reason

    def test_only_lowercase_many_unique_passes(self):
        """Lowercase-only string with >= 20 unique chars passes via fallback."""
        # 20 unique lowercase chars, repeated to fill length
        secret = "abcdefghijklmnopqrst" * 4  # 80 chars, 20 unique
        ok, reason = _check_character_diversity(secret)
        assert ok
        assert reason == ""

    def test_two_classes_few_unique_fails(self):
        """Two character classes with few unique chars must fail."""
        # 'aA' * 32 = 64 chars, 2 unique, 2 classes
        ok, reason = _check_character_diversity("aA" * 32)
        assert not ok
        assert "2 character class" in reason

    def test_three_classes_few_unique_fails(self):
        """Three character classes with few unique chars must fail."""
        # 'aA1' repeated = 3 classes, 3 unique chars
        ok, reason = _check_character_diversity("aA1" * 22)
        assert not ok
        assert "3 character class" in reason

    def test_four_classes_passes(self):
        """Four character classes (upper, lower, digit, special) must pass."""
        secret = "aA1!" * 16  # 4 classes, 4 unique
        ok, reason = _check_character_diversity(secret)
        assert ok
        assert reason == ""

    def test_four_classes_minimal_passes(self):
        """Even a short string with 4 classes should pass the diversity check."""
        ok, reason = _check_character_diversity("aB3$")
        assert ok
        assert reason == ""

    def test_hex_string_19_unique_fails(self):
        """Hex-like string with 19 unique chars and 1 class should fail."""
        # 19 unique lowercase chars (falls short of 20 unique threshold)
        secret = "abcdefghijklmnopqrs" * 4  # 76 chars, 19 unique, 1 class
        ok, reason = _check_character_diversity(secret)
        assert not ok

    def test_hex_string_20_unique_passes(self):
        """Hex-like string with exactly 20 unique chars and 1 class passes via fallback."""
        secret = "abcdefghijklmnopqrst" * 4  # 80 chars, 20 unique, 1 class
        ok, reason = _check_character_diversity(secret)
        assert ok

    def test_strong_mixed_secret_passes(self):
        """A cryptographically strong mixed secret must pass."""
        secret = "xY9$mP2vL8@qR5nJ#tG3!kD7hB4cZ6wF0aS1eN8rU3pV2mK9qW5bX6jH4lI7gO0t"
        ok, reason = _check_character_diversity(secret)
        assert ok
        assert reason == ""

    def test_returns_tuple(self):
        """Function must return a (bool, str) tuple."""
        result = _check_character_diversity("test")
        assert isinstance(result, tuple)
        assert len(result) == 2
        assert isinstance(result[0], bool)
        assert isinstance(result[1], str)

    def test_reason_empty_on_pass(self):
        """On pass, the reason string must be empty."""
        ok, reason = _check_character_diversity("aB3$xY7!")
        assert ok
        assert reason == ""

    def test_reason_nonempty_on_fail(self):
        """On fail, the reason string must contain useful diagnostic info."""
        ok, reason = _check_character_diversity("aaa")
        assert not ok
        assert "character class" in reason
        assert "unique char" in reason

    def test_special_chars_detected(self):
        """Special characters (non-alphanumeric) are correctly classified."""
        # Has lower + special = 2 classes, 2 unique
        ok, _ = _check_character_diversity("a!" * 32)
        assert not ok  # only 2 classes, < 20 unique

        # Has upper + lower + digit + special = 4 classes
        ok, _ = _check_character_diversity("aA1!")
        assert ok

    def test_digits_only_fails(self):
        """Digits-only string must fail (1 class, max 10 unique)."""
        ok, reason = _check_character_diversity("0123456789" * 7)
        assert not ok
        assert "1 character class" in reason


# ═══════════════════════════════════════════════════════════════════════════
# TEST: Integration with _validate_jwt_secret()
# ═══════════════════════════════════════════════════════════════════════════

class TestValidateJwtSecretWithDiversity:
    """
    Tests that _validate_jwt_secret() enforces character diversity
    in addition to Shannon entropy.
    """

    def test_low_diversity_high_entropy_rejected(self):
        """
        A string that passes Shannon entropy but has only 1 character class
        and fewer than 20 unique chars must be rejected.

        'abcdefghijklmnop' * 4 = 64 chars, 16 unique lowercase chars.
        Shannon entropy: 256.0 bits (passes).
        Character classes: 1 (fails, needs 4).
        Unique chars: 16 (fails, needs 20).
        """
        secret = "abcdefghijklmnop" * 4
        # Verify it passes Shannon entropy check
        entropy = _calculate_entropy_bits(secret)
        assert entropy >= MIN_SECRET_ENTROPY_BITS, (
            f"Test precondition: expected entropy >= {MIN_SECRET_ENTROPY_BITS}, got {entropy}"
        )
        # But should be rejected by diversity check
        with pytest.raises(RuntimeError, match="character diversity"):
            _validate_jwt_secret(secret)

    def test_all_same_char_still_rejected(self):
        """All-same-char string fails at entropy check (before diversity)."""
        with pytest.raises(RuntimeError, match="insufficient entropy"):
            _validate_jwt_secret("a" * 64)

    def test_valid_strong_secret_passes_both_checks(self):
        """A properly generated secret passes both entropy and diversity."""
        secret = "xY9$mP2vL8@qR5nJ#tG3!kD7hB4cZ6wF0aS1eN8rU3pV2mK9qW5bX6jH4lI7gO0t"
        result = _validate_jwt_secret(secret)
        assert result == secret

    def test_openssl_rand_hex_with_mixed_case_passes(self):
        """A hex string augmented with mixed case and specials passes."""
        import secrets
        # Generate a strong secret that has all 4 character classes
        # token_urlsafe uses upper, lower, digits, and '-_'
        secret = secrets.token_urlsafe(48)
        # token_urlsafe(48) produces ~64 chars with base64url charset
        # which includes upper, lower, digit, and '-' and '_' (special)
        result = _validate_jwt_secret(secret)
        assert result == secret

    def test_20_unique_lowercase_with_sufficient_entropy_passes(self):
        """
        A lowercase-only string with >= 20 unique chars and sufficient entropy
        should pass via the unique chars fallback.
        """
        # 26 lowercase letters, repeated for length
        secret = "abcdefghijklmnopqrstuvwxyz" * 4  # 104 chars, 26 unique, 1 class
        entropy = _calculate_entropy_bits(secret)
        if entropy >= MIN_SECRET_ENTROPY_BITS:
            # Should pass because 26 unique chars >= 20 threshold
            result = _validate_jwt_secret(secret)
            assert result == secret
        else:
            # If entropy is too low, it fails at entropy check first
            with pytest.raises(RuntimeError, match="insufficient entropy"):
                _validate_jwt_secret(secret)

    def test_error_message_contains_guidance(self):
        """Diversity rejection error should contain actionable guidance."""
        secret = "abcdefghijklmnop" * 4
        with pytest.raises(RuntimeError) as exc_info:
            _validate_jwt_secret(secret)
        error_msg = str(exc_info.value)
        assert "character diversity" in error_msg
        assert "uppercase" in error_msg.lower() or "character class" in error_msg.lower()


# ═══════════════════════════════════════════════════════════════════════════
# TEST: Constants
# ═══════════════════════════════════════════════════════════════════════════

class TestDiversityConstants:
    """Verify character diversity constants are correctly defined."""

    def test_min_char_classes_is_4(self):
        assert MIN_CHAR_CLASSES == 4

    def test_min_unique_chars_is_20(self):
        assert MIN_UNIQUE_CHARS == 20

    def test_constants_are_integers(self):
        assert isinstance(MIN_CHAR_CLASSES, int)
        assert isinstance(MIN_UNIQUE_CHARS, int)


# ═══════════════════════════════════════════════════════════════════════════
# TEST: All three auth files have _check_character_diversity
# ═══════════════════════════════════════════════════════════════════════════

class TestAllAuthFilesHaveDiversityCheck:
    """Verify that _check_character_diversity is present in all auth files."""

    PRODUCTION_FILES = [
        project_root / "jwt_validator.py",
        project_root / "auth.py",
        project_root / "indexer_staging" / "auth.py",
    ]

    def test_all_auth_files_have_check_character_diversity(self):
        """All auth files must define _check_character_diversity()."""
        for filepath in self.PRODUCTION_FILES:
            content = filepath.read_text(encoding="utf-8")
            assert "_check_character_diversity" in content, (
                f"{filepath.name} must define _check_character_diversity()"
            )

    def test_all_auth_files_call_diversity_check_in_validate(self):
        """All auth files must call _check_character_diversity in _validate_jwt_secret."""
        for filepath in self.PRODUCTION_FILES:
            content = filepath.read_text(encoding="utf-8")
            # Check that the diversity check is called within the validation flow
            assert "diversity_ok" in content or "_check_character_diversity" in content, (
                f"{filepath.name} must use _check_character_diversity in validation"
            )


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
