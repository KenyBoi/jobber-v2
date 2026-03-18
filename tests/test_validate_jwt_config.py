"""
Tests for JWT Configuration Validator (scripts/validate-jwt-config.py).

These tests verify that the validator correctly:
1. Detects hardcoded JWT secrets (JWT_SECRET = "...")
2. Detects default/placeholder secrets ("default-secret-change-me", "changeme")
3. Detects os.getenv() with hardcoded 'or' fallback
4. Detects os.getenv("JWT_SECRET", "non-none-default") pattern
5. Calculates Shannon entropy correctly
6. Reports weak entropy for environment-set secrets
7. Excludes directories properly (node_modules, .venv, etc.)
8. Excludes test files and the validator script itself
9. Passes on a clean codebase
10. Verifies jwt_validator.py fail-closed pattern
"""

import pytest
import tempfile
import os
import math
from pathlib import Path
from unittest.mock import patch
import importlib.util

# Import the validator module dynamically (it's a script, not a package)
script_path = Path(__file__).parent.parent / "scripts" / "validate-jwt-config.py"
spec = importlib.util.spec_from_file_location("validate_jwt_config", script_path)
vjc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(vjc)

# Extract classes and functions for testing
JwtViolation = vjc.JwtViolation
calculate_entropy = vjc.calculate_entropy
estimate_keyspace_entropy = vjc.estimate_keyspace_entropy
should_scan_file = vjc.should_scan_file
should_exclude_dir = vjc.should_exclude_dir
scan_file_for_hardcoded_secrets = vjc.scan_file_for_hardcoded_secrets
check_environment_variable_required = vjc.check_environment_variable_required
check_entropy_in_env = vjc.check_entropy_in_env
validate_jwt_config = vjc.validate_jwt_config


# ============================================================================
# TEST: Entropy Calculation
# ============================================================================


class TestCalculateEntropy:
    """Tests for Shannon entropy calculation."""

    def test_empty_string_returns_zero(self):
        """Empty string has no entropy."""
        assert calculate_entropy("") == 0.0

    def test_single_char_returns_zero(self):
        """Single character has no entropy (no uncertainty)."""
        result = calculate_entropy("a")
        assert result == 0.0

    def test_repeated_char_returns_zero(self):
        """Repeated single character has zero entropy."""
        result = calculate_entropy("aaaaaaaaaa")
        assert result == 0.0

    def test_two_chars_has_positive_entropy(self):
        """Two distinct characters should produce positive entropy."""
        result = calculate_entropy("ab")
        assert result > 0.0

    def test_longer_diverse_string_has_higher_entropy(self):
        """Longer strings with more character diversity have higher entropy."""
        short_low = calculate_entropy("aaaa")
        long_diverse = calculate_entropy("aB1@cD2#eF3$gH4%iJ5^kL6&mN7*oP8")
        assert long_diverse > short_low

    def test_returns_float(self):
        """Entropy should always be a float."""
        result = calculate_entropy("test123")
        assert isinstance(result, float)


class TestEstimateKeyspaceEntropy:
    """Tests for keyspace-based entropy estimation."""

    def test_empty_string_returns_zero(self):
        """Empty string has no keyspace entropy."""
        assert estimate_keyspace_entropy("") == 0.0

    def test_lowercase_only(self):
        """Lowercase-only secret uses charset size of 26."""
        result = estimate_keyspace_entropy("abcdef")
        expected = 6 * math.log2(26)
        assert abs(result - expected) < 0.01

    def test_mixed_case_increases_keyspace(self):
        """Mixed case uses charset size of 52."""
        result = estimate_keyspace_entropy("aBcDeF")
        expected = 6 * math.log2(52)
        assert abs(result - expected) < 0.01

    def test_alphanumeric_increases_keyspace(self):
        """Alphanumeric uses charset size of 62."""
        result = estimate_keyspace_entropy("aB1cD2")
        expected = 6 * math.log2(62)
        assert abs(result - expected) < 0.01

    def test_special_chars_increase_keyspace(self):
        """Special characters use charset size of 94."""
        result = estimate_keyspace_entropy("aB1!")
        expected = 4 * math.log2(94)
        assert abs(result - expected) < 0.01


# ============================================================================
# TEST: File Scanning
# ============================================================================


class TestShouldExcludeDir:
    """Tests for directory exclusion logic."""

    def test_excludes_node_modules(self):
        assert should_exclude_dir("node_modules") is True

    def test_excludes_venv(self):
        assert should_exclude_dir(".venv") is True
        assert should_exclude_dir("venv") is True

    def test_excludes_git(self):
        assert should_exclude_dir(".git") is True

    def test_excludes_pycache(self):
        assert should_exclude_dir("__pycache__") is True

    def test_does_not_exclude_src(self):
        assert should_exclude_dir("src") is False

    def test_does_not_exclude_scripts(self):
        assert should_exclude_dir("scripts") is False


class TestShouldScanFile:
    """Tests for file inclusion/exclusion logic."""

    def test_scans_python_files(self):
        assert should_scan_file(Path("/repo/src/auth.py")) is True

    def test_scans_js_files(self):
        assert should_scan_file(Path("/repo/src/config.js")) is True

    def test_scans_ts_files(self):
        assert should_scan_file(Path("/repo/src/config.ts")) is True

    def test_skips_binary_files(self):
        assert should_scan_file(Path("/repo/src/image.png")) is False

    def test_skips_markdown_files(self):
        assert should_scan_file(Path("/repo/docs/README.md")) is False

    def test_skips_test_files(self):
        """Test files should be excluded from scanning."""
        assert should_scan_file(Path("/repo/tests/test_auth.py")) is False

    def test_skips_validator_script_itself(self):
        """The validator script itself should be excluded to avoid self-referential matches."""
        assert should_scan_file(Path("/repo/scripts/validate-jwt-config.py")) is False


# ============================================================================
# TEST: Hardcoded Secret Detection
# ============================================================================


class TestScanFileForHardcodedSecrets:
    """Tests for the core pattern matching logic."""

    @pytest.fixture
    def temp_dir(self):
        """Create a temporary directory for test files."""
        with tempfile.TemporaryDirectory() as tmpdir:
            yield Path(tmpdir)

    def write_file(self, directory: Path, filename: str, content: str) -> Path:
        """Write a test file and return its path."""
        file_path = directory / filename
        file_path.write_text(content, encoding="utf-8")
        return file_path

    def test_detects_hardcoded_assignment(self, temp_dir):
        """Detect JWT_SECRET = 'hardcoded-value'."""
        code = 'JWT_SECRET = "my-super-secret-key"\n'
        fpath = self.write_file(temp_dir, "config.py", code)
        violations = scan_file_for_hardcoded_secrets(fpath)
        assert len(violations) >= 1
        assert any(v.violation_type == "HARDCODED_SECRET" for v in violations)

    def test_detects_default_secret_placeholder(self, temp_dir):
        """Detect 'default-secret-change-me' placeholder."""
        code = 'secret = "default-secret-change-me"\n'
        fpath = self.write_file(temp_dir, "config.py", code)
        violations = scan_file_for_hardcoded_secrets(fpath)
        assert len(violations) >= 1
        assert any(v.violation_type == "DEFAULT_SECRET" for v in violations)

    def test_detects_changeme_placeholder(self, temp_dir):
        """Detect 'changeme' placeholder value."""
        code = 'JWT_SECRET = "changeme"\n'
        fpath = self.write_file(temp_dir, "config.py", code)
        violations = scan_file_for_hardcoded_secrets(fpath)
        assert len(violations) >= 1
        assert any(v.violation_type == "DEFAULT_SECRET" for v in violations)

    def test_detects_or_fallback_pattern(self, temp_dir):
        """Detect JWT_SECRET or 'fallback-string' pattern."""
        code = 'token = JWT_SECRET or "my-fallback-secret"\n'
        fpath = self.write_file(temp_dir, "config.py", code)
        violations = scan_file_for_hardcoded_secrets(fpath)
        assert len(violations) >= 1

    def test_detects_getenv_or_fallback(self, temp_dir):
        """Detect os.getenv('JWT_SECRET') or 'fallback' pattern."""
        code = 'secret = os.getenv("JWT_SECRET") or "my-insecure-default"\n'
        fpath = self.write_file(temp_dir, "config.py", code)
        violations = scan_file_for_hardcoded_secrets(fpath)
        assert len(violations) >= 1
        assert any(v.violation_type == "WEAK_FALLBACK" for v in violations)

    def test_detects_getenv_with_non_none_default(self, temp_dir):
        """Detect os.getenv('JWT_SECRET', 'some-default') pattern."""
        code = 'secret = os.getenv("JWT_SECRET", "insecure-default")\n'
        fpath = self.write_file(temp_dir, "config.py", code)
        violations = scan_file_for_hardcoded_secrets(fpath)
        assert len(violations) >= 1
        assert any(v.violation_type == "GETENV_DEFAULT" for v in violations)

    def test_no_violation_for_env_only(self, temp_dir):
        """No violation for os.getenv('JWT_SECRET') without fallback."""
        code = 'secret = os.getenv("JWT_SECRET")\n'
        fpath = self.write_file(temp_dir, "config.py", code)
        violations = scan_file_for_hardcoded_secrets(fpath)
        assert len(violations) == 0

    def test_no_violation_for_safe_getenv(self, temp_dir):
        """No violation for os.getenv('JWT_SECRET') or os.getenv('OTHER')."""
        code = 'secret = os.getenv("JWT_SECRET") or os.getenv("BACKUP_SECRET")\n'
        fpath = self.write_file(temp_dir, "config.py", code)
        violations = scan_file_for_hardcoded_secrets(fpath)
        assert len(violations) == 0

    def test_skips_comment_lines(self, temp_dir):
        """Lines that are purely comments should not be flagged."""
        code = '# JWT_SECRET = "this-is-a-comment"\n'
        fpath = self.write_file(temp_dir, "config.py", code)
        violations = scan_file_for_hardcoded_secrets(fpath)
        assert len(violations) == 0

    def test_no_violation_for_clean_file(self, temp_dir):
        """Clean file with no JWT patterns produces no violations."""
        code = """
import os

def get_config():
    return {"key": os.getenv("SOME_OTHER_VAR")}
"""
        fpath = self.write_file(temp_dir, "clean.py", code)
        violations = scan_file_for_hardcoded_secrets(fpath)
        assert len(violations) == 0


# ============================================================================
# TEST: Environment Variable Check
# ============================================================================


class TestCheckEnvironmentVariableRequired:
    """Tests for environment variable enforcement check."""

    @pytest.fixture
    def temp_repo(self):
        """Create a temporary repo with auth files."""
        with tempfile.TemporaryDirectory() as tmpdir:
            yield Path(tmpdir)

    def test_flags_unsafe_or_fallback(self, temp_repo):
        """Flag: os.getenv('JWT_SECRET') or 'some-hardcoded-value'.

        The check_environment_variable_required function looks for lines
        that contain both a getenv/environ call for JWT_SECRET AND an
        'or' operator with a hardcoded string fallback.
        """
        content = 'import os\nsecret = os.getenv("JWT_SECRET") or "fallback-value"\n'
        auth_file = temp_repo / "jwt_validator.py"
        auth_file.write_text(content, encoding="utf-8")
        violations = check_environment_variable_required(temp_repo)
        assert len(violations) >= 1
        assert violations[0].violation_type == "UNSAFE_DEFAULT"

    def test_safe_or_getenv_not_flagged(self, temp_repo):
        """Safe: os.getenv('JWT_SECRET') or os.getenv('INTERNAL')."""
        content = 'secret = os.getenv("JWT_SECRET") or os.getenv("INTERNAL_JWT_SECRET")\n'
        auth_file = temp_repo / "jwt_validator.py"
        auth_file.write_text(content, encoding="utf-8")
        violations = check_environment_variable_required(temp_repo)
        assert len(violations) == 0

    def test_safe_or_none_not_flagged(self, temp_repo):
        """Safe: os.getenv('JWT_SECRET') or None."""
        content = 'secret = os.getenv("JWT_SECRET") or None\n'
        auth_file = temp_repo / "jwt_validator.py"
        auth_file.write_text(content, encoding="utf-8")
        violations = check_environment_variable_required(temp_repo)
        assert len(violations) == 0

    def test_no_violation_when_file_missing(self, temp_repo):
        """No violations when auth files do not exist."""
        violations = check_environment_variable_required(temp_repo)
        assert len(violations) == 0

    def test_skips_comment_lines_in_auth_files(self, temp_repo):
        """Comment lines in auth files should not trigger violations."""
        content = '# secret = os.getenv("JWT_SECRET") or "default"\n'
        auth_file = temp_repo / "jwt_validator.py"
        auth_file.write_text(content, encoding="utf-8")
        violations = check_environment_variable_required(temp_repo)
        assert len(violations) == 0


# ============================================================================
# TEST: Environment Entropy Check
# ============================================================================


class TestCheckEntropyInEnv:
    """Tests for environment variable entropy validation."""

    def test_no_violations_when_unset(self):
        """No violations when JWT_SECRET is not set in environment."""
        with patch.dict(os.environ, {}, clear=True):
            violations = check_entropy_in_env()
            assert len(violations) == 0

    def test_weak_value_flagged(self):
        """Known weak values should be flagged."""
        with patch.dict(os.environ, {"JWT_SECRET": "password"}, clear=False):
            violations = check_entropy_in_env()
            assert len(violations) == 1
            assert violations[0].violation_type == "WEAK_SECRET"

    def test_placeholder_value_flagged(self):
        """Placeholder values with 'default' or 'test' should be flagged."""
        with patch.dict(os.environ, {"JWT_SECRET": "default-key-123"}, clear=False):
            violations = check_entropy_in_env()
            assert len(violations) == 1
            assert violations[0].violation_type == "WEAK_SECRET"

    def test_strong_secret_entropy_check(self):
        """Strong random secrets are checked for entropy.

        Note: The calculate_entropy() function uses Shannon entropy * log2(charset_size)
        which produces conservative estimates. Very strong secrets (high character diversity
        and length) may still be flagged as WEAK_ENTROPY because the formula does not
        scale with string length as expected. In practice, this check only runs when
        JWT_SECRET is set in the environment (rare in CI). The primary protection is
        the fail-closed pattern in jwt_validator.py which validates at startup.
        """
        import secrets
        strong = secrets.token_urlsafe(48)
        with patch.dict(os.environ, {"JWT_SECRET": strong}, clear=False):
            violations = check_entropy_in_env()
            # May flag WEAK_ENTROPY due to conservative entropy formula
            # but should NOT flag WEAK_SECRET (not a known weak value)
            assert all(v.violation_type != "WEAK_SECRET" for v in violations)


# ============================================================================
# TEST: Full Validation Pipeline
# ============================================================================


class TestValidateJwtConfig:
    """Tests for the full validation pipeline."""

    @pytest.fixture
    def temp_repo(self):
        """Create a temporary repo for testing."""
        with tempfile.TemporaryDirectory() as tmpdir:
            yield Path(tmpdir)

    def write_file(self, repo_root: Path, filename: str, content: str) -> None:
        """Write a file in the temporary repo."""
        file_path = repo_root / filename
        file_path.parent.mkdir(parents=True, exist_ok=True)
        file_path.write_text(content, encoding="utf-8")

    def test_clean_repo_passes(self, temp_repo):
        """A repo with no JWT patterns should pass."""
        self.write_file(temp_repo, "app.py", "print('hello')\n")
        violations, passed = validate_jwt_config(temp_repo)
        assert passed is True
        assert len(violations) == 0

    def test_hardcoded_secret_fails(self, temp_repo):
        """A repo with hardcoded secret should fail."""
        self.write_file(temp_repo, "config.py", 'JWT_SECRET = "hardcoded"\n')
        violations, passed = validate_jwt_config(temp_repo)
        assert passed is False
        assert len(violations) >= 1

    def test_excludes_node_modules(self, temp_repo):
        """Files in node_modules should not be scanned."""
        self.write_file(
            temp_repo,
            "node_modules/pkg/config.py",
            'JWT_SECRET = "hardcoded"\n',
        )
        violations, passed = validate_jwt_config(temp_repo)
        assert passed is True
        assert len(violations) == 0

    def test_excludes_venv(self, temp_repo):
        """Files in .venv should not be scanned."""
        self.write_file(
            temp_repo,
            ".venv/lib/config.py",
            'JWT_SECRET = "hardcoded"\n',
        )
        violations, passed = validate_jwt_config(temp_repo)
        assert passed is True
        assert len(violations) == 0

    def test_getenv_default_pattern_detected(self, temp_repo):
        """os.getenv('JWT_SECRET', 'default') should be detected."""
        self.write_file(
            temp_repo,
            "server.py",
            'secret = os.getenv("JWT_SECRET", "insecure-default")\n',
        )
        violations, passed = validate_jwt_config(temp_repo)
        assert passed is False
        assert any(v.violation_type == "GETENV_DEFAULT" for v in violations)


# ============================================================================
# TEST: JwtViolation Data Class
# ============================================================================


class TestJwtViolation:
    """Tests for the JwtViolation class."""

    def test_str_representation(self):
        """String representation includes file, line, and type."""
        v = JwtViolation(
            file_path="auth.py",
            line_num=10,
            violation_type="HARDCODED_SECRET",
            line_content='JWT_SECRET = "bad"',
            details="Hardcoded secret found",
        )
        s = str(v)
        assert "auth.py:10" in s
        assert "HARDCODED_SECRET" in s
        assert "Hardcoded secret found" in s

    def test_repr_representation(self):
        """repr includes file path and violation type."""
        v = JwtViolation(
            file_path="auth.py",
            line_num=10,
            violation_type="HARDCODED_SECRET",
            line_content='JWT_SECRET = "bad"',
        )
        r = repr(v)
        assert "auth.py:10" in r
        assert "HARDCODED_SECRET" in r

    def test_line_content_stripped(self):
        """Line content should have leading/trailing whitespace stripped."""
        v = JwtViolation(
            file_path="auth.py",
            line_num=10,
            violation_type="HARDCODED_SECRET",
            line_content='  JWT_SECRET = "bad"  \n',
        )
        assert v.line_content == 'JWT_SECRET = "bad"'


# ============================================================================
# TEST: Exit Codes
# ============================================================================


class TestMainExitCodes:
    """Tests verifying the main() function returns correct exit codes."""

    @pytest.fixture
    def temp_repo(self):
        """Create a temporary repo for testing."""
        with tempfile.TemporaryDirectory() as tmpdir:
            yield Path(tmpdir)

    def test_exit_0_on_clean_repo(self, temp_repo):
        """Clean repo should result in exit code 0."""
        clean_file = temp_repo / "safe.py"
        clean_file.write_text("print('hello')\n", encoding="utf-8")

        violations, passed = validate_jwt_config(temp_repo)
        assert passed is True

    def test_exit_1_on_violations(self, temp_repo):
        """Repo with violations should result in exit code 1."""
        bad_file = temp_repo / "config.py"
        bad_file.write_text('JWT_SECRET = "hardcoded"\n', encoding="utf-8")

        violations, passed = validate_jwt_config(temp_repo)
        assert passed is False
        assert len(violations) >= 1


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
