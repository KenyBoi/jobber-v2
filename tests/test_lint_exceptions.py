"""
Tests for exception pattern linter (scripts/lint-exceptions.py).

These tests verify that the AST-based linter correctly:
1. Detects bare except clauses (handler.type is None)
2. Detects overly-broad except Exception handlers
3. Detects except BaseException handlers
4. Whitelists safe patterns (test files, CLI handlers, signal handlers)
5. Reports violations with correct severity levels
6. Supports whitelist file mechanism
7. Differentiates critical path vs non-critical path exit codes
8. Supports --strict mode
"""

import pytest
import tempfile
import json
from pathlib import Path
from unittest.mock import patch
import sys
import importlib.util

# Import the linter module dynamically (it's a script, not a package)
script_path = Path(__file__).parent.parent / 'scripts' / 'lint-exceptions.py'
spec = importlib.util.spec_from_file_location("lint_exceptions", script_path)
lint_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(lint_module)

ExceptionPatternLinter = lint_module.ExceptionPatternLinter
Violation = lint_module.Violation


class TestASTBasedDetection:
    """Test that the linter uses AST parsing for accurate detection."""

    @pytest.fixture
    def temp_repo(self):
        """Create a temporary repository for testing."""
        with tempfile.TemporaryDirectory() as tmpdir:
            yield Path(tmpdir)

    def write_test_file(self, repo_root: Path, filename: str, content: str) -> None:
        """Write a test file with the given content."""
        file_path = repo_root / filename
        file_path.parent.mkdir(parents=True, exist_ok=True)
        file_path.write_text(content)

    def test_detects_bare_except_via_ast(self, temp_repo):
        """AST: bare except has handler.type is None."""
        code = '''
def risky_function():
    try:
        dangerous_operation()
    except:
        pass
'''
        self.write_test_file(temp_repo, 'module.py', code)
        linter = ExceptionPatternLinter(temp_repo)
        result = linter.lint()

        assert not result, "Should detect bare except"
        assert len(linter.violations) == 1
        assert linter.violations[0].violation_type == "bare_except"
        assert linter.violations[0].line_number == 5

    def test_detects_broad_exception_via_ast(self, temp_repo):
        """AST: except Exception has handler.type.id == 'Exception'."""
        code = '''
def risky_function():
    try:
        dangerous_operation()
    except Exception as e:
        logger.error(f"Error: {e}")
'''
        self.write_test_file(temp_repo, 'module.py', code)
        linter = ExceptionPatternLinter(temp_repo)
        result = linter.lint()

        assert not result, "Should detect except Exception"
        assert len(linter.violations) == 1
        assert linter.violations[0].violation_type == "broad_exception"

    def test_detects_baseexception_via_ast(self, temp_repo):
        """AST: except BaseException has handler.type.id == 'BaseException'."""
        code = '''
def risky_function():
    try:
        dangerous_operation()
    except BaseException as e:
        logger.error(f"Error: {e}")
'''
        self.write_test_file(temp_repo, 'module.py', code)
        linter = ExceptionPatternLinter(temp_repo)
        result = linter.lint()

        assert not result, "Should detect except BaseException"
        assert len(linter.violations) == 1
        assert linter.violations[0].violation_type == "baseexception"
        assert linter.violations[0].severity == "CRITICAL"

    def test_no_false_positive_on_specific_exceptions(self, temp_repo):
        """AST: specific exception types should not be flagged."""
        code = '''
import requests
import json

def safe_function():
    try:
        response = requests.get("http://example.com")
        return response.json()
    except requests.Timeout:
        logger.warning("Timeout")
        return None
    except requests.ConnectionError:
        logger.warning("Connection error")
        return None
    except json.JSONDecodeError:
        logger.error("Invalid JSON")
        return None
    except KeyError as e:
        logger.error(f"Missing key: {e}")
        return None
'''
        self.write_test_file(temp_repo, 'safe.py', code)
        linter = ExceptionPatternLinter(temp_repo)
        result = linter.lint()

        assert result, "Specific exceptions should not be flagged"
        assert len(linter.violations) == 0

    def test_no_false_positive_on_comments(self, temp_repo):
        """AST: comments containing 'except Exception' should not trigger."""
        code = '''
# This code used to have: except Exception as e:
# but it was fixed to use specific exceptions
def safe_function():
    try:
        do_something()
    except ValueError:
        pass
'''
        self.write_test_file(temp_repo, 'commented.py', code)
        linter = ExceptionPatternLinter(temp_repo)
        result = linter.lint()

        assert result, "Comments should not trigger violations"
        assert len(linter.violations) == 0

    def test_no_false_positive_on_string_literals(self, temp_repo):
        """AST: string literals containing 'except Exception' should not trigger."""
        code = '''
def show_example():
    example = """
    try:
        something()
    except Exception as e:
        handle(e)
    """
    print(example)
'''
        self.write_test_file(temp_repo, 'strings.py', code)
        linter = ExceptionPatternLinter(temp_repo)
        result = linter.lint()

        assert result, "String literals should not trigger violations"
        assert len(linter.violations) == 0

    def test_detects_exception_without_as_clause(self, temp_repo):
        """AST: except Exception: without 'as' clause should be detected."""
        code = '''
def function():
    try:
        do_something()
    except Exception:
        pass
'''
        self.write_test_file(temp_repo, 'module.py', code)
        linter = ExceptionPatternLinter(temp_repo)
        result = linter.lint()

        assert not result
        assert len(linter.violations) == 1
        assert linter.violations[0].violation_type == "broad_exception"

    def test_handles_syntax_errors_gracefully(self, temp_repo):
        """AST: files with syntax errors should be skipped without crashing."""
        code = '''
def broken(
    # missing closing paren
'''
        self.write_test_file(temp_repo, 'broken.py', code)
        linter = ExceptionPatternLinter(temp_repo)
        result = linter.lint()

        assert result, "Syntax error files should be skipped"
        assert len(linter.violations) == 0

    def test_handles_encoding_errors_gracefully(self, temp_repo):
        """AST: files with encoding issues should be handled gracefully."""
        file_path = temp_repo / 'encoding.py'
        with open(file_path, 'wb') as f:
            f.write(b'\xff\xfe# coding issue\ndef foo():\n    pass\n')

        linter = ExceptionPatternLinter(temp_repo)
        result = linter.lint()

        assert isinstance(result, bool)

    def test_detects_multiple_violations_in_one_file(self, temp_repo):
        """AST: should detect all violations in a single file."""
        code = '''
def func1():
    try:
        call1()
    except:
        pass

def func2():
    try:
        call2()
    except Exception as e:
        pass

def func3():
    try:
        call3()
    except BaseException:
        pass
'''
        self.write_test_file(temp_repo, 'multi.py', code)
        linter = ExceptionPatternLinter(temp_repo)
        linter.lint()

        assert len(linter.violations) == 3
        types = {v.violation_type for v in linter.violations}
        assert types == {"bare_except", "broad_exception", "baseexception"}


class TestWhitelistMechanism:
    """Test the whitelist file and auto-whitelist features."""

    @pytest.fixture
    def temp_repo(self):
        """Create a temporary repository for testing."""
        with tempfile.TemporaryDirectory() as tmpdir:
            yield Path(tmpdir)

    def write_test_file(self, repo_root: Path, filename: str, content: str) -> None:
        """Write a test file with the given content."""
        file_path = repo_root / filename
        file_path.parent.mkdir(parents=True, exist_ok=True)
        file_path.write_text(content)

    def test_whitelist_file_suppresses_violations(self, temp_repo):
        """Whitelist file entries should suppress matching violations."""
        code = '''
def function():
    try:
        do_something()
    except Exception as e:
        handle(e)
'''
        self.write_test_file(temp_repo, 'module.py', code)

        whitelist_path = temp_repo / 'whitelist.txt'
        whitelist_path.write_text('module.py:5\n')

        linter = ExceptionPatternLinter(temp_repo, whitelist_path=whitelist_path)
        result = linter.lint()

        assert result, "Whitelisted violation should be suppressed"
        assert len(linter.violations) == 0
        assert linter._whitelisted_count == 1

    def test_auto_whitelist_test_files(self, temp_repo):
        """Test files (test_*.py) should be auto-whitelisted."""
        code = '''
def test_something():
    try:
        risky_call()
    except Exception as e:
        assert str(e) == "expected"
'''
        self.write_test_file(temp_repo, 'test_module.py', code)
        linter = ExceptionPatternLinter(temp_repo)
        result = linter.lint()

        assert result, "Test files should be auto-whitelisted"
        assert len(linter.violations) == 0

    def test_auto_whitelist_conftest(self, temp_repo):
        """conftest.py files should be auto-whitelisted."""
        code = '''
import pytest

@pytest.fixture
def db_connection():
    try:
        conn = connect()
        yield conn
    except Exception:
        pytest.skip("DB unavailable")
'''
        self.write_test_file(temp_repo, 'conftest.py', code)
        linter = ExceptionPatternLinter(temp_repo)
        result = linter.lint()

        assert result, "conftest.py should be auto-whitelisted"

    def test_auto_whitelist_tests_directory(self, temp_repo):
        """Files inside tests/ directory should be auto-whitelisted."""
        code = '''
def helper():
    try:
        call()
    except Exception:
        pass
'''
        self.write_test_file(temp_repo, 'tests/helpers.py', code)
        linter = ExceptionPatternLinter(temp_repo)
        result = linter.lint()

        assert result, "tests/ directory files should be auto-whitelisted"

    def test_auto_whitelist_signal_handler_context(self, temp_repo):
        """Signal handlers should be auto-whitelisted via context detection."""
        code = '''
import signal

def signal_handler(sig, frame):
    try:
        cleanup()
    except Exception:
        pass
    sys.exit(0)

signal.signal(signal.SIGINT, signal_handler)
'''
        self.write_test_file(temp_repo, 'daemon.py', code)
        linter = ExceptionPatternLinter(temp_repo)
        result = linter.lint()

        assert result, "Signal handlers should be auto-whitelisted"

    def test_auto_whitelist_cli_argparse_context(self, temp_repo):
        """CLI argparse contexts should be auto-whitelisted."""
        code = '''
import argparse

parser = argparse.ArgumentParser()
parser.add_argument("--option")
args = parser.parse_args()

try:
    run(args)
except Exception as e:
    print(f"Error: {e}")
'''
        self.write_test_file(temp_repo, 'cli_tool.py', code)
        linter = ExceptionPatternLinter(temp_repo)
        result = linter.lint()

        assert result, "CLI argparse contexts should be auto-whitelisted"

    def test_whitelist_file_with_comments_and_blanks(self, temp_repo):
        """Whitelist file should handle comments and blank lines."""
        code = '''
def function():
    try:
        do_something()
    except Exception:
        pass
'''
        self.write_test_file(temp_repo, 'module.py', code)

        whitelist_path = temp_repo / 'whitelist.txt'
        whitelist_path.write_text(
            '# This is a comment\n'
            '\n'
            '# Another comment\n'
            'module.py:5\n'
            '\n'
        )

        linter = ExceptionPatternLinter(temp_repo, whitelist_path=whitelist_path)
        result = linter.lint()

        assert result, "Whitelist with comments/blanks should work"

    def test_missing_whitelist_file_is_safe(self, temp_repo):
        """Missing whitelist file should not cause errors."""
        code = '''
def function():
    try:
        do_something()
    except Exception:
        pass
'''
        self.write_test_file(temp_repo, 'module.py', code)

        nonexistent = temp_repo / 'nonexistent.txt'
        linter = ExceptionPatternLinter(temp_repo, whitelist_path=nonexistent)
        result = linter.lint()

        assert not result
        assert len(linter.violations) == 1


class TestCriticalPathDetection:
    """Test critical path identification and severity assignment."""

    @pytest.fixture
    def temp_repo(self):
        """Create a temporary repository for testing."""
        with tempfile.TemporaryDirectory() as tmpdir:
            yield Path(tmpdir)

    def write_test_file(self, repo_root: Path, filename: str, content: str) -> None:
        """Write a test file with the given content."""
        file_path = repo_root / filename
        file_path.parent.mkdir(parents=True, exist_ok=True)
        file_path.write_text(content)

    def test_broker_file_is_critical_path(self, temp_repo):
        """Files with 'broker' in name should be critical paths."""
        code = '''
def submit():
    try:
        call_api()
    except Exception as e:
        handle(e)
'''
        self.write_test_file(temp_repo, 'my_broker_client.py', code)
        linter = ExceptionPatternLinter(temp_repo)
        linter.lint()

        assert len(linter.violations) == 1
        assert linter.violations[0].is_critical_path
        assert linter.violations[0].severity == "HIGH"

    def test_run_futures_is_critical_path(self, temp_repo):
        """Files with 'run_futures' in name should be critical paths."""
        code = '''
def main():
    try:
        run()
    except Exception as e:
        handle(e)
'''
        self.write_test_file(temp_repo, 'run_futures_strategies.py', code)
        linter = ExceptionPatternLinter(temp_repo)
        linter.lint()

        assert linter.violations[0].is_critical_path
        assert linter.violations[0].severity == "HIGH"

    def test_ledger_file_is_critical_path(self, temp_repo):
        """Files with 'ledger' in name should be critical paths."""
        code = '''
def save():
    try:
        write()
    except Exception as e:
        handle(e)
'''
        self.write_test_file(temp_repo, 'futures_position_ledger.py', code)
        linter = ExceptionPatternLinter(temp_repo)
        linter.lint()

        assert linter.violations[0].is_critical_path

    def test_order_file_is_critical_path(self, temp_repo):
        """Files with 'order' in name should be critical paths."""
        code = '''
def submit():
    try:
        call_api()
    except Exception as e:
        handle(e)
'''
        self.write_test_file(temp_repo, 'order_executor.py', code)
        linter = ExceptionPatternLinter(temp_repo)
        linter.lint()

        assert linter.violations[0].is_critical_path
        assert linter.violations[0].severity == "HIGH"

    def test_non_critical_file_is_medium_severity(self, temp_repo):
        """Non-critical files should get MEDIUM severity for broad_exception."""
        code = '''
def function():
    try:
        call()
    except Exception:
        pass
'''
        self.write_test_file(temp_repo, 'utility_helper.py', code)
        linter = ExceptionPatternLinter(temp_repo)
        linter.lint()

        assert len(linter.violations) == 1
        assert not linter.violations[0].is_critical_path
        assert linter.violations[0].severity == "MEDIUM"

    def test_bare_except_always_critical_severity(self, temp_repo):
        """Bare except should always be CRITICAL regardless of file path."""
        code = '''
def function():
    try:
        call()
    except:
        pass
'''
        self.write_test_file(temp_repo, 'utility.py', code)
        linter = ExceptionPatternLinter(temp_repo)
        linter.lint()

        assert linter.violations[0].severity == "CRITICAL"


class TestExitCodeBehavior:
    """Test exit code logic for strict vs normal mode."""

    @pytest.fixture
    def temp_repo(self):
        """Create a temporary repository for testing."""
        with tempfile.TemporaryDirectory() as tmpdir:
            yield Path(tmpdir)

    def write_test_file(self, repo_root: Path, filename: str, content: str) -> None:
        """Write a test file with the given content."""
        file_path = repo_root / filename
        file_path.parent.mkdir(parents=True, exist_ok=True)
        file_path.write_text(content)

    def test_exit_code_0_no_violations(self, temp_repo):
        """Exit code 0 when no violations."""
        code = '''
def function():
    try:
        call()
    except ValueError:
        pass
'''
        self.write_test_file(temp_repo, 'clean.py', code)
        linter = ExceptionPatternLinter(temp_repo)
        linter.lint()

        assert linter.get_exit_code() == 0

    def test_exit_code_1_critical_path_normal_mode(self, temp_repo):
        """Exit code 1 in normal mode when critical path violations exist."""
        code = '''
def submit():
    try:
        call()
    except Exception:
        pass
'''
        self.write_test_file(temp_repo, 'broker_client.py', code)
        linter = ExceptionPatternLinter(temp_repo, strict=False)
        linter.lint()

        assert linter.get_exit_code() == 1

    def test_exit_code_0_non_critical_normal_mode(self, temp_repo):
        """Exit code 0 in normal mode when only non-critical violations exist."""
        code = '''
def function():
    try:
        call()
    except Exception:
        pass
'''
        self.write_test_file(temp_repo, 'utility.py', code)
        linter = ExceptionPatternLinter(temp_repo, strict=False)
        linter.lint()

        assert linter.get_exit_code() == 0, \
            "Non-critical violations should exit 0 in normal mode"

    def test_exit_code_1_non_critical_strict_mode(self, temp_repo):
        """Exit code 1 in strict mode when ANY violations exist."""
        code = '''
def function():
    try:
        call()
    except Exception:
        pass
'''
        self.write_test_file(temp_repo, 'utility.py', code)
        linter = ExceptionPatternLinter(temp_repo, strict=True)
        linter.lint()

        assert linter.get_exit_code() == 1, \
            "Strict mode should exit 1 on any violation"


class TestDirectoryExclusion:
    """Test that excluded directories are properly skipped."""

    @pytest.fixture
    def temp_repo(self):
        """Create a temporary repository for testing."""
        with tempfile.TemporaryDirectory() as tmpdir:
            yield Path(tmpdir)

    def write_test_file(self, repo_root: Path, filename: str, content: str) -> None:
        """Write a test file with the given content."""
        file_path = repo_root / filename
        file_path.parent.mkdir(parents=True, exist_ok=True)
        file_path.write_text(content)

    def test_excludes_venv_directory(self, temp_repo):
        """Files in venv/ should be excluded."""
        code = '''
try:
    x = 1
except Exception:
    pass
'''
        self.write_test_file(temp_repo, 'venv/lib/site.py', code)
        linter = ExceptionPatternLinter(temp_repo)
        linter.lint()

        assert len(linter.violations) == 0

    def test_excludes_pycache_directory(self, temp_repo):
        """Files in __pycache__/ should be excluded."""
        code = '''
try:
    x = 1
except Exception:
    pass
'''
        self.write_test_file(temp_repo, '__pycache__/module.py', code)
        linter = ExceptionPatternLinter(temp_repo)
        linter.lint()

        assert len(linter.violations) == 0

    def test_excludes_node_modules(self, temp_repo):
        """Files in node_modules/ should be excluded."""
        code = '''
try:
    x = 1
except Exception:
    pass
'''
        self.write_test_file(temp_repo, 'node_modules/package/script.py', code)
        linter = ExceptionPatternLinter(temp_repo)
        linter.lint()

        assert len(linter.violations) == 0


class TestReporting:
    """Test report output formats."""

    @pytest.fixture
    def temp_repo(self):
        """Create a temporary repository for testing."""
        with tempfile.TemporaryDirectory() as tmpdir:
            yield Path(tmpdir)

    def write_test_file(self, repo_root: Path, filename: str, content: str) -> None:
        """Write a test file with the given content."""
        file_path = repo_root / filename
        file_path.parent.mkdir(parents=True, exist_ok=True)
        file_path.write_text(content)

    def test_json_output_format(self, temp_repo, capsys):
        """JSON output should contain all required fields."""
        code = '''
try:
    x = 1
except Exception as e:
    pass
'''
        self.write_test_file(temp_repo, 'module.py', code)
        linter = ExceptionPatternLinter(temp_repo)
        linter.lint()
        linter.report(json_output=True)

        captured = capsys.readouterr()
        output = json.loads(captured.out)

        assert "scanned_files" in output
        assert "total_violations" in output
        assert "whitelisted_count" in output
        assert "critical_path_violations" in output
        assert "violations_by_type" in output
        assert "violations_by_severity" in output
        assert "violations" in output
        assert len(output["violations"]) > 0

    def test_json_violation_structure(self, temp_repo, capsys):
        """Each violation in JSON should have all fields."""
        code = '''
try:
    x = 1
except Exception as e:
    pass
'''
        self.write_test_file(temp_repo, 'module.py', code)
        linter = ExceptionPatternLinter(temp_repo)
        linter.lint()
        linter.report(json_output=True)

        captured = capsys.readouterr()
        output = json.loads(captured.out)
        violation = output["violations"][0]

        assert "file" in violation
        assert "line_number" in violation
        assert "violation_type" in violation
        assert "line_content" in violation
        assert "severity" in violation
        assert "is_critical_path" in violation
        assert "context_lines" in violation

    def test_text_report_contains_ast_header(self, temp_repo, capsys):
        """Text report should contain the AST-based header."""
        code = '''
try:
    x = 1
except ValueError:
    pass
'''
        self.write_test_file(temp_repo, 'clean.py', code)
        linter = ExceptionPatternLinter(temp_repo)
        linter.lint()
        linter.report()

        captured = capsys.readouterr()
        assert "AST-based" in captured.out
        assert "[OK] No violations found!" in captured.out

    def test_violation_to_dict(self, temp_repo):
        """Violations should be serializable to dict."""
        code = '''
try:
    x = 1
except Exception as e:
    pass
'''
        self.write_test_file(temp_repo, 'module.py', code)
        linter = ExceptionPatternLinter(temp_repo)
        linter.lint()

        violation = linter.violations[0]
        v_dict = violation.to_dict()

        assert isinstance(v_dict, dict)
        assert "file" in v_dict
        assert "line_number" in v_dict
        assert "violation_type" in v_dict
        assert "is_critical_path" in v_dict


class TestFailFast:
    """Test fail-fast mode."""

    @pytest.fixture
    def temp_repo(self):
        """Create a temporary repository for testing."""
        with tempfile.TemporaryDirectory() as tmpdir:
            yield Path(tmpdir)

    def write_test_file(self, repo_root: Path, filename: str, content: str) -> None:
        """Write a test file with the given content."""
        file_path = repo_root / filename
        file_path.parent.mkdir(parents=True, exist_ok=True)
        file_path.write_text(content)

    def test_fail_fast_stops_after_first_file(self, temp_repo):
        """Fail-fast mode should stop scanning after first violation found."""
        code = '''
try:
    x = 1
except Exception:
    pass
'''
        self.write_test_file(temp_repo, 'aaa.py', code)
        self.write_test_file(temp_repo, 'bbb.py', code)
        self.write_test_file(temp_repo, 'ccc.py', code)

        linter = ExceptionPatternLinter(temp_repo, fail_fast=True)
        result = linter.lint()

        assert not result
        files_with_violations = set(v.file for v in linter.violations)
        assert len(files_with_violations) == 1


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
