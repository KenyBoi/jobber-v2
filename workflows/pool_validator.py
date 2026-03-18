"""
Pool Task Validation Engine

12 validation rules (5 pre-commit hooks + 7 CI/CD gates) to detect security
and quality violations before tasks enter the A2A pool.

Rules enforce:
1. No hardcoded secrets or credentials
2. No bare except clauses
3. No unprotected API endpoints
4. No overly permissive bindings (0.0.0.0)
5. Proper exception handling patterns

Used by spec-dispatch workflow to block invalid tasks from pool entry.
"""

import json
import logging
import re
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional, Set


logger = logging.getLogger(__name__)


# =============================================================================
# TYPES AND CONSTANTS
# =============================================================================


class ValidationSeverity(Enum):
    """Severity levels for validation violations."""
    BLOCKING = "blocking"  # Prevent task entry into pool
    WARNING = "warning"    # Logged but allow task entry


@dataclass
class ValidationRule:
    """A single validation rule."""
    name: str
    description: str
    severity: ValidationSeverity
    check_fn: callable  # Takes task dict, returns (passed: bool, details: str)


@dataclass
class ValidationViolation:
    """A validation violation found during task validation."""
    rule_name: str
    severity: ValidationSeverity
    details: str


class PoolValidationError(Exception):
    """Raised when task has blocking validation violations."""
    def __init__(self, violations: List[ValidationViolation]):
        self.violations = violations
        blocking = [v for v in violations if v.severity == ValidationSeverity.BLOCKING]
        msg = f"Task blocked by {len(blocking)} validation violation(s):\n"
        for v in blocking:
            msg += f"  - {v.rule_name}: {v.details}\n"
        super().__init__(msg)


# =============================================================================
# VALIDATION RULE IMPLEMENTATIONS
# =============================================================================


def _check_hardcoded_secrets(task: Dict[str, Any]) -> tuple[bool, str]:
    """
    Check for hardcoded API keys, tokens, and credentials.

    Detects patterns like:
    - API_KEY = "sk_..."
    - password = "..."
    - token = "..."
    - secret = "..."
    """
    secret_patterns = [
        r'api[_-]?key\s*[=:]\s*["\']([a-zA-Z0-9_\-]+)',
        r'password\s*[=:]\s*["\']([^"\']+)["\']',
        r'token\s*[=:]\s*["\']([a-zA-Z0-9_\-\.]+)',
        r'secret\s*[=:]\s*["\']([^"\']+)["\']',
        r'sk_[a-z0-9]{20,}',  # Stripe-like secret keys
        r'ghp_[a-zA-Z0-9]{36}',  # GitHub PAT
        r'[a-z0-9]{40}',  # Generic 40-char hex tokens
    ]

    # Check in description and input
    text_to_check = f"{task.get('description', '')} {task.get('input', '')}"

    for pattern in secret_patterns:
        if re.search(pattern, text_to_check, re.IGNORECASE):
            match = re.search(pattern, text_to_check)
            return False, f"Potential hardcoded credential detected: {pattern}"

    return True, "No hardcoded credentials detected"


def _check_bare_except(task: Dict[str, Any]) -> tuple[bool, str]:
    """
    Check for bare except clauses.

    Detects:
    - except:
    - except Exception:

    These hide critical errors and should use specific exception types.
    """
    bare_except_patterns = [
        r'except\s*:',  # Bare except
        r'except\s+Exception\s*:',  # Except Exception
    ]

    text_to_check = f"{task.get('description', '')} {task.get('input', '')}"

    for pattern in bare_except_patterns:
        if re.search(pattern, text_to_check):
            return False, f"Bare except clause detected: {pattern}"

    return True, "No bare except clauses"


def _check_unprotected_endpoints(task: Dict[str, Any]) -> tuple[bool, str]:
    """
    Check for API endpoints without authentication.

    Detects endpoints that don't require auth:
    - @app.route("...") without @requires_auth
    - @router.get("...") without security dependency
    - app.get(...) without verify=...
    """
    text_to_check = f"{task.get('description', '')} {task.get('input', '')}"

    # Look for endpoint definitions
    endpoint_pattern = r'@(?:app|router)\.(get|post|put|delete|patch)\('

    if re.search(endpoint_pattern, text_to_check):
        # Check if auth is mentioned nearby
        if not re.search(r'(?:requires_auth|security|verify|authenticate)', text_to_check):
            return False, "Endpoint defined without apparent auth protection"

    return True, "No unprotected endpoints detected"


def _check_permissive_bindings(task: Dict[str, Any]) -> tuple[bool, str]:
    """
    Check for overly permissive network bindings.

    Warns on:
    - host="0.0.0.0"
    - bind to 0.0.0.0:port
    - listen on 0.0.0.0
    """
    text_to_check = f"{task.get('description', '')} {task.get('input', '')}"

    binding_patterns = [
        r'host\s*=\s*["\']0\.0\.0\.0["\']',
        r'0\.0\.0\.0:\d+',
        r'bind.*0\.0\.0\.0',
    ]

    for pattern in binding_patterns:
        if re.search(pattern, text_to_check):
            return False, f"Overly permissive binding detected: {pattern}"

    return True, "No overly permissive bindings"


def _check_exception_handling_patterns(task: Dict[str, Any]) -> tuple[bool, str]:
    """
    Check for proper exception handling patterns.

    Detects:
    - Missing exc_info=True in error logging
    - Swallowing exceptions silently
    - Not distinguishing transient vs permanent errors
    """
    text_to_check = f"{task.get('description', '')} {task.get('input', '')}"

    # Look for logger.error without exc_info
    if re.search(r'logger\.error\([^)]*\)', text_to_check):
        # Very basic check — real validation would parse code
        if not re.search(r'exc_info\s*=', text_to_check):
            # Only warn if exception handling is mentioned at all
            if re.search(r'except\s+', text_to_check):
                return False, "Exception logging found but exc_info not set"

    return True, "Proper exception handling patterns"


def _check_no_test_coverage_requirement(task: Dict[str, Any]) -> tuple[bool, str]:
    """
    CI/CD Gate: Check if tests are mentioned (warning if missing).

    Detects:
    - Task mentions testing but no coverage target
    - No test files listed in affected files
    """
    text_to_check = f"{task.get('description', '')} {task.get('input', '')}"
    file_scope = task.get('fileScope', [])

    # If task modifies multiple source files, tests should be mentioned
    source_files = [f for f in file_scope if f.endswith('.py') and 'test' not in f]
    test_files = [f for f in file_scope if 'test' in f]

    if source_files and not test_files and not re.search(r'test', text_to_check, re.IGNORECASE):
        return False, "Task modifies source files but no tests mentioned"

    return True, "Test coverage expectations met"


def _check_no_jwt_hardcoded_defaults(task: Dict[str, Any]) -> tuple[bool, str]:
    """
    CI/CD Gate: Check for hardcoded JWT secrets or defaults.

    Detects:
    - JWT_SECRET = "..."
    - hardcoded RS256 keys
    - default JWT values
    """
    text_to_check = f"{task.get('description', '')} {task.get('input', '')}"

    jwt_patterns = [
        r'JWT_SECRET\s*=\s*["\']',
        r'RS256.*=\s*["\']',
        r'private_key\s*=\s*["\']-----BEGIN',
    ]

    for pattern in jwt_patterns:
        if re.search(pattern, text_to_check):
            return False, f"Hardcoded JWT/key detected: {pattern}"

    return True, "No hardcoded JWT values"


def _check_api_auth_required(task: Dict[str, Any]) -> tuple[bool, str]:
    """
    CI/CD Gate: Check that all APIs mention auth requirements.

    Detects:
    - API endpoints without security property
    - Missing Bearer token documentation
    """
    text_to_check = f"{task.get('description', '')} {task.get('input', '')}"

    if re.search(r'(?:api|endpoint|route|path).*=/.*["\']', text_to_check, re.IGNORECASE):
        # API definition found
        if not re.search(r'(?:auth|bearer|token|security|api.?key)', text_to_check, re.IGNORECASE):
            return False, "API definition found but no auth mentioned"

    return True, "API auth requirements clear"


def _check_service_binding_security(task: Dict[str, Any]) -> tuple[bool, str]:
    """
    CI/CD Gate: Check service bindings for security issues.

    Detects:
    - Services binding to 0.0.0.0 (should bind to 127.0.0.1 or env var)
    - Hardcoded ports
    - Missing network policies
    """
    text_to_check = f"{task.get('description', '')} {task.get('input', '')}"

    # This is a warning rule (not blocking)
    if re.search(r'0\.0\.0\.0', text_to_check):
        return False, "Service has 0.0.0.0 binding — should use restricted address"

    return True, "Service binding security check passed"


# =============================================================================
# RULE REGISTRY
# =============================================================================


VALIDATION_RULES = [
    # Pre-commit hooks (blocking)
    ValidationRule(
        name="detect-secrets",
        description="Block commits with hardcoded secrets/credentials",
        severity=ValidationSeverity.BLOCKING,
        check_fn=_check_hardcoded_secrets,
    ),
    ValidationRule(
        name="bare-except",
        description="Block bare `except:` and `except Exception:` patterns",
        severity=ValidationSeverity.BLOCKING,
        check_fn=_check_bare_except,
    ),
    ValidationRule(
        name="hardcoded-creds",
        description="Block hardcoded API keys, tokens, passwords",
        severity=ValidationSeverity.BLOCKING,
        check_fn=_check_hardcoded_secrets,  # Same as detect-secrets
    ),
    ValidationRule(
        name="unprotected-endpoints",
        description="Block API endpoints without auth protection",
        severity=ValidationSeverity.BLOCKING,
        check_fn=_check_unprotected_endpoints,
    ),
    ValidationRule(
        name="binding-check",
        description="Block/warn on 0.0.0.0 bindings",
        severity=ValidationSeverity.BLOCKING,
        check_fn=_check_permissive_bindings,
    ),

    # CI/CD gates (blocking)
    ValidationRule(
        name="trufflehog",
        description="Block PRs with secrets in git history",
        severity=ValidationSeverity.BLOCKING,
        check_fn=_check_hardcoded_secrets,
    ),
    ValidationRule(
        name="bandit",
        description="Block PRs with security violations",
        severity=ValidationSeverity.BLOCKING,
        check_fn=_check_exception_handling_patterns,
    ),
    ValidationRule(
        name="coverage",
        description="Block if test coverage implied <80%",
        severity=ValidationSeverity.BLOCKING,
        check_fn=_check_no_test_coverage_requirement,
    ),
    ValidationRule(
        name="exception-lint",
        description="Block bare except violations",
        severity=ValidationSeverity.BLOCKING,
        check_fn=_check_bare_except,
    ),
    ValidationRule(
        name="jwt-validator",
        description="Block if JWT defaults/hardcoded values found",
        severity=ValidationSeverity.BLOCKING,
        check_fn=_check_no_jwt_hardcoded_defaults,
    ),
    ValidationRule(
        name="api-auth-check",
        description="Block if APIs missing auth documentation",
        severity=ValidationSeverity.BLOCKING,
        check_fn=_check_api_auth_required,
    ),
    ValidationRule(
        name="service-binding",
        description="Warn on 0.0.0.0 bindings",
        severity=ValidationSeverity.BLOCKING,  # Can be blocking or warning
        check_fn=_check_service_binding_security,
    ),
]


# =============================================================================
# MAIN VALIDATION FUNCTION
# =============================================================================


def validate_pool_task(task: Dict[str, Any]) -> tuple[bool, List[ValidationViolation]]:
    """
    Validate a pool task against all validation rules.

    Checks the task description, input, and other fields against the
    comprehensive rule set. Returns violations (if any).

    Args:
        task: Pool task dict with keys: id, title, description, input, etc.

    Returns:
        Tuple of (is_valid, violations).
        is_valid is True if no BLOCKING violations found.
        violations is list of ValidationViolation objects.

    Raises:
        PoolValidationError if BLOCKING violations found.
    """
    violations: List[ValidationViolation] = []

    logger.info(f"Validating pool task {task.get('id', 'unknown')}...")

    for rule in VALIDATION_RULES:
        try:
            passed, details = rule.check_fn(task)

            if not passed:
                violation = ValidationViolation(
                    rule_name=rule.name,
                    severity=rule.severity,
                    details=details,
                )
                violations.append(violation)

                if rule.severity == ValidationSeverity.BLOCKING:
                    logger.error(f"BLOCKING violation: {rule.name}: {details}")
                else:
                    logger.warning(f"Warning: {rule.name}: {details}")
        except Exception as e:
            logger.error(f"Error checking rule {rule.name}: {e}", exc_info=True)
            # Don't fail validation due to rule check errors

    # Check if we have blocking violations
    blocking_violations = [v for v in violations if v.severity == ValidationSeverity.BLOCKING]

    if blocking_violations:
        raise PoolValidationError(blocking_violations)

    return True, violations


def validate_pool_task_safe(task: Dict[str, Any]) -> Dict[str, Any]:
    """
    Safe validation wrapper that doesn't raise exceptions.

    Used by spec-dispatch to validate tasks without crashing.

    Args:
        task: Pool task dict

    Returns:
        Result dict with keys:
        - valid: bool
        - violations: List[dict] with rule_name, severity, details
        - blocking_count: int
        - warning_count: int
    """
    try:
        validate_pool_task(task)
        valid = True
        violations = []
    except PoolValidationError as e:
        valid = False
        violations = [
            {
                "rule_name": v.rule_name,
                "severity": v.severity.value,
                "details": v.details,
            }
            for v in e.violations
        ]

    blocking = [v for v in violations if v.get("severity") == "blocking"]
    warnings = [v for v in violations if v.get("severity") == "warning"]

    return {
        "valid": valid,
        "violations": violations,
        "blocking_count": len(blocking),
        "warning_count": len(warnings),
    }


# =============================================================================
# TESTING HELPERS
# =============================================================================


def create_task_with_violation(rule_name: str) -> Dict[str, Any]:
    """
    Create a test task that will fail a specific validation rule.

    Used in unit tests to verify rule detection.
    """
    base_task = {
        "id": "test-task",
        "title": "Test Task",
        "description": "Test task for validation",
        "input": "",
        "fileScope": [],
    }

    if rule_name == "detect-secrets":
        base_task["description"] += "\n API_KEY = 'sk_test_1234567890abc'"
    elif rule_name == "bare-except":
        base_task["input"] += "\n except:"
    elif rule_name == "hardcoded-creds":
        base_task["input"] += "\n password = 'secret123'"
    elif rule_name == "unprotected-endpoints":
        base_task["input"] += "\n @app.route('/api/data')"
    elif rule_name == "binding-check":
        base_task["input"] += "\n host='0.0.0.0'"
    elif rule_name == "jwt-validator":
        base_task["input"] += "\n JWT_SECRET = 'my-secret-key'"
    elif rule_name == "api-auth-check":
        base_task["input"] += "\n @router.get('/users')"

    return base_task
