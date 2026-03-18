"""
Tests for Pool Validation Engine.

Tests the 12 validation rules:
1. detect-secrets
2. bare-except
3. hardcoded-creds
4. unprotected-endpoints
5. binding-check
6. trufflehog (alias for detect-secrets)
7. bandit
8. coverage
9. exception-lint (alias for bare-except)
10. jwt-validator
11. api-auth-check
12. service-binding

Test cases:
- test_validate_secrets_violation
- test_validate_bare_except_violation
- test_validate_missing_auth_violation
- test_valid_task_passes
"""

import pytest
from workflows.pool_validator import (
    validate_pool_task,
    validate_pool_task_safe,
    PoolValidationError,
    create_task_with_violation,
)


class TestPoolValidatorSecrets:
    """Test secret detection rules."""

    def test_detect_api_key_secret(self):
        """Test detection of hardcoded API keys."""
        task = {
            "id": "test-1",
            "title": "Test Task",
            "description": "API_KEY = 'sk_test_1234567890'",
            "input": "",
            "fileScope": [],
        }

        with pytest.raises(PoolValidationError) as exc_info:
            validate_pool_task(task)

        assert any("detect-secrets" in str(v.rule_name) for v in exc_info.value.violations)

    def test_detect_password_secret(self):
        """Test detection of hardcoded passwords."""
        task = {
            "id": "test-2",
            "title": "Test Task",
            "description": "password = 'my_secret_password_123'",
            "input": "",
            "fileScope": [],
        }

        with pytest.raises(PoolValidationError) as exc_info:
            validate_pool_task(task)

        violations = [v.rule_name for v in exc_info.value.violations]
        assert any("secret" in rule for rule in violations)

    def test_detect_github_pat(self):
        """Test detection of GitHub Personal Access Tokens."""
        task = {
            "id": "test-3",
            "title": "Test Task",
            "description": "token = 'ghp_1234567890abcdefghijklmnopqrst'",
            "input": "",
            "fileScope": [],
        }

        with pytest.raises(PoolValidationError) as exc_info:
            validate_pool_task(task)

        assert len(exc_info.value.violations) > 0

    def test_no_false_positive_generic_token(self):
        """Test that legitimate references to tokens don't trigger."""
        task = {
            "id": "test-4",
            "title": "Test Task",
            "description": "The token is a JWT passed in the Authorization header",
            "input": "",
            "fileScope": [],
        }

        # Should not raise (no actual secret)
        valid, violations = validate_pool_task_safe(task)
        # Might have warnings but not blocking
        assert all(v["severity"] != "blocking" for v in violations)


class TestPoolValidatorExceptions:
    """Test exception handling rules."""

    def test_bare_except_detected(self):
        """Test detection of bare except clauses."""
        task = {
            "id": "test-5",
            "title": "Test Task",
            "description": "",
            "input": """
try:
    something()
except:
    pass
            """,
            "fileScope": [],
        }

        with pytest.raises(PoolValidationError) as exc_info:
            validate_pool_task(task)

        violations = [v.rule_name for v in exc_info.value.violations]
        assert "bare-except" in violations

    def test_except_exception_detected(self):
        """Test detection of overly broad except Exception."""
        task = {
            "id": "test-6",
            "title": "Test Task",
            "description": "This handles errors",
            "input": """
try:
    execute()
except Exception:
    log.error('Error')
            """,
            "fileScope": [],
        }

        with pytest.raises(PoolValidationError) as exc_info:
            validate_pool_task(task)

        violations = [v.rule_name for v in exc_info.value.violations]
        assert "bare-except" in violations

    def test_specific_exceptions_allowed(self):
        """Test that specific exception handlers are allowed."""
        task = {
            "id": "test-7",
            "title": "Test Task",
            "description": "Proper error handling",
            "input": """
try:
    api_call()
except requests.Timeout:
    logger.warning('Timeout')
except requests.ConnectionError:
    logger.warning('Connection error')
            """,
            "fileScope": [],
        }

        # Should not raise
        valid, violations = validate_pool_task_safe(task)
        blocking = [v for v in violations if v["severity"] == "blocking"]
        assert len(blocking) == 0


class TestPoolValidatorEndpoints:
    """Test API endpoint security rules."""

    def test_unprotected_endpoint_detected(self):
        """Test detection of endpoints without auth."""
        task = {
            "id": "test-8",
            "title": "Test Task",
            "description": "",
            "input": """
@app.route('/api/users', methods=['GET'])
def get_users():
    return jsonify(users)
            """,
            "fileScope": [],
        }

        with pytest.raises(PoolValidationError) as exc_info:
            validate_pool_task(task)

        violations = [v.rule_name for v in exc_info.value.violations]
        assert "unprotected-endpoints" in violations

    def test_protected_endpoint_allowed(self):
        """Test that endpoints with auth are allowed."""
        task = {
            "id": "test-9",
            "title": "Test Task",
            "description": "",
            "input": """
@app.route('/api/users', methods=['GET'])
@requires_auth
def get_users():
    return jsonify(users)
            """,
            "fileScope": [],
        }

        # Should not raise for endpoint auth
        valid, violations = validate_pool_task_safe(task)
        endpoint_violations = [v for v in violations if "endpoint" in v["rule_name"]]
        assert len(endpoint_violations) == 0


class TestPoolValidatorBindings:
    """Test network binding security rules."""

    def test_permissive_binding_detected(self):
        """Test detection of 0.0.0.0 bindings."""
        task = {
            "id": "test-10",
            "title": "Test Task",
            "description": "",
            "input": """
app = FastAPI()
uvicorn.run(app, host='0.0.0.0', port=8000)
            """,
            "fileScope": [],
        }

        with pytest.raises(PoolValidationError) as exc_info:
            validate_pool_task(task)

        violations = [v.rule_name for v in exc_info.value.violations]
        assert any("binding" in rule for rule in violations)

    def test_restricted_binding_allowed(self):
        """Test that restricted bindings are allowed."""
        task = {
            "id": "test-11",
            "title": "Test Task",
            "description": "",
            "input": """
app = FastAPI()
uvicorn.run(app, host='127.0.0.1', port=8000)
            """,
            "fileScope": [],
        }

        # Should not raise
        valid, violations = validate_pool_task_safe(task)
        binding_violations = [v for v in violations if "binding" in v["rule_name"]]
        assert len(binding_violations) == 0


class TestPoolValidatorJWT:
    """Test JWT security rules."""

    def test_hardcoded_jwt_secret_detected(self):
        """Test detection of hardcoded JWT secrets."""
        task = {
            "id": "test-12",
            "title": "Test Task",
            "description": "",
            "input": """
JWT_SECRET = 'my-secret-key-do-not-commit'
app.config['JWT_SECRET_KEY'] = JWT_SECRET
            """,
            "fileScope": [],
        }

        with pytest.raises(PoolValidationError) as exc_info:
            validate_pool_task(task)

        violations = [v.rule_name for v in exc_info.value.violations]
        assert "jwt-validator" in violations

    def test_jwt_from_env_allowed(self):
        """Test that JWT from environment is allowed."""
        task = {
            "id": "test-13",
            "title": "Test Task",
            "description": "",
            "input": """
JWT_SECRET = os.getenv('JWT_SECRET_KEY')
app.config['JWT_SECRET_KEY'] = JWT_SECRET
            """,
            "fileScope": [],
        }

        # Should not raise
        valid, violations = validate_pool_task_safe(task)
        jwt_violations = [v for v in violations if "jwt" in v["rule_name"]]
        assert len(jwt_violations) == 0


class TestPoolValidatorIntegration:
    """Integration tests for validator."""

    def test_validate_secrets_violation(self):
        """Test case from requirements: secret violation blocks task."""
        task = create_task_with_violation("detect-secrets")

        with pytest.raises(PoolValidationError):
            validate_pool_task(task)

    def test_validate_bare_except_violation(self):
        """Test case from requirements: bare except violation blocks task."""
        task = create_task_with_violation("bare-except")

        with pytest.raises(PoolValidationError):
            validate_pool_task(task)

    def test_validate_missing_auth_violation(self):
        """Test case from requirements: missing auth blocks task."""
        task = create_task_with_violation("api-auth-check")

        with pytest.raises(PoolValidationError):
            validate_pool_task(task)

    def test_valid_task_passes(self):
        """Test case from requirements: valid task passes all validation."""
        task = {
            "id": "valid-task",
            "title": "Valid Task",
            "description": "This task implements proper security patterns.",
            "input": """
## Implementation

Proper exception handling with specific exception types:

try:
    response = api.get('/data')
except requests.Timeout:
    logger.error('Timeout', exc_info=True)
except requests.ConnectionError:
    logger.error('Connection error', exc_info=True)

API endpoints with auth:

@router.get('/users')
async def get_users(current_user: User = Depends(verify_token)):
    return users

Service binding to restricted address:

app = FastAPI()
uvicorn.run(app, host='127.0.0.1', port=8000)

JWT handling from environment:

JWT_SECRET = os.getenv('JWT_SECRET_KEY')
            """,
            "fileScope": [
                "services/user_service.py",
                "tests/test_user_service.py",
            ],
        }

        # Should pass validation
        valid, violations = validate_pool_task_safe(task)

        # Allow warnings but no blocking violations
        blocking_violations = [v for v in violations if v["severity"] == "blocking"]
        assert len(blocking_violations) == 0, f"Unexpected blocking violations: {blocking_violations}"
        assert valid

    def test_multiple_violations_reported(self):
        """Test that multiple violations are all reported."""
        task = {
            "id": "multi-violation",
            "title": "Bad Task",
            "description": "API_KEY = 'sk_secret'",
            "input": """
except:
    pass

@app.route('/api/data')

host='0.0.0.0'
            """,
            "fileScope": [],
        }

        with pytest.raises(PoolValidationError) as exc_info:
            validate_pool_task(task)

        # Should report multiple violations
        assert len(exc_info.value.violations) >= 3

    def test_safe_validation_wrapper(self):
        """Test safe validation wrapper for use in dispatch."""
        task = {
            "id": "test-task",
            "title": "Test",
            "description": "API_KEY = 'sk_test'",
            "input": "except:",
            "fileScope": [],
        }

        result = validate_pool_task_safe(task)

        assert isinstance(result, dict)
        assert "valid" in result
        assert "violations" in result
        assert "blocking_count" in result
        assert "warning_count" in result

        assert result["valid"] == False
        assert result["blocking_count"] >= 2
        assert all(isinstance(v, dict) for v in result["violations"])


class TestPoolValidatorEdgeCases:
    """Edge case tests."""

    def test_empty_task(self):
        """Test validation of empty task."""
        task = {
            "id": "empty",
            "title": "Empty",
        }

        # Should not raise
        valid, violations = validate_pool_task_safe(task)
        assert valid

    def test_task_with_none_fields(self):
        """Test validation with None fields."""
        task = {
            "id": "test",
            "title": "Test",
            "description": None,
            "input": None,
            "fileScope": [],
        }

        # Should not crash
        valid, violations = validate_pool_task_safe(task)
        # Should still be valid
        assert len([v for v in violations if v["severity"] == "blocking"]) == 0

    def test_case_insensitive_pattern_matching(self):
        """Test that patterns are matched case-insensitively."""
        task = {
            "id": "test",
            "title": "Test",
            "description": "PASSWORD = 'secret123'",  # All caps
            "input": "",
            "fileScope": [],
        }

        with pytest.raises(PoolValidationError):
            validate_pool_task(task)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
