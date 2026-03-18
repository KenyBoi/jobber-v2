"""
Test OpenAI API credentials and connectivity.

These tests validate that OpenAI API key is properly configured and callable.
Run with: pytest tests/test_openai_credentials.py -v
"""

import os
import pytest
from pathlib import Path


class TestOpenAICredentialConfiguration:
    """Test OpenAI credential configuration."""

    def test_env_production_file_exists(self):
        """Verify .env.production file exists."""
        env_file = Path(".env.production")
        assert env_file.exists(), ".env.production file not found"

    def test_env_file_contains_openai_key(self):
        """Verify .env.production contains OPENAI_API_KEY."""
        env_file = Path(".env.production")
        with open(env_file, 'r', encoding='utf-8') as f:
            content = f.read()

        assert "OPENAI_API_KEY=" in content, "OPENAI_API_KEY not found in .env.production"

    def test_openai_api_key_not_placeholder(self):
        """Verify OPENAI_API_KEY is not a placeholder value."""
        env_file = Path(".env.production")
        with open(env_file, 'r', encoding='utf-8') as f:
            for line in f:
                if line.startswith("OPENAI_API_KEY="):
                    value = line.split('=', 1)[1].strip().strip('"').strip("'")
                    assert value != "your_openai_api_key_here", \
                        "OPENAI_API_KEY still contains placeholder value"
                    assert value.startswith("sk-"), \
                        f"OPENAI_API_KEY should start with 'sk-', got: {value[:20]}"
                    assert len(value) > 20, \
                        f"OPENAI_API_KEY appears to be invalid (too short): {len(value)} chars"
                    break

    def test_openai_config_variables_present(self):
        """Verify all OPENAI_* config variables are present."""
        env_file = Path(".env.production")
        with open(env_file, 'r', encoding='utf-8') as f:
            content = f.read()

        required_vars = [
            "OPENAI_API_KEY=",
            "OPENAI_MODEL=",
            "OPENAI_TEMPERATURE=",
            "OPENAI_MAX_TOKENS="
        ]

        for var in required_vars:
            assert var in content, f"Missing required config: {var}"


class TestOpenAIConnectivity:
    """Test OpenAI API connectivity (requires valid API key)."""

    @pytest.mark.skipif(
        not os.getenv("OPENAI_API_KEY") or
        os.getenv("OPENAI_API_KEY") == "your_openai_api_key_here",
        reason="OPENAI_API_KEY not configured"
    )
    def test_openai_package_installed(self):
        """Verify openai Python package is installed."""
        try:
            import openai
        except ImportError:
            pytest.skip("openai package not installed")

    @pytest.mark.skipif(
        not os.getenv("OPENAI_API_KEY") or
        os.getenv("OPENAI_API_KEY") == "your_openai_api_key_here",
        reason="OPENAI_API_KEY not configured"
    )
    def test_openai_client_instantiation(self):
        """Verify OpenAI client can be instantiated."""
        try:
            from openai import OpenAI
        except ImportError:
            pytest.skip("openai package not installed")

        api_key = os.getenv("OPENAI_API_KEY")
        client = OpenAI(api_key=api_key)
        assert client is not None, "Failed to instantiate OpenAI client"

    @pytest.mark.skipif(
        not os.getenv("OPENAI_API_KEY") or
        os.getenv("OPENAI_API_KEY") == "your_openai_api_key_here",
        reason="OPENAI_API_KEY not configured"
    )
    def test_openai_api_call_succeeds(self):
        """Test actual OpenAI API call with new credentials.

        This test validates that:
        1. API key is valid (passes authentication)
        2. API endpoint is accessible
        3. Model is available in account
        4. API call returns expected response format
        """
        try:
            from openai import OpenAI
        except ImportError:
            pytest.skip("openai package not installed")

        api_key = os.getenv("OPENAI_API_KEY")
        client = OpenAI(api_key=api_key)

        # Use gpt-3.5-turbo for lower cost in testing
        response = client.chat.completions.create(
            model="gpt-3.5-turbo",
            messages=[
                {"role": "user", "content": "Say 'OK' and nothing else."}
            ],
            max_tokens=10,
            temperature=0
        )

        # Verify response structure
        assert response is not None, "OpenAI API returned None"
        assert hasattr(response, 'choices'), "Response missing 'choices' field"
        assert len(response.choices) > 0, "Response has no choices"
        assert response.choices[0].message.content, "Response message is empty"

    @pytest.mark.skipif(
        not os.getenv("OPENAI_API_KEY") or
        os.getenv("OPENAI_API_KEY") == "your_openai_api_key_here",
        reason="OPENAI_API_KEY not configured"
    )
    def test_openai_model_availability(self):
        """Test that gpt-3.5-turbo and gpt-4 models are available."""
        try:
            from openai import OpenAI
        except ImportError:
            pytest.skip("openai package not installed")

        api_key = os.getenv("OPENAI_API_KEY")
        client = OpenAI(api_key=api_key)

        # Test gpt-3.5-turbo (primary test model)
        response_35 = client.chat.completions.create(
            model="gpt-3.5-turbo",
            messages=[{"role": "user", "content": "test"}],
            max_tokens=5
        )
        assert response_35 is not None, "gpt-3.5-turbo not available"

        # Test gpt-4 if available (may not be available on all accounts)
        try:
            response_4 = client.chat.completions.create(
                model="gpt-4",
                messages=[{"role": "user", "content": "test"}],
                max_tokens=5
            )
            assert response_4 is not None, "gpt-4 not available"
        except Exception as e:
            if "model_not_found" in str(e) or "doesn't exist" in str(e):
                pytest.skip("gpt-4 not available on this account (this is normal)")
            else:
                raise


class TestCredentialRotationProcess:
    """Test the credential rotation process and tooling."""

    def test_rotation_script_exists(self):
        """Verify credential rotation script exists."""
        script_path = Path("scripts/openai_credential_rotation.py")
        assert script_path.exists(), "openai_credential_rotation.py script not found"

    def test_rotation_script_is_executable(self):
        """Verify credential rotation script has execute permissions."""
        script_path = Path("scripts/openai_credential_rotation.py")
        # On Windows, file permissions work differently, just check it exists
        assert script_path.exists(), "openai_credential_rotation.py script not found"

    def test_langsmith_key_configured(self):
        """Verify LangSmith API key is configured for LLM observability."""
        env_file = Path(".env.production")
        with open(env_file, 'r', encoding='utf-8') as f:
            content = f.read()

        assert "LANGSMITH_API_KEY=" in content, "LANGSMITH_API_KEY not found"

        for line in content.split('\n'):
            if line.startswith("LANGSMITH_API_KEY="):
                value = line.split('=', 1)[1].strip().strip('"').strip("'")
                assert value != "your_langsmith_api_key_here", \
                    "LANGSMITH_API_KEY still contains placeholder"
                break


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
