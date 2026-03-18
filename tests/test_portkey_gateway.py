"""Unit tests for the Portkey LLM Gateway.

Tests cover:
- Gateway initialization with various provider configurations
- Retry logic with exponential backoff
- Provider failover behavior
- Error handling and exception propagation
- Cache configuration validation
"""

import os
from unittest.mock import MagicMock, patch

import pytest

from infrastructure.portkey_gateway import (
    CacheConfig,
    LLMGateway,
    LLMGatewayError,
    ProviderUnavailableError,
    RetryConfig,
    RetryExhaustedError,
    call_llm,
)


class TestRetryConfig:
    """Tests for RetryConfig dataclass."""

    def test_default_values(self) -> None:
        """RetryConfig should have sensible defaults."""
        config = RetryConfig()
        assert config.max_attempts == 3
        assert config.base_delay == 1.0
        assert config.backoff_multiplier == 2.0
        assert config.max_delay == 30.0
        assert 429 in config.retryable_status_codes
        assert 500 in config.retryable_status_codes
        assert 502 in config.retryable_status_codes
        assert 503 in config.retryable_status_codes
        assert 504 in config.retryable_status_codes

    def test_custom_values(self) -> None:
        """RetryConfig should accept custom values."""
        config = RetryConfig(
            max_attempts=5,
            base_delay=0.5,
            backoff_multiplier=3.0,
            max_delay=60.0,
            retryable_status_codes=[429, 503],
        )
        assert config.max_attempts == 5
        assert config.base_delay == 0.5
        assert config.backoff_multiplier == 3.0
        assert config.max_delay == 60.0
        assert config.retryable_status_codes == [429, 503]


class TestCacheConfig:
    """Tests for CacheConfig dataclass."""

    def test_default_values(self) -> None:
        """CacheConfig should have sensible defaults."""
        config = CacheConfig()
        assert config.enabled is True
        assert config.mode == "semantic"
        assert config.ttl == 3600  # 1 hour

    def test_disabled_cache(self) -> None:
        """CacheConfig should support disabled cache."""
        config = CacheConfig(enabled=False)
        assert config.enabled is False


class TestLLMGateway:
    """Tests for LLMGateway class."""

    @patch.dict(os.environ, {}, clear=True)
    def test_no_provider_configured(self) -> None:
        """Gateway should handle no providers gracefully."""
        # Clear any cached imports
        with patch.dict(
            os.environ,
            {
                "PORTKEY_API_KEY": "",
                "ANTHROPIC_API_KEY": "",
                "OPENAI_API_KEY": "",
            },
        ):
            gateway = LLMGateway()
            assert gateway.is_configured is False
            assert gateway.active_provider is None

    @patch.dict(os.environ, {"PORTKEY_API_KEY": "test-key"})
    def test_portkey_initialization(self) -> None:
        """Gateway should initialize Portkey when available."""
        # Import the module to check if Portkey is available
        import infrastructure.portkey_gateway as pgw

        if not pgw.PORTKEY_AVAILABLE:
            pytest.skip("Portkey SDK not installed")

        # Mock the Portkey class before creating gateway
        with patch.object(pgw, "Portkey") as mock_portkey:
            mock_client = MagicMock()
            mock_portkey.return_value = mock_client

            gateway = LLMGateway()

            assert gateway._active_provider == "portkey"
            assert gateway.client == mock_client
            mock_portkey.assert_called_once()

    @patch.dict(
        os.environ,
        {
            "PORTKEY_API_KEY": "",
            "ANTHROPIC_API_KEY": "test-anthropic-key",
            "OPENAI_API_KEY": "",
        },
    )
    @patch("infrastructure.portkey_gateway.ANTHROPIC_AVAILABLE", True)
    @patch("infrastructure.portkey_gateway.anthropic")
    def test_anthropic_fallback(self, mock_anthropic: MagicMock) -> None:
        """Gateway should fall back to Anthropic when Portkey unavailable."""
        mock_client = MagicMock()
        mock_anthropic.Anthropic.return_value = mock_client

        gateway = LLMGateway()

        assert gateway._active_provider == "anthropic"
        assert gateway.client == mock_client

    @patch.dict(
        os.environ,
        {
            "PORTKEY_API_KEY": "",
            "ANTHROPIC_API_KEY": "",
            "OPENAI_API_KEY": "test-openai-key",
        },
    )
    @patch("infrastructure.portkey_gateway.OPENAI_AVAILABLE", True)
    @patch("infrastructure.portkey_gateway.ANTHROPIC_AVAILABLE", False)
    @patch("infrastructure.portkey_gateway.openai")
    def test_openai_fallback(self, mock_openai: MagicMock) -> None:
        """Gateway should fall back to OpenAI when Anthropic unavailable."""
        mock_client = MagicMock()
        mock_openai.OpenAI.return_value = mock_client

        gateway = LLMGateway()

        assert gateway._active_provider == "openai"
        assert gateway.client == mock_client

    def test_backoff_delay_calculation(self) -> None:
        """Backoff delay should increase exponentially."""
        config = RetryConfig(base_delay=1.0, backoff_multiplier=2.0, max_delay=30.0)
        gateway = LLMGateway.__new__(LLMGateway)
        gateway.retry_config = config

        # Attempt 0: 1.0 * 2^0 = 1.0
        assert gateway._calculate_backoff_delay(0) == 1.0
        # Attempt 1: 1.0 * 2^1 = 2.0
        assert gateway._calculate_backoff_delay(1) == 2.0
        # Attempt 2: 1.0 * 2^2 = 4.0
        assert gateway._calculate_backoff_delay(2) == 4.0
        # Attempt 5: 1.0 * 2^5 = 32.0, capped at max_delay=30.0
        assert gateway._calculate_backoff_delay(5) == 30.0

    def test_portkey_config_structure(self) -> None:
        """Portkey config should have correct structure."""
        gateway = LLMGateway.__new__(LLMGateway)
        gateway.retry_config = RetryConfig()
        gateway.cache_config = CacheConfig()

        config = gateway._get_portkey_config()

        assert "strategy" in config
        assert config["strategy"]["mode"] == "fallback"
        assert "targets" in config
        assert len(config["targets"]) == 2
        assert config["targets"][0]["provider"] == "anthropic"
        assert config["targets"][1]["provider"] == "openai"
        assert "cache" in config
        assert config["cache"]["mode"] == "semantic"
        assert config["cache"]["max_age"] == 3600
        assert "retry" in config
        assert config["retry"]["attempts"] == 3

    def test_portkey_config_no_cache(self) -> None:
        """Portkey config should exclude cache when disabled."""
        gateway = LLMGateway.__new__(LLMGateway)
        gateway.retry_config = RetryConfig()
        gateway.cache_config = CacheConfig(enabled=False)

        config = gateway._get_portkey_config()

        assert "cache" not in config


class TestLLMGatewayCall:
    """Tests for LLMGateway.call() method."""

    def test_call_no_provider_raises_error(self) -> None:
        """call() should raise ProviderUnavailableError when no provider."""
        gateway = LLMGateway.__new__(LLMGateway)
        gateway.client = None
        gateway._active_provider = None
        gateway.retry_config = RetryConfig()

        with pytest.raises(ProviderUnavailableError):
            gateway.call([{"role": "user", "content": "test"}])

    @patch("time.sleep")  # Don't actually sleep in tests
    def test_retry_on_failure(self, mock_sleep: MagicMock) -> None:
        """call() should retry on transient failures."""
        gateway = LLMGateway.__new__(LLMGateway)
        gateway.client = MagicMock()
        gateway._active_provider = "portkey"
        gateway.retry_config = RetryConfig(max_attempts=3)

        # First two calls fail, third succeeds
        gateway._call_portkey = MagicMock(
            side_effect=[
                LLMGatewayError("Rate limited"),
                LLMGatewayError("Server error"),
                "Success!",
            ]
        )

        result = gateway.call([{"role": "user", "content": "test"}])

        assert result == "Success!"
        assert gateway._call_portkey.call_count == 3
        assert mock_sleep.call_count == 2

    @patch("time.sleep")
    def test_retry_exhausted_raises_error(self, mock_sleep: MagicMock) -> None:
        """call() should raise RetryExhaustedError after max attempts."""
        gateway = LLMGateway.__new__(LLMGateway)
        gateway.client = MagicMock()
        gateway._active_provider = "portkey"
        gateway.retry_config = RetryConfig(max_attempts=3)

        # All calls fail
        gateway._call_portkey = MagicMock(side_effect=LLMGatewayError("Always fails"))

        with pytest.raises(RetryExhaustedError):
            gateway.call([{"role": "user", "content": "test"}])

        assert gateway._call_portkey.call_count == 3

    def test_call_routes_to_correct_provider(self) -> None:
        """call() should route to the active provider."""
        gateway = LLMGateway.__new__(LLMGateway)
        gateway.client = MagicMock()
        gateway.retry_config = RetryConfig(max_attempts=1)

        test_messages = [{"role": "user", "content": "test"}]

        # Test Portkey routing
        gateway._active_provider = "portkey"
        gateway._call_portkey = MagicMock(return_value="portkey response")
        result = gateway.call(test_messages)
        assert result == "portkey response"
        gateway._call_portkey.assert_called_once()

        # Test Anthropic routing
        gateway._active_provider = "anthropic"
        gateway._call_anthropic = MagicMock(return_value="anthropic response")
        result = gateway.call(test_messages)
        assert result == "anthropic response"
        gateway._call_anthropic.assert_called_once()

        # Test OpenAI routing
        gateway._active_provider = "openai"
        gateway._call_openai = MagicMock(return_value="openai response")
        result = gateway.call(test_messages)
        assert result == "openai response"
        gateway._call_openai.assert_called_once()


class TestProviderCalls:
    """Tests for provider-specific call methods."""

    def test_call_portkey(self) -> None:
        """_call_portkey should format request correctly."""
        gateway = LLMGateway.__new__(LLMGateway)
        mock_client = MagicMock()
        mock_response = MagicMock()
        mock_response.choices = [MagicMock(message=MagicMock(content="Response"))]
        mock_client.chat.completions.create.return_value = mock_response
        gateway.client = mock_client

        result = gateway._call_portkey(
            messages=[{"role": "user", "content": "Hello"}],
            temperature=0.5,
            max_tokens=100,
        )

        assert result == "Response"
        mock_client.chat.completions.create.assert_called_once_with(
            messages=[{"role": "user", "content": "Hello"}],
            temperature=0.5,
            max_tokens=100,
        )

    @patch("infrastructure.portkey_gateway.anthropic")
    def test_call_anthropic_extracts_system_message(
        self, mock_anthropic_module: MagicMock
    ) -> None:
        """_call_anthropic should extract system message from messages list."""
        gateway = LLMGateway.__new__(LLMGateway)
        mock_client = MagicMock()
        mock_response = MagicMock()
        mock_response.content = [MagicMock(text="Response")]
        mock_client.messages.create.return_value = mock_response
        gateway.client = mock_client
        gateway.DEFAULT_MODELS = {"anthropic": "claude-test"}

        result = gateway._call_anthropic(
            messages=[
                {"role": "system", "content": "You are helpful"},
                {"role": "user", "content": "Hello"},
            ],
            temperature=0.5,
            max_tokens=100,
        )

        assert result == "Response"
        call_kwargs = mock_client.messages.create.call_args[1]
        assert call_kwargs["system"] == "You are helpful"
        assert call_kwargs["messages"] == [{"role": "user", "content": "Hello"}]

    @patch("infrastructure.portkey_gateway.openai")
    def test_call_openai(self, mock_openai_module: MagicMock) -> None:
        """_call_openai should format request correctly."""
        gateway = LLMGateway.__new__(LLMGateway)
        mock_client = MagicMock()
        mock_response = MagicMock()
        mock_response.choices = [MagicMock(message=MagicMock(content="Response"))]
        mock_client.chat.completions.create.return_value = mock_response
        gateway.client = mock_client
        gateway.DEFAULT_MODELS = {"openai": "gpt-4-test"}

        result = gateway._call_openai(
            messages=[{"role": "user", "content": "Hello"}],
            temperature=0.5,
            max_tokens=100,
        )

        assert result == "Response"
        mock_client.chat.completions.create.assert_called_once()


class TestCallLLMFunction:
    """Tests for the call_llm convenience function."""

    @patch("infrastructure.portkey_gateway.gateway")
    def test_call_llm_delegates_to_gateway(self, mock_gateway: MagicMock) -> None:
        """call_llm should delegate to the singleton gateway."""
        mock_gateway.call.return_value = "Gateway response"

        result = call_llm(
            messages=[{"role": "user", "content": "Hello"}],
            temperature=0.8,
            max_tokens=500,
        )

        assert result == "Gateway response"
        mock_gateway.call.assert_called_once_with(
            [{"role": "user", "content": "Hello"}], 0.8, 500
        )


class TestFailoverScenarios:
    """Tests for failover behavior across providers."""

    @patch("time.sleep")
    def test_failover_on_rate_limit(self, mock_sleep: MagicMock) -> None:
        """Gateway should retry on rate limit errors."""
        gateway = LLMGateway.__new__(LLMGateway)
        gateway.client = MagicMock()
        gateway._active_provider = "portkey"
        gateway.retry_config = RetryConfig(max_attempts=3)

        # Simulate rate limit then success
        gateway._call_portkey = MagicMock(
            side_effect=[
                LLMGatewayError("Rate limit exceeded"),
                "Success after retry",
            ]
        )

        result = gateway.call([{"role": "user", "content": "test"}])

        assert result == "Success after retry"
        assert gateway._call_portkey.call_count == 2

    @patch("time.sleep")
    def test_failover_on_server_error(self, mock_sleep: MagicMock) -> None:
        """Gateway should retry on server errors (5xx)."""
        gateway = LLMGateway.__new__(LLMGateway)
        gateway.client = MagicMock()
        gateway._active_provider = "anthropic"
        gateway.retry_config = RetryConfig(max_attempts=2)

        # Simulate server error then success
        gateway._call_anthropic = MagicMock(
            side_effect=[
                LLMGatewayError("Server error 503"),
                "Success after retry",
            ]
        )

        result = gateway.call([{"role": "user", "content": "test"}])

        assert result == "Success after retry"
        assert gateway._call_anthropic.call_count == 2


class TestEdgeCases:
    """Tests for edge cases and boundary conditions."""

    def test_empty_messages_list(self) -> None:
        """Gateway should handle empty messages list."""
        gateway = LLMGateway.__new__(LLMGateway)
        gateway.client = MagicMock()
        gateway._active_provider = "portkey"
        gateway.retry_config = RetryConfig(max_attempts=1)
        gateway._call_portkey = MagicMock(return_value="Response")

        # Empty messages should be passed through to provider
        result = gateway.call(messages=[])

        gateway._call_portkey.assert_called_once()
        assert result == "Response"

    def test_custom_kwargs_passed_through(self) -> None:
        """Custom kwargs should be passed to provider calls."""
        gateway = LLMGateway.__new__(LLMGateway)
        gateway.client = MagicMock()
        gateway._active_provider = "portkey"
        gateway.retry_config = RetryConfig(max_attempts=1)
        gateway._call_portkey = MagicMock(return_value="Response")

        gateway.call(
            messages=[{"role": "user", "content": "test"}],
            temperature=0.5,
            max_tokens=100,
            custom_param="custom_value",
        )

        call_args = gateway._call_portkey.call_args
        assert call_args[1]["custom_param"] == "custom_value"

    def test_is_configured_property(self) -> None:
        """is_configured should reflect client state."""
        gateway = LLMGateway.__new__(LLMGateway)

        gateway.client = None
        assert gateway.is_configured is False

        gateway.client = MagicMock()
        assert gateway.is_configured is True

    def test_active_provider_property(self) -> None:
        """active_provider should reflect current provider."""
        gateway = LLMGateway.__new__(LLMGateway)

        gateway._active_provider = None
        assert gateway.active_provider is None

        gateway._active_provider = "anthropic"
        assert gateway.active_provider == "anthropic"
