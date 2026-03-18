"""Tests for PostHog configuration module."""
import os
import pytest
from unittest.mock import patch, MagicMock
from config.posthog_config import PostHogConfig, get_posthog_client, capture_event, reset_client


class TestPostHogConfig:
    """Test PostHogConfig dataclass."""

    @pytest.fixture(autouse=True)
    def reset_posthog_state(self):
        """Reset PostHog global state before each test."""
        reset_client()
        yield
        reset_client()

    def test_posthog_config_from_env_with_all_vars(self):
        """Test loading config from environment variables."""
        with patch.dict(os.environ, {
            "POSTHOG_API_KEY": "phx_test_key_12345",
            "POSTHOG_HOST": "https://custom.posthog.com",
            "POSTHOG_ENABLED": "true"
        }):
            config = PostHogConfig.from_env()
            assert config.api_key == "phx_test_key_12345"
            assert config.host == "https://custom.posthog.com"
            assert config.enabled is True

    def test_posthog_config_from_env_with_defaults(self):
        """Test config uses defaults when env vars not set."""
        with patch.dict(os.environ, {}, clear=True):
            config = PostHogConfig.from_env()
            assert config.api_key == ""
            assert config.host == "https://us.posthog.com"
            assert config.enabled is True

    def test_posthog_config_from_env_disabled(self):
        """Test config respects POSTHOG_ENABLED=false."""
        with patch.dict(os.environ, {
            "POSTHOG_ENABLED": "false"
        }):
            config = PostHogConfig.from_env()
            assert config.enabled is False

    def test_posthog_config_is_valid_when_enabled(self):
        """Test that enabled config has non-empty api_key."""
        with patch.dict(os.environ, {
            "POSTHOG_API_KEY": "phx_key_123",
            "POSTHOG_ENABLED": "true"
        }):
            config = PostHogConfig.from_env()
            assert config.enabled is True
            assert len(config.api_key) > 0

    def test_get_posthog_client_when_enabled(self):
        """Test get_posthog_client returns client when enabled."""
        with patch.dict(os.environ, {
            "POSTHOG_API_KEY": "phx_test_key",
            "POSTHOG_ENABLED": "true"
        }):
            with patch('config.posthog_config.Posthog') as mock_posthog_class:
                mock_posthog_class.return_value = MagicMock()
                client = get_posthog_client()
                assert client is not None
                mock_posthog_class.assert_called_once()

    def test_get_posthog_client_when_disabled(self):
        """Test get_posthog_client returns None when disabled."""
        with patch.dict(os.environ, {
            "POSTHOG_ENABLED": "false"
        }):
            client = get_posthog_client()
            assert client is None

    def test_capture_event_with_enabled_client(self):
        """Test capture_event successfully emits event."""
        with patch.dict(os.environ, {
            "POSTHOG_API_KEY": "phx_test_key",
            "POSTHOG_ENABLED": "true"
        }):
            with patch('config.posthog_config.Posthog') as mock_posthog:
                mock_client = mock_posthog.return_value
                capture_event("test_event", {"key": "value"})
                mock_client.capture.assert_called_once()
                call_args = mock_client.capture.call_args
                assert call_args[1]["event"] == "test_event"
                assert call_args[1]["properties"]["key"] == "value"

    def test_capture_event_handles_exception(self):
        """Test capture_event logs warning on exception."""
        with patch.dict(os.environ, {
            "POSTHOG_API_KEY": "phx_test_key",
            "POSTHOG_ENABLED": "true"
        }):
            with patch('config.posthog_config.Posthog') as mock_posthog_class:
                mock_client = MagicMock()
                mock_posthog_class.return_value = mock_client
                mock_client.capture.side_effect = Exception("Network error")
                
                # Get client first to initialize
                get_posthog_client()
                
                with patch('config.posthog_config.logger') as mock_logger:
                    capture_event("test_event", {"key": "value"})
                    # Should log warning but not raise
                    mock_logger.warning.assert_called()

    def test_capture_event_when_disabled(self):
        """Test capture_event silently returns when disabled."""
        with patch.dict(os.environ, {
            "POSTHOG_ENABLED": "false"
        }):
            with patch('config.posthog_config.logging') as mock_logging:
                capture_event("test_event", {"key": "value"})
                # Should not attempt to capture
                mock_logging.warning.assert_not_called()
