"""
Unit tests for Conversation Logger Configuration Management

Tests cover:
- Configuration loading from defaults
- Environment variable overrides
- YAML file loading
- Validation
- Example file creation

Created: 2026-02-04
"""

import pytest
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from conversation_logger.config import (
    ConversationLoggerConfig,
    ConfigLoader,
    LocalStorageConfig,
    ExportConfig,
    A2AConfig,
    PerformanceConfig,
    load_config,
    get_config_dict,
)


class TestLocalStorageConfig:
    """Test LocalStorageConfig dataclass."""

    def test_default_values(self):
        """Test default configuration values."""
        config = LocalStorageConfig()

        assert config.jsonl_rotate_size_mb == 100
        assert config.archive_older_than_days == 90
        assert config.sqlite_enable_fts is True
        assert config.local_jsonl_retention_days == 365

    def test_custom_values(self):
        """Test setting custom values."""
        config = LocalStorageConfig(
            base_dir=Path("/custom/path"),
            jsonl_rotate_size_mb=200,
            archive_older_than_days=60,
        )

        assert config.base_dir == Path("/custom/path")
        assert config.jsonl_rotate_size_mb == 200
        assert config.archive_older_than_days == 60

    def test_validation_rotate_size(self):
        """Test validation of rotate size."""
        with pytest.raises(ValueError):
            LocalStorageConfig(jsonl_rotate_size_mb=-1)

    def test_validation_archive_days(self):
        """Test validation of archive retention days."""
        with pytest.raises(ValueError):
            LocalStorageConfig(archive_older_than_days=0)


class TestExportConfig:
    """Test ExportConfig dataclass."""

    def test_default_disabled(self):
        """Test export disabled by default."""
        config = ExportConfig()

        assert config.enabled is False
        assert config.batch_size == 500

    def test_validation_batch_size(self):
        """Test validation of batch size."""
        with pytest.raises(ValueError):
            ExportConfig(batch_size=0)

    def test_validation_timeout(self):
        """Test validation of timeout."""
        with pytest.raises(ValueError):
            ExportConfig(batch_timeout_sec=0)

    def test_enables_with_credentials(self):
        """Test export can be enabled with credentials."""
        config = ExportConfig(
            enabled=True,
            supabase_url="https://test.supabase.co",
            supabase_key="test-key",
        )

        assert config.enabled is True


class TestA2AConfig:
    """Test A2AConfig dataclass."""

    def test_default_enabled(self):
        """Test A2A enabled by default."""
        config = A2AConfig()

        assert config.enabled is True
        assert config.publish_interval_sec == 2

    def test_default_channels(self):
        """Test default channel list."""
        config = A2AConfig()

        assert "conversations.all" in config.channels
        assert "conversations.by_project" in config.channels


class TestPerformanceConfig:
    """Test PerformanceConfig dataclass."""

    def test_default_values(self):
        """Test default performance values."""
        config = PerformanceConfig()

        assert config.batch_size == 500
        assert config.batch_timeout_sec == 30
        assert config.sqlite_pool_min == 2
        assert config.sqlite_pool_max == 10

    def test_validation_pool_sizes(self):
        """Test validation of pool sizes."""
        with pytest.raises(ValueError):
            PerformanceConfig(sqlite_pool_max=1, sqlite_pool_min=2)


class TestConversationLoggerConfig:
    """Test master ConversationLoggerConfig dataclass."""

    def test_default_configuration(self):
        """Test default configuration creates all sub-configs."""
        config = ConversationLoggerConfig()

        assert isinstance(config.local, LocalStorageConfig)
        assert isinstance(config.export, ExportConfig)
        assert isinstance(config.a2a, A2AConfig)
        assert isinstance(config.performance, PerformanceConfig)
        assert config.project == "algotrendy-v6"

    def test_validate_success(self):
        """Test successful validation."""
        config = ConversationLoggerConfig()
        valid, msg = config.validate()

        assert valid is True

    def test_to_dict(self):
        """Test conversion to dictionary."""
        config = ConversationLoggerConfig()
        config_dict = config.to_dict()

        assert "local" in config_dict
        assert "export" in config_dict
        assert "a2a" in config_dict
        assert "performance" in config_dict
        assert config_dict["project"] == "algotrendy-v6"


class TestConfigLoader:
    """Test ConfigLoader class."""

    def test_load_defaults(self):
        """Test loading with default configuration."""
        # Save and clear any existing env vars
        original_env = os.environ.copy()
        for key in list(os.environ.keys()):
            if key.startswith("ALGOTRENDY_"):
                del os.environ[key]

        try:
            config = ConfigLoader.load()

            assert config is not None
            assert config.local.jsonl_rotate_size_mb == 100
            assert config.a2a.enabled is True

        finally:
            # Restore env vars
            os.environ.clear()
            os.environ.update(original_env)

    def test_env_override_rotation_size(self):
        """Test environment variable overrides rotation size."""
        original_env = os.environ.copy()
        os.environ["ALGOTRENDY_CONVERSATION_JSONL_ROTATE_SIZE_MB"] = "200"

        try:
            config = ConfigLoader.load()
            assert config.local.jsonl_rotate_size_mb == 200

        finally:
            os.environ.clear()
            os.environ.update(original_env)

    def test_env_override_export_enabled(self):
        """Test environment variable enables export."""
        original_env = os.environ.copy()
        os.environ["ALGOTRENDY_EXPORT_ENABLED"] = "true"
        os.environ["SUPABASE_URL"] = "https://test.supabase.co"
        os.environ["SUPABASE_KEY"] = "test-key"

        try:
            config = ConfigLoader.load()
            assert config.export.enabled is True

        finally:
            os.environ.clear()
            os.environ.update(original_env)

    def test_env_override_a2a_disabled(self):
        """Test environment variable disables A2A."""
        original_env = os.environ.copy()
        os.environ["ALGOTRENDY_A2A_ENABLED"] = "false"

        try:
            config = ConfigLoader.load()
            assert config.a2a.enabled is False

        finally:
            os.environ.clear()
            os.environ.update(original_env)

    def test_env_override_conversation_dir(self):
        """Test environment variable overrides conversation directory."""
        original_env = os.environ.copy()
        os.environ["ALGOTRENDY_CONVERSATION_DIR"] = "/custom/path"

        try:
            config = ConfigLoader.load()
            assert config.local.base_dir == Path("/custom/path")

        finally:
            os.environ.clear()
            os.environ.update(original_env)

    def test_yaml_loading(self):
        """Test loading configuration from YAML file."""
        yaml_content = """
local:
  base_dir: /tmp/conversations
  jsonl:
    rotate_size_mb: 150

a2a:
  enabled: false
"""

        with TemporaryDirectory() as tmpdir:
            yaml_path = Path(tmpdir) / "test_config.yaml"
            yaml_path.write_text(yaml_content)

            # This would require mocking ConfigLoader.CONFIG_FILE_PATH
            # For now, test the manual method
            original_config = ConversationLoggerConfig()
            try:
                updated_config = ConfigLoader._load_from_yaml(yaml_path, original_config)
                assert updated_config.local.base_dir == Path("/tmp/conversations")
                assert updated_config.local.jsonl_rotate_size_mb == 150
            except ImportError:
                # PyYAML not installed, skip this test
                pytest.skip("PyYAML not installed")

    def test_create_example_env_file(self):
        """Test creating example .env file."""
        with TemporaryDirectory() as tmpdir:
            env_path = Path(tmpdir) / ".env.example"

            success = ConfigLoader.create_example_env_file(env_path)

            assert success is True
            assert env_path.exists()

            content = env_path.read_text()
            assert "ALGOTRENDY_CONVERSATION_DIR" in content
            assert "SUPABASE_URL" in content

    def test_create_example_yaml_file(self):
        """Test creating example YAML file."""
        with TemporaryDirectory() as tmpdir:
            yaml_path = Path(tmpdir) / "conversation_logger.yaml"

            success = ConfigLoader.create_example_yaml_file(yaml_path)

            assert success is True
            assert yaml_path.exists()

            content = yaml_path.read_text()
            assert "local:" in content
            assert "export:" in content
            assert "a2a:" in content

    def test_get_config_paths(self):
        """Test getting standard config file paths."""
        env_path = ConfigLoader.get_example_env_path()
        yaml_path = ConfigLoader.get_default_yaml_path()

        assert env_path is not None
        assert yaml_path is not None
        assert yaml_path.name == "conversation_logger.yaml"


class TestModuleFunctions:
    """Test module-level convenience functions."""

    def test_load_config(self):
        """Test load_config convenience function."""
        original_env = os.environ.copy()
        for key in list(os.environ.keys()):
            if key.startswith("ALGOTRENDY_"):
                del os.environ[key]

        try:
            config = load_config()
            assert isinstance(config, ConversationLoggerConfig)

        finally:
            os.environ.clear()
            os.environ.update(original_env)

    def test_get_config_dict(self):
        """Test get_config_dict convenience function."""
        original_env = os.environ.copy()
        for key in list(os.environ.keys()):
            if key.startswith("ALGOTRENDY_"):
                del os.environ[key]

        try:
            config_dict = get_config_dict()

            assert isinstance(config_dict, dict)
            assert "local" in config_dict
            assert "export" in config_dict
            assert "a2a" in config_dict
            assert "project" in config_dict

        finally:
            os.environ.clear()
            os.environ.update(original_env)


class TestConfigIntegration:
    """Integration tests for configuration system."""

    def test_full_config_workflow(self):
        """Test complete configuration workflow."""
        original_env = os.environ.copy()

        # Set multiple overrides
        os.environ["ALGOTRENDY_CONVERSATION_DIR"] = "/tmp/test_conversations"
        os.environ["ALGOTRENDY_CONVERSATION_JSONL_ROTATE_SIZE_MB"] = "250"
        os.environ["ALGOTRENDY_A2A_ENABLED"] = "false"

        try:
            # Load config
            config = ConfigLoader.load()

            # Verify all overrides applied
            assert config.local.base_dir == Path("/tmp/test_conversations")
            assert config.local.jsonl_rotate_size_mb == 250
            assert config.a2a.enabled is False

            # Convert to dict
            config_dict = config.to_dict()
            assert config_dict["local"]["base_dir"] == "/tmp/test_conversations"
            assert config_dict["a2a"]["enabled"] is False

        finally:
            os.environ.clear()
            os.environ.update(original_env)

    def test_config_environment_variable_presence_check(self):
        """Test checking for presence of optional environment variables."""
        original_env = os.environ.copy()

        try:
            # Test without credentials
            config1 = ConfigLoader.load()
            assert config1.export.enabled is False

            # Test with credentials
            os.environ["SUPABASE_URL"] = "https://test.supabase.co"
            os.environ["SUPABASE_KEY"] = "test-key"
            os.environ["ALGOTRENDY_EXPORT_ENABLED"] = "true"

            config2 = ConfigLoader.load()
            assert config2.export.enabled is True
            assert config2.export.supabase_url == "https://test.supabase.co"

        finally:
            os.environ.clear()
            os.environ.update(original_env)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
