#!/usr/bin/env python3
"""
Tests for registry_manager.py exception handling (Task 3.3)

Focused tests for:
- IntegrityError (duplicate registry entries)
- OperationalError (concurrent access, database locked)
- DatabaseError (schema mismatch, corruption)

Plus rollback verification tests.
"""

import pytest
import json
import sqlite3
from unittest.mock import Mock, MagicMock, patch
from datetime import datetime

from ai-ml.agent_builder.registry_manager import RegistryManager
from ai-ml.agent_builder.models import AgentProfile, AgentStatus, AgentType


class TestRegistryManagerExceptionHandling:
    """Tests for specific exception handling in registry_manager.py"""

    @patch("agent_builder.registry_manager.ConnectionPool")
    def test_duplicate_registry_entry_integrity_error(self, mock_pool):
        """Test IntegrityError when registering duplicate agent name."""
        # Setup mock connection that raises IntegrityError
        mock_conn = MagicMock()
        mock_cursor = MagicMock()
        mock_pool.borrow.return_value.__enter__.return_value = mock_conn
        mock_conn.cursor.return_value = mock_cursor

        # First execute returns None (agent not found), second raises IntegrityError
        mock_cursor.execute.side_effect = [
            None,  # First SELECT for duplicate check
            sqlite3.IntegrityError("UNIQUE constraint failed: agents.name")
        ]

        registry = RegistryManager(db_pool=mock_pool, a2a_enabled=False)
        profile = AgentProfile(
            name="test-agent",
            type=AgentType.ANALYSIS,
            status=AgentStatus.DRAFT,
            metadata={},
            skills=[],
        )

        agent_id, success = registry.register_agent(profile, "test-builder")
        assert success is False
        assert agent_id == ""

    @patch("agent_builder.registry_manager.ConnectionPool")
    def test_concurrent_registry_access_operational_error(self, mock_pool):
        """Test OperationalError (database locked) triggers retry."""
        mock_conn = MagicMock()
        mock_cursor = MagicMock()
        mock_pool.borrow.return_value.__enter__.return_value = mock_conn
        mock_conn.cursor.return_value = mock_cursor

        # Simulate database locked error
        mock_cursor.execute.side_effect = sqlite3.OperationalError("database is locked")

        registry = RegistryManager(db_pool=mock_pool, a2a_enabled=False)
        profile = AgentProfile(
            name="test-agent",
            type=AgentType.ANALYSIS,
            status=AgentStatus.DRAFT,
            metadata={},
            skills=[],
        )

        # Should raise to allow caller to retry with backoff
        with pytest.raises(sqlite3.OperationalError):
            registry.register_agent(profile, "test-builder")

    @patch("agent_builder.registry_manager.ConnectionPool")
    def test_registry_schema_mismatch_database_error(self, mock_pool):
        """Test DatabaseError (corruption) is caught and converted to RuntimeError."""
        mock_conn = MagicMock()
        mock_cursor = MagicMock()
        mock_pool.borrow.return_value.__enter__.return_value = mock_conn
        mock_conn.cursor.return_value = mock_cursor

        # Simulate database corruption error
        mock_cursor.execute.side_effect = sqlite3.DatabaseError("database disk image is malformed")

        registry = RegistryManager(db_pool=mock_pool, a2a_enabled=False)
        profile = AgentProfile(
            name="test-agent",
            type=AgentType.ANALYSIS,
            status=AgentStatus.DRAFT,
            metadata={},
            skills=[],
        )

        # Should raise RuntimeError wrapping the DatabaseError
        with pytest.raises(RuntimeError) as exc_info:
            registry.register_agent(profile, "test-builder")

        assert "Critical database error" in str(exc_info.value)

    @patch("agent_builder.registry_manager.ConnectionPool")
    def test_invalid_metadata_json_decode_error(self, mock_pool):
        """Test JSONDecodeError when parsing agent metadata."""
        mock_conn = MagicMock()
        mock_cursor = MagicMock()
        mock_pool.borrow.return_value.__enter__.return_value = mock_conn
        mock_conn.cursor.return_value = mock_cursor

        # Mock get_agent_by_id with invalid JSON
        mock_cursor.execute.side_effect = None  # Reset side effects
        mock_cursor.fetchone.return_value = MagicMock(spec=['__getitem__'])
        mock_cursor.fetchall.return_value = []

        # Mock row as a dict-like object with invalid JSON
        row_dict = {
            "id": "test-id",
            "name": "test-agent",
            "metadata": "invalid json {{"
        }

        mock_cursor.execute.side_effect = None
        mock_cursor.fetchone.side_effect = [row_dict]  # First call returns row_dict
        mock_cursor.fetchall.return_value = []

        registry = RegistryManager(db_pool=mock_pool, a2a_enabled=False)

        # Attempt to get agent will fail on JSON parse
        with patch("json.loads", side_effect=json.JSONDecodeError("msg", "doc", 0)):
            result = registry.get_agent_by_id("test-id")
            assert result is None

    @patch("agent_builder.registry_manager.ConnectionPool")
    def test_update_agent_with_rollback_on_integrity_error(self, mock_pool):
        """Test that failed updates are handled properly on constraint violation."""
        mock_conn = MagicMock()
        mock_cursor = MagicMock()
        mock_pool.borrow.return_value.__enter__.return_value = mock_conn
        mock_conn.cursor.return_value = mock_cursor

        # Setup: agent exists, update fails with integrity error
        mock_cursor.fetchone.return_value = ("test-id",)  # Agent exists
        mock_cursor.execute.side_effect = [
            None,  # SELECT for existence check
            sqlite3.IntegrityError("UNIQUE constraint failed")  # UPDATE fails
        ]

        registry = RegistryManager(db_pool=mock_pool, a2a_enabled=False)
        result = registry.update_agent_version("test-id", "2.0.0")

        assert result is False

    @patch("agent_builder.registry_manager.ConnectionPool")
    def test_link_a2a_artifact_success_with_commit(self, mock_pool):
        """Test A2A artifact linkage with proper commit."""
        mock_conn = MagicMock()
        mock_cursor = MagicMock()
        mock_pool.borrow.return_value.__enter__.return_value = mock_conn
        mock_conn.cursor.return_value = mock_cursor

        # Agent exists with metadata
        mock_cursor.fetchone.return_value = ('{"existing": "data"}',)

        # Linkage succeeds
        mock_cursor.execute.side_effect = None
        mock_conn.commit.return_value = None

        registry = RegistryManager(db_pool=mock_pool, a2a_enabled=False)
        result = registry.link_to_a2a_artifact("test-id", "test-artifact")

        assert result is True
        # Verify commit was called (no rollback)
        mock_conn.commit.assert_called()

    @patch("agent_builder.registry_manager.ConnectionPool")
    def test_link_a2a_artifact_integrity_error_no_commit(self, mock_pool):
        """Test A2A artifact linkage fails gracefully on integrity error."""
        mock_conn = MagicMock()
        mock_cursor = MagicMock()
        mock_pool.borrow.return_value.__enter__.return_value = mock_conn
        mock_conn.cursor.return_value = mock_cursor

        # Agent exists with metadata
        mock_cursor.fetchone.return_value = ('{"existing": "data"}',)

        # Update fails with integrity error
        mock_cursor.execute.side_effect = [
            None,  # SELECT metadata
            sqlite3.IntegrityError("Constraint violation")  # UPDATE fails
        ]

        registry = RegistryManager(db_pool=mock_pool, a2a_enabled=False)
        result = registry.link_to_a2a_artifact("test-id", "test-artifact")

        assert result is False

    @patch("agent_builder.registry_manager.ConnectionPool")
    def test_verify_registry_integrity_with_locked_database(self, mock_pool):
        """Test registry integrity check handles locked database gracefully."""
        mock_conn = MagicMock()
        mock_cursor = MagicMock()
        mock_pool.borrow.return_value.__enter__.return_value = mock_conn
        mock_conn.cursor.return_value = mock_cursor

        # First query succeeds, second raises OperationalError
        mock_cursor.execute.side_effect = [
            None,  # First orphan check
            sqlite3.OperationalError("database is locked")  # Subsequent query fails
        ]
        mock_cursor.fetchone.return_value = (0,)

        registry = RegistryManager(db_pool=mock_pool, a2a_enabled=False)
        result = registry.verify_registry_integrity()

        # Should handle gracefully and report issues
        assert result["is_healthy"] is False
        assert len(result["issues"]) > 0

    @patch("agent_builder.registry_manager.ConnectionPool")
    def test_calculate_builder_stats_with_database_error(self, mock_pool):
        """Test stats calculation handles database errors gracefully."""
        mock_conn = MagicMock()
        mock_cursor = MagicMock()
        mock_pool.borrow.return_value.__enter__.return_value = mock_conn
        mock_conn.cursor.return_value = mock_cursor

        # Any query raises database error
        mock_cursor.execute.side_effect = sqlite3.DatabaseError("I/O error")

        registry = RegistryManager(db_pool=mock_pool, a2a_enabled=False)
        result = registry.calculate_builder_stats("test-builder")

        # Should return empty dict instead of crashing
        assert result == {}

    @patch("agent_builder.registry_manager.ConnectionPool")
    def test_get_registry_health_with_operational_error(self, mock_pool):
        """Test health check handles operational errors gracefully."""
        mock_conn = MagicMock()
        mock_cursor = MagicMock()
        mock_pool.borrow.return_value.__enter__.return_value = mock_conn
        mock_conn.cursor.return_value = mock_cursor

        # Mock calculate_registry_stats to succeed, verify_registry_integrity to fail
        with patch.object(RegistryManager, 'calculate_registry_stats', return_value={"total_agents": 0}):
            with patch.object(RegistryManager, 'verify_registry_integrity', side_effect=sqlite3.OperationalError("database is locked")):
                registry = RegistryManager(db_pool=mock_pool, a2a_enabled=False)
                result = registry.get_registry_health()

                # Should handle gracefully and return error or unhealthy status
                assert result["status"] in ["error", "unhealthy"]


class TestExceptionLayering:
    """Test proper layering of exceptions per Three-Layer Model."""

    @patch("agent_builder.registry_manager.ConnectionPool")
    def test_layer1_transient_locked_exception_reraises(self, mock_pool):
        """Layer 1: Transient errors should be re-raised for caller retry."""
        mock_conn = MagicMock()
        mock_cursor = MagicMock()
        mock_pool.borrow.return_value.__enter__.return_value = mock_conn
        mock_conn.cursor.return_value = mock_cursor

        mock_cursor.execute.side_effect = sqlite3.OperationalError("database is locked")

        registry = RegistryManager(db_pool=mock_pool, a2a_enabled=False)
        profile = AgentProfile(
            name="test",
            type=AgentType.ANALYSIS,
            status=AgentStatus.DRAFT,
            metadata={},
            skills=[],
        )

        # Must re-raise for caller to implement backoff
        with pytest.raises(sqlite3.OperationalError) as exc_info:
            registry.register_agent(profile, "builder")

        assert "database is locked" in str(exc_info.value)

    @patch("agent_builder.registry_manager.ConnectionPool")
    def test_layer2_permanent_integrity_returns_false(self, mock_pool):
        """Layer 2: Data/Format errors should return False or None."""
        mock_conn = MagicMock()
        mock_cursor = MagicMock()
        mock_pool.borrow.return_value.__enter__.return_value = mock_conn
        mock_conn.cursor.return_value = mock_cursor

        # Simulate duplicate entry
        mock_cursor.fetchone.return_value = None  # No duplicate yet
        mock_cursor.execute.side_effect = [
            None,
            sqlite3.IntegrityError("UNIQUE constraint failed")
        ]

        registry = RegistryManager(db_pool=mock_pool, a2a_enabled=False)
        profile = AgentProfile(
            name="test",
            type=AgentType.ANALYSIS,
            status=AgentStatus.DRAFT,
            metadata={},
            skills=[],
        )

        agent_id, success = registry.register_agent(profile, "builder")

        # Must return False, not raise
        assert success is False

    @patch("agent_builder.registry_manager.ConnectionPool")
    def test_layer3_critical_database_error_raises_runtime_error(self, mock_pool):
        """Layer 3: Infrastructure errors should raise RuntimeError."""
        mock_conn = MagicMock()
        mock_cursor = MagicMock()
        mock_pool.borrow.return_value.__enter__.return_value = mock_conn
        mock_conn.cursor.return_value = mock_cursor

        mock_cursor.execute.side_effect = sqlite3.DatabaseError("database disk image is malformed")

        registry = RegistryManager(db_pool=mock_pool, a2a_enabled=False)
        profile = AgentProfile(
            name="test",
            type=AgentType.ANALYSIS,
            status=AgentStatus.DRAFT,
            metadata={},
            skills=[],
        )

        # Must raise RuntimeError, not just return False
        with pytest.raises(RuntimeError):
            registry.register_agent(profile, "builder")


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
