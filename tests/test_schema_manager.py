"""
Unit tests for Conversation Logger Schema Manager

Tests cover:
- Database initialization
- Schema validation
- Version management
- Error handling
- Thread-safety
- Statistics collection

Created: 2026-02-04
"""

import pytest
import sqlite3
import threading
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from conversation_logger.schema_manager import SchemaManager, init_database, validate_database


class TestSchemaManager:
    """Test suite for SchemaManager class."""

    @pytest.fixture
    def temp_db_path(self):
        """Create temporary database directory for testing."""
        with TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "test.db"
            yield db_path

    def test_init_creates_database_file(self, temp_db_path):
        """Test that init_database creates the database file."""
        manager = SchemaManager(temp_db_path)
        assert not temp_db_path.exists()

        success = manager.init_database()

        assert success
        assert temp_db_path.exists()

    def test_init_creates_all_required_tables(self, temp_db_path):
        """Test that all required tables are created."""
        manager = SchemaManager(temp_db_path)
        manager.init_database()

        conn = sqlite3.connect(str(temp_db_path))
        cursor = conn.cursor()

        required_tables = [
            "sessions",
            "events",
            "artifacts",
            "tool_invocations",
            "metadata",
            "events_fts",  # FTS virtual table
        ]

        cursor.execute("SELECT name FROM sqlite_master WHERE type='table'")
        existing_tables = {row[0] for row in cursor.fetchall()}

        for table in required_tables:
            assert table in existing_tables, f"Missing table: {table}"

        conn.close()

    def test_init_creates_required_indexes(self, temp_db_path):
        """Test that all required indexes are created."""
        manager = SchemaManager(temp_db_path)
        manager.init_database()

        conn = sqlite3.connect(str(temp_db_path))
        cursor = conn.cursor()

        required_indexes = [
            "idx_sessions_project",
            "idx_events_session_id",
            "idx_events_timestamp",
            "idx_artifacts_session",
            "idx_tool_invocations_tool_name",
        ]

        cursor.execute("SELECT name FROM sqlite_master WHERE type='index'")
        existing_indexes = {row[0] for row in cursor.fetchall()}

        for index in required_indexes:
            assert index in existing_indexes, f"Missing index: {index}"

        conn.close()

    def test_init_enables_foreign_keys(self, temp_db_path):
        """Test that foreign key constraints are enabled."""
        manager = SchemaManager(temp_db_path)
        manager.init_database()

        conn = sqlite3.connect(str(temp_db_path))
        cursor = conn.cursor()

        cursor.execute("PRAGMA foreign_keys")
        result = cursor.fetchone()[0]

        assert result == 1, "Foreign keys should be enabled"
        conn.close()

    def test_init_is_idempotent(self, temp_db_path):
        """Test that calling init multiple times is safe."""
        manager = SchemaManager(temp_db_path)

        # First init
        success1 = manager.init_database()
        assert success1

        # Second init (should not fail)
        success2 = manager.init_database()
        assert success2

        # Verify schema still valid
        valid, msg = manager.validate_schema()
        assert valid, f"Schema validation failed: {msg}"

    def test_validate_schema_detects_missing_tables(self, temp_db_path):
        """Test that validation detects missing required tables."""
        manager = SchemaManager(temp_db_path)

        # Create minimal database without sessions table
        conn = sqlite3.connect(str(temp_db_path))
        conn.execute("CREATE TABLE dummy (id TEXT)")
        conn.commit()
        conn.close()

        valid, msg = manager.validate_schema()
        assert not valid
        assert "Missing tables" in msg

    def test_validate_schema_passes_valid_database(self, temp_db_path):
        """Test that validation passes for properly initialized database."""
        manager = SchemaManager(temp_db_path)
        manager.init_database()

        valid, msg = manager.validate_schema()
        assert valid, f"Validation should pass: {msg}"
        assert "passed" in msg.lower()

    def test_get_schema_version(self, temp_db_path):
        """Test retrieving schema version."""
        manager = SchemaManager(temp_db_path)
        manager.init_database()

        version = manager.get_schema_version()
        assert version == "1.0"

    def test_get_schema_version_uninitialized(self, temp_db_path):
        """Test getting version from uninitialized database."""
        manager = SchemaManager(temp_db_path)
        version = manager.get_schema_version()
        assert version is None

    def test_create_connection(self, temp_db_path):
        """Test creating database connection."""
        manager = SchemaManager(temp_db_path)
        manager.init_database()

        conn = manager.create_connection()
        assert isinstance(conn, sqlite3.Connection)

        # Test connection works
        cursor = conn.cursor()
        cursor.execute("SELECT COUNT(*) FROM sessions")
        count = cursor.fetchone()[0]
        assert count == 0

        conn.close()

    def test_create_connection_enables_foreign_keys(self, temp_db_path):
        """Test that created connections have foreign keys enabled."""
        manager = SchemaManager(temp_db_path)
        manager.init_database()

        conn = manager.create_connection()
        cursor = conn.cursor()

        cursor.execute("PRAGMA foreign_keys")
        result = cursor.fetchone()[0]

        assert result == 1
        conn.close()

    def test_insert_session_record(self, temp_db_path):
        """Test inserting a session record."""
        manager = SchemaManager(temp_db_path)
        manager.init_database()

        conn = manager.create_connection()
        cursor = conn.cursor()

        # Insert a session
        cursor.execute(
            """
            INSERT INTO sessions (
                session_id, created_at, updated_at, user_id, project,
                source, model
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                "test-session-1",
                "2026-02-04T10:00:00",
                "2026-02-04T10:00:00",
                "user-123",
                "algotrendy-v6",
                "claude-code-cli",
                "claude-opus-4.5",
            ),
        )
        conn.commit()

        # Verify insertion
        cursor.execute("SELECT COUNT(*) FROM sessions")
        count = cursor.fetchone()[0]
        assert count == 1

        conn.close()

    def test_insert_event_record(self, temp_db_path):
        """Test inserting an event record."""
        manager = SchemaManager(temp_db_path)
        manager.init_database()

        conn = manager.create_connection()
        cursor = conn.cursor()

        # First create a session (foreign key requirement)
        cursor.execute(
            """
            INSERT INTO sessions (
                session_id, created_at, updated_at, user_id, project,
                source, model
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                "test-session-1",
                "2026-02-04T10:00:00",
                "2026-02-04T10:00:00",
                "user-123",
                "algotrendy-v6",
                "claude-code-cli",
                "claude-opus-4.5",
            ),
        )

        # Insert event
        cursor.execute(
            """
            INSERT INTO events (
                event_id, session_id, timestamp_utc, event_type, content, project
            ) VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                "event-1",
                "test-session-1",
                "2026-02-04T10:00:01",
                "prompt",
                "Test prompt content",
                "algotrendy-v6",
            ),
        )
        conn.commit()

        # Verify insertion
        cursor.execute("SELECT COUNT(*) FROM events")
        count = cursor.fetchone()[0]
        assert count == 1

        conn.close()

    def test_fts_search(self, temp_db_path):
        """Test full-text search functionality."""
        manager = SchemaManager(temp_db_path)
        manager.init_database()

        conn = manager.create_connection()
        cursor = conn.cursor()

        # Create session
        cursor.execute(
            """
            INSERT INTO sessions (
                session_id, created_at, updated_at, user_id, project,
                source, model
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                "test-session-1",
                "2026-02-04T10:00:00",
                "2026-02-04T10:00:00",
                "user-123",
                "algotrendy-v6",
                "claude-code-cli",
                "claude-opus-4.5",
            ),
        )

        # Insert searchable event
        cursor.execute(
            """
            INSERT INTO events (
                event_id, session_id, timestamp_utc, event_type, content, project
            ) VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                "event-1",
                "test-session-1",
                "2026-02-04T10:00:01",
                "response",
                "This is a test response about authentication system",
                "algotrendy-v6",
            ),
        )
        conn.commit()

        # Perform FTS search
        cursor.execute(
            "SELECT * FROM events_fts WHERE events_fts MATCH 'authentication'"
        )
        results = cursor.fetchall()

        assert len(results) > 0, "FTS search should find matching content"

        conn.close()

    def test_thread_safety(self, temp_db_path):
        """Test thread-safe operations using manager locks."""
        manager = SchemaManager(temp_db_path)
        manager.init_database()

        results = []
        errors = []

        def insert_session(session_id: str):
            try:
                conn = manager.create_connection()
                cursor = conn.cursor()

                cursor.execute(
                    """
                    INSERT INTO sessions (
                        session_id, created_at, updated_at, user_id, project,
                        source, model
                    ) VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        session_id,
                        "2026-02-04T10:00:00",
                        "2026-02-04T10:00:00",
                        "user-123",
                        "algotrendy-v6",
                        "claude-code-cli",
                        "claude-opus-4.5",
                    ),
                )
                conn.commit()
                conn.close()
                results.append(session_id)
            except Exception as e:
                errors.append(e)

        # Create multiple threads
        threads = []
        for i in range(5):
            t = threading.Thread(target=insert_session, args=(f"session-{i}",))
            threads.append(t)
            t.start()

        # Wait for all threads
        for t in threads:
            t.join()

        assert len(errors) == 0, f"Errors occurred: {errors}"
        assert len(results) == 5, "All sessions should be inserted"

    def test_get_database_stats(self, temp_db_path):
        """Test collecting database statistics."""
        manager = SchemaManager(temp_db_path)
        manager.init_database()

        # Insert some data
        conn = manager.create_connection()
        cursor = conn.cursor()

        cursor.execute(
            """
            INSERT INTO sessions (
                session_id, created_at, updated_at, user_id, project,
                source, model
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                "test-session-1",
                "2026-02-04T10:00:00",
                "2026-02-04T10:00:00",
                "user-123",
                "algotrendy-v6",
                "claude-code-cli",
                "claude-opus-4.5",
            ),
        )
        conn.commit()
        conn.close()

        stats = manager.get_database_stats()

        assert stats is not None
        assert stats["file_size_bytes"] > 0
        assert stats["table_counts"]["sessions"] == 1
        assert stats["schema_version"] == "1.0"
        assert stats["index_count"] > 0

    def test_reset_database(self, temp_db_path):
        """Test database reset functionality."""
        manager = SchemaManager(temp_db_path)
        manager.init_database()

        # Insert data
        conn = manager.create_connection()
        cursor = conn.cursor()

        cursor.execute(
            """
            INSERT INTO sessions (
                session_id, created_at, updated_at, user_id, project,
                source, model
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                "test-session-1",
                "2026-02-04T10:00:00",
                "2026-02-04T10:00:00",
                "user-123",
                "algotrendy-v6",
                "claude-code-cli",
                "claude-opus-4.5",
            ),
        )
        conn.commit()
        conn.close()

        # Verify data exists
        stats = manager.get_database_stats()
        assert stats["table_counts"]["sessions"] == 1

        # Reset database (with confirmation)
        success = manager.reset_database(confirm=True)
        assert success

        # Verify database is clean
        stats = manager.get_database_stats()
        assert stats["table_counts"]["sessions"] == 0

    def test_reset_requires_confirmation(self, temp_db_path):
        """Test that reset requires explicit confirmation."""
        manager = SchemaManager(temp_db_path)
        manager.init_database()

        # Reset without confirmation should fail
        success = manager.reset_database(confirm=False)
        assert not success

        # Database should remain intact
        valid, msg = manager.validate_schema()
        assert valid


class TestModuleFunctions:
    """Test module-level convenience functions."""

    @pytest.fixture
    def temp_db_path(self):
        """Create temporary database directory for testing."""
        with TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "test.db"
            yield db_path

    def test_init_database_function(self, temp_db_path):
        """Test init_database module function."""
        success, manager = init_database(temp_db_path)

        assert success
        assert manager is not None
        assert isinstance(manager, SchemaManager)

    def test_validate_database_function(self, temp_db_path):
        """Test validate_database module function."""
        # Initialize first
        init_database(temp_db_path)

        # Then validate
        valid, msg = validate_database(temp_db_path)
        assert valid, f"Validation failed: {msg}"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
