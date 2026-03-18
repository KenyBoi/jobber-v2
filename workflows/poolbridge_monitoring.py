#!/usr/bin/env python3
"""
PoolBridge Monitoring, Observability, and Health Endpoint

Provides structured logging, health status tracking, and operational visibility
for the A2A ↔ Hatchet PoolBridge synchronization service.

Features:
  - Structured JSON logging with task context
  - Health endpoint (HTTP GET /bridge/health on port 8081)
  - Metrics tracking (syncs, tasks, jobs, errors)
  - Persistent error log (SQLite, auto-cleanup to 1000 entries)
  - Health status determination (healthy/degraded/unhealthy)

Usage:
    from workflows.poolbridge_monitoring import (
        PoolBridgeMonitor,
        HealthServer,
    )

    # Initialize monitoring
    monitor = PoolBridgeMonitor()

    # Log sync operations
    monitor.log_sync_start(task_count=5)
    monitor.log_task_claimed("task-123", "agent-name")
    monitor.log_job_created("task-123", "hatchet-job-abc")
    monitor.log_error("task-123", "Hatchet API error", {"status": 500})

    # Start health endpoint (separate thread)
    server = HealthServer(monitor, port=8081)
    server.start()

    # Check health status
    health = monitor.get_health_status()
    print(f"Status: {health['status']}")  # 'healthy' | 'degraded' | 'unhealthy'

Architecture:
  - PoolBridgeMonitor: In-memory metrics + SQLite error log
  - HealthServer: Flask HTTP endpoint for health checks
  - Metrics: Cumulative counters, timestamps, recent error log
  - Error Log: SQLite with auto-cleanup, retains last 1000 entries

Integration with poolbridge_main.py:
  monitor.log_sync_start()  # Start of sync cycle
  monitor.log_task_claimed(task_id, agent_name)  # Task claimed
  monitor.log_job_created(task_id, hatchet_job_id)  # Hatchet job created
  monitor.log_error(task_id, error_type, context)  # Error occurred
  monitor.log_sync_complete()  # End of sync cycle
"""

import json
import logging
import os
import sqlite3
import threading
import time
from contextlib import closing
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional

logger = logging.getLogger("poolbridge_monitoring")


# =============================================================================
# DATA MODELS
# =============================================================================


@dataclass
class SyncMetrics:
    """Metrics for a single sync operation."""

    timestamp: str
    """ISO timestamp when sync started."""

    duration_ms: int = 0
    """Duration of sync in milliseconds."""

    tasks_polled: int = 0
    """Number of tasks polled from A2A pool."""

    tasks_claimed: int = 0
    """Number of tasks claimed by poller."""

    jobs_created: int = 0
    """Number of Hatchet jobs created."""

    jobs_completed: int = 0
    """Number of jobs completed (during this sync)."""

    jobs_failed: int = 0
    """Number of jobs failed."""

    errors: int = 0
    """Number of errors encountered during sync."""

    def to_dict(self) -> Dict[str, Any]:
        """Convert to JSON-serializable dict."""
        return asdict(self)


@dataclass
class ErrorRecord:
    """Single error record for persistent logging."""

    id: int
    """Auto-increment ID in database."""

    timestamp: str
    """ISO timestamp when error occurred."""

    task_id: str
    """A2A task ID (if applicable)."""

    error_type: str
    """Type of error (e.g., 'HatchetAPIError')."""

    message: str
    """Error message."""

    context: Dict[str, Any]
    """Additional context (status codes, stack traces, etc.)."""

    def to_dict(self) -> Dict[str, Any]:
        """Convert to JSON-serializable dict."""
        return {
            "id": self.id,
            "timestamp": self.timestamp,
            "task_id": self.task_id,
            "error_type": self.error_type,
            "message": self.message,
            "context": self.context,
        }


@dataclass
class HealthStatus:
    """Health status of PoolBridge service."""

    status: str
    """One of: 'healthy', 'degraded', 'unhealthy'."""

    last_sync: Optional[str] = None
    """ISO timestamp of last successful sync."""

    error_count: int = 0
    """Number of errors in last 30 minutes."""

    syncs_total: int = 0
    """Total number of syncs since service start."""

    tasks_claimed: int = 0
    """Total tasks claimed."""

    jobs_created: int = 0
    """Total jobs created."""

    jobs_completed: int = 0
    """Total jobs completed."""

    jobs_failed: int = 0
    """Total jobs failed."""

    errors_total: int = 0
    """Total errors encountered."""

    next_sync: Optional[str] = None
    """ISO timestamp of next scheduled sync (if known)."""

    recent_errors: List[Dict[str, Any]] = field(default_factory=list)
    """Last 10 errors (for debugging)."""

    def to_dict(self) -> Dict[str, Any]:
        """Convert to JSON-serializable dict."""
        return {
            "status": self.status,
            "last_sync": self.last_sync,
            "error_count": self.error_count,
            "syncs_total": self.syncs_total,
            "tasks_claimed": self.tasks_claimed,
            "jobs_created": self.jobs_created,
            "jobs_completed": self.jobs_completed,
            "jobs_failed": self.jobs_failed,
            "errors_total": self.errors_total,
            "next_sync": self.next_sync,
            "recent_errors": self.recent_errors,
        }


# =============================================================================
# POOLBRIDGE MONITOR
# =============================================================================


class PoolBridgeMonitor:
    """
    Central monitoring and observability hub for PoolBridge.

    Tracks:
    - Sync metrics (tasks polled, jobs created, errors)
    - Health status (healthy/degraded/unhealthy)
    - Persistent error log (SQLite)
    - Recent error log (in-memory, last 10)

    Thread-safe for concurrent access.
    """

    def __init__(self, log_dir: Optional[Path] = None):
        """
        Initialize monitor.

        Args:
            log_dir: Directory for error log database.
                     Default: /opt/algotrendy/logs
        """
        if log_dir is None:
            log_dir = Path(
                os.environ.get("POOLBRIDGE_LOG_DIR", "/opt/algotrendy/logs")
            )

        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)

        self.db_path = self.log_dir / "poolbridge_errors.db"

        # In-memory metrics
        self._lock = threading.Lock()
        self._syncs_total = 0
        self._tasks_claimed = 0
        self._jobs_created = 0
        self._jobs_completed = 0
        self._jobs_failed = 0
        self._errors_total = 0
        self._last_sync_timestamp: Optional[str] = None
        self._last_sync_duration_ms = 0
        self._current_sync_start: Optional[float] = None
        self._recent_errors: List[Dict[str, Any]] = []
        self._max_recent_errors = 10

        # Initialize SQLite error log
        self._init_db()

        logger.info(f"PoolBridge monitor initialized (log dir: {self.log_dir})")

    def _init_db(self) -> None:
        """Initialize SQLite database for error logging."""
        try:
            with closing(self._connect_db()) as conn:
                cursor = conn.cursor()

                # Create errors table
                cursor.execute(
                    """
                    CREATE TABLE IF NOT EXISTS errors (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        timestamp TEXT NOT NULL,
                        task_id TEXT,
                        error_type TEXT NOT NULL,
                        message TEXT NOT NULL,
                        context TEXT NOT NULL,
                        created_at INTEGER NOT NULL
                    )
                    """
                )

                # Create index on timestamp for efficient queries
                cursor.execute(
                    "CREATE INDEX IF NOT EXISTS idx_timestamp ON errors(timestamp)"
                )

                conn.commit()
            logger.debug(f"Initialized error log database: {self.db_path}")
        except sqlite3.Error as e:
            logger.error(f"Failed to initialize error log database: {e}")
            # Don't crash - errors can be logged to memory instead

    def _connect_db(self) -> sqlite3.Connection:
        """Create a configured SQLite connection for monitor operations."""
        conn = sqlite3.connect(str(self.db_path), timeout=5)
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA busy_timeout=5000")
        return conn

    def log_sync_start(self, task_count: int = 0) -> None:
        """
        Log start of sync cycle.

        Args:
            task_count: Number of tasks being processed in this sync.
        """
        with self._lock:
            self._current_sync_start = time.time()
            logger.info(
                json.dumps(
                    {
                        "event": "sync_start",
                        "timestamp": datetime.now(timezone.utc).isoformat(),
                        "task_count": task_count,
                    }
                )
            )

    def log_sync_complete(self) -> None:
        """Log end of sync cycle."""
        with self._lock:
            if self._current_sync_start is None:
                logger.warning("sync_complete called without sync_start")
                return

            duration_ms = int((time.time() - self._current_sync_start) * 1000)
            self._last_sync_timestamp = datetime.now(timezone.utc).isoformat()
            self._last_sync_duration_ms = duration_ms
            self._syncs_total += 1
            self._current_sync_start = None

            logger.info(
                json.dumps(
                    {
                        "event": "sync_complete",
                        "timestamp": self._last_sync_timestamp,
                        "duration_ms": duration_ms,
                    }
                )
            )

    def log_task_claimed(self, task_id: str, agent_name: str) -> None:
        """
        Log task claimed from A2A pool.

        Args:
            task_id: A2A task ID.
            agent_name: Agent claiming the task.
        """
        with self._lock:
            self._tasks_claimed += 1

        logger.info(
            json.dumps(
                {
                    "event": "task_claimed",
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "task_id": task_id,
                    "agent_name": agent_name,
                }
            )
        )

    def log_job_created(self, task_id: str, hatchet_job_id: str) -> None:
        """
        Log Hatchet job created.

        Args:
            task_id: A2A task ID.
            hatchet_job_id: Hatchet run ID.
        """
        with self._lock:
            self._jobs_created += 1

        logger.info(
            json.dumps(
                {
                    "event": "job_created",
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "task_id": task_id,
                    "hatchet_job_id": hatchet_job_id,
                }
            )
        )

    def log_job_completed(self, task_id: str, hatchet_job_id: str) -> None:
        """
        Log Hatchet job completed.

        Args:
            task_id: A2A task ID.
            hatchet_job_id: Hatchet run ID.
        """
        with self._lock:
            self._jobs_completed += 1

        logger.info(
            json.dumps(
                {
                    "event": "job_completed",
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "task_id": task_id,
                    "hatchet_job_id": hatchet_job_id,
                }
            )
        )

    def log_job_failed(self, task_id: str, hatchet_job_id: str, reason: str) -> None:
        """
        Log Hatchet job failed.

        Args:
            task_id: A2A task ID.
            hatchet_job_id: Hatchet run ID.
            reason: Reason for failure.
        """
        with self._lock:
            self._jobs_failed += 1

        logger.error(
            json.dumps(
                {
                    "event": "job_failed",
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "task_id": task_id,
                    "hatchet_job_id": hatchet_job_id,
                    "reason": reason,
                }
            )
        )

    def log_error(
        self,
        task_id: str,
        error_type: str,
        context: Optional[Dict[str, Any]] = None,
        message: str = "",
    ) -> None:
        """
        Log error to both in-memory and persistent storage.

        Args:
            task_id: A2A task ID (if applicable).
            error_type: Type of error (e.g., 'HatchetAPIError', 'A2AIOError').
            context: Additional context dict (status codes, stack trace, etc.).
            message: Error message.
        """
        if context is None:
            context = {}

        timestamp = datetime.now(timezone.utc).isoformat()

        with self._lock:
            self._errors_total += 1

            # Store in recent errors (keep last N)
            error_dict = {
                "timestamp": timestamp,
                "task_id": task_id,
                "error_type": error_type,
                "message": message,
                "context": context,
            }
            self._recent_errors.append(error_dict)
            if len(self._recent_errors) > self._max_recent_errors:
                self._recent_errors.pop(0)

        # Log to structured logger
        logger.error(
            json.dumps(
                {
                    "event": "error",
                    "timestamp": timestamp,
                    "task_id": task_id,
                    "error_type": error_type,
                    "message": message,
                    "context": context,
                }
            )
        )

        # Store in SQLite (don't block on I/O)
        try:
            self._store_error_db(timestamp, task_id, error_type, message, context)
        except Exception as e:
            logger.warning(f"Failed to store error in database: {e}")

    def _store_error_db(
        self,
        timestamp: str,
        task_id: str,
        error_type: str,
        message: str,
        context: Dict[str, Any],
    ) -> None:
        """Store error in SQLite database (called in background)."""
        try:
            with closing(self._connect_db()) as conn:
                cursor = conn.cursor()

                cursor.execute(
                    """
                    INSERT INTO errors
                    (timestamp, task_id, error_type, message, context, created_at)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (
                        timestamp,
                        task_id,
                        error_type,
                        message,
                        json.dumps(context),
                        int(time.time()),
                    ),
                )
                conn.commit()

                # Auto-cleanup: keep only last 1000 entries
                cursor.execute(
                    """
                    DELETE FROM errors
                    WHERE id NOT IN (
                        SELECT id FROM errors
                        ORDER BY created_at DESC
                        LIMIT 1000
                    )
                    """
                )
                conn.commit()

        except sqlite3.Error as e:
            logger.warning(f"Database operation failed: {e}")

    def get_health_status(self) -> HealthStatus:
        """
        Determine health status based on metrics and error log.

        Status logic:
        - healthy: synced < 5 minutes ago AND error_count <= 5 in last 30 min
        - degraded: synced < 30 minutes ago OR error_count > 5 in last 30 min
        - unhealthy: no sync > 30 minutes ago OR critical error

        Returns:
            HealthStatus object with status and detailed metrics.
        """
        with self._lock:
            last_sync = self._last_sync_timestamp
            errors_total = self._errors_total
            syncs_total = self._syncs_total
            tasks_claimed = self._tasks_claimed
            jobs_created = self._jobs_created
            jobs_completed = self._jobs_completed
            jobs_failed = self._jobs_failed
            recent_errors = self._recent_errors.copy()

        # Count errors in last 30 minutes
        error_count_30min = self._count_errors_since(minutes=30)

        # Determine status
        status = "healthy"

        if last_sync is None:
            # Never synced
            status = "unhealthy"
        else:
            last_sync_dt = datetime.fromisoformat(last_sync.replace("Z", "+00:00"))
            now = datetime.now(timezone.utc)
            minutes_since_sync = (now - last_sync_dt).total_seconds() / 60

            # Check time thresholds
            if minutes_since_sync > 30:
                status = "unhealthy"
            elif minutes_since_sync > 5:
                status = "degraded"

        # Check error thresholds
        if error_count_30min > 5:
            status = "degraded"

        # Format recent errors for response
        recent_errors_formatted = [e.copy() for e in recent_errors]

        return HealthStatus(
            status=status,
            last_sync=last_sync,
            error_count=error_count_30min,
            syncs_total=syncs_total,
            tasks_claimed=tasks_claimed,
            jobs_created=jobs_created,
            jobs_completed=jobs_completed,
            jobs_failed=jobs_failed,
            errors_total=errors_total,
            recent_errors=recent_errors_formatted,
        )

    def _count_errors_since(self, minutes: int = 30) -> int:
        """Count errors in the last N minutes from SQLite."""
        try:
            with closing(self._connect_db()) as conn:
                cursor = conn.cursor()

                cutoff_timestamp = datetime.now(timezone.utc) - timedelta(
                    minutes=minutes
                )

                cursor.execute(
                    "SELECT COUNT(*) FROM errors WHERE timestamp > ?",
                    (cutoff_timestamp.isoformat(),),
                )
                result = cursor.fetchone()

                return result[0] if result else 0

        except sqlite3.Error as e:
            logger.warning(f"Failed to count errors: {e}")
            return 0

    def get_recent_errors(self, limit: int = 10) -> List[Dict[str, Any]]:
        """
        Get most recent errors from persistent storage.

        Args:
            limit: Maximum number of errors to return.

        Returns:
            List of error records (newest first).
        """
        try:
            with closing(self._connect_db()) as conn:
                cursor = conn.cursor()

                cursor.execute(
                    """
                    SELECT id, timestamp, task_id, error_type, message, context
                    FROM errors
                    ORDER BY created_at DESC
                    LIMIT ?
                    """,
                    (limit,),
                )

                rows = cursor.fetchall()

            errors = []
            for row in rows:
                errors.append(
                    {
                        "id": row[0],
                        "timestamp": row[1],
                        "task_id": row[2],
                        "error_type": row[3],
                        "message": row[4],
                        "context": json.loads(row[5]) if row[5] else {},
                    }
                )

            return errors

        except (json.JSONDecodeError, sqlite3.Error, TypeError) as e:
            logger.warning(f"Failed to retrieve errors: {e}")
            return []

    def get_metrics_dict(self) -> Dict[str, Any]:
        """Get all metrics as JSON-serializable dict."""
        health = self.get_health_status()
        return health.to_dict()


# =============================================================================
# HEALTH SERVER (FLASK)
# =============================================================================


class HealthServer:
    """
    Flask-based HTTP server for health endpoint.

    Provides:
    - GET /bridge/health → Health status (JSON)
    - Thread-safe access to monitor
    - Graceful shutdown
    """

    def __init__(self, monitor: PoolBridgeMonitor, port: int = 8081):
        """
        Initialize health server.

        Args:
            monitor: PoolBridgeMonitor instance to query.
            port: Port to listen on (default: 8081).
        """
        self.monitor = monitor
        self.port = port
        self.app = None
        self.thread: Optional[threading.Thread] = None
        self._server = None
        self.running = False

    def _create_app(self):
        """Create Flask app with health endpoints."""
        try:
            from flask import Flask, jsonify
        except ImportError:
            logger.error("Flask is required for health endpoint. Install with: pip install flask")
            return None

        app = Flask(__name__)

        @app.route("/bridge/health", methods=["GET"])
        @app.route("/health", methods=["GET"])
        def health():
            """GET /bridge/health or /health - Health status endpoint."""
            health_status = self.monitor.get_health_status()
            return jsonify(health_status.to_dict()), 200

        @app.route("/bridge/metrics", methods=["GET"])
        @app.route("/metrics", methods=["GET"])
        def metrics():
            """GET /bridge/metrics or /metrics - Detailed metrics endpoint."""
            return jsonify(self.monitor.get_metrics_dict()), 200

        @app.route("/bridge/errors", methods=["GET"])
        def errors():
            """GET /bridge/errors - Recent errors endpoint."""
            limit = 10
            return jsonify({"errors": self.monitor.get_recent_errors(limit=limit)}), 200

        @app.route("/bridge/ready", methods=["GET"])
        @app.route("/ready", methods=["GET"])
        def ready():
            """GET /bridge/ready or /ready - Readiness check."""
            health_status = self.monitor.get_health_status()
            status_code = 200 if health_status.status != "unhealthy" else 503
            return jsonify({"ready": health_status.status != "unhealthy"}), status_code

        return app

    def start(self) -> None:
        """Start health server in background thread."""
        if self.running:
            return

        self.app = self._create_app()
        if self.app is None:
            logger.error("Failed to create Flask app - health endpoint unavailable")
            return

        self.running = True
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()
        logger.info(f"Health server started on port {self.port}")

    def _run(self) -> None:
        """Run Flask server (called in background thread)."""
        try:
            # Suppress Flask's default logging
            import logging as py_logging
            from werkzeug.serving import make_server

            py_logging.getLogger("werkzeug").setLevel(py_logging.WARNING)
            self._server = make_server("0.0.0.0", self.port, self.app, threaded=True)
            self._server.serve_forever()
        except ImportError as e:
            logger.error(f"Health server dependencies unavailable: {e}")
            self.running = False
        except OSError as e:
            logger.error(f"Health server error: {e}")
            self.running = False
        finally:
            self._server = None

    def stop(self) -> None:
        """Stop health server gracefully."""
        if not self.running:
            return

        self.running = False
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
        if self.thread and self.thread.is_alive():
            self.thread.join(timeout=2)
        self.thread = None
        logger.info("Health server stopped")


# =============================================================================
# MODULE-LEVEL SINGLETON
# =============================================================================


_monitor: Optional[PoolBridgeMonitor] = None
_health_server: Optional[HealthServer] = None


def get_monitor() -> PoolBridgeMonitor:
    """Get or create module-level monitor singleton."""
    global _monitor
    if _monitor is None:
        _monitor = PoolBridgeMonitor()
    return _monitor


def start_health_server(port: int = 8081) -> HealthServer:
    """Start module-level health server singleton."""
    global _monitor, _health_server

    if _monitor is None:
        _monitor = PoolBridgeMonitor()

    if _health_server is None or not _health_server.running or _health_server.port != port:
        _health_server = HealthServer(_monitor, port=port)
        _health_server.start()

    return _health_server
