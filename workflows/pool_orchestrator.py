"""
A2A Pool Orchestrator Daemon

Long-running daemon that executes tasks from the A2A sprint pool.

Architecture:
- Polls the pool every 10 seconds for ready tasks
- Claims tasks (atomically, preventing double-claims)
- Dispatches to background spec-impl agents
- Sends heartbeats every 30 seconds to keep claimed tasks alive
- Handles task completion, failure, and cleanup

This daemon bridges the A2A JSON-based pool (file-based) with agent
execution via Codex CLI or Claude Code CLI (auto-detected).

Usage:
    python pool_orchestrator.py --config sprints_config.json
    python pool_orchestrator.py --sprints spr-123 spr-456
"""

import asyncio
import json
import logging
import os
import sys
import subprocess
import tempfile
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Set
from enum import Enum
import signal

from workflows.agent_cli_resolution import resolve_agent_cli


# =============================================================================
# CONFIGURATION
# =============================================================================


@dataclass
class OrchestratorConfig:
    """Configuration for the pool orchestrator."""
    sprints: List[str] = field(default_factory=list)  # Sprint IDs to monitor
    poll_interval_seconds: int = 10  # How often to check for ready tasks
    heartbeat_interval_seconds: int = 30  # How often to send heartbeats
    agent_timeout_minutes: int = 30  # Max time to wait for agent to start
    max_concurrent_tasks: int = 1  # Max tasks to run in parallel (1 = serialize to reduce token burn)
    project_id: str = "algotrendy-v6"  # A2A project ID
    a2a_data_dir: Optional[Path] = None  # A2A data directory (auto-detected if None)
    log_file: str = "logs/orchestrator.log"


def _detect_agent_cli() -> str:
    """Detect which agent CLI to use, returning the full resolved path.

    Preference order:
    1. AGENT_CLI env var override
    2. codex (OpenAI Codex CLI)
    3. claude — fallback
    """
    env_override = os.environ.get("AGENT_CLI", "").strip().lower()
    if env_override in ("codex", "claude"):
        return shutil.which(env_override) or env_override
    codex_path = shutil.which("codex")
    if codex_path:
        return codex_path
    claude_path = shutil.which("claude")
    if claude_path:
        return claude_path
    return "codex"  # default, will fail with clear error at invocation


def _detect_agent_cli() -> str:
    """Resolve the agent CLI with Windows-safe overrides and npm shim fallback."""
    resolved = resolve_agent_cli(("codex", "claude"), "codex")
    return resolved


AGENT_CLI = _detect_agent_cli()


def load_config(config_path: str) -> OrchestratorConfig:
    """Load orchestrator configuration from JSON file."""
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    # Convert sprints to list
    sprints = data.get("sprints", [])
    if isinstance(sprints, str):
        sprints = [sprints]

    config = OrchestratorConfig(
        sprints=sprints,
        poll_interval_seconds=data.get("poll_interval_seconds", 10),
        heartbeat_interval_seconds=data.get("heartbeat_interval_seconds", 30),
        agent_timeout_minutes=data.get("agent_timeout_minutes", 30),
        max_concurrent_tasks=data.get("max_concurrent_tasks", 1),
        project_id=data.get("project_id", "algotrendy-v6"),
        log_file=data.get("log_file", "logs/orchestrator.log"),
    )

    # Resolve A2A data directory
    a2a_data_env = os.environ.get("A2A_DATA_DIR")
    if a2a_data_env:
        config.a2a_data_dir = Path(a2a_data_env)
    else:
        # Default location
        home = Path.home()
        config.a2a_data_dir = (
            home / ".claude" / "mcp-servers" / "admem-a2a" / "data" / config.project_id
        )

    return config


# =============================================================================
# LOGGING SETUP
# =============================================================================


def setup_logging(log_file: str) -> logging.Logger:
    """Configure logging to console and file."""
    log_path = Path(log_file)
    log_path.parent.mkdir(parents=True, exist_ok=True)

    logger = logging.getLogger("pool_orchestrator")
    logger.setLevel(logging.DEBUG)

    # Console handler (INFO level)
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(logging.INFO)
    console_fmt = logging.Formatter(
        "[%(asctime)s] %(levelname)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    console_handler.setFormatter(console_fmt)

    # File handler (DEBUG level)
    file_handler = logging.FileHandler(log_path, encoding="utf-8")
    file_handler.setLevel(logging.DEBUG)
    file_fmt = logging.Formatter(
        "[%(asctime)s] %(name)s - %(levelname)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    file_handler.setFormatter(file_fmt)

    logger.addHandler(console_handler)
    logger.addHandler(file_handler)

    return logger


# =============================================================================
# A2A POOL OPERATIONS
# =============================================================================


class TaskStatus(Enum):
    """Task status values (matching A2A pool schema)."""
    READY = "ready"
    CLAIMED = "claimed"
    WORKING = "working"
    COMPLETED = "completed"
    FAILED = "failed"


@dataclass
class PoolTask:
    """A task in the A2A sprint pool."""
    id: str
    sprint_id: str
    title: str
    status: TaskStatus
    agent_name: str
    description: str
    input: Dict[str, Any]
    priority: int = 5
    claimed_by: Optional[str] = None
    started_at: Optional[str] = None
    completed_at: Optional[str] = None
    output: Optional[Dict[str, Any]] = None
    error: Optional[str] = None
    last_heartbeat: Optional[str] = None

    @staticmethod
    def from_dict(task_dict: Dict[str, Any], sprint_id: str) -> "PoolTask":
        """Create a PoolTask from a dictionary (loaded from JSON)."""
        return PoolTask(
            id=task_dict.get("id", task_dict.get("taskId", "")),
            sprint_id=sprint_id,
            title=task_dict.get("title", ""),
            status=TaskStatus(task_dict.get("status", "ready")),
            agent_name=task_dict.get("agentName", ""),
            description=task_dict.get("description", ""),
            input=task_dict.get("input", {}),
            priority=task_dict.get("priority", 5),
            claimed_by=task_dict.get("claimedBy"),
            started_at=task_dict.get("startedAt"),
            completed_at=task_dict.get("completedAt"),
            output=task_dict.get("output"),
            error=task_dict.get("error"),
            last_heartbeat=task_dict.get("lastHeartbeat"),
        )

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary (for JSON serialization)."""
        return {
            "id": self.id,
            "taskId": self.id,  # Support both naming conventions
            "sprintId": self.sprint_id,
            "title": self.title,
            "status": self.status.value,
            "agentName": self.agent_name,
            "description": self.description,
            "input": self.input,
            "priority": self.priority,
            "claimedBy": self.claimed_by,
            "startedAt": self.started_at,
            "completedAt": self.completed_at,
            "output": self.output,
            "error": self.error,
            "lastHeartbeat": self.last_heartbeat,
        }


class A2APoolClient:
    """Client for A2A pool operations (file-based)."""

    def __init__(self, a2a_data_dir: Path, logger: logging.Logger):
        self.a2a_data_dir = a2a_data_dir
        self.logger = logger
        self.sprints_dir = a2a_data_dir / "sprints"
        self.tasks_dir = a2a_data_dir / "pool-tasks"
        self.sprints_dir.mkdir(parents=True, exist_ok=True)
        self.tasks_dir.mkdir(parents=True, exist_ok=True)

    def load_sprint(self, sprint_id: str) -> Optional[Dict[str, Any]]:
        """Load sprint metadata from JSON."""
        sprint_file = self.sprints_dir / f"{sprint_id}.json"
        if not sprint_file.exists():
            self.logger.warning(f"Sprint file not found: {sprint_file}")
            return None

        try:
            with open(sprint_file, "r", encoding="utf-8") as f:
                return json.load(f)
        except (json.JSONDecodeError, IOError) as e:
            self.logger.error(f"Failed to load sprint {sprint_id}: {e}")
            return None

    def load_task(self, task_id: str) -> Optional[Dict[str, Any]]:
        """Load task from JSON."""
        task_file = self.tasks_dir / f"{task_id}.json"
        if not task_file.exists():
            return None

        try:
            with open(task_file, "r", encoding="utf-8") as f:
                return json.load(f)
        except (json.JSONDecodeError, IOError) as e:
            self.logger.error(f"Failed to load task {task_id}: {e}")
            return None

    def save_task(self, task: PoolTask) -> bool:
        """Save task to JSON (atomic write) while preserving existing fields."""
        task_file = self.tasks_dir / f"{task.id}.json"
        try:
            existing: Dict[str, Any] = {}
            if task_file.exists():
                try:
                    with open(task_file, "r", encoding="utf-8") as f:
                        existing = json.load(f)
                except (json.JSONDecodeError, IOError) as e:
                    self.logger.warning(
                        f"Failed to load existing task {task.id} before save; "
                        f"writing merged fallback without existing fields: {e}"
                    )

            updated = existing.copy()
            updated.update(task.to_dict())

            # Write to temp file first, then rename (atomic)
            temp_file = task_file.with_suffix(".tmp")
            with open(temp_file, "w", encoding="utf-8") as f:
                json.dump(updated, f, indent=2)

            # Atomic rename (on Windows this replaces the target)
            temp_file.replace(task_file)
            return True
        except IOError as e:
            self.logger.error(f"Failed to save task {task.id}: {e}")
            return False

    def list_ready_tasks(self, sprint_id: str) -> List[PoolTask]:
        """List all ready tasks in a sprint."""
        sprint = self.load_sprint(sprint_id)
        if not sprint:
            return []

        task_ids = sprint.get("taskIds", [])
        ready_tasks = []

        for task_id in task_ids:
            task_dict = self.load_task(task_id)
            if not task_dict:
                continue

            task = PoolTask.from_dict(task_dict, sprint_id)
            if task.status == TaskStatus.READY:
                ready_tasks.append(task)

        # Sort by priority (lower number = higher priority)
        return sorted(ready_tasks, key=lambda t: t.priority)

    def claim_task(self, task: PoolTask, orchestrator_name: str) -> bool:
        """
        Atomically claim a task (mark as claimed by orchestrator).

        Returns True if claim succeeded, False if already claimed.
        """
        # Load fresh task to check current status
        current = self.load_task(task.id)
        if not current:
            self.logger.error(f"Task not found: {task.id}")
            return False

        current_status = current.get("status", "")
        if current_status != TaskStatus.READY.value:
            self.logger.debug(
                f"Task {task.id} already claimed (status={current_status})"
            )
            return False

        # Update task: mark as claimed
        task.status = TaskStatus.CLAIMED
        task.claimed_by = orchestrator_name
        task.started_at = datetime.now(timezone.utc).isoformat()

        return self.save_task(task)

    def update_task_status(
        self,
        task: PoolTask,
        new_status: TaskStatus,
        output: Optional[Dict[str, Any]] = None,
        error: Optional[str] = None,
    ) -> bool:
        """Update task status and optionally output/error."""
        task.status = new_status
        if output is not None:
            task.output = output
        if error is not None:
            task.error = error
        if new_status in (TaskStatus.COMPLETED, TaskStatus.FAILED):
            task.completed_at = datetime.now(timezone.utc).isoformat()

        return self.save_task(task)

    def send_heartbeat(self, task: PoolTask) -> bool:
        """Update task's last heartbeat timestamp."""
        task.last_heartbeat = datetime.now(timezone.utc).isoformat()
        return self.save_task(task)


# =============================================================================
# AGENT EXECUTION
# =============================================================================


async def launch_agent_for_task(
    task: PoolTask,
    config: OrchestratorConfig,
    logger: logging.Logger,
) -> Optional[Dict[str, Any]]:
    """
    Launch a spec-impl agent for the task via CLI (Codex or Claude Code).

    Returns output dict if successful, None if failed.
    """
    # Resolve repo root for codex -C flag (orchestrator may run from any cwd)
    repo_root = Path(__file__).parent.parent.resolve()

    # Flatten task.input to a string regardless of type
    input_text = task.input if isinstance(task.input, str) else json.dumps(task.input, indent=2)

    # Build agent prompt — start with the imperative to avoid conversational responses
    prompt = f"""Implement the following task in repository: {repo_root}

## {task.title}

{task.description}

### Full Specification
{input_text}

### Rules
- Modify or create files directly. Do not wait for confirmation.
- Follow repo conventions: fail-closed, no simulation, Python 3.10+, Pydantic v2.
- Return a brief summary of what was done when finished.
"""

    # Write prompt to temp file — Claude uses @file; Codex uses stdin
    temp_prompt_file = Path(tempfile.gettempdir()) / f"hep_task_{task.id}_{int(time.time())}.md"
    prompt_bytes = prompt.encode("utf-8")
    try:
        temp_prompt_file.write_text(prompt, encoding="utf-8")

        # Build CLI command — wrap .cmd/.bat on Windows (CreateProcess can't run them directly)
        cli_lower = AGENT_CLI.lower()
        if cli_lower.endswith(".cmd") or cli_lower.endswith(".bat"):
            prefix = ["cmd.exe", "/c", AGENT_CLI]
        else:
            prefix = [AGENT_CLI]

        cli_name = os.path.basename(cli_lower)
        if "codex" in cli_name:
            # Pass prompt via stdin ("-") to avoid cmd.exe shell-escaping issues.
            cmd = prefix + ["exec", "--yolo", "-C", str(repo_root), "-"]
            stdin_data = prompt_bytes
        else:
            cmd = prefix + ["--print", "-p", f"@{temp_prompt_file}"]
            stdin_data = None
        logger.debug(f"Launching agent for task {task.id}: {AGENT_CLI} ... <prompt:{len(prompt)}chars>")

        timeout = config.agent_timeout_minutes * 60
        try:
            proc = await asyncio.wait_for(
                asyncio.create_subprocess_exec(
                    *cmd,
                    stdin=asyncio.subprocess.PIPE if stdin_data else None,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                ),
                timeout=timeout,
            )

            stdout, stderr = await proc.communicate(input=stdin_data)

            if proc.returncode == 0:
                logger.info(f"Agent completed for task {task.id}")
                # Try to parse output as JSON
                try:
                    output = json.loads(stdout.decode("utf-8"))
                    return output
                except json.JSONDecodeError:
                    return {"success": True, "raw_output": stdout.decode("utf-8")}
            else:
                error_msg = stderr.decode("utf-8") if stderr else "Unknown error"
                logger.error(f"Agent failed for task {task.id}: {error_msg}")
                return None

        except asyncio.TimeoutError:
            logger.error(f"Agent timeout for task {task.id} after {timeout}s")
            return None

    except Exception as e:
        logger.error(f"Failed to launch agent for task {task.id}: {e}")
        return None

    finally:
        # Clean up temp file
        try:
            temp_prompt_file.unlink()
        except OSError:
            pass


# =============================================================================
# ORCHESTRATOR STATE
# =============================================================================


@dataclass
class OrchestratorState:
    """Runtime state of the orchestrator."""
    running: bool = False
    claimed_tasks: Set[str] = field(default_factory=set)  # Task IDs currently claimed
    completed_tasks: Set[str] = field(default_factory=set)  # Task IDs completed
    failed_tasks: Set[str] = field(default_factory=set)  # Task IDs failed
    last_poll_time: Optional[float] = None
    last_heartbeat_time: Optional[float] = None
    tasks_in_execution: Dict[str, asyncio.Task] = field(default_factory=dict)  # Task ID -> asyncio task


# =============================================================================
# MAIN ORCHESTRATOR
# =============================================================================


class PoolOrchestrator:
    """Main orchestrator for the A2A pool."""

    def __init__(self, config: OrchestratorConfig, logger: logging.Logger):
        self.config = config
        self.logger = logger
        self.pool_client = A2APoolClient(config.a2a_data_dir, logger)
        self.state = OrchestratorState()
        self._shutdown_event = asyncio.Event()

    async def _poll_ready_tasks(self) -> List[PoolTask]:
        """Poll all active sprints for ready tasks."""
        all_ready_tasks = []

        for sprint_id in self.config.sprints:
            try:
                ready_tasks = self.pool_client.list_ready_tasks(sprint_id)
                self.logger.debug(
                    f"Found {len(ready_tasks)} ready tasks in sprint {sprint_id}"
                )
                all_ready_tasks.extend(ready_tasks)
            except Exception as e:
                self.logger.error(f"Error polling sprint {sprint_id}: {e}")

        return all_ready_tasks

    async def _claim_and_dispatch_task(self, task: PoolTask) -> bool:
        """
        Attempt to claim a task and dispatch it to an agent.

        Returns True if dispatch succeeded, False otherwise.
        """
        # Claim task
        claimed = self.pool_client.claim_task(task, "pool-orchestrator")
        if not claimed:
            self.logger.debug(f"Failed to claim task {task.id} (already claimed)")
            return False

        self.logger.info(f"Claimed task {task.id}")
        self.state.claimed_tasks.add(task.id)

        # Update task status to working
        self.pool_client.update_task_status(task, TaskStatus.WORKING)

        # Launch agent in background
        try:
            agent_task = asyncio.create_task(
                self._execute_task_with_monitoring(task)
            )
            self.state.tasks_in_execution[task.id] = agent_task
            self.logger.info(f"Dispatched task {task.id} to agent")
            return True

        except Exception as e:
            self.logger.error(f"Failed to dispatch task {task.id}: {e}")
            self.pool_client.update_task_status(
                task, TaskStatus.FAILED, error=str(e)
            )
            self.state.failed_tasks.add(task.id)
            return False

    async def _execute_task_with_monitoring(self, task: PoolTask) -> None:
        """Execute task and monitor for completion."""
        try:
            # Launch agent
            output = await launch_agent_for_task(task, self.config, self.logger)

            if output:
                # Task succeeded
                self.pool_client.update_task_status(
                    task, TaskStatus.COMPLETED, output=output
                )
                self.logger.info(f"Task {task.id} completed successfully")
                self.state.completed_tasks.add(task.id)
            else:
                # Task failed
                self.pool_client.update_task_status(
                    task,
                    TaskStatus.FAILED,
                    error="Agent execution failed",
                )
                self.logger.error(f"Task {task.id} failed")
                self.state.failed_tasks.add(task.id)

        except Exception as e:
            self.logger.error(f"Exception during task execution for {task.id}: {e}")
            self.pool_client.update_task_status(
                task, TaskStatus.FAILED, error=str(e)
            )
            self.state.failed_tasks.add(task.id)

        finally:
            # Clean up from execution dict
            self.state.tasks_in_execution.pop(task.id, None)

    async def _send_heartbeats(self) -> None:
        """Send heartbeats for all claimed tasks."""
        for task_id in list(self.state.claimed_tasks):
            try:
                task_dict = self.pool_client.load_task(task_id)
                if task_dict:
                    task = PoolTask.from_dict(task_dict, "")
                    if self.pool_client.send_heartbeat(task):
                        self.logger.debug(f"Heartbeat sent for task {task_id}")
                    else:
                        self.logger.warning(f"Failed to send heartbeat for {task_id}")
            except Exception as e:
                self.logger.error(f"Error sending heartbeat for {task_id}: {e}")

    async def _cleanup_completed_tasks(self) -> None:
        """Remove completed tasks from claimed set."""
        # Check for tasks that finished execution
        finished_task_ids = []
        for task_id, task in list(self.state.tasks_in_execution.items()):
            if task.done():
                finished_task_ids.append(task_id)
                self.state.claimed_tasks.discard(task_id)

    async def _monitor_loop(self) -> None:
        """Main monitoring loop."""
        self.logger.info("Orchestrator starting main loop")
        self.state.running = True

        try:
            while not self._shutdown_event.is_set():
                # Poll for ready tasks
                if (
                    self.state.last_poll_time is None
                    or time.time() - self.state.last_poll_time
                    >= self.config.poll_interval_seconds
                ):
                    try:
                        ready_tasks = await self._poll_ready_tasks()
                        self.logger.debug(f"Poll: {len(ready_tasks)} ready tasks")

                        # Claim and dispatch available tasks (up to max concurrent)
                        available_slots = (
                            self.config.max_concurrent_tasks
                            - len(self.state.claimed_tasks)
                        )

                        for task in ready_tasks[:available_slots]:
                            await self._claim_and_dispatch_task(task)

                        self.state.last_poll_time = time.time()

                    except Exception as e:
                        self.logger.error(f"Error in poll loop: {e}")

                # Send heartbeats
                if (
                    self.state.last_heartbeat_time is None
                    or time.time() - self.state.last_heartbeat_time
                    >= self.config.heartbeat_interval_seconds
                ):
                    try:
                        await self._send_heartbeats()
                        self.state.last_heartbeat_time = time.time()
                    except Exception as e:
                        self.logger.error(f"Error in heartbeat loop: {e}")

                # Cleanup finished tasks
                await self._cleanup_completed_tasks()

                # Sleep briefly to avoid busy-waiting
                await asyncio.sleep(1)

        except asyncio.CancelledError:
            self.logger.info("Monitor loop cancelled")
        except Exception as e:
            self.logger.error(f"Fatal error in monitor loop: {e}", exc_info=True)
        finally:
            self.state.running = False
            self.logger.info("Orchestrator stopped")

    async def start(self) -> None:
        """Start the orchestrator."""
        self.logger.info("Orchestrator starting")
        self.logger.info(f"  Sprints: {self.config.sprints}")
        self.logger.info(f"  Poll interval: {self.config.poll_interval_seconds}s")
        self.logger.info(f"  Max concurrent: {self.config.max_concurrent_tasks}")
        self.logger.info(f"  A2A data dir: {self.config.a2a_data_dir}")

        await self._monitor_loop()

    async def shutdown(self) -> None:
        """Gracefully shutdown the orchestrator."""
        self.logger.info("Orchestrator shutting down...")
        self._shutdown_event.set()

        # Wait for execution tasks to complete (with timeout)
        if self.state.tasks_in_execution:
            self.logger.info(
                f"Waiting for {len(self.state.tasks_in_execution)} tasks to complete..."
            )
            try:
                await asyncio.wait_for(
                    asyncio.gather(
                        *self.state.tasks_in_execution.values(),
                        return_exceptions=True,
                    ),
                    timeout=30,
                )
            except asyncio.TimeoutError:
                self.logger.warning("Timeout waiting for tasks; cancelling...")
                for task in self.state.tasks_in_execution.values():
                    task.cancel()

        self.logger.info("Orchestrator shutdown complete")

    def log_summary(self) -> None:
        """Log final summary."""
        self.logger.info("=== Orchestrator Summary ===")
        self.logger.info(f"  Completed: {len(self.state.completed_tasks)}")
        self.logger.info(f"  Failed: {len(self.state.failed_tasks)}")
        self.logger.info(f"  Claimed: {len(self.state.claimed_tasks)}")
        self.logger.info(f"  In Execution: {len(self.state.tasks_in_execution)}")


# =============================================================================
# SIGNAL HANDLING
# =============================================================================


def setup_signal_handlers(orchestrator: PoolOrchestrator) -> None:
    """Setup graceful shutdown on SIGINT/SIGTERM."""

    def handle_signal(signum, frame):
        logger = orchestrator.logger
        logger.info(f"Received signal {signum}, initiating shutdown...")
        asyncio.create_task(orchestrator.shutdown())

    signal.signal(signal.SIGINT, handle_signal)
    signal.signal(signal.SIGTERM, handle_signal)


# =============================================================================
# MAIN ENTRY POINT
# =============================================================================


def main():
    """Main entry point."""
    import argparse

    parser = argparse.ArgumentParser(
        description="A2A Pool Orchestrator Daemon",
    )
    parser.add_argument(
        "--config",
        default="sprints_config.json",
        help="Path to config file (default: sprints_config.json)",
    )
    parser.add_argument(
        "--sprints",
        nargs="+",
        help="Override sprints to monitor (space-separated sprint IDs)",
    )
    parser.add_argument(
        "--log-file",
        help="Override log file path",
    )

    args = parser.parse_args()

    # Load config
    try:
        config = load_config(args.config)
    except FileNotFoundError:
        print(f"Error: Config file not found: {args.config}")
        sys.exit(1)

    # Override with CLI args
    if args.sprints:
        config.sprints = args.sprints
    if args.log_file:
        config.log_file = args.log_file

    # Validate config
    if not config.sprints:
        print("Error: No sprints specified. Use --config or --sprints")
        sys.exit(1)

    # Setup logging
    logger = setup_logging(config.log_file)
    logger.info("Pool Orchestrator starting")

    # Create and run orchestrator
    orchestrator = PoolOrchestrator(config, logger)
    setup_signal_handlers(orchestrator)

    try:
        asyncio.run(orchestrator.start())
    except KeyboardInterrupt:
        logger.info("Interrupted by user")
    except Exception as e:
        logger.error(f"Fatal error: {e}", exc_info=True)
        sys.exit(1)
    finally:
        orchestrator.log_summary()
        logger.info("Goodbye!")


if __name__ == "__main__":
    main()
