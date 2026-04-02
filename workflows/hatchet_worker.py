#!/usr/bin/env python3
"""
Hatchet Worker - AlgoTrendy v6

Registers task-based workflows and starts the worker to process jobs from Hatchet Cloud.
Executes already-dispatched jobs and syncs results, while poolbridge owns ready-task
discovery and Hatchet run creation.

Usage:
    set HATCHET_CLIENT_TOKEN=...
    python workflows/hatchet_worker.py

Architecture:
    poolbridge claims/dispatches ready tasks -> Hatchet Cloud queues execute_pool_task
    -> Worker picks them up -> Executes via Claude/Codex CLI -> Results saved back
    to Supabase/A2A pool
"""

import asyncio
import json
import logging
import os
import shutil
import signal
import subprocess
import sys
import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

def _load_env_file_into_process(path: Path) -> None:
    if not path.exists():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        if key:
            os.environ[key] = value.strip()


def _hydrate_hatchet_env() -> None:
    candidates: List[Path] = []
    configured = os.environ.get("HATCHET_ENV_FILE", "").strip()
    if configured:
        candidates.append(Path(configured).expanduser())
    repo_env = Path(__file__).resolve().parents[1] / ".env.hatchet"
    cwd_env = Path.cwd() / ".env.hatchet"
    for candidate in (repo_env, cwd_env):
        if candidate not in candidates:
            candidates.append(candidate)
    for candidate in candidates:
        if candidate.exists():
            _load_env_file_into_process(candidate)
            break


_hydrate_hatchet_env()

# Windows compatibility patches
if sys.platform == "win32":
    # SIGQUIT doesn't exist on Windows
    if not hasattr(signal, "SIGQUIT"):
        signal.SIGQUIT = signal.SIGBREAK

    # Patch asyncio event loop to silently ignore add_signal_handler on Windows
    # (Hatchet SDK calls this in action_listener_process.py but it's not supported
    # on Windows ProactorEventLoop - causes NotImplementedError crash)
    import asyncio

    _original_proactor_init = asyncio.ProactorEventLoop.__init__

    def _patched_proactor_init(self, *args, **kwargs):
        _original_proactor_init(self, *args, **kwargs)
        if not hasattr(self, '_patched_signal_handler'):
            self._patched_signal_handler = True
            self.add_signal_handler = lambda *a, **kw: None
            self.remove_signal_handler = lambda *a, **kw: False

    asyncio.ProactorEventLoop.__init__ = _patched_proactor_init

    # Also force UTF-8 for all output (Hatchet SDK uses emojis in logger)
    os.environ["PYTHONUTF8"] = "1"

from hatchet_sdk import Hatchet, Context

# Add repo root and workflows dir to path.
# Importing via `workflows.*` triggers workflows/__init__.py, which pulls in
# Temporal-only modules that are not required for the Hatchet worker runtime.
sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parent.parent))
from hatchet_repo_ops import (
    cleanup_task_workspace,
    finalize_task_workspace,
    prepare_task_workspace,
)

# A2A pool poller workflow (Cloud-registered, scheduled every 30 seconds)
# TODO: Fix on_crons parameter and duplicate hatchet instance issue
# from workflows.hatchet_a2a_poller import A2APollerWorkflow

# Force UTF-8 logging on Windows (Hatchet SDK uses emojis internally)
if sys.platform == "win32":
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")


class _SafeLogStream:
    """Best-effort Unicode-safe stream wrapper for Windows logging."""

    def __init__(self, stream: Any) -> None:
        self._stream = stream

    @property
    def encoding(self) -> str:
        return getattr(self._stream, "encoding", "utf-8") or "utf-8"

    def write(self, data: str) -> int:
        try:
            return self._stream.write(data)
        except UnicodeEncodeError:
            fallback = data.encode(self.encoding, errors="replace").decode(
                self.encoding, errors="replace"
            )
            return self._stream.write(fallback)

    def flush(self) -> None:
        self._stream.flush()

    def isatty(self) -> bool:
        return bool(getattr(self._stream, "isatty", lambda: False)())

    def fileno(self) -> int:
        return self._stream.fileno()


def _build_log_handler() -> logging.Handler:
    handler = logging.StreamHandler(_SafeLogStream(sys.stdout))
    handler.setFormatter(
        logging.Formatter("[%(asctime)s] %(name)s - %(levelname)s - %(message)s")
    )
    return handler


def _configure_logging() -> logging.Logger:
    root_logger = logging.getLogger()
    root_logger.handlers.clear()
    root_logger.setLevel(logging.INFO)
    root_logger.addHandler(_build_log_handler())

    hatchet_logger = logging.getLogger("hatchet")
    hatchet_logger.handlers.clear()
    hatchet_logger.setLevel(logging.INFO)
    hatchet_logger.addHandler(_build_log_handler())
    hatchet_logger.propagate = False

    worker_logger = logging.getLogger("hatchet.worker")
    worker_logger.handlers.clear()
    worker_logger.setLevel(logging.INFO)
    worker_logger.addHandler(_build_log_handler())
    worker_logger.propagate = False
    return worker_logger


logger = _configure_logging()


def _hydrate_claude_credentials_from_file() -> None:
    """Prefer a local Claude credentials file over stale inline env JSON."""
    candidate_paths = []
    if configured := os.getenv("CLAUDE_CREDENTIALS_FILE", "").strip():
        candidate_paths.append(Path(configured).expanduser())
    candidate_paths.append(Path.home() / ".claude" / ".credentials.json")

    for path in candidate_paths:
        if not path.exists():
            continue

        try:
            contents = path.read_text(encoding="utf-8").strip()
        except OSError as exc:
            logger.warning(f"Failed to read Claude credentials file {path}: {exc}")
            continue

        if not contents:
            logger.warning(f"Claude credentials file is empty: {path}")
            continue

        os.environ["CLAUDE_CREDENTIALS"] = contents
        logger.info(f"Loaded Claude credentials from {path}")
        return


_hydrate_claude_credentials_from_file()

# ═══════════════════════════════════════════════════════════════════
# CONFIGURATION
# ═══════════════════════════════════════════════════════════════════

def _resolve_a2a_pool_task_dirs() -> List[Path]:
    """Resolve all plausible A2A task directories for local and VPS workers."""
    dirs: List[Path] = []

    if a2a_data_dir := os.getenv("A2A_DATA_DIR", "").strip():
        dirs.append(Path(a2a_data_dir).expanduser() / "pool-tasks")

    a2a_base_env = os.getenv("A2A_BASE", "").strip()
    project_id = os.getenv("A2A_PROJECT_ID", "algotrendy-v6").strip()
    if a2a_base_env:
        a2a_base_path = Path(a2a_base_env).expanduser()
        if project_id in {"", "."}:
            dirs.append(a2a_base_path / "pool-tasks")
        else:
            dirs.append(a2a_base_path / "data" / project_id / "pool-tasks")
        dirs.append(a2a_base_path / "a2a-data" / "pool-tasks")

    default_base = Path.home() / ".claude" / "mcp-servers" / "admem-a2a"
    dirs.extend(
        [
            default_base / "data" / "algotrendy-v6" / "pool-tasks",
            default_base / "a2a-data" / "pool-tasks",
            Path("/opt/algotrendy/a2a-data/pool-tasks"),
        ]
    )

    seen: set[str] = set()
    resolved: List[Path] = []
    for path in dirs:
        key = str(path)
        if key not in seen:
            seen.add(key)
            resolved.append(path)
    return resolved


A2A_POOL_TASKS_DIRS = _resolve_a2a_pool_task_dirs()
AGENT_PROFILES_DIR = Path.home() / ".claude" / "agents" / "kfc"
AGENT_EXECUTION_TIMEOUT = int(os.getenv("AGENT_TIMEOUT", "1800"))  # 30 min default
DEFAULT_MODEL = os.getenv("CLAUDE_DEFAULT_MODEL", "claude-haiku-4-5-20251001")
DEFAULT_PROVIDER = os.getenv("DEFAULT_PROVIDER", "claude")  # "claude" or "openai"
DEFAULT_OPENAI_MODEL = os.getenv("OPENAI_DEFAULT_MODEL", "gpt-5.4")
WORKER_NAME = os.getenv("HATCHET_WORKER_NAME", "algotrendy-worker")
WORKER_SLOTS = int(os.getenv("HATCHET_WORKER_SLOTS", "50"))
POOLBRIDGE_DISPATCH_OWNER = "poolbridge_a_to_h"

# ═══════════════════════════════════════════════════════════════════
# SUPABASE INTEGRATION
# ═══════════════════════════════════════════════════════════════════

def get_supabase_client():
    """Get Supabase client for coordination job management."""
    try:
        from supabase import create_client
        env_file = Path.cwd() / ".env.supabase"
        if not env_file.exists():
            return None

        env = {}
        with open(env_file) as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith("#"):
                    key, val = line.split("=", 1)
                    env[key.strip()] = val.strip()

        url = env.get("SUPABASE_URL")
        key = env.get("SUPABASE_SERVICE_ROLE_KEY")
        if not url or not key:
            logger.warning("Supabase credentials not found in .env.supabase")
            return None

        return create_client(url, key)
    except Exception as e:
        logger.warning(f"Failed to initialize Supabase client: {e}")
        return None

_supabase_client = get_supabase_client()

def get_coordination_job(job_id: str) -> Optional[Dict[str, Any]]:
    """Get a coordination job from Supabase."""
    if not _supabase_client:
        return None
    try:
        response = _supabase_client.table("coordination_jobs").select("*").eq("job_id", job_id).execute()
        if response.data:
            return response.data[0]
        return None
    except Exception as e:
        logger.error(f"Error getting coordination_job {job_id}: {e}")
        return None

def update_coordination_job(job_id: str, updates: Dict[str, Any]) -> bool:
    """Update a coordination job in Supabase."""
    if not _supabase_client:
        return False
    try:
        updates["updated_at"] = datetime.now(timezone.utc).isoformat()
        _supabase_client.table("coordination_jobs").update(updates).eq("job_id", job_id).execute()
        logger.info(f"Updated coordination_job {job_id}: {list(updates.keys())}")
        return True
    except Exception as e:
        logger.error(f"Error updating coordination_job {job_id}: {e}")
        return False

def create_coordination_sprint(title: str, description: str, status: str = "draft") -> Optional[str]:
    """Create a coordination sprint in Supabase. Returns sprint_id."""
    if not _supabase_client:
        return None
    try:
        import uuid
        sprint_id = f"sprint-{uuid.uuid4().hex[:8]}"
        now = datetime.now(timezone.utc).isoformat()
        sprint_data = {
            "sprint_id": sprint_id,
            "title": title,
            "description": description,
            "status": status,
            "source": "collect-workflow",
            "metadata": {"createdBy": "hatchet-worker"},
            "created_at": now,
            "updated_at": now,
        }
        _supabase_client.table("coordination_sprints").insert(sprint_data).execute()
        logger.info(f"Created coordination_sprint {sprint_id}")
        return sprint_id
    except Exception as e:
        logger.error(f"Error creating coordination_sprint: {e}")
        return None

def create_coordination_job(job_id: str, sprint_id: Optional[str], title: str, description: str,
                           priority: str = "B", status: str = "draft", complexity: str = "medium") -> bool:
    """Create a coordination job in Supabase."""
    if not _supabase_client:
        return False
    try:
        now = datetime.now(timezone.utc).isoformat()
        job_data = {
            "job_id": job_id,
            "sprint_id": sprint_id,
            "title": title,
            "description": description,
            "priority": priority,
            "status": status,
            "required_skills": [],
            "estimated_complexity": complexity,
            "metadata": {"source": "collect-workflow"},
            "created_at": now,
            "updated_at": now,
        }
        _supabase_client.table("coordination_jobs").insert(job_data).execute()
        logger.info(f"Created coordination_job {job_id}")
        return True
    except Exception as e:
        logger.error(f"Error creating coordination_job {job_id}: {e}")
        return False

# ═══════════════════════════════════════════════════════════════════
# AGENT PROFILE REGISTRY
# ═══════════════════════════════════════════════════════════════════

# Maps agent type names to their Claude Code subagent_type identifiers.
# These match the subagent_type values used in Claude Code's Agent tool.
AGENT_PROFILES: Dict[str, Dict[str, Any]] = {
    # --- KFC Spec Pipeline ---
    "spec-impl": {
        "subagent_type": "spec-impl",
        "description": "Coding implementation expert",
        "model": "sonnet",
        "timeout": 1800,
    },
    "spec-test": {
        "subagent_type": "spec-test",
        "description": "Test writer and runner",
        "model": "sonnet",
        "timeout": 1200,
    },
    "spec-design": {
        "subagent_type": "spec-design",
        "description": "Technical design from requirements",
        "model": "sonnet",
        "timeout": 1200,
    },
    "spec-requirements": {
        "subagent_type": "spec-requirements",
        "description": "Requirements gathering and refinement",
        "model": "sonnet",
        "timeout": 900,
    },
    "spec-tasks": {
        "subagent_type": "spec-tasks",
        "description": "Break design into implementation tasks",
        "model": "sonnet",
        "timeout": 900,
    },
    "spec-judge": {
        "subagent_type": "spec-judge",
        "description": "Quality evaluation of deliverables",
        "model": "sonnet",
        "timeout": 600,
    },
    "spec-dispatch": {
        "subagent_type": "spec-dispatch",
        "description": "Convert tasks into sprint pool jobs",
        "model": "haiku",
        "provider": "openai",
        "timeout": 300,
    },
    "research-worker": {
        "subagent_type": "ml-research-engineer",
        "description": "Research pipeline and architecture investigations",
        "model": "sonnet",
        "provider": "openai",
        "timeout": 1800,
    },
    "spec-qa-reviewer": {
        "subagent_type": "spec-qa-reviewer",
        "description": "QA review against design and coverage",
        "model": "sonnet",
        "provider": "openai",
        "timeout": 900,
    },
    "spec-security-reviewer": {
        "subagent_type": "spec-security-reviewer",
        "description": "Security review and hardening",
        "model": "sonnet",
        "provider": "openai",
        "timeout": 900,
    },

    # --- Operational Agents ---
    "ops-health-check": {
        "subagent_type": "ops-health-check",
        "description": "Strategy health check fixer (5-gate)",
        "model": "sonnet",
        "provider": "openai",
        "timeout": 1200,
    },
    "ops-commit-design": {
        "subagent_type": "ops-commit-design",
        "description": "Logical commit grouping and execution",
        "model": "haiku",
        "provider": "openai",
        "timeout": 600,
    },
    "ops-deploy-gap-analysis": {
        "subagent_type": "ops-deploy-gap-analysis",
        "description": "Local vs VPS deployment gap analysis",
        "model": "sonnet",
        "provider": "openai",
        "timeout": 900,
    },
    "ops-codestack-optimizer": {
        "subagent_type": "ops-codestack-optimizer",
        "description": "Codebase modernization ROI scoring",
        "model": "sonnet",
        "provider": "openai",
        "timeout": 1200,
    },
    "ops-protection-enforcement": {
        "subagent_type": "ops-protection-enforcement",
        "description": "Protective exit enforcement verification",
        "model": "sonnet",
        "timeout": 900,
    },
    "ops-edge-tester": {
        "subagent_type": "ops-edge-tester",
        "description": "Progressive edge case testing",
        "model": "sonnet",
        "timeout": 1200,
    },
    "ops-easylanguage-specialist": {
        "subagent_type": "ops-easylanguage-specialist",
        "description": "EasyLanguage coding and translation",
        "model": "sonnet",
        "timeout": 1200,
    },
    "ops-stretch-reviewer": {
        "subagent_type": "ops-stretch-reviewer",
        "description": "Trading stretch P&L and risk review",
        "model": "sonnet",
        "timeout": 900,
    },
    "ops-exit-order-architect": {
        "subagent_type": "ops-exit-order-architect",
        "description": "Exit order and OCO bracket design",
        "model": "sonnet",
        "timeout": 900,
    },
    "ops-grafana-specialist": {
        "subagent_type": "ops-grafana-specialist",
        "description": "Grafana dashboard and observability",
        "model": "sonnet",
        "timeout": 1200,
    },
    "ops-posthog-specialist": {
        "subagent_type": "ops-posthog-specialist",
        "description": "PostHog analytics and feature flags",
        "model": "sonnet",
        "timeout": 900,
    },
    "ops-tradestation-debugger": {
        "subagent_type": "ops-tradestation-debugger",
        "description": "TradeStation broker connection debugging",
        "model": "sonnet",
        "timeout": 1200,
    },

    # --- CI/CD Suite ---
    "ops-cicd-architect": {
        "subagent_type": "ops-cicd-architect",
        "description": "Pipeline architecture and design",
        "model": "sonnet",
        "timeout": 1200,
    },
    "ops-cicd-optimizer": {
        "subagent_type": "ops-cicd-optimizer",
        "description": "Build time reduction and caching",
        "model": "sonnet",
        "provider": "openai",
        "timeout": 900,
    },
    "ops-cicd-security": {
        "subagent_type": "ops-cicd-security",
        "description": "Secret management and SAST/DAST",
        "model": "sonnet",
        "provider": "openai",
        "timeout": 900,
    },
    "ops-cicd-monitor": {
        "subagent_type": "ops-cicd-monitor",
        "description": "Pipeline health and flaky test detection",
        "model": "sonnet",
        "provider": "openai",
        "timeout": 900,
    },

    # --- Stack Optimizer Agents ---
    "ops-database-optimizer": {
        "subagent_type": "ops-database-optimizer",
        "description": "Database query and connection optimization",
        "model": "sonnet",
        "provider": "openai",
        "timeout": 1200,
    },
    "ops-web-framework-optimizer": {
        "subagent_type": "ops-web-framework-optimizer",
        "description": "Flask/FastAPI endpoint and middleware audit",
        "model": "sonnet",
        "provider": "openai",
        "timeout": 1200,
    },
    "ops-data-ml-optimizer": {
        "subagent_type": "ops-data-ml-optimizer",
        "description": "Pandas/numpy/sklearn pipeline optimization",
        "model": "sonnet",
        "provider": "openai",
        "timeout": 1200,
    },
    "ops-validation-optimizer": {
        "subagent_type": "ops-validation-optimizer",
        "description": "Pydantic v2 validation and type safety",
        "model": "sonnet",
        "provider": "openai",
        "timeout": 900,
    },
    "ops-async-jobs-optimizer": {
        "subagent_type": "ops-async-jobs-optimizer",
        "description": "Async patterns and job queue optimization",
        "model": "sonnet",
        "provider": "openai",
        "timeout": 1200,
    },
    "ops-trading-integration": {
        "subagent_type": "ops-trading-integration",
        "description": "Broker API and order execution patterns",
        "model": "sonnet",
        "timeout": 1200,
    },
    "ops-websocket-architect": {
        "subagent_type": "ops-websocket-architect",
        "description": "WebSocket and Centrifugo integration",
        "model": "sonnet",
        "timeout": 1200,
    },

    # --- MEM / ML Agents ---
    "mem-feature-calculator": {
        "subagent_type": "mem-feature-calculator",
        "description": "MEM feature extraction (ATR, vol regime)",
        "model": "sonnet",
        "timeout": 1800,
    },
    "mem-confidence-trainer": {
        "subagent_type": "mem-confidence-trainer",
        "description": "MEM confidence model training",
        "model": "sonnet",
        "timeout": 1800,
    },
    "mem-indicator-calculator": {
        "subagent_type": "mem-indicator-calculator",
        "description": "40+ technical indicators from OHLCV",
        "model": "sonnet",
        "timeout": 1800,
    },
    "mem-training-reporter": {
        "subagent_type": "mem-training-reporter",
        "description": "Post-training report generation",
        "model": "haiku",
        "provider": "openai",
        "timeout": 600,
    },
    "ml-research-engineer": {
        "subagent_type": "ml-research-engineer",
        "description": "ML research and dataset engineering",
        "model": "sonnet",
        "timeout": 1800,
    },

    # --- Utility Agents ---
    "util-cli-design": {
        "subagent_type": "util-cli-design",
        "description": "CLI/TUI interface design",
        "model": "sonnet",
        "timeout": 900,
    },
    "util-ui-researcher": {
        "subagent_type": "util-ui-researcher",
        "description": "Trading platform UI/UX research",
        "model": "sonnet",
        "timeout": 900,
    },
    "util-qt6-specialist": {
        "subagent_type": "util-qt6-specialist",
        "description": "Qt6 desktop UI architecture",
        "model": "sonnet",
        "timeout": 1200,
    },
    "util-qt6-charting-specialist": {
        "subagent_type": "util-qt6-charting-specialist",
        "description": "High-performance financial charting",
        "model": "sonnet",
        "timeout": 1200,
    },
    "util-rest-websocket-specialist": {
        "subagent_type": "util-rest-websocket-specialist",
        "description": "REST API and WebSocket integration",
        "model": "sonnet",
        "timeout": 1200,
    },
    "sdk-architect": {
        "subagent_type": "sdk-architect",
        "description": "SDK design and API surface architecture",
        "model": "sonnet",
        "timeout": 1200,
    },
    "util-mcp-server-architect": {
        "subagent_type": "util-mcp-server-architect",
        "description": "MCP server design and implementation",
        "model": "sonnet",
        "timeout": 1200,
    },
    "template-specialist": {
        "subagent_type": "template-specialist",
        "description": "Template factory for agent reporting",
        "model": "haiku",
        "provider": "openai",
        "timeout": 600,
    },

    # --- The Trio ---
    "util-visionary-synthesizer": {
        "subagent_type": "util-visionary-synthesizer",
        "description": "Creative pattern synthesis and lateral thinking",
        "model": "sonnet",
        "timeout": 900,
    },
    "util-market-investigator": {
        "subagent_type": "util-market-investigator",
        "description": "Market gap analysis with MGAP scoring",
        "model": "sonnet",
        "timeout": 1200,
    },
    "util-monetizer": {
        "subagent_type": "util-monetizer",
        "description": "Financial appraisal and Go/No-Go",
        "model": "sonnet",
        "timeout": 900,
    },
    "util-deep-discovery-researcher": {
        "subagent_type": "util-deep-discovery-researcher",
        "description": "Anti-SEO niche tool discovery",
        "model": "sonnet",
        "timeout": 1200,
    },

    # --- Architecture Agents ---
    "admem-architect": {
        "subagent_type": "admem-architect",
        "description": "Memory-aware architecture design",
        "model": "sonnet",
        "timeout": 1200,
    },

    # --- Broker Stress Testing ---
    "ops-tradestation-app-builder": {
        "subagent_type": "ops-tradestation-app-builder",
        "description": "TradeStation integration builder",
        "model": "sonnet",
        "timeout": 1800,
    },
    "ops-tradestation-stress-edge-tester": {
        "subagent_type": "ops-tradestation-stress-edge-tester",
        "description": "Broker stress and edge-case testing",
        "model": "sonnet",
        "timeout": 1800,
    },
}


def resolve_agent(task: Dict[str, Any]) -> Dict[str, Any]:
    """Resolve which agent profile to use for a task.

    Priority:
    1. task.recommended_agent (from sprint manifest)
    2. task.agent_type (explicit assignment)
    3. Default to spec-impl (general implementation)
    """
    metadata = task.get("metadata")
    metadata = metadata if isinstance(metadata, dict) else {}
    workflow_name = str(metadata.get("workflowName") or "").strip()
    job_type = str(metadata.get("jobType") or "").strip()

    agent_name = (
        task.get("recommended_agent")
        or task.get("agent_type")
        or task.get("recommendedAgent")
        or (
            "research-worker"
            if workflow_name == "research_pipeline" or job_type == "research"
            else "spec-impl"
        )
    )

    profile = AGENT_PROFILES.get(agent_name)
    if not profile:
        logger.warning(f"Unknown agent '{agent_name}', falling back to spec-impl")
        profile = AGENT_PROFILES["spec-impl"]
        agent_name = "spec-impl"

    return {**profile, "agent_name": agent_name}


# ═══════════════════════════════════════════════════════════════════
# A2A POOL INTEGRATION
# ═══════════════════════════════════════════════════════════════════


def _find_task_file(task_id: str) -> Optional[Path]:
    """Find a task JSON file across all known A2A directories."""
    for tasks_dir in A2A_POOL_TASKS_DIRS:
        task_file = tasks_dir / f"{task_id}.json"
        if task_file.exists():
            return task_file
    return None


def load_a2a_task(task_id: str) -> Optional[Dict[str, Any]]:
    """Load task from A2A pool JSON file."""
    task_file = _find_task_file(task_id)
    if not task_file:
        logger.error(f"Task not found: {task_id}")
        return None
    try:
        return json.loads(task_file.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, IOError) as e:
        logger.error(f"Failed to load task {task_id}: {e}")
        return None


def update_a2a_task(task_id: str, updates: Dict[str, Any]) -> bool:
    """Update task fields in A2A pool."""
    task_file = _find_task_file(task_id)
    if not task_file:
        logger.warning(f"Task file not found for update: {task_id} (expected on remote worker)")
        return False
    try:
        task = json.loads(task_file.read_text(encoding="utf-8"))
        task.update(updates)
        task_file.write_text(json.dumps(task, indent=2), encoding="utf-8")
        return True
    except (json.JSONDecodeError, IOError) as e:
        logger.error(f"Failed to update task {task_id}: {e}")
        return False


def _merge_task_payload(
    base_task: Optional[Dict[str, Any]],
    overlay_task: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    """Merge richer task payload fields without dropping existing structure."""
    merged: Dict[str, Any] = dict(base_task or {})
    overlay = overlay_task or {}

    for key, value in overlay.items():
        if value in (None, "", [], {}):
            continue
        if key == "metadata" and isinstance(value, dict):
            existing_meta = merged.get("metadata")
            merged["metadata"] = {
                **(existing_meta if isinstance(existing_meta, dict) else {}),
                **value,
            }
            continue
        merged[key] = value

    return merged


def _retired_poller_response(task_name: str) -> Dict[str, Any]:
    """Return a fail-closed compatibility response for retired poller tasks."""
    message = (
        f"{task_name} is retired: poolbridge owns ready-task polling and Hatchet "
        f"dispatch via {POOLBRIDGE_DISPATCH_OWNER}. execute_pool_task remains active "
        "for already-dispatched runs."
    )
    logger.warning(message)
    return {
        "status": "retired",
        "dispatched": 0,
        "message": message,
        "dispatch_owner": POOLBRIDGE_DISPATCH_OWNER,
    }


# ═══════════════════════════════════════════════════════════════════
# AGENT EXECUTION
# ═══════════════════════════════════════════════════════════════════


async def invoke_agent_cli(
    prompt: str,
    timeout: int = AGENT_EXECUTION_TIMEOUT,
    cwd: str | None = None,
    model: str | None = None,
    provider: str | None = None,
) -> tuple:
    """Invoke an AI coding CLI (Claude or Codex) with prompt. Returns (success, output).

    Args:
        prompt: The full prompt text to send to the CLI.
        timeout: Max seconds to wait for completion.
        cwd: Working directory for the subprocess (e.g., a cloned repo).
        model: Model ID to use (provider-specific).
        provider: "claude" or "openai". Defaults to DEFAULT_PROVIDER env var.
    """
    provider = provider or DEFAULT_PROVIDER
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".txt", delete=False, encoding="utf-8"
        ) as f:
            f.write(prompt)
            prompt_file = f.name

        try:
            if provider == "openai":
                model = model or DEFAULT_OPENAI_MODEL
                # codex exec --yolo: non-interactive autonomous execution
                # Prompt is read from stdin via '-' arg, piped from prompt_file
                cmd = ["codex", "exec", "--yolo", "--model", model, "-"]
                log_cmd = f"codex exec --yolo --model {model} (cwd={cwd or 'default'})"
            else:
                model = model or DEFAULT_MODEL
                cmd = ["claude", "--dangerously-skip-permissions", "--model", model, "-p", f"@{prompt_file}"]
                log_cmd = f"claude --dangerously-skip-permissions --model {model} -p @<prompt> (cwd={cwd or 'default'})"

            logger.info(f"Executing [{provider}]: {log_cmd}")

            # Codex reads prompt from stdin; Claude reads from @file
            stdin_pipe = asyncio.subprocess.PIPE if provider == "openai" else None
            process = await asyncio.create_subprocess_exec(
                *cmd,
                stdin=stdin_pipe,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                cwd=cwd,
            )

            stdin_data = prompt.encode("utf-8") if provider == "openai" else None
            stdout, stderr = await asyncio.wait_for(
                process.communicate(input=stdin_data), timeout=timeout
            )

            output = stdout.decode(errors="replace") if stdout else ""
            error = stderr.decode(errors="replace") if stderr else ""

            if process.returncode == 0:
                return True, output
            else:
                return False, error or output or "Unknown error"

        finally:
            Path(prompt_file).unlink(missing_ok=True)

    except asyncio.TimeoutError:
        try:
            process.terminate()  # type: ignore[name-defined]
            await process.wait()  # type: ignore[name-defined]
        except Exception:
            try:
                process.kill()  # type: ignore[name-defined]
                await process.wait()  # type: ignore[name-defined]
            except Exception:
                pass
        return False, f"Timeout after {timeout}s ({provider})"
    except FileNotFoundError:
        return False, f"{provider} CLI not found in PATH ('claude' or 'codex')"
    except Exception as e:
        return False, str(e)


# Backwards-compatible alias
invoke_claude_cli = invoke_agent_cli


def build_agent_prompt(task: Dict[str, Any], agent_profile: Dict[str, Any]) -> str:
    """Build the prompt to send to the agent CLI.

    Handles two A2A task schemas:
    - Pool tasks: have title, description, fileScope
    - Inline tasks: may use 'input' (long markdown) instead of description
    """
    task_id = task.get("id", "unknown")
    title = task.get("title") or task.get("description", "Untitled")
    description = task.get("description") or task.get("input", "")
    file_scope = task.get("fileScope", [])
    sprint_id = task.get("sprintId", "unknown")

    scope_text = "\n".join(f"  - {f}" for f in file_scope) if file_scope else "  (no restrictions)"

    return f"""## Sprint Pool Task Execution

**Sprint**: {sprint_id}
**Task ID**: {task_id}
**Task Title**: {title}
**Agent**: {agent_profile['agent_name']} - {agent_profile['description']}

### Description
{description}

### File Scope
You may ONLY modify these files:
{scope_text}

### Instructions
1. Read all relevant files in scope
2. Implement the requirements
3. Verify acceptance criteria are met
4. Treat the listed file scope as explicit authorization for this task, even if repository docs mention narrower active subdirectories
5. If a file path is inside the provided file scope, do the work instead of asking for clarification about whether that path is allowed
6. Do not mention CLAUDE.md, active-version boundaries, or policy conflicts in your final response when the requested path is inside file scope
7. Run relevant tests if applicable
8. Modify files in this checkout directly; do not stop at analysis only
9. Do not create commits or PRs yourself; the worker will handle git/PR after your edits
10. Your final output must be a short build summary only; do not ask the user follow-up questions unless the task is impossible
"""


def build_research_prompt(task: Dict[str, Any], agent_profile: Dict[str, Any]) -> str:
    """Build a research-specific execution prompt for publish-targeted jobs."""
    metadata = task.get("metadata")
    metadata = metadata if isinstance(metadata, dict) else {}
    topic = metadata.get("researchTopic") or task.get("title") or "research"
    sources = metadata.get("sources") or []
    expected_outputs = metadata.get("expectedOutputs") or []
    publish_targets = metadata.get("publishTargets") or []
    diagram_required = bool(metadata.get("diagramRequired"))

    sources_text = "\n".join(f"- {source}" for source in sources) or "- none provided"
    outputs_text = (
        "\n".join(f"- {output_name}" for output_name in expected_outputs) or "- none provided"
    )
    targets_text = "\n".join(f"- {target}" for target in publish_targets) or "- none provided"

    return f"""## Research Pipeline Execution

Topic: {topic}
Agent: {agent_profile['agent_name']}

Stages:
- gather_sources
- analyze_findings
- synthesize_recommendations
- publish_outputs

Sources:
{sources_text}

Expected Outputs:
{outputs_text}

Publish Targets:
{targets_text}

Diagram Required: {"yes" if diagram_required else "no"}
"""


# ═══════════════════════════════════════════════════════════════════
# HATCHET TASKS
# ═══════════════════════════════════════════════════════════════════

hatchet = Hatchet()


@hatchet.task(name="hello", execution_timeout=timedelta(seconds=30))
def hello_task(input, ctx: Context) -> dict:
    """Health check task - verifies worker is alive."""
    logger.info("Hello task executed!")
    return {
        "status": "ok",
        "message": "AlgoTrendy worker is alive!",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "profiles_loaded": len(AGENT_PROFILES),
    }


@hatchet.task(name="collect_todos", execution_timeout=timedelta(minutes=15), schedule_timeout=timedelta(hours=2))
def collect_todos_task(input, ctx: Context) -> dict:
    """Delegate to the canonical collect workflow implementation."""
    try:
        from collect_workflow import collect_todos
    except ImportError:
        from workflows.collect_workflow import collect_todos

    return collect_todos(input, ctx)


REPO_URL = os.getenv("REPO_URL", "https://github.com/KenyBoi/AlgoTrendy-v6.git")


# ═══════════════════════════════════════════════════════════════════
# TASK: Execute Pool Task (visible in Hatchet dashboard)
# ═══════════════════════════════════════════════════════════════════
# Note: execute_pool_task is already defined below as @hatchet.task


@hatchet.task(
    name="execute_pool_task",
    execution_timeout=timedelta(seconds=AGENT_EXECUTION_TIMEOUT + 300),
    schedule_timeout=timedelta(hours=4),
)
def execute_pool_task(input, ctx: Context) -> dict:
    """Execute a single pool task via Claude CLI.

    Reads from Supabase coordination_jobs table (primary) or A2A JSON (fallback).
    Updates job status in Supabase: ready → in_progress → completed/failed.

    Input:
        task_id: str - Coordination job ID to execute
        task_data: dict (optional) - Full task payload sent inline from dispatch
    """
    # Hatchet SDK passes input as a Pydantic model, not a raw dict
    input = input.model_dump() if hasattr(input, "model_dump") else dict(input)
    task_id = input.get("task_id")
    if not task_id:
        return {"status": "failed", "error": "task_id required"}

    logger.info(f"[execute_pool_task] Starting: {task_id}")

    # PRIMARY: Try to get task from Supabase
    task = None
    task_source = "unknown"
    inline_task = input.get("task_data") if isinstance(input.get("task_data"), dict) else None
    a2a_task = None
    
    if _supabase_client:
        try:
            supabase_task = get_coordination_job(task_id)
            if supabase_task:
                # Convert Supabase job schema to task schema
                task = {
                    "id": supabase_task.get("job_id"),
                    "title": supabase_task.get("title"),
                    "description": supabase_task.get("description"),
                    "input": supabase_task.get("description"),  # use description as input if no explicit input field
                    "status": supabase_task.get("status"),
                    "priority": supabase_task.get("priority"),
                    "metadata": supabase_task.get("metadata", {}),
                }
                task_source = "supabase"
                logger.info(f"[execute_pool_task] Loaded from Supabase: {task_id}")
        except Exception as e:
            logger.warning(f"Failed to read task from Supabase: {e}")

    try:
        a2a_task = load_a2a_task(task_id)
    except Exception as e:
        logger.warning(f"Failed to read task from A2A pool: {e}")

    if a2a_task:
        task = _merge_task_payload(task, a2a_task)
        if task_source == "unknown":
            task_source = "a2a"
            logger.info(f"[execute_pool_task] Loaded from A2A: {task_id}")

    if inline_task:
        task = _merge_task_payload(task, inline_task)
        logger.info(f"[execute_pool_task] Applied inline task payload: {task_id}")
        if task_source == "unknown":
            task_source = "inline"

    if not task:
        return {"status": "failed", "error": f"Task {task_id} not found (no Supabase, no A2A file, no inline data)"}

    # Resolve agent profile
    agent = resolve_agent(task)
    task_title = task.get("title") or task.get("description", "Untitled")
    resolved_provider = task.get("provider") or agent.get("provider") or DEFAULT_PROVIDER
    logger.info(f"[execute_pool_task] Agent: {agent['agent_name']} [{resolved_provider}] for '{task_title}'")

    # Mark as in_progress in both Supabase and A2A
    started_at = datetime.now(timezone.utc).isoformat()
    
    if _supabase_client and task_source == "supabase":
        update_coordination_job(task_id, {
            "status": "in_progress",
            "metadata": {
                **task.get("metadata", {}),
                "claimedBy": f"hatchet:{WORKER_NAME}",
                "startedAt": started_at,
            }
        })
    
    # Always try A2A fallback update
    update_a2a_task(task_id, {
        "status": "in_progress",
        "claimedBy": f"hatchet:{WORKER_NAME}",
        "startedAt": started_at,
    })

    # Build prompt and execute
    prompt = build_agent_prompt(task, agent)
    timeout = agent.get("timeout", AGENT_EXECUTION_TIMEOUT)
    model = task.get("model") or agent.get("model") or DEFAULT_MODEL
    provider = task.get("provider") or agent.get("provider")
    workspace: Dict[str, Any] | None = None
    repo_dir: Path | None = None

    try:
        repo_source = (
            os.getenv("HATCHET_REPO_SOURCE", "").strip()
            or (str(Path.cwd()) if (Path.cwd() / ".git").exists() else REPO_URL)
        )
        workspace = prepare_task_workspace(repo_source, task_id, task_title)
        repo_dir = workspace["repo_dir"]
        success, output = asyncio.run(
            invoke_agent_cli(
                prompt,
                timeout=timeout,
                cwd=str(repo_dir),
                model=model,
                provider=provider,
            )
        )

        if success:
            pr_metadata = finalize_task_workspace(
                repo_dir,
                branch=workspace["branch"],
                base_branch=workspace["base_branch"],
                base_sha=workspace["base_sha"],
                task_id=task_id,
                task_title=task_title,
                task_output=output,
                push_remote=workspace.get("push_remote"),
                create_pr=True,
            )
        else:
            pr_metadata = None
    except Exception as e:
        success = False
        output = str(e)
        pr_metadata = None
    finally:
        cleanup_task_workspace(repo_dir)

    # Update status in both Supabase and A2A
    completed_at = datetime.now(timezone.utc).isoformat()
    if success:
        metadata_update = {
            **task.get("metadata", {}),
            "completedAt": completed_at,
            "output": output[:5000],
            "source": task_source,
            "branch": pr_metadata["branch"] if pr_metadata else None,
            "baseBranch": pr_metadata["base_branch"] if pr_metadata else None,
            "commitSha": pr_metadata["commit_sha"] if pr_metadata else None,
            "changedFiles": pr_metadata["changed_files"] if pr_metadata else [],
            "prUrl": pr_metadata["pr_url"] if pr_metadata else None,
            "prOpenError": pr_metadata["pr_error"] if pr_metadata else None,
        }
        if _supabase_client and task_source == "supabase":
            update_coordination_job(task_id, {
                "status": "completed",
                "metadata": metadata_update,
            })
        
        # Always try A2A fallback update
        update_a2a_task(task_id, {
            "status": "completed",
            "output": output[:5000],
            "completedAt": completed_at,
            "branch": pr_metadata["branch"] if pr_metadata else None,
            "baseBranch": pr_metadata["base_branch"] if pr_metadata else None,
            "commitSha": pr_metadata["commit_sha"] if pr_metadata else None,
            "changedFiles": pr_metadata["changed_files"] if pr_metadata else [],
            "prUrl": pr_metadata["pr_url"] if pr_metadata else None,
            "prOpenError": pr_metadata["pr_error"] if pr_metadata else None,
        })
        
        logger.info(f"[execute_pool_task] Completed: {task_id} (source={task_source})")
        return {
            "status": "completed",
            "task_id": task_id,
            "task_title": task_title,
            "agent": agent["agent_name"],
            "output": output[:10000],
            "source": task_source,
            "completedAt": completed_at,
            "branch": pr_metadata["branch"] if pr_metadata else None,
            "commit_sha": pr_metadata["commit_sha"] if pr_metadata else None,
            "changed_files": pr_metadata["changed_files"] if pr_metadata else [],
            "pr_url": pr_metadata["pr_url"] if pr_metadata else None,
            "pr_error": pr_metadata["pr_error"] if pr_metadata else None,
        }
    else:
        failure_metadata = {
            **task.get("metadata", {}),
            "completedAt": completed_at,
            "error": output[:2000],
            "source": task_source,
        }
        if _supabase_client and task_source == "supabase":
            update_coordination_job(task_id, {
                "status": "failed",
                "metadata": failure_metadata,
            })
        
        # Always try A2A fallback update
        update_a2a_task(task_id, {
            "status": "failed",
            "error": output[:2000],
            "completedAt": completed_at,
        })
        
        logger.error(f"[execute_pool_task] Failed: {task_id} (source={task_source}) - {output[:200]}")
        return {
            "status": "failed",
            "task_id": task_id,
            "task_title": task_title,
            "agent": agent["agent_name"],
            "error": output[:2000],
            "source": task_source,
            "completedAt": completed_at,
        }


AUDIT_MIN_OUTPUT_LENGTH = int(os.getenv("AUDIT_MIN_OUTPUT_LENGTH", "200"))
AUDIT_GHOST_MARKERS = [
    "Untitled",
    "Task not found",
    "task_id required",
    "no inline data, no local file",
    "Unknown error",
    "claude CLI not found",
]


def _audit_result(result: Dict[str, Any]) -> tuple[bool, str]:
    """Validate a task result is genuine work, not a ghost completion.

    Returns (is_valid, reason). Ghost completions are results that completed
    instantly with no real output - typically caused by missing task data.
    """
    status = result.get("status", "")
    task_id = result.get("task_id", "unknown")
    output = result.get("output", "")
    error = result.get("error", "")
    task_title = result.get("task_title", "")

    # Failed results are valid audit entries (we want to see failures)
    if status == "failed":
        return True, "failed-task"

    # Must be completed
    if status != "completed":
        return False, f"unexpected-status:{status}"

    # Check for ghost markers in output or title
    check_text = f"{output} {task_title} {error}".lower()
    for marker in AUDIT_GHOST_MARKERS:
        if marker.lower() in check_text:
            return False, f"ghost-marker:{marker}"

    # Output too short = likely no real work done
    if len(output.strip()) < AUDIT_MIN_OUTPUT_LENGTH:
        return False, f"output-too-short:{len(output.strip())}chars"

    return True, "valid"


@hatchet.task(name="batch_export_results", execution_timeout=timedelta(minutes=10), schedule_timeout=timedelta(hours=2))
def batch_export_results(input, ctx: Context) -> dict:
    """Collect completed task results, audit them, and export as a single PR.

    Audit gate rejects ghost completions (empty output, missing task data,
    instant finishes with no real work). Only validated results get exported.

    Input:
        results: list[dict] - Task results from execute_pool_task.
        branch_name: str (optional) - Custom branch name.
        skip_audit: bool (optional) - Bypass audit gate (default: false).
    """
    input = input.model_dump() if hasattr(input, "model_dump") else dict(input)
    results = input.get("results", [])
    skip_audit = input.get("skip_audit", False)

    if not results:
        return {"status": "skipped", "reason": "No results to export"}

    # Filter to only completed/failed results
    completed = [r for r in results if r.get("status") in ("completed", "failed")]
    if not completed:
        return {"status": "skipped", "reason": "No completed results to export", "total": len(results)}

    # ── AUDIT GATE ──────────────────────────────────────────────
    if skip_audit:
        validated = completed
        rejected = []
        logger.info(f"[batch_export] Audit SKIPPED - exporting all {len(completed)} results")
    else:
        validated = []
        rejected = []
        for result in completed:
            is_valid, reason = _audit_result(result)
            if is_valid:
                validated.append(result)
            else:
                rejected.append({**result, "_reject_reason": reason})
                logger.warning(
                    f"[batch_export] REJECTED {result.get('task_id', '?')}: {reason}"
                )

        logger.info(
            f"[batch_export] Audit: {len(validated)} valid, {len(rejected)} rejected "
            f"out of {len(completed)} total"
        )

    if not validated:
        return {
            "status": "rejected_all",
            "reason": "All results failed audit - likely ghost completions",
            "total": len(completed),
            "rejected": len(rejected),
            "reject_reasons": [
                {"task_id": r.get("task_id"), "reason": r.get("_reject_reason")}
                for r in rejected[:20]  # cap at 20 to avoid huge payloads
            ],
        }

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    branch = input.get("branch_name") or f"hatchet/batch-{timestamp}"
    repo_dir = f"/tmp/batch-export-{timestamp}"

    try:
        # Clone repo (shallow)
        logger.info(f"[batch_export] Cloning repo to {repo_dir}")
        subprocess.run(
            ["git", "clone", "--depth", "1", REPO_URL, repo_dir],
            check=True, capture_output=True, text=True, timeout=120,
        )
        subprocess.run(
            ["git", "checkout", "-b", branch],
            check=True, capture_output=True, text=True, cwd=repo_dir,
        )

        # Create reports directory
        reports_dir = Path(repo_dir) / "reports" / "hatchet"
        reports_dir.mkdir(parents=True, exist_ok=True)

        # Write each validated result as a markdown report
        task_summaries = []
        for result in validated:
            task_id = result.get("task_id", "unknown")
            task_title = result.get("task_title", "Untitled")
            agent_name = result.get("agent", "unknown")
            output = result.get("output", "")
            completed_at = result.get("completedAt", "unknown")

            report = (
                f"# {task_title}\n\n"
                f"- **Task ID**: `{task_id}`\n"
                f"- **Agent**: {agent_name}\n"
                f"- **Completed**: {completed_at}\n\n"
                f"## Output\n\n{output}\n"
            )
            report_path = reports_dir / f"{task_id}.md"
            report_path.write_text(report, encoding="utf-8")
            task_summaries.append(f"- **{task_title}** (`{task_id}`) - {agent_name}")
            logger.info(f"[batch_export] Wrote report: {task_id}.md")

        # Write rejected summary if any
        reject_summaries = []
        if rejected:
            reject_section = f"\n\n## Rejected ({len(rejected)} ghost completions)\n\n"
            for r in rejected:
                rid = r.get("task_id", "?")
                reason = r.get("_reject_reason", "unknown")
                reject_summaries.append(f"- `{rid}`: {reason}")
            reject_section += "\n".join(reject_summaries) + "\n"
        else:
            reject_section = ""

        # Write batch index
        index = (
            f"# Hatchet Batch Export - {timestamp}\n\n"
            f"**Validated**: {len(validated)} | **Rejected**: {len(rejected)} | "
            f"**Total**: {len(completed)}\n\n"
            + "\n".join(task_summaries)
            + reject_section + "\n"
        )
        (reports_dir / f"_batch-{timestamp}.md").write_text(index, encoding="utf-8")

        # Check if there are changes to commit
        status_result = subprocess.run(
            ["git", "status", "--porcelain"],
            capture_output=True, text=True, cwd=repo_dir,
        )
        if not status_result.stdout.strip():
            return {"status": "skipped", "reason": "No file changes to commit"}

        # Commit and push
        subprocess.run(["git", "add", "-A"], check=True, cwd=repo_dir)
        commit_msg = (
            f"feat(hatchet): batch export {len(validated)} task results "
            f"({len(rejected)} rejected)\n\n"
            + "\n".join(f"- {r.get('task_id')}: {r.get('task_title', 'Untitled')}" for r in validated)
        )
        subprocess.run(
            ["git", "commit", "-m", commit_msg],
            check=True, capture_output=True, text=True, cwd=repo_dir,
        )
        subprocess.run(
            ["git", "push", "-u", "origin", branch],
            check=True, capture_output=True, text=True, cwd=repo_dir, timeout=60,
        )
        logger.info(f"[batch_export] Pushed to origin/{branch}")

        # Create PR via gh CLI
        pr_url = None
        try:
            reject_note = ""
            if rejected:
                reject_note = (
                    f"\n\n### Rejected ({len(rejected)} ghost completions)\n\n"
                    + "\n".join(reject_summaries[:20])
                )
            pr_body = (
                f"## Hatchet Batch Export\n\n"
                f"**{len(validated)} validated** | "
                f"**{len(rejected)} rejected** | "
                f"**{len(completed)} total**\n\n"
                + "\n".join(task_summaries)
                + reject_note
                + f"\n\n---\nGenerated by `batch_export_results` at {timestamp}"
            )
            pr_result = subprocess.run(
                ["gh", "pr", "create",
                 "--title", f"feat(hatchet): {len(validated)} task results - {timestamp}",
                 "--body", pr_body,
                 "--base", "main",
                 "--head", branch],
                capture_output=True, text=True, cwd=repo_dir, timeout=30,
            )
            if pr_result.returncode == 0:
                pr_url = pr_result.stdout.strip()
                logger.info(f"[batch_export] PR created: {pr_url}")
            else:
                logger.warning(f"[batch_export] PR creation failed: {pr_result.stderr}")
        except (subprocess.TimeoutExpired, FileNotFoundError) as e:
            logger.warning(f"[batch_export] gh CLI unavailable or timed out: {e}")

        return {
            "status": "exported",
            "branch": branch,
            "tasks_exported": len(validated),
            "tasks_rejected": len(rejected),
            "pr_url": pr_url,
            "reject_reasons": [
                {"task_id": r.get("task_id"), "reason": r.get("_reject_reason")}
                for r in rejected[:20]
            ] if rejected else [],
        }

    except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as e:
        logger.error(f"[batch_export] Git operation failed: {e}")
        return {"status": "failed", "error": str(e)}
    finally:
        shutil.rmtree(repo_dir, ignore_errors=True)


@hatchet.task(name="poll_and_dispatch", execution_timeout=timedelta(minutes=5), schedule_timeout=timedelta(hours=1))
def poll_and_dispatch(input, ctx: Context) -> dict:
    """Compatibility stub retained while poolbridge owns dispatch."""
    return _retired_poller_response("poll_and_dispatch")


@hatchet.task(name="sync_hatchet_results", execution_timeout=timedelta(minutes=5), schedule_timeout=timedelta(minutes=30))
def sync_hatchet_results_task(input, ctx: Context) -> dict:
    """Compatibility stub retained while poolbridge owns result syncing."""
    return _retired_poller_response("sync_hatchet_results")


@hatchet.task(name="list_agents", execution_timeout=timedelta(seconds=10))
def list_agents(input, ctx: Context) -> dict:
    """List all registered agent profiles."""
    agents = []
    for name, profile in sorted(AGENT_PROFILES.items()):
        agents.append({
            "name": name,
            "description": profile["description"],
            "model": profile["model"],
            "timeout": profile["timeout"],
        })
    return {"agents": agents, "total": len(agents)}


research_pipeline = execute_pool_task


def _resolve_enabled_workflows() -> tuple[list[Any], list[str]]:
    """Resolve the active workflow list, honoring HATCHET_ENABLED_WORKFLOWS when set."""
    workflow_map = {
        "hello": hello_task,
        "execute_pool_task": execute_pool_task,
        "research_pipeline": research_pipeline,
        "list_agents": list_agents,
        "collect_todos": collect_todos_task,
        "batch_export_results": batch_export_results,
        "sync_hatchet_results": sync_hatchet_results_task,
    }
    configured = os.getenv("HATCHET_ENABLED_WORKFLOWS", "").strip()
    if not configured:
        names = [
            "hello",
            "execute_pool_task",
            "batch_export_results",
            "sync_hatchet_results",
            "list_agents",
            "collect_todos",
        ]
        return [workflow_map[name] for name in names], names

    names = [item.strip() for item in configured.split(",") if item.strip()]
    return [workflow_map[name] for name in names if name in workflow_map], [
        name for name in names if name in workflow_map
    ]


# ═══════════════════════════════════════════════════════════════════
# SCHEDULED A2A POOL POLLER
# ═══════════════════════════════════════════════════════════════════

@hatchet.task(
    name="a2a_pool_poller",
    description="Poll A2A pool for ready tasks and dispatch them",
    execution_timeout=timedelta(minutes=5),
)
def a2a_pool_poller_task(input, ctx: Context) -> dict:
    """Compatibility stub retained while poolbridge owns dispatch."""
    return _retired_poller_response("a2a_pool_poller")


# ═══════════════════════════════════════════════════════════════════
# WORKER ENTRYPOINT
# ═══════════════════════════════════════════════════════════════════


def main():
    """Start the Hatchet worker."""
    logger.info("+" + "=" * 50 + "+")
    logger.info("|  Hatchet Worker - AlgoTrendy v6                   |")
    logger.info("+" + "=" * 50 + "+")
    logger.info("")
    logger.info(f"Worker Name:    {WORKER_NAME}")
    logger.info(f"Worker Slots:   {WORKER_SLOTS}")
    logger.info(f"Agent Profiles: {len(AGENT_PROFILES)}")
    logger.info(f"A2A Pool Dirs:  {[str(d) for d in A2A_POOL_TASKS_DIRS]}")
    logger.info("")
    logger.info("Registered tasks:")
    logger.info("  - hello                (health check)")
    logger.info("  - execute_pool_task    (run A2A task via Claude CLI)")
    logger.info("  - batch_export_results (batch-export markdown reports -> PR)")
    logger.info("  - sync_hatchet_results (sync completed runs back to pool)")
    logger.info("  - list_agents          (show registered profiles)")
    logger.info("  - collect_todos        (enrich & submit todos to A2A pool)")
    logger.info("Dispatch path: poolbridge -> execute_pool_task -> per-task PR")
    logger.info("")
    logger.info("Connecting to Hatchet...")

    worker = hatchet.worker(
        WORKER_NAME,
        slots=WORKER_SLOTS,
        workflows=[hello_task, execute_pool_task, batch_export_results, sync_hatchet_results_task, list_agents, collect_todos_task],
    )

    try:
        worker.start()
    except KeyboardInterrupt:
        logger.info("Shutdown signal received")
        sys.exit(0)
    except Exception as e:
        logger.error(f"Worker error: {e}", exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
