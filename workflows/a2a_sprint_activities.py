"""
A2A Sprint Pool Activities

Temporal activities for A2A sprint task execution.
Implements agent invocation with proper error handling and observability.

Key Activity:
- execute_agent_task: Invokes agents via Codex or Claude Code CLI for task execution

Integration:
- Used by A2ASprintWorkflow and HardenedPipelineWorkflow to execute tasks
- Creates Langfuse traces for observability
- Reports heartbeats for liveness monitoring
- Handles file-scope validation

Agent Invocation:
- Supports both Codex CLI and Claude Code CLI (auto-detected or env-var override)
- Codex: `codex exec --yolo -` (prompt via stdin)
- Claude: `claude --print -p @{prompt_file}`
- Prompt written to temp file, async subprocess with heartbeat monitoring

CLI Selection (in priority order):
1. AGENT_CLI env var ("codex" or "claude")
2. Auto-detect: Codex first, then Claude Code
"""

import asyncio
import json
import logging
import os
import platform
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from temporalio import activity

from workflows.agent_cli_resolution import resolve_agent_cli

from .shared_agents import (
    AgentExecutionConfig,
    AgentExecutionResult,
    AgentExecutionStatus,
    AgentExecutionHeartbeat,
    create_success_result,
    create_failure_result,
)


logger = logging.getLogger(__name__)


# =============================================================================
# OPTIONAL: PROMPT COMPRESSION (LLMLingua-2)
# =============================================================================

# Fail-safe import — compression is optional enhancement, never blocks execution
try:
    from ai_ml.agent_builder.prompt_compressor import compress_with_stats, CompressionStats
    _COMPRESSION_AVAILABLE = True
except ImportError:
    _COMPRESSION_AVAILABLE = False
    logger.info("LLMLingua not available — prompts will not be compressed")

# Fail-safe import — Mem0 memory is optional enhancement
try:
    from ai_ml.agent_builder.mem0_client import recall_context, store_result as mem0_store_result
    _MEM0_AVAILABLE = True
except ImportError:
    _MEM0_AVAILABLE = False
    logger.info("Mem0 client not available — agent memory features disabled")


# Minimum prompt length (chars) to attempt compression.
# Below this threshold, compression wastes CPU and risks losing meaning.
_COMPRESSION_MIN_CHARS = 500

# Default compression ratio (0.5 = keep ~50% of tokens)
_COMPRESSION_DEFAULT_RATIO = 0.5


# =============================================================================
# CONSTANTS
# =============================================================================

# Agent invocation timeout (should be less than activity timeout)
AGENT_EXECUTION_TIMEOUT_SECONDS = 1800  # 30 minutes

# Heartbeat frequency
HEARTBEAT_INTERVAL_SECONDS = 30

# =============================================================================
# CLI DETECTION (Codex primary, Claude Code fallback)
# =============================================================================


def _detect_agent_cli() -> str:
    """
    Detect which agent CLI to use, returning the full resolved path.

    Priority:
    1. AGENT_CLI env var (explicit override: "codex" or "claude")
    2. Auto-detect: prefer Codex, fall back to Claude Code

    Returns:
        Full path to the CLI binary (uses shutil.which for resolution).
    """
    env_override = os.environ.get("AGENT_CLI", "").strip().lower()
    if env_override in ("codex", "claude"):
        resolved = shutil.which(env_override) or env_override
        logger.info(f"Agent CLI override via AGENT_CLI env var: {resolved}")
        return resolved

    codex_path = shutil.which("codex")
    if codex_path:
        logger.info(f"Auto-detected Codex CLI: {codex_path}")
        return codex_path
    claude_path = shutil.which("claude")
    if claude_path:
        logger.info(f"Auto-detected Claude Code CLI: {claude_path}")
        return claude_path

    # Neither found — default to codex, will fail at invocation with clear error
    logger.warning("Neither 'codex' nor 'claude' found on PATH — defaulting to 'codex'")
    return "codex"


def _build_cli_command(cli: str, prompt: str, prompt_file: str) -> List[str]:
    """
    Build the CLI command list for the detected agent CLI.

    On Windows, .cmd/.bat files cannot be executed directly via CreateProcess;
    they must be wrapped in ``cmd.exe /c``.

    Args:
        cli: Resolved path to the CLI binary
        prompt: The prompt text (unused for Codex — passed via stdin instead)
        prompt_file: Path to temp file containing prompt (used by Claude)

    Returns:
        Command as a list of strings for subprocess exec.
    """
    # Wrap .cmd/.bat on Windows — CreateProcess cannot execute them directly
    cli_lower = cli.lower()
    if cli_lower.endswith(".cmd") or cli_lower.endswith(".bat"):
        prefix = ["cmd.exe", "/c", cli]
    else:
        prefix = [cli]

    cli_name = os.path.basename(cli_lower)
    if "codex" in cli_name:
        return prefix + ["exec", "--yolo", "-"]
    else:  # claude
        return prefix + ["--print", "-p", f"@{prompt_file}"]


def _detect_agent_cli() -> str:
    """Resolve the agent CLI with Windows-safe overrides and npm shim fallback."""
    resolved = resolve_agent_cli(("codex", "claude"), "codex")

    explicit_path = os.environ.get("AGENT_CLI_PATH", "").strip()
    env_override = os.environ.get("AGENT_CLI", "").strip().lower()
    if explicit_path:
        logger.info(f"Agent CLI override via AGENT_CLI_PATH: {resolved}")
    elif env_override in ("codex", "claude"):
        logger.info(f"Agent CLI override via AGENT_CLI env var: {resolved}")
    elif resolved != "codex":
        logger.info(f"Auto-detected agent CLI: {resolved}")
    else:
        logger.warning("Neither 'codex' nor 'claude' resolved cleanly - defaulting to 'codex'")

    return resolved


# Detect CLI once at module load (cached for process lifetime)
AGENT_CLI = _detect_agent_cli()


# =============================================================================
# BASE INSTRUCTIONS LOADER (RAG + Project Rules)
# =============================================================================

_BASE_INSTRUCTIONS: Optional[str] = None


def _get_base_instructions() -> str:
    """
    Load BASE_INSTRUCTIONS.md content (cached after first read).

    This injects RAG tooling awareness, project non-negotiables, and standard
    agent behaviors into every spawned agent prompt. Without this, agents
    executed via HEP/Temporal have no knowledge of the RAG semantic index
    or project rules like the simulation prohibition.

    Returns:
        Content of BASE_INSTRUCTIONS.md, or empty string if not found.
    """
    global _BASE_INSTRUCTIONS
    if _BASE_INSTRUCTIONS is None:
        base_path = Path.home() / ".claude" / "agents" / "BASE_INSTRUCTIONS.md"
        try:
            if base_path.exists():
                _BASE_INSTRUCTIONS = base_path.read_text(encoding="utf-8")
                logger.info(f"Loaded BASE_INSTRUCTIONS from {base_path}")
            else:
                _BASE_INSTRUCTIONS = ""
                logger.warning(f"BASE_INSTRUCTIONS not found at {base_path}")
        except Exception as e:
            _BASE_INSTRUCTIONS = ""
            logger.warning(f"Failed to load BASE_INSTRUCTIONS: {e}")
    return _BASE_INSTRUCTIONS


# =============================================================================
# SAFE PROCESS EXECUTION
# =============================================================================


async def _safe_run_process(
    cmd: List[str],
    cwd: str,
    timeout_seconds: int,    stdin_data: Optional[bytes] = None,) -> Dict[str, Any]:
    """
    Safely run an external process without shell injection risk.

    Uses asyncio.create_subprocess_exec which:
    - Does NOT spawn a shell (safe from injection)
    - Passes arguments as a list (no string interpolation)
    - Allows concurrent heartbeat monitoring via asyncio

    Args:
        cmd: Command and arguments as a list
             Codex: ["codex", "exec", "--yolo", "-"]  (prompt via stdin)
             Claude: ["claude", "--print", "-p", "@file"]
        cwd: Working directory
        timeout_seconds: Maximum execution time
        stdin_data: Optional bytes to send to the process's stdin (used by Codex)

    Returns:
        Dict with exit_code, stdout, stderr
    """
    # Build clean env: remove CLI session markers to allow nested invocation.
    # Parent CLI sessions may set vars that block child processes.
    _CLI_SESSION_VARS = {"CLAUDECODE", "CLAUDE_CODE_ENTRYPOINT"}
    clean_env = {k: v for k, v in os.environ.items() if k not in _CLI_SESSION_VARS}

    proc = await asyncio.create_subprocess_exec(
        *cmd,
        cwd=cwd,
        stdin=asyncio.subprocess.PIPE if stdin_data else None,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        env=clean_env,
    )

    stdout, stderr = await asyncio.wait_for(
        proc.communicate(input=stdin_data),
        timeout=timeout_seconds,
    )

    return {
        "exit_code": proc.returncode,
        "stdout": stdout.decode("utf-8", errors="replace"),
        "stderr": stderr.decode("utf-8", errors="replace"),
    }


def _get_worker_project_path() -> str:
    """
    Get the project root path for the worker's platform.

    On Windows: C:\\Users\\<user>\\algotrendy\\algotrendy-v6
    On Linux/WSL: /opt/algotrendy or ~/algotrendy/algotrendy-v6

    Returns:
        Absolute path string to the project root.
    """
    if platform.system() == "Windows":
        return str(Path.home() / "algotrendy" / "algotrendy-v6")
    else:
        # VPS / Linux deployment
        linux_path = Path("/opt/algotrendy")
        if linux_path.exists():
            return str(linux_path)
        return str(Path.home() / "algotrendy" / "algotrendy-v6")


# =============================================================================
# PROMPT BUILDER
# =============================================================================


def _build_agent_prompt(config: AgentExecutionConfig) -> str:
    """
    Build a structured markdown prompt for the agent.

    Creates a prompt that matches the pattern used in
    temporal-project/activities_agents.py for consistent agent behavior.

    Args:
        config: Agent execution config with instructions, file scope, etc.

    Returns:
        Markdown-formatted prompt string.
    """
    lines = [
        f"You are the {config.agent_name} agent.",
        "",
    ]

    # ── Inject BASE_INSTRUCTIONS (RAG tooling + project rules) ──
    base_instructions = _get_base_instructions()
    if base_instructions:
        lines.append(base_instructions)
        lines.append("")

    # ── Inject recalled context from Mem0 (fail-safe) ──
    if _MEM0_AVAILABLE and config.metadata.get("enable_memory", True):
        try:
            recalled = recall_context(
                query=config.instructions,
                top_k=config.metadata.get("memory_top_k", 3),
            )
            if recalled:
                lines.append(recalled)
                lines.append("")
        except Exception as e:
            logger.warning(f"Mem0 recall failed in prompt builder: {e}")

    lines.extend([
        "## Task",
        config.instructions,
        "",
    ])

    # Add input data (parameters) if present
    if config.parameters:
        lines.append("## Input Data")
        lines.append("```json")
        lines.append(json.dumps(config.parameters, indent=2))
        lines.append("```")
        lines.append("")

    # Add file scope constraint
    if config.file_scope:
        lines.append("## File Scope")
        lines.append("You may only modify the following files:")
        for f in config.file_scope:
            lines.append(f"- {f}")
        lines.append("")

    # Add metadata context if meaningful
    metadata = config.metadata
    if metadata.get("pipeline_id"):
        lines.append("## Context")
        lines.append(f"- Pipeline: {metadata.get('pipeline_id', 'N/A')}")
        lines.append(f"- Sprint: {config.parameters.get('sprint_id', 'N/A')}")
        lines.append(f"- Task: {config.task_id}")
        lines.append("")

    lines.append("## Instructions")
    lines.append("Execute the task according to your agent profile.")
    lines.append("Report progress and provide clear deliverables.")

    return "\n".join(lines)


# =============================================================================
# AGENT EXECUTION WITH MONITORING
# =============================================================================


async def _execute_agent_with_monitoring(
    config: AgentExecutionConfig,
    execution_logs: List[str],
    started_at: datetime,
) -> Dict[str, Any]:
    """
    Execute agent via CLI with async heartbeat monitoring.

    Writes prompt to a temp file, invokes the configured agent CLI
    (Codex or Claude Code), and sends Temporal heartbeats concurrently.

    Args:
        config: Agent execution config
        execution_logs: List to append logs to
        started_at: Execution start time

    Returns:
        Dict with keys: exit_code, stdout, stderr
    """
    # Build the prompt
    prompt = _build_agent_prompt(config)
    original_prompt_len = len(prompt)

    # ── Compress prompt with LLMLingua-2 (fail-safe) ──
    if _COMPRESSION_AVAILABLE and original_prompt_len >= _COMPRESSION_MIN_CHARS:
        try:
            target_ratio = config.metadata.get("compression_ratio", _COMPRESSION_DEFAULT_RATIO)
            # Preserve agent name and task ID tokens through compression
            force_tokens = [config.agent_name, config.task_id]
            prompt, stats = compress_with_stats(
                prompt,
                target_ratio=target_ratio,
                force_tokens=force_tokens,
            )
            execution_logs.append(
                f"  Compression: {stats.original_tokens} -> {stats.compressed_tokens} tokens "
                f"({stats.saving_percent:.1f}% reduction)"
            )
        except Exception as e:
            # Compression failure must never block agent execution
            logger.warning(f"Prompt compression failed, using original: {e}")
            execution_logs.append(f"  Compression: SKIPPED ({type(e).__name__})")

    # Write prompt to temp file (avoids shell interpolation of prompt content)
    prompt_file = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            suffix=".md",
            delete=False,
            encoding="utf-8",
            prefix=f"hep_task_{config.task_id}_",
        ) as f:
            f.write(prompt)
            prompt_file = f.name

        execution_logs.append(f"  Prompt file: {prompt_file}")
        execution_logs.append(f"  Prompt length: {len(prompt)} chars (original: {original_prompt_len})")

        # Build command for the detected CLI
        cli_name = os.path.basename(AGENT_CLI.lower())
        stdin_data = prompt.encode("utf-8") if "codex" in cli_name else None
        cmd = _build_cli_command(AGENT_CLI, prompt, prompt_file)
        working_dir = _get_worker_project_path()

        execution_logs.append(f"  Working dir: {working_dir}")
        execution_logs.append(f"  CLI: {AGENT_CLI}")
        execution_logs.append(f"  Command: {AGENT_CLI} ... <prompt:{len(prompt)}chars>")

        timeout = config.timeout_minutes * 60 if config.timeout_minutes else AGENT_EXECUTION_TIMEOUT_SECONDS

        # Run agent process and heartbeat monitor concurrently
        async def heartbeat_loop():
            """Send heartbeats while agent runs."""
            while True:
                await asyncio.sleep(config.heartbeat_interval_seconds)
                elapsed = (datetime.now(timezone.utc) - started_at).total_seconds()
                try:
                    activity.heartbeat(
                        AgentExecutionHeartbeat(
                            task_id=config.task_id,
                            agent_name=config.agent_name,
                            elapsed_seconds=elapsed,
                            progress_message=f"Agent running ({elapsed:.0f}s)",
                            status="running",
                        ).to_dict()
                    )
                except (OSError, IOError, ConnectionError, TimeoutError):
                    pass  # Heartbeat failure shouldn't kill the agent

        heartbeat_task = asyncio.create_task(heartbeat_loop())
        try:
            result = await _safe_run_process(
                cmd=cmd,
                cwd=working_dir,
                timeout_seconds=timeout,
                stdin_data=stdin_data,
            )
        finally:
            heartbeat_task.cancel()
            try:
                await heartbeat_task
            except asyncio.CancelledError:
                pass

        # Send completion heartbeat
        elapsed = (datetime.now(timezone.utc) - started_at).total_seconds()
        activity.heartbeat(
            AgentExecutionHeartbeat(
                task_id=config.task_id,
                agent_name=config.agent_name,
                elapsed_seconds=elapsed,
                progress_message="Agent execution completed",
                status="processing_output",
            ).to_dict()
        )

        return result

    except asyncio.TimeoutError:
        execution_logs.append(f"  TIMEOUT after {config.timeout_minutes}min")
        return {
            "exit_code": -1,
            "stdout": "",
            "stderr": f"Execution timeout after {config.timeout_minutes} minutes",
        }

    except FileNotFoundError:
        msg = (
            f"Agent CLI not found: '{AGENT_CLI}'. "
            "Ensure 'codex' or 'claude' is installed and on PATH, "
            "or set AGENT_CLI env var."
        )
        execution_logs.append(f"  ERROR: {msg}")
        return {
            "exit_code": -1,
            "stdout": "",
            "stderr": msg,
        }

    except Exception as e:
        execution_logs.append(f"  EXCEPTION: {type(e).__name__}: {str(e)}")
        return {
            "exit_code": -1,
            "stdout": "",
            "stderr": str(e),
        }

    finally:
        # Always clean up temp file
        if prompt_file:
            try:
                os.unlink(prompt_file)
            except OSError:
                pass


# =============================================================================
# MAIN ACTIVITY: execute_agent_task
# =============================================================================


@activity.defn
async def execute_agent_task(config: AgentExecutionConfig) -> Dict[str, Any]:
    """
    Execute a single A2A task by invoking an agent via CLI (Codex or Claude Code).

    This activity:
    1. Validates task configuration and file scopes
    2. Builds a structured prompt and invokes agent CLI (Codex or Claude Code)
    3. Reports heartbeats during execution for liveness monitoring
    4. Captures agent output and modified files
    5. Creates Langfuse trace for observability
    6. Returns structured result with success/failure status

    Args:
        config: Task execution configuration with agent name, instructions, and metadata

    Returns:
        Dict representation of AgentExecutionResult with keys:
            - status: "completed" or "failed"
            - output: Structured output from agent
            - modified_files: List of files modified by agent
            - error_message: Error message if failed (optional)
            - logs: Execution logs
            - langfuse_trace_id: Link to observability trace

    Raises:
        Exception: On agent invocation failure (Temporal will retry based on retry policy)
    """
    logger.info(
        f"[execute_agent_task] Starting task {config.task_id} with agent {config.agent_name}"
    )

    started_at = datetime.now(timezone.utc)
    execution_logs: List[str] = []

    # Get activity info for observability
    info = activity.info()

    try:
        # =====================================================================
        # 1. VALIDATE CONFIGURATION
        # =====================================================================

        execution_logs.append(f"[{datetime.now(timezone.utc).isoformat()}] Validating task configuration...")

        # Validate required fields
        if not config.agent_name:
            raise ValueError("agent_name is required")
        if not config.instructions:
            raise ValueError("instructions is required")

        execution_logs.append(f"  Agent: {config.agent_name}")
        execution_logs.append(f"  Task ID: {config.task_id}")
        execution_logs.append(f"  File scope: {len(config.file_scope)} files")
        execution_logs.append(f"  Dependencies: {config.dependencies}")

        # Send initial heartbeat
        activity.heartbeat(
            AgentExecutionHeartbeat(
                task_id=config.task_id,
                agent_name=config.agent_name,
                elapsed_seconds=0.0,
                progress_message="Starting task execution",
                status="initializing",
            ).to_dict()
        )

        # =====================================================================
        # 2. INVOKE AGENT (via Codex CLI)
        # =====================================================================

        execution_logs.append(f"[{datetime.now(timezone.utc).isoformat()}] Invoking agent {config.agent_name}...")

        # Execute agent with timeout and heartbeat monitoring
        result = await _execute_agent_with_monitoring(
            config,
            execution_logs,
            started_at,
        )

        # =====================================================================
        # 3. PROCESS AGENT OUTPUT
        # =====================================================================

        execution_logs.append(f"[{datetime.now(timezone.utc).isoformat()}] Processing agent output...")

        # Parse agent output
        agent_output = _parse_agent_output(result.get("stdout", ""))
        modified_files = _extract_modified_files(result.get("stdout", ""), config.file_scope)

        execution_logs.append(f"  Agent exit code: {result.get('exit_code', 'N/A')}")
        execution_logs.append(f"  Modified files: {len(modified_files)}")

        # Check for execution errors
        if result.get("exit_code", 0) != 0:
            error_message = result.get("stderr", "Unknown error")
            execution_logs.append(f"  ERROR: {error_message}")

            completed_at = datetime.now(timezone.utc)
            failure_result = create_failure_result(
                config=config,
                error=Exception(error_message),
                started_at=started_at,
                completed_at=completed_at,
                logs="\n".join(execution_logs),
                modified_files=modified_files,
                output=agent_output,
                retry_count=info.attempt,
                temporal_workflow_id=info.workflow_id,
                temporal_run_id=info.workflow_run_id,
            )

            logger.error(
                f"[execute_agent_task] Task {config.task_id} failed: {error_message}"
            )

            # Return failure result (Temporal will retry if retry policy allows)
            return failure_result.to_dict()

        # =====================================================================
        # 4. CREATE LANGFUSE TRACE (OBSERVABILITY)
        # =====================================================================

        execution_logs.append(f"[{datetime.now(timezone.utc).isoformat()}] Creating Langfuse trace...")

        langfuse_trace_id = await _create_langfuse_trace(
            config=config,
            result=agent_output,
            started_at=started_at,
            completed_at=datetime.now(timezone.utc),
            workflow_id=info.workflow_id,
            run_id=info.workflow_run_id,
        )

        execution_logs.append(f"  Langfuse trace: {langfuse_trace_id or 'N/A'}")

        # =====================================================================
        # 5. BUILD SUCCESS RESULT
        # =====================================================================

        completed_at = datetime.now(timezone.utc)
        duration = (completed_at - started_at).total_seconds()

        execution_logs.append(f"[{completed_at.isoformat()}] Task completed successfully")
        execution_logs.append(f"  Duration: {duration:.1f}s")

        success_result = create_success_result(
            config=config,
            output=agent_output,
            started_at=started_at,
            completed_at=completed_at,
            logs="\n".join(execution_logs),
            modified_files=modified_files,
            langfuse_trace_id=langfuse_trace_id,
            temporal_workflow_id=info.workflow_id,
            temporal_run_id=info.workflow_run_id,
        )

        # =====================================================================
        # 6. STORE RESULT TO MEM0 (FAIL-SAFE)
        # =====================================================================

        if _MEM0_AVAILABLE and config.metadata.get("enable_memory", True):
            try:
                summary = agent_output.get("message", agent_output.get("raw_output", "")[:200])
                mem0_store_result(
                    agent_name=config.agent_name,
                    task_id=config.task_id,
                    summary=summary,
                )
                execution_logs.append("  Mem0: result stored")
            except Exception as e:
                logger.warning(f"Mem0 post-execution store failed: {e}")
                execution_logs.append(f"  Mem0: store failed ({type(e).__name__})")

        # Final heartbeat
        activity.heartbeat(
            AgentExecutionHeartbeat(
                task_id=config.task_id,
                agent_name=config.agent_name,
                elapsed_seconds=duration,
                progress_message="Task completed successfully",
                status="completed",
            ).to_dict()
        )

        logger.info(
            f"[execute_agent_task] Task {config.task_id} completed in {duration:.1f}s"
        )

        return success_result.to_dict()

    except Exception as e:
        # =====================================================================
        # ERROR HANDLING
        # =====================================================================

        completed_at = datetime.now(timezone.utc)
        duration = (completed_at - started_at).total_seconds()

        execution_logs.append(f"[{completed_at.isoformat()}] EXCEPTION: {type(e).__name__}")
        execution_logs.append(f"  Message: {str(e)}")

        logger.error(
            f"[execute_agent_task] Task {config.task_id} failed with exception: {e}",
            exc_info=True,
        )

        # Create failure result
        failure_result = create_failure_result(
            config=config,
            error=e,
            started_at=started_at,
            completed_at=completed_at,
            logs="\n".join(execution_logs),
            retry_count=info.attempt,
            temporal_workflow_id=info.workflow_id,
            temporal_run_id=info.workflow_run_id,
        )

        # Return failure result (Temporal will retry based on retry policy)
        # Note: We return the result instead of raising to allow graceful handling
        return failure_result.to_dict()


# =============================================================================
# OUTPUT PARSING
# =============================================================================


def _parse_agent_output(stdout: str) -> Dict[str, Any]:
    """
    Parse structured output from agent execution.

    Agents can output JSON in stdout for structured results.

    Args:
        stdout: Standard output from agent

    Returns:
        Parsed output dict or default structure
    """
    # Try to parse JSON output
    try:
        # Look for JSON block in output (agents may output JSON between markers)
        if "```json" in stdout:
            # Extract JSON block
            start = stdout.find("```json") + 7
            end = stdout.find("```", start)
            json_str = stdout[start:end].strip()
            return json.loads(json_str)
        else:
            # Try parsing entire output as JSON
            return json.loads(stdout)
    except (json.JSONDecodeError, ValueError):
        # Not JSON, return stdout as raw output
        return {
            "success": True,
            "message": "Task completed",
            "raw_output": stdout[:5000],  # Limit output size
        }


def _extract_modified_files(stdout: str, file_scope: List[str]) -> List[str]:
    """
    Extract list of files modified by agent.

    Agents can indicate modified files in output.
    For now, we assume all files in file_scope were modified.

    Args:
        stdout: Standard output from agent
        file_scope: Expected file scope from task config

    Returns:
        List of file paths that were modified
    """
    # In production, parse stdout for file modification indicators
    # For now, return file_scope as modified files
    return file_scope


async def _create_langfuse_trace(
    config: AgentExecutionConfig,
    result: Dict[str, Any],
    started_at: datetime,
    completed_at: datetime,
    workflow_id: str,
    run_id: str,
) -> Optional[str]:
    """
    Create Langfuse trace for task execution.

    Links agent execution to Langfuse for observability.

    Args:
        config: Agent execution config
        result: Agent execution result
        started_at: Execution start time
        completed_at: Execution completion time
        workflow_id: Temporal workflow ID
        run_id: Temporal run ID

    Returns:
        Langfuse trace ID or None if creation failed
    """
    try:
        # In production, this would call Langfuse API to create trace
        # For now, return a placeholder trace ID
        trace_id = f"trace_{config.task_id}_{int(started_at.timestamp())}"

        # Trace metadata would include:
        # - task_id, agent_name, instructions
        # - workflow_id, run_id (for linking back to Temporal)
        # - started_at, completed_at, duration
        # - result summary
        # - file_scope, dependencies

        return trace_id

    except Exception as e:
        logger.warning(f"Failed to create Langfuse trace: {e}")
        return None


# =============================================================================
# ADDITIONAL ACTIVITIES (FOR FUTURE TASKS)
# =============================================================================


@activity.defn
async def validate_file_scope(task_id: str, file_scope: List[str]) -> Dict[str, Any]:
    """
    Validate that files in scope exist and are accessible.

    Args:
        task_id: Task identifier
        file_scope: List of file paths to validate

    Returns:
        Dict with validation results
    """
    results = {
        "valid": True,
        "missing_files": [],
        "inaccessible_files": [],
    }

    for file_path in file_scope:
        path = Path(file_path)

        if not path.exists():
            results["valid"] = False
            results["missing_files"].append(file_path)
        elif not path.is_file():
            results["valid"] = False
            results["inaccessible_files"].append(file_path)

    return results


@activity.defn
async def export_task_result(task_id: str, result: Dict[str, Any]) -> bool:
    """
    Export task result to JSON file for archival.

    Args:
        task_id: Task identifier
        result: Task execution result

    Returns:
        True if export succeeded
    """
    try:
        output_dir = Path("ledgers/a2a_sprint_results")
        output_dir.mkdir(parents=True, exist_ok=True)

        output_file = output_dir / f"{task_id}_result.json"
        output_file.write_text(json.dumps(result, indent=2))

        logger.info(f"Exported task result to {output_file}")
        return True

    except Exception as e:
        logger.error(f"Failed to export task result: {e}")
        return False


@activity.defn
async def export_sprint_to_json_activity(
    sprint_data: Dict[str, Any], task_data_list: List[Dict[str, Any]]
) -> bool:
    """
    Export sprint and task state to JSON files for backward compatibility.

    Creates JSON files compatible with the admem-a2a MCP server format:
    - ~/.claude/mcp-servers/admem-a2a/data/sprints/{sprint_id}.json
    - ~/.claude/mcp-servers/admem-a2a/data/pool-tasks/{task_id}.json

    This allows the MCP server to read sprint state exported from Temporal workflows.

    Args:
        sprint_data: Sprint metadata (id, name, status, taskIds, etc.)
        task_data_list: List of task data dicts (one per task)

    Returns:
        True if export succeeded, False otherwise
    """
    try:
        # Determine data directory path
        # Default: ~/.claude/mcp-servers/admem-a2a/data
        home = Path.home()
        data_dir = home / ".claude" / "mcp-servers" / "admem-a2a" / "data"

        # Create directories if they don't exist
        sprints_dir = data_dir / "sprints"
        tasks_dir = data_dir / "pool-tasks"

        sprints_dir.mkdir(parents=True, exist_ok=True)
        tasks_dir.mkdir(parents=True, exist_ok=True)

        # Export sprint metadata
        sprint_id = sprint_data["id"]
        sprint_file = sprints_dir / f"{sprint_id}.json"
        sprint_file.write_text(json.dumps(sprint_data, indent=2))

        logger.info(f"Exported sprint {sprint_id} to {sprint_file}")

        # Export task data
        exported_count = 0
        for task_data in task_data_list:
            task_id = task_data["id"]
            task_file = tasks_dir / f"{task_id}.json"
            task_file.write_text(json.dumps(task_data, indent=2))
            exported_count += 1

        logger.info(
            f"Exported {exported_count} tasks to {tasks_dir} for sprint {sprint_id}"
        )

        return True

    except Exception as e:
        logger.error(f"Failed to export sprint to JSON: {e}", exc_info=True)
        return False
