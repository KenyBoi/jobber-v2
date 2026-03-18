#!/usr/bin/env python3
"""
Hatchet Remote Dispatch CLI — AlgoTrendy v6

Triggers Hatchet task runs via the REST API. Called by Claude Code skills
(/poolpu, /sprint, /collect) to dispatch canonical Supabase-pool work to cloud compute.

Usage:
    # Single task
    python workflows/hatchet_dispatch.py trigger --task-id pt-xxxxx

    # Multiple tasks in parallel
    python workflows/hatchet_dispatch.py trigger --task-ids pt-aaa,pt-bbb,pt-ccc

    # Poll and dispatch ready tasks from the canonical pool
    python workflows/hatchet_dispatch.py poll --max 10

    # List registered agents in the worker
    python workflows/hatchet_dispatch.py list-agents

    # Check status of a run
    python workflows/hatchet_dispatch.py status --run-id <uuid>

    # Health check
    python workflows/hatchet_dispatch.py hello

    # Batch export completed results as a single PR
    python workflows/hatchet_dispatch.py batch-export --run-ids <id1>,<id2>
    python workflows/hatchet_dispatch.py batch-export --results-file results.json

Environment:
    HATCHET_CLIENT_TOKEN — required. Token for Hatchet Cloud authentication.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


def _load_env_file_into_process(path: Path) -> None:
    if not path.exists():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        if not key:
            continue
        cleaned_value = value.strip().strip('"').strip("'")
        # Prefer repo-local Hatchet credentials over inherited shell state.
        if key.startswith("HATCHET_") or key not in os.environ:
            os.environ[key] = cleaned_value


def _hydrate_hatchet_env() -> None:
    configured = os.environ.get("HATCHET_ENV_FILE", "").strip()
    if configured:
        configured_path = Path(configured).expanduser()
        if configured_path.exists():
            _load_env_file_into_process(configured_path)
            return
    candidates: list[Path] = []
    repo_env = Path(__file__).resolve().parents[1] / ".env.hatchet"
    cwd_env = Path.cwd() / ".env.hatchet"
    for candidate in (repo_env, cwd_env):
        if candidate not in candidates:
            candidates.append(candidate)
    for candidate in candidates:
        _load_env_file_into_process(candidate)


_hydrate_hatchet_env()

try:
    from hatchet_sdk.clients.rest.exceptions import ApiException as HatchetApiException
except ImportError:
    class HatchetApiException(RuntimeError):
        """Fallback when the Hatchet SDK exception class is unavailable."""

try:
    from workflows.rag_coordination_store import get_rag_backend_readiness
    from workflows.coordination_store import (
        coordination_store_available,
        create_coordination_dispatch_run,
        create_coordination_job_event,
        get_coordination_job,
        list_coordination_jobs_by_status,
        list_ready_coordination_jobs,
        transition_coordination_job_status,
        update_coordination_dispatch_run,
        update_coordination_job,
    )
    from workflows.research_job_protocol import resolve_workflow_name
except ImportError:
    from rag_coordination_store import get_rag_backend_readiness
    from coordination_store import (
        coordination_store_available,
        create_coordination_dispatch_run,
        create_coordination_job_event,
        get_coordination_job,
        list_coordination_jobs_by_status,
        list_ready_coordination_jobs,
        transition_coordination_job_status,
        update_coordination_dispatch_run,
        update_coordination_job,
    )
    from research_job_protocol import resolve_workflow_name


# ---------------------------------------------------------------------------
# Environment check — fail-closed before importing heavy SDK
# ---------------------------------------------------------------------------


def _require_token() -> str:
    """Return HATCHET_CLIENT_TOKEN or exit with a clear error message.

    This is a Layer-3 infrastructure check: a missing token is a non-recoverable
    configuration failure. The process exits immediately rather than silently
    continuing with an unconfigured client.
    """
    token = os.environ.get("HATCHET_CLIENT_TOKEN", "").strip()
    if not token:
        _fatal(
            "HATCHET_CLIENT_TOKEN is not set. "
            "Export the token before running this script:\n"
            "  export HATCHET_CLIENT_TOKEN=<your-token>"
        )
    return token


def _fatal(message: str, code: int = 1) -> None:
    """Print an error JSON to stdout and exit."""
    print(json.dumps({"error": message}), flush=True)
    sys.exit(code)


def _format_hatchet_api_error(exc: HatchetApiException) -> str:
    status = getattr(exc, "status", None)
    if status is None:
        http_resp = getattr(exc, "http_resp", None)
        status = getattr(http_resp, "status", None)
    prefix = f"Hatchet API error ({status})" if status else "Hatchet API error"
    return f"{prefix}: {exc}"


def _require_rag_backend_ready() -> None:
    backend_mode = os.environ.get("RAG_BACKEND_MODE", "local").strip().lower()
    if backend_mode != "supabase":
        return
    project_id = os.environ.get("RAG_PROJECT_ID", "").strip()
    if not project_id:
        _fatal("Supabase connection error: RAG_PROJECT_ID is required when RAG_BACKEND_MODE=supabase")
    readiness = get_rag_backend_readiness(project_id)
    if not readiness:
        _fatal(f"Supabase connection error: no canonical RAG readiness metadata found for '{project_id}'")
    if readiness.get("readiness_status") != "ready":
        _fatal(
            f"Supabase connection error: canonical RAG readiness for '{project_id}' is {readiness.get('readiness_status')}"
        )
    if readiness.get("freshness_status") != "fresh":
        _fatal(
            f"Supabase connection error: canonical RAG freshness for '{project_id}' is {readiness.get('freshness_status')}"
        )


# ---------------------------------------------------------------------------
# Hatchet client — imported lazily after env check
# ---------------------------------------------------------------------------


def _make_client():
    """Construct and return a Hatchet client instance.

    Raises ValueError if the token is missing (caught by _require_token earlier).
    """
    _require_token()  # exits if not set; ensures SDK init doesn't fail silently
    try:
        from hatchet_sdk import Hatchet  # noqa: PLC0415
        return Hatchet()
    except ImportError:
        _fatal("hatchet_sdk is not installed. Run: pip install hatchet-sdk")


# ---------------------------------------------------------------------------
# Command: trigger
# ---------------------------------------------------------------------------


def cmd_trigger(args: argparse.Namespace) -> None:
    """Trigger one or more canonical workflow runs.

    Each task ID maps to a separate Hatchet run. Outputs JSON with all
    dispatched run IDs so callers can poll for completion.
    """
    _require_rag_backend_ready()

    # Collect task IDs from --task-id or --task-ids
    task_ids: list[str] = []
    if args.task_id:
        task_ids.append(args.task_id.strip())
    if args.task_ids:
        task_ids.extend(tid.strip() for tid in args.task_ids.split(",") if tid.strip())

    if not task_ids:
        _fatal("Provide --task-id or --task-ids (comma-separated)")

    hatchet = _make_client()
    dispatched: list[dict[str, str]] = []
    errors: list[dict[str, str]] = []

    for tid in task_ids:
        try:
            job = _load_coordination_job_or_fatal(tid)
            workflow_name = _resolve_job_workflow_name(job)
            run_details = hatchet.runs.create(
                workflow_name=workflow_name,
                input={"task_id": tid},
                additional_metadata={
                    "source": args.source or "trigger",
                    "workflowName": workflow_name,
                },
            )
            run_id = run_details.run.metadata.id
            dispatched.append({"task_id": tid, "run_id": run_id})
        except KeyError as exc:
            # Layer 2: unexpected response shape — permanent format error
            errors.append({"task_id": tid, "error": f"Unexpected response shape: {exc}"})
        except ValueError as exc:
            # Layer 2: invalid input or rejected request
            errors.append({"task_id": tid, "error": str(exc)})
        except HatchetApiException as exc:
            errors.append({"task_id": tid, "error": _format_hatchet_api_error(exc)})
        except RuntimeError as exc:
            # Layer 1: transient Hatchet connectivity or rate-limit issue.
            # We collect rather than retry here so the CLI caller can decide.
            errors.append({"task_id": tid, "error": f"Runtime error: {exc}"})

    result: dict[str, Any] = {
        "dispatched": dispatched,
        "count": len(dispatched),
    }
    if errors:
        result["errors"] = errors

    print(json.dumps(result), flush=True)


# ---------------------------------------------------------------------------
# Command: poll
# ---------------------------------------------------------------------------


def _parse_created_at(job: dict[str, Any]) -> str:
    created_at = job.get("created_at")
    if isinstance(created_at, str):
        return created_at
    return ""


def _sort_jobs_for_dispatch(jobs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return sorted(
        jobs,
        key=lambda job: (
            _parse_created_at(job),
            str(job.get("priority") or ""),
            str(job.get("job_id") or ""),
        ),
    )


def _resolve_job_workflow_name(job: dict[str, Any]) -> str:
    metadata = job.get("metadata") if isinstance(job.get("metadata"), dict) else {}
    return resolve_workflow_name(
        {
            "metadata": metadata,
            "jobType": metadata.get("jobType") or job.get("jobType"),
            "tags": metadata.get("tags", []),
        }
    )


def _load_coordination_job_or_fatal(task_id: str) -> dict[str, Any]:
    if not coordination_store_available():
        _fatal("Supabase connection error: canonical coordination store unavailable")
    job = get_coordination_job(task_id)
    if job is None:
        _fatal(f"Canonical coordination job not found: {task_id}")
    return job


def dispatch_canonical_pool(
    *,
    max_tasks: int,
    sprint_id: str | None,
    source: str,
) -> dict[str, Any]:
    _require_rag_backend_ready()
    if not coordination_store_available():
        _fatal("Supabase connection error: canonical coordination store unavailable")

    active_sprint_ids = [sprint_id] if sprint_id else None
    queued_jobs = _sort_jobs_for_dispatch(
        list_coordination_jobs_by_status(["queued"], active_sprint_ids=active_sprint_ids)
    )
    selected_queued = queued_jobs[:max_tasks]
    remaining_capacity = max(max_tasks - len(selected_queued), 0)
    ready_jobs = _sort_jobs_for_dispatch(
        list_ready_coordination_jobs(active_sprint_ids=active_sprint_ids)
    )
    selected_ready = ready_jobs[:remaining_capacity]

    if not selected_queued and not selected_ready:
        return {
            "dispatch_run_id": None,
            "sprint_id": sprint_id,
            "queued_count": 0,
            "dispatched": [],
            "count": 0,
            "errors": [],
        }

    dispatch_run = create_coordination_dispatch_run(
        sprint_id=sprint_id,
        trigger_source=source,
        status="running",
        payload={
            "requestedMax": max_tasks,
            "sprintId": sprint_id,
            "selectedQueuedJobIds": [str(job["job_id"]) for job in selected_queued],
            "selectedReadyJobIds": [str(job["job_id"]) for job in selected_ready],
        },
    )
    if dispatch_run is None:
        _fatal("Supabase connection error: failed to create canonical dispatch run")
    dispatch_run_id = int(dispatch_run["dispatch_run_id"])

    queued_now: list[dict[str, Any]] = []
    for job in selected_ready:
        queued_at = datetime.now(timezone.utc).isoformat()
        transitioned = transition_coordination_job_status(
            str(job["job_id"]),
            from_statuses=["ready"],
            to_status="queued",
            metadata_updates={
                "queuedAt": queued_at,
                "queuedBy": "hatchet-dispatch-cli",
                "dispatchRunId": dispatch_run_id,
            },
        )
        if transitioned is None:
            continue
        create_coordination_job_event(
            job_id=str(job["job_id"]),
            event_type="queued",
            actor="hatchet-dispatch-cli",
            payload={
                "queuedAt": queued_at,
                "dispatchRunId": dispatch_run_id,
                "source": source,
            },
        )
        queued_now.append(transitioned)

    dispatch_candidates = [*selected_queued, *queued_now]
    hatchet = _make_client()
    dispatched: list[dict[str, str]] = []
    errors: list[dict[str, str]] = []

    for job in dispatch_candidates:
        task_id = str(job["job_id"])
        dispatched_at = datetime.now(timezone.utc).isoformat()
        workflow_name = _resolve_job_workflow_name(job)
        try:
            run_details = hatchet.runs.create(
                workflow_name=workflow_name,
                input={"task_id": task_id},
                additional_metadata={
                    "source": source,
                    "dispatchRunId": dispatch_run_id,
                    "workflowName": workflow_name,
                },
            )
            run_id = run_details.run.metadata.id
            update_coordination_job(
                task_id,
                {
                    "metadata": {
                        "dispatchRunId": dispatch_run_id,
                        "dispatchedAt": dispatched_at,
                        "dispatchSource": source,
                        "workflowName": workflow_name,
                        "hatchetRunId": run_id,
                    }
                },
            )
            create_coordination_job_event(
                job_id=task_id,
                event_type="dispatched",
                actor="hatchet-dispatch-cli",
                payload={
                    "dispatchRunId": dispatch_run_id,
                    "hatchetRunId": run_id,
                    "dispatchedAt": dispatched_at,
                    "source": source,
                    "workflowName": workflow_name,
                },
            )
            dispatched.append({"task_id": task_id, "run_id": run_id})
        except KeyError as exc:
            errors.append({"task_id": task_id, "error": f"Unexpected response shape: {exc}"})
            create_coordination_job_event(
                job_id=task_id,
                event_type="dispatch_failed",
                actor="hatchet-dispatch-cli",
                payload={"dispatchRunId": dispatch_run_id, "error": f"Unexpected response shape: {exc}"},
            )
        except ValueError as exc:
            errors.append({"task_id": task_id, "error": str(exc)})
            create_coordination_job_event(
                job_id=task_id,
                event_type="dispatch_failed",
                actor="hatchet-dispatch-cli",
                payload={"dispatchRunId": dispatch_run_id, "error": str(exc)},
            )
        except HatchetApiException as exc:
            message = _format_hatchet_api_error(exc)
            errors.append({"task_id": task_id, "error": message})
            create_coordination_job_event(
                job_id=task_id,
                event_type="dispatch_failed",
                actor="hatchet-dispatch-cli",
                payload={"dispatchRunId": dispatch_run_id, "error": message},
            )
        except RuntimeError as exc:
            errors.append({"task_id": task_id, "error": f"Runtime error: {exc}"})
            create_coordination_job_event(
                job_id=task_id,
                event_type="dispatch_failed",
                actor="hatchet-dispatch-cli",
                payload={"dispatchRunId": dispatch_run_id, "error": f"Runtime error: {exc}"},
            )

    run_status = "completed" if dispatched else "failed"
    update_coordination_dispatch_run(
        dispatch_run_id,
        {
            "status": run_status,
            "payload": {
                "queuedCount": len(queued_now) + len(selected_queued),
                "dispatched": dispatched,
                "dispatchedCount": len(dispatched),
                "errors": errors,
                "errorCount": len(errors),
            },
        },
    )
    return {
        "dispatch_run_id": dispatch_run_id,
        "sprint_id": sprint_id,
        "queued_count": len(queued_now) + len(selected_queued),
        "dispatched": dispatched,
        "count": len(dispatched),
        "errors": errors,
    }


def cmd_dispatch(args: argparse.Namespace) -> None:
    result = dispatch_canonical_pool(
        max_tasks=args.max or 10,
        sprint_id=args.sprint,
        source=args.source or "dispatch",
    )
    print(json.dumps(result), flush=True)


def cmd_poll(args: argparse.Namespace) -> None:
    """Compatibility alias for canonical dispatch."""
    result = dispatch_canonical_pool(
        max_tasks=args.max or 10,
        sprint_id=args.sprint,
        source=args.source or "poll",
    )
    print(json.dumps(result), flush=True)


# ---------------------------------------------------------------------------
# Command: list-agents
# ---------------------------------------------------------------------------


def cmd_list_agents(args: argparse.Namespace) -> None:
    """Trigger the list_agents workflow and wait briefly for its result.

    list_agents has a 10s execution timeout on the worker side, so we poll
    for up to 15 seconds before giving up.
    """
    hatchet = _make_client()
    wait_secs: int = args.wait or 15

    try:
        run_details = hatchet.runs.create(
            workflow_name="list_agents",
            input={},
            additional_metadata={"source": "list-agents"},
        )
        run_id = run_details.run.metadata.id
    except KeyError as exc:
        _fatal(f"Unexpected response shape from list_agents trigger: {exc}")
    except HatchetApiException as exc:
        _fatal(_format_hatchet_api_error(exc))
    except (ValueError, RuntimeError) as exc:
        _fatal(f"Failed to trigger list_agents: {exc}")

    # Poll for result
    deadline = time.monotonic() + wait_secs
    while time.monotonic() < deadline:
        try:
            result = hatchet.runs.get_result(run_id)
            # get_result returns None until complete
            if result is not None:
                print(json.dumps({"run_id": run_id, "result": result}), flush=True)
                return
        except (KeyError, ValueError) as exc:
            # Layer 2: bad response — stop polling
            _fatal(f"Error fetching list_agents result: {exc}")
        except RuntimeError:
            # Layer 1: transient — keep polling
            pass
        time.sleep(1)

    # Timed out — return what we have so far
    print(
        json.dumps({"run_id": run_id, "status": "pending", "message": "Timed out waiting for result"}),
        flush=True,
    )


# ---------------------------------------------------------------------------
# Command: status
# ---------------------------------------------------------------------------


def cmd_status(args: argparse.Namespace) -> None:
    """Check the status of a Hatchet workflow run by run ID."""
    if not args.run_id:
        _fatal("--run-id is required for the status command")

    hatchet = _make_client()

    try:
        status = hatchet.runs.get_status(args.run_id)
        # status is a V1TaskStatus enum value (QUEUED, RUNNING, COMPLETED, FAILED, CANCELLED)
        print(
            json.dumps({"run_id": args.run_id, "status": status.value if hasattr(status, "value") else str(status)}),
            flush=True,
        )
    except KeyError as exc:
        _fatal(f"Run ID not found or unexpected response shape: {exc}")
    except HatchetApiException as exc:
        _fatal(_format_hatchet_api_error(exc))
    except ValueError as exc:
        # Layer 2: invalid run_id format or request rejected
        _fatal(f"Invalid run_id or request: {exc}")
    except RuntimeError as exc:
        # Layer 1: transient connectivity issue
        _fatal(f"Failed to fetch status (transient error): {exc}")


# ---------------------------------------------------------------------------
# Command: hello
# ---------------------------------------------------------------------------


def cmd_hello(args: argparse.Namespace) -> None:
    """Trigger the hello workflow as a health check.

    Waits up to 30 seconds for a response from the worker.
    """
    hatchet = _make_client()
    wait_secs: int = args.wait or 30

    try:
        run_details = hatchet.runs.create(
            workflow_name="hello",
            input={},
            additional_metadata={"source": "hello"},
        )
        run_id = run_details.run.metadata.id
    except KeyError as exc:
        _fatal(f"Unexpected response shape from hello trigger: {exc}")
    except HatchetApiException as exc:
        _fatal(_format_hatchet_api_error(exc))
    except (ValueError, RuntimeError) as exc:
        _fatal(f"Failed to trigger hello: {exc}")

    # Poll for result
    deadline = time.monotonic() + wait_secs
    while time.monotonic() < deadline:
        try:
            result = hatchet.runs.get_result(run_id)
            if result is not None:
                print(json.dumps({"run_id": run_id, "result": result}), flush=True)
                return
        except (KeyError, ValueError) as exc:
            _fatal(f"Error fetching hello result: {exc}")
        except RuntimeError:
            pass
        time.sleep(1)

    print(
        json.dumps({"run_id": run_id, "status": "pending", "message": "Worker did not respond within timeout"}),
        flush=True,
    )


# ---------------------------------------------------------------------------
# Command: batch-export
# ---------------------------------------------------------------------------


def cmd_batch_export(args: argparse.Namespace) -> None:
    """Collect completed task results and trigger batch_export_results workflow.

    Reads completed run results from Hatchet (by run IDs or from a results file),
    then dispatches them to the worker's batch_export_results task which clones
    the repo once, writes reports, and creates a single PR.
    """
    hatchet = _make_client()

    # Collect results from --run-ids or --results-file
    results: list[dict] = []

    if args.results_file:
        try:
            results = json.loads(Path(args.results_file).read_text(encoding="utf-8"))
            if not isinstance(results, list):
                _fatal(f"Results file must contain a JSON array, got {type(results).__name__}")
        except (json.JSONDecodeError, IOError) as e:
            _fatal(f"Failed to read results file: {e}")

    elif args.run_ids:
        run_ids = [rid.strip() for rid in args.run_ids.split(",") if rid.strip()]
        wait_secs: int = args.wait or 30

        for run_id in run_ids:
            deadline = time.monotonic() + wait_secs
            while time.monotonic() < deadline:
                try:
                    result = hatchet.runs.get_result(run_id)
                    if result is not None:
                        results.append(result)
                        break
                except (KeyError, ValueError) as exc:
                    print(
                        json.dumps({"warning": f"Error fetching {run_id}: {exc}"}),
                        file=sys.stderr, flush=True,
                    )
                    break
                except RuntimeError:
                    pass
                time.sleep(1)
            else:
                print(
                    json.dumps({"warning": f"Timed out waiting for {run_id}"}),
                    file=sys.stderr, flush=True,
                )
    else:
        _fatal("Provide --run-ids (comma-separated) or --results-file")

    if not results:
        _fatal("No results collected — nothing to export")

    # Dispatch batch_export_results workflow
    try:
        run_details = hatchet.runs.create(
            workflow_name="batch_export_results",
            input={"results": results},
            additional_metadata={"source": "batch-export"},
        )
        run_id = run_details.run.metadata.id
        print(
            json.dumps({
                "run_id": run_id,
                "results_count": len(results),
                "completed_count": sum(1 for r in results if r.get("status") == "completed"),
            }),
            flush=True,
        )
    except (KeyError, ValueError, RuntimeError, HatchetApiException) as exc:
        _fatal(f"Failed to trigger batch_export_results: {exc}")


# ---------------------------------------------------------------------------
# CLI parser
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    """Build and return the argument parser for hatchet_dispatch."""
    parser = argparse.ArgumentParser(
        prog="hatchet_dispatch",
        description="Trigger Hatchet task runs from the CLI. Outputs JSON to stdout.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # trigger
    p_trigger = subparsers.add_parser(
        "trigger",
        help="Dispatch one or more execute_pool_task runs",
    )
    p_trigger.add_argument(
        "--task-id",
        metavar="TASK_ID",
        help="Single canonical job/task ID to dispatch",
    )
    p_trigger.add_argument(
        "--task-ids",
        metavar="TASK_IDS",
        help="Comma-separated canonical job/task IDs to dispatch in parallel",
    )
    p_trigger.add_argument(
        "--source",
        default="trigger",
        metavar="SOURCE",
        help="Source label attached as additional_metadata (default: trigger)",
    )

    # dispatch
    p_dispatch = subparsers.add_parser(
        "dispatch",
        help="Queue canonical ready jobs and dispatch them to Hatchet",
    )
    p_dispatch.add_argument(
        "--max",
        type=int,
        default=10,
        metavar="N",
        help="Maximum jobs to dispatch (default: 10)",
    )
    p_dispatch.add_argument(
        "--sprint",
        default=None,
        metavar="SPRINT_ID",
        help="Optional sprint ID to scope the dispatch",
    )
    p_dispatch.add_argument(
        "--source",
        default="dispatch",
        metavar="SOURCE",
        help="Source label attached to dispatch metadata (default: dispatch)",
    )

    # poll
    p_poll = subparsers.add_parser(
        "poll",
        help="Compatibility alias for canonical dispatch",
    )
    p_poll.add_argument(
        "--max",
        type=int,
        default=10,
        metavar="N",
        help="Maximum tasks to dispatch (default: 10)",
    )
    p_poll.add_argument(
        "--sprint",
        default=None,
        metavar="SPRINT_ID",
        help="Optional sprint ID to scope the dispatch",
    )
    p_poll.add_argument(
        "--source",
        default="poll",
        metavar="SOURCE",
        help="Source label attached to dispatch metadata (default: poll)",
    )

    # list-agents
    p_agents = subparsers.add_parser(
        "list-agents",
        help="List agents registered in the Hatchet worker",
    )
    p_agents.add_argument(
        "--wait",
        type=int,
        default=15,
        metavar="SECS",
        help="Seconds to wait for worker response (default: 15)",
    )

    # status
    p_status = subparsers.add_parser(
        "status",
        help="Check status of a Hatchet workflow run",
    )
    p_status.add_argument(
        "--run-id",
        required=True,
        metavar="UUID",
        help="Hatchet workflow run ID",
    )

    # hello
    p_hello = subparsers.add_parser(
        "hello",
        help="Health check — trigger hello workflow and wait for response",
    )
    p_hello.add_argument(
        "--wait",
        type=int,
        default=30,
        metavar="SECS",
        help="Seconds to wait for worker response (default: 30)",
    )

    # batch-export
    p_batch = subparsers.add_parser(
        "batch-export",
        help="Collect completed results and export as a single PR",
    )
    p_batch.add_argument(
        "--run-ids",
        metavar="RUN_IDS",
        help="Comma-separated Hatchet run IDs to collect results from",
    )
    p_batch.add_argument(
        "--results-file",
        metavar="PATH",
        help="Path to JSON file containing an array of task results",
    )
    p_batch.add_argument(
        "--wait",
        type=int,
        default=30,
        metavar="SECS",
        help="Seconds to wait per run for results (default: 30)",
    )

    return parser


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

_COMMAND_MAP = {
    "trigger": cmd_trigger,
    "dispatch": cmd_dispatch,
    "poll": cmd_poll,
    "list-agents": cmd_list_agents,
    "status": cmd_status,
    "hello": cmd_hello,
    "batch-export": cmd_batch_export,
}


def main() -> None:
    """Parse arguments and dispatch to the appropriate command handler."""
    parser = build_parser()
    args = parser.parse_args()

    handler = _COMMAND_MAP.get(args.command)
    if handler is None:
        _fatal(f"Unknown command: {args.command}")

    handler(args)


if __name__ == "__main__":
    main()
