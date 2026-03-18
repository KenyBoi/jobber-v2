#!/usr/bin/env python3
"""
Collect specialist for admin-approved discovery packets.

This helper converts approved review packets into curated collect input and
submits them through the canonical collect workflow, which writes to Supabase.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from workflows.collect_workflow import collect_todos
from workflows.coordination_store import list_coordination_jobs_for_sprint
from workflows.discovery_admin_protocol import (
    COLLECT_INPUT_DIR,
    READY_TO_COLLECT,
    load_packet_bundle,
    render_collect_build_ideas,
)


def _repo_root() -> Path:
    return REPO_ROOT


def _load_approved_packets(packet_path: Path):
    packets = load_packet_bundle(packet_path)
    return [packet for packet in packets if packet.disposition == READY_TO_COLLECT]


def render_collect_input(packet_path: Path, output_path: Path | None = None) -> Path:
    approved = _load_approved_packets(packet_path)
    if not approved:
        raise ValueError(f"No admin-approved packets found in {packet_path}")

    repo_root = _repo_root()
    if output_path is None:
        output_dir = repo_root / COLLECT_INPUT_DIR
        output_dir.mkdir(parents=True, exist_ok=True)
        output_path = output_dir / f"{packet_path.stem}-collect.md"
    output_path.write_text(
        render_collect_build_ideas(
            approved,
            heading=f"Discovery Collect Input — {packet_path.stem}",
        ),
        encoding="utf-8",
    )
    return output_path


def cmd_collect(args: argparse.Namespace) -> int:
    packet_path = Path(args.packet).expanduser().resolve()
    build_ideas_path = render_collect_input(packet_path)
    collect_input = {
        "tier": args.tier,
        "limit": args.limit,
        "sprint_name": args.sprint_name,
        "build_ideas_path": str(build_ideas_path),
        "source_label": "discovery-admin",
    }
    if args.audit_jobs_path:
        collect_input["audit_jobs_path"] = args.audit_jobs_path
    result = collect_todos(collect_input)
    print(json.dumps(result, indent=2))
    return 0 if result.get("status") == "complete" else 1


def cmd_status(args: argparse.Namespace) -> int:
    jobs = list_coordination_jobs_for_sprint(args.sprint_id)
    summary = {
        "sprint_id": args.sprint_id,
        "job_count": len(jobs),
        "ready_count": sum(1 for job in jobs if job.get("status") == "ready"),
        "queued_count": sum(1 for job in jobs if job.get("status") == "queued"),
        "in_progress_count": sum(1 for job in jobs if job.get("status") == "in_progress"),
        "completed_count": sum(1 for job in jobs if job.get("status") == "completed"),
    }
    print(json.dumps(summary, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="discovery_collect_specialist",
        description="Convert approved discovery packets into canonical collect jobs.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    collect_parser = subparsers.add_parser(
        "collect-approved",
        help="Collect admin-approved discovery packets into the canonical Supabase pool.",
    )
    collect_parser.add_argument("--packet", required=True, help="Path to a discovery packet JSON bundle.")
    collect_parser.add_argument("--tier", default="all", help="Collect tier filter (default: all).")
    collect_parser.add_argument("--limit", type=int, default=None, help="Optional limit for collect.")
    collect_parser.add_argument(
        "--sprint-name",
        default=None,
        help="Optional sprint name override.",
    )
    collect_parser.add_argument(
        "--audit-jobs-path",
        default=None,
        help="Optional audit jobs path override. Point this at a missing file to disable default audit jobs.",
    )
    collect_parser.set_defaults(func=cmd_collect)

    status_parser = subparsers.add_parser(
        "sprint-status",
        help="Show canonical coordination-store counts for a collect sprint.",
    )
    status_parser.add_argument("--sprint-id", required=True, help="Coordination sprint ID.")
    status_parser.set_defaults(func=cmd_status)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except (OSError, ValueError) as exc:
        print(json.dumps({"error": str(exc)}))
        return 1


if __name__ == "__main__":
    sys.exit(main())
