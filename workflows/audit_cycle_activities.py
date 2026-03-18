"""Activities for the hourly Temporal audit workflow.

This workflow performs an exact Phase-2 repository scan and writes
only unique hits to BUILD_IDEAS.md via tools/savetodo_add.py.
"""

from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
from typing import Dict, Iterable, List, Tuple

from temporalio import activity


DEFAULT_TOOL_STATUSES = ("pending",)
SCRIPT_PATH = Path(__file__).resolve().parents[1] / "tools" / "savetodo_add.py"
REPO_ROOT = Path(__file__).resolve().parents[1]
BUILD_IDEAS_PATH = REPO_ROOT / "BUILD_IDEAS.md"

MAX_HITS_PER_PATTERN = int(os.getenv("AUDIT_CYCLE_MAX_HITS_PER_PATTERN", "50"))
INCLUDE_RAG_SCAN = os.getenv("AUDIT_CYCLE_INCLUDE_RAG", "0").strip().lower() in {
    "1",
    "true",
    "on",
    "yes",
}

SCAN_PATTERNS: Tuple[Tuple[str, str, bool], ...] = (
    ("except_pattern", r"except\s+(Exception|BaseException)?\s*:", False),
    ("todo_fixme_hack", r"TODO|FIXME|HACK|XXX", False),
    (
        "execute_intent_to_broker",
        r"def execute_intent_to_broker|execute_intent_to_broker\(",
        False,
    ),
    (
        "while_true_or_iter",
        r"while\s+True|for\s+\w+\s+in\s+iter\(",
        False,
    ),
    (
        "simulation_terms",
        r"simulation|simulated|paper|mock.*order|dry.?run",
        False,
    ),
    (
        "reconciliation_terms",
        r"reconciliation|force_close_by_reconciliation|EXIT_PENDING|position.*state",
        False,
    ),
    ("rag_terms", r"rag|RAG|rag_query", True),
)

EXCLUDE_DIRS = {
    ".git",
    ".pytest_cache",
    ".mcp",
    ".venv",
    "__pycache__",
    ".cache",
    ".serena",
    ".playwright-mcp",
    "node_modules",
}

BINARY_SUFFIXES = {
    ".png",
    ".jpg",
    ".jpeg",
    ".gif",
    ".bmp",
    ".pdf",
    ".zip",
    ".tar",
    ".gz",
    ".parquet",
    ".pkl",
    ".npy",
    ".npz",
    ".db",
    ".sqlite",
    ".db3",
}


def _slug(value: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_.-]", "_", value.lower()).strip("_")


def _now_utc_text() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def _title(pattern: str, rel_path: str, line_no: int, line_text: str) -> str:
    compact = line_text.strip().replace("\n", " ")
    return _slug(f"phase2_{pattern}_{rel_path}_{line_no}_{compact[:100]}")


def _context(pattern: str, rel_path: str, line_no: int, line_text: str) -> str:
    return (
        f"Phase-2 pattern '{pattern}' matched in {rel_path}:{line_no}. "
        f"Line: {line_text.strip()} "
        f"({ _now_utc_text() })"
    )


def _existing_titles() -> set[str]:
    if not BUILD_IDEAS_PATH.exists():
        return set()
    text = BUILD_IDEAS_PATH.read_text(encoding="utf-8-sig", errors="ignore")
    return {m.group(1) for m in re.finditer(r"- \[.\] \*\*(.*?)\*\* —", text)}


def _iter_files() -> Iterable[Path]:
    for item in REPO_ROOT.rglob("*"):
        if item.is_dir():
            if item.name in EXCLUDE_DIRS:
                continue
            continue
        if item.name in {"BUILD_IDEAS.md", "audit_cycle_temporal.md"}:
            continue
        if item.suffix.lower() in BINARY_SUFFIXES:
            continue
        rel = item.relative_to(REPO_ROOT)
        if any(part in EXCLUDE_DIRS for part in rel.parts):
            continue
        yield item


def _collect_matches() -> Tuple[List[Dict[str, str]], Dict[str, int], Dict[str, int]]:
    patterns = [
        (name, re.compile(pattern))
        for name, pattern, optional in SCAN_PATTERNS
        if not optional or INCLUDE_RAG_SCAN
    ]
    existing = _existing_titles()
    new_local: set[str] = set()
    items: List[Dict[str, str]] = []
    added_counts = defaultdict(int)
    seen_counts = defaultdict(int)

    for file_path in _iter_files():
        rel = file_path.relative_to(REPO_ROOT).as_posix()
        try:
            text = file_path.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        lines = text.splitlines()
        for idx, line in enumerate(lines, start=1):
            for key, regex in patterns:
                if added_counts[key] >= MAX_HITS_PER_PATTERN:
                    continue
                if not regex.search(line):
                    continue
                seen_counts[key] += 1
                title = _title(key, rel, idx, line)
                if title in existing or title in new_local:
                    continue
                item = {
                    "title": title,
                    "context": _context(key, rel, idx, line),
                    "status": DEFAULT_TOOL_STATUSES[0],
                }
                items.append(item)
                new_local.add(title)
                added_counts[key] += 1

    return items, dict(added_counts), dict(seen_counts)


def _append_items(items: List[Dict[str, str]]) -> Dict[str, str]:
    if not items:
        return {"status": "no_action", "reason": "No new matches after dedupe"}
    if not SCRIPT_PATH.exists():
        return {"status": "skipped", "reason": f"tool not found: {SCRIPT_PATH}"}

    fd, temp_name = tempfile.mkstemp(suffix=".json")
    payload = Path(temp_name)
    os.close(fd)
    try:
        payload.write_text(
            json.dumps(items, ensure_ascii=True, indent=2), encoding="utf-8"
        )
        cmd = [sys.executable, str(SCRIPT_PATH), "--items-json", str(payload)]
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            check=False,
            cwd=str(SCRIPT_PATH.parent.parent),
        )
        if proc.returncode == 0:
            return {
                "status": "queued",
                "count": str(len(items)),
                "stdout": proc.stdout.strip(),
                "stderr": proc.stderr.strip(),
            }
        return {
            "status": "failed",
            "count": str(len(items)),
            "error": proc.stderr.strip() or proc.stdout.strip()
            or "savetodo_add.py failed without output",
        }
    finally:
        if payload.exists():
            payload.unlink()


def _signature(items: List[Dict[str, str]], seen: Dict[str, int]) -> str:
    digest = hashlib.sha1()
    for item in sorted(items, key=lambda x: x["title"]):
        digest.update(item["title"].encode("utf-8"))
    for name in sorted(seen):
        digest.update(f"{name}:{seen[name]}".encode("utf-8"))
    return digest.hexdigest()[:12]


@activity.defn(name="append_audit_cycle_to_build_ideas")
def append_audit_to_build_ideas(_: str = "") -> Dict[str, str]:
    candidates, added_counts, seen_counts = _collect_matches()
    append_result = _append_items(candidates)
    return {
        "status": append_result["status"],
        "signature": _signature(candidates, seen_counts),
        "candidates": str(len(candidates)),
        "seen_per_pattern": json.dumps(seen_counts, sort_keys=True),
        "added_per_pattern": json.dumps(added_counts, sort_keys=True),
        "reason": append_result.get("reason", ""),
        "output": append_result.get("stdout", append_result.get("error", "")),
    }


def run_phase2_audit_cycle(context: str = "") -> Dict[str, str]:
    return append_audit_to_build_ideas(context)
