"""Utilities for durable memory saves across repo-native storage targets."""

from __future__ import annotations

import json
import os
import re
import sys
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional


REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from workflows.prompt_registry import PromptRegistryError, record_prompt_run, render_prompt
from workflows import prompt_registry as prompt_registry_module


LOCAL_MEMORY_ROOT = Path.home() / ".codex" / "memories"
DEFAULT_MEMORY_USER_ID = os.environ.get("MEM0_DEFAULT_USER_ID", "algotrendy-v6")


@dataclass(slots=True)
class MemorySaveRequest:
    title: str
    summary: str
    next_action: str = ""
    evidence_refs: list[str] = field(default_factory=list)
    follow_up_jobs: list[str] = field(default_factory=list)
    created_by: str = "codex"
    model: Optional[str] = None
    mem0_user_id: str = DEFAULT_MEMORY_USER_ID
    mem0_env_path: Optional[Path] = None
    operational_guidance: bool = False


@dataclass(slots=True)
class MemorySaveResult:
    memory_target: str
    memory_summary: str
    mem0_saved: bool
    mem0_user_id: str
    local_memory_path: str
    a2a_artifact_name: str
    supabase_run_id: Optional[str]
    agents_guidance_path: Optional[str]
    agents_guidance_updated: bool
    location_refs: list[str]
    failures: list[str]
    mem0_env_path: Optional[str]

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def _slugify(value: str) -> str:
    cleaned = re.sub(r"[^a-z0-9]+", "-", value.strip().lower())
    slug = cleaned.strip("-")
    return slug or "memory"


def _load_env_file(path: Path) -> None:
    if not path.exists():
        return

    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip())


def _resolve_mem0_env(explicit_path: Optional[Path]) -> Optional[Path]:
    candidates: list[Path] = []
    if explicit_path is not None:
        candidates.append(explicit_path.expanduser())
    candidates.extend(
        [
            Path.cwd() / ".env.mem0",
            REPO_ROOT / ".env.mem0",
        ]
    )

    seen: set[Path] = set()
    for candidate in candidates:
        resolved = candidate.resolve()
        if resolved in seen:
            continue
        seen.add(resolved)
        if resolved.exists():
            _load_env_file(resolved)
            return resolved
    return None


def _unique_note_path(slug: str) -> Path:
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    candidate = LOCAL_MEMORY_ROOT / f"{slug}-{stamp}.md"
    counter = 2
    while candidate.exists():
        candidate = LOCAL_MEMORY_ROOT / f"{slug}-{stamp}-{counter}.md"
        counter += 1
    return candidate


def build_memory_markdown(request: MemorySaveRequest, artifact_name: str) -> str:
    timestamp = datetime.now(timezone.utc).isoformat()
    lines = [
        f"# {request.title}",
        "",
        f"Saved: {timestamp}",
        f"Created by: {request.created_by}",
        f"Mem0 user: {request.mem0_user_id}",
        f"A2A artifact name: {artifact_name}",
        "",
        "## Summary",
        request.summary.strip(),
        "",
    ]

    if request.next_action.strip():
        lines.extend(["## Next Action", request.next_action.strip(), ""])

    if request.evidence_refs:
        lines.append("## Evidence Refs")
        lines.extend(f"- {item}" for item in request.evidence_refs)
        lines.append("")

    if request.follow_up_jobs:
        lines.append("## Follow-Up Jobs")
        lines.extend(f"- {item}" for item in request.follow_up_jobs)
        lines.append("")

    if request.operational_guidance:
        lines.extend(
            [
                "## Operational Guidance",
                "This memory is marked as reusable operational guidance and may also belong in the user-level Codex AGENTS file.",
                "",
            ]
        )

    return "\n".join(lines).rstrip() + "\n"


def _store_mem0_summary(
    *,
    created_by: str,
    title: str,
    summary: str,
    user_id: str,
) -> bool:
    store_fn = getattr(prompt_registry_module, "_store_mem0_summary", None)
    if store_fn is None:
        return False
    return bool(
        store_fn(
            agent_name=created_by,
            task_id=_slugify(title),
            summary=summary,
            user_id=user_id,
        )
    )


def save_memory(request: MemorySaveRequest) -> MemorySaveResult:
    LOCAL_MEMORY_ROOT.mkdir(parents=True, exist_ok=True)

    slug = _slugify(request.title)
    artifact_name = f"{slug}-{datetime.now(timezone.utc).strftime('%Y-%m-%d')}"
    note_path = _unique_note_path(slug)
    note_path.write_text(
        build_memory_markdown(request, artifact_name),
        encoding="utf-8",
    )

    failures: list[str] = []
    location_refs = [str(note_path)]
    mem0_env = _resolve_mem0_env(request.mem0_env_path)

    mem0_saved = False
    if os.environ.get("MEM0_API_KEY"):
        mem0_saved = _store_mem0_summary(
            created_by=request.created_by,
            title=request.title,
            summary=request.summary,
            user_id=request.mem0_user_id,
        )
        if mem0_saved:
            location_refs.append(f"mem0:{request.mem0_user_id}")
        else:
            failures.append("Mem0 store failed")
    else:
        failures.append("MEM0_API_KEY unavailable")

    supabase_run_id: Optional[str] = None
    try:
        rendered = render_prompt(binding_key="/memory")
        supabase_run_id = record_prompt_run(
            rendered,
            status="completed",
            created_by=request.created_by,
            model=request.model,
            output_summary=request.summary,
            persist_mem0_summary=False,
            mem0_user_id=request.mem0_user_id,
        )
        location_refs.append(f"prompt_run:{supabase_run_id}")
    except PromptRegistryError as exc:
        failures.append(f"Prompt registry error: {exc}")

    agents_guidance_path = None
    if request.operational_guidance:
        agents_guidance_path = str(Path.home() / ".codex" / "AGENTS.md")
        failures.append("Operational guidance update requires an interactive agent decision")

    return MemorySaveResult(
        memory_target=request.title,
        memory_summary=request.summary,
        mem0_saved=mem0_saved,
        mem0_user_id=request.mem0_user_id,
        local_memory_path=str(note_path),
        a2a_artifact_name=artifact_name,
        supabase_run_id=supabase_run_id,
        agents_guidance_path=agents_guidance_path,
        agents_guidance_updated=False,
        location_refs=location_refs,
        failures=failures,
        mem0_env_path=str(mem0_env) if mem0_env else None,
    )


def result_to_json(result: MemorySaveResult) -> str:
    return json.dumps(result.to_dict(), indent=2)
