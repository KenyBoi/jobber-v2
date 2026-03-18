from __future__ import annotations

import re
from typing import Any, Mapping


RESEARCH_JOB_TYPE = "research"
RESEARCH_WORKFLOW_NAME = "research_pipeline"
RESEARCH_POOL_LANE = "research_ready_pool"
DEFAULT_ANALYSIS_DEPTH = "deep"
DEFAULT_EXPECTED_OUTPUTS = [
    "architecture_patterns",
    "system_diagrams",
    "strengths_weaknesses",
    "relevance_to_ATv6",
]
DEFAULT_PUBLISH_TARGETS = ["research/ATv6_control_core_paper.md"]
ALLOWED_ANALYSIS_DEPTHS = {"shallow", "medium", "deep"}


def _slugify_topic(value: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", value.lower()).strip("-")
    slug = re.sub(r"-{2,}", "-", slug)
    return slug or "research-topic"


def _string_list(value: Any) -> list[str]:
    if isinstance(value, list):
        return [str(item).strip() for item in value if str(item).strip()]
    if isinstance(value, str) and value.strip():
        return [value.strip()]
    return []


def _bool_or_default(value: Any, *, default: bool) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in {"1", "true", "yes", "on"}:
            return True
        if lowered in {"0", "false", "no", "off"}:
            return False
    return default


def infer_research_job_type(payload: Mapping[str, Any]) -> str:
    metadata = payload.get("metadata")
    if isinstance(metadata, Mapping):
        candidate = str(metadata.get("jobType", "") or "").strip().lower()
        if candidate:
            return candidate
    candidate = str(payload.get("jobType", "") or "").strip().lower()
    if candidate:
        return candidate
    tags = {
        str(tag).strip().lower()
        for tag in payload.get("tags", [])
        if str(tag).strip()
    }
    if "research" in tags:
        return RESEARCH_JOB_TYPE
    return "build"


def is_research_job(payload: Mapping[str, Any]) -> bool:
    return infer_research_job_type(payload) == RESEARCH_JOB_TYPE


def build_research_metadata(
    payload: Mapping[str, Any],
    *,
    default_topic: str,
    default_sources: list[str] | None = None,
    default_expected_outputs: list[str] | None = None,
    default_diagram_required: bool = True,
    default_publish_targets: list[str] | None = None,
) -> dict[str, Any]:
    incoming = payload.get("metadata")
    metadata = dict(incoming) if isinstance(incoming, Mapping) else {}

    topic = (
        str(payload.get("topic") or "").strip()
        or str(payload.get("researchTopic") or "").strip()
        or str(metadata.get("researchTopic") or "").strip()
        or _slugify_topic(default_topic)
    )
    sources = (
        _string_list(payload.get("sources"))
        or _string_list(metadata.get("sources"))
        or list(default_sources or [])
    )
    expected_outputs = (
        _string_list(payload.get("expectedOutputs"))
        or _string_list(metadata.get("expectedOutputs"))
        or list(default_expected_outputs or DEFAULT_EXPECTED_OUTPUTS)
    )
    analysis_depth = (
        str(payload.get("analysisDepth") or "").strip().lower()
        or str(metadata.get("analysisDepth") or "").strip().lower()
        or DEFAULT_ANALYSIS_DEPTH
    )
    if analysis_depth not in ALLOWED_ANALYSIS_DEPTHS:
        analysis_depth = DEFAULT_ANALYSIS_DEPTH

    diagram_required = _bool_or_default(
        payload.get("diagramRequired", metadata.get("diagramRequired")),
        default=default_diagram_required,
    )
    publish_targets = (
        _string_list(payload.get("publishTargets"))
        or _string_list(metadata.get("publishTargets"))
        or list(default_publish_targets or DEFAULT_PUBLISH_TARGETS)
    )

    metadata.update(
        {
            "jobType": RESEARCH_JOB_TYPE,
            "workflowName": RESEARCH_WORKFLOW_NAME,
            "poolLane": RESEARCH_POOL_LANE,
            "researchTopic": topic,
            "sources": sources,
            "expectedOutputs": expected_outputs,
            "analysisDepth": analysis_depth,
            "diagramRequired": diagram_required,
            "publishTargets": publish_targets,
        }
    )
    return metadata


def resolve_workflow_name(payload: Mapping[str, Any]) -> str:
    metadata = payload.get("metadata")
    if isinstance(metadata, Mapping):
        workflow_name = str(metadata.get("workflowName", "") or "").strip()
        if workflow_name:
            return workflow_name
    if is_research_job(payload):
        return RESEARCH_WORKFLOW_NAME
    return "execute_pool_task"

