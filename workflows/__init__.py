"""
Workflow package marker for AlgoTrendy v6.

This package intentionally avoids eager imports. Some workflow modules depend on
optional runtime packages such as ``temporalio`` that are not installed in
every execution environment, including the Hatchet-only worker used for
``collect_todos``. Import concrete submodules directly when possible:

    from workflows.collect_workflow import collect_todos

Legacy package-level exports are preserved through lazy resolution so callers
that import symbols from ``workflows`` continue to work without forcing the
entire workflow stack to load at package import time.
"""

from __future__ import annotations

from importlib import import_module
from types import ModuleType
from typing import Dict, Tuple

_LAZY_EXPORTS: Dict[str, Tuple[str, str | None]] = {
    # Common submodules used by tests and utility scripts.
    "collect_workflow": ("collect_workflow", None),
    "coordination_store": ("coordination_store", None),
    "migrate_collect_sprints_to_supabase": ("migrate_collect_sprints_to_supabase", None),
    # Stretch Review
    "StretchReviewWorkflow": ("stretch_review_workflow", "StretchReviewWorkflow"),
    "StretchReviewInput": ("stretch_review_workflow", "StretchReviewInput"),
    "StretchReviewOutput": ("stretch_review_workflow", "StretchReviewOutput"),
    "create_stretch_review_schedules": ("stretch_review_schedule", "create_stretch_review_schedules"),
    "RTH_SCHEDULE_ID": ("stretch_review_schedule", "RTH_SCHEDULE_ID"),
    "GLOBEX_SCHEDULE_ID": ("stretch_review_schedule", "GLOBEX_SCHEDULE_ID"),
    # Agent Profile Management
    "AgentProfileWorkflow": ("agent_profile_manager", "AgentProfileWorkflow"),
    "AgentProfile": ("agent_profile_manager", "AgentProfile"),
    "discover_agent_profiles": ("agent_profile_manager", "discover_agent_profiles"),
    "migrate_all_profiles": ("agent_profile_manager", "migrate_all_profiles"),
    "get_agent_prompt": ("agent_profile_manager", "get_agent_prompt"),
    "create_agent_registry": ("agent_profile_manager", "create_agent_registry"),
    # Agent Datasets
    "AgentDatasetWorkflow": ("agent_profile_datasets", "AgentDatasetWorkflow"),
    "DATASETS": ("agent_profile_datasets", "DATASETS"),
    "create_datasets": ("agent_profile_datasets", "create_datasets"),
    "populate_datasets_from_registry": ("agent_profile_datasets", "populate_datasets_from_registry"),
    "add_custom_test_case": ("agent_profile_datasets", "add_custom_test_case"),
    "run_evaluation": ("agent_profile_datasets", "run_evaluation"),
    # Hardened Pipeline
    "HardenedPipelineWorkflow": ("hardened_pipeline", "HardenedPipelineWorkflow"),
    "PipelineInput": ("pipeline_types", "PipelineInput"),
    "PipelineStatus": ("pipeline_types", "PipelineStatus"),
    "PipelinePlan": ("pipeline_types", "PipelinePlan"),
    "SprintManifest": ("pipeline_types", "SprintManifest"),
    "ClaimReceipt": ("pipeline_types", "ClaimReceipt"),
    "TaskResult": ("pipeline_types", "TaskResult"),
    "ReviewVerdict": ("pipeline_types", "ReviewVerdict"),
    "SprintSummary": ("pipeline_types", "SprintSummary"),
    "HardenedPipelineConfig": ("pipeline_config", "HardenedPipelineConfig"),
    "get_default_config": ("pipeline_config", "get_default_config"),
    # Agent Dispatch
    "AgentDispatchWorkflow": ("agent_dispatch_workflow", "AgentDispatchWorkflow"),
    "AgentDispatchInput": ("agent_dispatch_workflow", "AgentDispatchInput"),
    "AgentDispatchResult": ("agent_dispatch_workflow", "AgentDispatchResult"),
    "create_dispatch_input": ("agent_dispatch_workflow", "create_dispatch_input"),
    "select_specialist_agent": ("dispatch_activities", "select_specialist_agent"),
    "create_remediation_task": ("dispatch_activities", "create_remediation_task"),
    "wait_for_agent_completion": ("dispatch_activities", "wait_for_agent_completion"),
    "rescore_hub": ("dispatch_activities", "rescore_hub"),
    "get_all_agent_mappings": ("dispatch_activities", "get_all_agent_mappings"),
    "get_agents_for_hub": ("dispatch_activities", "get_agents_for_hub"),
    "get_dimensions_for_agent": ("dispatch_activities", "get_dimensions_for_agent"),
}

__all__ = sorted(_LAZY_EXPORTS)


def __getattr__(name: str):
    if name not in _LAZY_EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

    module_name, attr_name = _LAZY_EXPORTS[name]
    module = import_module(f".{module_name}", __name__)
    value = module if attr_name is None else getattr(module, attr_name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(_LAZY_EXPORTS))
