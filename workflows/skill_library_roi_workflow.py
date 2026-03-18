from __future__ import annotations

from datetime import timedelta
from pathlib import Path
from typing import Any, Dict

from temporalio import workflow
from temporalio.common import RetryPolicy

with workflow.unsafe.imports_passed_through():
    from utilities.shared.skill_library import SkillLibraryManager


SKILL_LIBRARY_RETRY_POLICY = RetryPolicy(
    initial_interval=timedelta(seconds=5),
    maximum_interval=timedelta(seconds=30),
    backoff_coefficient=2.0,
    maximum_attempts=3,
)


@workflow.defn
class SkillLibraryRoiWorkflow:
    @workflow.run
    async def run(self, repo_root: str) -> Dict[str, Any]:
        manager = SkillLibraryManager(Path(repo_root))
        result = manager.scan(self_heal=True, promote=True, create_automations=True)
        return {
            "generated_at": result.generated_at,
            "promoted_skills": result.promoted_skills,
            "auto_healed_skills": result.auto_healed_skills,
            "automation_count": len(result.automation_specs),
            "skill_count": len(result.skills),
        }
