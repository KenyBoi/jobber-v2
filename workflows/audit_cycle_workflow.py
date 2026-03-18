"""Workflow entry for the hourly audit cycle schedule."""

from __future__ import annotations

from datetime import timedelta
from typing import Dict

from temporalio import workflow

from workflows.audit_cycle_activities import append_audit_to_build_ideas


@workflow.defn(name="AuditCycleWorkflow")
class AuditCycleWorkflow:
    @workflow.run
    async def run(self, context: str = "") -> Dict[str, str]:
        result = await workflow.execute_activity(
            append_audit_to_build_ideas,
            context,
            start_to_close_timeout=timedelta(minutes=10),
            schedule_to_close_timeout=timedelta(minutes=20),
        )
        return result
