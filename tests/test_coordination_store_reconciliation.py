from __future__ import annotations

from workflows import coordination_store as store


def test_infer_dependency_resolution_policy_defaults_to_completed_for_docs_only_job() -> None:
    policy = store.infer_coordination_dependency_resolution_policy(
        {
            "metadata": {
                "dependsOn": ["job-docs-root"],
                "fileScope": ["docs/specs/example.md"],
            }
        }
    )

    assert policy == "completed"


def test_promote_coordination_jobs_waits_for_merged_dependencies(monkeypatch) -> None:
    blocked_job = {
        "job_id": "job-dependent",
        "status": "blocked",
        "metadata": {
            "dependsOn": ["job-upstream"],
            "fileScope": ["workflows/reconciler.py"],
            "dependencyResolutionPolicy": "merged",
        },
    }
    upstream_job = {
        "job_id": "job-upstream",
        "status": "completed",
        "metadata": {
            "reconciliationState": "pending",
        },
    }
    updated: list[tuple[str, dict]] = []
    events: list[dict] = []

    monkeypatch.setattr(
        store,
        "_list_coordination_job_dependencies",
        lambda **kwargs: [{"job_id": "job-dependent", "depends_on_job_id": "job-upstream"}],
    )

    def fake_get_job(job_id: str):
        if job_id == "job-dependent":
            return blocked_job
        if job_id == "job-upstream":
            return upstream_job
        return None

    monkeypatch.setattr(store, "get_coordination_job", fake_get_job)
    monkeypatch.setattr(
        store,
        "update_coordination_job",
        lambda job_id, payload: updated.append((job_id, payload)) or True,
    )
    monkeypatch.setattr(
        store,
        "create_coordination_job_event",
        lambda **kwargs: events.append(kwargs) or True,
    )

    assert store.promote_coordination_jobs_with_resolved_dependencies("job-upstream") == []
    assert updated == []
    assert events == []

    upstream_job["metadata"]["reconciliationState"] = "merged"

    assert store.promote_coordination_jobs_with_resolved_dependencies("job-upstream") == [
        "job-dependent"
    ]
    assert updated[0][0] == "job-dependent"
    assert updated[0][1]["status"] == "ready"
    assert updated[0][1]["metadata"]["dependencyResolutionPolicy"] == "merged"
