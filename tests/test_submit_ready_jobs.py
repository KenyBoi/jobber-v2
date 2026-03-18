from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path


def _load_module():
    script_path = Path(__file__).resolve().parents[1] / "tools" / "submit_ready_jobs.py"
    spec = importlib.util.spec_from_file_location("submit_ready_jobs", script_path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_submit_ready_jobs_writes_canonical_sprint_jobs_and_dependencies(tmp_path):
    module = _load_module()

    manifest_path = tmp_path / "ready_jobs.json"
    manifest_path.write_text(
        json.dumps(
            [
                {
                    "title": "First canonical job",
                    "description": "First job description",
                    "input": "Do the first thing",
                    "fileScope": ["workflows/example.py"],
                    "priority": 2,
                    "estimatedComplexity": "medium",
                    "tags": ["backend"],
                    "metadata": {
                        "requiredSkills": ["python"],
                        "preferredDomain": "backend",
                        "evidenceRefs": ["workflows/example.py#L10"],
                    },
                },
                {
                    "title": "Second canonical job",
                    "description": "Second job description",
                    "input": "Do the second thing",
                    "fileScope": ["workflows/example.py"],
                    "priority": 2,
                    "estimatedComplexity": "medium",
                    "dependsOn": ["First canonical job"],
                    "tags": ["backend"],
                    "metadata": {
                        "requiredSkills": ["python"],
                        "preferredDomain": "backend",
                        "evidenceRefs": ["workflows/example.py#L22"],
                    },
                },
            ],
            indent=2,
        ),
        encoding="utf-8",
    )

    recorded: dict[str, list] = {
        "sprints": [],
        "jobs": [],
        "events": [],
        "dependencies": [],
    }

    module.coordination_store_available = lambda: True
    module.create_coordination_sprint = lambda **kwargs: recorded["sprints"].append(kwargs) or True
    module.create_coordination_job = lambda **kwargs: recorded["jobs"].append(kwargs) or True
    module.create_coordination_job_event = lambda **kwargs: recorded["events"].append(kwargs) or True
    module.create_coordination_job_dependency = (
        lambda **kwargs: recorded["dependencies"].append(kwargs) or True
    )
    module.get_coordination_job = lambda job_id: {"job_id": job_id}
    module._build_sprint_id = lambda: "spr-test1234"

    result = module.submit_ready_jobs(
        manifest_path=manifest_path,
        sprint_name="Canonical Test Sprint",
        sprint_description="Supabase-first submitter test",
        created_by="pytest",
    )

    assert result.sprint_id == "spr-test1234"
    assert len(recorded["sprints"]) == 1
    assert len(recorded["jobs"]) == 2
    assert len(recorded["events"]) == 2
    assert len(recorded["dependencies"]) == 1

    first_job = recorded["jobs"][0]
    second_job = recorded["jobs"][1]
    assert first_job["status"] == "ready"
    assert second_job["status"] == "blocked"
    assert first_job["metadata"]["canonicalBackend"] == "supabase"
    assert first_job["metadata"]["dependencyResolutionPolicy"] == "completed"
    assert second_job["metadata"]["dependsOn"] == ["First canonical job"]
    assert second_job["metadata"]["dependencyResolutionPolicy"] == "merged"


def test_submit_ready_jobs_accepts_research_manifest_and_sets_workflow(tmp_path):
    module = _load_module()

    manifest_path = tmp_path / "research_jobs.json"
    manifest_path.write_text(
        json.dumps(
            [
                {
                    "jobType": "research",
                    "title": "Observability platform architecture",
                    "description": "Research monitoring platforms for ATv6.",
                    "input": "Analyze Grafana, Prometheus, Datadog, and OpenTelemetry architectures.",
                    "fileScope": [],
                    "priority": 2,
                    "estimatedComplexity": "medium",
                    "sources": ["grafana", "prometheus", "datadog", "opentelemetry"],
                    "expectedOutputs": [
                        "architecture_patterns",
                        "system_diagrams",
                        "strengths_weaknesses",
                        "relevance_to_ATv6",
                    ],
                    "analysisDepth": "deep",
                    "diagramRequired": True,
                    "metadata": {
                        "researchTopic": "observability-platforms",
                        "requiredSkills": ["system-architecture", "distributed-systems"],
                        "preferredDomain": "architecture",
                        "evidenceRefs": ["docs/specs/observability.md#L1"],
                    },
                }
            ],
            indent=2,
        ),
        encoding="utf-8",
    )

    recorded: dict[str, list] = {
        "sprints": [],
        "jobs": [],
        "events": [],
    }

    module.coordination_store_available = lambda: True
    module.create_coordination_sprint = lambda **kwargs: recorded["sprints"].append(kwargs) or True
    module.create_coordination_job = lambda **kwargs: recorded["jobs"].append(kwargs) or True
    module.create_coordination_job_event = lambda **kwargs: recorded["events"].append(kwargs) or True
    module.create_coordination_job_dependency = lambda **kwargs: True
    module.get_coordination_job = lambda job_id: {"job_id": job_id}
    module._build_sprint_id = lambda: "spr-research123"

    result = module.submit_ready_jobs(
        manifest_path=manifest_path,
        sprint_name="Research Sprint",
        sprint_description="Research workflow submission",
        created_by="pytest",
    )

    assert result.sprint_id == "spr-research123"
    assert len(recorded["jobs"]) == 1
    created_job = recorded["jobs"][0]
    assert created_job["status"] == "ready"
    assert created_job["metadata"]["jobType"] == "research"
    assert created_job["metadata"]["workflowName"] == "research_pipeline"
    assert created_job["metadata"]["poolLane"] == "research_ready_pool"
    assert created_job["metadata"]["publishTargets"] == [
        "research/ATv6_control_core_paper.md"
    ]


def test_submit_ready_jobs_rejects_obsolete_manifest(tmp_path):
    module = _load_module()

    manifest_path = tmp_path / "obsolete_ready_jobs.json"
    manifest_path.write_text(
        json.dumps(
            [
                {
                    "title": "Obsolete packet",
                    "description": "Should never submit",
                    "input": "Do not run this packet",
                    "fileScope": ["workflows/example.py"],
                    "priority": 2,
                    "estimatedComplexity": "medium",
                    "tags": ["backend"],
                    "metadata": {
                        "requiredSkills": ["python"],
                        "preferredDomain": "backend",
                        "evidenceRefs": ["workflows/example.py#L10"],
                    },
                }
            ],
            indent=2,
        ),
        encoding="utf-8",
    )

    registry_path = tmp_path / "obsolete_registry.json"
    registry_path.write_text(
        json.dumps(
            [
                {
                    "path": manifest_path.resolve().as_posix(),
                    "status": "obsolete",
                    "reason": "old packet replaced by a micro-repair sprint",
                    "replacementManifestPath": "docs/specs/replacement.json",
                    "replacementSprintId": "spr-replacement",
                }
            ],
            indent=2,
        ),
        encoding="utf-8",
    )

    module.OBSOLETE_READY_MANIFEST_REGISTRY = registry_path
    module.coordination_store_available = lambda: True

    try:
        module.submit_ready_jobs(
            manifest_path=manifest_path,
            sprint_name="Should Fail",
            sprint_description="Obsolete packet must be rejected",
            created_by="pytest",
        )
    except ValueError as exc:
        message = str(exc)
    else:
        raise AssertionError("Expected obsolete manifest submission to fail")

    assert "Obsolete ready manifest blocked" in message
    assert "docs/specs/replacement.json" in message
    assert "spr-replacement" in message


def test_submit_ready_jobs_rejects_invalid_manifest_workflow(tmp_path):
    module = _load_module()

    manifest_path = tmp_path / "bad_workflow_jobs.json"
    manifest_path.write_text(
        json.dumps(
            [
                {
                    "title": "Bad workflow job",
                    "description": "This manifest should be rejected",
                    "input": "Try to dispatch to a non-worker workflow",
                    "fileScope": ["workflows/example.py"],
                    "priority": 2,
                    "estimatedComplexity": "medium",
                    "tags": ["backend"],
                    "metadata": {
                        "requiredSkills": ["python"],
                        "preferredDomain": "backend",
                        "evidenceRefs": ["workflows/example.py#L10"],
                        "workflowName": "collect_todos",
                    },
                }
            ],
            indent=2,
        ),
        encoding="utf-8",
    )

    recorded: dict[str, list] = {"sprints": []}
    module.coordination_store_available = lambda: True
    module.create_coordination_sprint = lambda **kwargs: recorded["sprints"].append(kwargs) or True

    try:
        module.submit_ready_jobs(
            manifest_path=manifest_path,
            sprint_name="Should Fail",
            sprint_description="Bad workflow must be rejected",
            created_by="pytest",
        )
    except ValueError as exc:
        message = str(exc)
    else:
        raise AssertionError("Expected invalid workflow manifest submission to fail")

    assert "unsupported workflowName='collect_todos'" in message
    assert recorded["sprints"] == []
