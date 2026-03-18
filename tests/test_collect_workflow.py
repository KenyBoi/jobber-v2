from pathlib import Path
import importlib
import json
import sys
import types
import warnings

from workflows import collect_workflow
from workflows import coordination_store
from workflows.collect_workflow import (
    AuditJob,
    _audit_job_matches_tier,
    _get_a2a_data_dir,
    collect_todos,
)


def _make_audit_job(priority: str) -> AuditJob:
    return AuditJob(
        id="job-1",
        title="Test Job",
        status="ready",
        priority=priority,
        preferredDomain="infra",
        requiredSkills=["python"],
        estimatedComplexity="medium",
        context="Test context",
        evidence=["/tmp/evidence.py"],
        acceptanceCriteria=["it works"],
    )


def test_get_a2a_data_dir_uses_explicit_override(monkeypatch, tmp_path):
    override = tmp_path / "a2a-data"
    monkeypatch.setenv("A2A_DATA_DIR", str(override))

    assert _get_a2a_data_dir() == override.resolve()


def test_get_a2a_data_dir_prefers_project_path(monkeypatch, tmp_path):
    monkeypatch.delenv("A2A_DATA_DIR", raising=False)
    monkeypatch.setenv("A2A_BASE", str(tmp_path))
    monkeypatch.setenv("A2A_PROJECT_ID", "algotrendy-v6")
    project_path = tmp_path / "data" / "algotrendy-v6"
    project_path.mkdir(parents=True)

    assert _get_a2a_data_dir() == project_path


def test_audit_job_matches_requested_tier():
    assert _audit_job_matches_tier(_make_audit_job("critical"), "S")
    assert _audit_job_matches_tier(_make_audit_job("high"), "S,A")
    assert not _audit_job_matches_tier(_make_audit_job("medium"), "S,A")


def test_audit_job_to_a2a_task_uses_unified_job_shape():
    task = _make_audit_job("critical").to_a2a_task()

    assert task["priority"] == "S"
    assert task["status"] == "ready"
    assert task["metadata"]["estimatedComplexity"] == "medium"
    assert task["metadata"]["preferredDomain"] == "infra"


class _Ctx:
    def __init__(self) -> None:
        self.messages = []

    def log(self, message: str) -> None:
        self.messages.append(message)


def test_collect_workflow_supports_local_module_import(monkeypatch):
    workflows_dir = Path(__file__).resolve().parents[1] / "workflows"
    sentinel = types.ModuleType("workflows")

    monkeypatch.syspath_prepend(str(workflows_dir))
    monkeypatch.setitem(sys.modules, "workflows", sentinel)
    monkeypatch.delitem(sys.modules, "collect_workflow", raising=False)
    monkeypatch.delitem(sys.modules, "coordination_store", raising=False)
    monkeypatch.delitem(sys.modules, "unified_job_protocol", raising=False)

    module = importlib.import_module("collect_workflow")

    assert module.__name__ == "collect_workflow"
    assert module.create_coordination_job_event.__module__ == "coordination_store"
    assert hasattr(module, "collect_todos")


def test_coordination_store_builds_supabase_client_without_deprecation_warnings(monkeypatch):
    monkeypatch.setenv("SUPABASE_URL", "https://example.supabase.co")
    monkeypatch.setenv("SUPABASE_SERVICE_ROLE_KEY", "test-key")
    monkeypatch.setattr(coordination_store, "_supabase_client", None)
    monkeypatch.setattr(coordination_store, "_supabase_ready", False)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", DeprecationWarning)
        client = coordination_store.get_supabase_client()
        assert client is not None
        client.table("coordination_sprints").select("*").limit(1)

    messages = [str(item.message) for item in caught]
    assert not any("timeout" in message for message in messages)
    assert not any("verify" in message for message in messages)


def test_collect_todos_writes_supabase_first_without_legacy_mirror(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("COLLECT_HOLDING_DIR", str(tmp_path / "holding"))
    (tmp_path / "BUILD_IDEAS.md").write_text(
        "## Do First\n- [ ] **Ship the thing** — make it real [pending]\n",
        encoding="utf-8",
    )

    recorded = {"sprints": [], "jobs": [], "events": []}

    monkeypatch.setattr(collect_workflow, "coordination_store_available", lambda: True)

    def _fake_create_sprint(**kwargs):
        recorded["sprints"].append(kwargs)
        return True

    def _fake_create_job(**kwargs):
        recorded["jobs"].append(kwargs)
        return True

    def _fake_create_event(**kwargs):
        recorded["events"].append(kwargs)
        return True

    monkeypatch.setattr(collect_workflow, "create_coordination_sprint", _fake_create_sprint)
    monkeypatch.setattr(collect_workflow, "create_coordination_job", _fake_create_job)
    monkeypatch.setattr(collect_workflow, "create_coordination_job_event", _fake_create_event)

    result = collect_todos({"tier": "S"}, _Ctx())

    assert result["status"] == "complete"
    assert result["source"] == "supabase"
    assert result["supabase_status"] == "success"
    assert len(recorded["sprints"]) == 1
    assert len(recorded["jobs"]) == 1
    job_payload = recorded["jobs"][0]
    assert job_payload["metadata"]["canonicalBackend"] == "supabase"
    assert job_payload["metadata"]["auditRequired"] is True
    assert job_payload["metadata"]["submissionStage"] == "collect-specialist"
    assert job_payload["metadata"]["delegationPlan"]["auditor"] == "post-job-auditor"
    assert job_payload["metadata"]["acceptanceCriteria"]
    assert [event["event_type"] for event in recorded["events"]] == ["created", "enriched"]
    assert not (tmp_path / "a2a").exists()
    assert not list((tmp_path / "holding").glob("*.json"))


def test_collect_todos_normalizes_research_jobs_for_canonical_lane(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "BUILD_RESEARCH.md").write_text(
        "## Do First\n- [ ] **Observability platform architecture** - Compare Grafana and OpenTelemetry for ATv6 control-core patterns.\n",
        encoding="utf-8",
    )

    recorded = {"sprints": [], "jobs": []}

    monkeypatch.setattr(collect_workflow, "coordination_store_available", lambda: True)
    monkeypatch.setattr(
        collect_workflow,
        "create_coordination_sprint",
        lambda **kwargs: recorded["sprints"].append(kwargs) or True,
    )
    monkeypatch.setattr(
        collect_workflow,
        "create_coordination_job",
        lambda **kwargs: recorded["jobs"].append(kwargs) or True,
    )
    monkeypatch.setattr(collect_workflow, "create_coordination_job_event", lambda **kwargs: True)

    result = collect_todos(
        {
            "job_type": "research",
            "research_sources": ["grafana", "opentelemetry"],
            "research_expected_outputs": ["architecture_patterns", "system_diagrams"],
            "research_publish_targets": ["research/ATv6_control_core_paper.md"],
        },
        _Ctx(),
    )

    assert result["status"] == "complete"
    assert recorded["sprints"][0]["metadata"]["jobType"] == "research"
    research_job = recorded["jobs"][0]
    assert research_job["metadata"]["jobType"] == "research"
    assert research_job["metadata"]["workflowName"] == "research_pipeline"
    assert research_job["metadata"]["poolLane"] == "research_ready_pool"
    assert research_job["metadata"]["requiredSkills"] == [
        "system-architecture",
        "distributed-systems",
    ]
    assert research_job["metadata"]["publishTargets"] == [
        "research/ATv6_control_core_paper.md"
    ]
    assert research_job["metadata"]["fileScope"] == []


def test_collect_todos_infers_file_scope_from_build_ideas_title(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "BUILD_IDEAS.md").write_text(
        "## Do First\n- [ ] **Fix handler in workflows/hatchet_worker.py:100** — tighten audit stage [pending]\n",
        encoding="utf-8",
    )

    recorded = {"jobs": []}
    monkeypatch.setattr(collect_workflow, "coordination_store_available", lambda: True)
    monkeypatch.setattr(collect_workflow, "create_coordination_sprint", lambda **kwargs: True)
    monkeypatch.setattr(
        collect_workflow,
        "create_coordination_job",
        lambda **kwargs: recorded["jobs"].append(kwargs) or True,
    )

    result = collect_todos({"tier": "S"}, _Ctx())

    assert result["status"] == "complete"
    assert recorded["jobs"][0]["metadata"]["fileScope"] == ["workflows/hatchet_worker.py"]


def test_collect_todos_holds_payload_on_partial_supabase_write(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("COLLECT_REQUIRE_SUPABASE", "1")
    monkeypatch.setenv("COLLECT_HOLDING_DIR", str(tmp_path / "holding"))
    (tmp_path / "BUILD_IDEAS.md").write_text(
        "## Do First\n- [ ] **Ship the thing** — make it real [pending]\n",
        encoding="utf-8",
    )

    monkeypatch.setattr(collect_workflow, "coordination_store_available", lambda: True)
    monkeypatch.setattr(collect_workflow, "create_coordination_sprint", lambda **kwargs: True)
    monkeypatch.setattr(collect_workflow, "create_coordination_job", lambda **kwargs: False)

    result = collect_todos({"tier": "S"}, _Ctx())

    assert result["status"] == "held"
    assert result["source"] == "holding-file"
    assert result["supabase_status"] == "partial_failure"
    holding_path = Path(result["holding_path"])
    assert holding_path.exists()
    payload = json.loads(holding_path.read_text(encoding="utf-8"))
    assert payload["supabase_status"] == "partial_failure"


def test_collect_todos_holds_payload_when_supabase_sprint_create_fails(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("COLLECT_REQUIRE_SUPABASE", "1")
    monkeypatch.setenv("COLLECT_HOLDING_DIR", str(tmp_path / "holding"))
    (tmp_path / "BUILD_IDEAS.md").write_text(
        "## Do First\n- [ ] **Ship the thing** — make it real [pending]\n",
        encoding="utf-8",
    )

    monkeypatch.setattr(collect_workflow, "coordination_store_available", lambda: True)
    monkeypatch.setattr(collect_workflow, "create_coordination_sprint", lambda **kwargs: False)

    result = collect_todos({"tier": "S"}, _Ctx())

    assert result["status"] == "held"
    assert result["source"] == "holding-file"
    assert result["supabase_status"] == "sprint_create_failed"
    assert Path(result["holding_path"]).exists()


def test_collect_todos_holds_payload_when_supabase_is_unavailable(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("COLLECT_REQUIRE_SUPABASE", "1")
    monkeypatch.setenv("COLLECT_HOLDING_DIR", str(tmp_path / "holding"))
    (tmp_path / "BUILD_IDEAS.md").write_text(
        "## Do First\n- [ ] **Ship the thing** — make it real [pending]\n",
        encoding="utf-8",
    )

    monkeypatch.setattr(collect_workflow, "coordination_store_available", lambda: False)

    result = collect_todos({"tier": "S"}, _Ctx())

    assert result["status"] == "held"
    assert result["source"] == "holding-file"
    assert result["supabase_status"] == "unavailable"
    assert Path(result["holding_path"]).exists()
