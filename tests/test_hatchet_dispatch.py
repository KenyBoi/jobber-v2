from __future__ import annotations

import importlib
import sys
import types


def _load_module():
    fake_hatchet_sdk = types.ModuleType("hatchet_sdk")

    class FakeRuns:
        def __init__(self) -> None:
            self.created: list[dict] = []

        def create(self, workflow_name, input, additional_metadata):
            self.created.append(
                {
                    "workflow_name": workflow_name,
                    "input": input,
                    "additional_metadata": additional_metadata,
                }
            )
            run_id = f"run-{len(self.created)}"
            return types.SimpleNamespace(
                run=types.SimpleNamespace(metadata=types.SimpleNamespace(id=run_id))
            )

    class FakeHatchet:
        def __init__(self) -> None:
            self.runs = FakeRuns()

    fake_hatchet_sdk.Hatchet = FakeHatchet
    sys.modules["hatchet_sdk"] = fake_hatchet_sdk
    sys.modules.pop("workflows.hatchet_dispatch", None)
    module = importlib.import_module("workflows.hatchet_dispatch")
    return importlib.reload(module)


def test_hatchet_dispatch_hydrates_token_from_env_file(monkeypatch, tmp_path):
    env_file = tmp_path / ".env.hatchet"
    env_file.write_text("HATCHET_CLIENT_TOKEN=from-file-token\n", encoding="utf-8")
    monkeypatch.delenv("HATCHET_CLIENT_TOKEN", raising=False)
    monkeypatch.setenv("HATCHET_ENV_FILE", str(env_file))

    module = _load_module()

    assert module.os.environ["HATCHET_CLIENT_TOKEN"] == "from-file-token"


def test_hatchet_dispatch_env_file_overrides_stale_shell_token(monkeypatch, tmp_path):
    env_file = tmp_path / ".env.hatchet"
    env_file.write_text("HATCHET_CLIENT_TOKEN=from-file-token\n", encoding="utf-8")
    monkeypatch.setenv("HATCHET_CLIENT_TOKEN", "stale-shell-token")
    monkeypatch.setenv("HATCHET_ENV_FILE", str(env_file))

    module = _load_module()

    assert module.os.environ["HATCHET_CLIENT_TOKEN"] == "from-file-token"


def test_dispatch_canonical_pool_queues_ready_jobs_and_dispatches(monkeypatch):
    module = _load_module()
    dispatched_client = module._make_client()
    queued_events: list[dict] = []
    updated_jobs: list[tuple[str, dict]] = []
    dispatch_updates: list[tuple[int, dict]] = []

    monkeypatch.setattr(module, "_require_rag_backend_ready", lambda: None)
    monkeypatch.setattr(module, "coordination_store_available", lambda: True)
    monkeypatch.setattr(module, "_make_client", lambda: dispatched_client)
    monkeypatch.setattr(
        module,
        "list_coordination_jobs_by_status",
        lambda statuses, active_sprint_ids=None: [
            {"job_id": "job-queued", "priority": "A", "created_at": "2026-03-08T01:00:00+00:00"}
        ] if statuses == ["queued"] else [],
    )
    monkeypatch.setattr(
        module,
        "list_ready_coordination_jobs",
        lambda active_sprint_ids=None: [
            {"job_id": "job-ready", "priority": "B", "created_at": "2026-03-08T02:00:00+00:00"}
        ],
    )
    monkeypatch.setattr(
        module,
        "create_coordination_dispatch_run",
        lambda **kwargs: {"dispatch_run_id": 77, **kwargs},
    )
    monkeypatch.setattr(
        module,
        "transition_coordination_job_status",
        lambda job_id, **kwargs: {"job_id": job_id, "status": "queued", "priority": "B"},
    )
    monkeypatch.setattr(
        module,
        "create_coordination_job_event",
        lambda **kwargs: queued_events.append(kwargs) or True,
    )
    monkeypatch.setattr(
        module,
        "update_coordination_job",
        lambda job_id, updates: updated_jobs.append((job_id, updates)) or True,
    )
    monkeypatch.setattr(
        module,
        "update_coordination_dispatch_run",
        lambda dispatch_run_id, updates: dispatch_updates.append((dispatch_run_id, updates)) or True,
    )

    result = module.dispatch_canonical_pool(max_tasks=5, sprint_id="spr-1", source="poolpu")

    assert result["dispatch_run_id"] == 77
    assert result["count"] == 2
    assert [item["task_id"] for item in result["dispatched"]] == ["job-queued", "job-ready"]
    assert [item["workflow_name"] for item in dispatched_client.runs.created] == [
        "execute_pool_task",
        "execute_pool_task",
    ]
    assert updated_jobs[0][0] == "job-queued"
    assert updated_jobs[1][0] == "job-ready"
    assert any(event["event_type"] == "queued" and event["job_id"] == "job-ready" for event in queued_events)
    assert any(event["event_type"] == "dispatched" and event["job_id"] == "job-queued" for event in queued_events)
    assert any(event["event_type"] == "dispatched" and event["job_id"] == "job-ready" for event in queued_events)
    assert dispatch_updates == [
        (
            77,
            {
                "status": "completed",
                "payload": {
                    "queuedCount": 2,
                    "dispatched": [
                        {"task_id": "job-queued", "run_id": "run-1"},
                        {"task_id": "job-ready", "run_id": "run-2"},
                    ],
                    "dispatchedCount": 2,
                    "errors": [],
                    "errorCount": 0,
                },
            },
        )
    ]


def test_dispatch_canonical_pool_returns_empty_when_no_jobs(monkeypatch):
    module = _load_module()

    monkeypatch.setattr(module, "_require_rag_backend_ready", lambda: None)
    monkeypatch.setattr(module, "coordination_store_available", lambda: True)
    monkeypatch.setattr(module, "list_coordination_jobs_by_status", lambda statuses, active_sprint_ids=None: [])
    monkeypatch.setattr(module, "list_ready_coordination_jobs", lambda active_sprint_ids=None: [])

    result = module.dispatch_canonical_pool(max_tasks=10, sprint_id=None, source="dispatch")

    assert result == {
        "dispatch_run_id": None,
        "sprint_id": None,
        "queued_count": 0,
        "dispatched": [],
        "count": 0,
        "errors": [],
    }


def test_dispatch_canonical_pool_captures_hatchet_api_errors(monkeypatch):
    module = _load_module()

    class FakeApiError(RuntimeError):
        def __init__(self, message: str, status: int) -> None:
            super().__init__(message)
            self.status = status

    class BrokenRuns:
        def create(self, workflow_name, input, additional_metadata):
            raise FakeApiError("workflow missing", 404)

    class BrokenHatchet:
        def __init__(self) -> None:
            self.runs = BrokenRuns()

    queued_events: list[dict] = []
    dispatch_updates: list[tuple[int, dict]] = []

    monkeypatch.setattr(module, "_require_rag_backend_ready", lambda: None)
    monkeypatch.setattr(module, "HatchetApiException", FakeApiError)
    monkeypatch.setattr(module, "coordination_store_available", lambda: True)
    monkeypatch.setattr(module, "_make_client", BrokenHatchet)
    monkeypatch.setattr(module, "list_coordination_jobs_by_status", lambda statuses, active_sprint_ids=None: [])
    monkeypatch.setattr(
        module,
        "list_ready_coordination_jobs",
        lambda active_sprint_ids=None: [
            {"job_id": "job-ready", "priority": "B", "created_at": "2026-03-08T02:00:00+00:00"}
        ],
    )
    monkeypatch.setattr(
        module,
        "create_coordination_dispatch_run",
        lambda **kwargs: {"dispatch_run_id": 88, **kwargs},
    )
    monkeypatch.setattr(
        module,
        "transition_coordination_job_status",
        lambda job_id, **kwargs: {"job_id": job_id, "status": "queued", "priority": "B"},
    )
    monkeypatch.setattr(
        module,
        "create_coordination_job_event",
        lambda **kwargs: queued_events.append(kwargs) or True,
    )
    monkeypatch.setattr(module, "update_coordination_job", lambda job_id, updates: True)
    monkeypatch.setattr(
        module,
        "update_coordination_dispatch_run",
        lambda dispatch_run_id, updates: dispatch_updates.append((dispatch_run_id, updates)) or True,
    )

    result = module.dispatch_canonical_pool(max_tasks=2, sprint_id=None, source="dispatch")

    assert result["dispatch_run_id"] == 88
    assert result["count"] == 0
    assert result["errors"] == [
        {
            "task_id": "job-ready",
            "error": "Hatchet API error (404): workflow missing",
        }
    ]
    assert any(event["event_type"] == "dispatch_failed" for event in queued_events)
    assert dispatch_updates == [
        (
            88,
            {
                "status": "failed",
                "payload": {
                    "queuedCount": 1,
                    "dispatched": [],
                    "dispatchedCount": 0,
                    "errors": [
                        {
                            "task_id": "job-ready",
                            "error": "Hatchet API error (404): workflow missing",
                        }
                    ],
                    "errorCount": 1,
                },
            },
        )
    ]


def test_dispatch_canonical_pool_routes_research_jobs_to_research_pipeline(monkeypatch):
    module = _load_module()
    dispatched_client = module._make_client()

    monkeypatch.setattr(module, "_require_rag_backend_ready", lambda: None)
    monkeypatch.setattr(module, "coordination_store_available", lambda: True)
    monkeypatch.setattr(module, "_make_client", lambda: dispatched_client)
    monkeypatch.setattr(module, "list_coordination_jobs_by_status", lambda statuses, active_sprint_ids=None: [])
    monkeypatch.setattr(
        module,
        "list_ready_coordination_jobs",
        lambda active_sprint_ids=None: [
            {
                "job_id": "job-research",
                "priority": "A",
                "created_at": "2026-03-08T03:00:00+00:00",
                "metadata": {
                    "jobType": "research",
                    "workflowName": "research_pipeline",
                    "tags": ["research"],
                },
            }
        ],
    )
    monkeypatch.setattr(
        module,
        "create_coordination_dispatch_run",
        lambda **kwargs: {"dispatch_run_id": 91, **kwargs},
    )
    monkeypatch.setattr(
        module,
        "transition_coordination_job_status",
        lambda job_id, **kwargs: {
            "job_id": job_id,
            "status": "queued",
            "priority": "A",
            "metadata": {
                "jobType": "research",
                "workflowName": "research_pipeline",
                "tags": ["research"],
            },
        },
    )
    monkeypatch.setattr(module, "create_coordination_job_event", lambda **kwargs: True)
    monkeypatch.setattr(module, "update_coordination_job", lambda job_id, updates: True)
    monkeypatch.setattr(module, "update_coordination_dispatch_run", lambda dispatch_run_id, updates: True)

    result = module.dispatch_canonical_pool(max_tasks=1, sprint_id=None, source="poolpu")

    assert result["count"] == 1
    assert dispatched_client.runs.created[0]["workflow_name"] == "research_pipeline"
    assert dispatched_client.runs.created[0]["additional_metadata"]["workflowName"] == "research_pipeline"
