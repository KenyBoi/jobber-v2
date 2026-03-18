import asyncio
import importlib
import sys
import types
from datetime import timedelta
from unittest.mock import Mock

import pytest


class DummyContext:
    def __init__(self) -> None:
        self.messages: list[str] = []

    def log(self, message: str) -> None:
        self.messages.append(message)


@pytest.fixture
def hatchet_worker_module(monkeypatch):
    fake_hatchet_sdk = types.ModuleType("hatchet_sdk")

    class FakeHatchet:
        def task(self, *args, **kwargs):
            def decorator(func):
                func._hatchet_task_config = kwargs
                func.run_no_wait = Mock(name=f"{func.__name__}.run_no_wait")
                return func

            return decorator

        def worker(self, *args, **kwargs):
            return types.SimpleNamespace(start=Mock(name="worker.start"))

    fake_hatchet_sdk.Hatchet = FakeHatchet
    fake_hatchet_sdk.Context = object

    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setitem(sys.modules, "hatchet_sdk", fake_hatchet_sdk)
    sys.modules.pop("workflows.hatchet_worker", None)

    module = importlib.import_module("workflows.hatchet_worker")
    return importlib.reload(module)


def test_poll_and_dispatch_is_retired(hatchet_worker_module):
    result = hatchet_worker_module.poll_and_dispatch({}, DummyContext())

    assert result["status"] == "retired"
    assert result["dispatched"] == 0
    assert result["dispatch_owner"] == hatchet_worker_module.POOLBRIDGE_DISPATCH_OWNER
    hatchet_worker_module.execute_pool_task.run_no_wait.assert_not_called()


def test_sync_hatchet_results_is_retired(hatchet_worker_module):
    result = hatchet_worker_module.sync_hatchet_results_task({}, DummyContext())

    assert result["status"] == "retired"
    assert result["dispatched"] == 0
    assert result["dispatch_owner"] == hatchet_worker_module.POOLBRIDGE_DISPATCH_OWNER
    hatchet_worker_module.execute_pool_task.run_no_wait.assert_not_called()


def test_a2a_pool_poller_is_retired(hatchet_worker_module):
    result = hatchet_worker_module.a2a_pool_poller_task({}, DummyContext())

    assert result["status"] == "retired"
    assert result["dispatched"] == 0
    assert result["dispatch_owner"] == hatchet_worker_module.POOLBRIDGE_DISPATCH_OWNER
    hatchet_worker_module.execute_pool_task.run_no_wait.assert_not_called()


def test_collect_todos_task_uses_local_collect_workflow_module(
    hatchet_worker_module, monkeypatch
):
    captured: dict[str, object] = {}
    fake_collect_module = types.ModuleType("collect_workflow")

    def collect_todos(input, ctx):
        captured["input"] = input
        captured["ctx"] = ctx
        return {"status": "complete", "source": "test-double"}

    fake_collect_module.collect_todos = collect_todos
    monkeypatch.setitem(sys.modules, "collect_workflow", fake_collect_module)
    monkeypatch.delitem(sys.modules, "workflows.collect_workflow", raising=False)

    ctx = DummyContext()
    result = hatchet_worker_module.collect_todos_task({"tier": "S"}, ctx)

    assert captured["input"] == {"tier": "S"}
    assert captured["ctx"] is ctx
    assert result == {"status": "complete", "source": "test-double"}


def test_hatchet_worker_env_file_overrides_stale_shell_token(monkeypatch, tmp_path):
    env_file = tmp_path / ".env.hatchet"
    env_file.write_text("HATCHET_CLIENT_TOKEN=from-file-token\n", encoding="utf-8")
    monkeypatch.setenv("HATCHET_CLIENT_TOKEN", "stale-shell-token")
    monkeypatch.setenv("HATCHET_ENV_FILE", str(env_file))

    fake_hatchet_sdk = types.ModuleType("hatchet_sdk")

    class FakeHatchet:
        def task(self, *args, **kwargs):
            def decorator(func):
                func.run_no_wait = Mock(name=f"{func.__name__}.run_no_wait")
                return func

            return decorator

        def worker(self, *args, **kwargs):
            return types.SimpleNamespace(start=Mock(name="worker.start"))

    fake_hatchet_sdk.Hatchet = FakeHatchet
    fake_hatchet_sdk.Context = object
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setitem(sys.modules, "hatchet_sdk", fake_hatchet_sdk)
    sys.modules.pop("workflows.hatchet_worker", None)

    module = importlib.import_module("workflows.hatchet_worker")
    module = importlib.reload(module)

    assert module.os.environ["HATCHET_CLIENT_TOKEN"] == "from-file-token"


def test_execute_pool_task_timeout_has_headroom_over_agent_timeout(hatchet_worker_module):
    execution_timeout = hatchet_worker_module.execute_pool_task._hatchet_task_config[
        "execution_timeout"
    ]

    assert execution_timeout > timedelta(
        seconds=hatchet_worker_module.AGENT_EXECUTION_TIMEOUT
    )
    assert (
        hatchet_worker_module.AGENT_PROFILES["spec-impl"]["timeout"]
        == hatchet_worker_module.AGENT_EXECUTION_TIMEOUT
    )


def test_resolve_agent_defaults_research_jobs_to_research_worker(hatchet_worker_module):
    agent = hatchet_worker_module.resolve_agent(
        {
            "title": "Observability architecture",
            "metadata": {
                "jobType": "research",
                "workflowName": "research_pipeline",
            },
        }
    )

    assert agent["agent_name"] == "research-worker"


def test_build_research_prompt_includes_publish_targets_and_stages(hatchet_worker_module):
    prompt = hatchet_worker_module.build_research_prompt(
        {
            "id": "job-research-1",
            "title": "Observability architecture",
            "description": "Research observability systems relevant to ATv6.",
            "metadata": {
                "researchTopic": "observability-platforms",
                "sources": ["grafana", "prometheus"],
                "expectedOutputs": ["architecture_patterns", "system_diagrams"],
                "publishTargets": ["research/ATv6_control_core_paper.md"],
                "diagramRequired": True,
            },
        },
        hatchet_worker_module.AGENT_PROFILES["research-worker"] | {"agent_name": "research-worker"},
    )

    assert "Research Pipeline Execution" in prompt
    assert "gather_sources" in prompt
    assert "research/ATv6_control_core_paper.md" in prompt
    assert "grafana" in prompt


def test_resolve_enabled_workflows_filters_to_research_worker_lane(
    hatchet_worker_module, monkeypatch
):
    monkeypatch.setenv("HATCHET_ENABLED_WORKFLOWS", "hello,research_pipeline,list_agents")

    workflows, names = hatchet_worker_module._resolve_enabled_workflows()

    assert names == ["hello", "research_pipeline", "list_agents"]
    assert workflows[0] is hatchet_worker_module.hello_task
    assert workflows[1] is hatchet_worker_module.research_pipeline
    assert workflows[2] is hatchet_worker_module.list_agents


def test_invoke_agent_cli_terminates_timed_out_process(
    hatchet_worker_module, monkeypatch, tmp_path
):
    class FakeProcess:
        def __init__(self) -> None:
            self.returncode = None
            self.terminated = False
            self.killed = False
            self.wait_calls = 0

        async def communicate(self, input=None):
            await asyncio.sleep(3600)

        def terminate(self) -> None:
            self.terminated = True
            self.returncode = -15

        def kill(self) -> None:
            self.killed = True
            self.returncode = -9

        async def wait(self):
            self.wait_calls += 1
            return self.returncode

    fake_process = FakeProcess()

    async def fake_create_subprocess_exec(*args, **kwargs):
        return fake_process

    monkeypatch.setattr(
        hatchet_worker_module.asyncio,
        "create_subprocess_exec",
        fake_create_subprocess_exec,
    )

    success, output = asyncio.run(
        hatchet_worker_module.invoke_agent_cli(
            "timeout test",
            timeout=0.01,
            cwd=str(tmp_path),
        )
    )

    assert success is False
    assert output == "Timeout after 0.01s (claude)"
    assert fake_process.terminated is True
    assert fake_process.killed is False
    assert fake_process.wait_calls == 1


def test_invoke_agent_cli_uses_codex_yolo_for_openai_provider(
    hatchet_worker_module, monkeypatch
):
    captured: dict[str, object] = {}

    class FakeProcess:
        def __init__(self) -> None:
            self.returncode = 0

        async def communicate(self, input=None):
            captured["stdin_data"] = input
            return b"ok", b""

    async def fake_create_subprocess_exec(*args, **kwargs):
        captured["args"] = args
        captured["kwargs"] = kwargs
        return FakeProcess()

    monkeypatch.setattr(
        hatchet_worker_module.asyncio,
        "create_subprocess_exec",
        fake_create_subprocess_exec,
    )

    success, output = asyncio.run(
        hatchet_worker_module.invoke_agent_cli(
            "use the new codex protocol",
            timeout=5,
            cwd=".",
            model="gpt-test",
            provider="openai",
        )
    )

    assert success is True
    assert output == "ok"
    assert captured["args"] == (
        "codex",
        "exec",
        "--yolo",
        "--model",
        "gpt-test",
        "-",
    )
    assert captured["stdin_data"] == b"use the new codex protocol"
