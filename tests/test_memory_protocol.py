from __future__ import annotations

import importlib.util
import sys
from pathlib import Path


def _load_module():
    module_path = Path(__file__).resolve().parents[1] / "workflows" / "memory_protocol.py"
    spec = importlib.util.spec_from_file_location("memory_protocol", module_path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_save_memory_writes_note_and_records_prompt_run(tmp_path, monkeypatch):
    module = _load_module()
    module.LOCAL_MEMORY_ROOT = tmp_path / ".codex" / "memories"
    env_path = tmp_path / ".env.mem0"
    env_path.write_text("MEM0_API_KEY=test-key\n", encoding="utf-8")

    captured: dict[str, list] = {"mem0": [], "runs": []}
    monkeypatch.setattr(module, "render_prompt", lambda **kwargs: object())
    monkeypatch.setattr(
        module,
        "record_prompt_run",
        lambda rendered, **kwargs: captured["runs"].append(kwargs) or "prun-test1234",
    )
    monkeypatch.setattr(
        module.prompt_registry_module,
        "_store_mem0_summary",
        lambda **kwargs: captured["mem0"].append(kwargs) or True,
    )

    request = module.MemorySaveRequest(
        title="Dirty Worktree Cleanup",
        summary="Inventory the dirty tree before cleanup.",
        next_action="Submit the cleanup packet to /build.",
        evidence_refs=["docs/specs/dirty-worktree-cleanup/DIRTY_WORKTREE_CLEANUP_BUILD_PLAN.md#L1"],
        follow_up_jobs=["job-dirty-worktree-inventory-20260308"],
        mem0_env_path=env_path,
    )

    result = module.save_memory(request)

    assert result.mem0_saved is True
    assert result.supabase_run_id == "prun-test1234"
    assert Path(result.local_memory_path).exists()
    assert captured["mem0"][0]["user_id"] == "algotrendy-v6"
    assert any(ref.startswith("prompt_run:") for ref in result.location_refs)


def test_save_memory_reports_failures_when_mem0_or_prompt_run_missing(tmp_path, monkeypatch):
    module = _load_module()
    module.LOCAL_MEMORY_ROOT = tmp_path / ".codex" / "memories"
    monkeypatch.delenv("MEM0_API_KEY", raising=False)
    monkeypatch.setattr(module, "_resolve_mem0_env", lambda explicit_path: None)
    monkeypatch.setattr(
        module.prompt_registry_module,
        "_store_mem0_summary",
        lambda **kwargs: False,
    )
    monkeypatch.setattr(
        module,
        "render_prompt",
        lambda **kwargs: (_ for _ in ()).throw(module.PromptRegistryError("missing /memory binding")),
    )

    request = module.MemorySaveRequest(
        title="Interrupted Work",
        summary="Need to preserve current state.",
    )
    result = module.save_memory(request)

    assert result.mem0_saved is False
    assert result.supabase_run_id is None
    assert Path(result.local_memory_path).exists()
    assert any("MEM0_API_KEY unavailable" in failure for failure in result.failures)
    assert any("Prompt registry error" in failure for failure in result.failures)
