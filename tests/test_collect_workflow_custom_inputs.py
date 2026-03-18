from pathlib import Path

from workflows import collect_workflow


def test_collect_todos_uses_explicit_build_ideas_path(monkeypatch, tmp_path: Path):
    custom_build_ideas = tmp_path / "custom_build_ideas.md"
    custom_build_ideas.write_text(
        "# Custom\n\n## ⭐ A — This Week\n\n- [ ] **Custom item** — Explicit input path. [pending]\n",
        encoding="utf-8",
    )

    recorded = {}

    def fake_coordination_store_available():
        return True

    def fake_create_coordination_sprint(**kwargs):
        recorded["sprint"] = kwargs
        return True

    def fake_create_coordination_job(**kwargs):
        recorded.setdefault("jobs", []).append(kwargs)
        return True

    monkeypatch.setattr(collect_workflow, "coordination_store_available", fake_coordination_store_available)
    monkeypatch.setattr(collect_workflow, "create_coordination_sprint", fake_create_coordination_sprint)
    monkeypatch.setattr(collect_workflow, "create_coordination_job", fake_create_coordination_job)
    monkeypatch.chdir(tmp_path)

    result = collect_workflow.collect_todos(
        {
            "build_ideas_path": str(custom_build_ideas),
            "source_label": "discovery-admin",
            "sprint_name": "custom-collect",
        }
    )

    assert result["status"] == "complete"
    assert recorded["sprint"]["metadata"]["buildIdeasPath"] == str(custom_build_ideas)
    assert recorded["sprint"]["metadata"]["sourceLabel"] == "discovery-admin"
    assert (
        recorded["sprint"]["metadata"]["laneFamily"]
        == f"collect::discovery-admin::{custom_build_ideas.resolve().as_posix().lower()}"
    )
    assert recorded["jobs"][0]["metadata"]["source"] == "discovery-admin"
