from workflows import migrate_collect_sprints_to_supabase as module


def test_create_dependency_edges_resolves_titles_and_job_ids(monkeypatch):
    recorded: list[tuple[str, str]] = []

    monkeypatch.setattr(
        module,
        "create_coordination_job_dependency",
        lambda **kwargs: recorded.append((kwargs["job_id"], kwargs["depends_on_job_id"])) or True,
    )

    created = module._create_dependency_edges(
        [
            {
                "job_id": "pt-parent",
                "title": "Parent Job",
                "metadata": {"dependsOn": []},
            },
            {
                "job_id": "pt-child-a",
                "title": "Child Job A",
                "metadata": {"dependsOn": ["Parent Job"]},
            },
            {
                "job_id": "pt-child-b",
                "title": "Child Job B",
                "metadata": {"dependsOn": ["pt-parent"]},
            },
        ]
    )

    assert created == 2
    assert recorded == [
        ("pt-child-a", "pt-parent"),
        ("pt-child-b", "pt-parent"),
    ]
