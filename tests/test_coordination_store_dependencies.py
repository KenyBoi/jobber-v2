from workflows import coordination_store


def _extract_filter_value(params: dict[str, str] | None, key: str) -> str | None:
    if not params:
        return None
    raw_value = params.get(key)
    if raw_value is None:
        return None
    if raw_value.startswith("eq."):
        return raw_value[3:]
    return raw_value


def test_promote_coordination_jobs_with_resolved_dependencies_for_completed_parent(monkeypatch):
    dependency_rows = {
        ("child-1", None): [
            {
                "job_id": "child-1",
                "depends_on_job_id": "parent-1",
                "created_at": "2026-03-08T00:00:00+00:00",
            }
        ],
        (None, "parent-1"): [
            {
                "job_id": "child-1",
                "depends_on_job_id": "parent-1",
                "created_at": "2026-03-08T00:00:00+00:00",
            }
        ],
    }

    def fake_postgrest_request(method, table, *, params=None, payload=None, prefer=None):
        assert method == "GET"
        assert table == "coordination_job_dependencies"
        return dependency_rows.get(
            (_extract_filter_value(params, "job_id"), _extract_filter_value(params, "depends_on_job_id")),
            [],
        )

    jobs = {
        "child-1": {"job_id": "child-1", "status": "blocked", "metadata": {"source": "/build"}},
        "parent-1": {"job_id": "parent-1", "status": "completed", "metadata": {}},
    }
    updates: list[tuple[str, dict]] = []
    events: list[dict] = []

    monkeypatch.setattr(coordination_store, "_postgrest_request", fake_postgrest_request)
    monkeypatch.setattr(coordination_store, "get_coordination_job", jobs.get)
    monkeypatch.setattr(
        coordination_store,
        "update_coordination_job",
        lambda job_id, updates_payload: updates.append((job_id, updates_payload)) or True,
    )
    monkeypatch.setattr(
        coordination_store,
        "create_coordination_job_event",
        lambda **kwargs: events.append(kwargs) or True,
    )
    monkeypatch.setattr(coordination_store, "_utc_now", lambda: "2026-03-08T12:00:00+00:00")

    promoted = coordination_store.promote_coordination_jobs_with_resolved_dependencies("parent-1")

    assert promoted == ["child-1"]
    assert updates == [
        (
            "child-1",
            {
                "status": "ready",
                "metadata": {
                    "source": "/build",
                    "unblockedAt": "2026-03-08T12:00:00+00:00",
                    "unblockedBy": "coordination-dependency-resolver",
                    "resolvedDependencyIds": ["parent-1"],
                    "dependencyResolutionPolicy": "completed",
                    "resolvedFromJobId": "parent-1",
                },
            },
        )
    ]
    assert events == [
        {
            "job_id": "child-1",
            "event_type": "dependencies_resolved",
            "actor": "coordination-dependency-resolver",
            "payload": {
                "readyAt": "2026-03-08T12:00:00+00:00",
                "resolvedDependencyIds": ["parent-1"],
                "dependencyResolutionPolicy": "completed",
                "resolvedFromJobId": "parent-1",
            },
        }
    ]


def test_promote_coordination_jobs_with_resolved_dependencies_scans_blocked_jobs(monkeypatch):
    dependency_rows = {
        ("child-ready", None): [
            {
                "job_id": "child-ready",
                "depends_on_job_id": "parent-complete",
                "created_at": "2026-03-08T00:00:00+00:00",
            }
        ],
        ("child-waiting", None): [
            {
                "job_id": "child-waiting",
                "depends_on_job_id": "parent-pending",
                "created_at": "2026-03-08T00:00:00+00:00",
            }
        ],
    }

    def fake_postgrest_request(method, table, *, params=None, payload=None, prefer=None):
        assert method == "GET"
        assert table == "coordination_job_dependencies"
        return dependency_rows.get(
            (_extract_filter_value(params, "job_id"), _extract_filter_value(params, "depends_on_job_id")),
            [],
        )

    jobs = {
        "child-ready": {"job_id": "child-ready", "status": "blocked", "metadata": {}},
        "child-waiting": {"job_id": "child-waiting", "status": "blocked", "metadata": {}},
        "child-no-deps": {"job_id": "child-no-deps", "status": "blocked", "metadata": {}},
        "parent-complete": {"job_id": "parent-complete", "status": "completed", "metadata": {}},
        "parent-pending": {"job_id": "parent-pending", "status": "in_progress", "metadata": {}},
    }
    updates: list[tuple[str, dict]] = []

    monkeypatch.setattr(coordination_store, "_postgrest_request", fake_postgrest_request)
    monkeypatch.setattr(coordination_store, "get_coordination_job", jobs.get)
    monkeypatch.setattr(
        coordination_store,
        "list_coordination_jobs_by_status",
        lambda statuses: [jobs["child-ready"], jobs["child-waiting"], jobs["child-no-deps"]],
    )
    monkeypatch.setattr(
        coordination_store,
        "update_coordination_job",
        lambda job_id, updates_payload: updates.append((job_id, updates_payload)) or True,
    )
    monkeypatch.setattr(
        coordination_store,
        "create_coordination_job_event",
        lambda **kwargs: True,
    )
    monkeypatch.setattr(coordination_store, "_utc_now", lambda: "2026-03-08T12:30:00+00:00")

    promoted = coordination_store.promote_coordination_jobs_with_resolved_dependencies()

    assert promoted == ["child-ready"]
    assert updates == [
        (
            "child-ready",
            {
                "status": "ready",
                "metadata": {
                    "unblockedAt": "2026-03-08T12:30:00+00:00",
                    "unblockedBy": "coordination-dependency-resolver",
                    "resolvedDependencyIds": ["parent-complete"],
                    "dependencyResolutionPolicy": "completed",
                },
            },
        )
    ]


def test_update_coordination_job_promotes_dependents_on_completed_status(monkeypatch):
    updates_sent: list[dict] = []
    promoted: list[str] = []

    class FakeTable:
        def update(self, payload):
            updates_sent.append(payload)
            return self

        def eq(self, key, value):
            assert key == "job_id"
            assert value == "parent-1"
            return self

        def execute(self):
            return object()

    class FakeClient:
        def table(self, name):
            assert name == "coordination_jobs"
            return FakeTable()

    monkeypatch.setattr(coordination_store, "get_supabase_client", lambda: FakeClient())
    monkeypatch.setattr(
        coordination_store,
        "get_coordination_job",
        lambda job_id: {"job_id": job_id, "status": "awaiting_audit", "metadata": {"source": "/build"}},
    )
    monkeypatch.setattr(coordination_store, "_utc_now", lambda: "2026-03-08T13:00:00+00:00")
    monkeypatch.setattr(
        coordination_store,
        "promote_coordination_jobs_with_resolved_dependencies",
        lambda completed_job_id=None: promoted.append(completed_job_id) or ["child-1"],
    )

    success = coordination_store.update_coordination_job(
        "parent-1",
        {
            "status": "completed",
            "metadata": {"completedAt": "2026-03-08T13:00:00+00:00"},
        },
    )

    assert success is True
    assert updates_sent == [
        {
            "status": "completed",
            "metadata": {
                "source": "/build",
                "completedAt": "2026-03-08T13:00:00+00:00",
            },
            "updated_at": "2026-03-08T13:00:00+00:00",
        }
    ]
    assert promoted == ["parent-1"]


def test_update_coordination_job_defers_promotion_until_merge_for_merged_policy(monkeypatch):
    updates_sent: list[dict] = []
    promoted: list[str] = []

    class FakeTable:
        def update(self, payload):
            updates_sent.append(payload)
            return self

        def eq(self, key, value):
            assert key == "job_id"
            assert value == "parent-merged"
            return self

        def execute(self):
            return object()

    class FakeClient:
        def table(self, name):
            assert name == "coordination_jobs"
            return FakeTable()

    monkeypatch.setattr(coordination_store, "get_supabase_client", lambda: FakeClient())
    monkeypatch.setattr(
        coordination_store,
        "get_coordination_job",
        lambda job_id: {"job_id": job_id, "status": "awaiting_audit", "metadata": {"source": "/build"}},
    )
    monkeypatch.setattr(coordination_store, "_utc_now", lambda: "2026-03-08T14:00:00+00:00")
    monkeypatch.setattr(
        coordination_store,
        "promote_coordination_jobs_with_resolved_dependencies",
        lambda completed_job_id=None: promoted.append(completed_job_id) or [],
    )

    success = coordination_store.update_coordination_job(
        "parent-merged",
        {
            "status": "completed",
            "metadata": {
                "completedAt": "2026-03-08T14:00:00+00:00",
                "dependencyResolutionPolicy": "merged",
                "reconciliationState": "pending",
            },
        },
    )

    assert success is True
    assert updates_sent == [
        {
            "status": "completed",
            "metadata": {
                "source": "/build",
                "completedAt": "2026-03-08T14:00:00+00:00",
                "dependencyResolutionPolicy": "merged",
                "reconciliationState": "pending",
            },
            "updated_at": "2026-03-08T14:00:00+00:00",
        }
    ]
    assert promoted == []


def test_update_coordination_job_promotes_when_reconciliation_state_becomes_merged(monkeypatch):
    updates_sent: list[dict] = []
    promoted: list[str] = []

    class FakeTable:
        def update(self, payload):
            updates_sent.append(payload)
            return self

        def eq(self, key, value):
            assert key == "job_id"
            assert value == "parent-merged"
            return self

        def execute(self):
            return object()

    class FakeClient:
        def table(self, name):
            assert name == "coordination_jobs"
            return FakeTable()

    monkeypatch.setattr(coordination_store, "get_supabase_client", lambda: FakeClient())
    monkeypatch.setattr(
        coordination_store,
        "get_coordination_job",
        lambda job_id: {
            "job_id": job_id,
            "status": "completed",
            "metadata": {
                "source": "/build",
                "dependencyResolutionPolicy": "merged",
                "reconciliationState": "pending",
            },
        },
    )
    monkeypatch.setattr(coordination_store, "_utc_now", lambda: "2026-03-08T14:30:00+00:00")
    monkeypatch.setattr(
        coordination_store,
        "promote_coordination_jobs_with_resolved_dependencies",
        lambda completed_job_id=None: promoted.append(completed_job_id) or ["child-merged"],
    )

    success = coordination_store.update_coordination_job(
        "parent-merged",
        {
            "metadata": {
                "reconciliationState": "merged",
                "reconciliationCheckedAt": "2026-03-08T14:30:00+00:00",
            },
        },
    )

    assert success is True
    assert updates_sent == [
        {
            "metadata": {
                "source": "/build",
                "dependencyResolutionPolicy": "merged",
                "reconciliationState": "merged",
                "reconciliationCheckedAt": "2026-03-08T14:30:00+00:00",
            },
            "updated_at": "2026-03-08T14:30:00+00:00",
        }
    ]
    assert promoted == ["parent-merged"]


def test_update_coordination_job_promotes_merged_dependents_when_completed_parent_reconciles(
    monkeypatch,
):
    dependency_rows = {
        ("child-merged", None): [
            {
                "job_id": "child-merged",
                "depends_on_job_id": "parent-completed",
                "created_at": "2026-03-08T00:00:00+00:00",
            }
        ],
        (None, "parent-completed"): [
            {
                "job_id": "child-merged",
                "depends_on_job_id": "parent-completed",
                "created_at": "2026-03-08T00:00:00+00:00",
            }
        ],
    }
    jobs = {
        "parent-completed": {
            "job_id": "parent-completed",
            "status": "completed",
            "metadata": {
                "source": "/build",
                "dependencyResolutionPolicy": "completed",
                "reconciliationState": "pending",
            },
        },
        "child-merged": {
            "job_id": "child-merged",
            "status": "blocked",
            "metadata": {
                "source": "/build",
                "dependencyResolutionPolicy": "merged",
            },
        },
    }
    updates_sent: list[tuple[str, dict]] = []
    events: list[dict] = []

    def fake_postgrest_request(method, table, *, params=None, payload=None, prefer=None):
        assert method == "GET"
        assert table == "coordination_job_dependencies"
        return dependency_rows.get(
            (_extract_filter_value(params, "job_id"), _extract_filter_value(params, "depends_on_job_id")),
            [],
        )

    class FakeTable:
        def __init__(self):
            self._payload = None
            self._job_id = None

        def update(self, payload):
            self._payload = payload
            return self

        def eq(self, key, value):
            assert key == "job_id"
            self._job_id = value
            return self

        def execute(self):
            assert self._job_id is not None
            assert self._payload is not None
            jobs[self._job_id] = {
                **jobs[self._job_id],
                **self._payload,
            }
            updates_sent.append((self._job_id, self._payload))
            return object()

    class FakeClient:
        def table(self, name):
            assert name == "coordination_jobs"
            return FakeTable()

    monkeypatch.setattr(coordination_store, "_postgrest_request", fake_postgrest_request)
    monkeypatch.setattr(coordination_store, "get_supabase_client", lambda: FakeClient())
    monkeypatch.setattr(coordination_store, "get_coordination_job", jobs.get)
    monkeypatch.setattr(
        coordination_store,
        "create_coordination_job_event",
        lambda **kwargs: events.append(kwargs) or True,
    )
    monkeypatch.setattr(coordination_store, "_utc_now", lambda: "2026-03-08T15:00:00+00:00")

    success = coordination_store.update_coordination_job(
        "parent-completed",
        {
            "metadata": {
                "reconciliationState": "merged",
                "reconciliationCheckedAt": "2026-03-08T15:00:00+00:00",
            },
        },
    )

    assert success is True
    assert jobs["parent-completed"]["metadata"]["dependencyResolutionPolicy"] == "completed"
    assert jobs["parent-completed"]["metadata"]["reconciliationState"] == "merged"
    assert jobs["child-merged"]["status"] == "ready"
    assert jobs["child-merged"]["metadata"]["dependencyResolutionPolicy"] == "merged"
    assert jobs["child-merged"]["metadata"]["resolvedDependencyIds"] == ["parent-completed"]
    assert jobs["child-merged"]["metadata"]["resolvedFromJobId"] == "parent-completed"
    assert updates_sent == [
        (
            "parent-completed",
            {
                "metadata": {
                    "source": "/build",
                    "dependencyResolutionPolicy": "completed",
                    "reconciliationState": "merged",
                    "reconciliationCheckedAt": "2026-03-08T15:00:00+00:00",
                },
                "updated_at": "2026-03-08T15:00:00+00:00",
            },
        ),
        (
            "child-merged",
            {
                "status": "ready",
                "metadata": {
                    "source": "/build",
                    "dependencyResolutionPolicy": "merged",
                    "unblockedAt": "2026-03-08T15:00:00+00:00",
                    "unblockedBy": "coordination-dependency-resolver",
                    "resolvedDependencyIds": ["parent-completed"],
                    "resolvedFromJobId": "parent-completed",
                },
                "updated_at": "2026-03-08T15:00:00+00:00",
            },
        ),
    ]
    assert events == [
        {
            "job_id": "child-merged",
            "event_type": "dependencies_resolved",
            "actor": "coordination-dependency-resolver",
            "payload": {
                "readyAt": "2026-03-08T15:00:00+00:00",
                "resolvedDependencyIds": ["parent-completed"],
                "dependencyResolutionPolicy": "merged",
                "resolvedFromJobId": "parent-completed",
            },
        }
    ]


def test_update_coordination_job_does_not_promote_dependents_for_closed_unmerged_reconciliation(
    monkeypatch,
):
    updates_sent: list[dict] = []
    promoted: list[str] = []

    class FakeTable:
        def update(self, payload):
            updates_sent.append(payload)
            return self

        def eq(self, key, value):
            assert key == "job_id"
            assert value == "parent-completed"
            return self

        def execute(self):
            return object()

    class FakeClient:
        def table(self, name):
            assert name == "coordination_jobs"
            return FakeTable()

    monkeypatch.setattr(coordination_store, "get_supabase_client", lambda: FakeClient())
    monkeypatch.setattr(
        coordination_store,
        "get_coordination_job",
        lambda job_id: {
            "job_id": job_id,
            "status": "completed",
            "metadata": {
                "source": "/build",
                "dependencyResolutionPolicy": "completed",
                "reconciliationState": "pending",
            },
        },
    )
    monkeypatch.setattr(coordination_store, "_utc_now", lambda: "2026-03-08T15:30:00+00:00")
    monkeypatch.setattr(
        coordination_store,
        "promote_coordination_jobs_with_resolved_dependencies",
        lambda completed_job_id=None: promoted.append(completed_job_id) or [],
    )

    success = coordination_store.update_coordination_job(
        "parent-completed",
        {
            "metadata": {
                "reconciliationState": "closed_unmerged",
                "reconciliationCheckedAt": "2026-03-08T15:30:00+00:00",
            },
        },
    )

    assert success is True
    assert updates_sent == [
        {
            "metadata": {
                "source": "/build",
                "dependencyResolutionPolicy": "completed",
                "reconciliationState": "closed_unmerged",
                "reconciliationCheckedAt": "2026-03-08T15:30:00+00:00",
            },
            "updated_at": "2026-03-08T15:30:00+00:00",
        }
    ]
    assert promoted == []
