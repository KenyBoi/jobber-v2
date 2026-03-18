from workflows.post_job_audit import run_post_job_audit


def _task(**metadata):
    return {
        "title": "Fix Bybit paper deployment",
        "metadata": metadata,
    }


def test_post_job_audit_passes_with_pr_and_scoped_changes():
    result = run_post_job_audit(
        task_id="pt-1",
        task=_task(
            fileScope=["bybit_data_access.py"],
            acceptanceCriteria=["Remove fixed balance fallback"],
        ),
        output="Implemented the requested fix with verified repo-visible changes." * 10,
        pr_metadata={
            "pr_url": "https://github.com/example/repo/pull/1",
            "commit_sha": "abc123",
            "changed_files": ["bybit_data_access.py"],
        },
    )

    assert result["status"] == "completed"
    assert result["reason"] == "audit-passed"


def test_post_job_audit_fails_without_pr_metadata():
    result = run_post_job_audit(
        task_id="pt-2",
        task=_task(fileScope=["workflows/hatchet_worker.py"]),
        output="Implemented the requested fix with verified repo-visible changes." * 10,
        pr_metadata=None,
    )

    assert result["status"] == "audit_failed"
    assert result["reason"] == "missing-pr-metadata"


def test_post_job_audit_fails_when_changed_files_miss_scope():
    result = run_post_job_audit(
        task_id="pt-3",
        task=_task(fileScope=["workflows/hatchet_worker.py"]),
        output="Implemented the requested fix with verified repo-visible changes." * 10,
        pr_metadata={
            "pr_url": "https://github.com/example/repo/pull/2",
            "commit_sha": "def456",
            "changed_files": ["docs/README.md"],
        },
    )

    assert result["status"] == "audit_failed"
    assert result["reason"] == "changed-files-outside-scope"


def test_post_job_audit_needs_review_for_no_change_summary():
    result = run_post_job_audit(
        task_id="pt-4",
        task=_task(fileScope=["bybit_data_access.py"]),
        output=("Verified this was already fixed in the codebase; no code changes were needed. " * 8),
        pr_metadata={
            "pr_url": "https://github.com/example/repo/pull/3",
            "commit_sha": "ghi789",
            "changed_files": ["bybit_data_access.py"],
        },
    )

    assert result["status"] == "needs_review"
    assert result["reason"] == "summary-claims-no-change"


def test_post_job_audit_allows_unknown_error_handling_summary_when_scope_matches():
    result = run_post_job_audit(
        task_id="pt-5",
        task=_task(fileScope=["brokers/ninjatrader/error_codes.py"]),
        output=(
            "Implemented the NinjaTrader error classification module with explicit handling for "
            "transient, data, and infrastructure failures. The summary also documents how "
            "unknown error codes fail closed without widening scope or skipping validation. "
        ),
        pr_metadata={
            "pr_url": "https://github.com/example/repo/pull/5",
            "commit_sha": "jkl012",
            "changed_files": ["brokers/ninjatrader/error_codes.py"],
        },
    )

    assert result["status"] == "completed"
    assert result["reason"] == "audit-passed"
