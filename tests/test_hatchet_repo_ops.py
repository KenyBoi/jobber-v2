from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from workflows.hatchet_repo_ops import (
    _extract_pr_number,
    _read_origin_url,
    cleanup_task_workspace,
    finalize_task_workspace,
    prepare_task_workspace,
    resolve_task_repo_source,
)


def _run(cmd: list[str], cwd: Path | None = None) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        cmd,
        cwd=str(cwd) if cwd else None,
        check=True,
        capture_output=True,
        text=True,
    )


@pytest.fixture
def git_remote(tmp_path: Path) -> Path:
    remote = tmp_path / "remote.git"
    _run(["git", "init", "--bare", str(remote)])

    seed = tmp_path / "seed"
    seed.mkdir()
    _run(["git", "init"], cwd=seed)
    _run(["git", "config", "user.name", "Test User"], cwd=seed)
    _run(["git", "config", "user.email", "test@example.com"], cwd=seed)
    _run(["git", "checkout", "-b", "main"], cwd=seed)
    (seed / "README.md").write_text("seed\n", encoding="utf-8")
    _run(["git", "add", "README.md"], cwd=seed)
    _run(["git", "commit", "-m", "seed"], cwd=seed)
    _run(["git", "remote", "add", "origin", str(remote)], cwd=seed)
    _run(["git", "push", "-u", "origin", "main"], cwd=seed)
    return remote


def test_finalize_task_workspace_pushes_branch_without_pr(git_remote: Path) -> None:
    workspace = prepare_task_workspace(str(git_remote), "pt-123", "Fix branch flow", base_branch="main")
    repo_dir = workspace["repo_dir"]

    try:
        readme = repo_dir / "README.md"
        readme.write_text("seed\npatched\n", encoding="utf-8")

        result = finalize_task_workspace(
            repo_dir,
            branch=workspace["branch"],
            base_branch=workspace["base_branch"],
            base_sha=workspace["base_sha"],
            task_id="pt-123",
            task_title="Fix branch flow",
            task_output="updated README",
            create_pr=False,
        )

        assert result["branch"].startswith("hatchet/pt-123-")
        assert result["pr_url"] is None
        assert "README.md" in result["changed_files"]

        remote_head = _run(
            ["git", f"--git-dir={git_remote}", "rev-parse", "--verify", f"refs/heads/{result['branch']}"]
        ).stdout.strip()
        assert remote_head == result["commit_sha"]
    finally:
        cleanup_task_workspace(repo_dir)


def test_finalize_task_workspace_fails_without_changes(git_remote: Path) -> None:
    workspace = prepare_task_workspace(str(git_remote), "pt-456", "No-op task", base_branch="main")
    repo_dir = workspace["repo_dir"]

    try:
        with pytest.raises(RuntimeError, match="without any file changes"):
            finalize_task_workspace(
                repo_dir,
                branch=workspace["branch"],
                base_branch=workspace["base_branch"],
                base_sha=workspace["base_sha"],
                task_id="pt-456",
                task_title="No-op task",
                task_output="no changes",
                create_pr=False,
            )
    finally:
        cleanup_task_workspace(repo_dir)


def test_prepare_task_workspace_normalizes_local_source_origin_to_github(tmp_path: Path) -> None:
    source = tmp_path / "source"
    source.mkdir()
    _run(["git", "init"], cwd=source)
    _run(["git", "config", "user.name", "Test User"], cwd=source)
    _run(["git", "config", "user.email", "test@example.com"], cwd=source)
    _run(["git", "checkout", "-b", "main"], cwd=source)
    (source / "README.md").write_text("seed\n", encoding="utf-8")
    _run(["git", "add", "README.md"], cwd=source)
    _run(["git", "commit", "-m", "seed"], cwd=source)
    _run(
        ["git", "remote", "add", "origin", "https://github.com/KenyBoi/AlgoTrendy-v6.git"],
        cwd=source,
    )

    workspace = prepare_task_workspace(str(source), "pt-789", "Normalize origin", base_branch="main")
    repo_dir = workspace["repo_dir"]

    try:
        assert workspace["push_remote"] == "https://github.com/KenyBoi/AlgoTrendy-v6.git"
        assert _read_origin_url(repo_dir) == "https://github.com/KenyBoi/AlgoTrendy-v6.git"
    finally:
        cleanup_task_workspace(repo_dir)


def test_prepare_task_workspace_uses_configured_workspace_root(
    git_remote: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    workspace_root = tmp_path / "hatchet-workspaces"
    monkeypatch.setenv("HATCHET_WORKSPACE_ROOT", str(workspace_root))

    workspace = prepare_task_workspace(str(git_remote), "pt-900", "Custom workspace root", base_branch="main")
    repo_dir = workspace["repo_dir"]

    try:
        assert repo_dir.parent == workspace_root
        assert workspace["workspace_root"] == workspace_root
    finally:
        cleanup_task_workspace(repo_dir)


def test_prepare_task_workspace_rejects_protected_deploy_root_source(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    protected_root = tmp_path / "deploy-root"
    source = protected_root / "source"
    source.mkdir(parents=True)
    _run(["git", "init"], cwd=source)
    _run(["git", "config", "user.name", "Test User"], cwd=source)
    _run(["git", "config", "user.email", "test@example.com"], cwd=source)
    _run(["git", "checkout", "-b", "main"], cwd=source)
    (source / "README.md").write_text("seed\n", encoding="utf-8")
    _run(["git", "add", "README.md"], cwd=source)
    _run(["git", "commit", "-m", "seed"], cwd=source)

    monkeypatch.setenv("HATCHET_PROTECTED_DEPLOY_ROOTS", str(protected_root))

    with pytest.raises(RuntimeError, match="protected deploy root"):
        prepare_task_workspace(str(source), "pt-901", "Protected source", base_branch="main")


def test_resolve_task_repo_source_prefers_explicit_source(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HATCHET_REPO_SOURCE", "/srv/git/algotrendy.git")
    monkeypatch.setenv("REPO_URL", "https://example.invalid/repo.git")

    assert resolve_task_repo_source("https://fallback.invalid/repo.git") == "/srv/git/algotrendy.git"


def test_resolve_task_repo_source_falls_back_to_remote(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("HATCHET_REPO_SOURCE", raising=False)
    monkeypatch.setenv("REPO_URL", "https://example.invalid/repo.git")

    assert resolve_task_repo_source("") == "https://example.invalid/repo.git"


def test_extract_pr_number_from_github_pull_url() -> None:
    assert _extract_pr_number("https://github.com/KenyBoi/AlgoTrendy-v6/pull/94") == 94
    assert _extract_pr_number("https://github.com/KenyBoi/AlgoTrendy-v6/pull/not-a-number") is None
    assert _extract_pr_number(None) is None
