from __future__ import annotations

import logging
import os
import re
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List
from urllib.parse import urlparse


REPO_BASE_BRANCH = os.getenv("REPO_BASE_BRANCH", "main")
GIT_USER_NAME = os.getenv("HATCHET_GIT_USER_NAME", "Hatchet Worker")
GIT_USER_EMAIL = os.getenv("HATCHET_GIT_USER_EMAIL", "hatchet@local")
HATCHET_REPO_REMOTE_URL = os.getenv("HATCHET_REPO_REMOTE_URL", "").strip()
DEFAULT_REMOTE_REPO_URL = os.getenv("REPO_URL", "https://github.com/KenyBoi/AlgoTrendy-v6.git")
DEFAULT_WORKSPACE_ROOT = Path(tempfile.gettempdir()) / "hatchet-workspaces"
DEFAULT_PROTECTED_DEPLOY_ROOTS = () if os.name == "nt" else (Path("/opt/algotrendy"),)
DEFAULT_GIT_PUSH_RETRY_ATTEMPTS = 2
LOGGER = logging.getLogger(__name__)


def _run_command(
    cmd: List[str],
    *,
    cwd: Path | None = None,
    timeout: int = 120,
    check: bool = True,
) -> subprocess.CompletedProcess[str]:
    result = subprocess.run(
        cmd,
        cwd=str(cwd) if cwd else None,
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    if check and result.returncode != 0:
        stderr = result.stderr.strip() or result.stdout.strip() or "unknown error"
        raise RuntimeError(f"{' '.join(cmd)} failed: {stderr}")
    return result


def _slugify(value: str, *, max_length: int = 48) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", value.lower()).strip("-")
    slug = re.sub(r"-{2,}", "-", slug)
    return slug[:max_length] or "task"


def _looks_like_remote_url(value: str) -> bool:
    candidate = (value or "").strip()
    if not candidate:
        return False
    if re.match(r"^[a-z][a-z0-9+.-]*://", candidate, re.IGNORECASE):
        return True
    return candidate.startswith("git@") or candidate.startswith("ssh://")


def _read_origin_url(repo_dir: Path) -> str | None:
    git_dir = repo_dir / ".git"
    if not (repo_dir.exists() and (git_dir.exists() or repo_dir.name.endswith(".git"))):
        return None
    try:
        result = _run_command(
            ["git", "remote", "get-url", "origin"],
            cwd=repo_dir,
            check=False,
        )
    except Exception:
        return None
    origin = (result.stdout or "").strip()
    return origin or None


def _resolve_push_remote(repo_url: str, repo_source: Path) -> str | None:
    if HATCHET_REPO_REMOTE_URL:
        return HATCHET_REPO_REMOTE_URL

    if _looks_like_remote_url(repo_url):
        return repo_url

    if repo_source.exists():
        source_origin = _read_origin_url(repo_source)
        if source_origin and _looks_like_remote_url(source_origin):
            return source_origin

    env_repo_url = os.getenv("REPO_URL", "").strip()
    if _looks_like_remote_url(env_repo_url):
        return env_repo_url

    return None


def _extract_github_repo(remote_url: str | None) -> str | None:
    if not remote_url:
        return None
    match = re.search(r"github\.com[:/](?P<repo>[^/]+/[^/.]+)(?:\.git)?$", remote_url)
    if match:
        return match.group("repo")
    return None


def _extract_pr_number(pr_url: str | None) -> int | None:
    if not pr_url:
        return None
    parsed = urlparse(pr_url)
    parts = [part for part in parsed.path.split("/") if part]
    if len(parts) < 4 or parts[-2] != "pull":
        return None
    try:
        return int(parts[-1])
    except ValueError:
        return None


def _normalize_origin_remote(repo_dir: Path, remote_url: str | None) -> None:
    if not remote_url:
        return

    current_origin = _read_origin_url(repo_dir)
    if current_origin == remote_url:
        return

    _run_command(["git", "remote", "set-url", "origin", remote_url], cwd=repo_dir)


def _normalize_origin_push_compatibility(repo_dir: Path) -> None:
    for key in ("remote.origin.mirror", "remote.origin.push", "push.default", "remote.origin.pushurl"):
        _run_command(
            ["git", "config", "--unset-all", key],
            cwd=repo_dir,
            check=False,
        )


def _is_mirror_refspec_conflict_error(message: str) -> bool:
    return "--mirror can't be combined with refspecs" in message


def _is_non_fast_forward_push_error(message: str) -> bool:
    lowered = message.lower()
    return "non-fast-forward" in lowered or "failed to push some refs" in lowered


def _make_retry_branch_name(branch: str) -> str:
    return f"{branch}-r{time.time_ns() % 10_000_000_000}"


def _push_branch_for_task(repo_dir: Path, branch: str, *, timeout: int, max_attempts: int) -> str:
    current_branch = branch
    for attempt in range(max_attempts):
        try:
            _run_command(["git", "push", "-u", "origin", current_branch], cwd=repo_dir, timeout=timeout)
            return current_branch
        except RuntimeError as exc:
            message = str(exc).lower()
            if _is_mirror_refspec_conflict_error(message):
                if attempt >= max_attempts - 1:
                    raise
                _normalize_origin_push_compatibility(repo_dir)
                continue
            if _is_non_fast_forward_push_error(message):
                if attempt >= max_attempts - 1:
                    raise
                current_branch = _make_retry_branch_name(branch)
                _run_command(["git", "checkout", "-B", current_branch], cwd=repo_dir, timeout=timeout)
                continue
            raise
    raise RuntimeError(f"Failed to push branch {branch}")


def _path_is_relative_to(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
        return True
    except ValueError:
        return False


def _resolve_local_path(value: str | Path) -> Path:
    return Path(value).expanduser().resolve(strict=False)


def _configured_protected_deploy_roots() -> tuple[Path, ...]:
    raw_roots = os.getenv("HATCHET_PROTECTED_DEPLOY_ROOTS", "").strip()
    if not raw_roots:
        return tuple(_resolve_local_path(root) for root in DEFAULT_PROTECTED_DEPLOY_ROOTS)

    roots: list[Path] = []
    for item in re.split(rf"[{re.escape(os.pathsep)},]", raw_roots):
        candidate = item.strip()
        if candidate:
            roots.append(_resolve_local_path(candidate))
    return tuple(roots)


def _configured_workspace_root() -> Path:
    configured = os.getenv("HATCHET_WORKSPACE_ROOT", "").strip()
    workspace_root = _resolve_local_path(configured) if configured else _resolve_local_path(DEFAULT_WORKSPACE_ROOT)
    for protected_root in _configured_protected_deploy_roots():
        if _path_is_relative_to(workspace_root, protected_root):
            raise RuntimeError(
                f"HATCHET_WORKSPACE_ROOT {workspace_root} is inside protected deploy root {protected_root}"
            )
    workspace_root.mkdir(parents=True, exist_ok=True)
    return workspace_root


def _validate_local_repo_source(repo_source: Path) -> None:
    resolved_source = _resolve_local_path(repo_source)
    for protected_root in _configured_protected_deploy_roots():
        if _path_is_relative_to(resolved_source, protected_root):
            raise RuntimeError(
                "Refusing to clone from protected deploy root "
                f"{protected_root}. Point HATCHET_REPO_SOURCE at a dedicated mirror or use REPO_URL."
            )


def resolve_task_repo_source(default_remote: str | None = None) -> str:
    explicit_source = os.getenv("HATCHET_REPO_SOURCE", "").strip()
    if explicit_source:
        return explicit_source

    remote_source = (
        os.getenv("HATCHET_REPO_REMOTE_URL", "").strip()
        or os.getenv("REPO_URL", "").strip()
        or default_remote
        or DEFAULT_REMOTE_REPO_URL
    )
    if remote_source:
        return remote_source

    raise RuntimeError(
        "Hatchet repo source is not configured. Set HATCHET_REPO_SOURCE or REPO_URL explicitly."
    )


def prepare_task_workspace(
    repo_url: str,
    task_id: str,
    task_title: str,
    *,
    base_branch: str | None = None,
) -> Dict[str, Any]:
    base_branch = base_branch or REPO_BASE_BRANCH
    workspace_root = _configured_workspace_root()
    repo_dir = Path(tempfile.mkdtemp(prefix=f"hatchet-{task_id[:16]}-", dir=str(workspace_root)))
    branch = f"hatchet/{task_id}-{_slugify(task_title)}"
    repo_source = Path(repo_url).expanduser()
    push_remote = _resolve_push_remote(repo_url, repo_source)

    try:
        if repo_source.exists():
            _validate_local_repo_source(repo_source)
            clone_cmd = [
                "git",
                "clone",
                "--no-hardlinks",
                "--branch",
                base_branch,
                str(repo_source),
                str(repo_dir),
            ]
        else:
            clone_cmd = [
                "git",
                "clone",
                "--depth",
                "1",
                "--branch",
                base_branch,
                repo_url,
                str(repo_dir),
            ]

        _run_command(clone_cmd, timeout=180)
        _normalize_origin_remote(repo_dir, push_remote)
        _run_command(["git", "checkout", "-b", branch], cwd=repo_dir)
        _run_command(["git", "config", "user.name", GIT_USER_NAME], cwd=repo_dir)
        _run_command(["git", "config", "user.email", GIT_USER_EMAIL], cwd=repo_dir)
        base_sha = _run_command(["git", "rev-parse", "HEAD"], cwd=repo_dir).stdout.strip()
        return {
            "repo_dir": repo_dir,
            "branch": branch,
            "base_branch": base_branch,
            "base_sha": base_sha,
            "push_remote": push_remote,
            "workspace_root": workspace_root,
        }
    except Exception:
        shutil.rmtree(repo_dir, ignore_errors=True)
        raise


def summarize_workspace_changes(repo_dir: Path, base_sha: str) -> Dict[str, Any]:
    worktree_status = _run_command(
        ["git", "status", "--porcelain"],
        cwd=repo_dir,
        check=False,
    ).stdout.splitlines()
    worktree_files = {
        (line[3:] if len(line) > 3 else line).strip()
        for line in worktree_status
        if line.strip()
    }

    head_sha = _run_command(["git", "rev-parse", "HEAD"], cwd=repo_dir).stdout.strip()
    committed_files = set()
    if head_sha != base_sha:
        committed_output = _run_command(
            ["git", "diff", "--name-only", f"{base_sha}..HEAD"],
            cwd=repo_dir,
            check=False,
        ).stdout.splitlines()
        committed_files = {line.strip() for line in committed_output if line.strip()}

    changed_files = sorted(worktree_files | committed_files)
    return {
        "base_sha": base_sha,
        "head_sha": head_sha,
        "has_worktree_changes": bool(worktree_files),
        "has_commits": head_sha != base_sha,
        "changed_files": changed_files,
    }


def finalize_task_workspace(
    repo_dir: Path,
    *,
    branch: str,
    base_branch: str,
    base_sha: str,
    task_id: str,
    task_title: str,
    task_output: str,
    push_remote: str | None = None,
    create_pr: bool = True,
) -> Dict[str, Any]:
    changes = summarize_workspace_changes(repo_dir, base_sha)
    if not changes["changed_files"]:
        raise RuntimeError("agent run completed without any file changes")

    if changes["has_worktree_changes"]:
        _run_command(["git", "add", "-A"], cwd=repo_dir)
        commit_subject = f"feat(hatchet): {task_id} {task_title[:72]}".strip()
        _run_command(["git", "commit", "-m", commit_subject], cwd=repo_dir, timeout=180)
        changes = summarize_workspace_changes(repo_dir, base_sha)

    if not changes["changed_files"]:
        raise RuntimeError("agent run did not produce a committed diff")

    _normalize_origin_remote(repo_dir, push_remote)
    branch = _push_branch_for_task(
        repo_dir,
        branch,
        timeout=180,
        max_attempts=DEFAULT_GIT_PUSH_RETRY_ATTEMPTS,
    )

    pr_url = None
    pr_error = None
    repo_slug = _extract_github_repo(push_remote or _read_origin_url(repo_dir))
    if create_pr and repo_slug:
        if repo_slug:
            _run_command(["gh", "repo", "set-default", repo_slug], cwd=repo_dir, check=False)
        body_lines = [
            f"## Hatchet Task `{task_id}`",
            "",
            f"**Title**: {task_title}",
            f"**Base**: `{base_branch}`",
            "",
            "### Changed Files",
            *[f"- `{path}`" for path in changes["changed_files"][:100]],
        ]
        excerpt = task_output.strip()
        if excerpt:
            body_lines.extend(
                [
                    "",
                    "### Worker Summary",
                    "",
                    excerpt[:4000],
                ]
            )

        with tempfile.NamedTemporaryFile(
            mode="w",
            suffix=".md",
            delete=False,
            encoding="utf-8",
        ) as handle:
            handle.write("\n".join(body_lines))
            body_file = Path(handle.name)

        try:
            pr_title = f"feat(hatchet): {task_id} {task_title[:72]}".strip()
            try:
                pr_result = _run_command(
                    [
                        "gh",
                        "pr",
                        "create",
                        "--title",
                        pr_title,
                        "--body-file",
                        str(body_file),
                        "--base",
                        base_branch,
                        "--head",
                        branch,
                    ],
                    cwd=repo_dir,
                    timeout=60,
                )
                pr_url = pr_result.stdout.strip() or None
            except RuntimeError as exc:
                pr_error = str(exc)
                LOGGER.warning("PR creation failed after successful push for %s: %s", branch, pr_error)
        finally:
            body_file.unlink(missing_ok=True)

    return {
        "branch": branch,
        "base_branch": base_branch,
        "commit_sha": changes["head_sha"],
        "changed_files": changes["changed_files"],
        "pr_url": pr_url,
        "pr_number": _extract_pr_number(pr_url),
        "pr_head_ref": branch,
        "pr_base_ref": base_branch,
        "repo_slug": repo_slug,
        "pr_error": pr_error,
    }


def cleanup_task_workspace(repo_dir: Path | None) -> None:
    if repo_dir is None:
        return
    shutil.rmtree(repo_dir, ignore_errors=True)
