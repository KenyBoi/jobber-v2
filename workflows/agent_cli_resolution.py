from __future__ import annotations

import os
import shutil
from pathlib import Path
from typing import Iterable


def _windows_npm_shim_candidates(cli_name: str) -> list[str]:
    appdata = os.environ.get("APPDATA", "").strip()
    if not appdata:
        return []

    base = Path(appdata) / "npm"
    return [
        str(base / f"{cli_name}.cmd"),
        str(base / f"{cli_name}.exe"),
        str(base / cli_name),
    ]


def resolve_cli_reference(raw_value: str) -> str | None:
    candidate = raw_value.strip()
    if not candidate:
        return None

    path_candidate = Path(candidate)
    if path_candidate.exists():
        return str(path_candidate)

    which_candidate = shutil.which(candidate)
    if which_candidate and "WindowsApps" not in which_candidate:
        return which_candidate

    if os.name == "nt":
        for shim in _windows_npm_shim_candidates(candidate):
            if Path(shim).exists():
                return shim

    if which_candidate:
        return which_candidate

    return candidate


def resolve_agent_cli(preferred_order: Iterable[str], fallback: str) -> str:
    explicit_path = resolve_cli_reference(os.environ.get("AGENT_CLI_PATH", ""))
    if explicit_path:
        return explicit_path

    env_override = resolve_cli_reference(os.environ.get("AGENT_CLI", ""))
    if env_override:
        return env_override

    for cli_name in preferred_order:
        resolved = resolve_cli_reference(cli_name)
        if resolved and resolved != cli_name:
            return resolved

    return fallback
