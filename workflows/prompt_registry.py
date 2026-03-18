#!/usr/bin/env python3
"""Canonical prompt registry backed by Supabase coordination tables."""

from __future__ import annotations

import importlib.util
import json
import sys
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Optional

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from workflows.coordination_store import (
    coordination_store_available,
    create_coordination_prompt,
    create_coordination_prompt_binding,
    create_coordination_prompt_run,
    create_coordination_prompt_version,
    get_coordination_prompt,
    get_coordination_prompt_binding,
    get_coordination_prompt_version,
    get_latest_coordination_prompt_version,
)


class PromptRegistryError(RuntimeError):
    """Raised when canonical prompt resolution or rendering cannot proceed."""


@dataclass(frozen=True, slots=True)
class ResolvedPrompt:
    prompt_id: str
    version: int
    provider: str
    binding_key: Optional[str]
    prompt_record: dict[str, Any]
    version_record: dict[str, Any]
    binding_record: Optional[dict[str, Any]]


@dataclass(frozen=True, slots=True)
class RenderedPrompt:
    prompt_id: str
    version: int
    provider: str
    binding_key: Optional[str]
    system_prompt: str
    user_prompt: str
    variables: dict[str, Any]
    mem0_context: str
    metadata: dict[str, Any]


def _load_mem0_module():
    candidate = ROOT / "ai-ml" / "agent_builder" / "mem0_client.py"
    if not candidate.exists():
        return None
    spec = importlib.util.spec_from_file_location("algotrendy_mem0_client", candidate)
    if spec is None or spec.loader is None:
        return None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_mem0_module = _load_mem0_module()


def _recall_mem0_context(query: str, top_k: int = 3, user_id: Optional[str] = None) -> str:
    if _mem0_module is None:
        return ""
    recall_fn = getattr(_mem0_module, "recall_context", None)
    if recall_fn is None:
        return ""
    return str(recall_fn(query=query, top_k=top_k, user_id=user_id) or "")


def _store_mem0_summary(
    *,
    agent_name: str,
    task_id: str,
    summary: str,
    user_id: Optional[str] = None,
) -> bool:
    if _mem0_module is None:
        return False
    store_fn = getattr(_mem0_module, "store_result", None)
    if store_fn is None:
        return False
    return bool(store_fn(agent_name=agent_name, task_id=task_id, summary=summary, user_id=user_id))


class _StrictFormatDict(dict[str, Any]):
    def __missing__(self, key: str) -> Any:
        raise PromptRegistryError(f"Missing required prompt variable: {key}")


def _coerce_mapping(value: Any) -> dict[str, Any]:
    return dict(value) if isinstance(value, Mapping) else {}


def _required_variables(variables_schema: Mapping[str, Any]) -> list[str]:
    required = variables_schema.get("required", [])
    if isinstance(required, list):
        return [str(item) for item in required if str(item).strip()]
    return []


def _apply_provider_overrides(
    *,
    provider: str,
    system_prompt: str,
    user_template: str,
    provider_overrides: Mapping[str, Any],
) -> tuple[str, str, dict[str, Any]]:
    override = _coerce_mapping(provider_overrides.get(provider))
    if not override and provider != "default":
        override = _coerce_mapping(provider_overrides.get("default"))
    metadata = _coerce_mapping(override.get("metadata"))
    resolved_system = str(override.get("system_prompt", system_prompt))
    resolved_user = str(override.get("user_template", user_template))
    system_append = str(override.get("system_append", "")).strip()
    user_append = str(override.get("user_append", "")).strip()
    if system_append:
        resolved_system = f"{resolved_system.rstrip()}\n\n{system_append}"
    if user_append:
        resolved_user = f"{resolved_user.rstrip()}\n\n{user_append}"
    return resolved_system, resolved_user, metadata


def resolve_prompt(
    *,
    prompt_id: Optional[str] = None,
    binding_key: Optional[str] = None,
    provider: str = "default",
    version: Optional[int] = None,
) -> ResolvedPrompt:
    if not coordination_store_available():
        raise PromptRegistryError("Canonical prompt registry unavailable; refusing non-Supabase fallback")

    resolved_prompt_id = prompt_id
    binding_record = None
    if binding_key:
        binding_record = get_coordination_prompt_binding(binding_key=binding_key, provider=provider)
        if binding_record is None and provider != "default":
            binding_record = get_coordination_prompt_binding(binding_key=binding_key, provider="default")
        if binding_record is None:
            raise PromptRegistryError(f"No canonical prompt binding found for {binding_key!r} ({provider})")
        resolved_prompt_id = str(binding_record["prompt_id"])
        if version is None and binding_record.get("prompt_version") is not None:
            version = int(binding_record["prompt_version"])

    if not resolved_prompt_id:
        raise PromptRegistryError("Prompt resolution requires either prompt_id or binding_key")

    prompt_record = get_coordination_prompt(resolved_prompt_id)
    if prompt_record is None:
        raise PromptRegistryError(f"Canonical prompt {resolved_prompt_id!r} not found")

    version_record = (
        get_coordination_prompt_version(prompt_id=resolved_prompt_id, version=version)
        if version is not None
        else get_latest_coordination_prompt_version(resolved_prompt_id)
    )
    if version_record is None:
        raise PromptRegistryError(
            f"Canonical prompt version missing for {resolved_prompt_id!r}"
            + (f" version {version}" if version is not None else "")
        )

    return ResolvedPrompt(
        prompt_id=resolved_prompt_id,
        version=int(version_record["version"]),
        provider=provider,
        binding_key=binding_key,
        prompt_record=prompt_record,
        version_record=version_record,
        binding_record=binding_record,
    )


def render_prompt(
    *,
    prompt_id: Optional[str] = None,
    binding_key: Optional[str] = None,
    provider: str = "default",
    version: Optional[int] = None,
    variables: Optional[Mapping[str, Any]] = None,
    include_mem0: bool = False,
    mem0_query: Optional[str] = None,
    mem0_top_k: int = 3,
    mem0_user_id: Optional[str] = None,
) -> RenderedPrompt:
    resolved = resolve_prompt(
        prompt_id=prompt_id,
        binding_key=binding_key,
        provider=provider,
        version=version,
    )

    version_record = resolved.version_record
    input_variables = dict(variables or {})
    variables_schema = _coerce_mapping(version_record.get("variables_schema"))
    for required_key in _required_variables(variables_schema):
        if required_key not in input_variables:
            raise PromptRegistryError(f"Missing required prompt variable: {required_key}")

    system_prompt, user_template, provider_metadata = _apply_provider_overrides(
        provider=provider,
        system_prompt=str(version_record.get("system_prompt", "")),
        user_template=str(version_record.get("user_template", "")),
        provider_overrides=_coerce_mapping(version_record.get("provider_overrides")),
    )

    try:
        rendered_system = system_prompt.format_map(_StrictFormatDict(input_variables))
        rendered_user = user_template.format_map(_StrictFormatDict(input_variables))
    except ValueError as exc:
        raise PromptRegistryError(f"Prompt rendering failed: {exc}") from exc

    recalled_context = ""
    if include_mem0:
        recall_query = mem0_query or rendered_user
        recalled_context = _recall_mem0_context(
            query=recall_query,
            top_k=mem0_top_k,
            user_id=mem0_user_id,
        )
        if recalled_context:
            rendered_user = f"{recalled_context}\n\n{rendered_user}"

    metadata = {
        "promptName": resolved.prompt_record.get("name"),
        "promptPurpose": resolved.prompt_record.get("purpose"),
        "providerMetadata": provider_metadata,
        "variablesSchema": variables_schema,
        "outputContract": _coerce_mapping(version_record.get("output_contract")),
        "safetyPolicy": _coerce_mapping(version_record.get("safety_policy")),
        "bindingMetadata": _coerce_mapping((resolved.binding_record or {}).get("metadata")),
    }
    return RenderedPrompt(
        prompt_id=resolved.prompt_id,
        version=resolved.version,
        provider=provider,
        binding_key=binding_key,
        system_prompt=rendered_system,
        user_prompt=rendered_user,
        variables=input_variables,
        mem0_context=recalled_context,
        metadata=metadata,
    )


def record_prompt_run(
    rendered: RenderedPrompt,
    *,
    status: str = "rendered",
    created_by: str = "codex",
    model: Optional[str] = None,
    output_summary: str = "",
    persist_mem0_summary: bool = False,
    mem0_task_id: Optional[str] = None,
    mem0_user_id: Optional[str] = None,
) -> str:
    run_id = f"prun-{uuid.uuid4().hex[:12]}"
    stored = create_coordination_prompt_run(
        run_id=run_id,
        prompt_id=rendered.prompt_id,
        prompt_version=rendered.version,
        binding_key=rendered.binding_key,
        provider=rendered.provider,
        model=model,
        variables=rendered.variables,
        render_metadata={
            **rendered.metadata,
            "mem0Included": bool(rendered.mem0_context),
        },
        output_summary=output_summary,
        status=status,
        created_by=created_by,
    )
    if not stored:
        raise PromptRegistryError(f"Failed to persist prompt run for {rendered.prompt_id}")
    if persist_mem0_summary and output_summary.strip():
        _store_mem0_summary(
            agent_name=created_by,
            task_id=mem0_task_id or run_id,
            summary=output_summary.strip(),
            user_id=mem0_user_id,
        )
    return run_id


def _seed_canonical_prompt(
    *,
    prompt_id: str,
    name: str,
    purpose: str,
    system_prompt: str,
    user_template: str,
    variables_schema: Optional[Mapping[str, Any]] = None,
    output_contract: Optional[Mapping[str, Any]] = None,
    safety_policy: Optional[Mapping[str, Any]] = None,
    provider_overrides: Optional[Mapping[str, Any]] = None,
    binding_key: Optional[str] = None,
    provider: str = "default",
    owner: str = "codex",
    status: str = "active",
    tags: Optional[list[str]] = None,
    metadata: Optional[Mapping[str, Any]] = None,
    binding_metadata: Optional[Mapping[str, Any]] = None,
) -> dict[str, Any]:
    canonical_metadata = _coerce_mapping(metadata)
    if not create_coordination_prompt(
        prompt_id=prompt_id,
        name=name,
        purpose=purpose,
        status=status,
        owner=owner,
        current_version=1,
        tags=list(tags or []),
        metadata=canonical_metadata,
    ):
        raise PromptRegistryError(f"Failed to create canonical prompt {prompt_id}")

    if not create_coordination_prompt_version(
        prompt_id=prompt_id,
        version=1,
        system_prompt=system_prompt,
        user_template=user_template,
        variables_schema=_coerce_mapping(variables_schema),
        output_contract=_coerce_mapping(output_contract),
        safety_policy=_coerce_mapping(safety_policy),
        provider_overrides=_coerce_mapping(provider_overrides),
        created_by=owner,
    ):
        raise PromptRegistryError(f"Failed to create canonical prompt version for {prompt_id}")

    if binding_key:
        if not create_coordination_prompt_binding(
            binding_key=binding_key,
            provider=provider,
            prompt_id=prompt_id,
            prompt_version=1,
            metadata=_coerce_mapping(binding_metadata),
        ):
            raise PromptRegistryError(f"Failed to bind canonical prompt {prompt_id} to {binding_key}")

    return {
        "prompt_id": prompt_id,
        "name": name,
        "binding_key": binding_key,
        "provider": provider,
        "version": 1,
    }


def seed_prompt_definition(
    *,
    definition_path: Path,
    binding_key: Optional[str] = None,
    provider: str = "default",
    owner: str = "codex",
    status: str = "active",
) -> dict[str, Any]:
    definition = json.loads(definition_path.read_text(encoding="utf-8"))
    prompt_id = str(definition.get("prompt_id") or definition_path.stem).strip()
    name = str(definition.get("name") or prompt_id).strip()
    purpose = str(definition.get("purpose") or "").strip()
    system_prompt = str(definition.get("system_prompt") or "").strip()
    user_template = str(definition.get("user_template") or "").strip()
    if not prompt_id:
        raise PromptRegistryError("Prompt definition requires prompt_id")
    if not name:
        raise PromptRegistryError("Prompt definition requires name")
    if not user_template:
        raise PromptRegistryError("Prompt definition requires user_template")

    binding_from_definition = str(definition.get("binding_key") or "").strip() or None
    resolved_binding_key = binding_key or binding_from_definition
    binding_metadata = {
        "source": "prompt-definition-json",
        "sourceDefinitionPath": str(definition_path),
    }
    binding_metadata.update(_coerce_mapping(definition.get("binding_metadata")))

    return _seed_canonical_prompt(
        prompt_id=prompt_id,
        name=name,
        purpose=purpose,
        system_prompt=system_prompt,
        user_template=user_template,
        variables_schema=_coerce_mapping(definition.get("variables_schema")),
        output_contract=_coerce_mapping(definition.get("output_contract")),
        safety_policy=_coerce_mapping(definition.get("safety_policy")),
        provider_overrides=_coerce_mapping(definition.get("provider_overrides")),
        binding_key=resolved_binding_key,
        provider=provider,
        owner=owner,
        status=status,
        tags=list(definition.get("tags") or []),
        metadata={
            **_coerce_mapping(definition.get("metadata")),
            "sourceDefinitionPath": str(definition_path),
        },
        binding_metadata=binding_metadata,
    )


def seed_prompt_from_agent_profile(
    *,
    profile_path: Path,
    binding_key: Optional[str] = None,
    provider: str = "default",
    owner: str = "codex",
    status: str = "active",
) -> dict[str, Any]:
    profile = json.loads(profile_path.read_text(encoding="utf-8"))
    prompt_id = str(profile.get("id") or profile.get("name") or profile_path.stem).strip()
    name = str(profile.get("name") or prompt_id).strip()
    purpose = str(profile.get("description") or "").strip()
    metadata = _coerce_mapping(profile.get("metadata"))
    variables_schema = _coerce_mapping(metadata.get("input_specification"))
    output_contract = _coerce_mapping(metadata.get("output_specification"))
    safety_policy = {
        "constraints": metadata.get("constraints", []),
        "scopeDont": metadata.get("scope_dont", []),
    }
    provider_overrides = {
        provider: {
            "metadata": {
                "model": profile.get("model"),
                "temperature": profile.get("temperature"),
                "maxTokens": profile.get("max_tokens"),
            }
        }
    }

    return _seed_canonical_prompt(
        prompt_id=prompt_id,
        name=name,
        purpose=purpose,
        system_prompt=str(profile.get("system_prompt") or "").strip(),
        user_template="{research_question}",
        variables_schema=variables_schema,
        output_contract=output_contract,
        safety_policy=safety_policy,
        provider_overrides=provider_overrides,
        binding_key=binding_key,
        provider=provider,
        owner=owner,
        status=status,
        tags=list(profile.get("tags") or []),
        metadata={
            **metadata,
            "sourceProfilePath": str(profile_path),
            "profileType": profile.get("type"),
            "skills": list(profile.get("skills") or []),
            "capabilities": list(profile.get("capabilities") or []),
        },
        binding_metadata={
            "source": "agent-profile-json",
            "sourceProfilePath": str(profile_path),
        },
    )
