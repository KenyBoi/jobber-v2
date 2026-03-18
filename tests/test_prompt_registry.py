from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path


def _load_module():
    module_path = Path(__file__).resolve().parents[1] / "workflows" / "prompt_registry.py"
    spec = importlib.util.spec_from_file_location("prompt_registry", module_path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_render_prompt_applies_provider_overrides_and_mem0_context():
    module = _load_module()

    module.coordination_store_available = lambda: True
    module.get_coordination_prompt_binding = lambda **kwargs: {
        "binding_key": "/build",
        "provider": "codex",
        "prompt_id": "build-worker",
        "prompt_version": 2,
        "metadata": {"lane": "builder"},
    }
    module.get_coordination_prompt = lambda prompt_id: {
        "prompt_id": prompt_id,
        "name": "Build Worker",
        "purpose": "Build things safely",
    }
    module.get_coordination_prompt_version = lambda **kwargs: {
        "prompt_id": "build-worker",
        "version": 2,
        "system_prompt": "System {repo}",
        "user_template": "Fix {task}",
        "variables_schema": {"required": ["repo", "task"]},
        "output_contract": {"required_sections": ["summary"]},
        "safety_policy": {"constraints": ["fail-closed"]},
        "provider_overrides": {
            "codex": {
                "system_append": "Use apply_patch only.",
                "user_append": "Return concise verification.",
                "metadata": {"model": "gpt-5"},
            }
        },
    }
    module.get_latest_coordination_prompt_version = lambda prompt_id: None
    module._recall_mem0_context = lambda **kwargs: "## Recalled Context\n- Previous similar fix"

    rendered = module.render_prompt(
        binding_key="/build",
        provider="codex",
        variables={"repo": "AlgoTrendy", "task": "harden prompt registry"},
        include_mem0=True,
    )

    assert rendered.prompt_id == "build-worker"
    assert rendered.version == 2
    assert "Use apply_patch only." in rendered.system_prompt
    assert rendered.user_prompt.startswith("## Recalled Context")
    assert "Return concise verification." in rendered.user_prompt
    assert rendered.metadata["providerMetadata"]["model"] == "gpt-5"


def test_seed_prompt_from_agent_profile_writes_canonical_rows(tmp_path):
    module = _load_module()

    profile_path = tmp_path / "source-scout.json"
    profile_path.write_text(
        json.dumps(
            {
                "id": "source-scout-v1",
                "name": "source-scout",
                "description": "Research profile",
                "system_prompt": "Search first",
                "model": "gpt-5",
                "temperature": 0.2,
                "max_tokens": 4096,
                "tags": ["research"],
                "skills": ["repo-search"],
                "capabilities": ["find docs"],
                "metadata": {
                    "input_specification": {"required": ["research_question"]},
                    "output_specification": {"required_sections": ["summary"]},
                    "constraints": ["evidence-first"],
                    "scope_dont": ["invent facts"],
                },
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    recorded: dict[str, list] = {"prompts": [], "versions": [], "bindings": []}
    module.create_coordination_prompt = lambda **kwargs: recorded["prompts"].append(kwargs) or True
    module.create_coordination_prompt_version = lambda **kwargs: recorded["versions"].append(kwargs) or True
    module.create_coordination_prompt_binding = lambda **kwargs: recorded["bindings"].append(kwargs) or True

    result = module.seed_prompt_from_agent_profile(
        profile_path=profile_path,
        binding_key="/research",
        provider="codex",
        owner="pytest",
    )

    assert result["prompt_id"] == "source-scout-v1"
    assert len(recorded["prompts"]) == 1
    assert len(recorded["versions"]) == 1
    assert len(recorded["bindings"]) == 1
    assert recorded["versions"][0]["user_template"] == "{research_question}"
    assert recorded["bindings"][0]["binding_key"] == "/research"


def test_seed_prompt_definition_writes_provider_neutral_canonical_rows(tmp_path):
    module = _load_module()

    definition_path = tmp_path / "layers.prompt.json"
    definition_path.write_text(
        json.dumps(
            {
                "prompt_id": "layers-workflow",
                "name": "Layers Workflow",
                "purpose": "Normalize multi-file doc outputs into one dedicated feature folder.",
                "binding_key": "/layers",
                "system_prompt": "Unify prompt behavior across providers.",
                "user_template": "Apply the /layers save method for {feature_name}.",
                "variables_schema": {"required": ["feature_name"]},
                "output_contract": {"required_sections": ["summary"]},
                "safety_policy": {"constraints": ["fail-closed"]},
                "provider_overrides": {
                    "default": {
                        "metadata": {
                            "providerNeutral": True,
                        }
                    }
                },
                "metadata": {
                    "workflowType": "slash-command",
                },
                "binding_metadata": {
                    "scope": "all-providers",
                },
                "tags": ["workflow", "docs"],
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    recorded: dict[str, list] = {"prompts": [], "versions": [], "bindings": []}
    module.create_coordination_prompt = lambda **kwargs: recorded["prompts"].append(kwargs) or True
    module.create_coordination_prompt_version = lambda **kwargs: recorded["versions"].append(kwargs) or True
    module.create_coordination_prompt_binding = lambda **kwargs: recorded["bindings"].append(kwargs) or True

    result = module.seed_prompt_definition(
        definition_path=definition_path,
        provider="default",
        owner="pytest",
    )

    assert result["prompt_id"] == "layers-workflow"
    assert result["binding_key"] == "/layers"
    assert len(recorded["prompts"]) == 1
    assert len(recorded["versions"]) == 1
    assert len(recorded["bindings"]) == 1
    assert recorded["versions"][0]["user_template"] == "Apply the /layers save method for {feature_name}."
    assert recorded["bindings"][0]["metadata"]["scope"] == "all-providers"
    assert recorded["bindings"][0]["metadata"]["source"] == "prompt-definition-json"
    assert recorded["prompts"][0]["metadata"]["workflowType"] == "slash-command"


def test_record_prompt_run_persists_prompt_run_and_mem0_summary():
    module = _load_module()
    captured = {"runs": [], "mem0": []}

    module.create_coordination_prompt_run = lambda **kwargs: captured["runs"].append(kwargs) or True
    module._store_mem0_summary = lambda **kwargs: captured["mem0"].append(kwargs) or True

    rendered = module.RenderedPrompt(
        prompt_id="build-worker",
        version=2,
        provider="codex",
        binding_key="/build",
        system_prompt="system",
        user_prompt="user",
        variables={"task": "fix bug"},
        mem0_context="",
        metadata={"promptName": "Build Worker"},
    )

    run_id = module.record_prompt_run(
        rendered,
        created_by="pytest",
        model="gpt-5",
        output_summary="Patched the prompt registry",
        persist_mem0_summary=True,
        mem0_task_id="job-123",
    )

    assert run_id.startswith("prun-")
    assert len(captured["runs"]) == 1
    assert captured["runs"][0]["prompt_id"] == "build-worker"
    assert captured["runs"][0]["render_metadata"]["mem0Included"] is False
    assert captured["mem0"][0]["task_id"] == "job-123"
