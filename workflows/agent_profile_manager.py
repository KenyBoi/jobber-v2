"""
Agent Profile Manager

Manages agent profiles for durable workflow execution and canonical prompt seeding.

This module provides:
1. Migration of agent profiles from filesystem into the canonical Supabase prompt registry
2. Temporal workflow for retrieving and executing agent profiles
3. Registry management for agent discovery

Agent profiles are stored with:
- Supabase: Canonical prompt ids, versions, and bindings
- Temporal: Durable workflows for scheduled/triggered agent execution

Usage:
    # Seed all profiles into the canonical prompt registry
    python -m workflows.agent_profile_manager migrate

    # List all registered agents
    python -m workflows.agent_profile_manager discover

    # Get a specific agent profile
    python -m workflows.agent_profile_manager get ops-stretch-reviewer
"""

import asyncio
import json
import logging
import re
import yaml
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from temporalio import activity, workflow
from temporalio.common import RetryPolicy

from workflows.prompt_registry import (
    PromptRegistryError,
    render_prompt,
    seed_prompt_from_agent_profile,
)

logger = logging.getLogger(__name__)

# =============================================================================
# CONFIGURATION
# =============================================================================

# Default agent profiles directory (lazy evaluation to avoid sandbox restrictions)
def get_default_agents_dir() -> Path:
    """Get the default agents directory. Computed lazily to avoid module-level Path.home()."""
    return Path.home() / ".claude" / "agents" / "kfc"

# Files to skip (documentation, not agent profiles)
SKIP_PATTERNS = [
    "README",
    "ARCHITECTURE",
    "DELIVERY",
    "QUICKSTART",
    "CICD-AGENT-SUITE",
    "BASE_INSTRUCTIONS",
]

# =============================================================================
# DATA CLASSES
# =============================================================================


@dataclass
class AgentProfile:
    """Parsed agent profile."""

    name: str
    description: str
    model: str
    content: str  # Full markdown content
    file_path: str
    metadata: Dict[str, Any] = field(default_factory=dict)

    # Extracted from content
    purpose: Optional[str] = None
    input_schema: Optional[Dict] = None
    tools: Optional[List[str]] = None
    constraints: Optional[List[str]] = None

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for serialization."""
        return {
            "name": self.name,
            "description": self.description,
            "model": self.model,
            "content": self.content,
            "file_path": self.file_path,
            "metadata": self.metadata,
            "purpose": self.purpose,
            "tools": self.tools,
            "constraints": self.constraints,
        }


@dataclass
class MigrationResult:
    """Result of migrating agent profiles."""

    total_files: int
    migrated: int
    skipped: int
    errors: List[str]
    profiles: List[Dict[str, Any]]


# =============================================================================
# PARSING FUNCTIONS
# =============================================================================


def parse_yaml_frontmatter(content: str) -> Tuple[Dict[str, Any], str]:
    """
    Parse YAML frontmatter from markdown content.

    Args:
        content: Full markdown file content

    Returns:
        Tuple of (frontmatter dict, remaining content)
    """
    if not content.startswith("---"):
        return {}, content

    # Find the closing ---
    lines = content.split("\n")
    end_index = None
    for i, line in enumerate(lines[1:], start=1):
        if line.strip() == "---":
            end_index = i
            break

    if end_index is None:
        return {}, content

    # Parse YAML
    yaml_content = "\n".join(lines[1:end_index])
    try:
        frontmatter = yaml.safe_load(yaml_content) or {}
    except yaml.YAMLError as e:
        logger.warning(f"Failed to parse YAML frontmatter: {e}")
        frontmatter = {}

    # Get remaining content
    remaining = "\n".join(lines[end_index + 1:]).strip()

    return frontmatter, remaining


def extract_section(content: str, section_name: str) -> Optional[str]:
    """
    Extract a section from markdown content.

    Args:
        content: Markdown content
        section_name: Section header to find (e.g., "INPUT", "CONSTRAINTS")

    Returns:
        Section content or None if not found
    """
    pattern = rf"##\s+{section_name}\s*\n(.*?)(?=\n##\s|\Z)"
    match = re.search(pattern, content, re.DOTALL | re.IGNORECASE)
    if match:
        return match.group(1).strip()
    return None


def parse_agent_profile(file_path: Path) -> Optional[AgentProfile]:
    """
    Parse an agent profile from a markdown file.

    Args:
        file_path: Path to the .md file

    Returns:
        AgentProfile or None if parsing fails
    """
    try:
        content = file_path.read_text(encoding="utf-8")
    except Exception as e:
        logger.error(f"Failed to read {file_path}: {e}")
        return None

    # Parse frontmatter
    frontmatter, body = parse_yaml_frontmatter(content)

    # Extract metadata
    name = frontmatter.get("name", file_path.stem)
    description = frontmatter.get("description", "")
    model = frontmatter.get("model", "inherit")

    # Extract purpose from first paragraph after frontmatter
    purpose = None
    first_para_match = re.search(r"^([^\n#]+)", body)
    if first_para_match:
        purpose = first_para_match.group(1).strip()

    # Extract tools from TOOLS section
    tools = None
    tools_section = extract_section(body, "TOOLS AVAILABLE")
    if tools_section:
        # Look for tool names in | Tool | format
        tool_matches = re.findall(r"\|\s*\*\*([^*]+)\*\*\s*\|", tools_section)
        if tool_matches:
            tools = tool_matches

    # Extract constraints
    constraints = None
    constraints_section = extract_section(body, "CONSTRAINTS")
    if constraints_section:
        # Look for numbered or bulleted items
        constraint_matches = re.findall(r"^\s*[\d\-\*]\.\s*(.+)$", constraints_section, re.MULTILINE)
        if constraint_matches:
            constraints = constraint_matches

    return AgentProfile(
        name=name,
        description=description,
        model=model,
        content=content,  # Store full content for canonical prompt seeding
        file_path=str(file_path),
        metadata=frontmatter,
        purpose=purpose,
        tools=tools,
        constraints=constraints,
    )


def should_skip_file(file_path: Path) -> bool:
    """Check if a file should be skipped (not an agent profile)."""
    stem = file_path.stem
    for pattern in SKIP_PATTERNS:
        if pattern in stem.upper():
            return True
    return False


# =============================================================================
# CANONICAL PROMPT REGISTRY INTEGRATION
# =============================================================================


def _profile_json_path_for_seed(profile: AgentProfile) -> Path:
    cache_dir = Path(__file__).resolve().parent.parent / "tmp" / "prompt_registry_profiles"
    cache_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "id": profile.name,
        "name": profile.name,
        "description": profile.description,
        "system_prompt": profile.content,
        "model": profile.model,
        "tags": ["agent-profile", profile.model],
        "skills": profile.tools or [],
        "metadata": {
            "source_file": profile.file_path,
            "purpose": profile.purpose or profile.description,
            "constraints": profile.constraints or [],
            "input_specification": profile.input_schema or {},
            "output_specification": {"required_sections": ["content"]},
        },
    }
    profile_json_path = cache_dir / f"{profile.name}.json"
    profile_json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return profile_json_path


def migrate_to_registry(profile: AgentProfile) -> Tuple[bool, Optional[str]]:
    """Seed an agent profile into the canonical Supabase prompt registry."""
    try:
        profile_json_path = _profile_json_path_for_seed(profile)
        result = seed_prompt_from_agent_profile(
            profile_path=profile_json_path,
            binding_key=f"agent-profile/{profile.name}",
            provider="default",
            owner="agent_profile_manager",
            status="active",
        )
        logger.info(
            "Seeded %s into canonical prompt registry as %s",
            profile.name,
            result["prompt_id"],
        )
        return True, None
    except PromptRegistryError as exc:
        error_msg = f"Failed to seed {profile.name} into canonical prompt registry: {exc}"
        logger.error(error_msg)
        return False, error_msg


def get_agent_prompt(agent_name: str) -> Optional[str]:
    """Retrieve an agent profile prompt from the canonical registry first, then filesystem."""
    try:
        rendered = render_prompt(
            binding_key=f"agent-profile/{agent_name}",
            provider="default",
            variables={},
        )
        return rendered.system_prompt
    except PromptRegistryError:
        file_path = get_default_agents_dir() / f"{agent_name}.md"
        if file_path.exists():
            profile = parse_agent_profile(file_path)
            if profile:
                return profile.content
        return None


# =============================================================================
# MIGRATION WORKFLOW
# =============================================================================


def discover_agent_profiles(agents_dir: Optional[Path] = None) -> List[Path]:
    """
    Discover all agent profile files.

    Args:
        agents_dir: Directory containing agent profiles

    Returns:
        List of paths to agent profile files
    """
    if agents_dir is None:
        agents_dir = get_default_agents_dir()

    if not agents_dir.exists():
        logger.warning(f"Agents directory not found: {agents_dir}")
        return []

    profiles = []
    for file_path in agents_dir.glob("*.md"):
        if not should_skip_file(file_path):
            profiles.append(file_path)

    return sorted(profiles)


def migrate_all_profiles(
    agents_dir: Optional[Path] = None,
    dry_run: bool = False,
) -> MigrationResult:
    """
    Seed all agent profiles into the canonical prompt registry.

    Args:
        agents_dir: Directory containing agent profiles
        dry_run: If True, only parse and validate without uploading

    Returns:
        MigrationResult with statistics
    """
    profile_files = discover_agent_profiles(agents_dir)
    logger.info(f"Found {len(profile_files)} agent profile files")

    migrated = 0
    skipped = 0
    errors = []
    profiles = []

    for file_path in profile_files:
        # Parse the profile
        profile = parse_agent_profile(file_path)
        if profile is None:
            errors.append(f"Failed to parse: {file_path}")
            continue

        profiles.append(profile.to_dict())

        if dry_run:
            logger.info(f"[DRY RUN] Would migrate: {profile.name}")
            migrated += 1
            continue

        # Seed to canonical Supabase prompt registry
        success, error = migrate_to_registry(profile)
        if success:
            migrated += 1
        else:
            errors.append(f"{profile.name}: {error}")

    return MigrationResult(
        total_files=len(profile_files),
        migrated=migrated,
        skipped=skipped,
        errors=errors,
        profiles=profiles,
    )


# =============================================================================
# TEMPORAL ACTIVITIES
# =============================================================================


@activity.defn
async def discover_agents_activity(agents_dir: Optional[str] = None) -> List[Dict[str, Any]]:
    """
    Temporal activity to discover agent profiles.

    Returns:
        List of agent profile dictionaries
    """
    if agents_dir is None:
        agents_dir = str(get_default_agents_dir())
    profile_files = discover_agent_profiles(Path(agents_dir))
    profiles = []

    for file_path in profile_files:
        profile = parse_agent_profile(file_path)
        if profile:
            profiles.append(profile.to_dict())

    return profiles


@activity.defn
async def get_agent_activity(agent_name: str) -> Optional[Dict[str, Any]]:
    """
    Temporal activity to get a specific agent profile.

    Args:
        agent_name: Name of the agent

    Returns:
        Agent profile dictionary or None
    """
    # First try the canonical prompt registry
    content = get_agent_prompt(agent_name)
    if content:
        return {
            "name": agent_name,
            "content": content,
            "source": "supabase",
        }

    # Fall back to filesystem
    file_path = get_default_agents_dir() / f"{agent_name}.md"
    if file_path.exists():
        profile = parse_agent_profile(file_path)
        if profile:
            result = profile.to_dict()
            result["source"] = "filesystem"
            return result

    return None


@activity.defn
async def migrate_agents_activity(dry_run: bool = False) -> Dict[str, Any]:
    """
    Temporal activity to seed all agents into the canonical prompt registry.

    Args:
        dry_run: If True, only parse and validate

    Returns:
        Migration result dictionary
    """
    result = migrate_all_profiles(dry_run=dry_run)
    return {
        "total_files": result.total_files,
        "migrated": result.migrated,
        "skipped": result.skipped,
        "errors": result.errors,
        "profile_count": len(result.profiles),
    }


# =============================================================================
# TEMPORAL WORKFLOW
# =============================================================================


@workflow.defn
class AgentProfileWorkflow:
    """
    Temporal workflow for agent profile management.

    Supports:
    - Discovering all registered agents
    - Retrieving specific agent profiles
    - Seeding profiles into the canonical prompt registry
    """

    @workflow.run
    async def run(self, action: str, **kwargs) -> Dict[str, Any]:
        """
        Execute an agent profile management action.

        Args:
            action: One of "discover", "get", "migrate"
            **kwargs: Action-specific arguments

        Returns:
            Action result
        """
        retry_policy = RetryPolicy(
            maximum_attempts=3,
        )

        if action == "discover":
            agents_dir = kwargs.get("agents_dir", str(get_default_agents_dir()))
            profiles = await workflow.execute_activity(
                discover_agents_activity,
                args=[agents_dir],
                start_to_close_timeout=timedelta(minutes=2),
                retry_policy=retry_policy,
            )
            return {"action": "discover", "profiles": profiles}

        elif action == "get":
            agent_name = kwargs.get("agent_name")
            if not agent_name:
                return {"action": "get", "error": "agent_name required"}

            profile = await workflow.execute_activity(
                get_agent_activity,
                args=[agent_name],
                start_to_close_timeout=timedelta(minutes=1),
                retry_policy=retry_policy,
            )
            return {"action": "get", "profile": profile}

        elif action == "migrate":
            dry_run = kwargs.get("dry_run", False)
            result = await workflow.execute_activity(
                migrate_agents_activity,
                args=[dry_run],
                start_to_close_timeout=timedelta(minutes=10),
                retry_policy=retry_policy,
            )
            return {"action": "migrate", "result": result}

        else:
            return {"action": action, "error": f"Unknown action: {action}"}


# =============================================================================
# REGISTRY
# =============================================================================


def create_agent_registry(agents_dir: Optional[Path] = None) -> Dict[str, Any]:
    """
    Create a registry of all agent profiles.

    Returns:
        Registry dictionary with agent metadata
    """
    if agents_dir is None:
        agents_dir = get_default_agents_dir()
    profile_files = discover_agent_profiles(agents_dir)

    registry = {
        "version": "1.0.0",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "total_agents": len(profile_files),
        "agents": {},
        "by_category": {},
    }

    for file_path in profile_files:
        profile = parse_agent_profile(file_path)
        if profile is None:
            continue

        # Categorize by prefix
        category = "general"
        if profile.name.startswith("ops-"):
            category = "operational"
        elif profile.name.startswith("spec-"):
            category = "specification"
        elif profile.name.startswith("util-"):
            category = "utility"
        elif profile.name.startswith("mem-"):
            category = "memory"
        elif profile.name.startswith("cc-"):
            category = "claude-code"
        elif profile.name.startswith("ml-"):
            category = "machine-learning"
        elif profile.name.startswith("sdk-"):
            category = "sdk"

        # Add to registry
        registry["agents"][profile.name] = {
            "description": profile.description,
            "model": profile.model,
            "category": category,
            "file": str(file_path),
            "canonical_prompt_id": profile.name,
            "canonical_binding": f"agent-profile/{profile.name}",
        }

        # Add to category index
        if category not in registry["by_category"]:
            registry["by_category"][category] = []
        registry["by_category"][category].append(profile.name)

    return registry


def save_registry(
    output_path: Optional[Path] = None,
    agents_dir: Optional[Path] = None,
) -> Path:
    """
    Generate and save the agent registry.

    Args:
        output_path: Where to save the registry (default: agents_dir/REGISTRY.json)
        agents_dir: Directory containing agent profiles

    Returns:
        Path to the saved registry
    """
    if output_path is None:
        output_path = agents_dir / "REGISTRY.json"

    if agents_dir is None:
        agents_dir = get_default_agents_dir()
    if output_path is None:
        output_path = agents_dir / "REGISTRY.json"
    registry = create_agent_registry(agents_dir)

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(registry, f, indent=2)

    logger.info(f"Saved registry to {output_path}")
    return output_path


# =============================================================================
# CLI
# =============================================================================

from datetime import timedelta


def main():
    """CLI entry point."""
    import sys

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )

    if len(sys.argv) < 2:
        print("Usage: python -m workflows.agent_profile_manager <command>")
        print()
        print("Commands:")
        print("  discover    List all agent profiles")
        print("  migrate     Seed all profiles into the canonical prompt registry")
        print("  dry-run     Validate profiles without migrating")
        print("  get <name>  Get a specific agent profile")
        print("  registry    Generate agent registry JSON")
        print()
        return

    command = sys.argv[1].lower()

    if command == "discover":
        profiles = discover_agent_profiles()
        print(f"Found {len(profiles)} agent profiles:")
        print()
        for p in profiles:
            profile = parse_agent_profile(p)
            if profile:
                print(f"  {profile.name}: {profile.description[:60]}...")

    elif command == "migrate":
        print("Seeding agent profiles into the canonical prompt registry...")
        result = migrate_all_profiles(dry_run=False)
        print(f"  Total files: {result.total_files}")
        print(f"  Migrated: {result.migrated}")
        print(f"  Errors: {len(result.errors)}")
        if result.errors:
            print("  Error details:")
            for error in result.errors:
                print(f"    - {error}")

    elif command == "dry-run":
        print("Validating agent profiles (dry run)...")
        result = migrate_all_profiles(dry_run=True)
        print(f"  Total files: {result.total_files}")
        print(f"  Would migrate: {result.migrated}")
        print(f"  Errors: {len(result.errors)}")
        if result.errors:
            print("  Error details:")
            for error in result.errors:
                print(f"    - {error}")

    elif command == "get":
        if len(sys.argv) < 3:
            print("Usage: get <agent-name>")
            return
        agent_name = sys.argv[2]
        profile = get_agent_prompt(agent_name)
        if profile:
            print(f"Agent: {agent_name}")
            print("-" * 40)
            print(profile[:500] + "..." if len(profile) > 500 else profile)
        else:
            # Try filesystem
            file_path = get_default_agents_dir() / f"{agent_name}.md"
            if file_path.exists():
                profile = parse_agent_profile(file_path)
                if profile:
                    print(f"Agent: {profile.name} (from filesystem)")
                    print(f"Description: {profile.description}")
                    print(f"Model: {profile.model}")
            else:
                print(f"Agent not found: {agent_name}")

    elif command == "registry":
        output_path = save_registry()
        print(f"Registry saved to: {output_path}")

        # Also print summary
        registry = create_agent_registry()
        print(f"\nTotal agents: {registry['total_agents']}")
        print("\nBy category:")
        for category, agents in sorted(registry["by_category"].items()):
            print(f"  {category}: {len(agents)}")

    else:
        print(f"Unknown command: {command}")


if __name__ == "__main__":
    main()
