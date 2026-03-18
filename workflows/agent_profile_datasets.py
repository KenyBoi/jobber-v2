"""
Agent Profile Dataset Configuration for Langfuse

Sets up evaluation datasets for agent profiles to enable:
1. Behavioral testing - Does the agent respond correctly to prompts?
2. Quality scoring - Is the output format and content correct?
3. Regression testing - Do updates break existing functionality?
4. Category benchmarking - Compare agents within categories

Usage:
    # Create all datasets
    python -m workflows.agent_profile_datasets setup

    # Populate with test cases
    python -m workflows.agent_profile_datasets populate

    # Run evaluation
    python -m workflows.agent_profile_datasets evaluate <agent-name>
"""

import json
import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from temporalio import activity, workflow
from temporalio.common import RetryPolicy

# Import helper to avoid module-level Path.home()
from .agent_profile_manager import get_default_agents_dir

logger = logging.getLogger(__name__)

# =============================================================================
# CONFIGURATION
# =============================================================================

# Dataset naming convention
DATASET_PREFIX = "agent-profiles"

# Dataset definitions
DATASETS = {
    "behavioral": {
        "name": f"{DATASET_PREFIX}/behavioral-tests",
        "description": "Tests agent behavioral responses to standard prompts",
    },
    "quality": {
        "name": f"{DATASET_PREFIX}/quality-evaluation",
        "description": "Evaluates output quality, format compliance, and completeness",
    },
    "regression": {
        "name": f"{DATASET_PREFIX}/regression-suite",
        "description": "Regression tests to catch breaking changes in agent behavior",
    },
    "category-operational": {
        "name": f"{DATASET_PREFIX}/category-operational",
        "description": "Benchmarks for operational agents (ops-*)",
    },
    "category-specification": {
        "name": f"{DATASET_PREFIX}/category-specification",
        "description": "Benchmarks for specification agents (spec-*)",
    },
    "category-utility": {
        "name": f"{DATASET_PREFIX}/category-utility",
        "description": "Benchmarks for utility agents (util-*)",
    },
    "category-memory": {
        "name": f"{DATASET_PREFIX}/category-memory",
        "description": "Benchmarks for memory/MEM agents (mem-*)",
    },
}

# Standard test case templates by agent category
TEST_CASE_TEMPLATES = {
    "operational": [
        {
            "input_template": "Analyze the current state and provide a status report",
            "expected_sections": ["status", "findings", "recommendations"],
            "evaluation_criteria": ["completeness", "actionability", "accuracy"],
        },
        {
            "input_template": "Identify issues and propose fixes",
            "expected_sections": ["issues", "root_cause", "fix_proposal"],
            "evaluation_criteria": ["issue_detection", "fix_quality", "safety"],
        },
    ],
    "specification": [
        {
            "input_template": "Create a specification document for the given requirements",
            "expected_sections": ["overview", "requirements", "constraints", "acceptance_criteria"],
            "evaluation_criteria": ["clarity", "completeness", "testability"],
        },
        {
            "input_template": "Review and evaluate the provided specification",
            "expected_sections": ["assessment", "issues", "score", "recommendations"],
            "evaluation_criteria": ["thoroughness", "constructiveness", "accuracy"],
        },
    ],
    "utility": [
        {
            "input_template": "Research and provide analysis on the given topic",
            "expected_sections": ["findings", "analysis", "recommendations"],
            "evaluation_criteria": ["depth", "accuracy", "actionability"],
        },
        {
            "input_template": "Generate creative solutions for the given problem",
            "expected_sections": ["ideas", "evaluation", "recommended_approach"],
            "evaluation_criteria": ["creativity", "feasibility", "novelty"],
        },
    ],
    "memory": [
        {
            "input_template": "Process the provided data and extract features",
            "expected_sections": ["features", "statistics", "quality_metrics"],
            "evaluation_criteria": ["accuracy", "completeness", "performance"],
        },
        {
            "input_template": "Train/validate model on the provided dataset",
            "expected_sections": ["metrics", "validation_results", "recommendations"],
            "evaluation_criteria": ["accuracy", "calibration", "robustness"],
        },
    ],
}


# =============================================================================
# DATA CLASSES
# =============================================================================


@dataclass
class TestCase:
    """A test case for agent evaluation."""

    id: str
    agent_name: str
    category: str
    input_prompt: str
    expected_output_schema: Dict[str, Any]
    evaluation_criteria: List[str]
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "agent_name": self.agent_name,
            "category": self.category,
            "input": self.input_prompt,
            "expected_output": self.expected_output_schema,
            "evaluation_criteria": self.evaluation_criteria,
            "metadata": self.metadata,
        }


@dataclass
class EvaluationResult:
    """Result of evaluating an agent against a test case."""

    test_case_id: str
    agent_name: str
    passed: bool
    scores: Dict[str, float]
    output: str
    errors: List[str] = field(default_factory=list)
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


# =============================================================================
# DATASET MANAGEMENT
# =============================================================================


def create_datasets() -> Dict[str, bool]:
    """
    Create all agent profile evaluation datasets in Langfuse.

    Returns:
        Dict mapping dataset name to creation success
    """
    try:
        from infrastructure.langfuse_client import create_dataset, LANGFUSE_AVAILABLE

        if not LANGFUSE_AVAILABLE:
            logger.warning("Langfuse not available")
            return {name: False for name in DATASETS}

        results = {}
        for key, config in DATASETS.items():
            success = create_dataset(
                name=config["name"],
                description=config["description"],
            )
            results[config["name"]] = success
            if success:
                logger.info(f"Created dataset: {config['name']}")
            else:
                logger.warning(f"Failed to create dataset: {config['name']}")

        return results

    except Exception as e:
        logger.error(f"Failed to create datasets: {e}")
        return {config["name"]: False for config in DATASETS.values()}


def get_dataset_for_category(category: str) -> Optional[str]:
    """
    Get the appropriate dataset name for an agent category.

    Args:
        category: Agent category (operational, specification, etc.)

    Returns:
        Dataset name or None if no specific dataset exists
    """
    category_key = f"category-{category}"
    if category_key in DATASETS:
        return DATASETS[category_key]["name"]
    return None


def generate_test_cases_for_agent(
    agent_name: str,
    agent_description: str,
    category: str,
) -> List[TestCase]:
    """
    Generate test cases for a specific agent based on its category.

    Args:
        agent_name: Name of the agent
        agent_description: Agent description
        category: Agent category

    Returns:
        List of test cases
    """
    test_cases = []
    templates = TEST_CASE_TEMPLATES.get(category, TEST_CASE_TEMPLATES.get("utility", []))

    for i, template in enumerate(templates):
        # Customize the input prompt for this specific agent
        input_prompt = f"""You are the {agent_name} agent.

Description: {agent_description}

Task: {template['input_template']}

Please provide your response following the agent's defined behavior and output format.
"""

        # Build expected output schema
        expected_schema = {
            "required_sections": template["expected_sections"],
            "format": "structured_markdown",
            "must_include_reasoning": True,
        }

        test_case = TestCase(
            id=f"{agent_name}-test-{i+1}",
            agent_name=agent_name,
            category=category,
            input_prompt=input_prompt,
            expected_output_schema=expected_schema,
            evaluation_criteria=template["evaluation_criteria"],
            metadata={
                "template_type": template["input_template"][:50],
                "generated_at": datetime.now(timezone.utc).isoformat(),
            },
        )
        test_cases.append(test_case)

    return test_cases


def populate_datasets_from_registry() -> Dict[str, int]:
    """
    Populate datasets with test cases generated from the agent registry.

    Returns:
        Dict mapping dataset name to number of items added
    """
    try:
        from infrastructure.langfuse_client import create_dataset_item, LANGFUSE_AVAILABLE

        if not LANGFUSE_AVAILABLE:
            logger.warning("Langfuse not available")
            return {}

        # Load the registry
        registry_path = get_default_agents_dir() / "REGISTRY.json"
        if not registry_path.exists():
            logger.error(f"Registry not found: {registry_path}")
            return {}

        with open(registry_path, "r") as f:
            registry = json.load(f)

        results = {}

        # Process each category
        for category, agents in registry.get("by_category", {}).items():
            dataset_name = get_dataset_for_category(category)
            if not dataset_name:
                # Use behavioral tests for categories without specific dataset
                dataset_name = DATASETS["behavioral"]["name"]

            items_added = 0

            for agent_name in agents:
                agent_info = registry["agents"].get(agent_name, {})
                description = agent_info.get("description", "")

                # Generate test cases
                test_cases = generate_test_cases_for_agent(
                    agent_name=agent_name,
                    agent_description=description,
                    category=category,
                )

                # Add to dataset
                for test_case in test_cases:
                    item_id = create_dataset_item(
                        dataset_name=dataset_name,
                        input_data=test_case.input_prompt,
                        expected_output=test_case.expected_output_schema,
                        metadata=test_case.to_dict(),
                    )
                    if item_id:
                        items_added += 1
                        logger.debug(f"Added test case {test_case.id} to {dataset_name}")

            results[dataset_name] = results.get(dataset_name, 0) + items_added

        return results

    except Exception as e:
        logger.error(f"Failed to populate datasets: {e}")
        return {}


def add_custom_test_case(
    agent_name: str,
    input_prompt: str,
    expected_output: Dict[str, Any],
    evaluation_criteria: List[str],
    dataset_type: str = "behavioral",
) -> Optional[str]:
    """
    Add a custom test case to a dataset.

    Args:
        agent_name: Name of the agent being tested
        input_prompt: The input/prompt for the test
        expected_output: Expected output schema
        evaluation_criteria: List of criteria to evaluate
        dataset_type: Type of dataset (behavioral, quality, regression)

    Returns:
        Item ID if successful, None otherwise
    """
    try:
        from infrastructure.langfuse_client import create_dataset_item, LANGFUSE_AVAILABLE

        if not LANGFUSE_AVAILABLE:
            return None

        dataset_config = DATASETS.get(dataset_type)
        if not dataset_config:
            logger.error(f"Unknown dataset type: {dataset_type}")
            return None

        test_case = TestCase(
            id=f"{agent_name}-custom-{datetime.now().strftime('%Y%m%d%H%M%S')}",
            agent_name=agent_name,
            category="custom",
            input_prompt=input_prompt,
            expected_output_schema=expected_output,
            evaluation_criteria=evaluation_criteria,
            metadata={"custom": True},
        )

        return create_dataset_item(
            dataset_name=dataset_config["name"],
            input_data=input_prompt,
            expected_output=expected_output,
            metadata=test_case.to_dict(),
        )

    except Exception as e:
        logger.error(f"Failed to add custom test case: {e}")
        return None


# =============================================================================
# EVALUATION FUNCTIONS
# =============================================================================


def evaluate_agent_output(
    output: str,
    expected_schema: Dict[str, Any],
    criteria: List[str],
) -> Tuple[bool, Dict[str, float], List[str]]:
    """
    Evaluate an agent's output against expected schema and criteria.

    Args:
        output: The agent's output
        expected_schema: Expected output schema
        criteria: Evaluation criteria

    Returns:
        Tuple of (passed, scores, errors)
    """
    scores = {}
    errors = []

    # Check required sections
    required_sections = expected_schema.get("required_sections", [])
    sections_found = 0
    for section in required_sections:
        if section.lower() in output.lower():
            sections_found += 1
        else:
            errors.append(f"Missing section: {section}")

    scores["completeness"] = sections_found / len(required_sections) if required_sections else 1.0

    # Check format
    if expected_schema.get("format") == "structured_markdown":
        has_headers = "##" in output or "#" in output
        has_structure = len(output.split("\n")) > 5
        scores["format"] = 1.0 if (has_headers and has_structure) else 0.5

    # Check reasoning (if required)
    if expected_schema.get("must_include_reasoning"):
        reasoning_keywords = ["because", "therefore", "since", "reason", "analysis"]
        has_reasoning = any(kw in output.lower() for kw in reasoning_keywords)
        scores["reasoning"] = 1.0 if has_reasoning else 0.5
        if not has_reasoning:
            errors.append("Output lacks clear reasoning")

    # Calculate overall score
    overall = sum(scores.values()) / len(scores) if scores else 0.0
    passed = overall >= 0.7 and len(errors) <= len(required_sections) // 2

    return passed, scores, errors


def run_evaluation(
    agent_name: str,
    dataset_type: str = "behavioral",
) -> List[EvaluationResult]:
    """
    Run evaluation for an agent against a dataset.

    Args:
        agent_name: Name of the agent to evaluate
        dataset_type: Type of dataset to use

    Returns:
        List of evaluation results
    """
    try:
        from infrastructure.langfuse_client import get_dataset, LANGFUSE_AVAILABLE

        if not LANGFUSE_AVAILABLE:
            logger.warning("Langfuse not available")
            return []

        dataset_config = DATASETS.get(dataset_type)
        if not dataset_config:
            logger.error(f"Unknown dataset type: {dataset_type}")
            return []

        dataset = get_dataset(dataset_config["name"])
        if not dataset:
            logger.error(f"Dataset not found: {dataset_config['name']}")
            return []

        results = []

        # Filter items for this agent
        for item in dataset.items:
            metadata = item.metadata or {}
            if metadata.get("agent_name") != agent_name:
                continue

            # TODO: Actually run the agent and get output
            # For now, this is a placeholder that would integrate with
            # the Temporal workflow to execute the agent
            logger.info(f"Would evaluate test case: {metadata.get('id')}")

            # Placeholder result
            result = EvaluationResult(
                test_case_id=metadata.get("id", "unknown"),
                agent_name=agent_name,
                passed=True,
                scores={"placeholder": 1.0},
                output="[Evaluation pending - requires agent execution]",
            )
            results.append(result)

        return results

    except Exception as e:
        logger.error(f"Failed to run evaluation: {e}")
        return []


# =============================================================================
# TEMPORAL ACTIVITIES
# =============================================================================


@activity.defn
async def setup_datasets_activity() -> Dict[str, Any]:
    """Temporal activity to set up all datasets."""
    results = create_datasets()
    return {
        "datasets_created": sum(1 for v in results.values() if v),
        "datasets_failed": sum(1 for v in results.values() if not v),
        "details": results,
    }


@activity.defn
async def populate_datasets_activity() -> Dict[str, Any]:
    """Temporal activity to populate datasets with test cases."""
    results = populate_datasets_from_registry()
    return {
        "total_items": sum(results.values()),
        "by_dataset": results,
    }


@activity.defn
async def evaluate_agent_activity(agent_name: str, dataset_type: str = "behavioral") -> Dict[str, Any]:
    """Temporal activity to evaluate an agent."""
    results = run_evaluation(agent_name, dataset_type)
    return {
        "agent_name": agent_name,
        "dataset_type": dataset_type,
        "total_tests": len(results),
        "passed": sum(1 for r in results if r.passed),
        "failed": sum(1 for r in results if not r.passed),
        "results": [
            {
                "test_case_id": r.test_case_id,
                "passed": r.passed,
                "scores": r.scores,
            }
            for r in results
        ],
    }


# =============================================================================
# TEMPORAL WORKFLOW
# =============================================================================


@workflow.defn
class AgentDatasetWorkflow:
    """
    Temporal workflow for agent profile dataset management.

    Supports:
    - Setting up evaluation datasets
    - Populating with test cases
    - Running evaluations
    """

    @workflow.run
    async def run(self, action: str, **kwargs) -> Dict[str, Any]:
        """
        Execute a dataset management action.

        Args:
            action: One of "setup", "populate", "evaluate"
            **kwargs: Action-specific arguments

        Returns:
            Action result
        """
        from datetime import timedelta

        retry_policy = RetryPolicy(maximum_attempts=3)

        if action == "setup":
            result = await workflow.execute_activity(
                setup_datasets_activity,
                start_to_close_timeout=timedelta(minutes=5),
                retry_policy=retry_policy,
            )
            return {"action": "setup", "result": result}

        elif action == "populate":
            result = await workflow.execute_activity(
                populate_datasets_activity,
                start_to_close_timeout=timedelta(minutes=10),
                retry_policy=retry_policy,
            )
            return {"action": "populate", "result": result}

        elif action == "evaluate":
            agent_name = kwargs.get("agent_name")
            dataset_type = kwargs.get("dataset_type", "behavioral")

            if not agent_name:
                return {"action": "evaluate", "error": "agent_name required"}

            result = await workflow.execute_activity(
                evaluate_agent_activity,
                args=[agent_name, dataset_type],
                start_to_close_timeout=timedelta(minutes=30),
                retry_policy=retry_policy,
            )
            return {"action": "evaluate", "result": result}

        else:
            return {"action": action, "error": f"Unknown action: {action}"}


# =============================================================================
# CLI
# =============================================================================


def main():
    """CLI entry point."""
    import sys

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )

    if len(sys.argv) < 2:
        print("Usage: python -m workflows.agent_profile_datasets <command>")
        print()
        print("Commands:")
        print("  setup       Create all evaluation datasets in Langfuse")
        print("  populate    Populate datasets with test cases from registry")
        print("  evaluate    Run evaluation for an agent")
        print("  status      Show dataset status")
        print()
        return

    command = sys.argv[1].lower()

    if command == "setup":
        print("Creating evaluation datasets in Langfuse...")
        results = create_datasets()
        print()
        print("Results:")
        for name, success in results.items():
            status = "OK" if success else "FAILED"
            print(f"  [{status}] {name}")
        print()
        print(f"Created: {sum(1 for v in results.values() if v)}/{len(results)}")

    elif command == "populate":
        print("Populating datasets with test cases...")
        results = populate_datasets_from_registry()
        print()
        print("Items added by dataset:")
        for dataset, count in results.items():
            print(f"  {dataset}: {count} items")
        print()
        print(f"Total items added: {sum(results.values())}")

    elif command == "evaluate":
        if len(sys.argv) < 3:
            print("Usage: evaluate <agent-name> [dataset-type]")
            return

        agent_name = sys.argv[2]
        dataset_type = sys.argv[3] if len(sys.argv) > 3 else "behavioral"

        print(f"Evaluating {agent_name} against {dataset_type} dataset...")
        results = run_evaluation(agent_name, dataset_type)

        print()
        print(f"Results for {agent_name}:")
        print(f"  Total tests: {len(results)}")
        print(f"  Passed: {sum(1 for r in results if r.passed)}")
        print(f"  Failed: {sum(1 for r in results if not r.passed)}")

        if results:
            print()
            print("Details:")
            for r in results:
                status = "PASS" if r.passed else "FAIL"
                print(f"  [{status}] {r.test_case_id}")
                for criterion, score in r.scores.items():
                    print(f"         {criterion}: {score:.2f}")

    elif command == "status":
        print("Dataset Configuration:")
        print()
        for key, config in DATASETS.items():
            print(f"  {key}:")
            print(f"    Name: {config['name']}")
            print(f"    Description: {config['description']}")
            print()

    else:
        print(f"Unknown command: {command}")


if __name__ == "__main__":
    main()
