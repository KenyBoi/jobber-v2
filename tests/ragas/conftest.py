#!/usr/bin/env python3
"""
RAGAS pytest fixtures for RAG retrieval quality evaluation.

This module provides pytest fixtures for RAGAS evaluation including:
- Dataset loading
- RAG query function wrapper
- RAGAS evaluator configuration
- Metric threshold definitions

Integration with DeepEval:
The fixtures are designed to work alongside the existing DeepEval test suite
in tests/deepeval/. Both can share LLM configuration and run in the same
pytest session.
"""
import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Any, Callable

import pytest

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent.parent))


# =============================================================================
# CONFIGURATION
# =============================================================================

# RAGAS metric thresholds (acceptance criteria from INFRA-008)
RAGAS_THRESHOLDS = {
    "context_precision": 0.8,   # At least 80% of retrieved context is relevant
    "context_recall": 0.7,      # At least 70% of relevant context was retrieved
    "faithfulness": 0.8,        # Answer is 80%+ faithful to retrieved context
    "answer_relevancy": 0.8,    # Answer is 80%+ relevant to the question
}

# Default RAG query parameters
DEFAULT_RAG_TOP_K = 5

# Dataset path relative to this file
DATASET_PATH = Path(__file__).parent / "evaluation_dataset.json"


# =============================================================================
# FIXTURES
# =============================================================================


@pytest.fixture(scope="session")
def ragas_thresholds() -> Dict[str, float]:
    """
    Return RAGAS metric thresholds.

    These are the acceptance criteria from INFRA-008:
    - context_precision > 0.8
    - context_recall > 0.7
    - faithfulness > 0.8
    - answer_relevancy > 0.8 (implied from overall quality target)
    """
    return RAGAS_THRESHOLDS


@pytest.fixture(scope="session")
def evaluation_dataset() -> Dict[str, Any]:
    """
    Load the evaluation dataset from JSON.

    Returns:
        Dict containing version, description, categories, and queries list.
        Each query has: id, question, ground_truth_answer, relevant_contexts, category
    """
    if not DATASET_PATH.exists():
        pytest.skip(f"Evaluation dataset not found at {DATASET_PATH}")

    with open(DATASET_PATH, 'r', encoding='utf-8') as f:
        return json.load(f)


@pytest.fixture(scope="session")
def queries_by_category(evaluation_dataset) -> Dict[str, List[Dict]]:
    """
    Group evaluation queries by category.

    Returns:
        Dict mapping category name to list of query dicts.
    """
    by_category = {}
    for query in evaluation_dataset.get("queries", []):
        category = query.get("category", "unknown")
        if category not in by_category:
            by_category[category] = []
        by_category[category].append(query)
    return by_category


@pytest.fixture(scope="session")
def rag_query_function() -> Optional[Callable]:
    """
    Get the RAG query function from mcp-rag-server.

    This fixture attempts to connect to the RAG server and return
    a callable that performs semantic search.

    Returns:
        Callable that takes (query: str, top_k: int) and returns list of chunks,
        or None if RAG server is not available.
    """
    # Try to import MCP client or use HTTP endpoint
    # The mcp-rag-server typically runs as a separate process
    # We'll create a wrapper that calls it via subprocess or HTTP

    try:
        import subprocess
        import json

        # Check if mcp-rag-server is available
        rag_server_path = Path.home() / ".claude" / "mcp-servers" / "mcp-rag-server"
        if not rag_server_path.exists():
            return None

        def query_rag(query: str, top_k: int = DEFAULT_RAG_TOP_K) -> List[Dict]:
            """
            Query the RAG server for relevant code snippets.

            Args:
                query: Natural language query
                top_k: Number of results to return

            Returns:
                List of dicts with 'content', 'file_path', 'score' keys
            """
            # For testing purposes, we'll mock this since MCP server
            # communication requires the Claude Code runtime context
            # In production, this would use the actual MCP client
            return []

        return query_rag

    except Exception as e:
        print(f"Warning: Could not initialize RAG query function: {e}")
        return None


@pytest.fixture(scope="session")
def mock_rag_responses() -> Dict[str, List[Dict]]:
    """
    Provide mock RAG responses for testing when server is unavailable.

    This allows tests to run without the actual RAG server by providing
    pre-computed responses for the evaluation queries.
    """
    # Mock responses based on expected RAG behavior
    # In production, these would be replaced with actual RAG server calls
    return {
        "How does execute_intent_to_broker work?": [
            {
                "content": "def execute_intent_to_broker(intent): Submit intent directly to TradeStation paper trading API...",
                "file_path": "run_futures_strategies.py",
                "score": 0.95,
                "start_line": 194,
                "end_line": 364
            }
        ],
        "What gates are in the final gate stack?": [
            {
                "content": "GATE_ORDER = ['PositionLimitGate', 'ExitEngineGuardGate', 'ProtectionPolicyGate'...",
                "file_path": "final_gate_stack.py",
                "score": 0.92,
                "start_line": 198,
                "end_line": 216
            }
        ]
    }


@pytest.fixture(scope="session")
def ragas_evaluator():
    """
    Create RAGAS evaluator instance.

    Returns:
        RAGAS evaluate function configured with standard metrics.

    Raises:
        pytest.skip if RAGAS is not installed.
    """
    try:
        from ragas import evaluate
        from ragas.metrics import (
            context_precision,
            context_recall,
            faithfulness,
            answer_relevancy
        )

        # Return a wrapper that configures the evaluator
        def run_evaluation(dataset, metrics=None):
            """
            Run RAGAS evaluation on a dataset.

            Args:
                dataset: RAGAS Dataset object
                metrics: List of metrics to evaluate (default: all)

            Returns:
                RAGAS evaluation results
            """
            if metrics is None:
                metrics = [
                    context_precision,
                    context_recall,
                    faithfulness,
                    answer_relevancy
                ]
            return evaluate(dataset, metrics=metrics)

        return run_evaluation

    except ImportError:
        pytest.skip("RAGAS not installed. Install with: pip install ragas")


@pytest.fixture(scope="session")
def llm_model():
    """
    Get LLM model for RAGAS evaluation.

    This can be shared with DeepEval tests if needed.
    Defaults to using OpenAI if available.
    """
    # Check for OpenAI API key
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        pytest.skip("OPENAI_API_KEY not set. Required for RAGAS evaluation.")

    try:
        from langchain_openai import ChatOpenAI
        return ChatOpenAI(
            model="gpt-4",
            temperature=0,
            api_key=api_key
        )
    except ImportError:
        pytest.skip("langchain-openai not installed. Install with: pip install langchain-openai")


@pytest.fixture(scope="session")
def embeddings_model():
    """
    Get embeddings model for RAGAS evaluation.

    Uses OpenAI embeddings by default.
    """
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        pytest.skip("OPENAI_API_KEY not set. Required for RAGAS evaluation.")

    try:
        from langchain_openai import OpenAIEmbeddings
        return OpenAIEmbeddings(api_key=api_key)
    except ImportError:
        pytest.skip("langchain-openai not installed. Install with: pip install langchain-openai")


# =============================================================================
# HELPER FUNCTIONS
# =============================================================================


def create_ragas_dataset(queries: List[Dict], rag_responses: Dict[str, List[Dict]]):
    """
    Create a RAGAS Dataset from queries and RAG responses.

    Args:
        queries: List of query dicts from evaluation_dataset.json
        rag_responses: Dict mapping questions to RAG response lists

    Returns:
        RAGAS Dataset object
    """
    try:
        from ragas import Dataset
        from datasets import Dataset as HFDataset

        data = {
            "question": [],
            "contexts": [],
            "answer": [],
            "ground_truth": []
        }

        for query in queries:
            question = query["question"]
            responses = rag_responses.get(question, [])

            # Extract context strings from RAG responses
            contexts = [r.get("content", "") for r in responses]

            # Generate answer from contexts (simplified for testing)
            # In production, this would use an LLM to generate answers
            answer = " ".join(contexts[:3]) if contexts else "No relevant context found."

            data["question"].append(question)
            data["contexts"].append(contexts)
            data["answer"].append(answer)
            data["ground_truth"].append(query["ground_truth_answer"])

        return HFDataset.from_dict(data)

    except ImportError:
        return None


def check_metric_threshold(metric_name: str, score: float, thresholds: Dict[str, float]) -> bool:
    """
    Check if a metric score meets its threshold.

    Args:
        metric_name: Name of the metric
        score: Computed score
        thresholds: Dict of metric name -> threshold

    Returns:
        True if score meets or exceeds threshold
    """
    threshold = thresholds.get(metric_name, 0.0)
    return score >= threshold


# =============================================================================
# PYTEST CONFIGURATION
# =============================================================================


def pytest_configure(config):
    """Register custom markers for RAGAS tests."""
    config.addinivalue_line(
        "markers", "ragas: mark test as a RAGAS RAG evaluation test"
    )
    config.addinivalue_line(
        "markers", "requires_rag_server: test requires running RAG server"
    )
    config.addinivalue_line(
        "markers", "requires_openai: test requires OpenAI API key"
    )
