"""
RAGAS evaluation suite for RAG retrieval quality assessment.

This package contains pytest-compatible tests using RAGAS metrics
to evaluate the mcp-rag-server's semantic search quality over the
AlgoTrendy v6 codebase.

Metrics evaluated:
- context_precision: How much of the retrieved context is relevant
- context_recall: How much of the relevant context was retrieved
- faithfulness: Whether the answer is faithful to the retrieved context
- answer_relevancy: How relevant the answer is to the question

Test Categories:
- broker_integration: TradeStation API, order submission
- gate_architecture: Gate stack, admission logic
- position_management: Ledger, position tracking
- risk_management: Stop loss, risk gates
- data_access: Market data, tick ingestion

Run with: pytest tests/ragas/ -v
Or standalone: python scripts/run_ragas_eval.py
"""
