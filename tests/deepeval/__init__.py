"""
DeepEval test suite for LLM trade decision quality evaluation.

This package contains pytest-compatible tests using DeepEval's GEval metric
to evaluate trade decision quality from LLM-based trading systems.

Test Categories:
- Bullish setups: Long entry decisions based on support levels, divergences
- Bearish setups: Short entry decisions based on resistance breaks, momentum
- Hold/No-trade: Scenarios where staying flat is the correct decision
- High volatility: VIX-based rejection of otherwise valid setups

Run with: pytest tests/deepeval/ -v
"""
