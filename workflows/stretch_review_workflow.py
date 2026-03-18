"""
Stretch Review Temporal Workflow

Automated 12-hour trading performance review workflow.
Runs twice daily:
- 4:00 PM ET: End of RTH review
- 10:00 AM ET: Post-RTH-open Globex review

This workflow:
1. Loads position data from FuturesPositionLedger
2. Calculates trade metrics and P&L
3. Analyzes strategy performance
4. Identifies risk events
5. Generates recommendations
6. Produces markdown report using template-specialist infrastructure
7. Sends notifications for critical findings

Langfuse Integration:
- Full tracing of workflow execution
- Scoring of report quality
- Session-level observability
"""

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional
import asyncio
import logging

from temporalio import activity, workflow
from temporalio.common import RetryPolicy
from temporalio.exceptions import ApplicationError

logger = logging.getLogger(__name__)

# =============================================================================
# DATA CLASSES
# =============================================================================


@dataclass
class StretchReviewInput:
    """Input for stretch review workflow."""

    review_type: str  # "RTH" or "GLOBEX"
    date_override: Optional[str] = None  # YYYY-MM-DD format, None = today
    symbols: Optional[List[str]] = None  # None = all symbols
    report_format: str = "markdown"  # "markdown" or "json"


@dataclass
class StretchReviewOutput:
    """Output from stretch review workflow."""

    review_type: str
    review_date: str
    report_path: str
    total_trades: int
    net_pnl: float
    win_rate: float
    critical_findings: List[str]
    execution_time_seconds: float
    langfuse_trace_id: Optional[str] = None


@dataclass
class TradeMetrics:
    """Aggregated trade metrics for a stretch."""

    total_trades: int
    wins: int
    losses: int
    win_rate: float
    profit_factor: float
    avg_winner: float
    avg_loser: float
    largest_winner: float
    largest_loser: float
    largest_winner_id: Optional[str] = None
    largest_loser_id: Optional[str] = None
    total_contracts: int = 0


@dataclass
class PnLSummary:
    """P&L summary for a stretch."""

    gross_pnl: float
    net_pnl: float
    pnl_by_symbol: Dict[str, float]
    commission_estimate: float


@dataclass
class StrategyPerformance:
    """Performance metrics for a single strategy."""

    strategy_name: str
    trade_count: int
    win_rate: float
    avg_pnl: float
    total_pnl: float
    status: str  # "OK" or "FLAG"


@dataclass
class RiskEvent:
    """A risk event detected during the stretch."""

    event_type: str
    count: int
    details: str
    position_ids: List[str]


@dataclass
class PositionData:
    """Filtered position data for analysis."""

    positions: List[Dict[str, Any]]
    session_type: str
    date_range: tuple  # (start, end)


# =============================================================================
# ACTIVITIES
# =============================================================================


@activity.defn
async def load_position_data(
    review_type: str,
    date_override: Optional[str] = None,
    symbols: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """
    Load and filter positions by session type.

    Args:
        review_type: "RTH" or "GLOBEX"
        date_override: Specific date to analyze (YYYY-MM-DD)
        symbols: Symbols to include (None = all)

    Returns:
        Dictionary with positions and metadata
    """
    # Langfuse span for this activity
    try:
        from infrastructure.langfuse_client import (
            create_span_manual,
            end_span,
            LANGFUSE_AVAILABLE,
        )
    except ImportError:
        LANGFUSE_AVAILABLE = False
        create_span_manual = None
        end_span = None

    span = None
    if LANGFUSE_AVAILABLE and create_span_manual:
        span = create_span_manual(
            name="load_position_data",
            metadata={"review_type": review_type, "date_override": date_override},
        )

    try:
        from futures_position_ledger import FuturesPositionLedger, PositionStatus

        ledger = FuturesPositionLedger()
        all_positions = ledger.get_closed_positions()

        # Filter by session type
        filtered = [
            p for p in all_positions
            if getattr(p, 'session_type', None) == review_type
        ]

        # Filter by date if specified
        if date_override:
            target_date = datetime.strptime(date_override, "%Y-%m-%d").date()
            filtered = [
                p for p in filtered
                if p.exit_timestamp_utc and p.exit_timestamp_utc.date() == target_date
            ]

        # Filter by symbols if specified
        if symbols:
            symbols_set = set(s.upper() for s in symbols)
            filtered = [p for p in filtered if p.symbol.upper() in symbols_set]

        # Convert to dicts for serialization
        positions_dict = [
            {
                "position_id": p.position_id,
                "symbol": p.symbol,
                "side": p.side,
                "contracts": p.contracts,
                "entry_price": p.entry_price,
                "exit_price": p.exit_price,
                "pnl": p.pnl,
                "session_type": getattr(p, 'session_type', None),
                "strategy_name": getattr(p, 'strategy_name', 'unknown'),
                "exit_reason": getattr(p, 'exit_reason', None),
                "entry_timestamp": str(p.entry_timestamp_utc) if p.entry_timestamp_utc else None,
                "exit_timestamp": str(p.exit_timestamp_utc) if p.exit_timestamp_utc else None,
            }
            for p in filtered
        ]

        result = {
            "positions": positions_dict,
            "session_type": review_type,
            "count": len(positions_dict),
            "date_filter": date_override,
        }

        if span and end_span:
            end_span(span, output={"count": len(positions_dict)})

        return result

    except Exception as e:
        logger.error(f"Failed to load position data: {e}")
        if span and end_span:
            end_span(span, level="ERROR", metadata={"error": str(e)})
        raise ApplicationError(f"DataLoadError: {e}", non_retryable=False)


@activity.defn
async def calculate_metrics(positions: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Calculate trade metrics from position data.

    Args:
        positions: List of position dictionaries

    Returns:
        Trade metrics dictionary
    """
    if not positions:
        return {
            "total_trades": 0,
            "wins": 0,
            "losses": 0,
            "win_rate": 0.0,
            "profit_factor": 0.0,
            "avg_winner": 0.0,
            "avg_loser": 0.0,
            "largest_winner": 0.0,
            "largest_loser": 0.0,
            "total_contracts": 0,
        }

    wins = [p for p in positions if p.get("pnl", 0) > 0]
    losses = [p for p in positions if p.get("pnl", 0) < 0]

    total_wins = sum(p.get("pnl", 0) for p in wins)
    total_losses = abs(sum(p.get("pnl", 0) for p in losses))

    profit_factor = total_wins / total_losses if total_losses > 0 else float('inf')

    # Find largest winner/loser
    if wins:
        largest_winner_pos = max(wins, key=lambda p: p.get("pnl", 0))
        largest_winner = largest_winner_pos.get("pnl", 0)
        largest_winner_id = largest_winner_pos.get("position_id")
    else:
        largest_winner = 0.0
        largest_winner_id = None

    if losses:
        largest_loser_pos = min(losses, key=lambda p: p.get("pnl", 0))
        largest_loser = largest_loser_pos.get("pnl", 0)
        largest_loser_id = largest_loser_pos.get("position_id")
    else:
        largest_loser = 0.0
        largest_loser_id = None

    return {
        "total_trades": len(positions),
        "wins": len(wins),
        "losses": len(losses),
        "win_rate": (len(wins) / len(positions)) * 100 if positions else 0.0,
        "profit_factor": profit_factor if profit_factor != float('inf') else 999.99,
        "avg_winner": total_wins / len(wins) if wins else 0.0,
        "avg_loser": total_losses / len(losses) if losses else 0.0,
        "largest_winner": largest_winner,
        "largest_loser": largest_loser,
        "largest_winner_id": largest_winner_id,
        "largest_loser_id": largest_loser_id,
        "total_contracts": sum(p.get("contracts", 0) for p in positions),
    }


@activity.defn
async def calculate_pnl_summary(positions: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Calculate P&L summary including commission estimates.

    Args:
        positions: List of position dictionaries

    Returns:
        P&L summary dictionary
    """
    # Commission estimates per contract
    MICRO_COMMISSION = 2.50  # MES, MNQ, M2K, MCL, MGC
    STANDARD_COMMISSION = 4.50  # ES, NQ, RTY, CL, GC
    MICRO_SYMBOLS = {"MES", "MNQ", "M2K", "MCL", "MGC"}

    gross_pnl = sum(p.get("pnl", 0) for p in positions)

    # Calculate commissions
    total_commission = 0.0
    for p in positions:
        symbol = p.get("symbol", "").upper()
        contracts = p.get("contracts", 0)
        # Round-turn = 2x per contract
        if symbol in MICRO_SYMBOLS:
            total_commission += contracts * MICRO_COMMISSION * 2
        else:
            total_commission += contracts * STANDARD_COMMISSION * 2

    net_pnl = gross_pnl - total_commission

    # P&L by symbol
    pnl_by_symbol: Dict[str, float] = {}
    for p in positions:
        symbol = p.get("symbol", "UNKNOWN")
        pnl_by_symbol[symbol] = pnl_by_symbol.get(symbol, 0) + p.get("pnl", 0)

    return {
        "gross_pnl": gross_pnl,
        "net_pnl": net_pnl,
        "pnl_by_symbol": pnl_by_symbol,
        "commission_estimate": total_commission,
    }


@activity.defn
async def analyze_strategies(positions: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Analyze performance by strategy.

    Args:
        positions: List of position dictionaries

    Returns:
        List of strategy performance dictionaries
    """
    from collections import defaultdict

    by_strategy: Dict[str, List[Dict]] = defaultdict(list)
    for p in positions:
        strategy = p.get("strategy_name", "unknown")
        by_strategy[strategy].append(p)

    results = []
    for strategy_name, strat_positions in by_strategy.items():
        wins = [p for p in strat_positions if p.get("pnl", 0) > 0]
        total_pnl = sum(p.get("pnl", 0) for p in strat_positions)
        win_rate = (len(wins) / len(strat_positions)) * 100 if strat_positions else 0
        avg_pnl = total_pnl / len(strat_positions) if strat_positions else 0

        # Flag underperformers
        status = "OK"
        if win_rate < 40 or total_pnl < 0:
            status = "FLAG"

        results.append({
            "strategy_name": strategy_name,
            "trade_count": len(strat_positions),
            "win_rate": win_rate,
            "avg_pnl": avg_pnl,
            "total_pnl": total_pnl,
            "status": status,
        })

    # Sort by total P&L descending
    results.sort(key=lambda x: x["total_pnl"], reverse=True)
    return results


@activity.defn
async def analyze_exits(positions: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Analyze exit reasons and quality.

    Args:
        positions: List of position dictionaries

    Returns:
        Exit analysis dictionary
    """
    from collections import defaultdict

    by_exit_reason: Dict[str, List[Dict]] = defaultdict(list)
    for p in positions:
        reason = p.get("exit_reason", "UNKNOWN")
        by_exit_reason[reason].append(p)

    total = len(positions) if positions else 1

    exit_analysis = []
    for reason, reason_positions in by_exit_reason.items():
        count = len(reason_positions)
        pct = (count / total) * 100
        avg_pnl = sum(p.get("pnl", 0) for p in reason_positions) / count if count else 0

        exit_analysis.append({
            "exit_reason": reason,
            "count": count,
            "percentage": pct,
            "avg_pnl": avg_pnl,
        })

    # Check for concerning patterns
    warnings = []
    sl_exits = by_exit_reason.get("SL", []) + by_exit_reason.get("STOP_LOSS", [])
    if len(sl_exits) > total * 0.6:
        warnings.append("Stop loss exits exceed 60% - review entry timing")

    return {
        "exit_analysis": exit_analysis,
        "warnings": warnings,
    }


@activity.defn
async def identify_risk_events(
    positions: List[Dict[str, Any]],
    review_type: str,
) -> List[Dict[str, Any]]:
    """
    Identify risk events during the stretch.

    Args:
        positions: List of position dictionaries
        review_type: "RTH" or "GLOBEX"

    Returns:
        List of risk event dictionaries
    """
    risk_events = []

    # Check for protective exit triggers
    protective_exits = [
        p for p in positions
        if p.get("exit_reason") in ("SL", "STOP_LOSS", "PROTECTIVE_EXIT")
    ]
    if protective_exits:
        risk_events.append({
            "event_type": "Stop Loss Triggers",
            "count": len(protective_exits),
            "details": f"{len(protective_exits)} protective exits triggered",
            "position_ids": [p.get("position_id") for p in protective_exits],
        })

    # Check for large losses (outliers)
    large_losses = [
        p for p in positions
        if p.get("pnl", 0) < -500  # $500 threshold
    ]
    if large_losses:
        risk_events.append({
            "event_type": "Large Loss Alert",
            "count": len(large_losses),
            "details": f"{len(large_losses)} trades with losses > $500",
            "position_ids": [p.get("position_id") for p in large_losses],
        })

    # TODO: Add gate denial analysis when log parsing is implemented

    return risk_events


@activity.defn
async def generate_recommendations(
    metrics: Dict[str, Any],
    strategies: List[Dict[str, Any]],
    risk_events: List[Dict[str, Any]],
    exit_analysis: Dict[str, Any],
) -> List[Dict[str, Any]]:
    """
    Generate actionable recommendations based on analysis.

    Args:
        metrics: Trade metrics
        strategies: Strategy performance list
        risk_events: Risk events list
        exit_analysis: Exit analysis data

    Returns:
        List of recommendation dictionaries
    """
    recommendations = []

    # Check overall win rate
    if metrics.get("win_rate", 100) < 40:
        recommendations.append({
            "priority": "HIGH",
            "category": "Performance",
            "recommendation": f"Win rate ({metrics.get('win_rate', 0):.1f}%) below 40% threshold - review entry criteria",
        })

    # Check profit factor
    pf = metrics.get("profit_factor", 1)
    if pf < 1.0:
        recommendations.append({
            "priority": "CRITICAL",
            "category": "Performance",
            "recommendation": f"Profit factor ({pf:.2f}) below 1.0 - system is losing money",
        })

    # Check flagged strategies
    flagged = [s for s in strategies if s.get("status") == "FLAG"]
    for s in flagged:
        recommendations.append({
            "priority": "MEDIUM",
            "category": "Strategy",
            "recommendation": f"Strategy '{s.get('strategy_name')}' underperforming (win rate: {s.get('win_rate', 0):.1f}%, P&L: ${s.get('total_pnl', 0):.2f})",
        })

    # Check exit warnings
    for warning in exit_analysis.get("warnings", []):
        recommendations.append({
            "priority": "MEDIUM",
            "category": "Exits",
            "recommendation": warning,
        })

    # Check risk events
    for event in risk_events:
        if event.get("event_type") == "Large Loss Alert":
            recommendations.append({
                "priority": "HIGH",
                "category": "Risk",
                "recommendation": f"Investigate large losses: {event.get('details')}",
            })

    # If no issues, confirm nominal
    if not recommendations:
        recommendations.append({
            "priority": "INFO",
            "category": "Summary",
            "recommendation": "No concerns - performance nominal for this stretch",
        })

    # Sort by priority
    priority_order = {"CRITICAL": 0, "HIGH": 1, "MEDIUM": 2, "LOW": 3, "INFO": 4}
    recommendations.sort(key=lambda x: priority_order.get(x.get("priority", "INFO"), 5))

    return recommendations


@activity.defn
async def produce_report(
    review_type: str,
    review_date: str,
    metrics: Dict[str, Any],
    pnl_summary: Dict[str, Any],
    strategies: List[Dict[str, Any]],
    exit_analysis: Dict[str, Any],
    risk_events: List[Dict[str, Any]],
    recommendations: List[Dict[str, Any]],
    positions: List[Dict[str, Any]],
) -> str:
    """
    Produce the final markdown report.

    Args:
        review_type: "RTH" or "GLOBEX"
        review_date: Date string (YYYY-MM-DD)
        metrics: Trade metrics
        pnl_summary: P&L summary
        strategies: Strategy performance
        exit_analysis: Exit analysis
        risk_events: Risk events
        recommendations: Recommendations
        positions: Original positions for trade log

    Returns:
        Path to the generated report file
    """
    import os
    from pathlib import Path

    # Ensure output directory exists
    output_dir = Path("ledgers/stretch-reviews")
    output_dir.mkdir(parents=True, exist_ok=True)

    report_filename = f"STRETCH_REVIEW_{review_type}_{review_date}.md"
    report_path = output_dir / report_filename

    # Build report content
    report_lines = []

    # Header
    report_lines.append("# Futures Trading Stretch Review")
    report_lines.append("")
    report_lines.append("## Summary")
    report_lines.append(f"- **Review Type**: {review_type}")
    report_lines.append(f"- **Date**: {review_date}")
    report_lines.append(f"- **Total Trades**: {metrics.get('total_trades', 0)}")
    report_lines.append(f"- **Net P&L**: ${pnl_summary.get('net_pnl', 0):.2f}")
    report_lines.append(f"- **Win Rate**: {metrics.get('win_rate', 0):.1f}%")
    report_lines.append("")

    # Critical findings (if any)
    critical = [r for r in recommendations if r.get("priority") in ("CRITICAL", "HIGH")]
    if critical:
        report_lines.append("### ⚠️ Critical Findings")
        for r in critical:
            report_lines.append(f"- **{r.get('priority')}**: {r.get('recommendation')}")
        report_lines.append("")

    # Trade Metrics
    report_lines.append("## Trade Metrics")
    report_lines.append("")
    report_lines.append("| Metric | Value |")
    report_lines.append("|--------|-------|")
    report_lines.append(f"| Total Trades | {metrics.get('total_trades', 0)} |")
    report_lines.append(f"| Wins / Losses | {metrics.get('wins', 0)} / {metrics.get('losses', 0)} |")
    report_lines.append(f"| Win Rate | {metrics.get('win_rate', 0):.1f}% |")
    report_lines.append(f"| Profit Factor | {metrics.get('profit_factor', 0):.2f} |")
    report_lines.append(f"| Avg Winner | ${metrics.get('avg_winner', 0):.2f} |")
    report_lines.append(f"| Avg Loser | ${metrics.get('avg_loser', 0):.2f} |")
    report_lines.append(f"| Largest Winner | ${metrics.get('largest_winner', 0):.2f} ({metrics.get('largest_winner_id', 'N/A')}) |")
    report_lines.append(f"| Largest Loser | ${metrics.get('largest_loser', 0):.2f} ({metrics.get('largest_loser_id', 'N/A')}) |")
    report_lines.append(f"| Total Contracts | {metrics.get('total_contracts', 0)} |")
    report_lines.append("")

    # P&L by Symbol
    report_lines.append("## P&L by Symbol")
    report_lines.append("")
    report_lines.append("| Symbol | Trades | P&L | Contribution |")
    report_lines.append("|--------|--------|-----|--------------|")

    total_pnl = pnl_summary.get("gross_pnl", 0) or 1  # Avoid div by zero
    for symbol, pnl in sorted(pnl_summary.get("pnl_by_symbol", {}).items()):
        # Count trades for symbol
        symbol_trades = len([p for p in positions if p.get("symbol") == symbol])
        contribution = (pnl / total_pnl) * 100 if total_pnl != 0 else 0
        report_lines.append(f"| {symbol} | {symbol_trades} | ${pnl:.2f} | {contribution:.1f}% |")

    report_lines.append(f"| **TOTAL** | {metrics.get('total_trades', 0)} | **${pnl_summary.get('gross_pnl', 0):.2f}** | 100% |")
    report_lines.append(f"| Commissions | - | -${pnl_summary.get('commission_estimate', 0):.2f} | - |")
    report_lines.append(f"| **NET** | - | **${pnl_summary.get('net_pnl', 0):.2f}** | - |")
    report_lines.append("")

    # Strategy Performance
    report_lines.append("## Strategy Performance")
    report_lines.append("")
    report_lines.append("| Strategy | Trades | Win Rate | Avg P&L | Total P&L | Status |")
    report_lines.append("|----------|--------|----------|---------|-----------|--------|")
    for s in strategies:
        status_emoji = "✅" if s.get("status") == "OK" else "⚠️"
        report_lines.append(
            f"| {s.get('strategy_name', 'unknown')} | {s.get('trade_count', 0)} | "
            f"{s.get('win_rate', 0):.1f}% | ${s.get('avg_pnl', 0):.2f} | "
            f"${s.get('total_pnl', 0):.2f} | {status_emoji} {s.get('status', 'OK')} |"
        )
    report_lines.append("")

    # Exit Analysis
    report_lines.append("## Exit Analysis")
    report_lines.append("")
    report_lines.append("| Exit Reason | Count | Pct | Avg P&L |")
    report_lines.append("|-------------|-------|-----|---------|")
    for e in exit_analysis.get("exit_analysis", []):
        report_lines.append(
            f"| {e.get('exit_reason', 'UNKNOWN')} | {e.get('count', 0)} | "
            f"{e.get('percentage', 0):.1f}% | ${e.get('avg_pnl', 0):.2f} |"
        )
    report_lines.append("")

    # Risk Events
    report_lines.append("## Risk Events")
    report_lines.append("")
    if risk_events:
        report_lines.append("| Event Type | Count | Details |")
        report_lines.append("|------------|-------|---------|")
        for event in risk_events:
            report_lines.append(
                f"| {event.get('event_type', 'Unknown')} | {event.get('count', 0)} | "
                f"{event.get('details', '')} |"
            )
    else:
        report_lines.append("_No risk events detected during this stretch._")
    report_lines.append("")

    # Recommendations
    report_lines.append("## Recommendations")
    report_lines.append("")
    for i, r in enumerate(recommendations, 1):
        priority = r.get("priority", "INFO")
        emoji = {"CRITICAL": "🔴", "HIGH": "🟠", "MEDIUM": "🟡", "LOW": "🟢", "INFO": "ℹ️"}.get(priority, "")
        report_lines.append(f"{i}. {emoji} **{priority}** [{r.get('category', 'General')}]: {r.get('recommendation', '')}")
    report_lines.append("")

    # Trade Log (abbreviated)
    report_lines.append("## Trade Log")
    report_lines.append("")
    if positions:
        report_lines.append("| Position ID | Symbol | Side | Entry | Exit | P&L | Strategy | Exit Reason |")
        report_lines.append("|-------------|--------|------|-------|------|-----|----------|-------------|")
        for p in positions[:20]:  # Limit to 20 trades
            report_lines.append(
                f"| {p.get('position_id', 'N/A')[:8]}... | {p.get('symbol', '')} | "
                f"{p.get('side', '')} | {p.get('entry_price', 0):.2f} | "
                f"{p.get('exit_price', 0):.2f} | ${p.get('pnl', 0):.2f} | "
                f"{p.get('strategy_name', 'unknown')} | {p.get('exit_reason', 'N/A')} |"
            )
        if len(positions) > 20:
            report_lines.append(f"| ... | ... | ... | ... | ... | ... | ... | ... |")
            report_lines.append(f"_({len(positions) - 20} more trades not shown)_")
    else:
        report_lines.append("_No trades executed during this stretch._")
    report_lines.append("")

    # Footer
    report_lines.append("---")
    report_lines.append(f"_Generated at {datetime.now(timezone.utc).isoformat()} UTC_")

    # Write report
    report_content = "\n".join(report_lines)
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(report_content)

    logger.info(f"Stretch review report written to: {report_path}")
    return str(report_path)


# =============================================================================
# WORKFLOW DEFINITION
# =============================================================================


@workflow.defn
class StretchReviewWorkflow:
    """
    Temporal workflow for automated stretch reviews.

    Runs twice daily (RTH close and post-RTH-open) to analyze trading performance.
    """

    @workflow.run
    async def run(self, input: StretchReviewInput) -> StretchReviewOutput:
        """Execute the stretch review workflow."""
        import time
        start_time = time.time()

        # Default retry policy
        retry_policy = RetryPolicy(
            initial_interval=timedelta(seconds=10),
            maximum_interval=timedelta(minutes=5),
            maximum_attempts=3,
        )

        # Determine review date
        review_date = input.date_override or datetime.now(timezone.utc).strftime("%Y-%m-%d")

        # Step 1: Load position data
        position_data = await workflow.execute_activity(
            load_position_data,
            args=[input.review_type, input.date_override, input.symbols],
            start_to_close_timeout=timedelta(minutes=2),
            retry_policy=retry_policy,
        )

        positions = position_data.get("positions", [])

        # Step 2: Calculate metrics (parallel with P&L)
        metrics_task = workflow.execute_activity(
            calculate_metrics,
            args=[positions],
            start_to_close_timeout=timedelta(minutes=1),
            retry_policy=retry_policy,
        )

        pnl_task = workflow.execute_activity(
            calculate_pnl_summary,
            args=[positions],
            start_to_close_timeout=timedelta(minutes=1),
            retry_policy=retry_policy,
        )

        metrics, pnl_summary = await asyncio.gather(metrics_task, pnl_task)

        # Step 3: Analyze strategies and exits (parallel)
        strategies_task = workflow.execute_activity(
            analyze_strategies,
            args=[positions],
            start_to_close_timeout=timedelta(minutes=1),
            retry_policy=retry_policy,
        )

        exits_task = workflow.execute_activity(
            analyze_exits,
            args=[positions],
            start_to_close_timeout=timedelta(minutes=1),
            retry_policy=retry_policy,
        )

        strategies, exit_analysis = await asyncio.gather(strategies_task, exits_task)

        # Step 4: Identify risk events
        risk_events = await workflow.execute_activity(
            identify_risk_events,
            args=[positions, input.review_type],
            start_to_close_timeout=timedelta(minutes=1),
            retry_policy=retry_policy,
        )

        # Step 5: Generate recommendations
        recommendations = await workflow.execute_activity(
            generate_recommendations,
            args=[metrics, strategies, risk_events, exit_analysis],
            start_to_close_timeout=timedelta(minutes=1),
            retry_policy=retry_policy,
        )

        # Step 6: Produce report
        report_path = await workflow.execute_activity(
            produce_report,
            args=[
                input.review_type,
                review_date,
                metrics,
                pnl_summary,
                strategies,
                exit_analysis,
                risk_events,
                recommendations,
                positions,
            ],
            start_to_close_timeout=timedelta(minutes=2),
            retry_policy=retry_policy,
        )

        # Calculate execution time
        execution_time = time.time() - start_time

        # Extract critical findings
        critical_findings = [
            r.get("recommendation", "")
            for r in recommendations
            if r.get("priority") in ("CRITICAL", "HIGH")
        ]

        return StretchReviewOutput(
            review_type=input.review_type,
            review_date=review_date,
            report_path=report_path,
            total_trades=metrics.get("total_trades", 0),
            net_pnl=pnl_summary.get("net_pnl", 0),
            win_rate=metrics.get("win_rate", 0),
            critical_findings=critical_findings,
            execution_time_seconds=execution_time,
        )


# =============================================================================
# HELPER FUNCTIONS
# =============================================================================


async def run_stretch_review(
    review_type: str,
    date_override: Optional[str] = None,
    symbols: Optional[List[str]] = None,
) -> StretchReviewOutput:
    """
    Convenience function to run a stretch review manually.

    Args:
        review_type: "RTH" or "GLOBEX"
        date_override: Specific date (YYYY-MM-DD) or None for today
        symbols: Symbols to include or None for all

    Returns:
        StretchReviewOutput with results

    Example:
        output = await run_stretch_review("RTH", "2026-02-09")
        print(f"Report at: {output.report_path}")
    """
    from temporalio.client import Client

    client = await Client.connect("localhost:7233")

    workflow_id = f"stretch-review-{review_type}-{date_override or datetime.now().strftime('%Y-%m-%d')}"

    result = await client.execute_workflow(
        StretchReviewWorkflow.run,
        StretchReviewInput(
            review_type=review_type,
            date_override=date_override,
            symbols=symbols,
        ),
        id=workflow_id,
        task_queue="stretch-review-queue",
    )

    return result
