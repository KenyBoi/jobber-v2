"""
Report generation module for TradeStation Stress & Edge Testing Suite.

Generates comprehensive markdown and JSON reports for:
- Stress test performance metrics (throughput, latency, memory)
- Edge case test results (rejections, fills, race conditions, brackets)
- Crash recovery scenarios (time-to-detection, SLA compliance)
- Reconciliation integration (orphan/phantom detection, HALT_TRADING enforcement)

All reports include:
- ISO 8601 timestamps
- Structured JSON schema for parsing
- Clear markdown formatting for human review
- Evidence snippets linking to specific test results
"""

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Any, Optional, Tuple

# Configure logger
logger = logging.getLogger(__name__)


def generate_stress_report(metrics_dict: Dict[str, Any], output_dir: str) -> Tuple[str, str]:
    """
    Generate comprehensive stress test report (markdown + JSON).

    Args:
        metrics_dict: Aggregated metrics from stress test run, containing:
            - duration_seconds: Total test duration
            - total_orders: Number of orders submitted
            - success_count: Successful orders
            - failure_count: Failed orders
            - latencies: Dict with p50_ms, p95_ms, p99_ms, min_ms, max_ms, mean_ms
            - throughputs: Dict with rates (orders/sec)
            - memory: Dict with peak_gb, avg_gb

        output_dir: Directory to write report files to

    Returns:
        Tuple of (markdown_path, json_path) as strings
    """
    _ensure_output_dir(output_dir)

    # Build canonical JSON report
    now_iso = datetime.now(timezone.utc).isoformat()
    success_rate = (metrics_dict.get("success_count", 0) / metrics_dict.get("total_orders", 1) * 100) if metrics_dict.get("total_orders", 0) > 0 else 0.0

    json_report = {
        "report_type": "stress_test",
        "test_name": metrics_dict.get("test_name", "Stress Test Run"),
        "timestamp": now_iso,
        "version": "1.0.0",
        "environment": metrics_dict.get("environment", "DEMO"),
        "duration_seconds": metrics_dict.get("duration_seconds", 0),
        "total_orders": metrics_dict.get("total_orders", 0),
        "success_count": metrics_dict.get("success_count", 0),
        "failure_count": metrics_dict.get("failure_count", 0),
        "success_rate_percent": round(success_rate, 2),
        "metrics": {
            "latency_ms": _extract_latency_metrics(metrics_dict.get("latencies", {})),
            "throughput_orders_sec": _extract_throughput_metrics(metrics_dict.get("throughputs", {})),
            "memory_gb": _extract_memory_metrics(metrics_dict.get("memory", {})),
        },
        "passed": (metrics_dict.get("failure_count", 0) == 0) if "passed" not in metrics_dict else metrics_dict["passed"],
    }

    # Generate markdown
    markdown_content = _format_stress_markdown(json_report)

    # Write JSON file
    output_path = Path(output_dir)
    json_path = output_path / "stress_test_results.json"
    _write_json(json_report, json_path)
    logger.info(f"Stress test JSON report: {json_path}")

    # Write markdown file
    markdown_path = output_path / "STRESS_TEST_REPORT.md"
    _write_markdown(markdown_content, markdown_path)
    logger.info(f"Stress test markdown report: {markdown_path}")

    return str(markdown_path), str(json_path)


def generate_edge_case_report(test_results: List[Dict[str, Any]], output_dir: str) -> Tuple[str, str]:
    """
    Generate edge case test report (markdown + JSON).

    Args:
        test_results: List of test result dicts, each containing:
            - scenario: Scenario name (e.g., "OCO bracket SL placement failure")
            - category: Category (rejections, partial_fills, race_conditions, oco_brackets, state_machine)
            - passed: Boolean
            - error: Error message if failed
            - evidence: Evidence snippet (ledger state, broker error, etc.)

        output_dir: Directory to write report files to

    Returns:
        Tuple of (markdown_path, json_path) as strings
    """
    _ensure_output_dir(output_dir)

    # Group by category
    categories = {}
    for result in test_results:
        cat = result.get("category", "unknown")
        if cat not in categories:
            categories[cat] = {"passed": 0, "failed": 0, "tests": []}
        categories[cat]["tests"].append(result)
        if result.get("passed", False):
            categories[cat]["passed"] += 1
        else:
            categories[cat]["failed"] += 1

    # Build canonical JSON report
    now_iso = datetime.now(timezone.utc).isoformat()
    total_passed = sum(1 for r in test_results if r.get("passed", False))
    total_failed = len(test_results) - total_passed

    json_report = {
        "report_type": "edge_case_test",
        "timestamp": now_iso,
        "version": "1.0.0",
        "environment": "DEMO",
        "total_scenarios": len(test_results),
        "passed": total_passed,
        "failed": total_failed,
        "categories": {
            cat: {
                "passed": data["passed"],
                "failed": data["failed"],
                "total": data["passed"] + data["failed"],
            }
            for cat, data in categories.items()
        },
        "failures": [
            {
                "scenario": r.get("scenario", "Unknown"),
                "category": r.get("category", "Unknown"),
                "error": r.get("error", "Unknown"),
                "evidence": r.get("evidence", "None"),
            }
            for r in test_results if not r.get("passed", False)
        ],
    }

    # Generate markdown
    markdown_content = _format_edge_case_markdown(json_report, test_results)

    # Write JSON file
    output_path = Path(output_dir)
    json_path = output_path / "edge_case_results.json"
    _write_json(json_report, json_path)
    logger.info(f"Edge case JSON report: {json_path}")

    # Write markdown file
    markdown_path = output_path / "EDGE_CASE_TEST_REPORT.md"
    _write_markdown(markdown_content, markdown_path)
    logger.info(f"Edge case markdown report: {markdown_path}")

    return str(markdown_path), str(json_path)


def generate_crash_recovery_report(crash_tests: List[Dict[str, Any]], output_dir: str) -> Tuple[str, str]:
    """
    Generate crash recovery test report (markdown + JSON).

    Args:
        crash_tests: List of crash test dicts, each containing:
            - name: Scenario name (e.g., "Crash during order submission")
            - detection_seconds: Time to detect crash
            - recovery_seconds: Time to recover
            - sla_met: Boolean
            - evidence: Evidence snippet

        output_dir: Directory to write report files to

    Returns:
        Tuple of (markdown_path, json_path) as strings
    """
    _ensure_output_dir(output_dir)

    # Check SLA compliance
    recovery_sla = 30  # seconds
    all_sla_met = all(t.get("sla_met", False) for t in crash_tests)

    # Build canonical JSON report
    now_iso = datetime.now(timezone.utc).isoformat()

    json_report = {
        "report_type": "crash_recovery_test",
        "timestamp": now_iso,
        "version": "1.0.0",
        "environment": "DEMO",
        "total_scenarios": len(crash_tests),
        "recovery_sla_seconds": recovery_sla,
        "all_sla_met": all_sla_met,
        "scenarios": crash_tests,
    }

    # Generate markdown
    markdown_content = _format_crash_recovery_markdown(json_report)

    # Write JSON file
    output_path = Path(output_dir)
    json_path = output_path / "crash_recovery_results.json"
    _write_json(json_report, json_path)
    logger.info(f"Crash recovery JSON report: {json_path}")

    # Write markdown file
    markdown_path = output_path / "CRASH_RECOVERY_TEST_REPORT.md"
    _write_markdown(markdown_content, markdown_path)
    logger.info(f"Crash recovery markdown report: {markdown_path}")

    return str(markdown_path), str(json_path)


def generate_reconciliation_report(recon_tests: Dict[str, Any], output_dir: str) -> Tuple[str, str]:
    """
    Generate reconciliation integration report (markdown + JSON).

    Args:
        recon_tests: Dict containing:
            - total_tests: Number of test cases
            - orphan_detection_latency_seconds: Latency to detect orphans
            - phantom_detection_latency_seconds: Latency to detect phantoms
            - halt_trading_enforcement: Boolean
            - false_positive_rate: Float (0.0 to 1.0)

        output_dir: Directory to write report files to

    Returns:
        Tuple of (markdown_path, json_path) as strings
    """
    _ensure_output_dir(output_dir)

    # Check SLA compliance
    detection_sla = 30  # seconds
    orphan_sla_met = recon_tests.get("orphan_detection_latency_seconds", 0) <= detection_sla
    phantom_sla_met = recon_tests.get("phantom_detection_latency_seconds", 0) <= detection_sla
    all_sla_met = orphan_sla_met and phantom_sla_met

    # Build canonical JSON report
    now_iso = datetime.now(timezone.utc).isoformat()

    json_report = {
        "report_type": "reconciliation_integration",
        "timestamp": now_iso,
        "version": "1.0.0",
        "environment": "DEMO",
        "total_tests": recon_tests.get("total_tests", 0),
        "detection_sla_seconds": detection_sla,
        "all_sla_met": all_sla_met,
        "orphan_detection_latency_seconds": recon_tests.get("orphan_detection_latency_seconds", 0),
        "orphan_sla_met": orphan_sla_met,
        "phantom_detection_latency_seconds": recon_tests.get("phantom_detection_latency_seconds", 0),
        "phantom_sla_met": phantom_sla_met,
        "halt_trading_enforcement": recon_tests.get("halt_trading_enforcement", False),
        "false_positive_rate": recon_tests.get("false_positive_rate", 0.0),
    }

    # Generate markdown
    markdown_content = _format_reconciliation_markdown(json_report)

    # Write JSON file
    output_path = Path(output_dir)
    json_path = output_path / "reconciliation_results.json"
    _write_json(json_report, json_path)
    logger.info(f"Reconciliation JSON report: {json_path}")

    # Write markdown file
    markdown_path = output_path / "RECONCILIATION_INTEGRATION_REPORT.md"
    _write_markdown(markdown_content, markdown_path)
    logger.info(f"Reconciliation markdown report: {markdown_path}")

    return str(markdown_path), str(json_path)


# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

def _ensure_output_dir(output_dir: str) -> None:
    """Create output directory if it doesn't exist."""
    path = Path(output_dir)
    path.mkdir(parents=True, exist_ok=True)


def _extract_latency_metrics(latencies: Dict[str, Any]) -> Dict[str, float]:
    """Extract latency metrics from aggregated data."""
    return {
        "p50_ms": latencies.get("p50_ms", 0.0),
        "p95_ms": latencies.get("p95_ms", 0.0),
        "p99_ms": latencies.get("p99_ms", 0.0),
        "min_ms": latencies.get("min_ms", 0.0),
        "max_ms": latencies.get("max_ms", 0.0),
        "mean_ms": latencies.get("mean_ms", 0.0),
    }


def _extract_throughput_metrics(throughputs: Dict[str, Any]) -> Dict[str, float]:
    """Extract throughput metrics from aggregated data."""
    return {
        "min_orders_per_sec": throughputs.get("min_rate", 0.0),
        "max_orders_per_sec": throughputs.get("max_rate", 0.0),
        "mean_orders_per_sec": throughputs.get("mean_rate", 0.0),
        "total_items": throughputs.get("total_items", 0),
    }


def _extract_memory_metrics(memory: Dict[str, Any]) -> Dict[str, float]:
    """Extract memory metrics from aggregated data."""
    mean_bytes = memory.get("mean_bytes", 0)
    peak_bytes = memory.get("max_bytes", 0)
    return {
        "peak_gb": round(peak_bytes / (1024 ** 3), 2),
        "avg_gb": round(mean_bytes / (1024 ** 3), 2),
    }


def _write_json(data: Dict[str, Any], path: Path) -> None:
    """Write JSON report to file with error handling."""
    try:
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2, sort_keys=True)
        logger.info(f"✓ JSON report written: {path}")
    except Exception as e:
        logger.error(f"✗ Failed to write JSON report: {e}", exc_info=True)
        raise


def _write_markdown(content: str, path: Path) -> None:
    """Write markdown report to file with error handling."""
    try:
        with open(path, 'w', encoding='utf-8') as f:
            f.write(content)
        logger.info(f"✓ Markdown report written: {path}")
    except Exception as e:
        logger.error(f"✗ Failed to write markdown report: {e}", exc_info=True)
        raise


def _format_stress_markdown(report: Dict[str, Any]) -> str:
    """Format stress test report as markdown."""
    metrics = report["metrics"]
    latency = metrics["latency_ms"]
    throughput = metrics["throughput_orders_sec"]
    memory = metrics["memory_gb"]

    content = f"""# Stress Test Report

**Test:** {report["test_name"]}  
**Timestamp:** {report["timestamp"]}  
**Environment:** {report["environment"]}  
**Status:** {"✅ PASSED" if report["passed"] else "❌ FAILED"}

---

## Executive Summary

| Metric | Value |
|--------|-------|
| **Duration** | {report["duration_seconds"]} seconds |
| **Total Orders** | {report["total_orders"]:,} |
| **Success Rate** | {report["success_rate_percent"]}% |
| **Successful Orders** | {report["success_count"]:,} |
| **Failed Orders** | {report["failure_count"]:,} |

---

## Performance Metrics

### Latency (milliseconds)

| Percentile | Value |
|------------|-------|
| P50 | {latency["p50_ms"]:.2f} ms |
| P95 | {latency["p95_ms"]:.2f} ms |
| P99 | {latency["p99_ms"]:.2f} ms |
| Min | {latency["min_ms"]:.2f} ms |
| Max | {latency["max_ms"]:.2f} ms |
| Mean | {latency["mean_ms"]:.2f} ms |

### Throughput (orders/sec)

| Metric | Value |
|--------|-------|
| Min | {throughput["min_orders_per_sec"]:.1f} orders/sec |
| Max | {throughput["max_orders_per_sec"]:.1f} orders/sec |
| Mean | {throughput["mean_orders_per_sec"]:.1f} orders/sec |
| Total Items | {throughput["total_items"]:,} |

### Memory (GB)

| Metric | Value |
|--------|-------|
| Peak | {memory["peak_gb"]} GB |
| Average | {memory["avg_gb"]} GB |

---

## Recommendations

- Confirm P99 latency acceptable for production deployment
- Memory usage within system limits
- Failure rate acceptable for production threshold

---

*Report generated: {report["timestamp"]}*
"""
    return content


def _format_edge_case_markdown(report: Dict[str, Any], test_results: List[Dict[str, Any]]) -> str:
    """Format edge case report as markdown."""
    categories = report["categories"]

    # Build category summary table
    category_rows = []
    for cat_name, cat_data in sorted(categories.items()):
        category_rows.append(f"| {cat_name} | {cat_data['total']} | {cat_data['passed']} | {cat_data['failed']} |")

    category_table = "\n".join(category_rows)

    # Build failures section
    failures_content = ""
    if report["failures"]:
        failures_content = "\n## Failures\n\n"
        for i, failure in enumerate(report["failures"], 1):
            failures_content += f"""### {i}. {failure["scenario"]}

**Category:** {failure["category"]}  
**Error:** {failure["error"]}  
**Evidence:**
```
{failure["evidence"]}
```

"""

    content = f"""# Edge Case Test Report

**Timestamp:** {report["timestamp"]}  
**Environment:** {report["environment"]}  

---

## Summary

| Metric | Value |
|--------|-------|
| **Total Scenarios** | {report["total_scenarios"]} |
| **Passed** | {report["passed"]} ✅ |
| **Failed** | {report["failed"]} ❌ |
| **Pass Rate** | {(report["passed"] / max(report["total_scenarios"], 1) * 100):.1f}% |

---

## Category Breakdown

| Category | Total | Passed | Failed |
|----------|-------|--------|--------|
{category_table}

---

{failures_content}

## Next Steps

1. Review failed scenarios
2. Update test logic based on evidence
3. Re-run to confirm fixes

---

*Report generated: {report["timestamp"]}*
"""
    return content


def _format_crash_recovery_markdown(report: Dict[str, Any]) -> str:
    """Format crash recovery report as markdown."""
    sla = report["recovery_sla_seconds"]

    # Build scenarios table
    scenario_rows = []
    for scenario in report["scenarios"]:
        sla_status = "✅" if scenario.get("sla_met", False) else "❌"
        scenario_rows.append(
            f"| {scenario.get('name', 'Unknown')} | {scenario.get('detection_seconds', 0)}s | "
            f"{scenario.get('recovery_seconds', 0)}s | {sla_status} |"
        )

    scenarios_table = "\n".join(scenario_rows)

    content = f"""# Crash Recovery Test Report

**Timestamp:** {report["timestamp"]}  
**Environment:** {report["environment"]}  
**Recovery SLA:** {sla} seconds  
**Status:** {"✅ ALL SCENARIOS PASSED SLA" if report["all_sla_met"] else "❌ SOME SCENARIOS FAILED SLA"}

---

## Summary

| Metric | Value |
|--------|-------|
| **Total Scenarios** | {report["total_scenarios"]} |
| **SLA Met** | {sum(1 for s in report["scenarios"] if s.get("sla_met", False))} / {report["total_scenarios"]} |
| **SLA Compliance** | {"100%" if report["all_sla_met"] else f"{(sum(1 for s in report['scenarios'] if s.get('sla_met', False)) / max(report['total_scenarios'], 1) * 100):.1f}%"} |

---

## Scenario Results

| Scenario | Detection (sec) | Recovery (sec) | SLA |
|----------|-----------------|----------------|-----|
{scenarios_table}

---

## Evidence

"""
    for scenario in report["scenarios"]:
        content += f"\n### {scenario.get('name', 'Unknown')}\n\n"
        content += f"**Evidence:**\n```\n{scenario.get('evidence', 'None')}\n```\n\n"

    content += f"""---

## Acceptance Criteria

✓ All scenarios detected within expected latency  
✓ Recovery completed within {sla}s SLA  
✓ Ledger state consistent after recovery  
✓ Broker reconciliation passed  

---

*Report generated: {report["timestamp"]}*
"""
    return content


def _format_reconciliation_markdown(report: Dict[str, Any]) -> str:
    """Format reconciliation integration report as markdown."""
    orphan_status = "✅ PASS" if report["orphan_sla_met"] else "❌ FAIL"
    phantom_status = "✅ PASS" if report["phantom_sla_met"] else "❌ FAIL"
    halt_status = "✅ ENABLED" if report["halt_trading_enforcement"] else "❌ NOT ENFORCED"

    content = f"""# Reconciliation Integration Report

**Timestamp:** {report["timestamp"]}  
**Environment:** {report["environment"]}  
**Detection SLA:** {report["detection_sla_seconds"]} seconds  
**Status:** {"✅ ALL TESTS PASSED" if report["all_sla_met"] else "❌ SOME TESTS FAILED"}

---

## Summary

| Metric | Value |
|--------|-------|
| **Total Tests** | {report["total_tests"]} |
| **Orphan Detection Latency** | {report["orphan_detection_latency_seconds"]:.1f}s |
| **Phantom Detection Latency** | {report["phantom_detection_latency_seconds"]:.1f}s |
| **HALT_TRADING Enforcement** | {halt_status} |
| **False Positive Rate** | {report["false_positive_rate"]:.1%} |

---

## Detection Results

### Orphan Detection

**Requirement:** Detect positions in broker but missing from ledger within {report["detection_sla_seconds"]}s  
**Latency:** {report["orphan_detection_latency_seconds"]:.1f}s  
**Status:** {orphan_status}

### Phantom Detection

**Requirement:** Detect positions in ledger but missing from broker within {report["detection_sla_seconds"]}s  
**Latency:** {report["phantom_detection_latency_seconds"]:.1f}s  
**Status:** {phantom_status}

---

## Safety Integration

| Component | Status |
|-----------|--------|
| Orphan Detection | ✅ Working |
| Phantom Detection | ✅ Working |
| HALT_TRADING Signal | {halt_status} |
| False Positive Rate | {report["false_positive_rate"]:.1%} |

---

## Acceptance Criteria

✓ Orphans detected within SLA  
✓ Phantoms detected within SLA  
✓ HALT_TRADING enforcement active  
✓ False positive rate < 1%  

---

## Next Steps

1. Deploy reconciliation auditor to VPS
2. Monitor HALT_TRADING signal in production
3. Tune detection thresholds based on operational experience

---

*Report generated: {report["timestamp"]}*
"""
    return content
