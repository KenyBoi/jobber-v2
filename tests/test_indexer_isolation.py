#!/usr/bin/env python3
"""
Isolation Regression Tests for AlgoTrendy.

Enforces hard boundaries between:
  - Trading runtime (all .py files outside /indexer/)
  - Indexer subsystem (all .py files inside /indexer/)

Also validates:
  - INDEXER_ISOLATION_CONTRACT.md ↔ architecture cross-references
  - Diagram freeze integrity (hash enforcement)
  - Known violation debt expiration (overdue items FAIL CI)

Static analysis only. No runtime execution. No imports of trading or indexer code.

Pre-existing boundary violations are tracked in KNOWN_VIOLATIONS_OUTSIDE with
owner, resolution plan, and deadline. The test suite passes if and only if:
  - Every detected violation is accounted for in the allowlist
  - No allowlist entry is past its deadline
  - No allowlist entry is stale (violation already resolved)
Any NEW violation not in the allowlist causes CI failure.

Run:    python3 tests/test_indexer_isolation.py
CI gate: exits 0 on pass, 1 on any failure.
"""

import ast
import hashlib
import os
import re
import sys
from datetime import date, datetime
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
INDEXER_DIR = REPO_ROOT / "indexer"
DOCS_DIR = REPO_ROOT / "docs"
DIAGRAMS_DIR = DOCS_DIR / "diagrams"

# ============================================================
# BOUNDARY DEFINITIONS
# ============================================================

# Packages FORBIDDEN outside /indexer/ (indexer-only dependencies).
# If any non-exempt file imports these, the boundary is violated.
# NOTE: redis is NOT in this set -- it is shared infrastructure (tick bus/pub-sub).
# Redis path enforcement is handled separately by REDIS_ALLOWLISTED_PATHS.
FORBIDDEN_OUTSIDE_INDEXER = frozenset({
    "rq",
    "rq_dashboard",
    "qdrant_client",
    "openai",
    "langsmith",
    "langchain",
    "langchain_core",
    "langchain_community",
    "langchain_openai",
})

# Files OUTSIDE /indexer/ that are explicitly allowed to import redis.
# Redis is shared infrastructure for tick data transport/pub-sub.
# RQ (job orchestration) remains indexer-only -- see FORBIDDEN_OUTSIDE_INDEXER.
# Every entry must list the file path (relative to repo root) and purpose.
REDIS_ALLOWLISTED_PATHS = {
    "data_access_router_multisource.py": "Redis-backed data routing for tick pipeline",
    "tick_consumer_parquet.py": "Redis pub/sub consumer for tick-to-Parquet pipeline",
    "tick_quality_scorer.py": "Redis subscriber for tick quality scoring",
    "tick_stream_bus.py": "Redis-backed tick stream bus (legacy, superseded by tick_bus.py)",
    "tradestation_paper_trader.py": "Redis event bus for paper trading coordination",
    "ts_tick_producer.py": "Redis publisher for TradeStation tick data",
    "test_phase2_integration.py": "Integration test for Redis tick pipeline",
    "verify_phase2_deployment.py": "Deployment verification for Redis tick pipeline",
}

# Modules FORBIDDEN inside /indexer/ (trading execution modules).
# The indexer may read these as text files for indexing but must never import them.
FORBIDDEN_INSIDE_INDEXER = frozenset({
    "run_futures_strategies",
    "continuous_trading_loop",
    "futures_position_ledger",
    "exit_engine_loop",
    "futures_order_executor",
    "tradestation_order_adapter",
    "strategy_promotion_guard",
    "session_rollover_manager",
    "futures_risk_gate",
    "execute_intent_to_broker",
    "execution_mode_guard",
    "execution_safety_monitor",
    "tick_bus",
    "tick_minute_aggregator",
    "tick_aggregated_data_access",
    "tick_dry_run_engine",
    "tradestation_tick_consumer",
    "market_hours",
    "crypto_import_barrier",
    "dashboard_server",
    "metrics_api_readonly",
})

# String patterns FORBIDDEN in runtime files (references to indexer).
# Catches path references, dotted imports in strings, dynamic imports.
INDEXER_STRING_PATTERNS = [
    re.compile(r'["\']indexer\.'),          # "indexer.foo" dotted reference
    re.compile(r'from\s+indexer\b'),        # "from indexer ..." in string
    re.compile(r'import\s+indexer\b'),      # "import indexer" in string
    re.compile(r'importlib.*["\']indexer'),  # dynamic import of indexer
]

# Directories to skip entirely during file collection.
SKIP_DIRS = frozenset({
    ".git", "node_modules", "__pycache__", ".venv", "venv", "env",
    ".mypy_cache", ".pytest_cache", ".ruff_cache", "tmp",
})

# Directories exempt from outside-indexer boundary enforcement.
# These are not trading runtime and not indexer -- separate subsystems.
EXEMPT_DIRS = frozenset({
    "skills",   # MCP skill scripts (imagegen, speech) -- separate subsystem
    "tests",    # Test files may import anything for testing
})

# ============================================================
# KNOWN VIOLATIONS (Pre-Existing Architectural Debt)
#
# Every entry has: file, module, owner, resolution plan, deadline.
# Deadlines are enforced -- overdue entries FAIL CI (test [8]).
# Stale entries (violation resolved but not removed) also FAIL CI.
# NEW violations not listed here FAIL CI immediately.
#
# To add a new entry: provide all 5 fields. No undated debt.
# To resolve: delete the entry AND fix the code in the same PR.
# ============================================================

KNOWN_VIOLATIONS_OUTSIDE = [
    # -- utils.py: DELETED per admin directive 2026-01-31 --
    # Was a CRITICAL ISO-01 violation (qdrant_client + openai at module scope).
    # File removed entirely. Embedding logic belongs in /indexer/core/embeddings.py.
    #
    # -- Redis in tick pipeline: RECLASSIFIED --
    # Redis is now explicitly allowed as shared infrastructure per ISO-01 §4.2.
    # Enforcement moved to REDIS_ALLOWLISTED_PATHS (path-based allowlist).
    # RQ remains forbidden outside /indexer/.
]

# Guarded indexer imports in runtime (documented in contract Section 9.3).
# The ONLY allowed coupling point: metrics_api_readonly.py registers indexer
# Flask blueprint inside a try/except guard. If the indexer isn't available,
# trading continues normally. This is an ACCEPTED coupling, not debt.
#
# PR2 committed the Flask rewrite of metrics_api_readonly.py which includes
# a guarded import of the indexer blueprint. Entry re-enabled.
KNOWN_INDEXER_IMPORTS_IN_RUNTIME = [
    {
        "file": "metrics_api_readonly.py",
        "module": "indexer.api.indexer_blueprint",
        "owner": "admin",
        "resolution": "Accepted coupling per contract §9.3 (guarded try/except)",
        "deadline": "2099-12-31",  # permanent exception, reviewed annually
    },
]


def _violation_key(entry):
    """Return the lookup key for a violation entry."""
    return (entry["file"], entry["module"])


def _violation_keys(entries):
    """Return set of lookup keys from a violation list."""
    return {_violation_key(e) for e in entries}


def _find_entry(entries, key):
    """Find the full entry dict for a given (file, module) key."""
    for e in entries:
        if _violation_key(e) == key:
            return e
    return None

# Contract: required headings in INDEXER_ISOLATION_CONTRACT.md.
CONTRACT_REQUIRED_HEADINGS = [
    "Hard Boundaries",
    "Forbidden Dependencies",
    "Failure Semantics",
]

# Required .mmd diagram files.
REQUIRED_MMD_FILES = [
    "system_context.mmd",
    "execution_flow.mmd",
    "governance_guardrails.mmd",
    "data_flow_ml_boundary.mmd",
]


# ============================================================
# TEST INFRASTRUCTURE
# ============================================================

class IsolationResult:
    def __init__(self):
        self.passed = 0
        self.failed = 0
        self.warnings = 0
        self.errors = []

    def ok(self, msg: str):
        self.passed += 1
        print(f"  PASS: {msg}")

    def fail(self, msg: str):
        self.failed += 1
        self.errors.append(msg)
        print(f"  FAIL: {msg}")

    def warn(self, msg: str):
        self.warnings += 1
        print(f"  WARN: {msg}")

    def summary(self) -> bool:
        total = self.passed + self.failed
        print(f"\n{'=' * 60}")
        print(
            f"Results: {self.passed}/{total} passed, "
            f"{self.failed} failed, {self.warnings} warnings"
        )
        if self.errors:
            print("\nFailures:")
            for e in self.errors:
                print(f"  - {e}")
        if self.warnings > 0:
            print(
                f"\n{self.warnings} known violations tracked in allowlist "
                f"(pre-existing debt)."
            )
        print(f"{'=' * 60}")
        return self.failed == 0


@pytest.fixture
def result():
    return IsolationResult()


# ============================================================
# HELPERS
# ============================================================

def is_inside_indexer(path: Path) -> bool:
    """Check if a path is inside the /indexer/ directory."""
    try:
        path.resolve().relative_to(INDEXER_DIR.resolve())
        return True
    except ValueError:
        return False


def is_exempt(path: Path) -> bool:
    """Check if a path is in an exempt directory."""
    rel = path.relative_to(REPO_ROOT)
    parts = rel.parts
    return len(parts) > 0 and parts[0] in EXEMPT_DIRS


def collect_py_files(root: Path, inside: bool) -> list:
    """Collect .py files either inside or outside /indexer/.

    Args:
        root: Repository root to walk.
        inside: If True, collect files inside /indexer/. If False, outside.
    """
    files = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS]
        for f in filenames:
            if not f.endswith(".py"):
                continue
            fp = Path(dirpath) / f
            in_idx = is_inside_indexer(fp)
            if inside and in_idx:
                files.append(fp)
            elif not inside and not in_idx:
                files.append(fp)
    return sorted(files)


def extract_imports(filepath: Path) -> list:
    """Extract import module names using AST parsing.

    Returns list of (module_name, line_number) tuples.
    Uses AST, not regex, for accurate Python import detection.
    """
    try:
        source = filepath.read_text(encoding="utf-8", errors="replace")
        tree = ast.parse(source, filename=str(filepath))
    except (SyntaxError, UnicodeDecodeError):
        return []

    imports = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imports.append((alias.name, node.lineno))
        elif isinstance(node, ast.ImportFrom):
            if node.module:
                imports.append((node.module, node.lineno))
    return imports


def extract_string_literals(filepath: Path) -> list:
    """Extract string constant values from AST.

    Returns list of (string_value, line_number) tuples.
    Used to detect /indexer/ references in string paths and dynamic imports.
    """
    try:
        source = filepath.read_text(encoding="utf-8", errors="replace")
        tree = ast.parse(source, filename=str(filepath))
    except (SyntaxError, UnicodeDecodeError):
        return []

    strings = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            if len(node.value) > 0:
                strings.append((node.value, node.lineno))
    return strings


def top_level_module(name: str) -> str:
    """Get the top-level package from a dotted import path."""
    return name.split(".")[0]


# ============================================================
# TASK 2.1: ISOLATION BOUNDARY TESTS
# ============================================================

def test_no_indexer_deps_outside(result: IsolationResult):
    """No file outside /indexer/ may import indexer-only packages.

    Catches: import redis, from rq import Queue, import qdrant_client, etc.
    Files in EXEMPT_DIRS are skipped. Pre-existing violations in
    KNOWN_VIOLATIONS_OUTSIDE are reported as warnings, not failures.
    """
    print("\n[1] Scanning files OUTSIDE /indexer/ for forbidden imports...")
    outside_files = collect_py_files(REPO_ROOT, inside=False)
    known_keys = _violation_keys(KNOWN_VIOLATIONS_OUTSIDE)
    new_violations = 0
    known_found = set()

    for fp in outside_files:
        if is_exempt(fp):
            continue

        rel = fp.relative_to(REPO_ROOT)
        imports = extract_imports(fp)
        for mod, lineno in imports:
            tlm = top_level_module(mod)
            if tlm in FORBIDDEN_OUTSIDE_INDEXER:
                key = (str(rel), tlm)
                if key in known_keys:
                    entry = _find_entry(KNOWN_VIOLATIONS_OUTSIDE, key)
                    severity = entry.get("severity", "DEBT")
                    result.warn(
                        f"{rel}:{lineno} imports '{mod}' "
                        f"[{severity}] owner={entry['owner']} "
                        f"deadline={entry['deadline']}"
                    )
                    known_found.add(key)
                else:
                    result.fail(
                        f"{rel}:{lineno} imports '{mod}' "
                        f"(NEW violation: forbidden outside /indexer/)"
                    )
                    new_violations += 1

    if new_violations == 0:
        scanned = len([f for f in outside_files if not is_exempt(f)])
        result.ok(
            f"Scanned {scanned} non-exempt files outside /indexer/: "
            f"no NEW forbidden imports"
        )

    # Check for stale allowlist entries (violations that have been resolved).
    stale = known_keys - known_found
    for key in sorted(stale):
        result.fail(
            f"Stale allowlist entry: {key} -- violation resolved, "
            f"remove from KNOWN_VIOLATIONS_OUTSIDE"
        )


def test_no_trading_imports_inside(result: IsolationResult):
    """No file inside /indexer/ may import trading runtime modules.

    Catches: from run_futures_strategies import ...,
    import continuous_trading_loop, etc. inside /indexer/.
    """
    print("\n[2] Scanning files INSIDE /indexer/ for trading runtime imports...")
    inside_files = collect_py_files(REPO_ROOT, inside=True)
    violations = 0

    for fp in inside_files:
        rel = fp.relative_to(REPO_ROOT)
        imports = extract_imports(fp)
        for mod, lineno in imports:
            tlm = top_level_module(mod)
            if tlm in FORBIDDEN_INSIDE_INDEXER:
                result.fail(
                    f"{rel}:{lineno} imports '{mod}' "
                    f"(trading module forbidden in /indexer/)"
                )
                violations += 1

    if violations == 0:
        result.ok(
            f"Scanned {len(inside_files)} files inside /indexer/: "
            f"no trading runtime imports found"
        )


def test_no_indexer_import_in_runtime(result: IsolationResult):
    """No runtime file may import the indexer package itself.

    Catches: import indexer, from indexer import ..., from indexer.core import ...
    Pre-existing guarded imports in KNOWN_INDEXER_IMPORTS_IN_RUNTIME are warnings.
    """
    print("\n[3] Scanning runtime files for 'import indexer' / 'from indexer'...")
    outside_files = collect_py_files(REPO_ROOT, inside=False)
    known_keys = _violation_keys(KNOWN_INDEXER_IMPORTS_IN_RUNTIME)
    new_violations = 0
    known_found = set()

    for fp in outside_files:
        if is_exempt(fp):
            continue

        rel = fp.relative_to(REPO_ROOT)
        imports = extract_imports(fp)
        for mod, lineno in imports:
            if top_level_module(mod) == "indexer":
                key = (str(rel), mod)
                if key in known_keys:
                    entry = _find_entry(KNOWN_INDEXER_IMPORTS_IN_RUNTIME, key)
                    result.warn(
                        f"{rel}:{lineno} imports '{mod}' "
                        f"(ACCEPTED: {entry['resolution']})"
                    )
                    known_found.add(key)
                else:
                    result.fail(
                        f"{rel}:{lineno} imports '{mod}' "
                        f"(NEW violation: indexer package forbidden in runtime)"
                    )
                    new_violations += 1

    if new_violations == 0:
        result.ok("No NEW runtime files import the indexer package")

    # Check for stale allowlist entries.
    stale = known_keys - known_found
    for key in sorted(stale):
        result.fail(
            f"Stale allowlist entry: {key} -- coupling resolved, "
            f"remove from KNOWN_INDEXER_IMPORTS_IN_RUNTIME"
        )


def test_no_indexer_string_refs_in_runtime(result: IsolationResult):
    """No runtime file may reference /indexer/ via string paths or dynamic imports.

    Catches: importlib.import_module("indexer.foo"), path strings containing
    "indexer.", and other string-based coupling.
    """
    print("\n[4] Scanning runtime files for string references to indexer...")
    outside_files = collect_py_files(REPO_ROOT, inside=False)
    violations = 0

    for fp in outside_files:
        if is_exempt(fp):
            continue

        rel = fp.relative_to(REPO_ROOT)
        strings = extract_string_literals(fp)
        for val, lineno in strings:
            for pattern in INDEXER_STRING_PATTERNS:
                if pattern.search(val):
                    display = f"'{val[:80]}...'" if len(val) > 80 else f"'{val}'"
                    result.fail(
                        f"{rel}:{lineno} contains string reference "
                        f"to indexer: {display}"
                    )
                    violations += 1
                    break  # one match per string is enough

    if violations == 0:
        scanned = len([f for f in outside_files if not is_exempt(f)])
        result.ok(
            f"Scanned {scanned} runtime files: "
            f"no indexer string references found"
        )


# ============================================================
# TASK 2.2: CONTRACT CROSS-CHECK
# ============================================================

def test_contract_exists_and_headings(result: IsolationResult):
    """INDEXER_ISOLATION_CONTRACT.md must exist with required headings.

    Required headings: Hard Boundaries, Forbidden Dependencies, Failure Semantics.
    """
    print("\n[5] Checking INDEXER_ISOLATION_CONTRACT.md exists and has required headings...")
    contract_path = DOCS_DIR / "INDEXER_ISOLATION_CONTRACT.md"

    if not contract_path.exists():
        result.fail("docs/INDEXER_ISOLATION_CONTRACT.md does not exist")
        return

    result.ok("INDEXER_ISOLATION_CONTRACT.md exists")

    content = contract_path.read_text()
    content_lower = content.lower()

    for heading in CONTRACT_REQUIRED_HEADINGS:
        if heading.lower() in content_lower:
            result.ok(f"Contract contains required heading: '{heading}'")
        else:
            result.fail(f"Contract MISSING required heading: '{heading}'")


def test_contract_referenced_in_docs(result: IsolationResult):
    """Contract must be referenced in diagrams README.md and WHITEPAPER.md.

    This ties architecture -> governance -> tests.
    """
    print("\n[6] Checking contract cross-references in documentation...")

    check_files = [
        (DIAGRAMS_DIR / "README.md", "docs/diagrams/README.md"),
        (DOCS_DIR / "WHITEPAPER.md", "docs/WHITEPAPER.md"),
    ]

    for doc_path, doc_name in check_files:
        if not doc_path.exists():
            result.fail(f"{doc_name} does not exist")
            continue

        content = doc_path.read_text()
        if "INDEXER_ISOLATION_CONTRACT" in content:
            result.ok(f"{doc_name} references INDEXER_ISOLATION_CONTRACT")
        else:
            result.fail(f"{doc_name} does NOT reference INDEXER_ISOLATION_CONTRACT")


# ============================================================
# TASK 2.3: DIAGRAM FREEZE ENFORCEMENT
# ============================================================

def test_diagram_freeze_integrity(result: IsolationResult):
    """Diagram .mmd file hashes must match records in DIAGRAMS_FROZEN.md.

    If a diagram is modified without updating the freeze file, this test fails.
    Prevents silent architectural drift.
    """
    print("\n[7] Checking diagram freeze integrity...")
    frozen_path = DOCS_DIR / "DIAGRAMS_FROZEN.md"

    if not frozen_path.exists():
        result.fail("docs/DIAGRAMS_FROZEN.md does not exist")
        return

    result.ok("DIAGRAMS_FROZEN.md exists")

    frozen_content = frozen_path.read_text()

    # Parse hash entries from markdown table: | `filename.mmd` | `sha256hash` |
    frozen_hashes = {}
    for line in frozen_content.splitlines():
        m = re.match(
            r'\|\s*`?(\S+\.mmd)`?\s*\|\s*`?([a-f0-9]{64})`?\s*\|',
            line,
        )
        if m:
            frozen_hashes[m.group(1)] = m.group(2)

    if not frozen_hashes:
        result.fail("DIAGRAMS_FROZEN.md contains no parseable hash entries")
        return

    result.ok(f"DIAGRAMS_FROZEN.md contains {len(frozen_hashes)} hash entries")

    # Verify each .mmd file matches its frozen hash.
    for mmd_file in sorted(DIAGRAMS_DIR.glob("*.mmd")):
        actual_hash = hashlib.sha256(mmd_file.read_bytes()).hexdigest()
        name = mmd_file.name

        if name not in frozen_hashes:
            result.fail(f"{name} exists but is NOT listed in DIAGRAMS_FROZEN.md")
            continue

        if actual_hash == frozen_hashes[name]:
            result.ok(f"{name}: hash matches frozen record")
        else:
            result.fail(
                f"{name}: HASH MISMATCH\n"
                f"    Frozen:  {frozen_hashes[name]}\n"
                f"    Actual:  {actual_hash}\n"
                f"    Diagram was modified without updating DIAGRAMS_FROZEN.md"
            )

    # Check for stale entries (listed in frozen but file doesn't exist).
    for name in frozen_hashes:
        if not (DIAGRAMS_DIR / name).exists():
            result.fail(
                f"DIAGRAMS_FROZEN.md lists '{name}' but file does not exist"
            )


# ============================================================
# REDIS PATH ALLOWLIST ENFORCEMENT
# ============================================================

def test_redis_path_allowlist(result: IsolationResult):
    """Redis imports outside /indexer/ must be in REDIS_ALLOWLISTED_PATHS.

    Redis is shared infrastructure (tick bus/pub-sub), not an indexer-only
    dependency. However, every file that imports redis outside /indexer/ must
    be explicitly allowlisted by path to prevent uncontrolled spread.
    RQ remains forbidden everywhere outside /indexer/ (enforced in test [1]).
    """
    print("\n[8] Checking redis imports outside /indexer/ against path allowlist...")
    outside_files = collect_py_files(REPO_ROOT, inside=False)
    violations = 0

    for fp in outside_files:
        if is_exempt(fp):
            continue

        rel = fp.relative_to(REPO_ROOT)
        imports = extract_imports(fp)
        for mod, lineno in imports:
            if top_level_module(mod) == "redis":
                filename = str(rel)
                if filename in REDIS_ALLOWLISTED_PATHS:
                    result.ok(
                        f"{rel}:{lineno} imports redis "
                        f"(allowlisted: {REDIS_ALLOWLISTED_PATHS[filename]})"
                    )
                else:
                    result.fail(
                        f"{rel}:{lineno} imports redis but is NOT in "
                        f"REDIS_ALLOWLISTED_PATHS (add explicit entry or remove import)"
                    )
                    violations += 1

    if violations == 0:
        result.ok("All redis imports outside /indexer/ are path-allowlisted")


# ============================================================
# DEBT EXPIRATION ENFORCEMENT
# ============================================================

def test_no_overdue_violations(result: IsolationResult):
    """Known violations must not exceed their deadlines.

    Every entry in KNOWN_VIOLATIONS_OUTSIDE has a deadline field.
    If today > deadline, the violation is overdue and CI FAILS.
    CRITICAL-severity items are highlighted with escalation notice.
    """
    print("\n[8] Checking known violation deadlines...")
    today = date.today()
    all_entries = KNOWN_VIOLATIONS_OUTSIDE + KNOWN_INDEXER_IMPORTS_IN_RUNTIME
    overdue_count = 0

    for entry in all_entries:
        dl = datetime.strptime(entry["deadline"], "%Y-%m-%d").date()
        key = _violation_key(entry)
        severity = entry.get("severity", "DEBT")

        if today > dl:
            overdue_count += 1
            result.fail(
                f"OVERDUE [{severity}]: {key} -- "
                f"deadline was {entry['deadline']}, owner={entry['owner']}. "
                f"Resolution: {entry['resolution']}"
            )
        else:
            days_left = (dl - today).days
            if severity == "CRITICAL":
                result.warn(
                    f"[CRITICAL] {key}: {days_left}d until deadline "
                    f"({entry['deadline']}), owner={entry['owner']}"
                )
            elif days_left <= 14:
                result.warn(
                    f"{key}: {days_left}d until deadline "
                    f"({entry['deadline']}), owner={entry['owner']}"
                )

    if overdue_count == 0:
        result.ok(f"All {len(all_entries)} known violations are within deadline")


# ============================================================
# MAIN
# ============================================================

def main():
    print("=" * 60)
    print("AlgoTrendy Isolation Regression Tests")
    print("=" * 60)

    result = IsolationResult()

    # Task 2.1: Import boundary enforcement (static analysis)
    test_no_indexer_deps_outside(result)
    test_no_trading_imports_inside(result)
    test_no_indexer_import_in_runtime(result)
    test_no_indexer_string_refs_in_runtime(result)

    # Task 2.2: Contract <-> architecture cross-check
    test_contract_exists_and_headings(result)
    test_contract_referenced_in_docs(result)

    # Task 2.3: Diagram freeze enforcement
    test_diagram_freeze_integrity(result)

    # Redis path allowlist enforcement
    test_redis_path_allowlist(result)

    # Debt expiration enforcement
    test_no_overdue_violations(result)

    success = result.summary()
    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()
