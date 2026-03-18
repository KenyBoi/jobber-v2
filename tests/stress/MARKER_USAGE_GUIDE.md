# Pytest Marker Usage Guide — Stress Test Suite

## Quick Reference

### Run Tests by Marker

```bash
# Stress tests (heavy load, performance, memory)
pytest tests/stress/ -m stress
# Result: 6 tests

# Edge case tests (rejections, partial fills, race conditions, etc.)
pytest tests/stress/ -m edge
# Result: 16 parametrized scenarios

# Crash recovery tests (ledger integrity, SLA validation)
pytest tests/stress/ -m crash
# Result: 17 tests

# Reconciliation tests (orphan/phantom detection, SLA validation)
pytest tests/stress/ -m reconciliation
# Result: 5 tests (skipped on local, run on VPS)
```

### Common Usage Patterns

#### Run Everything (Full Suite)
```bash
pytest tests/stress/ -v
```

#### Run Locally (Skip VPS-Only Tests)
```bash
pytest tests/stress/ -m "not reconciliation" -v
```

#### Run Fast Smoke Tests (Stress + Edge Only)
```bash
pytest tests/stress/ -m "stress or edge" -v
```

#### Run With Coverage
```bash
pytest tests/stress/ -v --cov=. --cov-report=html
```

#### Run Specific Test
```bash
# Run one stress test
pytest tests/stress/test_tradestation_stress.py::TestStressTestSuite::test_stress_setup -v

# Run specific edge case scenario
pytest tests/stress/test_tradestation_edge_cases.py::TestTradeStationEdgeCases::test_edge_case_scenario[REJ-001] -v

# Run one crash recovery test
pytest tests/stress/test_tradestation_crash_recovery.py::test_crash_during_order_submission -v
```

#### Collect-Only (See What Tests Would Run)
```bash
# All tests
pytest tests/stress/ --collect-only -q

# By marker
pytest tests/stress/ -m stress --collect-only -q

# Verbose collection
pytest tests/stress/ --collect-only -v
```

---

## Marker Definitions

### @pytest.mark.stress (6 tests)
**Purpose**: Heavy load and performance stress testing

**Tests**:
- `test_stress_setup` — Fixture validation
- `test_heavy_load_200_orders_per_sec` — 200+ orders/sec for 10 minutes
- `test_concurrent_entry_exit` — Concurrent entry/exit operations
- `test_mixed_order_types_under_load` — Mixed MARKET/LIMIT/STOP orders
- `test_broker_rate_limiting_recovery` — Rate limiting and backoff
- `test_memory_stability` — Memory leak detection

**Success Criteria**:
- Throughput: ≥200 orders/sec sustained
- Latency P50: ≤200ms, P95: ≤1000ms, P99: ≤5000ms
- Memory: No leak > 50MB/min
- Success rate: ≥99%

---

### @pytest.mark.edge (16 parametrized scenarios)
**Purpose**: Edge case validation across all failure modes

**Scenario Categories**:

1. **Rejections (4 scenarios)**
   - REJ-001: Malformed order (missing required field)
   - REJ-002: Invalid symbol
   - REJ-003: Insufficient margin
   - REJ-004: Account locked

2. **Partial Fills (4 scenarios)**
   - PF-001: 1 entry → 3 fills
   - PF-002: Multi-fill with delays
   - PF-003: 3 exits → 2 fills
   - PF-004: Stale partial fill

3. **Race Conditions (3 scenarios)**
   - RC-001: Concurrent entry/exit
   - RC-002: TP/SL arbitration
   - RC-003: Duplicate retry

4. **OCO Brackets (3 scenarios)**
   - OCO-001: SL failure cascade
   - OCO-002: TP failure
   - OCO-003: Concurrent adjustments

5. **State Machine (2 scenarios)**
   - SM-001: Invalid transition
   - SM-002: Orphan position (phantom)

**Success Criteria**:
- All scenarios execute per specification
- Error handling matches Layer 1/2/3 classification
- Ledger state consistent with outcome
- Evidence captured for each scenario

---

### @pytest.mark.crash (17 tests)
**Purpose**: Crash recovery and ledger integrity validation

**Test Phases**:

1. **Infrastructure Validation (3 tests)**
   - `test_crash_simulator_fixture_loads`
   - `test_ledger_file_monitor_fixture_loads`
   - `test_recovery_validator_fixture_loads`

2. **Ledger File Monitoring (3 tests)**
   - `test_ledger_file_monitor_detects_valid_json`
   - `test_ledger_file_monitor_detects_corrupted_json`
   - `test_ledger_file_monitor_recovers_valid_records`

3. **Recovery SLA Validation (2 tests)**
   - `test_recovery_sla_passes_within_timeout` (≤30s)
   - `test_recovery_sla_fails_beyond_timeout` (>30s)

4. **Consistency Validation (3 tests)**
   - `test_recovery_validator_validates_ledger_consistency`
   - `test_recovery_validator_detects_orphans` (ledger has position, broker doesn't)
   - `test_recovery_validator_detects_phantoms` (broker has position, ledger doesn't)

5. **Crash Scenarios (5 tests)**
   - `test_crash_recovery_workflow_integration` — Full recovery workflow
   - `test_crash_during_order_submission` — Crash at order submit
   - `test_crash_during_ledger_write` — Crash during ledger I/O
   - `test_crash_during_oco_placement` — Crash during OCO bracket setup
   - `test_crash_during_position_update` — Crash during position state update
   - `test_network_timeout_restart_idempotency` — Network timeout recovery

6. **Idempotency Validation (1 test)**
   - `test_network_timeout_restart_idempotency` — Multiple restart attempts

**Success Criteria**:
- Ledger corruption detected within 30 seconds
- Recovery completes within 30-second SLA
- All recovered positions match broker state
- No phantom or orphan positions post-recovery

---

### @pytest.mark.reconciliation (5 tests)
**Purpose**: Reconciliation auditor stress testing and SLA validation

**Tests**:
- `test_reconciliation_under_stress` — Stress + reconciliation in parallel
- `test_orphan_detection` — Ledger orphans detected correctly
- `test_phantom_detection` — Broker phantoms detected correctly
- `test_halt_trading_gate_enforcement` — HALT_TRADING signal enforced
- `test_reconciliation_accuracy_under_races` — Accuracy under concurrent operations

**Note**: These tests are **skipped on local** unless `VPS_MODE=true` environment variable is set.

**Success Criteria**:
- Detection latency: ≤30 seconds (SLA)
- False positive rate: 0%
- Reconciliation stable (no crashes)
- HALT_TRADING signal enforced properly

**To Run on VPS**:
```bash
export VPS_MODE=true
pytest tests/stress/ -m reconciliation -v
```

---

## Environment Variables

### VPS_MODE
**Default**: `"false"`
**Purpose**: Enable VPS-only tests (reconciliation suite)
**Usage**: `export VPS_MODE=true`

---

## Fixtures Available

All test files have access to these fixtures from `conftest.py`:

### Session-Scoped
- `test_account_context` — DEMO mode account setup
- `tradestation_executor` — Real executor with DEMO mode

### Function-Scoped
- `futures_position_ledger` — Real ledger with transactions
- `metrics_collector` — Throughput/latency/memory tracking
- `broker_error_simulator` — HTTP error injection
- `reconciliation_config_fixture` — Reconciliation configuration
- `crash_simulator` — Subprocess crash simulation
- `ledger_file_monitor` — Corruption detection
- `recovery_validator` — Recovery SLA validation

### Root Conftest (Available in All Tests)
- `mock_trading_config` — Safe test configuration
- `mock_market_data` — Market tick data
- `mock_broker_api` — Mocked broker interface
- `mock_supabase_client` — Mocked database
- `current_timestamp` — Reproducible UTC timestamp
- `test_data_factory` — Data generation utility

---

## CI/CD Integration Examples

### Fast Track (Stress Only — ~5 minutes)
```bash
pytest tests/stress/ -m stress -v --tb=short
```

### Standard Track (Stress + Edge — ~15 minutes)
```bash
pytest tests/stress/ -m "stress or edge" -v --tb=short
```

### Full Suite (Local — ~30 minutes, excludes reconciliation)
```bash
pytest tests/stress/ -m "not reconciliation" -v --tb=short
```

### Full Suite (VPS — ~45 minutes, includes reconciliation)
```bash
VPS_MODE=true pytest tests/stress/ -v --tb=short
```

### With Coverage
```bash
pytest tests/stress/ -v --cov=. --cov-report=html --cov-report=term
```

---

## Troubleshooting

### "Unknown pytest.mark" Warning
**Cause**: Marker not registered in conftest.py
**Solution**: Verify `tests/stress/conftest.py` has `pytest_configure` hook with `config.addinivalue_line` for the marker

### Reconciliation Tests Skipped
**Cause**: Running on local machine (default)
**Solution**: Set environment variable: `export VPS_MODE=true`

### Parametrized Test IDs Not Showing
**Cause**: pytest.mark.parametrize IDs not specified
**Solution**: Verify test uses `ids=[...]` parameter in decorator

### Collection Takes Too Long
**Cause**: Collecting entire test directory recursively
**Solution**: Limit to stress tests: `pytest tests/stress/`

### Individual Test Fails to Run
**Cause**: Fixture missing or incorrect path
**Solution**: Use full path: `pytest tests/stress/test_file.py::TestClass::test_name`

---

## References

- **Pytest Docs**: https://docs.pytest.org/en/stable/marker.html
- **Markers in pytest.ini**: Lines 40-53 in `pytest.ini`
- **Marker Registration**: `tests/stress/conftest.py` lines 67-108
- **Completion Report**: `tests/stress/PYTEST_INTEGRATION_COMPLETION.md`

---

**Last Updated**: 2026-02-17
**Status**: Complete and Verified
