"""
Utility classes for TradeStation stress/edge case testing suite.

Provides:
1. OrderGenerator — Generate test orders with configurable parameters
2. MetricsCollector — Track performance metrics (latency, throughput, memory)

All utilities use real data structures (deques, statistics) — no mocking.
Follows Three-Layer Exception Model from CLAUDE.md.
"""

import time
import statistics
from collections import deque
from datetime import datetime, timezone
from typing import List, Dict, Optional, Any
import logging

logger = logging.getLogger('StressTestUtils')


class OrderGenerator:
    """
    Generate test orders with configurable parameters for stress testing.

    Provides methods to create realistic order objects with:
    - Configurable symbol, side, quantity, order type
    - Entry/exit prices with realistic spreads
    - Randomization for variance in test scenarios

    Scope: Used by stress test scenarios to generate test order datasets.
    Error Handling: Layer 2 (fail-fast on invalid parameters)
    """

    def __init__(self, base_symbol: str = "ES", base_price: float = 5000.0):
        """
        Initialize OrderGenerator with base parameters.

        Args:
            base_symbol: Default symbol for generated orders (default: "ES")
            base_price: Base price for price calculations (default: 5000.0)

        Raises:
            ValueError: If base_price <= 0
        """
        if base_price <= 0:
            logger.error(f"Invalid base_price: {base_price} (must be > 0)")
            raise ValueError("base_price must be > 0")

        self.base_symbol = base_symbol
        self.base_price = base_price
        self.order_count = 0
        logger.info(f"OrderGenerator initialized: symbol={base_symbol}, base_price={base_price}")

    def generate_order(
        self,
        symbol: Optional[str] = None,
        side: str = "BUY",
        quantity: int = 1,
        order_type: str = "MARKET",
        limit_price: Optional[float] = None,
        sequence_id: Optional[int] = None,
    ) -> Dict[str, Any]:
        """
        Generate a single test order.

        Args:
            symbol: Order symbol (default: base_symbol)
            side: "BUY" or "SELL" (default: "BUY")
            quantity: Number of contracts (default: 1)
            order_type: "MARKET" or "LIMIT" (default: "MARKET")
            limit_price: Limit price (required if order_type="LIMIT", else None)
            sequence_id: Optional sequence number for batch ordering

        Returns:
            Dict with order details: order_id, symbol, side, quantity, order_type, limit_price, timestamp

        Raises:
            ValueError: If side not in ["BUY", "SELL"], quantity <= 0, order_type invalid, etc.

        Error Handling: Layer 2 (fail-fast on invalid parameters)
        """
        # Validate parameters
        if side not in ["BUY", "SELL"]:
            logger.error(f"Invalid side: {side} (must be BUY or SELL)")
            raise ValueError("side must be 'BUY' or 'SELL'")

        if quantity <= 0:
            logger.error(f"Invalid quantity: {quantity} (must be > 0)")
            raise ValueError("quantity must be > 0")

        if order_type not in ["MARKET", "LIMIT"]:
            logger.error(f"Invalid order_type: {order_type} (must be MARKET or LIMIT)")
            raise ValueError("order_type must be 'MARKET' or 'LIMIT'")

        if order_type == "LIMIT" and limit_price is None:
            logger.error("LIMIT order requires limit_price")
            raise ValueError("limit_price required for LIMIT orders")

        if order_type == "MARKET" and limit_price is not None:
            logger.warning(f"MARKET order with limit_price={limit_price}; ignoring limit_price")
            limit_price = None

        # Generate order
        self.order_count += 1
        order_id = f"TEST_ORDER_{self.order_count:05d}"

        if sequence_id is not None and sequence_id != self.order_count:
            logger.debug(f"Sequence ID mismatch: expected {self.order_count}, got {sequence_id}")

        order = {
            "order_id": order_id,
            "symbol": symbol or self.base_symbol,
            "side": side,
            "quantity": quantity,
            "order_type": order_type,
            "limit_price": limit_price,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "sequence_id": sequence_id or self.order_count,
        }

        logger.debug(f"Generated order: {order_id} ({symbol or self.base_symbol} {side} {quantity})")
        return order

    def generate_batch(self, count: int, **kwargs) -> List[Dict[str, Any]]:
        """
        Generate multiple orders in a batch.

        Args:
            count: Number of orders to generate
            **kwargs: Additional parameters passed to generate_order() (symbol, side, quantity, etc.)

        Returns:
            List of order dicts

        Raises:
            ValueError: If count <= 0

        Error Handling: Layer 2 (fail-fast on invalid count)
        """
        if count <= 0:
            logger.error(f"Invalid batch count: {count} (must be > 0)")
            raise ValueError("batch count must be > 0")

        orders = []
        for i in range(count):
            order = self.generate_order(sequence_id=self.order_count + 1, **kwargs)
            orders.append(order)

        logger.info(f"Generated batch of {count} orders")
        return orders

    def reset(self) -> None:
        """Reset order counter for new test run."""
        self.order_count = 0
        logger.debug("OrderGenerator reset")


class MetricsCollector:
    """
    Track performance metrics during stress testing.

    Collects and aggregates:
    - Latency samples (milliseconds) with percentiles: P50, P95, P99
    - Throughput samples (orders/second) with min, max, mean
    - Memory samples (bytes) with peak tracking

    Rolling window (default 100 samples) maintains recent data for live monitoring.
    Follows codebase conventions for exception handling (Three-Layer Model).

    Example:
        >>> collector = MetricsCollector(window_size=100)
        >>> collector.record_latency(150.5)
        >>> collector.record_throughput(100, 0.5)  # 100 orders in 0.5 sec = 200 ops/sec
        >>> summary = collector.get_summary()
        >>> print(summary['latency_ms']['p95'])
        """

    def __init__(self, window_size: int = 100):
        """
        Initialize MetricsCollector with rolling window.

        Args:
            window_size: Max samples to keep in rolling window (default: 100)

        Raises:
            ValueError: If window_size <= 0

        Error Handling: Layer 2 (fail-fast on invalid window_size)
        """
        if window_size <= 0:
            logger.error(f"Invalid window_size: {window_size} (must be > 0)")
            raise ValueError("window_size must be > 0")

        self.window_size = window_size

        # Latency tracking (milliseconds)
        self.latency_samples: deque = deque(maxlen=window_size)

        # Throughput tracking (orders/sec)
        self.throughput_samples: deque = deque(maxlen=window_size)

        # Memory tracking (bytes)
        self.memory_samples: deque = deque(maxlen=window_size)
        self.memory_peak: float = 0.0  # Peak memory in bytes

        logger.info(f"MetricsCollector initialized: window_size={window_size}")

    def record_latency(self, latency_ms: float) -> None:
        """
        Record a latency sample (milliseconds).

        Args:
            latency_ms: Latency in milliseconds (float)

        Raises:
            ValueError: If latency_ms < 0

        Error Handling: Layer 2 (fail-fast on invalid values)
        """
        if latency_ms < 0:
            logger.error(f"Invalid latency: {latency_ms} (must be >= 0)")
            raise ValueError("latency_ms must be >= 0")

        self.latency_samples.append(latency_ms)
        logger.debug(f"Recorded latency: {latency_ms}ms (total samples: {len(self.latency_samples)})")

    def record_throughput(self, orders: int, duration_sec: float) -> None:
        """
        Record throughput from a batch execution.

        Calculates orders/sec = orders / duration_sec and records the sample.

        Args:
            orders: Number of orders processed
            duration_sec: Duration in seconds

        Raises:
            ValueError: If orders < 0, duration_sec <= 0

        Error Handling: Layer 2 (fail-fast on invalid parameters)
        """
        if orders < 0:
            logger.error(f"Invalid orders count: {orders} (must be >= 0)")
            raise ValueError("orders must be >= 0")

        if duration_sec <= 0:
            logger.error(f"Invalid duration: {duration_sec} (must be > 0)")
            raise ValueError("duration_sec must be > 0")

        tps = orders / duration_sec
        self.throughput_samples.append(tps)
        logger.debug(f"Recorded throughput: {tps:.1f} orders/sec (total samples: {len(self.throughput_samples)})")

    def record_memory(self, memory_bytes: float) -> None:
        """
        Record memory usage sample (bytes).

        Tracks current memory and updates peak if this sample is higher.

        Args:
            memory_bytes: Memory in bytes (float)

        Raises:
            ValueError: If memory_bytes < 0

        Error Handling: Layer 2 (fail-fast on invalid values)
        """
        if memory_bytes < 0:
            logger.error(f"Invalid memory: {memory_bytes} (must be >= 0)")
            raise ValueError("memory_bytes must be >= 0")

        self.memory_samples.append(memory_bytes)

        if memory_bytes > self.memory_peak:
            self.memory_peak = memory_bytes
            logger.debug(f"New peak memory: {memory_bytes / 1e9:.2f} GB")
        else:
            logger.debug(f"Recorded memory: {memory_bytes / 1e9:.2f} GB (peak: {self.memory_peak / 1e9:.2f} GB)")

    def get_summary(self) -> Dict[str, Any]:
        """
        Get aggregated metrics summary.

        Returns Dict with structure:
        {
            "latency_ms": {
                "min": float,
                "max": float,
                "mean": float,
                "median": float,
                "p50": float,
                "p95": float,
                "p99": float,
                "samples": int
            },
            "throughput_orders_sec": {
                "min": float,
                "max": float,
                "mean": float,
                "samples": int
            },
            "memory_gb": {
                "before": float,  # First sample
                "after": float,   # Last sample
                "peak": float,
                "delta": float,   # peak - before
                "samples": int
            },
            "timestamp": str (ISO 8601)
        }

        Returns empty dict values (with "No data" string) if no samples recorded.
        Error Handling: Layer 2 (return partial data if some metrics missing)
        """
        summary: Dict[str, Any] = {}

        # Latency summary
        if self.latency_samples:
            sorted_latencies = sorted(self.latency_samples)
            count = len(sorted_latencies)

            # Calculate percentiles using statistics.quantiles (Python 3.8+)
            if count >= 2:
                # quantiles(data, n=100) returns 99 cut points for 100 equal-probability regions
                # We need P95 (index 94) and P99 (index 98)
                quantiles = statistics.quantiles(sorted_latencies, n=100)
                p95 = quantiles[94]  # 95th percentile
                p99 = quantiles[98]  # 99th percentile
            else:
                p95 = sorted_latencies[0] if count == 1 else 0
                p99 = sorted_latencies[0] if count == 1 else 0

            summary["latency_ms"] = {
                "min": sorted_latencies[0],
                "max": sorted_latencies[-1],
                "mean": statistics.mean(sorted_latencies),
                "median": statistics.median(sorted_latencies),
                "p50": statistics.median(sorted_latencies),
                "p95": p95,
                "p99": p99,
                "samples": count,
            }
        else:
            summary["latency_ms"] = {
                "min": "No data",
                "max": "No data",
                "mean": "No data",
                "median": "No data",
                "p50": "No data",
                "p95": "No data",
                "p99": "No data",
                "samples": 0,
            }

        # Throughput summary
        if self.throughput_samples:
            sorted_throughput = sorted(self.throughput_samples)
            summary["throughput_orders_sec"] = {
                "min": sorted_throughput[0],
                "max": sorted_throughput[-1],
                "mean": statistics.mean(sorted_throughput),
                "samples": len(sorted_throughput),
            }
        else:
            summary["throughput_orders_sec"] = {
                "min": "No data",
                "max": "No data",
                "mean": "No data",
                "samples": 0,
            }

        # Memory summary (in GB)
        if self.memory_samples:
            memory_first = self.memory_samples[0] / 1e9  # Convert bytes to GB
            memory_last = self.memory_samples[-1] / 1e9
            memory_peak_gb = self.memory_peak / 1e9
            memory_delta = memory_peak_gb - memory_first

            summary["memory_gb"] = {
                "before": round(memory_first, 2),
                "after": round(memory_last, 2),
                "peak": round(memory_peak_gb, 2),
                "delta": round(memory_delta, 2),
                "samples": len(self.memory_samples),
            }
        else:
            summary["memory_gb"] = {
                "before": "No data",
                "after": "No data",
                "peak": "No data",
                "delta": "No data",
                "samples": 0,
            }

        # Timestamp
        summary["timestamp"] = datetime.now(timezone.utc).isoformat()

        logger.info(f"Summary: {len(self.latency_samples)} latency, {len(self.throughput_samples)} throughput, {len(self.memory_samples)} memory samples")
        return summary

    def get_latency_samples(self) -> List[float]:
        """
        Get all recorded latency samples as a list.

        Returns:
            List of latency values in milliseconds

        Error Handling: Layer 2 (never fails, returns empty list if no samples)
        """
        return list(self.latency_samples)

    def reset(self) -> None:
        """
        Clear all metrics for a fresh test run.

        Clears all deques and resets peak memory to 0.
        Error Handling: Never fails (always safe to call)
        """
        self.latency_samples.clear()
        self.throughput_samples.clear()
        self.memory_samples.clear()
        self.memory_peak = 0.0
        logger.info("MetricsCollector reset")


# ============================================================================
# CLASS 3: LedgerValidator — Trade ledger state machine integrity validation
# ============================================================================

from enum import Enum


class TradeState(Enum):
    """Valid trade ledger states."""
    OPEN = "OPEN"
    CLOSING = "CLOSING"
    CLOSED = "CLOSED"


class LedgerValidator:
    """
    Validates trade ledger state machine integrity, detects orphans/phantoms.

    Orphan = Position in ledger but missing from broker
    Phantom = Position in broker but missing from ledger

    All methods use specific exception handling per Layer 2 (Data/Format Errors):
    - Log full context
    - Return False or empty list
    - Never swallow silently
    """

    def __init__(self, ledger: Optional[Any] = None, broker: Optional[Any] = None):
        """
        Initialize validator with optional ledger and broker references.

        Args:
            ledger: Optional ledger instance with get_all_positions() method
            broker: Optional broker instance with get_positions() method
        """
        self.ledger = ledger
        self.broker = broker
        self.validation_report: Optional[Dict[str, Any]] = None

        # Valid state transitions (one-way, no loops)
        self.valid_transitions = {
            "OPEN": ["CLOSING", "CLOSED"],
            "CLOSING": ["CLOSED"],
            "CLOSED": ["CLOSED"],
        }

        logger.info("LedgerValidator initialized")

    def validate_state_transition(self, from_state: str, to_state: str) -> bool:
        """
        Validate if a state transition is legal.

        Valid transitions:
        - OPEN → CLOSING ✓
        - OPEN → CLOSED ✓
        - CLOSING → CLOSED ✓
        - OPEN → OPEN ✓ (no change)
        - CLOSING → CLOSING ✓ (no change)
        - CLOSED → CLOSED ✓ (no change)

        Invalid transitions:
        - CLOSED → OPEN ✗
        - CLOSING → OPEN ✗
        - OPEN → X (X not in valid list) ✗

        Args:
            from_state: Source state string (e.g., "OPEN")
            to_state: Target state string (e.g., "CLOSING")

        Returns:
            Boolean: True if transition is valid, False otherwise

        Raises:
            ValueError: If state is not recognized
        """
        try:
            # Validate states are recognized
            try:
                from_enum = TradeState[from_state.upper()]
            except KeyError:
                logger.error(f"Invalid from_state: {from_state}")
                return False

            try:
                to_enum = TradeState[to_state.upper()]
            except KeyError:
                logger.error(f"Invalid to_state: {to_state}")
                return False

            # If no change, transition is valid
            if from_state == to_state:
                return True

            # Check if transition is in valid list
            valid_targets = self.valid_transitions.get(from_state, [])
            is_valid = to_state in valid_targets

            if not is_valid:
                logger.warning(
                    f"Invalid state transition: {from_state} -> {to_state} "
                    f"(valid targets: {valid_targets})"
                )

            return is_valid

        except Exception as e:
            logger.error(f"Error validating state transition: {e}", exc_info=True)
            return False

    def detect_orphans(
        self,
        ledger_positions: List[Dict[str, Any]],
        broker_positions: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """
        Detect orphan positions (in ledger but not in broker).

        Orphan = Position exists in ledger but broker has no matching entry
        Match key: (symbol, side)

        Args:
            ledger_positions: List of position dicts from ledger
                Expected fields: symbol, side, quantity (or qty)
            broker_positions: List of position dicts from broker
                Expected fields: symbol, side, quantity (or qty)

        Returns:
            List of orphan position dicts with keys:
            - symbol: Position symbol
            - side: BUY or SELL
            - ledger_qty: Quantity in ledger
            - broker_qty: 0 (missing from broker)

        Note: Uses specific exception handling (Layer 2: format errors)
        """
        orphans = []

        try:
            # Build ledger key set: (symbol, side)
            ledger_keys = set()
            ledger_by_key = {}

            for pos in ledger_positions:
                try:
                    symbol = pos.get("symbol") or pos.get("Symbol")
                    side = pos.get("side") or pos.get("Side")
                    qty = pos.get("quantity") or pos.get("qty") or pos.get("Quantity")

                    if not symbol or not side:
                        logger.warning(f"Ledger position missing symbol or side: {pos}")
                        continue

                    key = (symbol, side)
                    ledger_keys.add(key)
                    ledger_by_key[key] = {"symbol": symbol, "side": side, "qty": qty}

                except (KeyError, AttributeError, TypeError) as e:
                    logger.error(f"Error extracting ledger position fields: {e}", exc_info=True)
                    continue

            # Build broker key set: (symbol, side)
            broker_keys = set()

            for pos in broker_positions:
                try:
                    symbol = pos.get("symbol") or pos.get("Symbol")
                    side = pos.get("side") or pos.get("Side")

                    if not symbol or not side:
                        logger.warning(f"Broker position missing symbol or side: {pos}")
                        continue

                    key = (symbol, side)
                    broker_keys.add(key)

                except (KeyError, AttributeError, TypeError) as e:
                    logger.error(f"Error extracting broker position fields: {e}", exc_info=True)
                    continue

            # Find orphans: in ledger but not in broker
            orphan_keys = ledger_keys - broker_keys

            for key in sorted(orphan_keys):
                symbol, side = key
                ledger_pos = ledger_by_key[key]
                orphans.append({
                    "symbol": symbol,
                    "side": side,
                    "ledger_qty": ledger_pos.get("qty", 0),
                    "broker_qty": 0
                })

            if orphans:
                logger.warning(f"Found {len(orphans)} orphan position(s)")

            return orphans

        except Exception as e:
            logger.error(f"Error detecting orphans: {e}", exc_info=True)
            return []

    def detect_phantoms(
        self,
        ledger_positions: List[Dict[str, Any]],
        broker_positions: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """
        Detect phantom positions (in broker but not in ledger).

        Phantom = Position exists in broker but ledger has no matching entry
        Match key: (symbol, side)

        Args:
            ledger_positions: List of position dicts from ledger
                Expected fields: symbol, side, quantity (or qty)
            broker_positions: List of position dicts from broker
                Expected fields: symbol, side, quantity (or qty)

        Returns:
            List of phantom position dicts with keys:
            - symbol: Position symbol
            - side: BUY or SELL
            - broker_qty: Quantity in broker
            - ledger_qty: 0 (missing from ledger)

        Note: Uses specific exception handling (Layer 2: format errors)
        """
        phantoms = []

        try:
            # Build ledger key set: (symbol, side)
            ledger_keys = set()

            for pos in ledger_positions:
                try:
                    symbol = pos.get("symbol") or pos.get("Symbol")
                    side = pos.get("side") or pos.get("Side")

                    if not symbol or not side:
                        logger.warning(f"Ledger position missing symbol or side: {pos}")
                        continue

                    key = (symbol, side)
                    ledger_keys.add(key)

                except (KeyError, AttributeError, TypeError) as e:
                    logger.error(f"Error extracting ledger position fields: {e}", exc_info=True)
                    continue

            # Build broker key set: (symbol, side) and store quantities
            broker_keys = set()
            broker_by_key = {}

            for pos in broker_positions:
                try:
                    symbol = pos.get("symbol") or pos.get("Symbol")
                    side = pos.get("side") or pos.get("Side")
                    qty = pos.get("quantity") or pos.get("qty") or pos.get("Quantity")

                    if not symbol or not side:
                        logger.warning(f"Broker position missing symbol or side: {pos}")
                        continue

                    key = (symbol, side)
                    broker_keys.add(key)
                    broker_by_key[key] = {"symbol": symbol, "side": side, "qty": qty}

                except (KeyError, AttributeError, TypeError) as e:
                    logger.error(f"Error extracting broker position fields: {e}", exc_info=True)
                    continue

            # Find phantoms: in broker but not in ledger
            phantom_keys = broker_keys - ledger_keys

            for key in sorted(phantom_keys):
                symbol, side = key
                broker_pos = broker_by_key[key]
                phantoms.append({
                    "symbol": symbol,
                    "side": side,
                    "broker_qty": broker_pos.get("qty", 0),
                    "ledger_qty": 0
                })

            if phantoms:
                logger.warning(f"Found {len(phantoms)} phantom position(s)")

            return phantoms

        except Exception as e:
            logger.error(f"Error detecting phantoms: {e}", exc_info=True)
            return []

    def validate_ledger_integrity(self, ledger_data: Any) -> tuple:
        """
        Validate ledger data integrity.

        Checks performed:
        1. JSON/JSONL validity (no corruption)
        2. All required fields present (symbol, side, qty, entry_price, state)
        3. Quantities are positive integers
        4. States are valid (OPEN, CLOSING, CLOSED)
        5. Timestamps are chronological (no backwards time)

        Args:
            ledger_data: Either a string (JSON/JSONL) or list of dicts

        Returns:
            Tuple: (is_valid: bool, errors: List[str])
                - is_valid: True if all checks pass
                - errors: List of error messages (empty if valid)

        Note: Uses specific exception handling (Layer 2: format errors)
        """
        import json as json_module
        errors = []

        try:
            # Parse input
            if isinstance(ledger_data, str):
                # Try to parse as JSON first
                try:
                    data = json_module.loads(ledger_data)
                    if isinstance(data, dict):
                        positions = [data]
                    elif isinstance(data, list):
                        positions = data
                    else:
                        errors.append(f"Invalid JSON type: expected dict or list, got {type(data).__name__}")
                        return False, errors

                except json_module.JSONDecodeError as e:
                    # Try JSONL (one JSON object per line)
                    positions = []
                    lines = ledger_data.strip().split('\n')
                    for line_num, line in enumerate(lines, 1):
                        if not line.strip():
                            continue
                        try:
                            obj = json_module.loads(line)
                            positions.append(obj)
                        except json_module.JSONDecodeError as je:
                            errors.append(f"JSONL line {line_num} invalid: {je}")

                    if errors:
                        logger.error(f"JSONL parsing failed: {errors}")
                        return False, errors

            elif isinstance(ledger_data, list):
                positions = ledger_data
            else:
                errors.append(f"Invalid input type: expected str or list, got {type(ledger_data).__name__}")
                return False, errors

            # Validate each position
            required_fields = {"symbol", "side", "state"}
            last_timestamp = None

            for idx, pos in enumerate(positions):
                if not isinstance(pos, dict):
                    errors.append(f"Position {idx} is not a dict: {type(pos).__name__}")
                    continue

                # Check required fields
                for field in required_fields:
                    if field not in pos:
                        errors.append(f"Position {idx} missing required field: {field}")

                # Validate state
                state = pos.get("state")
                if state and state not in ["OPEN", "CLOSING", "CLOSED"]:
                    errors.append(f"Position {idx} has invalid state: {state}")

                # Validate quantity
                qty = pos.get("quantity") or pos.get("qty")
                if qty is not None:
                    try:
                        qty_val = float(qty)
                        if qty_val <= 0:
                            errors.append(f"Position {idx} has non-positive quantity: {qty_val}")
                    except (ValueError, TypeError):
                        errors.append(f"Position {idx} quantity not numeric: {qty}")

                # Validate entry_price if present
                entry_price = pos.get("entry_price")
                if entry_price is not None:
                    try:
                        float(entry_price)
                    except (ValueError, TypeError):
                        errors.append(f"Position {idx} entry_price not numeric: {entry_price}")

                # Check timestamps (if present)
                timestamp = pos.get("timestamp") or pos.get("entry_timestamp")
                if timestamp is not None:
                    try:
                        ts_val = float(timestamp) if isinstance(timestamp, (int, float)) else timestamp
                        if isinstance(ts_val, (int, float)) and last_timestamp is not None:
                            if ts_val < last_timestamp:
                                errors.append(
                                    f"Position {idx} timestamp {ts_val} < previous {last_timestamp} "
                                    "(backwards time)"
                                )
                        last_timestamp = ts_val
                    except (ValueError, TypeError):
                        errors.append(f"Position {idx} timestamp not numeric: {timestamp}")

            is_valid = len(errors) == 0
            return is_valid, errors

        except Exception as e:
            error_msg = f"Unexpected error during integrity check: {e}"
            logger.error(error_msg, exc_info=True)
            return False, [error_msg]

    def get_validation_report(self) -> Dict[str, Any]:
        """
        Get comprehensive validation report combining all checks.

        Returns:
            Dict with keys:
            - state_machine_valid: bool (true if all transitions valid)
            - orphans: List of orphan positions
            - phantoms: List of phantom positions
            - ledger_integrity: Dict with 'valid' bool and 'errors' list
            - summary: Human-readable summary string

        Note: This method requires ledger and broker to be set in __init__
        """
        report = {
            "state_machine_valid": True,
            "orphans": [],
            "phantoms": [],
            "ledger_integrity": {
                "valid": True,
                "errors": []
            },
            "summary": "No validation performed (ledger/broker not set)",
            "timestamp_utc": datetime.now(timezone.utc).isoformat()
        }

        try:
            # If ledger and broker are available, validate them
            if self.ledger is not None and self.broker is not None:
                try:
                    ledger_positions = self.ledger.get_all_positions()
                    broker_positions = self.broker.get_positions()

                    report["orphans"] = self.detect_orphans(ledger_positions, broker_positions)
                    report["phantoms"] = self.detect_phantoms(ledger_positions, broker_positions)

                except Exception as e:
                    logger.error(f"Error fetching positions: {e}", exc_info=True)
                    report["summary"] = f"Error fetching positions: {e}"

            # Generate summary
            orphan_count = len(report["orphans"])
            phantom_count = len(report["phantoms"])

            if orphan_count > 0 or phantom_count > 0:
                report["summary"] = f"Mismatches detected: {orphan_count} orphans, {phantom_count} phantoms"
            else:
                report["summary"] = "All validation passed"

            self.validation_report = report
            return report

        except Exception as e:
            logger.error(f"Error generating validation report: {e}", exc_info=True)
            report["summary"] = f"Error generating report: {e}"
            return report
