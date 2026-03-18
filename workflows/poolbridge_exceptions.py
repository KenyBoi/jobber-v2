#!/usr/bin/env python3
"""
PoolBridge Exception Handling Module

Implements the 3-layer exception model for A2A ↔ Hatchet synchronization:
- Layer 1 (Transient): Network, rate limiting, database locks → RETRY WITH BACKOFF
- Layer 2 (Data/Format): Invalid responses, corrupted JSON → FAIL FAST, LOG CONTEXT
- Layer 3 (Infrastructure): Disk full, permissions, corruption → CRITICAL, EXIT

Per CLAUDE.md Task-4: Exception Handling Standards (lines 354-495)

Usage:
    from workflows.poolbridge_exceptions import (
        PoolBridgeException,
        handle_hatchet_error,
        handle_a2a_io_error,
        handle_a2a_json_error,
    )

    try:
        response = requests.post(url, json=payload)
    except Exception as e:
        if handle_hatchet_error(e):  # Returns True if transient (retry)
            # Caller implements retry with backoff
            pass
        # If returned False, error is permanent (Layer 2 or 3)
"""

import errno
import json
import logging
import os
import sys
import time
from pathlib import Path
from typing import Any, Callable, Optional, Type, TypeVar, Union

logger = logging.getLogger(__name__)

T = TypeVar("T")


# =============================================================================
# BASE EXCEPTION CLASSES
# =============================================================================


class PoolBridgeException(Exception):
    """Base exception for all PoolBridge errors."""

    def __init__(self, message: str, layer: int, cause: Optional[Exception] = None):
        """
        Initialize PoolBridge exception.

        Args:
            message: Human-readable error message
            layer: Exception layer (1=transient, 2=permanent, 3=critical)
            cause: Original exception that caused this error
        """
        super().__init__(message)
        self.message = message
        self.layer = layer
        self.cause = cause

    def is_transient(self) -> bool:
        """Check if error is transient (Layer 1) - should retry."""
        return self.layer == 1

    def is_permanent(self) -> bool:
        """Check if error is permanent (Layer 2) - should fail fast."""
        return self.layer == 2

    def is_critical(self) -> bool:
        """Check if error is critical (Layer 3) - should exit."""
        return self.layer == 3


class TransientError(PoolBridgeException):
    """
    Layer 1: Transient Errors (RETRY WITH BACKOFF)

    Temporary, recoverable failures. Caller should retry with exponential backoff.
    Examples:
    - Network timeouts, connection resets
    - Hatchet API rate limiting (HTTP 429)
    - Database locked errors
    - Temporary service unavailability (HTTP 503)
    """

    def __init__(self, message: str, cause: Optional[Exception] = None):
        super().__init__(message, layer=1, cause=cause)


class PermanentError(PoolBridgeException):
    """
    Layer 2: Data/Format Errors (FAIL FAST, LOG CONTEXT)

    Permanent, non-recoverable failures. Should NOT retry.
    Examples:
    - Invalid Hatchet job response (missing fields)
    - Corrupted A2A task JSON
    - Invalid task metadata format
    - Schema validation errors
    """

    def __init__(self, message: str, cause: Optional[Exception] = None):
        super().__init__(message, layer=2, cause=cause)


class CriticalError(PoolBridgeException):
    """
    Layer 3: Infrastructure Errors (CRITICAL, EXIT PROCESS)

    System-level failures that indicate operational crisis. Process should exit.
    Examples:
    - Disk full on A2A data directory (errno 28)
    - File permissions denied on critical paths
    - A2A pool filesystem corruption
    - fsync failure (data not persisted to disk)
    """

    def __init__(self, message: str, cause: Optional[Exception] = None):
        super().__init__(message, layer=3, cause=cause)


# =============================================================================
# HATCHET ERROR CLASSIFICATION
# =============================================================================


class HatchetNetworkError(TransientError):
    """Network connectivity failure (ECONNREFUSED, ETIMEDOUT)."""

    pass


class HatchetTimeoutError(TransientError):
    """Hatchet API did not respond within timeout."""

    pass


class HatchetRateLimitError(TransientError):
    """Hatchet returned HTTP 429 - Too Many Requests."""

    pass


class HatchetServerError(TransientError):
    """Hatchet returned HTTP 5xx - Server Error."""

    pass


class HatchetInvalidResponseError(PermanentError):
    """Invalid or malformed response from Hatchet API."""

    pass


class HatchetAuthenticationError(PermanentError):
    """Hatchet authentication failed (invalid token)."""

    pass


# =============================================================================
# A2A FILE I/O ERROR CLASSIFICATION
# =============================================================================


class A2AIOError(PoolBridgeException):
    """Base class for A2A file I/O errors."""

    pass


class A2AJSONError(PermanentError):
    """Corrupted or invalid A2A JSON file."""

    pass


class A2APermissionError(CriticalError):
    """Permission denied on critical A2A path."""

    pass


class A2ADiskFullError(CriticalError):
    """Disk full (errno 28 - ENOSPC) on A2A data directory."""

    pass


# =============================================================================
# HATCHET ERROR HANDLERS
# =============================================================================


def handle_hatchet_error(
    error: Exception,
    context: str = "",
) -> bool:
    """
    Classify and handle Hatchet API error.

    Args:
        error: Exception from Hatchet API call
        context: Additional context for logging

    Returns:
        True if error is transient (caller should retry)
        False if error is permanent (caller should fail fast)

    Raises:
        CriticalError: If error is critical (should exit)
    """
    try:
        # Try to extract response info for HTTP errors
        status_code = None
        response_text = None

        # Handle requests.HTTPError and requests.ConnectionError
        if hasattr(error, "response") and error.response is not None:
            status_code = error.response.status_code
            response_text = error.response.text[:500]  # Limit log output

        # Timeout errors → Layer 1 (transient) - check first for specificity
        if isinstance(error, TimeoutError) or "timeout" in str(error).lower():
            logger.warning(
                f"Transient timeout error (retry): {error}. {context}"
            )
            raise HatchetTimeoutError(str(error), cause=error)

        # Network errors → Layer 1 (transient)
        if isinstance(error, ConnectionError):
            logger.warning(
                f"Transient network error (retry): {type(error).__name__}: {error}. {context}"
            )
            raise HatchetNetworkError(str(error), cause=error)

        # HTTP 429 (Rate Limit) → Layer 1 (transient)
        if status_code == 429:
            logger.warning(
                f"Hatchet rate limit (HTTP 429): Retry after backoff. {context}"
            )
            raise HatchetRateLimitError("Hatchet rate limited (HTTP 429)", cause=error)

        # HTTP 5xx (Server Error) → Layer 1 (transient)
        if status_code and 500 <= status_code < 600:
            logger.warning(
                f"Hatchet server error (HTTP {status_code}): Retry after backoff. {context}"
            )
            raise HatchetServerError(
                f"Hatchet server error: HTTP {status_code}",
                cause=error,
            )

        # HTTP 401/403 (Authentication) → Layer 2 (permanent)
        if status_code in (401, 403):
            logger.error(
                f"Hatchet authentication failed (HTTP {status_code}): "
                f"Invalid token or insufficient permissions. {context}"
            )
            raise HatchetAuthenticationError(
                f"Hatchet authentication failed: HTTP {status_code}",
                cause=error,
            )

        # HTTP 4xx (Client Error) → Layer 2 (permanent)
        if status_code and 400 <= status_code < 500:
            logger.error(
                f"Hatchet client error (HTTP {status_code}): {response_text}. {context}"
            )
            raise HatchetInvalidResponseError(
                f"Hatchet invalid response: HTTP {status_code}: {response_text}",
                cause=error,
            )

        # JSON decode errors → Layer 2 (permanent)
        if isinstance(error, json.JSONDecodeError):
            logger.error(
                f"Hatchet response invalid JSON at line {error.lineno}: {error.msg}. {context}"
            )
            raise HatchetInvalidResponseError(
                f"Invalid JSON response from Hatchet: {error.msg}",
                cause=error,
            )

        # Missing required fields in response → Layer 2 (permanent)
        if isinstance(error, (KeyError, ValueError, TypeError)):
            logger.error(
                f"Hatchet response invalid format: {type(error).__name__}: {error}. {context}"
            )
            raise HatchetInvalidResponseError(
                f"Invalid response format from Hatchet: {error}",
                cause=error,
            )

        # Unknown error → Log as warning and treat as transient (safest default)
        logger.warning(
            f"Unknown Hatchet error (treating as transient): "
            f"{type(error).__name__}: {error}. {context}"
        )
        raise HatchetNetworkError(f"Unknown Hatchet error: {error}", cause=error)

    except PoolBridgeException:
        # Re-raise PoolBridge exceptions
        raise
    except Exception as e:
        # Catch any classification errors and log
        logger.error(
            f"Error classifying Hatchet error: {type(e).__name__}: {e}. "
            f"Original error: {type(error).__name__}: {error}. {context}"
        )
        raise


# =============================================================================
# A2A FILE I/O ERROR HANDLERS
# =============================================================================


def handle_a2a_io_error(
    error: IOError,
    path: Optional[Path] = None,
    context: str = "",
) -> None:
    """
    Classify and handle A2A file I/O error.

    Args:
        error: IOError from A2A file operation
        path: File path that caused the error (optional)
        context: Additional context for logging

    Raises:
        A2ADiskFullError: If disk full (errno 28)
        A2APermissionError: If permission denied
        PermanentError: For other I/O errors
    """
    errno_value = getattr(error, "errno", None)
    path_str = str(path) if path else "unknown"

    # Disk full (ENOSPC = errno 28)
    if errno_value == errno.ENOSPC or errno_value == 28:
        msg = f"CRITICAL: Disk full on A2A data directory: {path_str}. {context}"
        logger.critical(msg)
        raise A2ADiskFullError(msg, cause=error)

    # I/O error (EIO = errno 5)
    if errno_value == errno.EIO or errno_value == 5:
        msg = f"CRITICAL: I/O error on A2A data file: {path_str}. {context}"
        logger.critical(msg)
        raise CriticalError(msg, cause=error)

    # Permission denied
    if isinstance(error, PermissionError) or errno_value == errno.EACCES:
        msg = f"CRITICAL: Permission denied on A2A path: {path_str}. {context}"
        logger.critical(msg)
        raise A2APermissionError(msg, cause=error)

    # Other I/O errors are permanent
    logger.error(
        f"A2A file I/O error: {type(error).__name__} (errno {errno_value}): {error}. "
        f"Path: {path_str}. {context}"
    )
    raise PermanentError(f"A2A file I/O error: {error}", cause=error)


def handle_a2a_json_error(
    error: json.JSONDecodeError,
    path: Optional[Path] = None,
    context: str = "",
) -> None:
    """
    Classify and handle A2A JSON decoding error.

    Args:
        error: JSONDecodeError from A2A JSON file
        path: File path that caused the error (optional)
        context: Additional context for logging

    Raises:
        A2AJSONError: Always (corrupted A2A JSON is permanent)
    """
    path_str = str(path) if path else "unknown"
    msg = (
        f"Corrupted A2A JSON file at {path_str} line {error.lineno}: {error.msg}. "
        f"Content: {error.doc[:200]}... {context}"
    )
    logger.error(msg)
    raise A2AJSONError(msg, cause=error)


def handle_a2a_missing_field_error(
    error: KeyError,
    required_field: str,
    path: Optional[Path] = None,
    context: str = "",
) -> None:
    """
    Classify and handle missing required field in A2A JSON.

    Args:
        error: KeyError from missing field
        required_field: Name of required field
        path: File path that caused the error (optional)
        context: Additional context for logging

    Raises:
        A2AJSONError: Always (missing field is permanent)
    """
    path_str = str(path) if path else "unknown"
    msg = (
        f"Invalid A2A task format at {path_str}: missing required field '{required_field}'. "
        f"{context}"
    )
    logger.error(msg)
    raise A2AJSONError(msg, cause=error)


# =============================================================================
# RETRY WITH EXPONENTIAL BACKOFF
# =============================================================================


def retry_with_backoff(
    fn: Callable[..., T],
    *args: Any,
    max_retries: int = 4,
    initial_delay_ms: int = 1000,
    multiplier: float = 2.0,
    jitter_ms: int = 100,
    context: str = "",
    **kwargs: Any,
) -> T:
    """
    Execute function with exponential backoff retry for Layer 1 (transient) errors.

    Args:
        fn: Callable to execute
        max_retries: Maximum number of retry attempts (default: 4 → 1s, 2s, 4s, 8s)
        initial_delay_ms: Initial delay in milliseconds (default: 1000ms = 1s)
        multiplier: Backoff multiplier per attempt (default: 2.0 for exponential)
        jitter_ms: Random jitter window in milliseconds (default: 100ms)
        context: Context string for logging
        *args: Positional arguments to pass to fn
        **kwargs: Keyword arguments to pass to fn

    Returns:
        Result of fn(*args, **kwargs)

    Raises:
        PermanentError: If error is Layer 2 (data/format)
        CriticalError: If error is Layer 3 (infrastructure)
        TransientError: If max retries exceeded (on Layer 1)

    Example:
        result = retry_with_backoff(
            requests.post,
            url,
            json=payload,
            max_retries=3,
            context="Hatchet job submission"
        )
    """
    import random

    last_error: Optional[Exception] = None

    for attempt in range(max_retries + 1):
        try:
            # Attempt function execution
            return fn(*args, **kwargs)

        except PoolBridgeException as e:
            # Layer 2 (permanent) or Layer 3 (critical) errors are never retried
            if not e.is_transient():
                raise

            # Layer 1 (transient): Maybe retry
            last_error = e

            if attempt < max_retries:
                # Calculate delay with exponential backoff and jitter
                delay_ms = int(
                    (initial_delay_ms * (multiplier ** attempt))
                    + random.randint(0, jitter_ms)
                )
                delay_s = delay_ms / 1000.0

                logger.warning(
                    f"Transient error (attempt {attempt + 1}/{max_retries + 1}), "
                    f"retrying in {delay_s:.2f}s: {e.message}. {context}"
                )
                time.sleep(delay_s)
                continue
            else:
                # Max retries exhausted
                logger.error(
                    f"Max retries ({max_retries + 1}) exhausted for: {e.message}. {context}"
                )
                raise

        except Exception as e:
            # Non-PoolBridge exceptions: classify and handle
            logger.error(
                f"Unexpected error (attempt {attempt + 1}/{max_retries + 1}): "
                f"{type(e).__name__}: {e}. {context}"
            )
            # Treat as transient (safest default for unknown errors)
            last_error = e

            if attempt < max_retries:
                delay_ms = int(
                    (initial_delay_ms * (multiplier ** attempt))
                    + random.randint(0, jitter_ms)
                )
                delay_s = delay_ms / 1000.0
                logger.warning(f"Retrying in {delay_s:.2f}s...")
                time.sleep(delay_s)
                continue
            else:
                raise TransientError(
                    f"Max retries exhausted: {e}",
                    cause=e,
                )

    # Should not reach here
    if last_error:
        raise last_error
    raise TransientError("Unknown error in retry loop")


# =============================================================================
# VALIDATION HELPERS
# =============================================================================


def validate_hatchet_job_response(data: Any, context: str = "") -> dict:
    """
    Validate Hatchet job response has required fields.

    Args:
        data: Response data to validate
        context: Additional context for logging

    Returns:
        Validated data as dict

    Raises:
        HatchetInvalidResponseError: If required fields missing or wrong type
    """
    if not isinstance(data, dict):
        logger.error(f"Invalid Hatchet response type: {type(data)}. {context}")
        raise HatchetInvalidResponseError(
            f"Expected dict, got {type(data).__name__}",
        )

    required_fields = ["id", "status", "createdAt"]
    missing = [f for f in required_fields if f not in data]

    if missing:
        logger.error(
            f"Hatchet response missing required fields: {missing}. "
            f"Response: {str(data)[:200]}... {context}"
        )
        raise HatchetInvalidResponseError(
            f"Missing required fields in Hatchet response: {missing}",
        )

    return data


def validate_a2a_task_schema(task_dict: dict, context: str = "") -> dict:
    """
    Validate A2A task JSON has required fields.

    Args:
        task_dict: Task dict to validate
        context: Additional context for logging

    Returns:
        Validated task dict

    Raises:
        A2AJSONError: If required fields missing or wrong type
    """
    if not isinstance(task_dict, dict):
        logger.error(f"Invalid A2A task type: {type(task_dict)}. {context}")
        raise A2AJSONError(
            f"Expected dict, got {type(task_dict).__name__}",
        )

    required_fields = ["id", "sprintId", "title", "status", "description", "input"]
    missing = [f for f in required_fields if f not in task_dict]

    if missing:
        logger.error(
            f"A2A task missing required fields: {missing}. "
            f"Task: {str(task_dict)[:200]}... {context}"
        )
        raise A2AJSONError(
            f"Missing required fields in A2A task: {missing}",
        )

    return task_dict
