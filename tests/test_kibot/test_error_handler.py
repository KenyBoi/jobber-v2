import pytest
import requests
from src.kibot.error_handler import (
    KibotError, ErrorLayer, handle_kibot_exception,
    should_retry, is_permanent_failure
)


def test_error_classification_transient():
    """Test Layer 1 (transient) error detection"""
    timeout_err = requests.Timeout("Connection timed out")
    assert handle_kibot_exception(timeout_err) == ErrorLayer.TRANSIENT

    rate_limit = requests.HTTPError()
    rate_limit.response = type('obj', (object,), {'status_code': 429})()
    assert handle_kibot_exception(rate_limit) == ErrorLayer.TRANSIENT


def test_error_classification_data():
    """Test Layer 2 (data/format) error detection"""
    json_err = ValueError("Invalid JSON")
    assert handle_kibot_exception(json_err) == ErrorLayer.DATA

    key_err = KeyError("Missing required field")
    assert handle_kibot_exception(key_err) == ErrorLayer.DATA


def test_error_classification_critical():
    """Test Layer 3 (critical) error detection"""
    oserror = OSError()
    oserror.errno = 28  # ENOSPC (disk full)
    assert handle_kibot_exception(oserror) == ErrorLayer.CRITICAL


def test_should_retry_transient():
    """Test retry logic for transient errors"""
    assert should_retry(ErrorLayer.TRANSIENT, retry_count=0) == True
    assert should_retry(ErrorLayer.TRANSIENT, retry_count=3) == False  # Max 3 retries
    assert should_retry(ErrorLayer.DATA, retry_count=0) == False
    assert should_retry(ErrorLayer.CRITICAL, retry_count=0) == False


def test_is_permanent_failure():
    """Test permanent failure detection"""
    assert is_permanent_failure(ErrorLayer.DATA) == True
    assert is_permanent_failure(ErrorLayer.CRITICAL) == True
    assert is_permanent_failure(ErrorLayer.TRANSIENT) == False
