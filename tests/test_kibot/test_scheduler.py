import pytest
from unittest.mock import Mock, patch
from src.kibot.scheduler import KibotScheduler
from src.kibot.models import KibotInterval


@pytest.fixture
def scheduler():
    """Fixture for KibotScheduler"""
    rq_queue = Mock()
    apscheduler = Mock()
    apscheduler.get_jobs = Mock(return_value=[])
    apscheduler.add_job = Mock()
    return KibotScheduler(rq_queue, apscheduler)


def test_scheduler_adds_minute_jobs(scheduler):
    """Test scheduler creates minute-interval jobs"""
    config = {
        "symbols": ["ES", "NQ"],
        "intervals": ["1", "5"],
        "schedule_minute_interval": 1
    }
    scheduler.setup_minute_jobs(config)
    # Verify jobs were added
    assert scheduler.minute_jobs_count == 4  # 2 symbols * 2 intervals


def test_scheduler_adds_daily_jobs(scheduler):
    """Test scheduler creates daily jobs"""
    config = {
        "symbols": ["ES", "NQ"],
        "schedule_daily_enabled": True,
        "schedule_daily_time": "09:30"
    }
    scheduler.setup_daily_jobs(config)
    # Verify jobs were added
    assert scheduler.daily_jobs_count == 2


def test_scheduler_skips_daily_if_disabled(scheduler):
    """Test scheduler skips daily jobs when disabled"""
    config = {
        "symbols": ["ES", "NQ"],
        "schedule_daily_enabled": False,
    }
    scheduler.setup_daily_jobs(config)
    # No daily jobs should be added
    assert scheduler.daily_jobs_count == 0
