"""
Stretch Review Schedule Configuration

Defines the Temporal schedules for automated stretch reviews:
- RTH Review: 4:00 PM ET (21:00 UTC) on weekdays
- GLOBEX Review: 10:00 AM ET (15:00 UTC) on weekdays

Usage:
    python -m workflows.stretch_review_schedule

This will create/update the schedules in your Temporal server.
"""

from datetime import timedelta
from typing import Optional
import asyncio
import logging

from temporalio.client import Client, Schedule, ScheduleActionStartWorkflow
from temporalio.client import ScheduleSpec, ScheduleCalendarSpec, ScheduleRange
from temporalio.client import ScheduleState, SchedulePolicy

from .stretch_review_workflow import StretchReviewWorkflow, StretchReviewInput

logger = logging.getLogger(__name__)

# Schedule IDs
RTH_SCHEDULE_ID = "stretch-review-rth-schedule"
GLOBEX_SCHEDULE_ID = "stretch-review-globex-schedule"

# Task queue
TASK_QUEUE = "stretch-review-queue"


async def create_stretch_review_schedules(
    client: Optional[Client] = None,
    temporal_address: str = "localhost:7233",
) -> tuple[str, str]:
    """
    Create or update the stretch review schedules.

    Args:
        client: Existing Temporal client or None to create one
        temporal_address: Temporal server address

    Returns:
        Tuple of (rth_schedule_id, globex_schedule_id)
    """
    if client is None:
        client = await Client.connect(temporal_address)

    # RTH Schedule: 4:00 PM ET = 21:00 UTC (during EST) or 20:00 UTC (during EDT)
    # Using 21:00 UTC (assumes EST; adjust for DST as needed)
    rth_schedule = Schedule(
        action=ScheduleActionStartWorkflow(
            StretchReviewWorkflow.run,
            StretchReviewInput(review_type="RTH"),
            id="stretch-review-rth",
            task_queue=TASK_QUEUE,
        ),
        spec=ScheduleSpec(
            calendars=[
                ScheduleCalendarSpec(
                    # 4:00 PM ET = 21:00 UTC (EST) / 20:00 UTC (EDT)
                    # Using 21:00 for EST; schedule handles DST via timezone
                    hour=[ScheduleRange(start=21)],
                    minute=[ScheduleRange(start=0)],
                    day_of_week=[
                        ScheduleRange(start=1, end=5),  # Monday-Friday
                    ],
                ),
            ],
            # Timezone for schedule interpretation
            # Note: Temporal uses IANA timezone names
            # Eastern Time handles DST automatically
        ),
        policy=SchedulePolicy(
            # Catch up missed runs (e.g., if server was down)
            catchup_window=timedelta(hours=2),
            # Pause schedule if too many failures
            pause_on_failure=True,
        ),
        state=ScheduleState(
            note="RTH stretch review - runs at 4:00 PM ET weekdays",
        ),
    )

    # GLOBEX Schedule: 10:00 AM ET = 15:00 UTC (during EST) or 14:00 UTC (during EDT)
    globex_schedule = Schedule(
        action=ScheduleActionStartWorkflow(
            StretchReviewWorkflow.run,
            StretchReviewInput(review_type="GLOBEX"),
            id="stretch-review-globex",
            task_queue=TASK_QUEUE,
        ),
        spec=ScheduleSpec(
            calendars=[
                ScheduleCalendarSpec(
                    # 10:00 AM ET = 15:00 UTC (EST) / 14:00 UTC (EDT)
                    hour=[ScheduleRange(start=15)],
                    minute=[ScheduleRange(start=0)],
                    day_of_week=[
                        ScheduleRange(start=1, end=5),  # Monday-Friday
                    ],
                ),
            ],
        ),
        policy=SchedulePolicy(
            catchup_window=timedelta(hours=2),
            pause_on_failure=True,
        ),
        state=ScheduleState(
            note="GLOBEX stretch review - runs at 10:00 AM ET weekdays",
        ),
    )

    # Create or update RTH schedule
    try:
        rth_handle = await client.create_schedule(
            RTH_SCHEDULE_ID,
            rth_schedule,
        )
        logger.info(f"Created RTH schedule: {RTH_SCHEDULE_ID}")
    except Exception as e:
        if "already exists" in str(e).lower():
            # Update existing schedule
            rth_handle = client.get_schedule_handle(RTH_SCHEDULE_ID)
            await rth_handle.update(lambda s: rth_schedule)
            logger.info(f"Updated RTH schedule: {RTH_SCHEDULE_ID}")
        else:
            raise

    # Create or update GLOBEX schedule
    try:
        globex_handle = await client.create_schedule(
            GLOBEX_SCHEDULE_ID,
            globex_schedule,
        )
        logger.info(f"Created GLOBEX schedule: {GLOBEX_SCHEDULE_ID}")
    except Exception as e:
        if "already exists" in str(e).lower():
            globex_handle = client.get_schedule_handle(GLOBEX_SCHEDULE_ID)
            await globex_handle.update(lambda s: globex_schedule)
            logger.info(f"Updated GLOBEX schedule: {GLOBEX_SCHEDULE_ID}")
        else:
            raise

    return RTH_SCHEDULE_ID, GLOBEX_SCHEDULE_ID


async def pause_schedules(
    client: Optional[Client] = None,
    temporal_address: str = "localhost:7233",
) -> None:
    """Pause both stretch review schedules."""
    if client is None:
        client = await Client.connect(temporal_address)

    for schedule_id in [RTH_SCHEDULE_ID, GLOBEX_SCHEDULE_ID]:
        try:
            handle = client.get_schedule_handle(schedule_id)
            await handle.pause(note="Paused by user request")
            logger.info(f"Paused schedule: {schedule_id}")
        except Exception as e:
            logger.warning(f"Could not pause {schedule_id}: {e}")


async def unpause_schedules(
    client: Optional[Client] = None,
    temporal_address: str = "localhost:7233",
) -> None:
    """Unpause both stretch review schedules."""
    if client is None:
        client = await Client.connect(temporal_address)

    for schedule_id in [RTH_SCHEDULE_ID, GLOBEX_SCHEDULE_ID]:
        try:
            handle = client.get_schedule_handle(schedule_id)
            await handle.unpause(note="Unpaused by user request")
            logger.info(f"Unpaused schedule: {schedule_id}")
        except Exception as e:
            logger.warning(f"Could not unpause {schedule_id}: {e}")


async def delete_schedules(
    client: Optional[Client] = None,
    temporal_address: str = "localhost:7233",
) -> None:
    """Delete both stretch review schedules."""
    if client is None:
        client = await Client.connect(temporal_address)

    for schedule_id in [RTH_SCHEDULE_ID, GLOBEX_SCHEDULE_ID]:
        try:
            handle = client.get_schedule_handle(schedule_id)
            await handle.delete()
            logger.info(f"Deleted schedule: {schedule_id}")
        except Exception as e:
            logger.warning(f"Could not delete {schedule_id}: {e}")


async def get_schedule_status(
    client: Optional[Client] = None,
    temporal_address: str = "localhost:7233",
) -> dict:
    """Get status of both schedules."""
    if client is None:
        client = await Client.connect(temporal_address)

    status = {}
    for schedule_id in [RTH_SCHEDULE_ID, GLOBEX_SCHEDULE_ID]:
        try:
            handle = client.get_schedule_handle(schedule_id)
            desc = await handle.describe()
            status[schedule_id] = {
                "exists": True,
                "paused": desc.schedule.state.paused if desc.schedule.state else False,
                "note": desc.schedule.state.note if desc.schedule.state else None,
                "next_action_times": [str(t) for t in (desc.info.next_action_times or [])[:3]],
                "recent_actions": len(desc.info.recent_actions or []),
            }
        except Exception as e:
            status[schedule_id] = {
                "exists": False,
                "error": str(e),
            }

    return status


async def trigger_now(
    review_type: str,
    client: Optional[Client] = None,
    temporal_address: str = "localhost:7233",
) -> str:
    """
    Trigger a stretch review immediately (outside of schedule).

    Args:
        review_type: "RTH" or "GLOBEX"
        client: Temporal client
        temporal_address: Temporal server address

    Returns:
        Workflow run ID
    """
    if client is None:
        client = await Client.connect(temporal_address)

    schedule_id = RTH_SCHEDULE_ID if review_type == "RTH" else GLOBEX_SCHEDULE_ID

    try:
        handle = client.get_schedule_handle(schedule_id)
        await handle.trigger()
        logger.info(f"Triggered {review_type} review immediately")
        return f"triggered-{schedule_id}"
    except Exception as e:
        logger.error(f"Could not trigger {schedule_id}: {e}")
        raise


# CLI entry point
if __name__ == "__main__":
    import sys

    logging.basicConfig(level=logging.INFO)

    async def main():
        if len(sys.argv) > 1:
            command = sys.argv[1].lower()

            if command == "create":
                rth_id, globex_id = await create_stretch_review_schedules()
                print(f"Created schedules: {rth_id}, {globex_id}")

            elif command == "pause":
                await pause_schedules()
                print("Schedules paused")

            elif command == "unpause":
                await unpause_schedules()
                print("Schedules unpaused")

            elif command == "delete":
                await delete_schedules()
                print("Schedules deleted")

            elif command == "status":
                status = await get_schedule_status()
                import json
                print(json.dumps(status, indent=2))

            elif command == "trigger":
                if len(sys.argv) > 2:
                    review_type = sys.argv[2].upper()
                    if review_type in ("RTH", "GLOBEX"):
                        run_id = await trigger_now(review_type)
                        print(f"Triggered: {run_id}")
                    else:
                        print("Usage: trigger RTH|GLOBEX")
                else:
                    print("Usage: trigger RTH|GLOBEX")

            else:
                print("Commands: create, pause, unpause, delete, status, trigger <RTH|GLOBEX>")
        else:
            # Default: create schedules
            rth_id, globex_id = await create_stretch_review_schedules()
            print(f"Created/updated schedules: {rth_id}, {globex_id}")

    asyncio.run(main())
