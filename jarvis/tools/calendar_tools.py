"""
JARVIS — Calendar Tools
========================
Tools for checking the student's schedule and free time slots.

Current state: Routes to the Google Calendar adapter.
Returns 'not_configured' gracefully until OAuth credentials are added.

Registered tools:
    get_today_schedule()                → Events scheduled for today
    get_free_slots(date, hours_needed)  → Available study windows
"""

from jarvis.tools.registry import registry
from jarvis.adapters.gcal_adapter import gcal


# ------------------------------------------------------------------ #
#  get_today_schedule
# ------------------------------------------------------------------ #

@registry.register(
    description=(
        "Retrieve the student's calendar events for today. "
        "Useful for scheduling study blocks around existing commitments. "
        "Returns 'not_configured' if Google Calendar is not yet connected."
    ),
)
def get_today_schedule() -> dict:
    """
    Return today's calendar events from Google Calendar.

    No arguments required.

    Returns:
        Dict with today's event list or a not_configured status.
    """
    return gcal.get_today_events()


# ------------------------------------------------------------------ #
#  get_free_slots
# ------------------------------------------------------------------ #

@registry.register(
    description=(
        "Find free time windows on a given date suitable for studying. "
        "Checks the Google Calendar for existing events and returns gaps. "
        "Provide date as 'YYYY-MM-DD'. "
        "Returns 'not_configured' if Google Calendar is not yet connected."
    ),
)
def get_free_slots(target_date: str, hours_needed: float = 2.0) -> dict:
    """
    Find free study windows on a specific date.

    Args:
        target_date:  Date to check in 'YYYY-MM-DD' format.
        hours_needed: Minimum slot length in hours (default 2.0).

    Returns:
        Dict with free time slots or a not_configured status.
    """
    from datetime import date
    try:
        parsed_date = date.fromisoformat(target_date)
    except ValueError:
        return {
            "error": f"Invalid date format '{target_date}'. Use 'YYYY-MM-DD'.",
        }

    return gcal.check_free_slots(
        target_date=parsed_date,
        duration_hours=hours_needed,
    )
