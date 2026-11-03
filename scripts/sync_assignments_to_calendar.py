"""Sync 45 days of academic assignments to Google Calendar (2 distinct courses per deadline day)."""

import argparse
import json
import logging
import os
import sys
from collections import defaultdict
from datetime import date, datetime, time, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

from config import config
from jarvis.adapters.gcal_adapter import gcal

logger = logging.getLogger("jarvis.calendar_sync")


def clean_calendar_assignments(days: int = 50, dry_run: bool = False) -> int:
    """Remove existing assignment events (titles starting with 📝) from the calendar."""
    print("🧹 Scanning calendar for existing assignment events to clean...")
    res = gcal.list_events(days_ahead=days)
    if res.get("status") != "success":
        print(f"Could not list events: {res.get('message')}")
        return 0

    deleted = 0
    for ev in res.get("events", []):
        title = ev.get("title", "")
        ev_id = ev.get("id")
        if title.startswith("📝") and ev_id:
            if dry_run:
                print(f"  [DRY RUN] Would delete: {title} ({ev.get('start')[:10]})")
                deleted += 1
            else:
                del_res = gcal.delete_event(ev_id)
                if del_res.get("status") == "deleted":
                    print(f"  🗑️ Deleted: {title}")
                    deleted += 1
                else:
                    print(f"  ⚠️ Failed to delete {title}: {del_res.get('message')}")
    print(f"Clean complete: removed {deleted} assignment events.\n")
    return deleted


def create_course_pairs(assignments: list[dict]) -> list[tuple[dict, dict]]:
    """Pair assignments such that each pair contains 2 distinct courses."""
    by_course = defaultdict(list)
    for a in assignments:
        by_course[a.get("course_id", "CS")].append(a)

    courses = sorted(by_course.keys())
    pairs = []
    
    # Interleave courses so consecutive assignments are always from different courses
    interleaved = []
    max_len = max(len(lst) for lst in by_course.values())
    for idx in range(max_len):
        for c in courses:
            if idx < len(by_course[c]):
                interleaved.append(by_course[c][idx])

    for i in range(0, len(interleaved) - 1, 2):
        pairs.append((interleaved[i], interleaved[i + 1]))

    # If odd number, add remaining as single
    if len(interleaved) % 2 != 0:
        pairs.append((interleaved[-1], None))

    return pairs


def sync_assignments(days: int = 45, dry_run: bool = False, clean: bool = False) -> dict:
    data_file = Path("data/synthetic/assignments.json")
    if not data_file.exists():
        print(f"Error: {data_file} not found. Run python data/generate_synthetic_data.py first.")
        return {"status": "error", "message": "Assignments file not found"}

    with open(data_file, "r", encoding="utf-8") as f:
        assignments = json.load(f)

    if not assignments:
        print("No assignments found in synthetic data.")
        return {"status": "error", "message": "Empty assignments"}

    if not dry_run and not gcal.is_available():
        print("Google Calendar adapter is not available. Please check OAuth session in token.json.")
        return {"status": "error", "message": "Calendar not connected"}

    if clean and not dry_run:
        clean_calendar_assignments(days=days + 5, dry_run=dry_run)

    pairs = create_course_pairs(assignments)
    num_pairs = len(pairs)
    tz = ZoneInfo(config.DIGEST_TIMEZONE)
    today = date.today()

    print(f"📅 Distributing {len(assignments)} assignments into {num_pairs} pairs (2 distinct courses per day)")
    print(f"   across a {days}-day window ({today} to {today + timedelta(days=days)})...")
    print(f"   Official Deadline Time: 11:59 PM CDT\n")

    created = 0

    for i, (item_a, item_b) in enumerate(pairs):
        # Distribute the 20 deadline days across the 45-day window
        # First deadline is tomorrow (offset = 1)
        day_offset = int(i * (days - 2) / (num_pairs - 1)) + 1 if num_pairs > 1 else 1
        deadline_date = today + timedelta(days=day_offset)

        items_for_day = [item_a]
        if item_b is not None:
            items_for_day.append(item_b)

        print(f"📌 Deadline Day {i+1} — {deadline_date.isoformat()} (Due 11:59 PM):")

        for item in items_for_day:
            title = item.get("title", "Assignment")
            course_id = item.get("course_id", "CS")
            course_name = item.get("course_name", "Computer Science")
            effort = item.get("estimated_hours", 3.0)
            prio = item.get("priority", 3)
            desc_body = item.get("description", "")
            status = item.get("submission_status", "pending")

            summary = f"📝 {title} [{course_id}]"

            # Both due at 11:59 PM
            start_dt = datetime.combine(deadline_date, time(hour=23, minute=0), tzinfo=tz)
            end_dt = datetime.combine(deadline_date, time(hour=23, minute=59), tzinfo=tz)

            description = (
                f"Course: {course_name} ({course_id})\n"
                f"Official Deadline: 11:59 PM CDT\n"
                f"Estimated Effort: {effort} hrs\n"
                f"Priority: {prio}/5\n"
                f"Status: {status}\n\n"
                f"{desc_body}"
            )

            if dry_run:
                print(f"   [DRY RUN] {summary} (Effort: {effort}h, Due 11:59 PM)")
                created += 1
            else:
                res = gcal.create_event(
                    summary=summary,
                    start_time=start_dt,
                    end_time=end_dt,
                    description=description,
                    color_id="11",  # Red / Tomato
                )
                if res.get("status") == "created":
                    print(f"   ✅ Created: {summary} (Effort: {effort}h)")
                    created += 1
                else:
                    print(f"   ❌ Failed: {summary}: {res.get('message')}")

    print("\n" + "=" * 60)
    print(f"Sync complete! Created {created} assignments across {num_pairs} deadline days.")
    print("=" * 60)
    return {"status": "success", "created_count": created, "pairs": num_pairs}


def main():
    parser = argparse.ArgumentParser(description="Sync 45 days of academic assignments (2 courses per deadline day)")
    parser.add_argument("--days", type=int, default=45, help="Window length in days (default: 45)")
    parser.add_argument("--dry-run", action="store_true", help="Preview without creating events")
    parser.add_argument("--clean", action="store_true", default=True, help="Clean previous assignment events first (default: True)")
    args = parser.parse_args()

    sync_assignments(days=args.days, dry_run=args.dry_run, clean=args.clean)


if __name__ == "__main__":
    main()
