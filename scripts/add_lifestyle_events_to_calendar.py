"""Add realistic weekday commitments and weekend hobby events across a 45-day window to Google Calendar."""

import argparse
import logging
import os
import sys
from datetime import date, datetime, time, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

from config import config
from jarvis.adapters.gcal_adapter import gcal

logger = logging.getLogger("jarvis.lifestyle_sync")

# Predefined realistic weekday events (random times before 9:00 PM)
WEEKDAY_TEMPLATES = [
    {
        "title": "👥 Study Group: Algorithms & Graphs",
        "start_time": time(14, 0),
        "end_time": time(15, 30),
        "location": "Library Room 302",
        "description": "Weekly peer review of dynamic programming and graph algorithms.",
        "color_id": "2",  # Sage
    },
    {
        "title": "🏋️ Gym & Strength Workout",
        "start_time": time(17, 0),
        "end_time": time(18, 15),
        "location": "Campus Rec & Fitness Center",
        "description": "Upper body push routine + 15 min core cooldown.",
        "color_id": "9",  # Blueberry
    },
    {
        "title": "☕ Mentor Coffee Chat",
        "start_time": time(10, 30),
        "end_time": time(11, 15),
        "location": "Student Union Cafe",
        "description": "Catchup with senior engineering mentor on internship roadmap.",
        "color_id": "5",  # Banana
    },
    {
        "title": "💼 Tech Career Fair & Resume Review",
        "start_time": time(13, 0),
        "end_time": time(15, 0),
        "location": "Engineering Hall Atrium",
        "description": "Meeting engineering recruiters and reviewing portfolio projects.",
        "color_id": "7",  # Peacock
    },
    {
        "title": "💻 Hackathon Team Standup",
        "start_time": time(16, 0),
        "end_time": time(16, 45),
        "location": "Discord / Voice Channel",
        "description": "Sprint check-in: API endpoints, UI mockups, and milestone deliverables.",
        "color_id": "10",  # Basil
    },
    {
        "title": "🩺 University Health Clinic Checkup",
        "start_time": time(11, 0),
        "end_time": time(12, 0),
        "location": "Campus Health & Wellness Center",
        "description": "Routine annual physical and wellness checkup.",
        "color_id": "4",  # Flamingo
    },
    {
        "title": "🛒 Weekly Grocery Run",
        "start_time": time(18, 0),
        "end_time": time(19, 15),
        "location": "Trader Joe's",
        "description": "Stock up on fresh produce, high-protein snacks, and pantry staples.",
        "color_id": "8",  # Graphite
    },
    {
        "title": "🏢 Office Hours: Distributed Systems",
        "start_time": time(15, 0),
        "end_time": time(16, 0),
        "location": "Prof. Miller's Office (Room 412)",
        "description": "Clarifying consensus algorithms (Raft) and assignment test cases.",
        "color_id": "6",  # Tangerine
    },
    {
        "title": "🏃 Evening 5K Run & Stretch",
        "start_time": time(17, 30),
        "end_time": time(18, 30),
        "location": "Campus Outdoor Track",
        "description": "Tempo run around outer trail loop followed by mobility stretching.",
        "color_id": "9",  # Blueberry
    },
    {
        "title": "💡 AI Research Seminar: LLM Agents",
        "start_time": time(15, 30),
        "end_time": time(17, 0),
        "location": "Computer Science Auditorium 101",
        "description": "Guest lecture on autonomous tool-calling systems and reflection mechanisms.",
        "color_id": "10",  # Basil
    },
    {
        "title": "🍕 Department Graduate Mixer & Pizza",
        "start_time": time(17, 30),
        "end_time": time(19, 0),
        "location": "CS Dept Main Courtyard",
        "description": "Casual networking, faculty meet-and-greet, and pizza.",
        "color_id": "6",  # Tangerine
    },
    {
        "title": "🧘 Mindfulness & Guided Meditation",
        "start_time": time(12, 15),
        "end_time": time(13, 0),
        "location": "Wellness Center Studio",
        "description": "Mid-day stress reset and breathwork session.",
        "color_id": "2",  # Sage
    },
]

# Predefined realistic weekend hobby and social events (ending well before 9:00 PM)
SATURDAY_TEMPLATES = [
    {
        "title": "🌲 Morning Trail Hike & Nature Photography",
        "start_time": time(9, 30),
        "end_time": time(12, 30),
        "location": "Arbor Hills Nature Preserve",
        "description": "Scenic 6-mile loop trail, wildlife photography, and fresh air.",
        "color_id": "10",  # Basil
    },
    {
        "title": "🎸 Guitar Jam Session & Music Practice",
        "start_time": time(15, 0),
        "end_time": time(16, 30),
        "location": "Home Studio / Music Lounge",
        "description": "Acoustic fingerstyle practice and songwriting experimentation.",
        "color_id": "6",  # Tangerine
    },
    {
        "title": "🎮 Multiplayer Gaming Night w/ Friends",
        "start_time": time(19, 0),
        "end_time": time(21, 0),
        "location": "Discord / Steam",
        "description": "Co-op gaming session with college friends.",
        "color_id": "9",  # Blueberry
    },
    {
        "title": "🧗 Indoor Rock Climbing Session",
        "start_time": time(11, 0),
        "end_time": time(13, 0),
        "location": "Summit Bouldering Gym",
        "description": "Bouldering session tackling V4-V5 problem routes.",
        "color_id": "9",  # Blueberry
    },
    {
        "title": "🍿 Movie & Dinner Night",
        "start_time": time(18, 30),
        "end_time": time(21, 0),
        "location": "Downtown Cinema & Bistro",
        "description": "Weekend film screening and dinner w/ friends.",
        "color_id": "7",  # Peacock
    },
]

SUNDAY_TEMPLATES = [
    {
        "title": "🎾 Tennis / Badminton Match",
        "start_time": time(10, 0),
        "end_time": time(11, 30),
        "location": "Campus Outdoor Courts",
        "description": "Friendly singles match and cardio rally.",
        "color_id": "2",  # Sage
    },
    {
        "title": "🍳 Sunday Brunch & Weekly Meal Prep",
        "start_time": time(11, 30),
        "end_time": time(13, 30),
        "location": "Apartment Kitchen",
        "description": "Cooking batches for the upcoming academic week.",
        "color_id": "6",  # Tangerine
    },
    {
        "title": "🎨 Digital Art & Creative Workshop",
        "start_time": time(14, 30),
        "end_time": time(16, 30),
        "location": "Fine Arts Center Studio B",
        "description": "Digital concept sketching and color theory exploration.",
        "color_id": "4",  # Flamingo
    },
    {
        "title": "📚 Book Club & Quiet Reading",
        "start_time": time(17, 30),
        "end_time": time(19, 0),
        "location": "Local Coffee Roastery & Bookstore",
        "description": "Reading chapter assignments for monthly book club discussion.",
        "color_id": "5",  # Banana
    },
]


def clean_existing_lifestyle_events(days: int = 50, dry_run: bool = False) -> int:
    """Remove existing lifestyle/hobby events from the calendar."""
    print("🧹 Scanning calendar for existing lifestyle & hobby events...")
    res = gcal.list_events(days_ahead=days)
    if res.get("status") != "success":
        print(f"Could not list events: {res.get('message')}")
        return 0

    known_titles = {
        tpl["title"] for tpl in WEEKDAY_TEMPLATES + SATURDAY_TEMPLATES + SUNDAY_TEMPLATES
    }

    deleted = 0
    for ev in res.get("events", []):
        title = ev.get("title", "")
        ev_id = ev.get("id")
        if (title in known_titles or any(title.startswith(pfx) for pfx in ["👥", "🏋️", "☕", "💼", "💻", "🩺", "🛒", "🏢", "🏃", "💡", "🍕", "🧘", "🌲", "🎸", "🎮", "🧗", "🍿", "🎾", "🍳", "🎨", "📚"])) and not title.startswith("📝") and ev_id:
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
    print(f"Clean complete: removed {deleted} lifestyle/hobby events.\n")
    return deleted


def sync_lifestyle_events(days: int = 45, dry_run: bool = False, clean: bool = True) -> dict:
    if not dry_run and not gcal.is_available():
        print("Google Calendar adapter is not available. Please check OAuth session in token.json.")
        return {"status": "error", "message": "Calendar not connected"}

    if clean and not dry_run:
        clean_existing_lifestyle_events(days=days + 5, dry_run=dry_run)

    tz = ZoneInfo(config.DIGEST_TIMEZONE)
    today = date.today()

    print(f"🗓️ Generating Weekday (~every 2 days) & Weekend Hobby Events across {days} days...")
    print(f"   Window: {today.isoformat()} to {(today + timedelta(days=days)).isoformat()}\n")

    events_to_create = []

    weekday_idx = 0
    saturday_idx = 0
    sunday_idx = 0

    # Start from tomorrow (offset 1) so today's schedule remains untouched
    for offset in range(1, days + 1):
        target_date = today + timedelta(days=offset)
        weekday = target_date.weekday()  # 0=Monday, 4=Friday, 5=Saturday, 6=Sunday

        # Weekdays: roughly once every 2 days (alternate weekdays: Monday, Wednesday, Friday, Tuesday, Thursday, ...)
        if weekday < 5:
            # Alternate days: offset % 2 == 1 or 0
            if offset % 2 == 1:
                tpl = WEEKDAY_TEMPLATES[weekday_idx % len(WEEKDAY_TEMPLATES)]
                weekday_idx += 1
                events_to_create.append((target_date, tpl, "Weekday Commitment"))

        # Saturdays: 1-2 hobby/social events
        elif weekday == 5:
            # Morning/Afternoon activity
            tpl_sat = SATURDAY_TEMPLATES[saturday_idx % len(SATURDAY_TEMPLATES)]
            saturday_idx += 1
            events_to_create.append((target_date, tpl_sat, "Weekend Hobby (Saturday)"))

        # Sundays: 1-2 hobby/social events
        elif weekday == 6:
            tpl_sun = SUNDAY_TEMPLATES[sunday_idx % len(SUNDAY_TEMPLATES)]
            sunday_idx += 1
            events_to_create.append((target_date, tpl_sun, "Weekend Hobby (Sunday)"))

    print(f"Total events planned: {len(events_to_create)}")
    created = 0

    for target_date, tpl, category in events_to_create:
        title = tpl["title"]
        start_time = tpl["start_time"]
        end_time = tpl["end_time"]
        location = tpl.get("location", "")
        desc = tpl.get("description", "")
        color_id = tpl.get("color_id", "1")

        start_dt = datetime.combine(target_date, start_time, tzinfo=tz)
        end_dt = datetime.combine(target_date, end_time, tzinfo=tz)

        full_desc = f"Category: {category}\nLocation: {location}\n\n{desc}"

        if dry_run:
            print(f"  [DRY RUN] {target_date.isoformat()} | {start_time.strftime('%I:%M %p')} - {end_time.strftime('%I:%M %p')} | {title} ({location})")
            created += 1
        else:
            res = gcal.create_event(
                summary=title,
                start_time=start_dt,
                end_time=end_dt,
                description=full_desc,
                location=location,
                color_id=color_id,
            )
            if res.get("status") == "created":
                print(f"  ✅ Added: {target_date.isoformat()} | {start_time.strftime('%I:%M %p')} - {end_time.strftime('%I:%M %p')} | {title}")
                created += 1
            else:
                print(f"  ❌ Failed: {title} on {target_date.isoformat()}: {res.get('message')}")

    print("\n" + "=" * 65)
    print(f"Lifestyle & hobby sync complete! Created {created} events.")
    print("=" * 65)
    return {"status": "success", "created_count": created}


def main():
    parser = argparse.ArgumentParser(description="Add weekday commitments and weekend hobby events to Google Calendar")
    parser.add_argument("--days", type=int, default=45, help="Window length in days (default: 45)")
    parser.add_argument("--dry-run", action="store_true", help="Preview without creating events")
    parser.add_argument("--clean", action="store_true", default=True, help="Clean previous events first")
    args = parser.parse_args()

    sync_lifestyle_events(days=args.days, dry_run=args.dry_run, clean=args.clean)


if __name__ == "__main__":
    main()
