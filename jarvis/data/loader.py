"""
JARVIS — Data Loader
=====================
Loads and validates all synthetic academic JSON data files.

Provides typed Python objects using the Pydantic schemas in schema.py.
All files are loaded from the DATA_DIR specified in config.py (.env).

Usage:
    from jarvis.data.loader import DataLoader

    loader = DataLoader()
    courses       = loader.load_courses()
    assignments   = loader.load_assignments()
    announcements = loader.load_announcements()
    profile       = loader.load_student_profile()

    # Convenience: load everything at once
    context = loader.load_all()
"""

import json
from pathlib import Path
from typing import Optional

from jarvis.data.schema import (
    Assignment,
    Announcement,
    Course,
    StudentProfile,
)
from config import config


# ------------------------------------------------------------------ #
#  Academic Context (everything in one object)
# ------------------------------------------------------------------ #

class AcademicContext:
    """Container for all loaded academic data passed to the agent."""

    def __init__(
        self,
        courses:       list[Course],
        assignments:   list[Assignment],
        announcements: list[Announcement],
        profile:       Optional[StudentProfile] = None,
        data_issues:   Optional[list[str]] = None,
    ):
        self.courses       = courses
        self.assignments   = assignments
        self.announcements = announcements
        self.profile       = profile
        self.data_issues   = list(data_issues or [])

    @property
    def pending_assignments(self) -> list[Assignment]:
        """Assignments not yet submitted, sorted by priority score."""
        return sorted(
            [a for a in self.assignments if a.submission_status != "submitted"],
            key=lambda a: a.priority_score,
            reverse=True,
        )

    @property
    def urgent_assignments(self) -> list[Assignment]:
        """Assignments due within 3 days."""
        return [a for a in self.assignments if a.is_urgent]

    @property
    def overdue_assignments(self) -> list[Assignment]:
        """Assignments past their deadline."""
        return [a for a in self.assignments if a.is_overdue]

    def summary(self) -> str:
        """Human-readable context summary for the agent prompt."""
        lines = [
            f"Student: {self.profile.name if self.profile else 'Unknown'}",
            f"Courses enrolled: {len(self.courses)}",
            f"Total assignments: {len(self.assignments)}",
            f"Pending: {len(self.pending_assignments)}",
            f"Urgent (≤3 days): {len(self.urgent_assignments)}",
            f"Overdue: {len(self.overdue_assignments)}",
            f"Announcements: {len(self.announcements)}",
            f"Incomplete records: {len(self.data_issues)}",
        ]
        return "\n".join(lines)


# ------------------------------------------------------------------ #
#  Data Loader
# ------------------------------------------------------------------ #

class DataLoader:
    """
    Loads and validates synthetic academic data from JSON files.

    Files are expected in DATA_DIR (configured via .env).
    All data is validated against Pydantic schemas on load.
    """

    def __init__(self, data_dir: Optional[str] = None):
        self._data_dir = Path(data_dir or config.DATA_DIR)

    # ── Public API ────────────────────────────────────────────────────

    def load_courses(self) -> list[Course]:
        """Load and validate all courses from courses.json."""
        raw = self._read_json("courses.json")
        return [Course(**item) for item in raw]

    def load_assignments(self, scenario: Optional[str] = None) -> list[Assignment]:
        """
        Load and validate assignments.

        Args:
            scenario: Optional scenario name to load instead of default.
                      Options: 'changed_deadlines' | 'missing_info' | 'duplicate_assignments'
        """
        if scenario:
            path = f"scenarios/{scenario}.json"
        else:
            path = "assignments.json"

        raw = self._read_json(path)
        assignments = []
        self._data_issues = []
        for index, item in enumerate(raw, start=1):
            try:
                assignments.append(Assignment(**item))
            except Exception as e:
                issue = f"Skipped invalid assignment record {index}: {e}"
                self._data_issues.append(issue)
                print(f"[DataLoader] ⚠️  {issue}")
        return assignments

    def load_announcements(self) -> list[Announcement]:
        """Load and validate all announcements from announcements.json."""
        raw = self._read_json("announcements.json")
        announcements = []
        for item in raw:
            try:
                announcements.append(Announcement(**item))
            except Exception as e:
                print(f"[DataLoader] ⚠️  Skipping invalid announcement: {e}")
        return announcements

    def load_student_profile(self) -> Optional[StudentProfile]:
        """Load the student profile from student_profile.json."""
        try:
            raw = self._read_json("student_profile.json")
            return StudentProfile(**raw)
        except FileNotFoundError:
            print("[DataLoader] ℹ️  No student_profile.json found — using default profile.")
            return StudentProfile(
                student_id="STU001",
                name="Demo Student",
                email="student@university.ac.uk",
                courses=["CS301", "CS302", "CS303", "CS304", "CS305"],
            )

    def load_all(self, scenario: Optional[str] = None) -> AcademicContext:
        """
        Load all academic data into a single AcademicContext.

        Args:
            scenario: Optional edge-case scenario to load for assignments.
        """
        print(f"[DataLoader] 📂 Loading data from: {self._data_dir}")
        context = AcademicContext(
            courses=self.load_courses(),
            assignments=self.load_assignments(scenario=scenario),
            announcements=self.load_announcements(),
            profile=self.load_student_profile(),
            data_issues=getattr(self, "_data_issues", []),
        )
        print(f"[DataLoader] ✅ Loaded: {len(context.courses)} courses, "
              f"{len(context.assignments)} assignments, "
              f"{len(context.announcements)} announcements")
        return context

    def list_scenarios(self) -> list[str]:
        """Return available scenario names."""
        scenarios_dir = self._data_dir / "scenarios"
        if not scenarios_dir.exists():
            return []
        return [f.stem for f in scenarios_dir.glob("*.json")]

    # ── Private Helpers ───────────────────────────────────────────────

    def _read_json(self, filename: str) -> list | dict:
        """Read a JSON file from the data directory."""
        path = self._data_dir / filename
        if not path.exists():
            raise FileNotFoundError(
                f"Data file not found: {path}\n"
                f"Run: python data/generate_synthetic_data.py"
            )
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)


# ------------------------------------------------------------------ #
#  Quick test when run directly
# ------------------------------------------------------------------ #

if __name__ == "__main__":
    loader = DataLoader()
    context = loader.load_all()
    print("\n" + context.summary())
    print(f"\nTop 3 urgent tasks:")
    for a in context.urgent_assignments[:3]:
        print(f"  [{a.priority_score:.1f}] {a.title} — due in {a.days_until_due} days")
