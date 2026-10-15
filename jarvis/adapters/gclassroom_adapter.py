"""
JARVIS — Google Classroom Adapter
===================================
Base code for reading courses and assignments from Google Classroom.

Current state: BASE CODE READY — no credentials mapped.
Activate by adding to .env:
    GCLASSROOM_CLIENT_ID=your_client_id
    GCLASSROOM_CLIENT_SECRET=your_client_secret

Capabilities (once activated):
    - list_courses()         → Retrieve all enrolled courses
    - list_assignments()     → Retrieve coursework for a given course
    - get_assignment()       → Get details of a specific assignment
    - list_announcements()   → Retrieve course announcements

OAuth Scope required:
    https://www.googleapis.com/auth/classroom.courses.readonly
    https://www.googleapis.com/auth/classroom.coursework.me.readonly
"""

import json
from datetime import date
from typing import Optional

from config import config
from jarvis.auth.session_manager import session_manager


class GoogleClassroomAdapter:
    """
    Google Classroom adapter for JARVIS.

    Reads course data, assignments, and announcements.
    All data is read-only — JARVIS never writes to Classroom.
    """

    CLASSROOM_API_BASE = "https://classroom.googleapis.com/v1"

    # ── Status ────────────────────────────────────────────────────────

    def is_available(self) -> bool:
        has_google_oauth_client = config.is_classroom_configured or config.is_gmail_configured
        return has_google_oauth_client and session_manager.get_token() is not None

    def status(self) -> dict:
        if not (config.is_classroom_configured or config.is_gmail_configured):
            return {
                "status":  "not_configured",
                "message": "Configure Google OAuth client credentials in .env to activate Classroom.",
            }
        if session_manager.get_token() is None:
            return {
                "status":  "session_expired",
                "message": "OAuth session expired. Re-authenticate to access Google Classroom.",
            }
        return {"status": "ready", "message": "Google Classroom adapter is active."}

    # ── Courses ───────────────────────────────────────────────────────

    def list_courses(self) -> dict:
        """
        Retrieve all courses the student is enrolled in.

        Returns:
            dict with 'status' and 'courses' list containing:
                id, name, section, description, room, courseState
        """
        guard = self._check_availability()
        if guard:
            return guard

        try:
            result  = self._api_get("courses?courseStates=ACTIVE&studentId=me")
            courses = result.get("courses", [])
            return {
                "status":  "success",
                "count":   len(courses),
                "courses": [
                    {
                        "id":          c.get("id"),
                        "name":        c.get("name"),
                        "section":     c.get("section"),
                        "description": c.get("description", ""),
                        "room":        c.get("room", ""),
                    }
                    for c in courses
                ],
            }
        except Exception as e:
            return {"status": "error", "message": str(e)}

    # ── Assignments (Coursework) ──────────────────────────────────────

    def list_assignments(self, course_id: str) -> dict:
        """
        Retrieve all coursework assignments for a given course.

        Args:
            course_id: The Google Classroom course ID.

        Returns:
            dict with 'status' and 'assignments' list.
        """
        guard = self._check_availability()
        if guard:
            return guard

        try:
            result      = self._api_get(f"courses/{course_id}/courseWork?orderBy=dueDate")
            coursework  = result.get("courseWork", [])
            assignments = []
            for cw in coursework:
                due = self._parse_due_date(cw.get("dueDate"))
                assignments.append({
                    "id":          cw.get("id"),
                    "title":       cw.get("title"),
                    "description": cw.get("description", ""),
                    "due_date":    due,
                    "max_points":  cw.get("maxPoints"),
                    "work_type":   cw.get("workType"),
                    "state":       cw.get("state"),
                    "link":        cw.get("alternateLink"),
                })
            return {"status": "success", "count": len(assignments), "assignments": assignments}
        except Exception as e:
            return {"status": "error", "message": str(e)}

    def get_assignment(self, course_id: str, coursework_id: str) -> dict:
        """
        Get details of a specific assignment.

        Args:
            course_id:      Google Classroom course ID.
            coursework_id:  Google Classroom coursework ID.

        Returns:
            dict with assignment details.
        """
        guard = self._check_availability()
        if guard:
            return guard

        try:
            cw  = self._api_get(f"courses/{course_id}/courseWork/{coursework_id}")
            due = self._parse_due_date(cw.get("dueDate"))
            return {
                "status":      "success",
                "id":          cw.get("id"),
                "title":       cw.get("title"),
                "description": cw.get("description", ""),
                "due_date":    due,
                "max_points":  cw.get("maxPoints"),
                "work_type":   cw.get("workType"),
                "link":        cw.get("alternateLink"),
            }
        except Exception as e:
            return {"status": "error", "message": str(e)}

    # ── Announcements ─────────────────────────────────────────────────

    def list_announcements(self, course_id: str) -> dict:
        """
        Retrieve announcements for a given course.

        Args:
            course_id: The Google Classroom course ID.

        Returns:
            dict with 'status' and 'announcements' list.
        """
        guard = self._check_availability()
        if guard:
            return guard

        try:
            result        = self._api_get(f"courses/{course_id}/announcements?orderBy=updateTime+desc")
            announcements = result.get("announcements", [])
            return {
                "status": "success",
                "count":  len(announcements),
                "announcements": [
                    {
                        "id":           a.get("id"),
                        "text":         a.get("text", ""),
                        "creation_time": a.get("creationTime"),
                        "update_time":  a.get("updateTime"),
                        "link":         a.get("alternateLink"),
                    }
                    for a in announcements
                ],
            }
        except Exception as e:
            return {"status": "error", "message": str(e)}

    # ── Private Helpers ───────────────────────────────────────────────

    def _check_availability(self) -> Optional[dict]:
        s = self.status()
        return None if s["status"] == "ready" else s

    def _parse_due_date(self, due: Optional[dict]) -> Optional[str]:
        """Parse Google Classroom's dueDate object {year, month, day} to ISO string."""
        if not due:
            return None
        try:
            return date(due["year"], due["month"], due["day"]).isoformat()
        except (KeyError, ValueError):
            return None

    def _get_headers(self) -> dict:
        token = session_manager.get_token()
        return {"Authorization": f"Bearer {token}", "Content-Type": "application/json"}

    def _api_get(self, endpoint: str) -> dict:
        import urllib.request
        url     = f"{self.CLASSROOM_API_BASE}/{endpoint}"
        headers = self._get_headers()
        req     = urllib.request.Request(url, headers=headers, method="GET")
        with urllib.request.urlopen(req, timeout=20) as resp:
            return json.loads(resp.read().decode("utf-8"))


# ── Module-level singleton ────────────────────────────────────────────
classroom = GoogleClassroomAdapter()

if __name__ == "__main__":
    print(classroom.status())
