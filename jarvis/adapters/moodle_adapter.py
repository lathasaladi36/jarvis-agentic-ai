"""Read-only Moodle Web Services adapter for courses and assignments.

Configure ``MOODLE_BASE_URL`` and ``MOODLE_TOKEN`` after enabling Moodle REST
web services and adding the required functions to a service for the token user.
The adapter only calls read functions and never changes LMS data.
"""

import json
from datetime import datetime, timezone
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode, urlparse
from urllib.request import Request, urlopen

from config import config


class MoodleAdapter:
    """Minimal read-only adapter using Moodle's standard REST endpoint."""

    def __init__(self, settings=None, opener=None):
        self._config = settings or config
        self._opener = opener or urlopen
        self._user_id = None

    def status(self) -> dict:
        if not self._config.is_moodle_configured:
            return {
                "status": "not_configured",
                "message": "Set MOODLE_BASE_URL and MOODLE_TOKEN in the local .env file.",
            }
        parsed = urlparse(self._config.MOODLE_BASE_URL)
        if parsed.scheme != "https" and parsed.hostname not in {"localhost", "127.0.0.1", "::1"}:
            return {"status": "not_configured", "message": "Moodle URL must use HTTPS (HTTP is allowed for localhost testing)."}
        return {"status": "ready", "message": "Moodle read-only API access is configured."}

    def list_courses(self) -> dict:
        guard = self._check_availability()
        if guard:
            return guard
        try:
            if self._user_id is None:
                site_info = self._call("core_webservice_get_site_info", {})
                self._user_id = int(site_info["userid"])
            result = self._call("core_enrol_get_users_courses", {"userid": self._user_id, "returnusercount": 0})
            courses = [
                {
                    "id": str(course.get("id", "")),
                    "name": course.get("fullname") or course.get("shortname") or "Moodle course",
                    "section": course.get("shortname", ""),
                    "description": course.get("summary", ""),
                }
                for course in result if course.get("id") is not None
            ]
            return {"status": "success", "count": len(courses), "courses": courses}
        except Exception as exc:
            return {"status": "error", "message": f"Could not read Moodle courses ({type(exc).__name__})."}

    def list_assignments(self, course_id: str) -> dict:
        guard = self._check_availability()
        if guard:
            return guard
        try:
            result = self._call("mod_assign_get_assignments", {"courseids[0]": course_id})
            course_items = result.get("courses", [])
            raw_assignments = []
            for course in course_items:
                if str(course.get("id")) == str(course_id):
                    raw_assignments.extend(course.get("assignments", []))
            assignments = [self._normalize_assignment(item, course_id) for item in raw_assignments]
            return {"status": "success", "count": len(assignments), "assignments": assignments}
        except Exception as exc:
            return {"status": "error", "message": f"Could not read Moodle assignments ({type(exc).__name__})."}

    @staticmethod
    def _normalize_assignment(item: dict, course_id: str) -> dict:
        due = item.get("duedate")
        due_date = None
        if due:
            try:
                due_date = datetime.fromtimestamp(int(due), tz=timezone.utc).date().isoformat()
            except (TypeError, ValueError, OSError, OverflowError):
                due_date = None
        return {
            "id": str(item.get("id", "")),
            "title": item.get("name") or "Untitled assignment",
            "description": item.get("intro", ""),
            "due_date": due_date,
            "course_id": str(course_id),
            "state": item.get("status", ""),
            "link": item.get("introfiles", [{}])[0].get("fileurl") if item.get("introfiles") else None,
        }

    def _call(self, function: str, params: dict) -> dict | list:
        body = urlencode({
            "wstoken": self._config.MOODLE_TOKEN,
            "wsfunction": function,
            "moodlewsrestformat": "json",
            **params,
        }).encode("utf-8")
        endpoint = f"{self._config.MOODLE_BASE_URL.rstrip('/')}/webservice/rest/server.php"
        request = Request(endpoint, data=body, headers={"Content-Type": "application/x-www-form-urlencoded"}, method="POST")
        try:
            with self._opener(request, timeout=20) as response:
                result = json.loads(response.read().decode("utf-8"))
        except (HTTPError, URLError, TimeoutError, OSError) as exc:
            raise RuntimeError("Moodle request failed") from exc
        if isinstance(result, dict) and result.get("exception"):
            # Do not include the URL or token in user-visible error output.
            raise RuntimeError(str(result.get("errorcode", "Moodle API error")))
        return result

    def _check_availability(self):
        status = self.status()
        return None if status["status"] == "ready" else status


moodle = MoodleAdapter()
