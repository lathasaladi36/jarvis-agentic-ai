"""
JARVIS — Google Calendar Adapter
==================================
Base code for reading and writing Google Calendar events.

Current state: BASE CODE READY — no credentials mapped.
Activate by adding to .env:
    GMAIL_CLIENT_ID=your_client_id       (shared with Gmail OAuth)
    GMAIL_CLIENT_SECRET=your_client_secret

Capabilities (once activated):
    - list_events()       → Fetch upcoming calendar events
    - get_today_events()  → Get today's schedule
    - create_event()      → Add a study block to the calendar
    - check_free_slots()  → Find free time slots for studying

OAuth Scope required:
    https://www.googleapis.com/auth/calendar.readonly
    https://www.googleapis.com/auth/calendar.events  (for creating study blocks)
"""

import json
from datetime import date, datetime, timedelta
from typing import Optional

from config import config
from jarvis.auth.session_manager import session_manager


def _get_ssl_context():
    try:
        import certifi
        import ssl
        return ssl.create_default_context(cafile=certifi.where())
    except Exception:
        import ssl
        return ssl.create_default_context()


class GoogleCalendarAdapter:
    """
    Google Calendar adapter for JARVIS.

    Reads the student's schedule and optionally adds study blocks.
    """

    CALENDAR_API_BASE = "https://www.googleapis.com/calendar/v3"
    PRIMARY_CALENDAR  = "primary"

    # ── Status ────────────────────────────────────────────────────────

    def is_available(self) -> bool:
        return config.is_gmail_configured and (session_manager.is_valid() or session_manager.has_refresh_token())

    def status(self) -> dict:
        if not config.is_gmail_configured:
            return {
                "status":  "not_configured",
                "message": "Add GMAIL_CLIENT_ID and GMAIL_CLIENT_SECRET to .env to activate Google Calendar.",
            }
        if not session_manager.is_valid() and not session_manager.has_refresh_token():
            return {
                "status":  "session_expired",
                "message": "OAuth session expired. Re-authenticate to access Google Calendar.",
            }
        return {"status": "ready", "message": "Google Calendar adapter is active."}

    # ── List Events ───────────────────────────────────────────────────

    def list_events(
        self,
        days_ahead: int = 7,
        calendar_id: str = PRIMARY_CALENDAR,
    ) -> dict:
        """
        Fetch upcoming calendar events for the next N days.

        Args:
            days_ahead:   How many days ahead to look (default 7).
            calendar_id:  Calendar to query (default: primary).

        Returns:
            dict with 'status' and 'events' list.
        """
        guard = self._check_availability()
        if guard:
            return guard

        try:
            time_min = datetime.utcnow().isoformat() + "Z"
            time_max = (datetime.utcnow() + timedelta(days=days_ahead)).isoformat() + "Z"
            endpoint = (
                f"calendars/{calendar_id}/events"
                f"?timeMin={time_min}&timeMax={time_max}"
                f"&singleEvents=true&orderBy=startTime&maxResults=50"
            )
            result = self._api_get(endpoint)
            items  = result.get("items", [])
            return {
                "status": "success",
                "count":  len(items),
                "events": [self._format_event(e) for e in items],
            }
        except Exception as e:
            return {"status": "error", "message": str(e)}

    def get_today_events(self) -> dict:
        """Fetch all events scheduled for today in the user's configured timezone."""
        guard = self._check_availability()
        if guard:
            return guard

        try:
            from zoneinfo import ZoneInfo
            import urllib.parse
            local_tz = ZoneInfo(config.DIGEST_TIMEZONE)
            today = date.today()
            today_start_dt = datetime(today.year, today.month, today.day, 0, 0, 0, tzinfo=local_tz)
            today_end_dt = datetime(today.year, today.month, today.day, 23, 59, 59, tzinfo=local_tz)

            time_min = urllib.parse.quote(today_start_dt.isoformat())
            time_max = urllib.parse.quote(today_end_dt.isoformat())
            endpoint = (
                f"calendars/{self.PRIMARY_CALENDAR}/events"
                f"?timeMin={time_min}&timeMax={time_max}"
                f"&singleEvents=true&orderBy=startTime"
            )
            result = self._api_get(endpoint)
            items = result.get("items", [])
            return {
                "status": "success",
                "date": today.isoformat(),
                "count": len(items),
                "events": [self._format_event(e) for e in items],
            }
        except Exception as e:
            return {"status": "error", "message": str(e)}

    # ── Create Study Event ────────────────────────────────────────────

    def create_event(
        self,
        summary: str,
        start_time: datetime,
        end_time: datetime,
        description: str = "",
        location: str = "",
        color_id: Optional[str] = None,
        calendar_id: str = PRIMARY_CALENDAR,
    ) -> dict:
        """Create a generic event on Google Calendar."""
        guard = self._check_availability()
        if guard:
            return guard

        try:
            payload = {
                "summary": summary,
                "description": description,
                "start": {"dateTime": start_time.isoformat()},
                "end": {"dateTime": end_time.isoformat()},
            }
            if location:
                payload["location"] = location
            if color_id:
                payload["colorId"] = str(color_id)
            result = self._api_post(f"calendars/{calendar_id}/events", payload)
            return {
                "status": "created",
                "event_id": result.get("id"),
                "summary": summary,
                "start": start_time.isoformat(),
                "end": end_time.isoformat(),
            }
        except Exception as e:
            return {"status": "error", "message": str(e)}

    def create_study_block(
        self,
        title:       str,
        start_time:  datetime,
        duration_hours: float,
        description: str = "",
        calendar_id: str = PRIMARY_CALENDAR,
    ) -> dict:
        """
        Create a study block event on the student's calendar.

        Args:
            title:           Event title, e.g. "Study: Design a DFA [CS301]"
            start_time:      When the study block starts.
            duration_hours:  Length of the study block in hours.
            description:     Optional event description.
            calendar_id:     Calendar to add the event to.

        Returns:
            dict with 'status' and 'event_id'.
        """
        guard = self._check_availability()
        if guard:
            return guard

        try:
            end_time = start_time + timedelta(hours=duration_hours)
            payload  = {
                "summary":     f"📚 {title}",
                "description": description,
                "start":       {"dateTime": start_time.isoformat(), "timeZone": "UTC"},
                "end":         {"dateTime": end_time.isoformat(),   "timeZone": "UTC"},
                "colorId":     "9",   # Blueberry — study blocks are visually distinct
            }
            result = self._api_post(f"calendars/{calendar_id}/events", payload)
            return {
                "status":   "created",
                "event_id": result.get("id"),
                "title":    title,
                "start":    start_time.isoformat(),
                "end":      end_time.isoformat(),
            }
        except Exception as e:
            return {"status": "error", "message": str(e)}

    def get_conflicts(
        self,
        start_time: datetime,
        end_time: datetime,
        calendar_id: str = PRIMARY_CALENDAR,
    ) -> list:
        """
        Check for any existing calendar events that overlap with [start_time, end_time].
        Returns a list of conflicting formatted event dicts.
        """
        guard = self._check_availability()
        if guard:
            return []

        try:
            import urllib.parse
            t_min = urllib.parse.quote(start_time.isoformat())
            t_max = urllib.parse.quote(end_time.isoformat())
            endpoint = (
                f"calendars/{calendar_id}/events"
                f"?timeMin={t_min}&timeMax={t_max}"
                f"&singleEvents=true&orderBy=startTime"
            )
            result = self._api_get(endpoint)
            items = result.get("items", [])
            conflicts = []
            for item in items:
                if item.get("status") == "cancelled":
                    continue
                st_raw = item.get("start", {}).get("dateTime")
                en_raw = item.get("end", {}).get("dateTime")
                if st_raw and en_raw:
                    ev_st = datetime.fromisoformat(st_raw)
                    ev_en = datetime.fromisoformat(en_raw)
                    # Two intervals [ev_st, ev_en] and [start_time, end_time] overlap if:
                    if ev_st < end_time and ev_en > start_time:
                        conflicts.append(self._format_event(item))
                elif item.get("start", {}).get("date"):
                    # All-day event on same date
                    conflicts.append(self._format_event(item))
            return conflicts
        except Exception:
            return []

    # ── Free Slot Detection ───────────────────────────────────────────

    def check_free_slots(
        self,
        target_date:   date,
        duration_hours: float = 2.0,
        work_start:    int = 9,
        work_end:      int = 20,
    ) -> dict:
        """
        Find free time slots on a given date for studying.

        Args:
            target_date:    The date to check.
            duration_hours: Minimum slot duration needed (hours).
            work_start:     Earliest hour to consider (24h, default 9).
            work_end:       Latest hour to consider (24h, default 20).

        Returns:
            dict with 'status' and 'free_slots' list.
        """
        guard = self._check_availability()
        if guard:
            return guard

        try:
            day_start = datetime.combine(target_date, datetime.min.time()).isoformat() + "Z"
            day_end   = datetime.combine(target_date, datetime.max.time()).isoformat() + "Z"
            endpoint  = (
                f"calendars/{self.PRIMARY_CALENDAR}/events"
                f"?timeMin={day_start}&timeMax={day_end}&singleEvents=true&orderBy=startTime"
            )
            result = self._api_get(endpoint)
            busy   = [(e.get("start", {}).get("dateTime"),
                       e.get("end",   {}).get("dateTime"))
                      for e in result.get("items", [])]

            # Simple free-slot calculation
            free_slots = []
            current = datetime.combine(target_date, datetime.min.replace(hour=work_start).time())
            work_end_dt = datetime.combine(target_date, datetime.min.replace(hour=work_end).time())

            for busy_start, busy_end in busy:
                if busy_start:
                    busy_start_dt = datetime.fromisoformat(busy_start.replace("Z", "+00:00")).replace(tzinfo=None)
                    if (busy_start_dt - current).total_seconds() >= duration_hours * 3600:
                        free_slots.append({
                            "start": current.isoformat(),
                            "end":   busy_start_dt.isoformat(),
                            "hours": round((busy_start_dt - current).total_seconds() / 3600, 1),
                        })
                    if busy_end:
                        current = datetime.fromisoformat(busy_end.replace("Z", "+00:00")).replace(tzinfo=None)

            if (work_end_dt - current).total_seconds() >= duration_hours * 3600:
                free_slots.append({
                    "start": current.isoformat(),
                    "end":   work_end_dt.isoformat(),
                    "hours": round((work_end_dt - current).total_seconds() / 3600, 1),
                })

            return {
                "status":     "success",
                "date":       target_date.isoformat(),
                "free_slots": free_slots,
                "count":      len(free_slots),
            }
        except Exception as e:
            return {"status": "error", "message": str(e)}

    # ── Private Helpers ───────────────────────────────────────────────

    def _check_availability(self) -> Optional[dict]:
        s = self.status()
        return None if s["status"] == "ready" else s

    def _format_event(self, event: dict) -> dict:
        """Simplify a raw Calendar API event object."""
        return {
            "id":          event.get("id"),
            "title":       event.get("summary", "No title"),
            "start":       event.get("start", {}).get("dateTime") or event.get("start", {}).get("date"),
            "end":         event.get("end",   {}).get("dateTime") or event.get("end",   {}).get("date"),
            "location":    event.get("location", ""),
            "description": event.get("description", ""),
            "all_day":     "dateTime" not in event.get("start", {}),
        }

    def _get_headers(self) -> dict:
        token = session_manager.get_token()
        return {"Authorization": f"Bearer {token}", "Content-Type": "application/json"}

    def delete_event(self, event_id: str, calendar_id: str = PRIMARY_CALENDAR) -> dict:
        """Delete an event from Google Calendar by its event ID."""
        guard = self._check_availability()
        if guard:
            return guard
        try:
            self._api_delete(f"calendars/{calendar_id}/events/{event_id}")
            return {"status": "deleted", "event_id": event_id}
        except Exception as e:
            return {"status": "error", "message": str(e)}

    def patch_event(self, event_id: str, payload: dict, calendar_id: str = PRIMARY_CALENDAR) -> dict:
        """Update fields of an existing event on Google Calendar."""
        guard = self._check_availability()
        if guard:
            return guard
        try:
            res = self._api_patch(f"calendars/{calendar_id}/events/{event_id}", payload)
            return {"status": "updated", "event_id": event_id, "event": res}
        except Exception as e:
            return {"status": "error", "message": str(e)}

    def _api_patch(self, endpoint: str, payload: dict) -> dict:
        import urllib.request
        url = f"{self.CALENDAR_API_BASE}/{endpoint}"
        data = json.dumps(payload).encode("utf-8")
        headers = self._get_headers()
        req = urllib.request.Request(url, data=data, headers=headers, method="PATCH")
        with urllib.request.urlopen(req, context=_get_ssl_context()) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def _api_delete(self, endpoint: str) -> None:
        import urllib.request
        url     = f"{self.CALENDAR_API_BASE}/{endpoint}"
        headers = self._get_headers()
        req     = urllib.request.Request(url, headers=headers, method="DELETE")
        with urllib.request.urlopen(req, context=_get_ssl_context()) as resp:
            pass

    def _api_get(self, endpoint: str) -> dict:
        import urllib.request
        url     = f"{self.CALENDAR_API_BASE}/{endpoint}"
        headers = self._get_headers()
        req     = urllib.request.Request(url, headers=headers, method="GET")
        with urllib.request.urlopen(req, context=_get_ssl_context()) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def _api_post(self, endpoint: str, payload: dict) -> dict:
        import urllib.request
        url     = f"{self.CALENDAR_API_BASE}/{endpoint}"
        data    = json.dumps(payload).encode("utf-8")
        headers = self._get_headers()
        req     = urllib.request.Request(url, data=data, headers=headers, method="POST")
        with urllib.request.urlopen(req, context=_get_ssl_context()) as resp:
            return json.loads(resp.read().decode("utf-8"))


# ── Module-level singleton ────────────────────────────────────────────
gcal = GoogleCalendarAdapter()

if __name__ == "__main__":
    print(gcal.status())
