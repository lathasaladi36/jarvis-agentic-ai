"""Configurable local daily scheduler for the JARVIS digest."""

import logging
import time
from datetime import datetime, timedelta
from typing import Callable, Optional
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError


logger = logging.getLogger("jarvis.digest.scheduler")


class DailyDigestScheduler:
    def __init__(
        self,
        service,
        run_time: str,
        timezone_name: str,
        poll_seconds: int = 30,
        retry_minutes: int = 15,
        now_fn: Callable[[], datetime] = datetime.now,
        sleep_fn: Callable[[float], None] = time.sleep,
    ):
        try:
            hour_text, minute_text = run_time.split(":", 1)
            hour, minute = int(hour_text), int(minute_text)
            if not (0 <= hour <= 23 and 0 <= minute <= 59):
                raise ValueError
            self.run_hour, self.run_minute = hour, minute
        except (AttributeError, ValueError):
            raise ValueError("DIGEST_TIME must use 24-hour HH:MM format, for example 08:30.")
        try:
            self.timezone = ZoneInfo(timezone_name)
        except ZoneInfoNotFoundError as exc:
            raise ValueError(f"Unknown IANA timezone: {timezone_name}") from exc
        self.service = service
        self.poll_seconds = max(1, poll_seconds)
        self.retry_interval = timedelta(minutes=max(1, retry_minutes))
        self.now_fn = now_fn
        self.sleep_fn = sleep_fn

    def run_forever(self, max_checks: Optional[int] = None) -> None:
        """Run once at/after the configured local time, retrying failures."""
        logger.info("Daily digest scheduler active at %02d:%02d %s", self.run_hour, self.run_minute, self.timezone.key)
        checks = 0
        attempted_date = None
        last_attempt = None
        while max_checks is None or checks < max_checks:
            now = self.now_fn().astimezone(self.timezone)
            checks += 1
            today = now.date().isoformat()
            due = (now.hour, now.minute) >= (self.run_hour, self.run_minute)
            if due and not self.service.state.sent_on(today):
                retry_ready = attempted_date != today or last_attempt is None or now - last_attempt >= self.retry_interval
                if retry_ready:
                    try:
                        result = self.service.run_once(now=now)
                    except Exception as exc:
                        logger.exception("Daily digest run failed unexpectedly (%s)", type(exc).__name__)
                        result = {"status": "error"}
                    logger.info("Daily digest attempt finished with status %s", result.get("status", "unknown"))
                    attempted_date = today
                    last_attempt = now
                    if result.get("status") in {"sent", "skipped_duplicate"}:
                        attempted_date = today
                        last_attempt = now
            if max_checks is None or checks < max_checks:
                self.sleep_fn(self.poll_seconds)
