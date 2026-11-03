"""Send a daily Gmail and Google Classroom digest when enabled in .env."""

import argparse
import logging
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

from config import config
from jarvis.digest.scheduler import DailyDigestScheduler
from jarvis.digest.service import DailyDigestService


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--once", action="store_true", help="Run and send one digest now")
    mode.add_argument("--daemon", action="store_true", help="Stay running and send at the configured local time daily")
    parser.add_argument("--force", action="store_true", help="Force send even if a digest was already sent today")
    parser.add_argument("--revision", action="store_true", help="Force send an announcement/revision update email")
    parser.add_argument("--daily", action="store_true", help="Force send a standard daily digest email")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    if not config.DIGEST_ENABLED:
        print("Daily digest is disabled. Set DIGEST_ENABLED=true in .env after configuring Gmail and the recipient.")
        return 2
    if not config.GMAIL_SUMMARY_RECIPIENT:
        print("Set GMAIL_SUMMARY_RECIPIENT in .env before enabling the digest.")
        return 2
    if args.daemon and not config.DIGEST_TIME:
        print("Set DIGEST_TIME in .env (24-hour HH:MM) before starting the daily scheduler.")
        return 2

    service = DailyDigestService()
    if args.once:
        is_rev = True if args.revision else (False if args.daily else None)
        result = service.run_once(force=args.force, is_revision=is_rev)
        print(f"Digest result: {result}")
        return 0 if result.get("status") in {"sent", "skipped_duplicate"} else 1

    scheduler = DailyDigestScheduler(
        service=service,
        run_time=config.DIGEST_TIME,
        timezone_name=config.DIGEST_TIMEZONE,
    )
    try:
        scheduler.run_forever()
    except KeyboardInterrupt:
        print("Daily digest scheduler stopped.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
