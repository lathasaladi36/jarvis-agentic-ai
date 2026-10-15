import base64
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch

from jarvis.adapters.gmail_adapter import GmailAdapter
from jarvis.digest.service import DailyDigestService, DigestStateStore, DigestSummarizer
from jarvis.digest.scheduler import DailyDigestScheduler
from jarvis.llm.client import MockLLMProvider


class FakeGmail:
    def __init__(self, messages=None):
        self.messages = messages or []
        self.sent = []
        self.existing_digest = False
        self.window = None

    def list_inbox_messages(self, since, until, max_results):
        self.window = (since, until, max_results)
        return {"status": "success", "messages": self.messages}

    def has_sent_digest(self, subject, sent_on):
        return self.existing_digest

    def send_summary(self, subject, body_text):
        self.sent.append((subject, body_text))
        return {"status": "sent", "message_id": "mail-123"}


class FakeClassroom:
    def list_courses(self):
        return {"status": "success", "courses": [{"id": "course-1", "name": "Computer Science"}]}

    def list_assignments(self, course_id):
        return {"status": "success", "assignments": [{"title": "Graph Theory", "due_date": "2026-10-20"}]}


class TestGmailInboxParsing(unittest.TestCase):
    def test_reads_only_messages_inside_exact_window_and_decodes_plain_body(self):
        now = datetime(2026, 10, 14, 12, tzinfo=timezone.utc)
        start = now - timedelta(hours=24)
        body = base64.urlsafe_b64encode(b"Job alert: Python internship.").decode().rstrip("=")
        raw = {
            "id": "msg1",
            "internalDate": str(int((now - timedelta(hours=2)).timestamp() * 1000)),
            "snippet": "Job alert",
            "labelIds": ["INBOX", "IMPORTANT"],
            "payload": {
                "mimeType": "text/plain",
                "headers": [
                    {"name": "From", "value": "jobs@example.test"},
                    {"name": "Subject", "value": "Daily jobs"},
                ],
                "body": {"data": body},
            },
        }
        adapter = GmailAdapter()
        parsed = adapter._format_inbox_message(raw, start, now)
        self.assertEqual(parsed["subject"], "Daily jobs")
        self.assertEqual(parsed["body"], "Job alert: Python internship.")
        self.assertIn("IMPORTANT", parsed["labels"])

        raw["internalDate"] = str(int((start - timedelta(seconds=1)).timestamp() * 1000))
        self.assertIsNone(adapter._format_inbox_message(raw, start, now))

    def test_inbox_query_is_limited_to_requested_window_and_inbox(self):
        now = datetime(2026, 10, 14, 12, tzinfo=timezone.utc)
        message = {"id": "msg1", "internalDate": str(int((now - timedelta(minutes=10)).timestamp() * 1000)), "payload": {"headers": [], "body": {}}}
        adapter = GmailAdapter()
        with patch.object(adapter, "_check_availability", return_value=None), patch.object(
            adapter,
            "_api_get",
            side_effect=[{"messages": [{"id": "msg1"}]}, message],
        ) as api_get:
            result = adapter.list_inbox_messages(now - timedelta(hours=24), now)
        self.assertEqual(result["status"], "success")
        self.assertEqual(result["count"], 1)
        self.assertIn("in%3Ainbox", api_get.call_args_list[0].args[0])

    def test_html_fallback_removes_script_and_markup(self):
        html = "<html><body><p>Alert details</p><script>do not include</script></body></html>"
        data = base64.urlsafe_b64encode(html.encode()).decode().rstrip("=")
        text = GmailAdapter._extract_body({"mimeType": "text/html", "body": {"data": data}})
        self.assertEqual(text, "Alert details")


class TestDailyDigestService(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.store = DigestStateStore(Path(self.temp.name) / "digest_state.json")
        self.gmail = FakeGmail([{
            "id": "mail1",
            "from": "Adzuna alerts",
            "subject": "Python internships near Dallas",
            "body": "New internship posting, applications close Friday.",
            "labels": ["IMPORTANT"],
        }])
        self.classroom = FakeClassroom()
        self.service = DailyDigestService(
            gmail_adapter=self.gmail,
            classroom_adapter=self.classroom,
            summarizer=DigestSummarizer(
                provider=MockLLMProvider(["One digest: a relevant internship and Graph Theory due Oct 20."]),
                use_provider=True,
            ),
            state_store=self.store,
            timezone_name="America/Chicago",
        )

    def tearDown(self):
        self.temp.cleanup()

    def test_sends_one_digest_with_mail_and_classroom_in_a_24_hour_window(self):
        now = datetime(2026, 10, 14, 8, tzinfo=timezone(timedelta(hours=-5)))
        result = self.service.run_once(now=now)
        self.assertEqual(result["status"], "sent")
        self.assertEqual(result["email_count"], 1)
        self.assertEqual(result["assignment_count"], 1)
        self.assertEqual(self.gmail.window[2], 100)
        self.assertEqual(self.gmail.window[1] - self.gmail.window[0], timedelta(hours=24))
        self.assertIn("Graph Theory", self.gmail.sent[0][1])
        self.assertTrue(self.store.sent_on("2026-10-14"))

    def test_second_run_on_same_day_is_blocked(self):
        now = datetime(2026, 10, 14, 8, tzinfo=timezone.utc)
        self.service.run_once(now=now)
        result = self.service.run_once(now=now + timedelta(hours=1))
        self.assertEqual(result["status"], "skipped_duplicate")
        self.assertEqual(len(self.gmail.sent), 1)

    def test_existing_sent_message_blocks_resend(self):
        self.gmail.existing_digest = True
        result = self.service.run_once(now=datetime(2026, 10, 14, 8, tzinfo=timezone.utc))
        self.assertEqual(result["status"], "skipped_duplicate")
        self.assertEqual(self.gmail.sent, [])

    def test_mail_read_failure_stops_without_sending(self):
        self.gmail.list_inbox_messages = lambda *_args: {"status": "error", "message": "offline"}
        result = self.service.run_once(now=datetime(2026, 10, 14, 8, tzinfo=timezone.utc))
        self.assertEqual(result["source"], "gmail")
        self.assertEqual(self.gmail.sent, [])


class TestDailyDigestScheduler(unittest.TestCase):
    def test_due_local_time_triggers_a_single_run(self):
        class State:
            done = False

            def sent_on(self, _date):
                return self.done

        class Service:
            state = State()
            runs = 0

            def run_once(self, now=None):
                self.runs += 1
                self.state.done = True
                return {"status": "sent"}

        service = Service()
        scheduler = DailyDigestScheduler(
            service,
            run_time="08:00",
            timezone_name="America/Chicago",
            now_fn=lambda: datetime(2026, 10, 14, 8, 1, tzinfo=timezone(timedelta(hours=-5))),
            sleep_fn=lambda _seconds: None,
        )
        scheduler.run_forever(max_checks=1)
        self.assertEqual(service.runs, 1)

    def test_invalid_schedule_values_fail_early(self):
        with self.assertRaisesRegex(ValueError, "HH:MM"):
            DailyDigestScheduler(FakeGmail(), run_time="25:90", timezone_name="UTC")

if __name__ == "__main__":
    unittest.main()
