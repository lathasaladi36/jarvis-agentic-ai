import base64
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from email.message import EmailMessage
from pathlib import Path
from types import SimpleNamespace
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
        adapter._config = SimpleNamespace(GMAIL_AUTH_MODE="oauth")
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


class TestGmailImapSmtpMode(unittest.TestCase):
    def setUp(self):
        self.settings = SimpleNamespace(
            GMAIL_AUTH_MODE="imap_smtp",
            GMAIL_ADDRESS="jarvis@example.test",
            GMAIL_IMAP_PASSWORD="test-app-password",
            GMAIL_IMAP_HOST="imap.gmail.com",
            GMAIL_SMTP_HOST="smtp.gmail.com",
            GMAIL_SUMMARY_RECIPIENT="owner@example.test",
            is_gmail_configured=True,
        )
        self.adapter = GmailAdapter(settings=self.settings)

    def test_imap_reads_and_applies_exact_window_without_live_connection(self):
        msg = EmailMessage()
        msg["From"] = "Adzuna <jobs@example.test>"
        msg["Subject"] = "Python role alert"
        msg["Date"] = "Mon, 19 Oct 2026 14:00:00 +0000"
        msg.set_content("New Python internship.")

        class FakeMailbox:
            def login(self, *_args):
                pass

            def select(self, *_args, **_kwargs):
                return "OK", [b"1"]

            def search(self, *_args):
                return "OK", [b"1"]

            def fetch(self, *_args):
                return "OK", [(b"1 (RFC822)", msg.as_bytes())]

            def logout(self):
                pass

        with patch("jarvis.adapters.gmail_adapter.imaplib.IMAP4_SSL", return_value=FakeMailbox()):
            result = self.adapter.list_inbox_messages(
                datetime(2026, 10, 19, 13, tzinfo=timezone.utc),
                datetime(2026, 10, 19, 15, tzinfo=timezone.utc),
            )
        self.assertEqual(result["status"], "success")
        self.assertEqual(result["messages"][0]["subject"], "Python role alert")
        self.assertEqual(result["messages"][0]["body"].strip(), "New Python internship.")

    def test_smtp_sends_digest_using_configured_account(self):
        class FakeSMTP:
            def __init__(self):
                self.sent = None

            def __enter__(self):
                return self

            def __exit__(self, *_args):
                pass

            def login(self, username, password):
                self.credentials = (username, password)

            def send_message(self, message):
                self.sent = message

        smtp = FakeSMTP()
        with patch("jarvis.adapters.gmail_adapter.smtplib.SMTP_SSL", return_value=smtp):
            result = self.adapter.send_summary("Daily summary", "Hello")
        self.assertEqual(result["status"], "sent")
        self.assertEqual(smtp.credentials, ("jarvis@example.test", "test-app-password"))
        self.assertIn("jarvis@example.test", smtp.sent["From"])

    def test_draft_tools_report_unsupported_in_imap_smtp_mode(self):
        self.assertEqual(self.adapter.list_drafts()["status"], "unsupported")
        self.assertEqual(self.adapter.draft_email("a@example.test", "s", "b")["status"], "unsupported")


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
