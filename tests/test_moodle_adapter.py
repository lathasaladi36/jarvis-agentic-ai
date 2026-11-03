import json
import unittest
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import patch

from jarvis.adapters.moodle_adapter import MoodleAdapter


class FakeResponse:
    def __init__(self, payload):
        self.payload = json.dumps(payload).encode()

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        pass

    def read(self):
        return self.payload


class MoodleAdapterTests(unittest.TestCase):
    def setUp(self):
        self.settings = SimpleNamespace(
            MOODLE_BASE_URL="https://moodle.example.test",
            MOODLE_TOKEN="test-token",
            is_moodle_configured=True,
        )
        self.adapter = MoodleAdapter(settings=self.settings)

    def test_list_courses_maps_enrolled_moodle_courses(self):
        with patch.object(self.adapter, "_call", side_effect=[
            {"userid": 9},
            [{"id": 42, "fullname": "Computer Science", "shortname": "CS101", "summary": "Intro course"}],
        ]) as call:
            result = self.adapter.list_courses()
        self.assertEqual(result["status"], "success")
        self.assertEqual(result["courses"][0]["id"], "42")
        self.assertEqual(result["courses"][0]["name"], "Computer Science")
        self.assertEqual(call.call_args_list[0].args, ("core_webservice_get_site_info", {}))
        self.assertEqual(call.call_args_list[1].args, ("core_enrol_get_users_courses", {"userid": 9, "returnusercount": 0}))

    def test_list_assignments_normalizes_due_timestamp(self):
        due = int(datetime(2026, 11, 1, tzinfo=timezone.utc).timestamp())
        with patch.object(self.adapter, "_call", return_value={"courses": [{
            "id": 42,
            "assignments": [{"id": 7, "name": "Essay", "intro": "Read chapter 2", "duedate": due}],
        }]}) as call:
            result = self.adapter.list_assignments("42")
        self.assertEqual(result["status"], "success")
        self.assertEqual(result["assignments"][0]["title"], "Essay")
        self.assertEqual(result["assignments"][0]["due_date"], "2026-11-01")
        call.assert_called_once_with("mod_assign_get_assignments", {"courseids[0]": "42"})

    def test_rest_call_posts_token_and_function_in_form_body(self):
        with patch.object(self.adapter, "_opener", return_value=FakeResponse({"ok": True})) as opener:
            result = self.adapter._call("core_webservice_get_site_info", {})
        request = opener.call_args.args[0]
        self.assertEqual(result, {"ok": True})
        self.assertEqual(request.method, "POST")
        self.assertIn(b"wstoken=test-token", request.data)
        self.assertIn(b"wsfunction=core_webservice_get_site_info", request.data)
        self.assertNotIn("test-token", request.full_url)

    def test_http_allowed_only_for_local_sandbox(self):
        self.settings.MOODLE_BASE_URL = "http://moodle.example.test"
        self.assertEqual(self.adapter.status()["status"], "not_configured")
        self.settings.MOODLE_BASE_URL = "http://localhost:8080"
        self.assertEqual(self.adapter.status()["status"], "ready")

    def test_moodle_api_errors_do_not_expose_token(self):
        with patch.object(self.adapter, "_opener", return_value=FakeResponse({
            "exception": "moodle_exception", "errorcode": "accessexception", "message": "denied"
        })):
            result = self.adapter.list_courses()
        self.assertEqual(result["status"], "error")
        self.assertNotIn("test-token", result["message"])


if __name__ == "__main__":
    unittest.main()
