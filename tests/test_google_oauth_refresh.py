import json
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import parse_qs, urlsplit
from unittest.mock import patch

from jarvis.auth.oauth_flow import GOOGLE_OAUTH_SCOPES, OAuthFlow
from jarvis.auth.session_manager import SessionManager


class FakeResponse:
    def __init__(self, payload):
        self.payload = json.dumps(payload).encode()

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False

    def read(self):
        return self.payload


class TestGoogleOAuthRefresh(unittest.TestCase):
    def test_authorization_requests_gmail_read_send_classroom_and_offline_access(self):
        flow = OAuthFlow()
        flow._client_id = "client-id"
        flow._redirect_uri = "http://localhost:8080/callback"
        parsed = urlsplit(flow._build_auth_url("test-state"))
        params = parse_qs(parsed.query)
        self.assertEqual(params["access_type"], ["offline"])
        self.assertEqual(params["state"], ["test-state"])
        self.assertIn("https://www.googleapis.com/auth/gmail.readonly", params["scope"][0])
        self.assertIn("https://www.googleapis.com/auth/gmail.send", params["scope"][0])
        self.assertIn("https://www.googleapis.com/auth/classroom.coursework.me.readonly", params["scope"][0])
        self.assertEqual(len(GOOGLE_OAUTH_SCOPES), 5)

    def test_token_exchange_returns_refresh_token_without_exposing_it(self):
        flow = OAuthFlow()
        flow._client_id = "client-id"
        flow._client_secret = "client-secret"
        flow._redirect_uri = "http://localhost:8080/callback"
        with patch("urllib.request.urlopen", return_value=FakeResponse({
            "access_token": "access-example",
            "refresh_token": "refresh-example",
            "expires_in": 3600,
        })):
            result = flow._exchange_code("one-time-code")
        self.assertEqual(result["access_token"], "access-example")
        self.assertEqual(result["refresh_token"], "refresh-example")

    def test_expired_token_refreshes_and_retains_refresh_token_securely(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "token.json"
            manager = SessionManager(path)
            manager.save("old-access", ["scope"], refresh_token="refresh-example", expires_in=3600)
            token_data = json.loads(path.read_text())
            token_data["issued_at"] = (datetime.now(timezone.utc) - timedelta(hours=2)).isoformat()
            path.write_text(json.dumps(token_data))

            with patch("jarvis.auth.session_manager.config", SimpleNamespace(
                GMAIL_CLIENT_ID="client-id", GMAIL_CLIENT_SECRET="client-secret"
            )), patch("jarvis.auth.session_manager.urlopen", return_value=FakeResponse({
                "access_token": "new-access", "expires_in": 3600
            })) as urlopen:
                self.assertEqual(manager.get_token(), "new-access")

            updated = json.loads(path.read_text())
            self.assertEqual(updated["refresh_token"], "refresh-example")
            self.assertEqual(updated["access_token"], "new-access")
            self.assertEqual(path.stat().st_mode & 0o777, 0o600)
            self.assertEqual(urlopen.call_count, 1)

    def test_expired_token_without_refresh_token_is_not_usable(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "token.json"
            manager = SessionManager(path)
            manager.save("old-access", ["scope"], expires_in=3600)
            token_data = json.loads(path.read_text())
            token_data["issued_at"] = (datetime.now(timezone.utc) - timedelta(hours=2)).isoformat()
            path.write_text(json.dumps(token_data))
            self.assertIsNone(manager.get_token())


if __name__ == "__main__":
    unittest.main()
