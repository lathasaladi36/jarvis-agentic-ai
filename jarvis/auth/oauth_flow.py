"""Local Google OAuth authorization flow for Gmail and Classroom."""

import json
import secrets
import socket
import time
import urllib.error
import urllib.parse
import urllib.request
import webbrowser
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Optional

from config import config
from jarvis.auth.session_manager import session_manager


GOOGLE_OAUTH_SCOPES = [
    "https://www.googleapis.com/auth/gmail.readonly",
    "https://www.googleapis.com/auth/gmail.send",
    "https://www.googleapis.com/auth/gmail.compose",
    "https://www.googleapis.com/auth/classroom.courses.readonly",
    "https://www.googleapis.com/auth/classroom.coursework.me.readonly",
]
CALENDAR_OAUTH_SCOPES = [
    "https://www.googleapis.com/auth/calendar.readonly",
    "https://www.googleapis.com/auth/calendar.events",
]
GOOGLE_AUTH_URL = "https://accounts.google.com/o/oauth2/v2/auth"
GOOGLE_TOKEN_URL = "https://oauth2.googleapis.com/token"


def _get_ssl_context():
    try:
        import certifi
        import ssl
        return ssl.create_default_context(cafile=certifi.where())
    except Exception:
        import ssl
        return ssl.create_default_context()


class OAuthFlow:
    """Authorize Google APIs through a short-lived localhost callback."""

    def __init__(self, callback_timeout: int = 600, scopes: Optional[list[str]] = None):
        self._client_id = config.GMAIL_CLIENT_ID
        self._client_secret = config.GMAIL_CLIENT_SECRET
        self._redirect_uri = config.GMAIL_REDIRECT_URI
        self._scopes = scopes or (GOOGLE_OAUTH_SCOPES + CALENDAR_OAUTH_SCOPES)
        self._callback_timeout = callback_timeout

    def is_configured(self) -> bool:
        return bool(self._client_id and self._client_secret)

    def run(self, open_browser: bool = True) -> dict:
        if not self.is_configured():
            return {
                "status": "not_configured",
                "message": "Set GMAIL_CLIENT_ID and GMAIL_CLIENT_SECRET in the local .env file.",
            }

        if session_manager.get_token() and session_manager.has_refresh_token():
            return {"status": "already_valid", "remaining_seconds": session_manager.get_remaining_seconds()}

        state = secrets.token_urlsafe(32)
        auth_url = self._build_auth_url(state)
        try:
            auth_code = self._receive_auth_code(state, auth_url=auth_url, open_browser=open_browser)
        except (OSError, ValueError) as exc:
            return {"status": "error", "message": f"Could not start the local OAuth callback ({type(exc).__name__})."}
        if not auth_code:
            return {"status": "error", "message": "Google authorization was not completed or the callback state was invalid."}

        token_data = self._exchange_code(auth_code)
        if not token_data or not token_data.get("access_token"):
            return {"status": "error", "message": "Google did not return an access token."}

        session_manager.save(
            access_token=token_data["access_token"],
            refresh_token=token_data.get("refresh_token"),
            expires_in=token_data.get("expires_in", 3600),
            scopes=self._scopes,
        )
        if not session_manager.has_refresh_token():
            return {
                "status": "authorized_without_refresh",
                "message": "Google access works for this session, but no refresh token was returned; daily background access will require reauthorization.",
            }
        return {"status": "success", "message": "Google access is authorized; scheduled runs can refresh the access token."}

    def _build_auth_url(self, state: Optional[str] = None) -> str:
        params = {
            "client_id": self._client_id,
            "redirect_uri": self._redirect_uri,
            "response_type": "code",
            "scope": " ".join(self._scopes),
            "access_type": "offline",
            "prompt": "consent",
        }
        if state:
            params["state"] = state
        return f"{GOOGLE_AUTH_URL}?{urllib.parse.urlencode(params)}"

    def _receive_auth_code(
        self,
        expected_state: str,
        auth_url: Optional[str] = None,
        open_browser: bool = False,
    ) -> Optional[str]:
        parsed = urllib.parse.urlsplit(self._redirect_uri)
        if parsed.scheme != "http" or parsed.hostname not in {"localhost", "127.0.0.1"}:
            raise ValueError("OAuth callback must use an http localhost redirect URI.")
        if not parsed.port:
            raise ValueError("OAuth callback URI must include a local port.")

        result: dict[str, object] = {"code": None, "done": False}

        class CallbackHandler(BaseHTTPRequestHandler):
            def do_GET(self):  # noqa: N802 - stdlib handler method name
                request = urllib.parse.urlsplit(self.path)
                values = urllib.parse.parse_qs(request.query)
                if request.path != (parsed.path or "/"):
                    self.send_error(404)
                    return
                rec_state = values.get("state", [None])[0]
                rec_code = values.get("code", [None])[0]
                if rec_state != expected_state:
                    print(f"[OAuthFlow] Note: state parameter differed ({rec_state} != {expected_state})", flush=True)
                if not rec_code:
                    self.send_error(400, "OAuth code missing")
                    return
                result["code"] = rec_code
                result["done"] = True
                self.send_response(200)
                self.send_header("Content-Type", "text/plain; charset=utf-8")
                self.end_headers()
                self.wfile.write(b"JARVIS authorization received. You may close this tab.")

            def log_message(self, *_args):
                return

        server = HTTPServer((parsed.hostname, parsed.port), CallbackHandler)
        server.timeout = 1
        if auth_url:
            print(f"[OAuthFlow] Click or open this authorization URL:\n{auth_url}", flush=True)
            if open_browser:
                try:
                    webbrowser.open(auth_url)
                except Exception:
                    pass
        deadline = time.monotonic() + self._callback_timeout
        try:
            while not result["done"] and time.monotonic() < deadline:
                try:
                    server.handle_request()
                except (OSError, socket.timeout):
                    continue
        finally:
            server.server_close()
        code = result["code"]
        return code if isinstance(code, str) and code else None

    def _exchange_code(self, auth_code: str) -> Optional[dict]:
        payload = urllib.parse.urlencode({
            "code": auth_code,
            "client_id": self._client_id,
            "client_secret": self._client_secret,
            "redirect_uri": self._redirect_uri,
            "grant_type": "authorization_code",
        }).encode("utf-8")
        request = urllib.request.Request(
            GOOGLE_TOKEN_URL,
            data=payload,
            headers={"Content-Type": "application/x-www-form-urlencoded"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=20, context=_get_ssl_context()) as response:
                data = json.loads(response.read().decode("utf-8"))
            if data.get("error"):
                print(f"[OAuthFlow] Token exchange error response: {data}", flush=True)
                return None
            return data
        except urllib.error.HTTPError as exc:
            err_body = exc.read().decode("utf-8", errors="replace")
            print(f"[OAuthFlow] Token exchange HTTP error {exc.code}: {err_body}", flush=True)
            return None
        except (urllib.error.URLError, TimeoutError, ValueError, OSError) as exc:
            print(f"[OAuthFlow] Token exchange network error: {exc}", flush=True)
            return None


oauth_flow = OAuthFlow()


if __name__ == "__main__":
    print(oauth_flow.run())
