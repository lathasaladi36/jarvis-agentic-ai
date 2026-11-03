"""
JARVIS — Session Manager
=========================
Manages the Google OAuth access-token lifecycle.

Responsibilities:
    - Save a new session after the user approves OAuth
    - Check whether the access token is within its returned lifetime
    - Refresh an expired access token when a refresh token is available
    - Clear an expired or invalidated session

Design decisions:
    - Access and refresh tokens are stored in token.json (gitignored, local only)
    - Expired access tokens are refreshed on demand when possible
    - Status checks are local; refresh occurs only when an API asks for a token
    - SessionStatus enum makes state explicit and type-safe

Usage:
    from jarvis.auth.session_manager import SessionManager

    sm = SessionManager()
    if sm.is_valid():
        token = sm.get_token()
    else:
        sm.clear()
        # trigger oauth_flow to get a new token
"""

import json
import os
import tempfile
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Optional
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from config import config


def _get_ssl_context():
    try:
        import certifi
        import ssl
        return ssl.create_default_context(cafile=certifi.where())
    except Exception:
        import ssl
        return ssl.create_default_context()


# ------------------------------------------------------------------ #
#  Constants
# ------------------------------------------------------------------ #

TOKEN_FILE = Path("token.json")          # gitignored
SESSION_DURATION = config.AGENT_SESSION_TIMEOUT   # default: 3600 seconds (1 hour)
GOOGLE_TOKEN_URL = "https://oauth2.googleapis.com/token"


# ------------------------------------------------------------------ #
#  Session Status
# ------------------------------------------------------------------ #

class SessionStatus(Enum):
    VALID = "valid"                      # Access token has not expired
    EXPIRED = "expired"                  # Access token lifetime has passed
    MISSING = "missing"                  # No token.json found
    INVALID = "invalid"                  # token.json exists but is malformed


# ------------------------------------------------------------------ #
#  Session Manager
# ------------------------------------------------------------------ #

class SessionManager:
    """
    Manages a Google OAuth session whose access token is refreshed on demand.

    The session is backed by a permission-restricted local token.json file.
    Refresh tokens are retained so scheduled runs can renew access tokens.
    """

    def __init__(self, token_path: Path = TOKEN_FILE):
        self._token_path = token_path

    # ── Public API ────────────────────────────────────────────────────

    def status(self) -> SessionStatus:
        """Return the current session status without side effects."""
        if not self._token_path.exists():
            return SessionStatus.MISSING

        token = self._load_token()
        if token is None:
            return SessionStatus.INVALID

        elapsed = self._elapsed_seconds(token)
        if elapsed is None:
            return SessionStatus.INVALID

        try:
            lifetime = int(token.get("expires_in", SESSION_DURATION))
        except (TypeError, ValueError):
            return SessionStatus.INVALID
        return SessionStatus.VALID if elapsed < lifetime - 60 else SessionStatus.EXPIRED

    def is_valid(self) -> bool:
        """Return True if a valid, non-expired session exists."""
        return self.status() == SessionStatus.VALID

    def get_token(self) -> Optional[str]:
        """
        Return a current access token, refreshing it if expired and possible.
        Returns None if the session is missing, invalid, or cannot be refreshed.
        """
        token = self._load_token()
        if token is None:
            return None
        if self._is_access_token_valid(token):
            return token.get("access_token")
        if not token.get("refresh_token"):
            return None
        return self._refresh_access_token(token)

    def has_refresh_token(self) -> bool:
        token = self._load_token()
        return bool(token and token.get("refresh_token"))

    def get_remaining_seconds(self) -> Optional[int]:
        """
        Return how many seconds remain in the current session.
        Returns None if no valid session exists.
        """
        if not self._token_path.exists():
            return None
        token = self._load_token()
        if token is None:
            return None
        elapsed = self._elapsed_seconds(token)
        if elapsed is None:
            return None
        remaining = int(token.get("expires_in", SESSION_DURATION)) - elapsed
        return max(0, int(remaining))

    def save(
        self,
        access_token: str,
        scopes: list[str],
        refresh_token: Optional[str] = None,
        expires_in: int = SESSION_DURATION,
    ) -> None:
        """
        Persist a new session to token.json after OAuth approval.

        Args:
            access_token: The OAuth access token from Google.
            scopes:       The list of OAuth scopes granted.
        """
        token_data = {
            "access_token": access_token,
            "issued_at": datetime.now(timezone.utc).isoformat(),
            "expires_in": max(1, int(expires_in)),
            "scopes": scopes,
        }
        previous = self._load_token()
        token_data["refresh_token"] = refresh_token or (previous or {}).get("refresh_token")
        self._token_path.parent.mkdir(parents=True, exist_ok=True)
        fd, temp_name = tempfile.mkstemp(prefix=".jarvis-token-", dir=str(self._token_path.parent))
        try:
            os.fchmod(fd, 0o600)
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(token_data, f, indent=2)
                f.flush()
                os.fsync(f.fileno())
            os.replace(temp_name, self._token_path)
            os.chmod(self._token_path, 0o600)
        finally:
            if os.path.exists(temp_name):
                os.remove(temp_name)

        print(f"[SessionManager] ✅ Session saved. Access token valid for {max(1, int(expires_in)) // 60} minutes.")

    def clear(self) -> None:
        """
        Delete the current token.json, ending the session.
        Called when the session expires or the user logs out.
        """
        if self._token_path.exists():
            os.remove(self._token_path)
            print("[SessionManager] 🗑️  Session cleared.")
        else:
            print("[SessionManager] ℹ️  No session to clear.")

    def print_status(self) -> None:
        """Print a human-readable session status report."""
        s = self.status()
        remaining = self.get_remaining_seconds()

        print("\n┌─────────────────────────────────┐")
        print("│     JARVIS — Session Status     │")
        print("├─────────────────────────────────┤")
        print(f"│  Status    : {s.value:<20} │")
        if remaining is not None:
            mins, secs = divmod(remaining, 60)
            print(f"│  Remaining : {mins}m {secs}s{'':<14} │")
        else:
            print(f"│  Remaining : {'N/A':<20} │")
        print("└─────────────────────────────────┘\n")

    # ── Private Helpers ───────────────────────────────────────────────

    def _load_token(self) -> Optional[dict]:
        """Load and parse token.json. Returns None on failure."""
        try:
            with open(self._token_path, "r") as f:
                return json.load(f)
        except (json.JSONDecodeError, OSError):
            return None

    def _is_access_token_valid(self, token: dict) -> bool:
        elapsed = self._elapsed_seconds(token)
        if elapsed is None:
            return False
        try:
            lifetime = int(token.get("expires_in", SESSION_DURATION))
        except (TypeError, ValueError):
            return False
        return lifetime > 0 and elapsed < lifetime - 60

    def _refresh_access_token(self, token: dict) -> Optional[str]:
        """Refresh an expired access token using its stored refresh token."""
        if not config.GMAIL_CLIENT_ID or not config.GMAIL_CLIENT_SECRET:
            return None
        payload = urlencode({
            "client_id": config.GMAIL_CLIENT_ID,
            "client_secret": config.GMAIL_CLIENT_SECRET,
            "refresh_token": token["refresh_token"],
            "grant_type": "refresh_token",
        }).encode("utf-8")
        request = Request(
            GOOGLE_TOKEN_URL,
            data=payload,
            headers={"Content-Type": "application/x-www-form-urlencoded"},
            method="POST",
        )
        try:
            with urlopen(request, timeout=20, context=_get_ssl_context()) as response:
                result = json.loads(response.read().decode("utf-8"))
            access_token = result.get("access_token")
            if not access_token:
                return None
            self.save(
                access_token=access_token,
                scopes=token.get("scopes", []),
                refresh_token=result.get("refresh_token") or token.get("refresh_token"),
                expires_in=result.get("expires_in", SESSION_DURATION),
            )
            return access_token
        except Exception:
            # Never expose token endpoint responses or token values in logs.
            return None

    def _elapsed_seconds(self, token: dict) -> Optional[float]:
        """Calculate how many seconds have passed since the token was issued."""
        try:
            issued_at = datetime.fromisoformat(token["issued_at"])
            now = datetime.now(timezone.utc)
            return (now - issued_at).total_seconds()
        except (KeyError, ValueError):
            return None


# ------------------------------------------------------------------ #
#  Module-level singleton
# ------------------------------------------------------------------ #

session_manager = SessionManager()


# ------------------------------------------------------------------ #
#  Quick test when run directly
# ------------------------------------------------------------------ #

if __name__ == "__main__":
    session_manager.print_status()
