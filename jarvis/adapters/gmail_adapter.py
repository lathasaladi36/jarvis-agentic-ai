"""
JARVIS — Gmail Adapter
=======================
Base code for Gmail integration: send summary emails and draft emails.

Current state: BASE CODE READY — no credentials mapped.
Activate by adding to .env:
    GMAIL_CLIENT_ID=your_client_id
    GMAIL_CLIENT_SECRET=your_client_secret
    GMAIL_SUMMARY_RECIPIENT=your@email.com

Capabilities:
    - list_inbox_messages() → Reads Inbox messages in a bounded time window
    - send_summary()  → Sends JARVIS daily plan as a formatted email
    - draft_email()   → Creates a draft in Gmail for user review before sending
    - list_drafts()   → Lists existing drafts in the mailbox
    - delete_draft()  → Deletes a specific draft

OAuth Scopes required:
    https://www.googleapis.com/auth/gmail.readonly
    https://www.googleapis.com/auth/gmail.send
    https://www.googleapis.com/auth/gmail.compose
"""

import base64
import email.header
import imaplib
import smtplib
from html.parser import HTMLParser
import json
import re
from datetime import datetime, timedelta, timezone
from email import message_from_bytes
from email.header import decode_header
from email.utils import parsedate_to_datetime
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from typing import Optional
from urllib.parse import quote, urlencode

from config import config
from jarvis.auth.session_manager import session_manager


class GmailAdapter:
    """
    Gmail adapter for JARVIS.

    Handles sending summary emails and drafting emails on the student's behalf.
    All operations require a valid Google OAuth session.
    """

    GMAIL_API_BASE = "https://gmail.googleapis.com/gmail/v1/users/me"

    def __init__(self, settings=None):
        self._config = settings or config
        self._recipient = self._config.GMAIL_SUMMARY_RECIPIENT

    # ── Status ────────────────────────────────────────────────────────

    def is_available(self) -> bool:
        """Return True if Gmail is configured AND session is valid."""
        return config.is_gmail_configured and session_manager.get_token() is not None

    def status(self) -> dict:
        """Return the current adapter status."""
        if self._config.GMAIL_AUTH_MODE not in {"oauth", "imap_smtp"}:
            return {"status": "not_configured", "message": "GMAIL_AUTH_MODE must be oauth or imap_smtp."}
        if not self._config.is_gmail_configured:
            if self._config.GMAIL_AUTH_MODE == "imap_smtp":
                return {
                    "status": "not_configured",
                    "message": "Set GMAIL_ADDRESS and GMAIL_IMAP_PASSWORD (a Gmail app password where required) in .env.",
                }
            return {
                "status":  "not_configured",
                "message": "Add GMAIL_CLIENT_ID and GMAIL_CLIENT_SECRET to .env to activate Gmail.",
            }
        if self._config.GMAIL_AUTH_MODE == "imap_smtp":
            return {"status": "ready", "message": "Gmail IMAP/SMTP is configured for Inbox reading and digest delivery."}
        if session_manager.get_token() is None:
            return {
                "status":  "session_expired",
                "message": "OAuth session expired or missing. Run the OAuth flow to re-authenticate.",
            }
        return {"status": "ready", "message": "Gmail adapter is active."}

    def list_inbox_messages(
        self,
        since: datetime,
        until: Optional[datetime] = None,
        max_results: int = 100,
    ) -> dict:
        """Read Inbox messages in a precise time window, oldest first."""
        guard = self._check_availability()
        if guard:
            return guard
        since_utc = self._as_utc(since)
        until_utc = self._as_utc(until or datetime.now(timezone.utc))
        if since_utc >= until_utc:
            return {"status": "error", "message": "The inbox time window is invalid."}

        max_results = max(1, min(int(max_results), 500))
        if self._config.GMAIL_AUTH_MODE == "imap_smtp":
            return self._imap_list_inbox(since_utc, until_utc, max_results)
        query = f"in:inbox after:{int(since_utc.timestamp()) - 1} before:{int(until_utc.timestamp()) + 1}"
        messages = []
        page_token = None
        try:
            while len(messages) < max_results:
                params = {"q": query, "maxResults": min(100, max_results - len(messages))}
                if page_token:
                    params["pageToken"] = page_token
                listing = self._api_get(f"messages?{urlencode(params)}")
                for item in listing.get("messages", []):
                    message_id = item.get("id")
                    if not message_id:
                        continue
                    raw = self._api_get(f"messages/{quote(message_id, safe='')}?format=full")
                    parsed = self._format_inbox_message(raw, since_utc, until_utc)
                    if parsed:
                        messages.append(parsed)
                        if len(messages) >= max_results:
                            break
                page_token = listing.get("nextPageToken")
                if not page_token:
                    break
            messages.sort(key=lambda item: item["received_at"])
            return {"status": "success", "count": len(messages), "messages": messages}
        except Exception as exc:
            return {"status": "error", "message": f"Could not read Inbox messages ({type(exc).__name__})."}

    def has_sent_digest(self, subject: str, sent_on: datetime) -> Optional[bool]:
        """Check Sent mail to avoid a duplicate after an interrupted run."""
        # The digest's local state file is the duplicate guard for IMAP mode.
        # OAuth mode can additionally query Gmail's Sent folder.
        if self._config.GMAIL_AUTH_MODE == "imap_smtp":
            return False
        guard = self._check_availability()
        if guard:
            return None
        local_start = sent_on.replace(hour=0, minute=0, second=0, microsecond=0)
        local_end = local_start + timedelta(days=1)
        start = local_start.astimezone(timezone.utc)
        end = local_end.astimezone(timezone.utc)
        safe_subject = subject.replace('"', "")
        query = f'in:sent subject:"{safe_subject}" after:{int(start.timestamp()) - 1} before:{int(end.timestamp()) + 1}'
        try:
            result = self._api_get(f"messages?{urlencode({'q': query, 'maxResults': 1})}")
            return bool(result.get("messages"))
        except Exception:
            return None

    @staticmethod
    def _as_utc(value: datetime) -> datetime:
        return value.replace(tzinfo=timezone.utc) if value.tzinfo is None else value.astimezone(timezone.utc)

    def _format_inbox_message(self, raw: dict, since: datetime, until: datetime) -> Optional[dict]:
        try:
            received = datetime.fromtimestamp(int(raw["internalDate"]) / 1000, tz=timezone.utc)
        except (KeyError, TypeError, ValueError, OSError):
            return None
        if not since <= received <= until:
            return None
        headers = {
            item.get("name", "").lower(): item.get("value", "")
            for item in raw.get("payload", {}).get("headers", [])
        }
        body = self._extract_body(raw.get("payload", {}))
        snippet = raw.get("snippet", "")
        return {
            "id": raw.get("id", ""),
            "received_at": received.isoformat(),
            "from": self._decode_header(headers.get("from", "Unknown sender")),
            "subject": self._decode_header(headers.get("subject", "(no subject)")),
            "snippet": snippet[:1000],
            "body": (body or snippet)[:8000],
            "labels": raw.get("labelIds", []),
        }

    @staticmethod
    def _decode_header(value: str) -> str:
        try:
            return str(email.header.make_header(email.header.decode_header(value)))
        except (LookupError, UnicodeError, ValueError):
            return value

    @staticmethod
    def _extract_body(payload: dict) -> str:
        plain_parts: list[str] = []
        html_parts: list[str] = []

        def walk(part: dict) -> None:
            data = part.get("body", {}).get("data")
            if data:
                try:
                    decoded = base64.urlsafe_b64decode(data + "=" * (-len(data) % 4)).decode("utf-8", errors="replace")
                    if part.get("mimeType") == "text/plain":
                        plain_parts.append(decoded)
                    elif part.get("mimeType") == "text/html":
                        html_parts.append(decoded)
                except (ValueError, TypeError):
                    pass
            for child in part.get("parts", []):
                walk(child)

        walk(payload)
        if plain_parts:
            return "\n".join(plain_parts).strip()
        if html_parts:
            class TextExtractor(HTMLParser):
                def __init__(self):
                    super().__init__()
                    self.parts = []
                    self.hidden = 0

                def handle_starttag(self, tag, _attrs):
                    if tag in {"script", "style"}:
                        self.hidden += 1

                def handle_endtag(self, tag):
                    if tag in {"script", "style"} and self.hidden:
                        self.hidden -= 1

                def handle_data(self, data):
                    if not self.hidden:
                        self.parts.append(data)

            extractor = TextExtractor()
            extractor.feed("\n".join(html_parts))
            return re.sub(r"\s+", " ", " ".join(extractor.parts)).strip()
        return ""

    # ── Send Summary Email ────────────────────────────────────────────

    def send_summary(
        self,
        subject: str,
        body_text: str,
        body_html: Optional[str] = None,
        recipient: Optional[str] = None,
    ) -> dict:
        """
        Send a formatted daily plan summary email.

        Args:
            subject:    Email subject line.
            body_text:  Plain text email body.
            body_html:  Optional HTML version of the body.
            recipient:  Override recipient (defaults to GMAIL_SUMMARY_RECIPIENT in .env).

        Returns:
            dict with 'status' and 'message_id' (if successful).
        """
        guard = self._check_availability()
        if guard:
            return guard

        to = recipient or self._recipient
        if not to:
            return {"status": "error", "message": "No recipient configured. Set GMAIL_SUMMARY_RECIPIENT in .env."}

        try:
            message = self._build_message(to=to, subject=subject,
                                          body_text=body_text, body_html=body_html)
            if self._config.GMAIL_AUTH_MODE == "imap_smtp":
                message["From"] = f"JARVIS AI Assistant <{self._config.GMAIL_ADDRESS}>"
                with smtplib.SMTP_SSL(self._config.GMAIL_SMTP_HOST, 465, timeout=20) as smtp:
                    smtp.login(self._config.GMAIL_ADDRESS, self._config.GMAIL_IMAP_PASSWORD)
                    smtp.send_message(message)
                return {"status": "sent", "to": to, "subject": subject, "message_id": message.get("Message-ID")}
            raw     = self._encode_message(message)
            result  = self._api_post("messages/send", {"raw": raw})
            return {
                "status":     "sent",
                "message_id": result.get("id"),
                "to":         to,
                "subject":    subject,
            }
        except Exception as e:
            return {"status": "error", "message": str(e)}

    # ── Draft Email ───────────────────────────────────────────────────

    def draft_email(
        self,
        to:         str,
        subject:    str,
        body_text:  str,
        body_html:  Optional[str] = None,
    ) -> dict:
        """
        Create a draft email in Gmail for the user to review before sending.

        Args:
            to:         Recipient email address.
            subject:    Email subject line.
            body_text:  Plain text email body.
            body_html:  Optional HTML version of the body.

        Returns:
            dict with 'status' and 'draft_id' (if successful).
        """
        guard = self._check_availability()
        if guard:
            return guard
        if self._config.GMAIL_AUTH_MODE == "imap_smtp":
            return {"status": "unsupported", "message": "Draft management is available only through Gmail OAuth."}

        try:
            message = self._build_message(to=to, subject=subject,
                                          body_text=body_text, body_html=body_html)
            raw     = self._encode_message(message)
            result  = self._api_post("drafts", {"message": {"raw": raw}})
            return {
                "status":   "drafted",
                "draft_id": result.get("id"),
                "to":       to,
                "subject":  subject,
                "note":     "Draft saved in Gmail. Open Gmail to review and send.",
            }
        except Exception as e:
            return {"status": "error", "message": str(e)}

    # ── List Drafts ───────────────────────────────────────────────────

    def list_drafts(self, max_results: int = 10) -> dict:
        """
        List existing drafts in the Gmail mailbox.

        Returns:
            dict with 'status' and 'drafts' list.
        """
        guard = self._check_availability()
        if guard:
            return guard
        if self._config.GMAIL_AUTH_MODE == "imap_smtp":
            return {"status": "unsupported", "message": "Draft management is available only through Gmail OAuth."}

        try:
            result = self._api_get(f"drafts?maxResults={max_results}")
            drafts = result.get("drafts", [])
            return {"status": "success", "count": len(drafts), "drafts": drafts}
        except Exception as e:
            return {"status": "error", "message": str(e)}

    # ── Delete Draft ──────────────────────────────────────────────────

    def delete_draft(self, draft_id: str) -> dict:
        """
        Delete a specific draft by ID.

        Args:
            draft_id: The Gmail draft ID to delete.

        Returns:
            dict with 'status'.
        """
        guard = self._check_availability()
        if guard:
            return guard
        if self._config.GMAIL_AUTH_MODE == "imap_smtp":
            return {"status": "unsupported", "message": "Draft management is available only through Gmail OAuth."}

        try:
            self._api_delete(f"drafts/{draft_id}")
            return {"status": "deleted", "draft_id": draft_id}
        except Exception as e:
            return {"status": "error", "message": str(e)}

    # ── Private Helpers ───────────────────────────────────────────────

    def _check_availability(self) -> Optional[dict]:
        """Return error dict if not available, None if ready."""
        s = self.status()
        if s["status"] != "ready":
            return s
        return None

    def _imap_list_inbox(self, since: datetime, until: datetime, max_results: int) -> dict:
        """Read and parse a bounded Inbox window over IMAP SSL."""
        mailbox = None
        try:
            mailbox = imaplib.IMAP4_SSL(self._config.GMAIL_IMAP_HOST, 993)
            mailbox.login(self._config.GMAIL_ADDRESS, self._config.GMAIL_IMAP_PASSWORD)
            status, _ = mailbox.select("INBOX", readonly=True)
            if status != "OK":
                return {"status": "error", "message": "Could not select the Gmail Inbox."}
            status, data = mailbox.search(None, "SINCE", since.strftime("%d-%b-%Y"))
            if status != "OK":
                return {"status": "error", "message": "Could not search the Gmail Inbox."}
            message_ids = (data[0] or b"").split()
            results = []
            for message_id in reversed(message_ids):
                status, fetched = mailbox.fetch(message_id, "(RFC822)")
                if status != "OK":
                    continue
                raw = next((part[1] for part in fetched if isinstance(part, tuple) and isinstance(part[1], bytes)), None)
                if raw is None:
                    continue
                parsed = self._parse_imap_message(raw, message_id.decode("ascii", errors="ignore"))
                if parsed and since <= datetime.fromisoformat(parsed["received_at"]) <= until:
                    results.append(parsed)
                    if len(results) >= max_results:
                        break
            results.sort(key=lambda item: item["received_at"])
            return {"status": "success", "count": len(results), "messages": results}
        except Exception as exc:
            return {"status": "error", "message": f"Could not read Gmail Inbox ({type(exc).__name__})."}
        finally:
            if mailbox is not None:
                try:
                    mailbox.logout()
                except Exception:
                    pass

    @classmethod
    def _parse_imap_message(cls, raw: bytes, message_id: str) -> Optional[dict]:
        """Convert an RFC822 message into the adapter's normalized shape."""
        try:
            msg = message_from_bytes(raw)
            received = parsedate_to_datetime(msg.get("Date", ""))
            if received.tzinfo is None:
                received = received.replace(tzinfo=timezone.utc)
            received = received.astimezone(timezone.utc)
        except (TypeError, ValueError, OverflowError):
            return None
        plain_parts, html_parts = [], []
        parts = msg.walk() if msg.is_multipart() else [msg]
        for part in parts:
            if part.get_content_maintype() == "multipart":
                continue
            if part.get_content_type() not in {"text/plain", "text/html"}:
                continue
            try:
                content = part.get_payload(decode=True)
                if content is None:
                    continue
                text = content.decode(part.get_content_charset() or "utf-8", errors="replace")
            except (LookupError, UnicodeError, AttributeError):
                continue
            (plain_parts if part.get_content_type() == "text/plain" else html_parts).append(text)
        body = "\n".join(plain_parts).strip()
        if not body and html_parts:
            body = cls._extract_body({"mimeType": "text/html", "body": {"data": base64.urlsafe_b64encode("\n".join(html_parts).encode()).decode()}})
        def decoded_header(value):
            return str(email.header.make_header(decode_header(value or "")))
        return {
            "id": message_id,
            "received_at": received.isoformat(),
            "from": decoded_header(msg.get("From", "Unknown sender")),
            "subject": decoded_header(msg.get("Subject", "(no subject)")),
            "snippet": body[:1000],
            "body": body[:8000],
            "labels": ["INBOX"],
        }

    def _build_message(
        self,
        to: str,
        subject: str,
        body_text: str,
        body_html: Optional[str] = None,
    ) -> MIMEMultipart:
        """Build a MIME email message."""
        msg = MIMEMultipart("alternative")
        msg["To"]      = f"Daily Digest <{to}>" if "<" not in to else to
        msg["Subject"] = subject
        msg.attach(MIMEText(body_text, "plain"))
        if body_html:
            msg.attach(MIMEText(body_html, "html"))
        return msg

    def _encode_message(self, message: MIMEMultipart) -> str:
        """Base64-encode a MIME message for the Gmail API."""
        raw = message.as_bytes()
        return base64.urlsafe_b64encode(raw).decode("utf-8")

    def _get_headers(self) -> dict:
        """Return authorised request headers using the active session token."""
        token = session_manager.get_token()
        return {"Authorization": f"Bearer {token}", "Content-Type": "application/json"}

    def _api_post(self, endpoint: str, payload: dict) -> dict:
        """Make an authorised POST request to the Gmail API."""
        import urllib.request
        url     = f"{self.GMAIL_API_BASE}/{endpoint}"
        data    = json.dumps(payload).encode("utf-8")
        headers = self._get_headers()
        req     = urllib.request.Request(url, data=data, headers=headers, method="POST")
        with urllib.request.urlopen(req, timeout=20) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def _api_get(self, endpoint: str) -> dict:
        """Make an authorised GET request to the Gmail API."""
        import urllib.request
        url     = f"{self.GMAIL_API_BASE}/{endpoint}"
        headers = self._get_headers()
        req     = urllib.request.Request(url, headers=headers, method="GET")
        with urllib.request.urlopen(req, timeout=20) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def _api_delete(self, endpoint: str) -> None:
        """Make an authorised DELETE request to the Gmail API."""
        import urllib.request
        url     = f"{self.GMAIL_API_BASE}/{endpoint}"
        headers = self._get_headers()
        req     = urllib.request.Request(url, headers=headers, method="DELETE")
        with urllib.request.urlopen(req, timeout=20):
            pass


# ── Module-level singleton ────────────────────────────────────────────
gmail = GmailAdapter()

if __name__ == "__main__":
    print(gmail.status())
