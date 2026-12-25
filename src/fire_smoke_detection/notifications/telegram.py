"""Telegram Bot API client using only the Python standard library."""

from __future__ import annotations

import json
import logging
import time
import urllib.error
import urllib.request

LOGGER = logging.getLogger(__name__)


class TelegramSendError(RuntimeError):
    """Raised when Telegram refuses or cannot receive an alert."""


class TelegramNotifier:
    """Send text or JPEG-backed alert messages through the Telegram Bot API."""

    def __init__(
        self,
        bot_token: str,
        chat_id: str,
        *,
        timeout_seconds: float = 10,
        retries: int = 2,
    ) -> None:
        if not bot_token.strip():
            raise ValueError("Telegram bot token cannot be empty")
        if not str(chat_id).strip():
            raise ValueError("Telegram chat ID cannot be empty")
        if timeout_seconds <= 0:
            raise ValueError("Telegram timeout_seconds must be positive")
        if retries < 0:
            raise ValueError("Telegram retries cannot be negative")
        self._bot_token = bot_token
        self._chat_id = str(chat_id)
        self.timeout_seconds = timeout_seconds
        self.retries = retries

    def send_alert(self, text: str, photo_jpeg: bytes | None = None) -> None:
        """Send an alert, falling back to text if a photo send fails."""
        if photo_jpeg:
            try:
                self._request("sendPhoto", photo_jpeg=photo_jpeg, caption=text)
                return
            except TelegramSendError as exc:
                LOGGER.warning("Telegram photo alert failed; trying text alert: %s", exc)
        self._request("sendMessage", text=text)

    def _request(
        self,
        method: str,
        *,
        text: str | None = None,
        photo_jpeg: bytes | None = None,
        caption: str | None = None,
    ) -> None:
        """POST an API request with bounded retries for temporary failures."""
        url = f"https://api.telegram.org/bot{self._bot_token}/{method}"
        if photo_jpeg is None:
            body = json.dumps({"chat_id": self._chat_id, "text": text}).encode("utf-8")
            headers = {"Content-Type": "application/json"}
        else:
            body, headers = self._encode_photo_form(photo_jpeg, caption or "")
        request = urllib.request.Request(url, data=body, headers=headers, method="POST")

        for attempt in range(self.retries + 1):
            try:
                with urllib.request.urlopen(request, timeout=self.timeout_seconds) as response:
                    payload = json.loads(response.read().decode("utf-8"))
                if not payload.get("ok"):
                    raise TelegramSendError(
                        f"Telegram rejected the alert: {payload.get('description', 'unknown error')}"
                    )
                return
            except urllib.error.HTTPError as exc:
                detail = exc.read().decode("utf-8", errors="replace")[:500]
                if exc.code >= 500 and attempt < self.retries:
                    time.sleep(min(0.5 * (2**attempt), 2.0))
                    continue
                raise TelegramSendError(
                    f"Telegram returned HTTP {exc.code}: {detail or exc.reason}"
                ) from None
            except (urllib.error.URLError, TimeoutError, OSError) as exc:
                if attempt < self.retries:
                    time.sleep(min(0.5 * (2**attempt), 2.0))
                    continue
                reason = getattr(exc, "reason", "request timed out or failed")
                raise TelegramSendError(f"Telegram network request failed: {reason}") from None
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise TelegramSendError(f"Telegram returned an unreadable response: {exc}") from None

    def _encode_photo_form(self, photo_jpeg: bytes, caption: str) -> tuple[bytes, dict[str, str]]:
        """Build Telegram's multipart/form-data payload without extra packages."""
        boundary = "----fire-smoke-telegram-boundary"
        chunks = [
            f"--{boundary}\r\nContent-Disposition: form-data; name=\"chat_id\"\r\n\r\n"
            f"{self._chat_id}\r\n".encode("utf-8"),
            f"--{boundary}\r\nContent-Disposition: form-data; name=\"caption\"\r\n\r\n"
            f"{caption}\r\n".encode("utf-8"),
            (
                f"--{boundary}\r\n"
                'Content-Disposition: form-data; name="photo"; filename="detection.jpg"\r\n'
                "Content-Type: image/jpeg\r\n\r\n"
            ).encode("utf-8"),
            photo_jpeg,
            f"\r\n--{boundary}--\r\n".encode("ascii"),
        ]
        return b"".join(chunks), {"Content-Type": f"multipart/form-data; boundary={boundary}"}
