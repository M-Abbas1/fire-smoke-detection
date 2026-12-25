"""Small reusable helpers for limiting repeated detection alerts."""

from __future__ import annotations

import logging
import queue
import threading
import time
from collections.abc import Callable

LOGGER = logging.getLogger(__name__)


class CooldownGate:
    """Allow one alert for each event key per cooldown interval."""

    def __init__(self, cooldown_seconds: float) -> None:
        if cooldown_seconds <= 0:
            raise ValueError("cooldown_seconds must be positive")
        self.cooldown_seconds = cooldown_seconds
        self._last_claimed: dict[str, float] = {}

    def claim(self, event_key: str) -> bool:
        """Claim an alert slot if this key is outside its cooldown interval."""
        now = time.monotonic()
        previous = self._last_claimed.get(event_key)
        if previous is not None and now - previous < self.cooldown_seconds:
            return False
        self._last_claimed[event_key] = now
        return True


class NotificationWorker:
    """Send alerts in a background thread so API delays do not pause inference."""

    def __init__(
        self,
        send_alert: Callable[[str, bytes | None], None],
        queue_size: int = 8,
    ) -> None:
        if queue_size <= 0:
            raise ValueError("queue_size must be positive")
        self._send_alert = send_alert
        self._queue: queue.Queue[tuple[str, bytes | None] | None] = queue.Queue(queue_size)
        self._thread = threading.Thread(target=self._run, name="telegram-alerts", daemon=True)
        self._thread.start()

    def submit(self, text: str, photo_jpeg: bytes | None = None) -> bool:
        """Queue an alert without waiting for a network response."""
        try:
            self._queue.put_nowait((text, photo_jpeg))
            return True
        except queue.Full:
            LOGGER.warning("Telegram alert queue is full; dropping this alert")
            return False

    def close(self) -> None:
        """Ask the worker to stop and wait briefly for its current request."""
        try:
            self._queue.put_nowait(None)
        except queue.Full:
            LOGGER.warning("Telegram alert queue is full while shutting down")
            return
        self._thread.join(timeout=1.0)

    def _run(self) -> None:
        while True:
            item = self._queue.get()
            if item is None:
                return
            try:
                self._send_alert(item[0], item[1])
            except Exception:
                LOGGER.exception("Telegram alert delivery failed")
