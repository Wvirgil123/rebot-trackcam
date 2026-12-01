"""Thread-safe event ring buffer for Web UI status and safety logs."""

from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import asdict, dataclass


@dataclass
class LogEntry:
    id: int
    ts: float
    level: str  # info | warn | error
    message: str


class EventLog:
    def __init__(self, maxlen: int = 80) -> None:
        self._lock = threading.Lock()
        self._items: deque[LogEntry] = deque(maxlen=maxlen)
        self._next_id = 1
        self._last_msg_ts: dict[str, float] = {}

    def add(self, message: str, level: str = "info", dedup_s: float = 0.0) -> None:
        now = time.time()
        with self._lock:
            if dedup_s > 0.0:
                prev = self._last_msg_ts.get(message)
                if prev is not None and (now - prev) < dedup_s:
                    return
                self._last_msg_ts[message] = now
            self._items.append(LogEntry(id=self._next_id, ts=now, level=level, message=message))
            self._next_id += 1

    def list_recent(self, limit: int = 30) -> list[dict]:
        with self._lock:
            items = list(self._items)[-limit:]
        return [asdict(item) for item in items]
