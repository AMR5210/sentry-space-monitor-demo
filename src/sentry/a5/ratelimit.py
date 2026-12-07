"""Pause and resume on a rate-limit or usage-limit error, never shrink the work.

`PausingClient` wraps any client with `.complete(system, user, *, temperature, run_id)`. When a call fails with a rate-limit or usage-limit message it waits
(a shared pause, so the other workers do not hammer the service), logs the pause to a JSONL file (time, item, error excerpt, wait) and retries the SAME call.
Every other error passes through unchanged. If the limit lasts longer than `max_total_wait_s` the call raises `RateLimitStop`: the batches are resumable
(items already in the log are skipped by run id), so stopping never changes what was planned to run.
"""
from __future__ import annotations

import json
import re
import threading
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Callable

from ..llm import LLMAuthError

PATTERNS = ("rate limit", "rate_limit", "ratelimit", "429", "usage limit", "usage_limit", "limit reached", "limit will reset", "too many requests", "overloaded", "try again later", "quota",
            "session limit", "weekly limit", "hit your limit", "you've hit your", "you’ve hit your")  # the last five: the Claude CLI's own wording ("You've hit your session limit · resets 9:50pm"), missed by the first version
WAITS_S = (60.0, 120.0, 300.0, 600.0, 900.0)
_RESET = re.compile(r"resets?\s+(?:at\s+)?(\d{1,2})(?::(\d{2}))?\s*([ap])\.?m", re.I)


def seconds_until_reset(message: str, now: datetime | None = None, margin_s: float = 90.0) -> float | None:
    """Seconds until the reset time a limit message names ("resets 9:50pm", in the machine's local time), plus a margin; None when the message names none."""
    m = _RESET.search(str(message))
    if not m:
        return None
    now = now or datetime.now()
    hour = int(m.group(1)) % 12 + (12 if m.group(3).lower() == "p" else 0)
    target = now.replace(hour=hour, minute=int(m.group(2) or 0), second=0, microsecond=0)
    if target <= now:
        target += timedelta(days=1)
    return (target - now).total_seconds() + margin_s


class RateLimitStop(LLMAuthError):
    """The limit lasted longer than the allowed total wait: stop the batch; run it again later and it resumes.

    It subclasses LLMAuthError on purpose: `complete_with_retries` and the graph runners already re-raise that immediately ("retrying will not help"), so the stop reaches the batch runner
    instead of being retried three times and turned into error records. The batch runner catches RateLimitStop before LLMAuthError."""


def is_rate_limit(error: BaseException | str) -> bool:
    text = str(error).lower()
    return any(p in text for p in PATTERNS)


class PausingClient:
    def __init__(self, client: Any, log_path: Path | str | None = None, *, waits: tuple[float, ...] = WAITS_S, max_total_wait_s: float = 6 * 3600,
                 sleep: Callable[[float], None] = time.sleep, clock: Callable[[], float] = time.monotonic) -> None:
        self._client = client
        self.name = getattr(client, "name", "client")
        self.model = getattr(client, "model", "")
        self.log_path = Path(log_path) if log_path else None
        self.waits, self.max_total_wait_s = waits, max_total_wait_s
        self._sleep, self._clock = sleep, clock
        self._lock = threading.Lock()
        self._until = 0.0
        self.pauses = 0

    def __getattr__(self, item: str) -> Any:  # effort, timeout_s, ...: the graph reads them off its client
        if item.startswith("_"):
            raise AttributeError(item)
        return getattr(self._client, item)

    def _log(self, record: dict) -> None:
        if not self.log_path:
            return
        with self._lock:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            with self.log_path.open("a", encoding="utf-8", newline="\n") as fh:
                fh.write(json.dumps(record, ensure_ascii=False) + "\n")

    def _wait_if_paused(self) -> None:
        with self._lock:
            remaining = self._until - self._clock()
        if remaining > 0:
            self._sleep(remaining)

    def complete(self, system: str, user: str, *, temperature: float = 0.0, run_id: str = ""):
        waited, attempt = 0.0, 0
        while True:
            self._wait_if_paused()
            try:
                return self._client.complete(system, user, temperature=temperature, run_id=run_id)
            except Exception as exc:
                if not is_rate_limit(exc):
                    raise
                wait = self.waits[min(attempt, len(self.waits) - 1)]
                named = seconds_until_reset(str(exc))
                if named is not None:
                    wait = max(wait, named)  # the message says when the limit resets: wait until then (plus a margin) instead of polling
                if waited + wait > self.max_total_wait_s:
                    self._log({"time": datetime.now().isoformat(timespec="seconds"), "item": run_id, "event": "stop", "error": str(exc)[:200], "waited_s": waited})
                    raise RateLimitStop(f"rate limit persisted for {waited:.0f} s on {run_id}: stop and resume later") from exc
                with self._lock:
                    self._until = max(self._until, self._clock() + wait)
                    self.pauses += 1
                self._log({"time": datetime.now().isoformat(timespec="seconds"), "item": run_id, "event": "pause", "error": str(exc)[:200], "wait_s": wait, "attempt": attempt + 1})
                waited += wait
                attempt += 1
