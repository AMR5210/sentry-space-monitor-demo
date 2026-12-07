"""An append-only audit log of what happens in the app: timestamp, session id, role, action, tool, scrubbed arguments, status, and a hash chain.

Append only means: the class has no way to change or remove a record, the file is only ever opened in append mode, and every record carries the hash of the previous one, so an edited, removed
or reordered line is detected by `verify` (tamper-evident, not tamper-proof: someone who can rewrite the whole file can recompute the chain).

No personal data: a session id is a random token; every free-text argument (the chat question, a search query derived from it, a notification message, an event description, a correction pattern)
is stored as its length and a short hash, never as text; the remaining arguments (ids, times, counts, role names, a schedule) are capped at 200 characters and scrubbed of e-mail addresses and
phone numbers; nothing about the browser, the address or a name is recorded. The content itself stays where the app keeps it (the event log, the memory file), not in the audit log.
"""
from __future__ import annotations

import contextvars
import hashlib
import json
import os
import re
import threading
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Iterator

GENESIS = "0" * 64
ARG_LIMIT = 200
FIELDS = ("seq", "ts", "session_id", "role", "action", "tool", "args", "status", "prev", "hash")
EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
PHONE = re.compile(r"(?<![\w-])(?:\+\d{1,3}[\s.-]?)?(?:\(\d{2,4}\)|\d{2,4})[\s.-]\d{3,4}[\s.-]\d{3,4}(?![\w-])")  # 555-123-4567, (555) 123-4567, +1 555 123 4567; not 2026-10-19 or E0856
FREE_TEXT_KEYS = ("question", "query", "message", "description", "pattern")  # typed by a person or derived from what they typed: length and hash only

_context: contextvars.ContextVar[tuple[str, str | None]] = contextvars.ContextVar("audit_context", default=("system", None))


def scrub_text(text: str, limit: int = ARG_LIMIT) -> str:
    return PHONE.sub("[phone]", EMAIL.sub("[email]", str(text)))[:limit]


def hash_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]


def scrub_args(args: dict[str, Any] | None) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in (args or {}).items():
        if key in FREE_TEXT_KEYS:
            out[key] = {"len": len(str(value)), "sha": hash_text(str(value))}
        elif isinstance(value, (int, float, bool)) or value is None:
            out[key] = value
        elif isinstance(value, str):
            out[key] = scrub_text(value)
        else:
            out[key] = scrub_text(json.dumps(value, ensure_ascii=False, default=str))
    return out


def _digest(record: dict) -> str:
    body = {k: record[k] for k in FIELDS if k != "hash"}
    return hashlib.sha256(json.dumps(body, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()


class AuditLog:
    def __init__(self, path: Path | str) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    # ----- writing: the only thing this class can do to the file ---------------------------------------------------
    def _tail(self) -> tuple[int, str]:
        if not self.path.exists() or self.path.stat().st_size == 0:
            return 0, GENESIS
        with self.path.open("rb") as fh:
            fh.seek(max(0, self.path.stat().st_size - 8192))
            lines = [line for line in fh.read().splitlines() if line.strip()]
        last = json.loads(lines[-1])
        return last["seq"], last["hash"]

    def append(self, action: str, *, role: str | None = None, session_id: str | None = None, tool: str | None = None, args: dict | None = None, status: str = "ok") -> dict:
        ctx_role, ctx_session = _context.get()
        with self._lock:
            seq, prev = self._tail()
            record = {"seq": seq + 1, "ts": datetime.now().isoformat(timespec="milliseconds"), "session_id": session_id or ctx_session, "role": role or ctx_role, "action": action, "tool": tool,
                      "args": scrub_args(args), "status": status, "prev": prev}
            record["hash"] = _digest(record)
            with self.path.open("a", encoding="utf-8", newline="\n") as fh:  # append mode only
                fh.write(json.dumps(record, ensure_ascii=False) + "\n")
                fh.flush()
                os.fsync(fh.fileno())
        return record

    @contextmanager
    def context(self, role: str, session_id: str | None = None) -> Iterator[None]:
        """The role and session that tool calls made inside the block are attributed to."""
        token = _context.set((str(getattr(role, "value", role)), session_id))
        try:
            yield
        finally:
            _context.reset(token)

    # ----- reading ---------------------------------------------------------------------------------------------------
    def records(self) -> list[dict]:
        if not self.path.exists():
            return []
        return [json.loads(line) for line in self.path.read_text(encoding="utf-8").splitlines() if line.strip()]

    def verify(self) -> tuple[bool, str]:
        """(True, "ok") when the chain is intact: consecutive sequence numbers, each record's hash recomputes, each `prev` is the previous hash. Otherwise (False, what is wrong, where)."""
        prev, seq = GENESIS, 0
        for n, line in enumerate((x for x in self.path.read_text(encoding="utf-8").splitlines() if x.strip()) if self.path.exists() else [], start=1):
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                return False, f"line {n} is not valid JSON"
            if set(r) != set(FIELDS):
                return False, f"line {n} has unexpected fields {sorted(set(r) ^ set(FIELDS))}"
            if r["seq"] != seq + 1:
                return False, f"line {n}: sequence {r['seq']} after {seq} (a record was removed or reordered)"
            if r["prev"] != prev:
                return False, f"line {n}: the previous-hash link is broken"
            if _digest(r) != r["hash"]:
                return False, f"line {n}: the record was edited"
            prev, seq = r["hash"], r["seq"]
        return True, "ok"

    def session_start(self, role: str, session_id: str) -> dict:
        return self.append("session_start", role=role, session_id=session_id)


class AuditedToolbox:
    """Wraps a toolbox (Local, Mcp or Fallback): every call is logged once with the role and session of the current context, except the tools named in `skip` (the UI's own refresh of
    the corrections list is not an action of the user). Unknown attributes (names, counts, close) pass through."""

    def __init__(self, inner: Any, audit: AuditLog, skip: tuple[str, ...] = ()) -> None:
        self._inner, self._audit, self._skip = inner, audit, tuple(skip)

    def __getattr__(self, item: str) -> Any:
        if item.startswith("_"):
            raise AttributeError(item)
        return getattr(self._inner, item)

    def call(self, name: str, args: dict | None = None, **kw: Any):
        result = self._inner.call(name, args, **kw)
        if name not in self._skip:
            status = "ok" if result.ok else ("blocked" if getattr(result, "transport", "") == "blocked" else "error")
            self._audit.append("tool_call", tool=name, args=args, status=status)
        return result
