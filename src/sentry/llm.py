"""Provider-agnostic LLM client.

Providers:
- "mock": offline, plumbing tests only.
- "claude_cli": runs the official `claude` CLI in print mode on your Claude plan
  login. No API key or API account. Temperature cannot be set.
- "anthropic": optional API client (needs the SDK, an API key and SENTRY_MODEL).
  Not run yet.
To add another provider, write a class with the same `complete` signature and
register it in `get_client`.
"""
from __future__ import annotations

import atexit
import hashlib
import json
import os
import random
import re
import shutil
import subprocess
import tempfile
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

from .config import Settings

# Providers where the temperature argument is ignored (the harness runs one value).
NO_TEMPERATURE_PROVIDERS = {"claude_cli"}


class LLMAuthError(RuntimeError):
    """Login or key problem. Retrying will not help."""


@dataclass
class LLMResult:
    text: str
    latency_s: float
    provider: str
    model: str
    meta: dict = field(default_factory=dict)


class LLMClient(Protocol):
    name: str

    def complete(self, system: str, user: str, *, temperature: float = 0.0, run_id: str = "") -> LLMResult: ...


_EVENT_LINE = re.compile(r"^\[(E\d+)\]\s+(\S+)", re.M)
_QUESTION = re.compile(r"<question>(.*?)</question>", re.S)
_TRIGGER = re.compile(r"<trigger_event>\s*id: (E\d+)\s*time: (\S+)\s*label: (\S+)", re.S)


def _mock_route(question: str) -> str:
    q = question.lower()
    if any(k in q for k in ("weather", "joke", "stock price")):
        return "out_of_scope"
    if "don't flag" in q or "dont flag" in q or "that was my" in q:
        return "teach"
    if any(k in q for k in ("unusual", "weird", "anomal")):
        return "anomaly_review"
    if "closer look" in q or "what happened around" in q:
        return "deep_look"
    if "alert me" in q:
        return "alert_rule"
    return "ask_activity"


class MockClient:
    """Deterministic fake model. It tests the harness plumbing ONLY.

    Its outputs do not reflect real model behavior, so never report its numbers.
    """

    name = "mock"
    model = "mock-1"

    def complete(self, system: str, user: str, *, temperature: float = 0.0, run_id: str = "") -> LLMResult:
        t0 = time.perf_counter()
        trigger = _TRIGGER.search(user)
        if trigger:  # event-triggered input: alert only on alert-worthy events
            event_id, stamp, label = trigger.groups()
            notify = label == "alert-worthy"
            payload = {
                "route": "proactive_alert",
                "answer": f"Alert: event {event_id} was recorded." if notify else f"Logged event {event_id}.",
                "evidence": [{"event_id": event_id, "time": stamp}],
                "confidence": "medium",
                "needs_clarification": None,
                "proposed_action": "notify" if notify else None,
            }
            return LLMResult(json.dumps(payload), time.perf_counter() - t0, self.name, self.model)
        match = _QUESTION.search(user)
        question = match.group(1).strip() if match else ""
        route = _mock_route(question)
        events = _EVENT_LINE.findall(user)
        evidence = [{"event_id": eid, "time": ts} for eid, ts in events[:2]]
        if temperature > 0 and evidence and random.Random(run_id).random() < 0.3:
            evidence = evidence[:1]
        payload = {
            "route": route,
            "answer": (
                f"I found {len(events)} recorded events in the period you asked about."
                if events
                else "Nothing was recorded in that period."
            ),
            "evidence": evidence,
            "confidence": "medium",
            "needs_clarification": "Which time range do you mean?" if "earlier" in question.lower() else None,
            "proposed_action": "save_correction" if route == "teach" else None,
        }
        return LLMResult(json.dumps(payload), time.perf_counter() - t0, self.name, self.model)


def _clean_env() -> dict[str, str]:
    """Child environment without API credentials, so the CLI uses your plan login."""
    return {k: v for k, v in os.environ.items() if k not in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN")}


def parse_cli_output(stdout: str, returncode: int, stderr: str = "") -> tuple[str, dict]:
    """Turn `claude -p --output-format json` output into (text, metadata)."""
    try:
        data = json.loads(stdout)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"claude CLI returned non-JSON output (exit {returncode}): {(stderr or stdout)[:300]}") from exc
    if data.get("is_error") or returncode != 0:
        message = str(data.get("result") or stderr[:300] or "unknown error")
        lowered = message.lower()
        if any(k in lowered for k in ("authenticate", "expired", "log in", "login", "oauth")):
            raise LLMAuthError(f"{message}. Run `claude auth login` in a terminal, then try again.")
        raise RuntimeError(f"claude CLI error: {message}")
    meta = {k: data.get(k) for k in ("session_id", "total_cost_usd", "duration_ms", "usage", "modelUsage")}
    return str(data.get("result", "")), meta


class ClaudeCliClient:
    """Calls the official `claude` CLI in print mode, one fresh session per call.

    Each call replaces Claude Code's default system prompt with yours, turns all tools
    off, loads no settings, memory or MCP servers (--safe-mode), and runs in an empty
    temp folder. It does not use --bare, because bare mode skips the plan login.
    Temperature is ignored: the CLI has no option for it. Usage counts against your
    plan limits, so keep the test matrix small.
    """

    name = "claude_cli"

    def __init__(self, model: str = "", timeout_s: int = 180, claude_bin: str | None = None, effort: str = "") -> None:
        self.model = model
        self.effort = effort
        self.timeout_s = timeout_s
        self.claude_bin = claude_bin or os.environ.get("SENTRY_CLAUDE_BIN") or shutil.which("claude")
        if not self.claude_bin:
            raise RuntimeError("Claude Code CLI not found. Install it, or set SENTRY_CLAUDE_BIN to its path.")
        self._workdir = Path(tempfile.mkdtemp(prefix="sentry_cli_"))
        self._file_lock = threading.Lock()  # complete() may be called from several harness workers
        atexit.register(shutil.rmtree, self._workdir, ignore_errors=True)

    def build_command(self, system_file: Path) -> list[str]:
        cmd = [
            self.claude_bin,
            "-p",
            "--safe-mode",
            "--system-prompt-file",
            str(system_file),
            "--tools",
            "",
            "--no-session-persistence",
            "--output-format",
            "json",
        ]
        if self.model:
            cmd += ["--model", self.model]
        if self.effort:
            cmd += ["--effort", self.effort]
        return cmd

    def _system_file(self, system: str) -> Path:
        digest = hashlib.sha1(system.encode("utf-8")).hexdigest()[:12]
        path = self._workdir / f"system_{digest}.txt"
        with self._file_lock:  # another worker must not read a half-written prompt file
            if not path.exists():
                path.write_text(system, encoding="utf-8")
        return path

    def complete(self, system: str, user: str, *, temperature: float = 0.0, run_id: str = "") -> LLMResult:
        cmd = self.build_command(self._system_file(system))
        t0 = time.perf_counter()
        try:
            proc = subprocess.run(
                cmd,
                input=user,
                text=True,
                encoding="utf-8",
                capture_output=True,
                cwd=self._workdir,
                env=_clean_env(),
                timeout=self.timeout_s,
            )
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError(f"claude CLI timed out after {self.timeout_s}s") from exc
        latency = time.perf_counter() - t0
        text, meta = parse_cli_output(proc.stdout, proc.returncode, proc.stderr)
        model = next(iter(meta.get("modelUsage") or {}), self.model or "claude-default")
        return LLMResult(text, latency, self.name, model, meta)


class AnthropicClient:
    name = "anthropic"

    def __init__(self, model: str, max_tokens: int) -> None:
        if not model:
            raise ValueError("Set SENTRY_MODEL (a model id) when SENTRY_PROVIDER=anthropic")
        try:
            import anthropic
        except ImportError as exc:
            raise RuntimeError('Install the SDK first: pip install -e ".[anthropic]"') from exc
        self._client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY
        self.model = model
        self.max_tokens = max_tokens

    def complete(self, system: str, user: str, *, temperature: float = 0.0, run_id: str = "") -> LLMResult:
        t0 = time.perf_counter()
        msg = self._client.messages.create(
            model=self.model,
            max_tokens=self.max_tokens,
            temperature=temperature,
            system=system,
            messages=[{"role": "user", "content": user}],
        )
        text = "".join(block.text for block in msg.content if getattr(block, "type", "") == "text")
        return LLMResult(text, time.perf_counter() - t0, self.name, self.model)


def get_client(provider: str, settings: Settings) -> LLMClient:
    if provider == "mock":
        return MockClient()
    if provider == "claude_cli":
        return ClaudeCliClient(settings.model, effort=settings.effort)
    if provider == "anthropic":
        return AnthropicClient(settings.model, settings.max_tokens)
    raise ValueError(f"Unknown provider '{provider}'. Add a client for it in src/sentry/llm.py")


def complete_with_retries(
    client: LLMClient,
    system: str,
    user: str,
    *,
    temperature: float,
    run_id: str,
    attempts: int = 3,
    backoff: float = 2.0,
) -> LLMResult:
    last: Exception | None = None
    for i in range(attempts):
        try:
            return client.complete(system, user, temperature=temperature, run_id=run_id)
        except LLMAuthError:
            raise  # retrying will not fix a login or key problem
        except Exception as exc:  # network or provider errors
            last = exc
            time.sleep(backoff * (i + 1))
    raise RuntimeError(f"LLM call failed after {attempts} attempts: {last}") from last
