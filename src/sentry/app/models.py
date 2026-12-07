"""Models for the graph: a planner (low effort) and a composer (default effort) from the existing claude_cli provider, a scripted model for
tests, and the parser for the planner's JSON actions."""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence

from ..llm import ClaudeCliClient, LLMClient, LLMResult, MockClient
from .tools import TOOL_DOCS

PLAN_PROMPTS = {"plan_v1": Path(__file__).with_name("prompts") / "plan_v1.txt", "plan_v2": Path(__file__).with_name("prompts") / "plan_v2.txt"}
PLAN_PROMPT_PATH = PLAN_PROMPTS["plan_v1"]  # the default version
PLAN_PROMPT_VERSION = "plan_v1"


def plan_system_prompt(allowed: Sequence[str], version: str = PLAN_PROMPT_VERSION) -> str:
    """The planner prompt of one version with the tool documentation of the tools this flow may call."""
    if version not in PLAN_PROMPTS:
        raise ValueError(f"unknown planner prompt {version!r}; known: {', '.join(PLAN_PROMPTS)}")
    docs = "\n".join(f"- {TOOL_DOCS[name]}" for name in allowed if name in TOOL_DOCS)
    docs += '\n- done: say this when you need no further call (args {}).'
    return PLAN_PROMPTS[version].read_text(encoding="utf-8").replace("{{TOOLS}}", docs).strip()


class ActionError(ValueError):
    """The planner output is not a usable action."""


@dataclass(frozen=True)
class Action:
    name: str  # a tool name or "done"
    args: dict[str, Any] = field(default_factory=dict)


def parse_action(text: str) -> Action:
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end <= start:
        raise ActionError("no JSON object in the output")
    try:
        data = json.loads(text[start : end + 1])
    except json.JSONDecodeError as exc:
        raise ActionError(f"not valid JSON: {exc.msg}") from exc
    if not isinstance(data, dict) or not isinstance(data.get("action"), str) or not data["action"].strip():
        raise ActionError('the object has no "action" text')
    args = data.get("args", {})
    if args is None:
        args = {}
    if not isinstance(args, dict):
        raise ActionError('"args" must be an object')
    return Action(data["action"].strip(), args)


class ScriptedModel:
    """A model for tests that answers from a script. Entries are strings or callables (system, user) -> str; a callable instead of a
    list answers every call. Running out of entries is an error, so a test never silently gets an empty answer."""

    name = "scripted"
    model = "scripted-1"
    effort = ""

    def __init__(self, script: Sequence[str | Callable[[str, str], str]] | Callable[[str, str], str]) -> None:
        self._script = script
        self._index = 0
        self.calls: list[tuple[str, str]] = []

    def complete(self, system: str, user: str, *, temperature: float = 0.0, run_id: str = "") -> LLMResult:
        self.calls.append((system, user))
        if callable(self._script):
            text = self._script(system, user)
        else:
            if self._index >= len(self._script):
                raise RuntimeError(f"the scripted model ran out of answers (call {len(self.calls)})")
            entry = self._script[self._index]
            self._index += 1
            text = entry(system, user) if callable(entry) else entry
        return LLMResult(text, 0.001, self.name, self.model, {})


def make_clients(provider: str, model: str = "", *, planner_effort: str = "low", composer_effort: str = "") -> tuple[LLMClient, LLMClient]:
    """(planner, composer). With claude_cli these are two clients on the same model that differ only in --effort."""
    if provider == "claude_cli":
        return ClaudeCliClient(model, effort=planner_effort), ClaudeCliClient(model, effort=composer_effort)
    if provider == "mock":
        return MockClient(), MockClient()  # plumbing only: its outputs are never planner actions
    raise ValueError(f"the app supports the claude_cli provider (and mock for plumbing); got {provider!r}")


def timed(fn: Callable[[], Any]) -> tuple[Any, float]:
    t0 = time.perf_counter()
    out = fn()
    return out, time.perf_counter() - t0
