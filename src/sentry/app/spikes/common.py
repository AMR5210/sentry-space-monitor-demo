"""Shared by both platform spikes (LangGraph and CrewAI Flows): a scripted stub model, a tiny retrieval over made-up events, the real verify
step, and the scenarios both implementations must reproduce. Only the orchestration code differs between the spikes; this file is not counted
in their line counts. No real model is called."""
from __future__ import annotations

import json
from datetime import datetime

from ..verify import repair_note, safe_answer, verify
from ...schemas import Event, Label

NOW = datetime(2026, 10, 20, 8, 30)
EVENTS = [
    Event(id="E0001", timestamp=datetime(2026, 10, 19, 9, 5), description="A courier van stops outside and leaves a package.", label=Label.routine, confidence=0.9),
    Event(id="E0002", timestamp=datetime(2026, 10, 19, 14, 10), description="A person tries the back door handle, then leaves.", label=Label.notable, confidence=0.7),
]


def _answer(route="ask_activity", text="A courier came at 09:05.", cited=("E0001",), action=None) -> str:
    times = {e.id: e.timestamp.strftime("%Y-%m-%dT%H:%M") for e in EVENTS}
    return json.dumps({"route": route, "answer": text, "evidence": [{"event_id": i, "time": times.get(i, "2026-10-19T09:05")} for i in cited],
                       "confidence": "medium", "needs_clarification": None, "proposed_action": action})


GOOD = _answer()
INVENTED = _answer(cited=("E0099",))
BANNED = _answer(text="A suspicious person came at 09:05.")
TEACH = _answer("teach", "I can note that once you confirm it.", (), "save_correction")

# name -> (question, scripted drafts, the human's decision when one is asked for: True approve, False reject, None not asked)
SCENARIOS = {
    "good": ("What happened on Monday, October 19th?", [GOOD], None),
    "repair": ("What happened on Monday, October 19th?", [INVENTED, GOOD], None),
    "safe": ("What happened on Monday, October 19th?", [INVENTED, BANNED], None),
    "teach_approve": ("That was our cleaner, stop flagging it.", [TEACH], True),
    "teach_reject": ("That was our cleaner, stop flagging it.", [TEACH], False),
}


class StubModel:
    """Answers from a script, in order; counts its calls."""

    def __init__(self, drafts: list[str]) -> None:
        self.drafts, self.calls = list(drafts), 0

    def complete(self, prompt: str) -> str:
        self.calls += 1
        return self.drafts[self.calls - 1]


def retrieve(question: str) -> list[Event]:
    return list(EVENTS)


def write_draft(model: StubModel, question: str, events: list[Event], violations: list[str] | None = None) -> str:
    prompt = question + "".join(f"\n[{e.id}] {e.description}" for e in events)
    return model.complete(prompt + (repair_note("", [type("V", (), {"message": v})() for v in violations]) if violations else ""))


def check(draft: str, events: list[Event]) -> list[str]:
    """The hard violations of the real verify step, as messages."""
    return [v.message for v in verify(draft, mode="chat", shown=events, now=NOW).hard]


def needs_confirmation(draft: str) -> bool:
    return '"proposed_action": "save_correction"' in draft


def fallback(question: str) -> str:
    return safe_answer("chat")


def summary(draft: str, *, repaired: bool, failed: bool, human: str | None, model_calls: int) -> dict:
    return {"answer": json.loads(draft)["answer"], "repaired": repaired, "verify_failed": failed, "human": human, "model_calls": model_calls}
