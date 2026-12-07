"""A stub planner and composer so the UI and its tests run offline. They are deterministic rules, NOT a language model: they exist to
exercise the graph (tool calls, verify, the human step, alerts) and are labelled "stub" wherever they are shown. Never report their output."""
from __future__ import annotations

import json
import re

from ..llm import LLMResult

_WINDOW = re.compile(r"<window>(\S+) to (\S+)</window>")
_QUESTION = re.compile(r"<question>(.*?)</question>", re.S)
_TRIGGER = re.compile(r"<trigger_event>\s*id: (\S+)\s*time: (\S+)\s*label: (\S+)", re.S)
_LINE = re.compile(r"^\[(E\w+)\] (\S+) \| (\S+) \(\S+\) \| (.*?)( \[explained by owner correction: \w+\])?$", re.M)
_TOPICS = {"courier": ("courier", "package", "delivery"), "vehicle": ("vehicle",), "back door": ("back door",), "window": ("window",), "customer": ("customer",)}


class DemoPlanner:
    name, model, effort = "stub", "stub-planner", "low"

    def complete(self, system: str, user: str, *, temperature: float = 0.0, run_id: str = "") -> LLMResult:
        if "(none yet)" not in user:
            action = {"action": "done", "args": {}}
        else:
            window = _WINDOW.search(user)
            question = (_QUESTION.search(user) or [None, ""])[1]
            if re.search(r"stop flagging|don.?t flag", question, re.I) and "cleaner" in question.lower():
                action = {"action": "propose_correction", "args": {"pattern": "cleaning supplies", "role": "cleaner", "when": "Saturday 06:00 to 07:00"}}
            else:
                action = {"action": "search_events", "args": {"query": question or "recent events", "start": window[1], "end": window[2]}} if window else {"action": "done", "args": {}}
        return LLMResult(json.dumps(action), 0.001, self.name, self.model, {})


class DemoComposer:
    name, model, effort = "stub", "stub-composer", ""

    def complete(self, system: str, user: str, *, temperature: float = 0.0, run_id: str = "") -> LLMResult:
        return LLMResult(json.dumps(self._answer(user)), 0.001, self.name, self.model, {})

    def _answer(self, user: str) -> dict:
        trigger = _TRIGGER.search(user)
        if trigger:
            eid, stamp, label = trigger.groups()
            notify = label == "alert-worthy"
            return {"route": "proactive_alert", "answer": f"Event {eid} was recorded at {stamp[11:16]}." if notify else f"Logged event {eid}.",
                    "evidence": [{"event_id": eid, "time": stamp[:16]}], "confidence": "medium", "needs_clarification": None, "proposed_action": "notify" if notify else None}
        question = (_QUESTION.search(user) or [None, ""])[1]
        q = question.lower()
        if re.search(r"stop flagging|don.?t flag", q):
            return {"route": "teach", "answer": "I can note that once you confirm it.", "evidence": [], "confidence": "medium", "needs_clarification": None,
                    "proposed_action": "save_correction"}
        lines = [m for m in _LINE.finditer(user)]
        usable = [m for m in lines if not m[5]]  # never report an event an owner correction explains
        if any(w in q for w in ("unusual", "strange", "odd", "weird")):
            picked = [m for m in usable if m[3] in ("notable", "alert-worthy")]
            route = "anomaly_review"
        else:
            words = [w for key, ws in _TOPICS.items() if key in q for w in ws]
            picked = [m for m in usable if not words or any(w in m[4].lower() for w in words)]
            route = "ask_activity"
        picked = picked[:5]
        text = (f"I found {len(picked)} matching event(s), the first at {picked[0][2][11:16]}." if picked else "Nothing matching was recorded in that period.")
        return {"route": route, "answer": text, "evidence": [{"event_id": m[1], "time": m[2]} for m in picked], "confidence": "medium", "needs_clarification": None,
                "proposed_action": None}
