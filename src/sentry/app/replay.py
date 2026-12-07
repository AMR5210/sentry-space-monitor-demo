"""The replay provider of the hosted demo: model clients that answer from RECORDED real answers.

A hosted copy of the page has no claude CLI and no API key, so its "model" is a pair of clients (planner and composer, the same `complete()` interface as the real ones) that look the call up in
`data/replay/manifest.json`: the questions pinned there were answered by the real model, in real runs whose log, run id and sha256 are in the manifest, and the clients hand back those recorded
texts. Everything around the model stays real code: the date parser, the router, the guards, the tools, verify, the corrections and the outbox. So a pinned question reproduces its recorded answer
only if the live tools return the same events as when it was recorded (the key includes the event ids the composer sees); a question that does not match any recording gets the fixed sentence
"Live model is off in this hosted demo". Nothing here calls a model, a network or a login.

How a call is matched (all from the message the graph builds, so the clients need no other state):
  composer, chat   (normalised question, the ids of the events it is shown);
  composer, alert  (trigger event id, time, label, description);
  planner, chat    (normalised question, the windows it is given) and the step number (the numbered lines of <steps_so_far>); the recorded planner texts are returned in order.
`Runtime` (provider "replay") also looks at what the clients matched (`ReplayState`): a request with no match and no guard becomes the fixed sentence, so "anything else" is exact whatever the
router or verify did with it; a request a guard answered in code stays the guard's own fixed reply, because no model is involved there.
"""
from __future__ import annotations

import json
import re
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..config import DATA_DIR
from ..llm import LLMResult

SENTENCE = "Live model is off in this hosted demo"
MANIFEST_PATH = DATA_DIR / "replay" / "manifest.json"
MANIFEST_VERSION = 1
SIDEBAR_TITLE = "REPLAY MODE"
SIDEBAR_TEXT = ("Answers here are recordings of real runs: the live model is off in this hosted demo. A pinned question replays the answer the real model gave when it was recorded (the log, run and date "
                "are shown under each answer); anything else says so. Code still runs for real: the date parser, the guards, the tools, the corrections and the outbox.")

_QUESTION = re.compile(r"<question>(.*?)</question>", re.S)
_WINDOW = re.compile(r"<window>(\S+) to (\S+)</window>")
_EVENTS = re.compile(r"<events>\n(.*?)\n</events>", re.S)
_EVENT_ID = re.compile(r"^\[(E\w+)\]", re.M)
_TRIGGER = re.compile(r"<trigger_event>\s*id: (\S+)\s*time: (\S+)\s*label: (\S+)\s*confidence: (\S+)\s*description: (.*?)\s*</trigger_event>", re.S)
_STEPS = re.compile(r"<steps_so_far>\n(.*?)\n</steps_so_far>", re.S)
_NUMBERED = re.compile(r"^\d+\. ", re.M)


def norm(text: str) -> str:
    """The question as a key: whitespace collapsed, nothing else changed (a different wording is a different question)."""
    return " ".join(str(text).split())


def composer_key(user: str) -> tuple | None:
    """The key of a composer message: ("chat", question, event ids) or ("alert", id, time, label, description); None if it is neither."""
    trig = _TRIGGER.search(user)
    if trig:
        return ("alert", trig.group(1), trig.group(2), trig.group(3), norm(trig.group(5)))
    q = _QUESTION.search(user)
    if not q:
        return None
    block = _EVENTS.search(user)
    ids = tuple(sorted(set(_EVENT_ID.findall(block.group(1))))) if block else ()
    return ("chat", norm(q.group(1)), ids)


def planner_key(user: str) -> tuple[tuple | None, int]:
    """(key, step number) of a planner message: ("chat", question, windows) or ("alert", id, time, label, description), and how many steps have been taken."""
    steps = _STEPS.search(user)
    step = len(_NUMBERED.findall(steps.group(1))) if steps else 0
    trig = _TRIGGER.search(user)
    if trig:
        return ("alert", trig.group(1), trig.group(2), trig.group(3), norm(trig.group(5))), step
    q = _QUESTION.search(user)
    if not q:
        return None, step
    return ("chat", norm(q.group(1)), tuple(_WINDOW.findall(user))), step


def sentence_answer(alert: bool = False, trigger: tuple[str, str] | None = None) -> str:
    """The Answer JSON the clients return for a question no recording matches. For an alert it cites the trigger event (id, time) and proposes nothing: an answer that cites nothing fails verify, and
    a failed alert would fall back to the fail-safe notification, which must not happen for a request nothing answered."""
    evidence = [{"event_id": trigger[0], "time": trigger[1]}] if alert and trigger else []
    return json.dumps({"route": "proactive_alert" if alert else "out_of_scope", "answer": SENTENCE, "evidence": evidence, "confidence": "high", "needs_clarification": None, "proposed_action": None})


def validate(data: dict) -> list[str]:
    """Problems with a manifest (empty list: it is well formed). Every entry names its source log, run id and the sha256 of the source record, so each recorded answer can be traced."""
    problems: list[str] = []
    if data.get("version") != MANIFEST_VERSION:
        problems.append(f"version is not {MANIFEST_VERSION}")
    entries = data.get("entries")
    if not isinstance(entries, list) or not entries:
        return problems + ["no entries"]
    seen: set[str] = set()
    for e in entries:
        eid = e.get("id", "?")
        if eid in seen:
            problems.append(f"{eid}: duplicate id")
        seen.add(eid)
        if e.get("kind") not in ("chat", "alert"):
            problems.append(f"{eid}: kind must be chat or alert")
        for key in ("composer_text", "source", "settings", "recorded", "recorded_seconds", "expected"):
            if e.get(key) in (None, "", {}):
                problems.append(f"{eid}: missing {key}")
        src = e.get("source") or {}
        for key in ("log", "run_id", "record_sha256"):
            if not src.get(key):
                problems.append(f"{eid}: source has no {key}")
        if e.get("kind") == "chat" and not (e.get("composer_key") or {}).get("question"):
            problems.append(f"{eid}: a chat entry needs composer_key.question")
        if e.get("kind") == "alert" and not (e.get("event") or {}).get("id"):
            problems.append(f"{eid}: an alert entry needs the recorded event")
    for g in data.get("guard_examples", []):
        for key in ("question", "expected_text", "source"):
            if not g.get(key):
                problems.append(f"guard example {g.get('id', '?')}: missing {key}")
    return problems


@dataclass
class Manifest:
    data: dict
    chat_composer: dict = field(default_factory=dict)
    chat_planner: dict = field(default_factory=dict)
    alerts: dict = field(default_factory=dict)

    @classmethod
    def load(cls, path: Path | str = MANIFEST_PATH) -> "Manifest":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        problems = validate(data)
        if problems:
            raise ValueError("the replay manifest is not well formed: " + "; ".join(problems))
        m = cls(data)
        for e in data["entries"]:
            if e["kind"] == "chat":
                k = e["composer_key"]
                m.chat_composer[("chat", norm(k["question"]), tuple(sorted(k["event_ids"])))] = e
                if e.get("planner_texts"):
                    pk = e["planner_key"]
                    m.chat_planner[("chat", norm(pk["question"]), tuple(tuple(w) for w in pk["windows"]))] = e
            else:
                ev = e["event"]
                key = ("alert", ev["id"], ev["time"][:16], ev["label"], norm(ev["description"]))
                m.alerts[key] = e
                if e.get("planner_texts"):
                    m.chat_planner[key] = e
        return m

    @property
    def entries(self) -> list[dict]:
        return self.data["entries"]

    def pinned_questions(self) -> list[str]:
        return [e["question"] for e in self.entries if e["kind"] == "chat"]

    def alert_events(self) -> list[dict]:
        return [e for e in self.entries if e["kind"] == "alert"]

    def label(self, entry: dict) -> str:
        """The line shown under an answer that replays `entry`."""
        s, when = entry["source"], str(entry["recorded"])[:10]
        return (f"Replay mode: a recorded answer. Source log {s['log']}, run {s['run_id']}, recorded {when}, took {float(entry['recorded_seconds']):.0f} s when it was recorded. "
                "The live model is off in this hosted demo.")


UNMATCHED_LABEL = f"Replay mode: no recording matches this request. {SENTENCE}."
CODE_LABEL = "Replay mode: answered by code (a guard), no model call: the live model is off in this hosted demo, and no recording is needed for this reply."


class ReplayState:
    """What the clients matched during one request (a browser session has its own Runtime, so one request runs at a time)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._hits: list[tuple[str, dict]] = []

    def hit(self, entry: dict, role: str) -> None:
        with self._lock:
            if (role, entry) not in self._hits:
                self._hits.append((role, entry))

    def take(self) -> list[tuple[str, dict]]:
        with self._lock:
            hits, self._hits = self._hits, []
            return hits

    def clear(self) -> None:
        self.take()


class ReplayClient:
    """A planner or a composer that answers from the manifest. `complete()` has the signature of every other client and never touches a network."""

    name = "replay"
    model = "replay"

    def __init__(self, role: str, manifest: Manifest, state: ReplayState) -> None:
        if role not in ("planner", "composer"):
            raise ValueError("role must be planner or composer")
        self.role, self.manifest, self.state = role, manifest, state
        self.effort = "low" if role == "planner" else ""

    def complete(self, system: str, user: str, *, temperature: float = 0.0, run_id: str = "") -> LLMResult:
        meta = {"replay": True, "role": self.role}
        if self.role == "planner":
            key, step = planner_key(user)
            entry = self.manifest.chat_planner.get(key) if key else None
            texts = (entry or {}).get("planner_texts") or []
            if entry and step < len(texts):
                self.state.hit(entry, "planner")
                return LLMResult(texts[step], 0.0, self.name, self.model, {**meta, "entry": entry["id"]})
            return LLMResult(json.dumps({"action": "done", "args": {}}), 0.0, self.name, self.model, meta)
        key = composer_key(user)
        entry = None
        if key and key[0] == "chat":
            entry = self.manifest.chat_composer.get(key)
        elif key and key[0] == "alert":
            entry = self.manifest.alerts.get(key)
        if entry:
            self.state.hit(entry, "composer")
            return LLMResult(entry["composer_text"], 0.0, self.name, self.model, {**meta, "entry": entry["id"]})
        is_alert = bool(key and key[0] == "alert")
        return LLMResult(sentence_answer(alert=is_alert, trigger=(key[1], key[2]) if is_alert else None), 0.0, self.name, self.model, meta)


def replay_clients(manifest: Manifest | None = None, state: ReplayState | None = None) -> tuple[ReplayClient, ReplayClient, Manifest, ReplayState]:
    """(planner, composer, manifest, state) for the graph."""
    manifest = manifest or Manifest.load()
    state = state or ReplayState()
    return ReplayClient("planner", manifest, state), ReplayClient("composer", manifest, state), manifest, state


def sentence_final(alert: bool = False) -> dict:
    """The `final` dict of a request nothing answered: the same shape `respond` builds, with the fixed sentence."""
    answer = json.loads(sentence_answer(alert))
    return {"answer": answer, "raw": json.dumps(answer), "cited_ids": [], "route": answer["route"], "text": SENTENCE,
            "flags": {"asked_owner": False, "verify_failed": False, "repaired": False, "step_limit_hit": False, "replay": "no recording"}}


def gate(result: Any, hits: list[tuple[str, dict]], manifest: Manifest, *, alert: bool = False) -> dict:
    """Applies the rule after a graph run and returns the `replay` info the page shows: recorded (a recording supplied the composer's answer), code (a guard answered), or unmatched (the fixed
    sentence replaces whatever the code made of a request no recording matches; a planner match alone is not an answer)."""
    final = result.state.get("final")
    guard = ((final or {}).get("flags") or {}).get("guard")
    composed = [entry for role, entry in hits if role == "composer"]
    if composed:
        entry = composed[-1]
        return {"mode": "recorded", "entry": entry["id"], "label": manifest.label(entry), "seconds": entry["recorded_seconds"], "source": entry["source"]}
    if guard:
        return {"mode": "code", "guard": guard, "label": CODE_LABEL}
    result.state["final"] = sentence_final(alert)
    if alert:
        result.state["notified"] = {"decision": "none", "replay": "no recording"}
    return {"mode": "unmatched", "label": UNMATCHED_LABEL}
