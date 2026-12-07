"""The application service behind the React front end (`landing/`): everything the Streamlit page does, as plain Python that returns JSON-ready dicts. No Streamlit and no HTTP here (`api.py` is the thin
HTTP layer), so every rule can be tested without a browser or a server.

It adds no behaviour of its own to the app. It calls `Runtime` (unchanged) exactly as `ui.py` does, in the same order: authorise, small talk answered by code, a greeting in front of a real question passes
the rest on, `rt.ask`, a pending correction or a failure message. The display rules are the ones in `answer_view.py` and `smalltalk.py`, so the React page and the Streamlit page lay an answer out the same
way. The role is whatever the client says (there is no authentication, as in the Streamlit app: the permission table in `roles.py` is enforced here, but it is a model, not a security boundary).

Pieces: `RuntimeHub` (one shared Runtime for the live and stub providers, one per browser session in replay mode, each with a lock so the tool servers see one graph call at a time), `Jobs` (slow calls run
in a worker thread and are polled: a live answer takes 40 to 60 s, an alert two minutes or more), `Session` (the chat, the pending correction and the last alert of one browser session, in memory) and
`Service` (the operations the API exposes).
"""
from __future__ import annotations

import os
import tempfile
import threading
import time
import uuid
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Callable

from ..config import ROOT
from ..memory import ROLES
from . import answer_view as av
from . import replay as replay_mod
from . import smalltalk
from .roles import PermissionDenied, as_role, can
from .runtime import ROLE_LINE, Runtime, UiConfig, config_from_env, correction_message, follow_up_question, status_text, trace_rows

MAX_QUESTION = 2000  # characters
MAX_DESCRIPTION = 1000
LABELS = ["routine", "notable", "alert-worthy"]
CORRECTION_DEFAULTS = {"pattern": "cleaning supplies", "role": "cleaner", "when": "Saturday 06:00 to 07:00"}  # the Streamlit form's own defaults
PENDING_TEXT = "I can record that correction, but it has no effect until the owner confirms it below."
MODE_NOTES = {
    "live": "A real language model answers (through the claude CLI). Alerts can take two minutes or more.",
    "stub": "A rule-based stand-in, not a language model: it exists to exercise the app offline.",
    "replay": replay_mod.SIDEBAR_TEXT,
}


class ServiceError(Exception):
    """A refusal the API turns into an HTTP error: `status` is the code (400 bad input, 404 unknown, 409 busy, 413 too long)."""

    def __init__(self, message: str, status: int = 400) -> None:
        super().__init__(message)
        self.status = status


class NotFound(ServiceError):
    def __init__(self, message: str) -> None:
        super().__init__(message, 404)


# ----- runtimes ---------------------------------------------------------------------------------------------------------------------------------------
@dataclass
class Entry:
    rt: Runtime
    graph_lock: threading.Lock = field(default_factory=threading.Lock)  # ask, alert and resume: the tool servers are not built for two graph calls at once
    memory_lock: threading.Lock = field(default_factory=threading.Lock)  # the corrections file
    touched: float = field(default_factory=time.monotonic)
    busy: int = 0


class RuntimeHub:
    """The Runtimes of the process. Live and stub providers share one (the corrections, events and outbox are the owner's, as in the Streamlit page); in replay mode each browser session gets its own,
    with its own work directory and audit file, so visitors do not share corrections, events or the outbox. The replay ones are bounded and expire when idle."""

    def __init__(self, base: UiConfig, *, max_runtimes: int = 40, ttl: float = 3600.0, factory: Callable[[UiConfig], Runtime] = Runtime) -> None:
        self.base, self.replay = base, base.provider == "replay"
        self.max_runtimes, self.ttl, self.factory = max_runtimes, ttl, factory
        self._entries: OrderedDict[str, Entry] = OrderedDict()
        self._lock = threading.Lock()
        self._create = threading.Lock()

    def config_for(self, sid: str | None) -> UiConfig:
        if not self.replay:
            return self.base
        key = sid or "shared"
        return replace(self.base, arm="adaptive", use_mcp=False, workdir=self.base.workdir / f"replay_{key}", audit_path=self.base.workdir / f"replay_{key}_audit.jsonl")

    def get(self, sid: str | None) -> Entry:
        key = sid if (self.replay and sid) else "shared"
        with self._lock:
            entry = self._entries.get(key)
            if entry is not None:
                entry.touched = time.monotonic()
                self._entries.move_to_end(key)
                return entry
        with self._create:  # building a Runtime starts the tool servers and loads the embedder: one at a time
            with self._lock:
                entry = self._entries.get(key)
            if entry is None:
                entry = Entry(self.factory(self.config_for(None if key == "shared" else key)))
                with self._lock:
                    self._entries[key] = entry
                    self._evict()
        entry.touched = time.monotonic()
        return entry

    def _evict(self) -> None:
        now = time.monotonic()
        for key in [k for k, e in self._entries.items() if k != "shared" and e.busy == 0 and now - e.touched > self.ttl]:
            self._entries.pop(key).rt.close()
        while sum(1 for k in self._entries if k != "shared") > self.max_runtimes:
            victim = next((k for k, e in self._entries.items() if k != "shared" and e.busy == 0), None)
            if victim is None:
                break
            self._entries.pop(victim).rt.close()

    def close(self) -> None:
        with self._lock:
            entries, self._entries = list(self._entries.values()), OrderedDict()
        for e in entries:
            e.rt.close()


# ----- slow calls ---------------------------------------------------------------------------------------------------------------------------------------
@dataclass
class Job:
    id: str
    kind: str
    action: str  # ask, alert or resume: what status_text quotes the typical time of
    provider: str
    typical: Any
    started: float = field(default_factory=time.monotonic)
    finished: float | None = None
    state: str = "running"  # running | done | error
    result: Any = None
    error: str | None = None


class Jobs:
    """A bounded in-memory registry of slow calls. Each runs in a worker thread; the page polls `view` once a second and gets the same wait line the Streamlit page shows."""

    def __init__(self, workers: int = 8, keep: int = 200, keep_seconds: float = 900.0) -> None:
        self._pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="sentry-job")
        self._jobs: OrderedDict[str, Job] = OrderedDict()
        self._lock = threading.Lock()
        self.keep, self.keep_seconds = keep, keep_seconds

    def submit(self, kind: str, action: str, provider: str, typical: Any, fn: Callable[[], Any]) -> Job:
        job = Job(uuid.uuid4().hex[:12], kind, action, provider, typical)

        def run() -> None:
            try:
                job.result = fn()
                job.state = "done"
            except PermissionDenied as exc:
                job.error, job.state = str(exc), "error"
            except Exception as exc:  # noqa: BLE001 - reported to the page, never raised into the pool
                job.error, job.state = f"{type(exc).__name__}: {exc}", "error"
            finally:
                job.finished = time.monotonic()

        with self._lock:
            self._jobs[job.id] = job
            self._prune()
        self._pool.submit(run)
        return job

    def _prune(self) -> None:
        now = time.monotonic()
        for jid in [j for j, job in self._jobs.items() if job.finished is not None and now - job.finished > self.keep_seconds]:
            del self._jobs[jid]
        while len(self._jobs) > self.keep:
            oldest = next((j for j, job in self._jobs.items() if job.finished is not None), None)
            if oldest is None:
                break
            del self._jobs[oldest]

    def get(self, job_id: str) -> Job:
        with self._lock:
            job = self._jobs.get(job_id)
        if job is None:
            raise NotFound("Unknown job (it may have expired).")
        return job

    def view(self, job: Job) -> dict:
        elapsed = (job.finished or time.monotonic()) - job.started
        out = {"id": job.id, "kind": job.kind, "state": job.state, "elapsed": round(elapsed, 1)}
        if job.state == "running":
            out["status"] = status_text(elapsed, job.action, job.typical, job.provider)
        elif job.state == "done":
            out["result"] = job.result
        else:
            out["error"] = job.error
        return out

    def close(self) -> None:
        self._pool.shutdown(wait=False, cancel_futures=True)


# ----- sessions -----------------------------------------------------------------------------------------------------------------------------------------
@dataclass
class Session:
    id: str
    role: str = "owner"
    messages: list[dict] = field(default_factory=list)
    pending: dict | None = None  # a correction waiting for the owner's decision: {thread_id, correction}
    last_alert: dict | None = None
    job: str | None = None
    lock: threading.RLock = field(default_factory=threading.RLock)
    touched: float = field(default_factory=time.monotonic)
    counter: int = 0

    def next_id(self) -> str:
        self.counter += 1
        return f"m{self.counter}"


# ----- view models ---------------------------------------------------------------------------------------------------------------------------------------
def row_view(r: av.EventRow) -> dict:
    if not r.found or r.time is None:
        return {"id": r.id, "found": False}
    offset = av.clip_offset(r.time)
    return {"id": r.id, "found": True, "time": f"{r.time:%H:%M}", "timestamp": r.time.isoformat(timespec="minutes"), "description": r.description, "label": r.label, "chip": av.chip_color(r.label),
            "confidence": r.confidence, "clip": {"tooltip": av.tooltip(r.time), "offset": offset, "start": av.clock(offset), "note": av.clip_note(r.time), "banner": av.BANNER}}


def events_view(rows: list[av.EventRow]) -> list[dict]:
    """The events behind an answer as JSON: days in order, each with its heading, count, whether it collapses (more than 8 rows) and its rows; ids the log does not hold come last."""
    out: list[dict] = []
    for day, group in av.group_by_day(rows):
        if day is None:
            out.append({"day": None, "heading": "Not found in the log", "label": f"Not found in the log: {av.event_count(len(group))}", "count": len(group), "collapsed": False, "rows": [row_view(r) for r in group]})
        else:
            heading = av.day_heading(day)
            out.append({"day": day.isoformat(), "heading": heading, "label": f"{heading}: {av.event_count(len(group))}", "count": len(group), "collapsed": av.collapsed(len(group)),
                        "rows": [row_view(r) for r in group]})
    return out


def replay_view(info: dict | None) -> dict | None:
    return {"mode": info["mode"], "label": info["label"]} if info else None


class Service:
    def __init__(self, cfg: UiConfig | None = None, *, classic_url: str | None = None, hub: RuntimeHub | None = None, jobs: Jobs | None = None, max_sessions: int = 500) -> None:
        self.cfg = cfg or config_from_env()
        self.classic_url = classic_url
        self.hub = hub or RuntimeHub(self.cfg)
        self.jobs = jobs or Jobs()
        self.replay = self.cfg.provider == "replay"
        self._sessions: OrderedDict[str, Session] = OrderedDict()
        self._lock = threading.Lock()
        self.max_sessions = max_sessions

    @classmethod
    def from_env(cls) -> "Service":
        """The service the API runs: the same SENTRY_UI_* variables as the Streamlit page. Unlike the page it does not write into the repo's pilot audit file or share the page's work directory unless
        SENTRY_AUDIT_LOG and SENTRY_UI_WORKDIR say so: it defaults to runs/api/audit.jsonl and a temp folder of its own."""
        overrides: dict[str, Any] = {}
        if not os.environ.get("SENTRY_AUDIT_LOG"):
            overrides["audit_path"] = ROOT / "runs" / "api" / "audit.jsonl"
        if not os.environ.get("SENTRY_UI_WORKDIR"):
            overrides["workdir"] = Path(tempfile.gettempdir()) / "sentry_api"
        return cls(config_from_env(**overrides), classic_url=os.environ.get("SENTRY_CLASSIC_URL") or "http://localhost:8501")

    def close(self) -> None:
        self.jobs.close()
        self.hub.close()

    def warm(self) -> None:
        """Builds the shared Runtime now (it starts the tool servers), so the first request is not the one that waits."""
        self.hub.get(None)

    # ----- sessions and roles ----------------------------------------------------------------------------------------------------------------------------
    def _role(self, role: str | None) -> str:
        try:
            return as_role(role or "owner").value
        except ValueError:
            raise ServiceError("The role must be owner or staff.") from None

    def session(self, sid: str | None) -> Session:
        with self._lock:
            sess = self._sessions.get(sid or "")
            if sess is None:
                raise NotFound("Unknown session: start a new one.")
            sess.touched = time.monotonic()
            self._sessions.move_to_end(sess.id)
            return sess

    def _context(self, sid: str | None, role: str | None) -> tuple[Session, Entry, str]:
        sess, role = self.session(sid), self._role(role)
        entry = self.hub.get(sess.id)
        with sess.lock:
            if sess.role != role:  # one audit record whenever the role changes, as the Streamlit page does
                entry.rt.audit.append("role_change", role=role, session_id=sess.id)
                sess.role = role
        return sess, entry, role

    def start_session(self, role: str | None = "owner") -> dict:
        role = self._role(role)
        sess = Session(uuid.uuid4().hex[:8], role)
        entry = self.hub.get(sess.id)
        entry.rt.start_session(role, sess.id)
        with self._lock:
            self._sessions[sess.id] = sess
            while len(self._sessions) > self.max_sessions:
                self._sessions.popitem(last=False)
        return {"session_id": sess.id, "role": role}

    # ----- configuration ---------------------------------------------------------------------------------------------------------------------------------
    def config(self) -> dict:
        cfg = self.cfg
        rt = self.hub.get(None).rt
        mode = {"claude_cli": "live", "stub": "stub", "replay": "replay"}.get(cfg.provider, "live")
        badge = {"live": f"Live model · {cfg.model}", "stub": "Stub · not a language model", "replay": replay_mod.SIDEBAR_TITLE}[mode]
        pinned = rt.replay_manifest.pinned_questions() if rt.replay_manifest is not None else None
        kind, _ = av.load_clip()
        return {"provider": cfg.provider, "model": cfg.model, "mode": mode, "badge": badge, "mode_note": MODE_NOTES[mode], "replay": self.replay, "setup_line": rt.setup_line(),
                "typical_line": rt.typical_line(), "now": cfg.now, "now_text": cfg.now.replace("T", " ")[:16], "space": cfg.space_id, "events_file": cfg.events_path.name, "roles": ["owner", "staff"],
                "role_line": ROLE_LINE, "examples": smalltalk.examples(pinned), "replay_examples": rt.replay_examples() if self.replay else [], "classic_url": self.classic_url,
                "clip": {"kind": kind, "seconds": av.CLIP_SECONDS}, "collapse_above": av.COLLAPSE_ABOVE, "max_question": MAX_QUESTION, "demo_notice": "A demo: nothing verifies who you are."}

    # ----- messages --------------------------------------------------------------------------------------------------------------------------------------
    def _assistant(self, rt: Runtime, sess: Session, result: Any, seconds: float | None, note: str = "") -> dict:
        final = result.final
        text = (final["text"] if final else "No answer was produced.") + note
        evidence = list(((final.get("answer") or {}).get("evidence")) or []) if final else []
        cited = list(final.get("cited_ids") or []) if final else []
        replay = replay_view(result.state.get("replay"))
        lookup = av.event_lookup(rt.cfg.events_path, rt.live_events(), rt.cfg.space_id)
        caption = replay["label"] if replay else (f"Answered in {seconds:.1f} s" if seconds is not None else None)
        return {"id": sess.next_id(), "role": "assistant", "text": text, "summary": av.summary_lines(av.strip_evidence(text, evidence)), "events": events_view(av.rows_for(cited, lookup)), "cited": cited,
                "replay": replay, "seconds": round(seconds, 1) if seconds is not None else None, "caption": caption, "trace": trace_rows(result), "flags": final["flags"] if final else None,
                "window": result.state.get("window_rule"), "follow_up": follow_up_question(cited)}

    def _plain(self, sess: Session, text: str, **extra: Any) -> dict:
        return {"id": sess.next_id(), "role": "assistant", "text": text, "summary": av.summary_lines(text), "events": [], "cited": [], "replay": None, "seconds": None, "caption": None, "trace": [],
                "flags": None, "window": None, "follow_up": None, **extra}

    def messages(self, sid: str | None, role: str | None = None) -> dict:
        sess = self.session(sid)
        with sess.lock:
            return {"session_id": sess.id, "role": sess.role, "messages": list(sess.messages), "pending": sess.pending, "job": sess.job, "last_alert": sess.last_alert}

    def ask(self, sid: str | None, question: str, role: str | None = "owner") -> dict:
        """A question: small talk is answered at once (`messages` has both bubbles); anything else is queued as a job (`job` is its id) and the page polls it."""
        question = (question or "").strip()
        if not question:
            raise ServiceError("Type a question first.")
        if len(question) > MAX_QUESTION:
            raise ServiceError(f"A question can be at most {MAX_QUESTION} characters.", 413)
        sess, entry, role = self._context(sid, role)
        rt = entry.rt
        with sess.lock:
            if sess.job:
                raise ServiceError("An answer is already being prepared for this session.", 409)
            talk = smalltalk.classify(question)
            if talk is not None and talk.rest is None:  # small talk: answered here by code, no model call, nothing stored in session memory, not counted in the typical wait
                pinned = rt.replay_manifest.pinned_questions() if self.replay and rt.replay_manifest is not None else None
                user = {"id": sess.next_id(), "role": "user", "text": question}
                bot = self._plain(sess, smalltalk.reply(talk.kind, self.replay), smalltalk=talk.kind, examples=smalltalk.examples(pinned), caption=smalltalk.CAPTION)
                sess.messages += [user, bot]
                rt.audit.append("smalltalk", role=role, session_id=sess.id, args={"kind": talk.kind})  # the kind only, never the text
                return {"messages": [user, bot], "job": None}
            rt.authorize(role, "ask", sess.id)  # a role that may not ask is refused before anything is queued (and the denial is audited)
            user = {"id": sess.next_id(), "role": "user", "text": question}
            sess.messages.append(user)
            asked = talk.rest if talk is not None else question  # a greeting in front of a real question: the graph gets the rest, unchanged
            thread_id = uuid.uuid4().hex[:10]
            job = self.jobs.submit("ask", "ask", rt.cfg.provider, rt.typical("ask"), lambda: self._run_ask(sess, entry, role, asked, thread_id))
            sess.job = job.id
            return {"messages": [user], "job": job.id}

    def _run_ask(self, sess: Session, entry: Entry, role: str, asked: str, thread_id: str) -> dict:
        rt = entry.rt
        entry.busy += 1
        try:
            with entry.graph_lock:
                started = time.perf_counter()
                try:
                    result = rt.ask(asked, sess.id, thread_id, role=role)
                    seconds = time.perf_counter() - started
                    if result.interrupted:
                        pending = {"thread_id": thread_id, "correction": result.interrupt["correction"]}
                        msg = self._plain(sess, PENDING_TEXT, trace=trace_rows(result), window=result.state.get("window_rule"), seconds=round(seconds, 1), caption=f"Answered in {seconds:.1f} s",
                                          pending=pending)
                    else:
                        pending, msg = None, self._assistant(rt, sess, result, seconds)
                except Exception as exc:  # noqa: BLE001 - shown in the chat instead of a stack trace, as the Streamlit page does
                    pending, msg = None, self._plain(sess, f"The request failed: {exc}", error=True)
            with sess.lock:
                sess.messages.append(msg)
                if pending:
                    sess.pending = pending
            return {"message": msg, "pending": sess.pending}
        finally:
            entry.busy -= 1
            with sess.lock:
                sess.job = None

    def resume(self, sid: str | None, approve: bool, role: str | None = "owner") -> dict:
        """The owner's decision on the pending correction (confirm or reject); staff are refused before anything runs."""
        sess, entry, role = self._context(sid, role)
        rt = entry.rt
        with sess.lock:
            pending = sess.pending
            if not pending:
                raise ServiceError("Nothing is waiting for a decision.", 409)
            if sess.job:
                raise ServiceError("An answer is already being prepared for this session.", 409)
            rt.authorize(role, "confirm" if approve else "reject", sess.id)
            job = self.jobs.submit("resume", "resume", rt.cfg.provider, rt.typical("resume"), lambda: self._run_resume(sess, entry, role, pending, approve))
            sess.job = job.id
            return {"job": job.id}

    def _run_resume(self, sess: Session, entry: Entry, role: str, pending: dict, approve: bool) -> dict:
        rt = entry.rt
        entry.busy += 1
        try:
            with entry.graph_lock:
                started = time.perf_counter()
                done = rt.resume(pending["thread_id"], approve, role=role, session_id=sess.id)
                seconds = time.perf_counter() - started
            msg = self._assistant(rt, sess, done, seconds)
            notice = correction_message("confirmed" if approve else "rejected", pending["correction"]["id"])
            with sess.lock:
                sess.pending = None
                sess.messages.append(msg)
            return {"message": msg, "notice": notice, "pending": None}
        finally:
            entry.busy -= 1
            with sess.lock:
                sess.job = None

    def job(self, job_id: str) -> dict:
        return self.jobs.view(self.jobs.get(job_id))

    # ----- alerts ----------------------------------------------------------------------------------------------------------------------------------------
    def alert_presets(self, sid: str | None = None) -> dict:
        presets = self.hub.get(sid if self.replay else None).rt.alert_presets()
        return {"labels": LABELS, "presets": [{"name": name, "label": label, "description": text, "confidence": conf, "recorded": bool(rec)} for name, (label, text, conf, rec) in presets.items()]}

    def simulate(self, sid: str | None, preset: str, role: str | None = "owner", label: str | None = None, description: str | None = None) -> dict:
        sess, entry, role = self._context(sid, role)
        rt = entry.rt
        presets = rt.alert_presets()
        if preset not in presets:
            raise ServiceError("Unknown event preset.")
        p_label, p_text, confidence, recorded = presets[preset]
        label = label or p_label
        description = p_text if description is None else str(description).strip()
        if label not in LABELS:
            raise ServiceError(f"The label must be one of {', '.join(LABELS)}.")
        if not description or len(description) > MAX_DESCRIPTION:
            raise ServiceError(f"The description must have 1 to {MAX_DESCRIPTION} characters.")
        use_recorded = recorded if (recorded and description == p_text and label == p_label) else None  # an edited event has no recording: it gets the fixed sentence
        rt.authorize(role, "simulate_event", sess.id)
        with sess.lock:
            if sess.job:
                raise ServiceError("An answer is already being prepared for this session.", 409)
            job = self.jobs.submit("alert", "alert", rt.cfg.provider, rt.typical("alert"), lambda: self._run_alert(sess, entry, role, label, description, confidence, use_recorded))
            sess.job = job.id
            return {"job": job.id}

    def _run_alert(self, sess: Session, entry: Entry, role: str, label: str, description: str, confidence: float, recorded: dict | None) -> dict:
        rt = entry.rt
        entry.busy += 1
        try:
            with entry.graph_lock:
                event = rt.simulate_event(label, description, confidence, role=role, session_id=sess.id, recorded=recorded)
                started = time.perf_counter()
                try:
                    result = rt.alert(event, role=role, session_id=sess.id)
                except Exception as exc:  # noqa: BLE001
                    view = {"event": event.model_dump(mode="json"), "error": f"The alert branch failed: {exc}"}
                else:
                    view = self._alert_view(rt, event, result, time.perf_counter() - started)
            with sess.lock:
                sess.last_alert = view
            return view
        finally:
            entry.busy -= 1
            with sess.lock:
                sess.job = None

    def _alert_view(self, rt: Runtime, event: Any, result: Any, seconds: float) -> dict:
        final = result.final
        replay = replay_view(result.state.get("replay"))
        evidence = list(((final.get("answer") or {}).get("evidence")) or []) if final else []
        body = av.strip_evidence(final["text"], evidence) if final else ""
        ids = [event.id, *[c for c in ((final or {}).get("cited_ids") or []) if c != event.id]]  # the alert event itself, then anything else the answer cites
        lookup = av.event_lookup(rt.cfg.events_path, rt.live_events(), rt.cfg.space_id)
        decision = (result.state.get("notified") or {}).get("decision", "none")
        return {"event": event.model_dump(mode="json"), "error": None, "unmatched": bool(replay and replay["mode"] == "unmatched"), "decision": decision, "summary": av.summary_lines(body),
                "reason": rt.alert_reason(result), "events": events_view(av.rows_for(ids, lookup)), "replay": replay, "seconds": round(seconds, 1),
                "caption": replay["label"] if replay else f"Answered in {seconds:.1f} s", "trace": trace_rows(result), "flags": final["flags"] if final else None}

    def outbox(self, sid: str | None) -> dict:
        sess = self.session(sid)
        return {"outbox": self.hub.get(sess.id).rt.outbox_view()}

    # ----- corrections -----------------------------------------------------------------------------------------------------------------------------------
    def corrections(self, sid: str | None, role: str | None = "owner") -> dict:
        sess, entry, role = self._context(sid, role)
        with entry.memory_lock:
            rows = entry.rt.corrections(role, sess.id)
        return {"corrections": rows, "can_confirm": can(role, "confirm"), "can_delete": can(role, "delete"), "defaults": CORRECTION_DEFAULTS, "person_roles": list(ROLES)}

    def propose(self, sid: str | None, pattern: str, person_role: str, when: str, role: str | None = "owner") -> dict:
        sess, entry, role = self._context(sid, role)
        with entry.memory_lock:
            result = entry.rt.propose(str(pattern or ""), str(person_role or ""), str(when or ""), actor=role, session_id=sess.id)
        if not result.ok:
            raise ServiceError(result.error or "The correction could not be proposed.")
        c = result.data["correction"]
        return {"ok": True, "message": correction_message("proposed", c["id"]), "correction": c}

    def confirm(self, sid: str | None, correction_id: str, role: str | None = "owner") -> dict:
        sess, entry, role = self._context(sid, role)
        with entry.memory_lock:
            result = entry.rt.confirm(correction_id, role, sess.id)
        if not result.ok:
            raise ServiceError(result.error or "The correction could not be confirmed.")
        c = result.data["correction"]
        return {"ok": True, "message": correction_message("confirmed", correction_id, c["expires"]), "correction": c}

    def delete(self, sid: str | None, correction_id: str, role: str | None = "owner") -> dict:
        sess, entry, role = self._context(sid, role)
        with entry.memory_lock:
            result = entry.rt.delete(correction_id, role, sess.id)
        if not result.ok:
            raise ServiceError(result.error or "The correction could not be deleted.")
        return {"ok": True, "message": correction_message("deleted", correction_id)}
