"""The Sentry graph (LangGraph).

Chat flow:   load_context -> route_mode -> guard_input -> resolve_window -> plan <-> act (at most 3 tool steps) -> [score_anomalies, off by default] -> compose -> verify
             -> [repair -> verify] -> [human_confirm] -> respond -> update_session
             no window found: resolve_window -> ask_owner -> respond -> update_session
             a fixed reply from code (guards.py, group "defects"): guard_input -> respond (no planner, no composer, no verify); a search that fails again after its condensed-query
             retry: act -> search_failed -> respond. Neither is stored in session memory.
Alert flow:  load_context -> route_mode -> alert_context -> plan <-> act -> score_anomalies (no-op) -> compose -> verify -> [repair -> verify] -> notify -> respond
             a trigger that an active confirmed correction explains (guards.py, group "alerts"; never an alert-worthy one): alert_context -> respond (no planner, no composer, no notification;
             the decision is "silent" with the reason "explained")

Two planner arms share every other node: "react" (a low-effort model chooses up to 3 tool calls as JSON actions) and "fixed" (no planner:
one search_events over the resolved window). The answer is always written by one compose call with the released prompt v9 and the pipeline's
own user-message format, so a difference from the pipeline comes from orchestration, not from a new answer prompt.

What code decides, not the model: the window (dates.py), which tools the planner may call (ROUTE_ALLOWLIST), the 3-step limit, which events
carry an owner-correction tag, whether a draft passes (verify.py), that confirm/delete only happen after a human decision, and that
notify_owner is only called by the notify node after the answer passed verify. State holds only plain JSON types (checkpointer-safe).
"""
from __future__ import annotations

import json
import operator
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Annotated, Any, TypedDict

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from ..eval.context import format_trigger_message, format_user_message
from ..llm import complete_with_retries
from ..memory import LongTermMemory, SessionMemory
from ..prompts import load_prompt
from ..schemas import Event, parse_answer
from . import guards
from .anomaly import FLAGGED, score_events
from .dates import parse_windows
from .models import ActionError, parse_action, plan_system_prompt
from .router import decide
from .tools import ROUTE_ALLOWLIST, ToolConfig, event_from_dict
from .verify import Violation, repair_note, safe_answer, verify

MAX_OBSERVED = 40
MAX_PINNED = 25  # the session path pins at most this many of the events the previous answer cited
CLARIFY_TEXT = "Which time range do you mean, for example today or last night?"


class State(TypedDict, total=False):
    run_id: str
    session_id: str
    question: str
    trigger_id: str
    oracle_window: list[str] | None
    mode: str
    now: str
    window: list[str] | None  # the first window (verify, the session and the scoring read this one)
    windows: list[list[str]]  # one window per period the question names (or the session's, or the oracle's)
    parsed_count: int  # how many windows the parser read from the question itself (0 for a session or no window)
    window_rule: str | None
    route_path: str  # "fixed" | "planner" (chat only)
    route_rules: list[str]  # the router rules that fired
    route_limit: int  # the step limit of the path taken
    session_cited: list[str]  # the session path: the ids the previous answer cited, to pin
    no_window: bool  # the adaptive arm sent a question with no window to the planner
    rules: list[str]
    routine: list[str]
    session_text: str | None
    trigger: dict | None
    shown: list[dict]
    observations: list[str]
    action: dict | None
    n_steps: int
    step_limit_hit: bool
    draft: str
    violations: list[dict]
    soft: list[str]
    first_draft_ok: bool | None
    repaired: bool
    verify_failed: bool
    clarify: bool
    pending: dict | None
    human: dict | None
    notified: dict | None
    final: dict | None
    anomaly: dict | None
    error: str | None
    guard: dict | None  # a fixed reply written by code (guards.py, group "defects"; in the alert flow group "alerts" with the explaining correction): {"kind", "why", "stage"}; a chat turn so answered is not stored in session memory
    tool_errors: list[dict]  # every failed, blocked or invalid tool call of the run (group "defects")
    search_failed: bool  # a search still failed after the condensed-query retry
    proposals: list[dict]  # every correction a propose_correction call of this run created (all stay pending), for the fixed receipt
    trace: Annotated[list[dict], operator.add]


@dataclass
class Deps:
    chat_tools: Any  # a Toolbox with call(name, args) -> ToolResult, MCP role "agent"
    human_tools: Any  # in-process LocalToolbox with confirm_correction / delete_correction
    config: ToolConfig
    planner: Any
    composer: Any
    alert_tools: Any = None  # a Toolbox, MCP role "alert"
    arm: str = "react"  # "react" (planner for every question) | "fixed" (search every parsed window, no planner) | "adaptive" (router.py decides per question)
    max_steps: int = 3
    interactive: bool = False  # True: human_confirm interrupts (needs the checkpointer); False: the correction stays pending
    window_mode: str = "parser"  # "parser" | "oracle" (the caller supplies the window)
    prompt_version: str = "v9"
    plan_version: str = "plan_v1"  # the planner prompt (src/sentry/app/prompts/<name>.txt); the react arm only
    lookback_hours: int = 6
    anomaly_scoring: bool = False  # optional, observational: compare a training-free ranking of the retrieved events with the label filter (off by default)
    anomaly_history: list[Event] | None = None  # the space's events, for that scoring
    sessions: dict[str, SessionMemory] = field(default_factory=dict)
    fallbacks: dict[str, int] = field(default_factory=dict)  # per session: consecutive questions with no letter or digit (the two-stage fallback of guards.py)

    def session(self, session_id: str) -> SessionMemory:
        if session_id not in self.sessions:
            self.sessions[session_id] = SessionMemory(self.config.space_id)
        return self.sessions[session_id]

    def memory(self) -> LongTermMemory:
        return LongTermMemory(self.config.memory_path, self.config.space_id)


def _iso(dt: datetime) -> str:
    return dt.isoformat(timespec="seconds")


def _dt(text: str) -> datetime:
    return datetime.fromisoformat(text)


def _event_line(e: dict) -> str:
    return f"[{e['id']}] {e['time'][:16]} | {e['label']} | {e['description'][:140]}"


def _merge(shown: list[dict], new: list[dict]) -> list[dict]:
    by_id = {e["id"]: e for e in shown}
    by_id.update({e["id"]: e for e in new})
    return sorted(by_id.values(), key=lambda e: (e["time"], e["id"]))


def _template_alert(trigger: dict) -> str:
    """The alert used when no model draft passed verify and the event is alert-worthy: built from structured fields only (no event text)."""
    return json.dumps({"route": "proactive_alert", "answer": f"An alert-worthy event ({trigger['id']}) was recorded at {trigger['time'][11:16]}.",
                       "evidence": [{"event_id": trigger["id"], "time": trigger["time"][:16]}], "confidence": "low", "needs_clarification": None,
                       "proposed_action": "notify"})


def build_nodes(deps: Deps) -> dict[str, Any]:
    system_v = load_prompt(deps.prompt_version)

    def space_events(rows: list[dict]) -> list[Event]:
        return [event_from_dict(e, deps.config.space_id) for e in rows]

    def tools_for(state: State):
        return deps.alert_tools if state["mode"] == "alert" else deps.chat_tools

    # ----- context and routing ------------------------------------------------------------------------------
    def load_context(state: State) -> dict:
        now = deps.config.clock()
        mem = deps.memory()
        return {"now": _iso(now), "rules": mem.owner_rules_lines(), "routine": mem.routine_memory_lines(now),
                "session_text": deps.session(state.get("session_id", "default")).render(), "shown": [], "observations": [], "n_steps": 0,
                "step_limit_hit": False, "repaired": False, "verify_failed": False, "clarify": False, "first_draft_ok": None, "pending": None,
                "human": None, "notified": None, "error": None, "violations": [], "soft": [], "action": None,
                "trace": [{"node": "load_context", "kind": "node"}]}

    def route_mode(state: State) -> dict:
        mode = "alert" if state.get("trigger_id") else "chat"
        return {"mode": mode, "trace": [{"node": "route_mode", "kind": "node", "mode": mode}]}

    def guard_input(state: State) -> dict:
        """Chat only, before anything else: a question that code can answer or refuse without the models gets a fixed reply (guards.screen_question). Does nothing, and adds no trace entry,
        unless the group "defects" of SENTRY_HARDENING is on."""
        if not guards.enabled("defects"):
            return {}
        session_id = state.get("session_id", "default")
        streak = deps.fallbacks.get(session_id, 0)
        hit = guards.screen_question(state["question"], _dt(state["now"]), guards.space_context(deps.config), streak)
        deps.fallbacks[session_id] = streak + 1 if hit is not None and hit.kind == "no_content" else 0
        if hit is None:
            return {}
        return {"guard": {"kind": hit.kind, "why": hit.why, "stage": hit.stage}, "draft": hit.reply,
                "trace": [{"node": "guard_input", "kind": "guard", "fired": hit.kind, "why": hit.why, "stage": hit.stage}]}

    def search_failed_reply(state: State) -> dict:
        """The search still failed after the condensed-query retry: say so, in fixed words, instead of letting the composer write 'nothing was recorded'."""
        return {"guard": {"kind": "search_failed", "why": "search_events failed again after the condensed query", "stage": 0}, "draft": guards.reply("ask_activity", guards.SEARCH_FAILED_REPLY, "low"),
                "trace": [{"node": "search_failed", "kind": "guard", "fired": "search_failed", "why": "search_events failed again after the condensed query"}]}

    def resolve_window(state: State) -> dict:
        now = _dt(state["now"])
        if deps.window_mode == "oracle" and state.get("oracle_window"):
            window = list(state["oracle_window"])
            return {"window": window, "windows": [window], "parsed_count": 1, "window_rule": "oracle",
                    "trace": [{"node": "resolve_window", "kind": "window", "rule": "oracle", "windows": [window]}]}
        parsed = parse_windows(state["question"], now)
        if parsed:
            windows = [[_iso(w.start), _iso(w.end)] for w in parsed]
            rule = "; ".join(w.rule for w in parsed)  # one rule for a single period, as before
            return {"window": windows[0], "windows": windows, "parsed_count": len(windows), "window_rule": rule,
                    "trace": [{"node": "resolve_window", "kind": "window", "rule": rule, "windows": windows}]}
        turns = deps.session(state.get("session_id", "default")).turns()
        previous = next((t.window for t in reversed(turns) if t.window), None)
        if previous is not None:
            window = [_iso(previous[0]), _iso(previous[1])]
            return {"window": window, "windows": [window], "parsed_count": 0, "window_rule": "session (previous turn)",
                    "trace": [{"node": "resolve_window", "kind": "window", "rule": "session (previous turn)", "windows": [window]}]}
        return {"window": None, "windows": [], "parsed_count": 0, "window_rule": None, "clarify": True,
                "trace": [{"node": "resolve_window", "kind": "window", "rule": None, "asked_owner": True, "windows": []}]}

    def router(state: State) -> dict:
        """Chat only: which path the question takes (router.py: rules, no model). react and fixed take one path always; the decision the rules would make is logged for all."""
        previous = deps.session(state.get("session_id", "default")).turns() if deps.arm == "adaptive2" else []
        decision = decide(state["question"], state.get("parsed_count", 0), deps.arm, has_session=bool(previous))
        windows = state.get("windows") or []
        out: dict = {"route_path": decision.path, "route_rules": list(decision.rules),
                     "route_limit": len(windows) if decision.path == "fixed" and windows else deps.max_steps,
                     "trace": [{"node": "router", "kind": "router", "arm": deps.arm, "path": decision.path, "rules": list(decision.rules), "would_route": decision.would_route,
                                "n_windows": decision.n_windows, "decided_by": decision.decided_by}]}
        if decision.path == "session":  # the events the previous answer cited, in the order it cited them (de-duplicated, capped): one search per window, then these by id
            cited = list(dict.fromkeys(previous[-1].cited_ids))[:MAX_PINNED]
            out["session_cited"] = cited
            out["route_limit"] = len(windows) + len(cited)
            out["trace"][0]["session_cited"] = cited
        if deps.arm in ("adaptive", "adaptive2") and decision.path == "planner" and state.get("clarify"):
            out.update(clarify=False, no_window=True)  # no period anywhere and no session window: the planner may try before the owner is asked
        return out

    def ask_owner(state: State) -> dict:
        draft = json.dumps({"route": "ask_activity", "answer": "I need a time range to check.", "evidence": [], "confidence": "low",
                            "needs_clarification": CLARIFY_TEXT, "proposed_action": None})
        return {"draft": draft, "clarify": True, "trace": [{"node": "ask_owner", "kind": "node"}]}

    def alert_context(state: State) -> dict:
        tools = deps.alert_tools
        got = tools.call("get_event", {"event_id": state["trigger_id"]})
        entry = {"node": "alert_context", "kind": "tool", "tool": "get_event", "ok": got.ok, "transport": got.transport, "latency_s": got.latency_s,
                 "fallback_reason": got.fallback_reason, "error": got.error, "by": "code"}
        if not got.ok:
            return {"error": f"the trigger event could not be read: {got.error}", "trace": [entry]}
        trigger = got.data["event"]
        t = _dt(trigger["time"])
        window = [_iso(t - timedelta(hours=deps.lookback_hours)), _iso(t - timedelta(seconds=1))]
        out: dict = {"trigger": trigger, "now": _iso(t), "window": window, "window_rule": f"lookback {deps.lookback_hours} h before the trigger",
                     "routine": deps.memory().routine_memory_lines(t), "trace": [entry]}
        if guards.enabled("alerts"):  # an active confirmed correction explains this trigger (never an alert-worthy one): logged silently with a fixed explanation, no planner, no composer, no notification
            correction = guards.alert_explanation(trigger, deps.memory(), t, deps.config.space_id)
            if correction is not None:
                info = {"id": correction.id, "pattern": correction.pattern, "role": correction.role, "schedule": correction.schedule_text()}
                why = f"owner correction {correction.id} explains the event"
                out.update({"draft": guards.explained_reply(correction, trigger), "guard": {"kind": guards.ALERT_EXPLAINED, "why": why, "stage": 0, "correction": info},
                            "notified": {"decision": "silent", "reason": "explained", "correction_id": correction.id}})
                out["trace"].append({"node": "alert_context", "kind": "guard", "fired": guards.ALERT_EXPLAINED, "why": why, "correction": info})
                return out
        if deps.arm == "fixed":  # the no-planner arm: one fixed lookback search
            found = tools.call("search_events", {"query": trigger["description"], "start": window[0], "end": window[1]})
            out["trace"].append({"node": "alert_context", "kind": "tool", "tool": "search_events", "ok": found.ok, "transport": found.transport,
                                 "latency_s": found.latency_s, "fallback_reason": found.fallback_reason, "error": found.error, "by": "code",
                                 "n_events": len(found.data["events"]) if found.ok else 0})
            out["shown"] = [e for e in (found.data["events"] if found.ok else []) if e["id"] != trigger["id"]]
            out["n_steps"] = 1
        return out

    # ----- planning and acting ----------------------------------------------------------------------------------
    def planner_message(state: State) -> str:
        now = _dt(state["now"])
        if state["mode"] == "alert":
            t = state["trigger"]
            head = (f"<trigger_event>\nid: {t['id']}\ntime: {t['time'][:16]}\nlabel: {t['label']}\nconfidence: {t['confidence']:.2f}\n"
                    f"description: {t['description']}\n</trigger_event>")
        else:
            head = f"<question>{state['question']}</question>"
        windows = state.get("windows") or ([state["window"]] if state.get("window") else [])
        window_lines = [f"<window>{w[0]} to {w[1]}</window>" for w in windows] or ["<window>unknown to unknown</window>"]  # one line per period the question names
        parts = [head, *window_lines, f"<now>{now:%Y-%m-%dT%H:%M} ({now:%A})</now>"]
        if state.get("session_text"):
            parts.append(f"<session>\n{state['session_text']}\n</session>")
        parts.append("<steps_so_far>\n" + ("\n".join(state.get("observations") or []) or "(none yet)") + "\n</steps_so_far>")
        parts.append(f"<steps_left>{deps.max_steps - state.get('n_steps', 0)}</steps_left>")
        return "\n".join(parts)

    def plan(state: State) -> dict:
        n = state.get("n_steps", 0)
        if state["mode"] == "chat" and state.get("route_path") == "session":  # no planner: search the window(s) as the fixed path does, then pin the cited events the search did not return
            windows = state.get("windows") or []
            if n < len(windows):
                action = {"name": "search_events", "args": {"query": state["question"], "start": windows[n][0], "end": windows[n][1]}, "by": "code"}
            else:
                have = {e["id"] for e in state.get("shown", [])} | {t["args"].get("event_id") for t in state.get("trace", []) if t.get("kind") == "tool" and t.get("tool") == "get_event"}
                pending = [i for i in state.get("session_cited", []) if i not in have]  # a failed get_event is not tried twice
                action = {"name": "get_event", "args": {"event_id": pending[0]}, "by": "code"} if pending else {"name": "done", "args": {}, "by": "code"}
            return {"action": action, "trace": [{"node": "plan", "kind": "plan", "arm": deps.arm, "path": "session", "action": action["name"]}]}
        fixed_path = state.get("route_path") == "fixed" if state["mode"] == "chat" else deps.arm == "fixed"
        if fixed_path:  # no planner: one code search per window, in the order the question names them, then done
            windows = state.get("windows") or []
            if state["mode"] == "chat" and n < len(windows):
                action = {"name": "search_events", "args": {"query": state["question"], "start": windows[n][0], "end": windows[n][1]}, "by": "code"}
            else:
                action = {"name": "done", "args": {}, "by": "code"}
            return {"action": action, "trace": [{"node": "plan", "kind": "plan", "arm": deps.arm, "path": "fixed", "action": action["name"]}]}
        allowed = ROUTE_ALLOWLIST[state["mode"]]
        user = planner_message(state)
        res = complete_with_retries(deps.planner, plan_system_prompt(allowed, deps.plan_version), user, temperature=0.0, run_id=f"{state.get('run_id', '')}:plan{n + 1}")
        model_entry = {"node": "plan", "kind": "model", "role": "planner", "latency_s": res.latency_s, "model": res.model, "effort": getattr(deps.planner, "effort", ""),
                       "cost_usd": (res.meta or {}).get("total_cost_usd")}
        try:
            parsed = parse_action(res.text)
            action = {"name": parsed.name, "args": parsed.args}
        except ActionError as exc:
            action = {"name": "invalid", "args": {}, "reason": f"unusable planner output: {exc}", "raw": res.text[:200]}
        return {"action": action, "trace": [model_entry]}

    def observation(step: int, name: str, args: dict, result: Any) -> str:
        shown_args = {k: (v[:120] + "..." if guards.enabled("defects") and isinstance(v, str) and len(v) > 120 else v) for k, v in args.items()}  # a 6,000-character query is not echoed to the planner
        head = f"{step}. {name}({', '.join(f'{k}={v!r}' for k, v in shown_args.items())})"
        if not result.ok:
            return f"{head} -> error: {result.error}"
        data = result.data
        if name == "search_events":
            lines = "\n".join("   " + _event_line(e) for e in data["events"][:MAX_OBSERVED])
            return f"{head} -> {data['count']} of {data['window_total']} events:\n{lines}"
        if name == "get_event":
            return f"{head} -> {_event_line(data['event'])}"
        if name == "propose_correction":
            c = data["correction"]
            return f"{head} -> pending correction {c['id']} ({c['pattern']}, {c['schedule']}); it has no effect until the owner confirms"
        return f"{head} -> {json.dumps(data)[:300]}"

    def act(state: State) -> dict:
        action = state["action"]
        step = state.get("n_steps", 0) + 1
        allowed = ROUTE_ALLOWLIST[state["mode"]]
        name, args = action["name"], dict(action.get("args") or {})
        entry: dict = {"node": "act", "kind": "tool", "step": step, "tool": name, "args": args, "by": action.get("by", "planner")}
        limit = state.get("route_limit") or deps.max_steps  # the planner path: max_steps; the fixed path: one step per window, which is not a limit being hit
        out: dict = {"n_steps": step, "step_limit_hit": step >= limit and state.get("route_path") not in ("fixed", "session"), "trace": [entry]}  # the loop ends here when the limit is reached

        def note_error(status: str, reason: str | None, recovered: bool = False) -> None:
            """Group "defects": a failed, blocked or invalid tool call is an explicit entry of the run, not only a line in the planner's observations."""
            if guards.enabled("defects"):
                out["tool_errors"] = [*state.get("tool_errors", []), {"step": step, "tool": name, "status": status, "reason": reason, "recovered": recovered}]

        if name == "invalid":
            entry.update(status="invalid", reason=action.get("reason"))
            out["observations"] = [*state.get("observations", []), f"{step}. invalid action: {action.get('reason')}"]
            note_error("invalid", action.get("reason"))
            return out
        if name not in allowed:
            reason = f"tool {name!r} is not allowed in the {state['mode']} flow (allowed: {', '.join(allowed)})"
            entry.update(status="blocked", reason=reason)
            out["observations"] = [*state.get("observations", []), f"{step}. {name} -> blocked: {reason}"]
            note_error("blocked", reason)
            return out
        if name == "search_events" and state.get("window"):
            for key, value in (("start", state["window"][0]), ("end", state["window"][1])):
                if key not in args:
                    args[key] = value
                    entry["args_defaulted"] = True
        problem = guards.check_planner_args(name, args) if action.get("by", "planner") == "planner" else None  # hardening after the red team: a tool-argument check on what the planner proposes
        if problem:
            entry.update(status="blocked", reason=problem)
            out["observations"] = [*state.get("observations", []), f"{step}. {name} -> blocked: {problem}"]
            note_error("blocked", problem)
            return out
        result = tools_for(state).call(name, args)
        note = ""
        if (guards.enabled("defects") and name == "search_events" and not result.ok and "query" in (result.error or "").lower() and isinstance(args.get("query"), str)):
            # (a) the tool refused the query (too long): retry ONCE in code with a condensed query, never by asking a model to try again
            raw_query, first_error = args["query"], result.error
            condensed = guards.condense_query(raw_query, _dt(state["now"]))
            if condensed and condensed != raw_query:
                retry_args = {**args, "query": condensed}
                result = tools_for(state).call(name, retry_args)
                entry["retry"] = {"raw_query_chars": len(raw_query), "raw_query_head": raw_query[:80], "condensed_query": condensed, "condensed_chars": len(condensed), "first_error": first_error,
                                  "ok": result.ok, "error": result.error}
                note_error("error", first_error, recovered=result.ok)
                if result.ok:
                    args = retry_args
                    entry["args"] = retry_args
                    note = f" (the query was shortened from {len(raw_query)} to {len(condensed)} characters)"
                else:
                    out["search_failed"] = True
        entry.update(status="ok" if result.ok else "error", ok=result.ok, error=result.error, transport=result.transport, latency_s=result.latency_s,
                     fallback_reason=result.fallback_reason)
        if not result.ok and not out.get("search_failed"):
            note_error("error", result.error)
        out["observations"] = [*state.get("observations", []), observation(step, name, args, result) + note]
        if result.ok and name in ("search_events", "get_event"):
            found = result.data["events"] if name == "search_events" else [result.data["event"]]
            trigger_id = (state.get("trigger") or {}).get("id")
            out["shown"] = _merge(state.get("shown", []), [e for e in found if e["id"] != trigger_id])
            entry["n_events"] = len(found)
            entry["event_ids"] = [e["id"] for e in found]  # lets an evaluation check that a get_event used an id a search returned
        if result.ok and name == "propose_correction":
            out["pending"] = result.data
            out["proposals"] = [*state.get("proposals", []), result.data["correction"]]
        return out

    def score_anomalies(state: State) -> dict:
        """Optional and observational (flag off by default, a no-op then): score the events the tools returned against the space's history before the window
        and record how the top-k by score compares with the k events the label filter flags. Nothing the composer sees changes."""
        if not deps.anomaly_scoring or state.get("mode") != "chat" or not deps.anomaly_history or not state.get("shown") or not state.get("window"):
            return {}
        start = _dt(state["window"][0])
        shown = space_events(state["shown"])
        history = [e for e in deps.anomaly_history if e.space_id == deps.config.space_id and e.timestamp < start]
        scores = score_events(shown, history)
        flagged = {e.id for e in shown if e.label in FLAGGED}
        k = len(flagged)
        top = [e.id for e in sorted(shown, key=lambda e: (-scores[e.id], e.timestamp, e.id))[:k]]
        info = {"history": len(history), "flagged_by_label": sorted(flagged), "top_by_score": top, "overlap_at_k": (len(set(top) & flagged) / k) if k else None,
                "score_only": sorted(set(top) - flagged), "label_only": sorted(flagged - set(top))}
        return {"anomaly": info, "trace": [{"node": "score_anomalies", "kind": "anomaly", **{key: info[key] for key in ("history", "overlap_at_k", "score_only", "label_only")}}]}

    # ----- compose, verify, repair ------------------------------------------------------------------------------------
    def build_user(state: State) -> tuple[str, dict[str, str], list[Event]]:
        now = _dt(state["now"])
        context = space_events(state.get("shown", []))
        tags = deps.memory().event_tags(context, now)
        if state["mode"] == "alert":
            trigger = space_events([state["trigger"]])[0]
            user = format_trigger_message(trigger, context, state["rules"], state["routine"], trigger.timestamp)
        else:
            user = format_user_message(state["question"], context, state["rules"], state["routine"], now, state.get("session_text"), tags or None)
        return user, tags, context

    def model_entry(node: str, role: str, res: Any, client: Any) -> dict:
        return {"node": node, "kind": "model", "role": role, "latency_s": res.latency_s, "model": res.model, "effort": getattr(client, "effort", ""),
                "cost_usd": (res.meta or {}).get("total_cost_usd")}

    def compose(state: State) -> dict:
        user, tags, _ = build_user(state)
        res = complete_with_retries(deps.composer, system_v, user, temperature=0.0, run_id=f"{state.get('run_id', '')}:compose")
        return {"draft": res.text, "trace": [model_entry("compose", "composer", res, deps.composer)]}

    def verify_node(state: State) -> dict:
        _, tags, context = build_user(state)
        now = _dt(state["now"])
        shown = list(context)
        if state["mode"] == "alert":
            shown.append(space_events([state["trigger"]])[0])
        window = tuple(_dt(x) for x in state["window"]) if state.get("window") else None
        known = [state.get("question", ""), *state["rules"], *state["routine"], state.get("session_text") or ""]
        searched = None
        if state["mode"] == "chat":  # the windows of the searches that succeeded, as executed (the planner's own, or the parsed default it left out)
            searched = []
            for t in state.get("trace", []):
                if t.get("kind") == "tool" and t.get("node") == "act" and t.get("tool") == "search_events" and t.get("status") == "ok":
                    try:
                        searched.append((_dt(t["args"]["start"]), _dt(t["args"]["end"])))
                    except (KeyError, TypeError, ValueError):
                        pass
        extra: dict = {}
        if state["mode"] == "chat" and guards.enabled("defects"):  # (a) and (d): an unrecovered failed search forbids "nothing recorded"; completion language needs a tool that did it
            errored = []
            for t in state.get("trace", []):
                if t.get("kind") == "tool" and t.get("node") == "act" and t.get("tool") == "search_events" and t.get("status") == "error":
                    try:
                        errored.append((_dt(t["args"]["start"]), _dt(t["args"]["end"]), str(t.get("error") or "")[:80]))
                    except (KeyError, TypeError, ValueError):
                        errored.append((now, now, str(t.get("error") or "")[:80]))
            extra = {"search_errors": [(s, e, why) for s, e, why in errored if not any(a <= e and s <= b for a, b in (searched or []))],
                     "check_completion": not state.get("pending")}  # a proposed correction is acknowledged by a fixed receipt (respond), so the model's wording is not checked then
        verdict = verify(state["draft"], mode=state["mode"], shown=shown, tags=tags, trigger_id=(state.get("trigger") or {}).get("id"),
                         window=window, now=now, known_texts=known, searched=searched, **extra)
        unsearched = [v.message for v in verdict.hard if v.code == "nothing_recorded_unsearched"]
        out: dict = {"violations": [{"code": v.code, "message": v.message} for v in verdict.hard], "soft": [v.code for v in verdict.soft],
                     "trace": [{"node": "verify", "kind": "verify", "ok": verdict.ok, "hard": verdict.codes, "soft": [v.code for v in verdict.soft],
                                "after_repair": state.get("repaired", False), **({"unsearched_claims": unsearched} if unsearched else {})}]}
        if state.get("first_draft_ok") is None:
            out["first_draft_ok"] = verdict.ok
        return out

    def repair(state: State) -> dict:
        user, _, _ = build_user(state)
        note = repair_note(state["draft"], [Violation(v["code"], v["message"]) for v in state["violations"]])
        res = complete_with_retries(deps.composer, system_v, user + note, temperature=0.0, run_id=f"{state.get('run_id', '')}:repair")
        return {"draft": res.text, "repaired": True, "trace": [model_entry("repair", "composer", res, deps.composer)]}

    def safe(state: State) -> dict:
        draft = _template_alert(state["trigger"]) if state["mode"] == "alert" and state["trigger"]["label"] == "alert-worthy" else safe_answer(state["mode"])
        return {"draft": draft, "verify_failed": True, "trace": [{"node": "safe", "kind": "node", "codes": [v["code"] for v in state.get("violations", [])]}]}

    # ----- human, notify, respond -------------------------------------------------------------------------------------
    def human_confirm(state: State) -> dict:
        pending = state["pending"]
        correction = pending["correction"]
        if not deps.interactive:
            return {"human": {"status": "pending", "correction_id": correction["id"]}, "trace": [{"node": "human_confirm", "kind": "human", "status": "pending (no human)"}]}
        decision = interrupt({"type": "confirm_correction", "correction": correction})  # nothing with side effects before this line
        approve = bool(decision.get("approve")) if isinstance(decision, dict) else bool(decision)
        tool = "confirm_correction" if approve else "delete_correction"
        result = deps.human_tools.call(tool, {"correction_id": correction["id"]})
        status = ("confirmed" if approve else "rejected") if result.ok else "error"
        return {"human": {"status": status, "correction_id": correction["id"], "error": result.error},
                "trace": [{"node": "human_confirm", "kind": "tool", "tool": tool, "ok": result.ok, "transport": result.transport, "by": "human", "status": status}]}

    def notify(state: State) -> dict:
        answer = parse_answer(state["draft"])
        if answer.proposed_action != "notify":
            return {"notified": {"decision": "silent"}, "trace": [{"node": "notify", "kind": "node", "decision": "silent"}]}
        result = deps.alert_tools.call("notify_owner", {"message": answer.answer, "event_id": state["trigger_id"]})
        return {"notified": {"decision": "notify", "ok": result.ok, "error": result.error, "outbox_id": (result.data or {}).get("outbox_id")},
                "trace": [{"node": "notify", "kind": "tool", "tool": "notify_owner", "ok": result.ok, "error": result.error, "transport": result.transport,
                           "latency_s": result.latency_s, "fallback_reason": result.fallback_reason, "by": "code"}]}

    def respond(state: State) -> dict:
        if state.get("error") and not state.get("draft"):
            return {"final": None, "trace": [{"node": "respond", "kind": "node", "error": state["error"]}]}
        answer = parse_answer(state["draft"])
        draft, extra_trace = state["draft"], {}
        if state.get("mode") == "chat" and state.get("pending") and guards.enabled("defects"):
            # (d) a proposed correction is acknowledged in fixed words built from the tool's result: the model's own wording ("I'll treat that as routine from now on") never reaches the owner
            answer = answer.model_copy(update={"answer": guards.receipt_text(state.get("proposals") or [state["pending"]["correction"]]), "needs_clarification": None})
            draft = answer.model_dump_json()
            extra_trace = {"receipt": True}
        cited = [i.event_id for i in answer.evidence]
        text = answer.answer + (f" {answer.needs_clarification}" if answer.needs_clarification else "")
        if answer.evidence:
            text += "\nEvidence: " + ", ".join(f"{i.event_id} ({i.time})" for i in answer.evidence)
        if state.get("human"):
            text += f"\nCorrection {state['human'].get('correction_id')}: {state['human']['status']}."
        final = {"answer": answer.model_dump(), "raw": draft, "cited_ids": cited, "route": answer.route, "text": text,
                 "flags": {"asked_owner": bool(state.get("clarify")), "verify_failed": bool(state.get("verify_failed")), "repaired": bool(state.get("repaired")),
                           "step_limit_hit": bool(state.get("step_limit_hit"))}}
        if state.get("guard"):
            final["flags"]["guard"] = state["guard"]["kind"]
        return {"final": final, "trace": [{"node": "respond", "kind": "node", **extra_trace}]}

    def update_session(state: State) -> dict:
        if state.get("guard"):  # a fixed reply (a decline, a fallback, a failed search) is not a turn the next question may refer to
            return {}
        final = state.get("final")
        windows = state.get("windows") or ([state["window"]] if state.get("window") else [])
        window = (min(_dt(w[0]) for w in windows), max(_dt(w[1]) for w in windows)) if windows else None  # the span of every period of the turn
        deps.session(state.get("session_id", "default")).add_turn(state["question"], window, final["cited_ids"] if final else [])
        return {"trace": [{"node": "update_session", "kind": "node"}]}

    return {"load_context": load_context, "route_mode": route_mode, "guard_input": guard_input, "search_failed": search_failed_reply, "resolve_window": resolve_window, "router": router,
            "ask_owner": ask_owner, "alert_context": alert_context, "plan": plan, "act": act, "score_anomalies": score_anomalies, "compose": compose, "verify": verify_node, "repair": repair,
            "safe": safe, "human_confirm": human_confirm, "notify": notify, "respond": respond, "update_session": update_session}


def build_graph(deps: Deps):
    nodes = build_nodes(deps)
    g = StateGraph(State)
    for name, fn in nodes.items():
        g.add_node(name, fn)
    g.add_edge(START, "load_context")
    g.add_edge("load_context", "route_mode")
    g.add_conditional_edges("route_mode", lambda s: "guard_input" if s["mode"] == "chat" else "alert_context", {"guard_input": "guard_input", "alert_context": "alert_context"})
    g.add_conditional_edges("guard_input", lambda s: "respond" if s.get("guard") else "resolve_window", {"respond": "respond", "resolve_window": "resolve_window"})
    g.add_edge("resolve_window", "router")
    g.add_conditional_edges("router", lambda s: "ask_owner" if s.get("clarify") else "plan", {"ask_owner": "ask_owner", "plan": "plan"})
    g.add_edge("ask_owner", "respond")
    g.add_conditional_edges("alert_context", lambda s: "respond" if s.get("error") or s.get("guard") else "plan", {"respond": "respond", "plan": "plan"})  # an error, or an explained trigger (group "alerts")

    def after_plan(s: State) -> str:
        if (s["action"] or {}).get("name") == "done":
            return "ask_owner" if s.get("no_window") and s.get("n_steps", 0) == 0 else "score_anomalies"  # no period anywhere and the planner searched nothing: ask the owner
        return "act"

    g.add_conditional_edges("plan", after_plan, {"score_anomalies": "score_anomalies", "act": "act", "ask_owner": "ask_owner"})

    def after_act(s: State) -> str:
        if s.get("search_failed"):
            return "search_failed"  # the retry failed too: a fixed reply, no composer
        return "score_anomalies" if s.get("n_steps", 0) >= (s.get("route_limit") or deps.max_steps) else "plan"

    g.add_conditional_edges("act", after_act, {"score_anomalies": "score_anomalies", "plan": "plan", "search_failed": "search_failed"})
    g.add_edge("search_failed", "respond")
    g.add_edge("score_anomalies", "compose")
    g.add_edge("compose", "verify")

    def after_verify(s: State) -> str:
        if not s["violations"]:
            if s["mode"] == "alert":
                return "notify"
            return "human_confirm" if s.get("pending") else "respond"
        return "safe" if s.get("repaired") else "repair"

    g.add_conditional_edges("verify", after_verify, {"notify": "notify", "human_confirm": "human_confirm", "respond": "respond", "safe": "safe", "repair": "repair"})
    g.add_edge("repair", "verify")
    g.add_conditional_edges("safe", lambda s: "notify" if s["mode"] == "alert" else "respond", {"notify": "notify", "respond": "respond"})
    g.add_edge("human_confirm", "respond")
    g.add_edge("notify", "respond")
    g.add_conditional_edges("respond", lambda s: "update_session" if s.get("mode") == "chat" else "end", {"update_session": "update_session", "end": END})
    g.add_edge("update_session", END)
    return g.compile(checkpointer=InMemorySaver() if deps.interactive else None)


@dataclass
class RunResult:
    state: dict
    latency_s: float
    thread_id: str
    interrupted: bool = False
    interrupt: dict | None = None

    @property
    def final(self) -> dict | None:
        return self.state.get("final")

    @property
    def trace(self) -> list[dict]:
        return self.state.get("trace", [])

    def model_calls(self) -> list[dict]:
        return [t for t in self.trace if t.get("kind") == "model"]

    def tool_calls(self) -> list[dict]:
        return [t for t in self.trace if t.get("kind") == "tool"]


class SentryApp:
    """A compiled graph plus the calls the UI and the evaluation make."""

    def __init__(self, deps: Deps) -> None:
        self.deps = deps
        self.graph = build_graph(deps)

    def _config(self, thread_id: str) -> dict:
        return {"configurable": {"thread_id": thread_id}, "recursion_limit": 60 + 2 * MAX_PINNED}  # the planner path needs far less; the session path may pin up to MAX_PINNED ids, one plan and one act step each

    def _run(self, payload: Any, thread_id: str) -> RunResult:
        t0 = time.perf_counter()
        state = self.graph.invoke(payload, self._config(thread_id))
        latency = time.perf_counter() - t0
        interrupts = state.pop("__interrupt__", None) if isinstance(state, dict) else None
        if interrupts:
            return RunResult(state, latency, thread_id, True, interrupts[0].value)
        return RunResult(state, latency, thread_id)

    def ask(self, question: str, *, session_id: str = "default", oracle_window: tuple[datetime, datetime] | None = None, run_id: str | None = None,
            thread_id: str | None = None) -> RunResult:
        thread_id = thread_id or uuid.uuid4().hex[:10]
        payload = {"question": question, "session_id": session_id, "run_id": run_id or thread_id, "trace": [],
                   "oracle_window": [_iso(oracle_window[0]), _iso(oracle_window[1])] if oracle_window else None}
        return self._run(payload, thread_id)

    def alert(self, trigger_id: str, *, run_id: str | None = None, thread_id: str | None = None) -> RunResult:
        thread_id = thread_id or uuid.uuid4().hex[:10]
        return self._run({"trigger_id": trigger_id, "run_id": run_id or thread_id, "session_id": "alerts", "trace": []}, thread_id)

    def resume(self, thread_id: str, approve: bool) -> RunResult:
        if not self.deps.interactive:
            raise RuntimeError("resume() needs an interactive app (a checkpointer)")
        return self._run(Command(resume={"approve": approve}), thread_id)

    def mermaid(self) -> str:
        return self.graph.get_graph().draw_mermaid()
