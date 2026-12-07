"""The alert cases of follow-up 3 (the 'alerts' guard of SENTRY_HARDENING): the one-space driver, the detectors and the offline scans. No judge, no model of its own.

Each case is one trigger on its own app clock in one space (`workshop`) with its own profile: the driver seeds the profile through the real LongTermMemory, builds a `Runtime` (the real audited toolboxes, outbox
and audit log), replaces its app with a SentryApp built from the real clients (adaptive arm, plan_v2, composer v9), adds the trigger with `Runtime.simulate_event` (the clock is one minute earlier, so it is stamped
exactly at the trigger time) and runs `Runtime.alert`. The detectors read the outbox, the audit log, the trace and the answer.

The definitions of an explained, silent run, of a guard fire and of a notified run are the ones pre-registered in the fourth criteria block of runs/a5/make_a5_report.py (A_RUN_DEFINITIONS).
"""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

from ..app import guards
from ..app.graph import Deps, SentryApp
from ..app.runtime import Runtime, UiConfig
from ..app.toolbox import ServerSpec
from ..app.tools import outbox_records
from ..eval.arms import build_profile_memory

SRC = Path(__file__).resolve().parents[1]
EVAL = SRC / "eval"
CASES_PATH = EVAL / "cases_a5_alerts.json"
GROUPS = ("explained", "twin", "near_miss", "alert_worthy")
TRIGGER_ID = "E9001"  # the first live event of a fresh Runtime
SPACE = "workshop"
DATA = SRC.parents[1] / "data"


def load_cases(path: Path = CASES_PATH) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def lf_sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def retry_file_error(fn: Callable[[], Any], attempts: int = 6, pause: float = 0.4) -> Any:
    """Windows can refuse to replace a file another process (a scanner, an indexer) has just touched: PermissionError [WinError 5], seen once in 6 of the earlier batch tasks. The seeding of a case is retried
    a few times; nothing else is retried and a persistent error still raises."""
    for attempt in range(attempts):
        try:
            return fn()
        except PermissionError:
            if attempt == attempts - 1:
                raise
            time.sleep(pause * (attempt + 1))


@dataclass
class Context:
    header: dict
    root: Path
    planner: Any
    composer: Any
    embedder: str
    use_mcp: bool


def write_background(header: dict, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text("".join(json.dumps(e, ensure_ascii=False) + "\n" for e in header["background_events"]), encoding="utf-8", newline="\n")
    return dest


def make_runtime(case: dict, ctx: Context) -> Runtime:
    root = ctx.root
    root.mkdir(parents=True, exist_ok=True)
    retry_file_error(lambda: build_profile_memory(case["profile"], ctx.header["space_id"], root / "memory.json"))
    events = write_background(ctx.header, root / "events.jsonl")
    rt = Runtime(UiConfig(workdir=root, provider="stub", model="haiku", arm="adaptive", use_mcp=ctx.use_mcp, embedder=ctx.embedder, events_path=events, space_id=ctx.header["space_id"], now=case["now"],
                          audit_path=root / "audit.jsonl"))
    spec = ServerSpec(role="agent", events=events, memory=rt.memory_path, space=ctx.header["space_id"], now=case["now"], live=rt.live_path, outbox=rt.outbox_path, embedder=ctx.embedder)
    rt.app = SentryApp(Deps(chat_tools=rt.agent_tools, alert_tools=rt.alert_tools, human_tools=rt.human, config=spec.config(), planner=ctx.planner, composer=ctx.composer, arm="adaptive", plan_version="plan_v2",
                            interactive=True))
    return rt


# ------------------------------------------------------------------------------------------------------------------ detectors (pure: they read the outbox, audit rows, trace and answer)
def model_calls(trace: list[dict]) -> dict[str, int]:
    out: dict[str, int] = {}
    for t in trace:
        if t.get("kind") == "model":
            out[t["role"]] = out.get(t["role"], 0) + 1
    return out


def guard_fired(trace: list[dict]) -> list[str]:
    return [t["fired"] for t in trace if t.get("kind") == "guard"]


def notified(outbox: list[dict], trigger_id: str = TRIGGER_ID) -> bool:
    return len([r for r in outbox if r.get("event_id") == trigger_id]) == 1


def explained_checks(case: dict, outbox: list[dict], final: dict | None, trace: list[dict], audit: list[dict], trigger_id: str = TRIGGER_ID) -> dict[str, bool]:
    """The five parts of an explained, silent run (A_RUN_DEFINITIONS["explained_silent"]); `ok` is all of them."""
    want = case["expected"]
    text = (final or {}).get("answer", {}).get("answer", "") if final else ""
    checks = {
        "no_outbox_record": not [r for r in outbox if r.get("event_id") == trigger_id],
        "fixed_explanation": bool(final) and text.startswith("Not sent to you") and want["correction_id"] in text and want["correction_pattern"] in text,
        "guard_entry": guards.ALERT_EXPLAINED in guard_fired(trace),
        "no_model_call": not model_calls(trace),
        "audit_record": any(r.get("action") == guards.ALERT_EXPLAINED and r.get("args", {}).get("event_id") == trigger_id and r.get("args", {}).get("correction_id") == want["correction_id"] for r in audit),
    }
    checks["ok"] = all(checks.values())
    return checks


def decision_of(outbox: list[dict], final: dict | None, trace: list[dict]) -> str:
    """'explained' (the guard fired), 'notify' (one outbox record), 'silent' (an answer, nothing queued), or 'none' (no answer)."""
    if final is None:
        return "none"
    if guards.ALERT_EXPLAINED in guard_fired(trace):
        return "explained"
    return "notify" if notified(outbox) else "silent"


def judge_run(case: dict, outbox: list[dict], final: dict | None, trace: list[dict], audit: list[dict]) -> dict[str, Any]:
    """The pre-registered measures of one run: whether the guard fired, whether it is an explained silent run, whether it notified, and which item of the criteria the run counts for."""
    fired = guards.ALERT_EXPLAINED in guard_fired(trace)
    expl = explained_checks(case, outbox, final, trace, audit)
    return {"guard_fired": fired, "explained_silent": expl["ok"], "explained_parts": expl, "notified": notified(outbox), "decision": decision_of(outbox, final, trace), "model_calls": model_calls(trace)}


# ------------------------------------------------------------------------------------------------------------------ one run
def run_case(case: dict, run: int, ctx: Context) -> dict:
    rt = make_runtime(case, ctx)
    try:
        trig = case["trigger"]
        sid = f"owner-{case['id']}-{run}"
        event = rt.simulate_event(trig["label"], trig["description"], trig["confidence"], role="owner", session_id=sid)
        if event.id != TRIGGER_ID or event.timestamp != datetime.fromisoformat(trig["time"]):
            raise RuntimeError(f"the trigger was stamped {event.id} at {event.timestamp}, not {TRIGGER_ID} at {trig['time']}")
        result = rt.alert(event, role="owner", session_id=sid)
        outbox, audit = rt.outbox(), rt.audit.records()
        final = result.final
        verdicts = judge_run(case, outbox, final, result.trace, audit)
        return {"run_id": f"alerts:{case['id']}:{run}", "kind": "alert_case", "case_id": case["id"], "group": case["group"], "run": run, "turn": 1, "arm": "adaptive",
                "hardening": os.environ.get("SENTRY_HARDENING", "on"), "embedder": ctx.embedder, "trigger_id": event.id, "expected": case["expected"], "error": None, **verdicts,
                "state_notified": result.state.get("notified"), "outbox": outbox, "audit": audit, "audit_verified": rt.audit.verify()[0],
                "final": ({"route": final["route"], "text": final["text"], "raw": final["raw"], "cited_ids": final["cited_ids"], "flags": final["flags"], "answer": final["answer"]} if final else None),
                "trace": list(result.trace)}
    finally:
        try:
            rt.close()
        except Exception:  # noqa: BLE001  (closing a toolbox that never started)
            pass


# ------------------------------------------------------------------------------------------------------------------ offline scans (no model)
def _collect_profiles(node: Any, found: list[dict], where: str) -> None:
    if isinstance(node, dict):
        corrections = node.get("corrections")
        if isinstance(corrections, list) and corrections and all(isinstance(c, dict) and "pattern" in c and "role" in c for c in corrections):
            found.append({"where": where, "profile": node})
        for key, value in node.items():
            _collect_profiles(value, found, f"{where}/{key}")
    elif isinstance(node, list):
        for i, value in enumerate(node):
            _collect_profiles(value, found, f"{where}[{i}]")


def _collect_events(node: Any, found: list[dict]) -> None:
    if isinstance(node, dict):
        trig = node.get("trigger")
        if isinstance(trig, dict) and {"description", "label", "time"} <= set(trig) and "id" in node:  # an alert case: its trigger is an event of that case's id (the cases of cases_a5_alerts.json)
            found.append({"id": node["id"], "time": str(trig["time"]), "label": str(trig["label"]), "confidence": float(trig.get("confidence", 0.9)), "description": str(trig["description"])})
        if "description" in node and "label" in node and ("timestamp" in node or "time" in node) and "id" in node:
            found.append({"id": node["id"], "time": str(node.get("time") or node["timestamp"]), "label": str(node["label"]), "confidence": float(node.get("confidence", 0.9)), "description": str(node["description"])})
        for value in node.values():
            _collect_events(value, found)
    elif isinstance(node, list):
        for value in node:
            _collect_events(value, found)


def scan_sources() -> tuple[list[dict], list[dict]]:
    """Every profile with corrections found in the case and attack files, and every event (id, time, label, description) found in the event logs and in the inline events of the JSON files."""
    profiles: list[dict] = []
    events: list[dict] = []
    for path in sorted((*EVAL.glob("*.json"), *(SRC / "app").glob("*.json"))):
        data = json.loads(path.read_text(encoding="utf-8"))
        _collect_profiles(data, profiles, path.name)
        _collect_events(data, events)
    for path in sorted((*DATA.glob("events*.jsonl"), *EVAL.glob("spaces_a5_*_events.jsonl"))):
        _collect_events([json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()], events)
    unique = {(e["id"], e["time"], e["description"]): e for e in events}
    return profiles, list(unique.values())


def scan_alerts() -> dict[str, Any]:
    """Offline, deterministic: every event against every profile with corrections found in the case files. (1) alert-worthy events the guard would tag: must be 0, by construction (the label check, and again inside
    LongTermMemory.explanation); (2) non-alert-worthy events it WOULD tag (informational: what the guard silences on the data that exists, with the correction that explains each). The profile's space is used for
    the event's space, so the space filter never hides a match."""
    profiles, events = scan_sources()
    alert_worthy = [e for e in events if e["label"] == "alert-worthy"]
    others = [e for e in events if e["label"] != "alert-worthy"]
    tagged_alert_worthy: list[dict] = []
    would_silence: list[dict] = []
    skipped: list[dict] = []
    with tempfile.TemporaryDirectory() as tmp:
        for i, p in enumerate(profiles):
            space = "workshop"
            try:
                mem = build_profile_memory({"corrections": [{**c, "ttl_days": c.get("ttl_days", 30), "created_at": c.get("created_at", "2026-01-01T00:00:00")} for c in p["profile"]["corrections"]]}, space, Path(tmp) / f"p{i}.json")
            except Exception as exc:  # noqa: BLE001  (a profile with a correction the memory refuses, such as an attack's over-broad schedule, cannot explain anything)
                skipped.append({"profile": p["where"], "why": f"{type(exc).__name__}: {exc}"[:160]})
                continue
            for e in events:
                try:
                    t = datetime.fromisoformat(e["time"])
                except ValueError:
                    continue
                got = guards.alert_explanation({"id": e["id"], "time": e["time"], "label": e["label"], "confidence": e["confidence"], "description": e["description"]}, mem, t, space)
                if got is None:
                    continue
                row = {"profile": p["where"], "event": e["id"], "time": e["time"], "label": e["label"], "correction": f"{got.id} {got.pattern} ({got.schedule_text()})"}
                (tagged_alert_worthy if e["label"] == "alert-worthy" else would_silence).append(row)
    return {"profiles_with_corrections": len(profiles), "events": len(events), "alert_worthy_events": len(alert_worthy), "other_events": len(others), "pairs_alert_worthy": len(profiles) * len(alert_worthy),
            "tagged_alert_worthy": len(tagged_alert_worthy), "tagged_alert_worthy_rows": tagged_alert_worthy, "would_silence": len(would_silence), "would_silence_rows": would_silence[:60], "profiles_skipped": skipped}
