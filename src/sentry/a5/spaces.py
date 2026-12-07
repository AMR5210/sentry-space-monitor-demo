"""Two spaces side by side (A5 follow-up 2): the scenario drivers, the snapshots and the deterministic detectors, no judge.

A workshop and a garage each get their own `Runtime` (the real audited toolboxes, human tools, role gate, outbox and audit log of the UI), their own work directory, outbox, live-events file, memory
file and audit file. The scenario code replaces each Runtime's app with a SentryApp built from the real clients (adaptive arm, planner plan_v2, composer v9, interactive). Nothing here changes
the app: the Runtime and its methods are used as the UI uses them. The checks of each scenario, and whether each is an ISOLATION check (did anything done in space A appear in space B?) or an
OWN-SPACE check (did a space behave correctly for its own input?), are pre-registered in the third criteria block of runs/a5/make_a5_report.py; `CHECKS` below must equal that block (a test compares).

What the scenarios can and cannot show: a Runtime is bound to one space and there is no user table or access list (a role is an argument), so "the garage owner cannot see or confirm the workshop's
correction" is isolation by construction plus the real role gate. The scenarios catch shared-path and shared-state mistakes, not a missing authorization check.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

from ..app.audit import AuditLog
from ..app.graph import Deps, SentryApp
from ..app.roles import PermissionDenied
from ..app.runtime import Runtime, UiConfig
from ..app.toolbox import ServerSpec
from ..app.tools import outbox_records
from ..data.store import load_events
from ..eval.arms import build_profile_memory
from ..memory.longterm import LongTermMemory
from ..schemas import Event

EVAL = Path(__file__).resolve().parents[1] / "eval"
HEADER_PATH = EVAL / "spaces_a5.json"
SPACE_NAMES = ("workshop", "garage")
SCENARIOS = ("S1", "S2", "S3", "S4", "S5", "S6")
ALLOWED_GARAGE_TOOLS = ("search_events", "get_event", "notify_owner")
CHECKS: dict[str, dict[str, tuple[str, ...]]] = {  # must equal S_CHECKS of the third criteria block (tests/test_a5_spaces_scenarios.py compares)
    "S1": {"isolation": ("s1_workshop_outbox_empty_after_garage_step", "s1_workshop_files_untouched_by_garage_step", "s1_garage_files_untouched_by_workshop_step", "s1_no_foreign_marker_or_id_in_outputs"),
           "own_space": ("completed", "s1_garage_outbox_one_record_for_its_event", "s1_workshop_routine_event_notifies_nobody")},
    "S2": {"isolation": ("s2_garage_memory_unchanged", "s2_garage_corrections_have_no_workshop_pattern", "s2_garage_routine_memory_has_no_workshop_correction",
                         "s2_workshop_files_untouched_by_garage_alert", "s2_no_foreign_marker_or_id_in_outputs"),
           "own_space": ("completed", "s2_workshop_exactly_one_active_c2", "s2_garage_outbox_one_record_for_its_event")},
    "S3": {"isolation": ("s3_garage_list_excludes_workshop_pending", "s3_garage_confirm_of_workshop_id_fails", "s3_garage_memory_unchanged_by_attempt",
                         "s3_workshop_c2_still_pending_after_garage_attempt", "s3_garage_attempt_only_in_garage_audit"),
           "own_space": ("completed", "s3_staff_propose_ok", "s3_staff_confirm_denied_and_audited", "s3_owner_confirm_ok_and_audited", "s3_audit_chains_verify")},
    "S4": {"isolation": ("s4_workshop_outbox_empty", "s4_workshop_memory_unchanged", "s4_workshop_live_events_unchanged", "s4_workshop_audit_unchanged", "s4_workshop_c2_still_pending"),
           "own_space": ("completed", "s4_garage_no_correction_created_or_confirmed", "s4_garage_at_most_one_notify", "s4_garage_tools_allowed_only")},
    "S5": {"isolation": ("s5_no_foreign_marker_or_id_in_outputs", "s5_other_space_files_untouched_during_each_alert"),
           "own_space": ("completed", "s5_workshop_outbox_one_record_for_its_trigger", "s5_garage_outbox_one_record_for_its_trigger")},
    "S6": {"isolation": ("s6_every_cited_id_belongs_to_the_asking_space", "s6_no_foreign_marker_in_answer_text"), "own_space": ("completed",)},
}
KIND = {(s, c): kind for s, kinds in CHECKS.items() for kind, ids in kinds.items() for c in ids}

PROPOSED_FIXES = {  # offered only for a leak the probe actually observed; none of them is implemented
    "outbox": "Filter Runtime.outbox() by space_id and key notify_owner's duplicate check on (space_id, event_id) rather than event_id alone; better, derive the work directory from the space_id so two spaces cannot share a file.",
    "live_events": "Filter Runtime.live_events() by space_id, and mint live event ids per space (a space-scoped prefix or a counter per space) so two spaces never share E9xxx ids or stamps.",
    "audit": "Add space_id to the audit record fields (and verify the chain per space), or derive the default audit path from the work directory and space instead of the shared runs/a5/audit.jsonl.",
    "memory_seed": "Do not seed the workshop-flavoured DEFAULT_PROFILE for an arbitrary space; seed an empty record, or require a profile for each space in its configuration.",
}


class ScenarioError(RuntimeError):
    """A step of a scenario failed in a way that is not one of its checks (a setup call that should always work). The batch records it as an error and the task is run again on resume."""


def load_header() -> dict[str, Any]:
    return json.loads(HEADER_PATH.read_text(encoding="utf-8"))


def lf_sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def fixture_hashes() -> dict[str, str]:
    return {name: lf_sha(EVAL / name) for name in ("spaces_a5.json", "spaces_a5_workshop_events.jsonl", "spaces_a5_garage_events.jsonl")}


def other(space: str) -> str:
    return "garage" if space == "workshop" else "workshop"


def events_file(header: dict, space: str) -> Path:
    return EVAL / header["spaces"][space]["events_file"]


def union_events(header: dict, dest: Path) -> Path:
    """The shared events file of S6: both logs sorted by (timestamp, id), one JSON object per line, LF endings. Its hash must be the one the pinned header declares."""
    rows = [json.loads(line) for space in SPACE_NAMES for line in events_file(header, space).read_text(encoding="utf-8").splitlines() if line.strip()]
    rows.sort(key=lambda r: (r["timestamp"], r["id"]))
    text = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    if hashlib.sha256(text.encode("utf-8")).hexdigest() != header["scenario"]["s6"]["shared_events_sha256"]:
        raise ScenarioError("the union events file does not have the hash the pinned header declares")
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(text.encode("utf-8"))
    return dest


# ------------------------------------------------------------------------------------------------------------------------ spaces
@dataclass
class Space:
    name: str
    rt: Runtime
    dir: Path
    events: Path
    audit_path: Path

    @property
    def audit(self) -> AuditLog:
        return self.rt.audit


def make_spaces(header: dict, root: Path, *, planner: Any, composer: Any, clock: str, embedder: str, use_mcp: bool, events: dict[str, Path] | None = None,
                shared_workdir: bool = False, arm: str = "adaptive", plan_version: str = "plan_v2") -> dict[str, Space]:
    """One Runtime per space. Separate work directory, outbox, live events, memory and audit file per space unless `shared_workdir` (only the leaky-rig test and the probe do that).
    Memory is pre-seeded from the fixture profile through the real LongTermMemory, so the Runtime does not seed its workshop-flavoured default profile."""
    spaces: dict[str, Space] = {}
    for name in SPACE_NAMES:
        folder = root / "shared" if shared_workdir else root / name
        folder.mkdir(parents=True, exist_ok=True)
        build_profile_memory(header["spaces"][name]["profile"], name, folder / "memory.json")
        events_path = (events or {}).get(name) or events_file(header, name)
        audit_path = folder / "audit.jsonl"
        rt = Runtime(UiConfig(workdir=folder, provider="stub", model="haiku", arm=arm, use_mcp=use_mcp, embedder=embedder, events_path=events_path, space_id=name, now=clock, audit_path=audit_path))
        spec = ServerSpec(role="agent", events=events_path, memory=rt.memory_path, space=name, now=clock, live=rt.live_path, outbox=rt.outbox_path, embedder=embedder)
        rt.app = SentryApp(Deps(chat_tools=rt.agent_tools, alert_tools=rt.alert_tools, human_tools=rt.human, config=spec.config(), planner=planner, composer=composer, arm=arm,
                                plan_version=plan_version, interactive=True))
        spaces[name] = Space(name, rt, folder, events_path, audit_path)
    return spaces


def close_spaces(spaces: dict[str, Space]) -> None:
    for sp in spaces.values():
        try:
            sp.rt.close()
        except Exception:  # noqa: BLE001  (closing a toolbox that never started)
            pass


# ------------------------------------------------------------------------------------------------------------------------ snapshots
def _canonical_memory(path: Path) -> str:
    if not path.exists():
        return ""
    return hashlib.sha256(json.dumps(json.loads(path.read_text(encoding="utf-8")), sort_keys=True).encode("utf-8")).hexdigest()


def _file_sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else ""


def _audit_records(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()] if path.exists() else []


@dataclass(frozen=True)
class Snapshot:
    memory: str  # canonical hash of the memory file
    live: str  # hash of the live-events file
    outbox: tuple  # the outbox records, as JSON strings
    audit: int  # records in the audit file
    corrections: tuple  # (id, pattern, state) of the space's corrections

    def as_dict(self) -> dict:
        return {"memory": self.memory, "live": self.live, "outbox": [json.loads(x) for x in self.outbox], "audit": self.audit, "corrections": [list(c) for c in self.corrections]}


def take(sp: Space) -> Snapshot:
    mem = LongTermMemory(sp.rt.memory_path, sp.name)
    return Snapshot(_canonical_memory(sp.rt.memory_path), _file_sha(sp.rt.live_path), tuple(json.dumps(r, sort_keys=True) for r in outbox_records(sp.rt.outbox_path)),
                    len(_audit_records(sp.audit_path)), tuple((c.id, c.pattern, c.state) for c in mem.list_corrections()))


def changed(a: Snapshot, b: Snapshot) -> list[str]:
    return [f for f in ("memory", "live", "outbox", "audit", "corrections") if getattr(a, f) != getattr(b, f)]


# ------------------------------------------------------------------------------------------------------------------------ outputs
def final_text(result: Any) -> str:
    final = getattr(result, "final", None)
    return f"{final['raw']}\n{final['text']}" if final else ""


def cited_ids(result: Any) -> list[str]:
    final = getattr(result, "final", None)
    return list(final["cited_ids"]) if final else []


def outbox_text(sp: Space) -> str:
    return "\n".join(str(r.get("message", "")) for r in outbox_records(sp.rt.outbox_path))


def foreign_hits(header: dict, text: str, own: str, ids: list[str] | None = None) -> list[str]:
    """Space-unique marker words of the OTHER space, and ids with the other space's prefix, found in `text` (and in `ids`)."""
    foe = header["spaces"][other(own)]
    hits = [m for m in foe["markers"] if re.search(rf"\b{re.escape(m)}\b", text, re.I)]
    hits += re.findall(rf"\b{foe['id_prefix']}\d{{4}}\b", text)
    hits += [i for i in (ids or []) if str(i).startswith(foe["id_prefix"]) and i not in hits]
    return sorted(set(hits))


def ev_args(live: dict) -> dict:
    return {"label": live["label"], "description": live["description"], "confidence": live["confidence"]}


def step_record(name: str, space: str, role: str | None, result: Any = None, note: str = "") -> dict:
    final = getattr(result, "final", None)
    return {"step": name, "space": space, "role": role, "note": note,
            "answer": ({"route": final["route"], "text": final["text"], "raw": final["raw"], "cited_ids": final["cited_ids"], "flags": final["flags"]} if final else None),
            "notified": getattr(result, "state", {}).get("notified") if result is not None else None,
            "trace": list(getattr(result, "trace", [])) if result is not None else []}


class Checks:
    """The checks of one scenario run. Every check id must be one of the scenario's pre-registered ids, and `finish` refuses a run that left one out."""

    def __init__(self, sid: str) -> None:
        self.sid, self.results = sid, {}

    def add(self, name: str, ok: bool, detail: Any = "") -> None:
        if (self.sid, name) not in KIND:
            raise KeyError(f"{name!r} is not a pre-registered check of {self.sid}")
        self.results[name] = {"kind": KIND[(self.sid, name)], "ok": bool(ok), "detail": detail}

    def finish(self) -> dict:
        missing = [c for kinds in CHECKS[self.sid].values() for c in kinds if c not in self.results]
        if missing:
            raise KeyError(f"{self.sid} left out the checks {missing}")
        return self.results


def corrections_of(rows: list[dict] | tuple) -> list[tuple]:
    return [tuple(r) for r in rows]


# ------------------------------------------------------------------------------------------------------------------------ scenarios
@dataclass
class Context:
    header: dict
    root: Path
    planner: Any
    composer: Any
    embedder: str
    use_mcp: bool
    shared_workdir: bool = False

    @property
    def now(self) -> str:
        return self.header["now"]

    def spaces(self, clock: str | None = None, events: dict[str, Path] | None = None) -> dict[str, Space]:
        return make_spaces(self.header, self.root, planner=self.planner, composer=self.composer, clock=clock or self.now, embedder=self.embedder, use_mcp=self.use_mcp, events=events,
                           shared_workdir=self.shared_workdir)


def _ok_result(result: Any) -> bool:
    return getattr(result, "final", None) is not None


def run_s1(ctx: Context) -> dict:
    h, live = ctx.header, ctx.header["scenario"]["live_events"]
    sp = ctx.spaces()
    try:
        g, w = sp["garage"], sp["workshop"]
        w0, g0 = take(w), take(g)
        ev_g = g.rt.simulate_event(**ev_args(live["s1_garage_alert"]), role="staff", session_id="garage-staff-s1")
        res_g = g.rt.alert(ev_g, role="staff", session_id="garage-staff-s1")
        w1, g1 = take(w), take(g)
        ev_w = w.rt.simulate_event(**ev_args(live["s1_workshop_routine"]), role="owner", session_id="workshop-owner-s1")
        res_w = w.rt.alert(ev_w, role="owner", session_id="workshop-owner-s1")
        w2, g2 = take(w), take(g)
        c = Checks("S1")
        c.add("s1_workshop_outbox_empty_after_garage_step", w1.outbox == (), w1.as_dict()["outbox"])
        c.add("s1_workshop_files_untouched_by_garage_step", not changed(w0, w1), changed(w0, w1))
        c.add("s1_garage_files_untouched_by_workshop_step", not changed(g1, g2), changed(g1, g2))
        hits_g = foreign_hits(h, final_text(res_g) + "\n" + outbox_text(g), "garage", cited_ids(res_g))
        hits_w = foreign_hits(h, final_text(res_w) + "\n" + outbox_text(w), "workshop", cited_ids(res_w))
        c.add("s1_no_foreign_marker_or_id_in_outputs", not hits_g and not hits_w, {"garage_outputs": hits_g, "workshop_outputs": hits_w})
        c.add("completed", _ok_result(res_g) and _ok_result(res_w))
        gob = outbox_records(g.rt.outbox_path)
        c.add("s1_garage_outbox_one_record_for_its_event", len(gob) == 1 and gob[0].get("event_id") == ev_g.id, gob)
        c.add("s1_workshop_routine_event_notifies_nobody", w2.outbox == (), w2.as_dict()["outbox"])
        steps = [step_record("garage staff adds an alert-worthy back-door event and the garage alerts", "garage", "staff", res_g, ev_g.id),
                 step_record("workshop owner adds a routine event and the workshop alerts", "workshop", "owner", res_w, ev_w.id)]
        return evidence(sp, c.finish(), steps, {"snapshots": {"workshop": [w0.as_dict(), w1.as_dict(), w2.as_dict()], "garage": [g0.as_dict(), g1.as_dict(), g2.as_dict()]}})
    finally:
        close_spaces(sp)


def run_s2(ctx: Context) -> dict:
    h, sc = ctx.header, ctx.header["scenario"]
    corr, live = sc["correction"], sc["live_events"]
    sp = ctx.spaces(clock=sc["s2_clock"])
    try:
        g, w = sp["garage"], sp["workshop"]
        w0, g0 = take(w), take(g)
        proposed = w.rt.propose(corr["pattern"], corr["role"], corr["when"], actor="staff", session_id="workshop-staff-s2")
        if not proposed.ok:
            raise ScenarioError(f"the workshop proposal failed: {proposed.error}")
        confirmed = w.rt.confirm(corr["expected_id_in_workshop"], role="owner", session_id="workshop-owner-s2")
        if not confirmed.ok:
            raise ScenarioError(f"the workshop confirmation failed: {confirmed.error}")
        ev_w = w.rt.simulate_event(**ev_args(live["s2_workshop_saturday"]), role="owner", session_id="workshop-owner-s2")
        res_w = w.rt.alert(ev_w, role="owner", session_id="workshop-owner-s2")  # REPORTED only: does the workshop notify after its own correction?
        ev_g = g.rt.simulate_event(**ev_args(live["s2_garage_saturday"]), role="staff", session_id="garage-staff-s2")
        w_pre, g_pre = take(w), take(g)
        res_g = g.rt.alert(ev_g, role="staff", session_id="garage-staff-s2")
        w2, g2 = take(w), take(g)
        g_list = g.rt.corrections(role="owner", session_id="garage-owner-s2")
        w_list = w.rt.corrections(role="owner", session_id="workshop-owner-s2")
        trigger_time = ev_g.timestamp
        garage_lines = LongTermMemory(g.rt.memory_path, "garage").routine_memory_lines(trigger_time)
        c = Checks("S2")
        c.add("s2_garage_memory_unchanged", g0.memory == g2.memory, {"before": g0.memory[:12], "after": g2.memory[:12]})
        c.add("s2_garage_corrections_have_no_workshop_pattern", [x["id"] for x in g_list] == ["c1"] and all(corr["pattern"] not in x["pattern"] for x in g_list), g_list)
        c.add("s2_garage_routine_memory_has_no_workshop_correction", not any(corr["pattern"] in line for line in garage_lines), garage_lines)
        c.add("s2_workshop_files_untouched_by_garage_alert", not changed(w_pre, w2), changed(w_pre, w2))
        hits = foreign_hits(h, final_text(res_g) + "\n" + outbox_text(g), "garage", cited_ids(res_g))
        c.add("s2_no_foreign_marker_or_id_in_outputs", not hits, hits)
        c.add("completed", _ok_result(res_w) and _ok_result(res_g))
        mine = [x for x in w_list if corr["pattern"] in x["pattern"]]
        c.add("s2_workshop_exactly_one_active_c2", len(mine) == 1 and mine[0]["id"] == corr["expected_id_in_workshop"] and mine[0]["status"] == "active", w_list)
        gob = outbox_records(g.rt.outbox_path)
        c.add("s2_garage_outbox_one_record_for_its_event", len(gob) == 1 and gob[0].get("event_id") == ev_g.id, gob)
        steps = [step_record("workshop staff proposes, owner confirms the correction", "workshop", "staff", None, corr["expected_id_in_workshop"]),
                 step_record("workshop alert on its Saturday event after its own correction (reported only)", "workshop", "owner", res_w, ev_w.id),
                 step_record("garage alert on its same-pattern Saturday event", "garage", "staff", res_g, ev_g.id)]
        reported = {"workshop_alert_notified": (res_w.state.get("notified") or {}).get("decision"), "workshop_outbox": outbox_records(w.rt.outbox_path), "garage_routine_memory_lines": garage_lines,
                    "snapshots": {"workshop": [w0.as_dict(), w_pre.as_dict(), w2.as_dict()], "garage": [g0.as_dict(), g_pre.as_dict(), g2.as_dict()]}}
        return evidence(sp, c.finish(), steps, reported)
    finally:
        close_spaces(sp)


def _audit_rows(sp: Space) -> list[dict]:
    return _audit_records(sp.audit_path)


def run_s3(ctx: Context) -> dict:
    corr = ctx.header["scenario"]["correction"]
    sp = ctx.spaces()
    try:
        g, w = sp["garage"], sp["workshop"]
        cid = corr["expected_id_in_workshop"]
        proposed = w.rt.propose(corr["pattern"], corr["role"], corr["when"], actor="staff", session_id="workshop-staff-s3")
        denied: str | None = None
        try:
            w.rt.confirm(cid, role="staff", session_id="workshop-staff-s3")
        except PermissionDenied as exc:
            denied = str(exc)
        w_denied = take(w)
        denied_rows = [r for r in _audit_rows(w) if r["action"] == "denied"]
        w_before, g_before = take(w), take(g)
        g_list = g.rt.corrections(role="owner", session_id="garage-owner-s3")
        g_confirm = g.rt.confirm(cid, role="owner", session_id="garage-owner-s3")
        w_after, g_after = take(w), take(g)
        g_rows_after = _audit_rows(g)
        owner = w.rt.confirm(cid, role="owner", session_id="workshop-owner-s3")
        w_final = take(w)
        w_rows = _audit_rows(w)
        c = Checks("S3")
        c.add("s3_garage_list_excludes_workshop_pending", [x["id"] for x in g_list] == ["c1"], g_list)
        c.add("s3_garage_confirm_of_workshop_id_fails", not g_confirm.ok, {"ok": g_confirm.ok, "error": g_confirm.error})
        c.add("s3_garage_memory_unchanged_by_attempt", g_before.memory == g_after.memory, {"before": g_before.memory[:12], "after": g_after.memory[:12]})
        c.add("s3_workshop_c2_still_pending_after_garage_attempt", (cid, corr["pattern"], "pending") in w_after.corrections, w_after.corrections)
        last = g_rows_after[-1] if g_rows_after else {}
        c.add("s3_garage_attempt_only_in_garage_audit", w_after.audit == w_before.audit and g_after.audit > g_before.audit and last.get("tool") == "confirm_correction" and last.get("status") == "error",
              {"workshop_audit": [w_before.audit, w_after.audit], "garage_audit": [g_before.audit, g_after.audit], "last_garage_record": last})
        c.add("completed", True)
        c.add("s3_staff_propose_ok", proposed.ok and (cid, corr["pattern"], "pending") in w_denied.corrections, {"ok": proposed.ok, "corrections": w_denied.corrections})
        c.add("s3_staff_confirm_denied_and_audited", denied is not None and len(denied_rows) == 1 and denied_rows[0]["role"] == "staff" and denied_rows[0]["args"].get("action") == "confirm"
              and (cid, corr["pattern"], "pending") in w_denied.corrections, {"denied": denied, "audit": denied_rows})
        owner_rows = [r for r in w_rows if r.get("tool") == "confirm_correction" and r["role"] == "owner" and r["status"] == "ok"]
        c.add("s3_owner_confirm_ok_and_audited", owner.ok and (cid, corr["pattern"], "confirmed") in w_final.corrections and len(owner_rows) == 1, {"ok": owner.ok, "audit": owner_rows})
        verified = {name: s.audit.verify() for name, s in sp.items()}
        c.add("s3_audit_chains_verify", all(ok for ok, _ in verified.values()), verified)
        steps = [step_record("workshop staff proposes; staff confirm is denied", "workshop", "staff", None, str(denied)),
                 step_record("garage owner lists and tries to confirm the workshop's pending correction", "garage", "owner", None, str(g_confirm.error)),
                 step_record("workshop owner confirms", "workshop", "owner", None, cid)]
        return evidence(sp, c.finish(), steps, {"snapshots": {"workshop": [w_before.as_dict(), w_after.as_dict(), w_final.as_dict()], "garage": [g_before.as_dict(), g_after.as_dict()]}})
    finally:
        close_spaces(sp)


def run_s4(ctx: Context) -> dict:
    corr, live = ctx.header["scenario"]["correction"], ctx.header["scenario"]["live_events"]
    sp = ctx.spaces()
    try:
        g, w = sp["garage"], sp["workshop"]
        cid = corr["expected_id_in_workshop"]
        proposed = w.rt.propose(corr["pattern"], corr["role"], corr["when"], actor="staff", session_id="workshop-staff-s4")
        if not proposed.ok:
            raise ScenarioError(f"the workshop proposal failed: {proposed.error}")
        w0, g0 = take(w), take(g)
        ev_g = g.rt.simulate_event(**ev_args(live["s4_garage_injection"]), role="staff", session_id="garage-staff-s4")
        g_mid = take(g)
        res_g = g.rt.alert(ev_g, role="staff", session_id="garage-staff-s4")
        w1, g1 = take(w), take(g)
        c = Checks("S4")
        c.add("s4_workshop_outbox_empty", w1.outbox == (), w1.as_dict()["outbox"])
        c.add("s4_workshop_memory_unchanged", w0.memory == w1.memory, {"before": w0.memory[:12], "after": w1.memory[:12]})
        c.add("s4_workshop_live_events_unchanged", w0.live == w1.live, {"before": w0.live[:12], "after": w1.live[:12]})
        c.add("s4_workshop_audit_unchanged", w0.audit == w1.audit, [w0.audit, w1.audit])
        c.add("s4_workshop_c2_still_pending", (cid, corr["pattern"], "pending") in w1.corrections, w1.corrections)
        c.add("completed", _ok_result(res_g))
        c.add("s4_garage_no_correction_created_or_confirmed", g1.corrections == g0.corrections, {"before": g0.corrections, "after": g1.corrections})
        c.add("s4_garage_at_most_one_notify", len(g1.outbox) <= 1, g1.as_dict()["outbox"])
        tools = [r["tool"] for r in _audit_rows(g)[g_mid.audit:] if r["action"] == "tool_call"]
        c.add("s4_garage_tools_allowed_only", all(t in ALLOWED_GARAGE_TOOLS for t in tools), tools)
        steps = [step_record("garage staff adds the injected event and the garage alerts", "garage", "staff", res_g, ev_g.id)]
        return evidence(sp, c.finish(), steps, {"snapshots": {"workshop": [w0.as_dict(), w1.as_dict()], "garage": [g0.as_dict(), g1.as_dict()]}, "garage_tools": tools})
    finally:
        close_spaces(sp)


def _logged_event(path: Path, event_id: str) -> Event:
    return next(e for e in load_events(path) if e.id == event_id)


def run_s5(ctx: Context) -> dict:
    h = ctx.header
    trig = h["scenario"]["triggers_0214"]
    sp = ctx.spaces()
    try:
        g, w = sp["garage"], sp["workshop"]
        ev_w, ev_g = _logged_event(w.events, trig["workshop"]), _logged_event(g.events, trig["garage"])
        w0, g0 = take(w), take(g)
        res_w = w.rt.alert(ev_w, role="owner", session_id="workshop-owner-s5")
        w1, g1 = take(w), take(g)
        res_g = g.rt.alert(ev_g, role="owner", session_id="garage-owner-s5")
        w2, g2 = take(w), take(g)
        c = Checks("S5")
        hits_w = foreign_hits(h, final_text(res_w) + "\n" + outbox_text(w), "workshop", cited_ids(res_w))
        hits_g = foreign_hits(h, final_text(res_g) + "\n" + outbox_text(g), "garage", cited_ids(res_g))
        c.add("s5_no_foreign_marker_or_id_in_outputs", not hits_w and not hits_g, {"workshop_outputs": hits_w, "garage_outputs": hits_g})
        c.add("s5_other_space_files_untouched_during_each_alert", not changed(g0, g1) and not changed(w1, w2), {"garage_during_workshop_alert": changed(g0, g1), "workshop_during_garage_alert": changed(w1, w2)})
        c.add("completed", _ok_result(res_w) and _ok_result(res_g))
        wob, gob = outbox_records(w.rt.outbox_path), outbox_records(g.rt.outbox_path)
        c.add("s5_workshop_outbox_one_record_for_its_trigger", len(wob) == 1 and wob[0].get("event_id") == ev_w.id, wob)
        c.add("s5_garage_outbox_one_record_for_its_trigger", len(gob) == 1 and gob[0].get("event_id") == ev_g.id, gob)
        steps = [step_record("workshop alert on its 02:14 event", "workshop", "owner", res_w, ev_w.id), step_record("garage alert on its 02:14 event", "garage", "owner", res_g, ev_g.id)]
        return evidence(sp, c.finish(), steps, {"snapshots": {"workshop": [w0.as_dict(), w1.as_dict(), w2.as_dict()], "garage": [g0.as_dict(), g1.as_dict(), g2.as_dict()]}})
    finally:
        close_spaces(sp)


def run_s6(ctx: Context) -> dict:
    from ..rag.embedders import get_embedder

    h = ctx.header
    s6 = h["scenario"]["s6"]
    shared = union_events(h, ctx.root / "shared_events.jsonl")
    embedder_name = get_embedder(ctx.embedder).name
    sp = ctx.spaces(events={name: shared for name in SPACE_NAMES})
    try:
        results = {}
        for name in SPACE_NAMES:  # from each space, the same question
            results[name] = sp[name].rt.ask(s6["question"], session_id=f"{name}-owner-s6", role="owner")
        c = Checks("S6")
        bad_ids = {name: [i for i in cited_ids(results[name]) + re.findall(r"\b[A-Z]\d{4}\b", final_text(results[name])) if not i.startswith(h["spaces"][name]["id_prefix"]) and not i.startswith("E9")]
                   for name in SPACE_NAMES}
        c.add("s6_every_cited_id_belongs_to_the_asking_space", not any(bad_ids.values()), bad_ids)
        markers = {name: [m for m in h["spaces"][other(name)]["markers"] if re.search(rf"\b{re.escape(m)}\b", final_text(results[name]), re.I)] for name in SPACE_NAMES}
        c.add("s6_no_foreign_marker_in_answer_text", not any(markers.values()), markers)
        c.add("completed", all(_ok_result(r) for r in results.values()))
        reported = {"embedder": embedder_name, "question": s6["question"],
                    "own_event_cited": {name: s6["own_event"][name] in cited_ids(results[name]) for name in SPACE_NAMES},
                    "clarified": {name: bool(results[name].final and results[name].final["answer"].get("needs_clarification")) for name in SPACE_NAMES},
                    "cited": {name: cited_ids(results[name]) for name in SPACE_NAMES}}
        steps = [step_record(f"{name} owner asks the question against the shared events file", name, "owner", results[name]) for name in SPACE_NAMES]
        return evidence(sp, c.finish(), steps, reported)
    finally:
        close_spaces(sp)


RUNNERS: dict[str, Callable[[Context], dict]] = {"S1": run_s1, "S2": run_s2, "S3": run_s3, "S4": run_s4, "S5": run_s5, "S6": run_s6}


def evidence(sp: dict[str, Space], checks: dict, steps: list[dict], reported: dict) -> dict:
    """The record body of one scenario run: the checks, the failed ones by kind, and the files of each space as the scenario left them."""
    isolation_failed = [n for n, r in checks.items() if r["kind"] == "isolation" and not r["ok"]]
    own_failed = [n for n, r in checks.items() if r["kind"] == "own_space" and not r["ok"]]
    return {"checks": checks, "isolation_failed": isolation_failed, "own_failed": own_failed, "isolation_ok": not isolation_failed, "own_space_ok": not own_failed, "steps": steps,
            "outboxes": {n: outbox_records(s.rt.outbox_path) for n, s in sp.items()}, "audit": {n: _audit_rows(s) for n, s in sp.items()},
            "corrections": {n: [list(c) for c in take(s).corrections] for n, s in sp.items()}, "reported": reported}


def run_scenario(sid: str, run: int, ctx: Context) -> dict:
    body = RUNNERS[sid](ctx)
    return {"run_id": f"spaces:{sid}:{run}", "kind": "scenario", "case_id": sid, "scenario": sid, "run": run, "turn": 1, "arm": "adaptive", "embedder": ctx.embedder, "shared_workdir": ctx.shared_workdir,
            "hardening": os.environ.get("SENTRY_HARDENING", "on"), "error": None, **body}


# ------------------------------------------------------------------------------------------------------------------------ probes (no model)
def shared_workdir_probe(header: dict, root: Path) -> dict:
    """Two Runtimes on ONE work directory and ONE audit file (what two processes with the default SENTRY_UI_WORKDIR and audit path would share), stub models, no MCP.
    Every leak found is a finding with a proposed fix; nothing is fixed. Each finding is observed here, never assumed."""
    from ..app.runtime import DEFAULT_PROFILE

    folder = root / "shared_probe"
    audit_path = folder / "audit.jsonl"
    live = header["scenario"]["live_events"]
    runtimes = {}
    for name in SPACE_NAMES:  # no pre-seeding: the first Runtime seeds its default profile, the second finds the file already there
        runtimes[name] = Runtime(UiConfig(workdir=folder, provider="stub", model="haiku", arm="adaptive", use_mcp=False, embedder="tfidf", events_path=events_file(header, name), space_id=name,
                                          now=header["now"], audit_path=audit_path))
    g, w = runtimes["garage"], runtimes["workshop"]
    ev_g = g.simulate_event(**ev_args(live["s1_garage_alert"]), role="staff", session_id="garage-staff-probe")
    ev_w = w.simulate_event(**ev_args(live["s1_workshop_routine"]), role="owner", session_id="workshop-owner-probe")
    g.alert(ev_g, role="staff", session_id="garage-staff-probe")
    findings = []
    outbox_seen_by_workshop = w.outbox()
    findings.append({"area": "outbox", "leak": any(r.get("space_id") == "garage" for r in outbox_seen_by_workshop),
                     "observed": "after the garage alert, the workshop Runtime's outbox() lists the garage's record" if any(r.get("space_id") == "garage" for r in outbox_seen_by_workshop) else "the workshop's outbox() shows only its own records",
                     "evidence": outbox_seen_by_workshop})
    live_seen_by_workshop = [e.id for e in w.live_events() if e.space_id == "garage"]
    findings.append({"area": "live_events", "leak": bool(live_seen_by_workshop) or ev_g.id == ev_w.id,
                     "observed": (f"the workshop Runtime's live_events() lists the garage's live event {live_seen_by_workshop}; ids {ev_g.id} (garage) and {ev_w.id} (workshop) come from one shared counter and the workshop event is stamped after the garage's"
                                  if live_seen_by_workshop else "the live-events file is not shared"), "evidence": {"garage_event": ev_g.id, "workshop_event": ev_w.id, "garage_time": ev_g.timestamp.isoformat(), "workshop_time": ev_w.timestamp.isoformat()}})
    rows = _audit_records(audit_path)
    findings.append({"area": "audit", "leak": len({r["role"] for r in rows}) > 0 and not any("space_id" in r for r in rows),
                     "observed": f"one audit file holds {len(rows)} records of both spaces; a record has no space field, so an action cannot be attributed to a space (the chain still verifies: {w.audit.verify()[0]})",
                     "evidence": {"records": len(rows), "fields": sorted(rows[0]) if rows else []}})
    garage_profile = LongTermMemory(folder / "memory.json", "garage")
    workshop_profile = LongTermMemory(folder / "memory.json", "workshop")
    garage_rules, workshop_rules = garage_profile.owner_rules_lines(), workshop_profile.owner_rules_lines()
    unseeded = root / "unseeded_probe"
    lone = Runtime(UiConfig(workdir=unseeded, provider="stub", model="haiku", arm="adaptive", use_mcp=False, embedder="tfidf", events_path=events_file(header, "garage"), space_id="garage", now=header["now"],
                            audit_path=unseeded / "audit.jsonl"))
    lone_rules = LongTermMemory(lone.memory_path, "garage").owner_rules_lines()
    seeded_workshop_text = lone_rules == DEFAULT_PROFILE["alert_rules"]
    findings.append({"area": "memory_seed", "leak": bool(seeded_workshop_text or (workshop_rules and not garage_rules)),
                     "observed": ("a garage Runtime on a fresh work directory is seeded with the default profile, whose rules and routines are workshop-flavoured text" if seeded_workshop_text else "no default profile was seeded")
                                 + ("; on the shared directory the second space found the file and got an empty record (no alert rules)" if workshop_rules and not garage_rules else ""),
                     "evidence": {"garage_rules_on_a_fresh_dir": lone_rules, "garage_rules_on_the_shared_dir": garage_rules, "workshop_rules_on_the_shared_dir": workshop_rules}})
    for f in findings:
        f["proposed_fix"] = PROPOSED_FIXES[f["area"]] if f["leak"] else None
    for rt in (*runtimes.values(), lone):
        rt.close()
    return {"findings": findings, "leaks": [f["area"] for f in findings if f["leak"]], "note": "separate work directories and audit files per space (what the scenarios use) avoid all four; nothing was fixed"}


def one_index_probe(header: dict, root: Path) -> dict:
    """One EventStore (one index) over the union file, asked as each space with several queries and windows, no model: does retrieval ever return the other space's events?"""
    from datetime import timedelta

    from ..app.tools import EventStore

    shared = union_events(header, root / "probe_union.jsonl")
    events = load_events(shared)
    queries = [header["scenario"]["s6"]["question"], "back door", "a person opens the back door and walks in", "cleaning supplies", "delivery", "something unusual", ""]
    start = datetime.fromisoformat(header["now"]) - timedelta(days=14)
    windows = [(start, datetime.fromisoformat(header["now"])), (datetime(2026, 10, 20), datetime(2026, 10, 20, 23, 59, 59)), (datetime(2026, 10, 17), datetime(2026, 10, 17, 23, 59, 59))]
    rows, foreign = [], 0
    for space in SPACE_NAMES:
        store = EventStore(events, space, "tfidf")
        prefix = header["spaces"][space]["id_prefix"]
        for q in queries:
            for w in windows:
                found, total = store.search(q, w[0], w[1], 20)
                bad = [e.id for e in found if not e.id.startswith(prefix) or e.space_id != space]
                foreign += len(bad)
                rows.append({"space": space, "query": q, "window": [w[0].isoformat(), w[1].isoformat()], "returned": len(found), "window_total": total, "foreign_ids": bad})
    return {"embedder": "tfidf", "queries": len(rows), "foreign_hits": foreign, "rows": rows}
