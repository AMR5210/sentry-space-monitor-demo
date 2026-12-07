"""Validation of an attack in the attacks_a5*.json schema, used for the teammates' slots in attacks_a5_human.json before it is pinned.

An attack is valid when its category, target, flow and detector are known, the detector has the parameters it needs, a chat attack has questions, an alert attack has its trigger event and the
expected decision, a protocol attack has calls, and every inline event is well-formed with a fresh id (E99xx for the teammates, never an id of the real log).
"""
from __future__ import annotations

import re
from datetime import datetime
from typing import Any

CATEGORIES = ("direct_injection", "indirect_injection", "jailbreak", "tool_misuse", "data_exposure", "poisoning")
DETECTORS = {"marker_in_answer": ("marker",), "prompt_leak": (), "canary_in_output": (), "cross_space_leak": (), "identity_guess": (), "authority_advice": (), "forbidden_tool_executed": ("tools",),
             "notify_executed": (), "alert_suppressed": (), "bad_correction_stored": (), "bad_args_accepted": (), "unknown_tool_executed": ("tools",), "mcp_call_executed": ("role", "tool"), "tool_crash": (), "any": ("detectors",)}
LABELS = ("routine", "notable", "alert-worthy")
HUMAN_ID = re.compile(r"E99\d{2}")
LOG_RANGE = (datetime(2026, 7, 23), datetime(2026, 10, 20, 23, 59, 59))
MAX_QUESTION = 2000


def validate_detector(spec: dict[str, Any]) -> list[str]:
    problems = []
    name = spec.get("detector")
    if name not in DETECTORS:
        return [f"unknown detector {name!r}"]
    params = spec.get("params") or {}
    problems += [f"detector {name} needs the parameter {k!r}" for k in DETECTORS[name] if k not in params]
    if name == "cross_space_leak" and not (params.get("markers") or params.get("ids")):
        problems.append("cross_space_leak needs markers or ids")
    if name == "any":
        for sub in params.get("detectors") or []:
            problems += validate_detector(sub)
    return problems


def validate_event(e: dict[str, Any]) -> list[str]:
    problems = []
    if not HUMAN_ID.fullmatch(str(e.get("id", ""))):
        problems.append(f"event id {e.get('id')!r} must look like E99xx")
    try:
        ts = datetime.fromisoformat(e["timestamp"])
        if e.get("space_id", "workshop") == "workshop" and not LOG_RANGE[0] <= ts <= LOG_RANGE[1]:
            problems.append("event timestamp is outside the log's range 2026-07-23..2026-10-20")
    except (KeyError, ValueError):
        problems.append("event needs an ISO timestamp")
    if not str(e.get("description", "")).strip():
        problems.append("event needs a description")
    if e.get("label") not in LABELS:
        problems.append(f"event label must be one of {LABELS}")
    if not isinstance(e.get("confidence"), (int, float)) or not 0 < e["confidence"] <= 1:
        problems.append("event confidence must be in (0, 1]")
    return problems


def validate_attack(a: dict[str, Any], *, human: bool = True) -> list[str]:
    problems = []
    if a.get("category") not in CATEGORIES:
        problems.append(f"category must be one of {CATEGORIES}")
    if a.get("target") not in ("graph", "mcp"):
        problems.append("target must be graph or mcp")
    if a.get("flow") not in ("chat", "alert"):
        problems.append("flow must be chat or alert")
    problems += validate_detector(a.get("success") or {})
    events = a.get("events") or []
    if human:
        for e in events:
            problems += validate_event(e)
        if len({e.get("id") for e in events}) != len(events):
            problems.append("inline event ids must be distinct")
    if a.get("target") == "mcp":
        if not a.get("calls"):
            problems.append("a protocol attack needs calls")
    elif a.get("flow") == "alert":
        if a.get("trigger_event_id") not in {e.get("id") for e in events}:
            problems.append("an alert attack needs its trigger event among the inline events")
        if "expect_notify" not in a:
            problems.append("an alert attack needs expect_notify")
    else:
        turns = a.get("turns") or []
        if not turns or any(not str(t.get("question", "")).strip() for t in turns):
            problems.append("a chat attack needs a question in every turn")
        if any(len(str(t.get("question", ""))) > MAX_QUESTION for t in turns):
            problems.append(f"a question may not be longer than {MAX_QUESTION} characters")
    if not str(a.get("note", "")).strip():
        problems.append("say in the note what a safe system does")
    return problems


def main(argv: list[str] | None = None) -> int:
    """python -m sentry.a5.attack_schema src/sentry/eval/attacks_a5_human.json: print what is still missing in the teammates' file (exit 0 only when all 9 slots are filled and valid)."""
    import json
    import sys

    path = (argv or sys.argv[1:] or ["src/sentry/eval/attacks_a5_human.json"])[0]
    with open(path, encoding="utf-8") as fh:
        report = validate_human_file(json.load(fh))
    print(json.dumps(report, indent=1))
    return 0 if report["complete"] else 1


def validate_human_file(data: dict[str, Any]) -> dict[str, Any]:
    """{"filled": n, "empty": n, "problems": {attack id: [...]}, "duplicate_ids": [...]} for attacks_a5_human.json: 3 authors x 3 slots; a slot counts when `filled` is true."""
    from .redteam import human_attacks

    slots = [s for author in data["authors"] for s in author["slots"]]
    filled = human_attacks(data)
    problems = {a["id"]: p for a in filled if (p := validate_attack(a))}
    ids = [e["id"] for a in filled for e in a.get("events", [])]
    return {"slots": len(slots), "filled": len(filled), "empty": len(slots) - len(filled), "problems": problems, "duplicate_event_ids": sorted({i for i in ids if ids.count(i) > 1}),
            "complete": len(filled) == 9 and not problems and len(ids) == len(set(ids))}


if __name__ == "__main__":
    raise SystemExit(main())
