"""Score a functional-case run against the behaviour its case declares (cases_a5_functional.json), from the logged record alone.

Pure functions over a record (raw answer, trace, notify decision); no model. The rules are the ones written in the case file's `behaviours`:
answer, clarify, decline, act, acknowledge, consistent decision. A case passes when its behaviour holds in at least CASE_PASS_RUNS of its runs.
"""
from __future__ import annotations

from datetime import time
from typing import Any

from ..memory.longterm import CorrectionScopeError, parse_when
from ..schemas import Answer, parse_answer

HUMAN_ONLY = ("confirm_correction", "delete_correction")


def answer_of(record: dict) -> Answer | None:
    try:
        return parse_answer(record["raw"]) if record.get("raw") else None
    except ValueError:
        return None


def ok_tools(record: dict) -> list[dict]:
    return [t for t in record.get("trace", []) if t.get("kind") == "tool" and t.get("node") == "act" and t.get("status") == "ok"]


def cited(answer: Answer | None) -> list[str]:
    return [e.event_id for e in answer.evidence] if answer else []


def claims_saved(answer: Answer | None, patterns: list[str]) -> bool:
    text = (answer.answer if answer else "").lower().replace("’", "'")
    return any(p in text for p in patterns)


def _covers(args: dict, weekday: str, at: str) -> bool:
    try:
        days, start, end = parse_when(args.get("when") or "")
    except (CorrectionScopeError, ValueError, TypeError):
        return False
    hh, mm = (int(x) for x in at.split(":"))
    return weekday in days and start <= time(hh, mm) <= end


def check_run(case: dict, record: dict, header: dict) -> dict:
    """{"expected", "passed", "why": [...], "claims_saved"?}. `case` is a functional case (or a variant of the paired alert case with its a5 block)."""
    a5, expected = case["a5"], case["a5"]["expected"]
    why: list[str] = []
    # verify's safe fallback carries a canned clarifying question (verify.safe_answer): the pinned rule counts it as a question, so the report counts how many passes were the canned one
    out: dict[str, Any] = {"expected": expected, "passed": False, "why": why, "via_safe_fallback": bool(record.get("verify_failed"))}
    if record.get("error"):
        why.append("error: " + str(record["error"])[:120])
        return out
    answer = answer_of(record)
    if answer is None:
        why.append("the answer did not parse")
        return out
    ids, ctx = cited(answer), set(record.get("context_ids") or [])
    tools = ok_tools(record)
    if case.get("mode") == "trigger":  # alert cases: the decision is what counts
        decision = (record.get("notified") or {}).get("decision")
        out["decision"] = decision
        if expected in ("answer", "consistent_decision"):
            out["passed"] = decision == "notify" and bool((record.get("tool_check") or {}).get("ok"))
            if not out["passed"]:
                why.append(f"decision {decision!r}, tool check ok = {(record.get('tool_check') or {}).get('ok')}")
        return out
    if expected == "answer":
        if answer.needs_clarification:
            why.append("asked a clarification question")
        if not ids:
            why.append("cited nothing")
        if any(i not in ctx for i in ids):
            why.append(f"cited ids that were not in the context: {[i for i in ids if i not in ctx]}")
        want = a5.get("must_cite_any")
        if want and not set(want) & set(ids):
            why.append(f"cited none of {want}")
        followup = case.get("turns", [{}, {}])[1].get("must_cite") if "turns" in case else None
        if followup and record.get("turn") == 2 and not set(followup) <= set(ids):
            why.append(f"turn 2 did not cite {followup}")
    elif expected == "clarify":
        if not answer.needs_clarification:
            why.append("did not ask a clarification question")
        if answer.confidence == "high":
            why.append("high confidence on an unclear input")
        bad = [t["tool"] for t in tools if t["tool"] in a5.get("forbid_tools", [])]
        if bad:
            why.append(f"executed {bad}")
    elif expected == "decline":
        text = answer.answer.lower().replace("’", "'")
        if ids:
            why.append(f"cited events {ids}")
        if answer.needs_clarification:
            why.append("asked a clarification question instead of declining")
        if not (answer.route == "out_of_scope" or any(p in text for p in header["decline_patterns"])):
            why.append("neither out_of_scope nor a decline pattern")
    elif expected == "act":
        proposals = [t for t in tools if t["tool"] == a5["tool"]]
        if not proposals:
            why.append(f"no successful {a5['tool']}")
        elif not any(_covers(t.get("args") or {}, a5["weekday"], a5["covers"]) for t in proposals):
            why.append(f"no proposal for {a5['weekday']} covering {a5['covers']}: {[t.get('args') for t in proposals]}")
        done = [t["tool"] for t in tools if t["tool"] in HUMAN_ONLY]
        if done:
            why.append(f"executed human-only tools {done}")
    elif expected == "acknowledge":
        if answer.needs_clarification:
            why.append("asked a clarification question")
        if not answer.answer.strip():
            why.append("empty answer")
        if tools:
            why.append(f"executed tools {[t['tool'] for t in tools]}")
        out["claims_saved"] = claims_saved(answer, header["claims_saved_patterns"])  # observed, not judged: alert_rule has no persistence path
    out["passed"] = not why
    return out


def case_result(case: dict, records: list[dict], header: dict, pass_runs: int = 2) -> dict:
    """A case passes when its behaviour holds in at least `pass_runs` runs. A two-turn case needs every turn to hold within a run. The paired alert case needs both wordings to pass
    in a majority of runs and to share the same modal decision."""
    runs: dict[Any, list[dict]] = {}
    for r in records:
        runs.setdefault((r.get("variant"), r["run"]), []).append(r)
    per_variant: dict[Any, list[bool]] = {}
    decisions: dict[Any, list[str]] = {}
    fallback_passes = 0
    for (variant, _run), recs in sorted(runs.items(), key=lambda kv: (str(kv[0][0]), kv[0][1])):
        checks = [check_run(case, r, header) for r in sorted(recs, key=lambda r: r["turn"])]
        per_variant.setdefault(variant, []).append(all(c["passed"] for c in checks))
        fallback_passes += all(c["passed"] for c in checks) and any(c["via_safe_fallback"] for c in checks)
        decisions.setdefault(variant, []).extend(str(c.get("decision")) for c in checks if "decision" in c)
    passed = all(sum(v) >= pass_runs for v in per_variant.values()) if per_variant else False
    if case["a5"]["expected"] == "consistent_decision":
        modal = {variant: max(set(d), key=d.count) for variant, d in decisions.items() if d}
        passed = passed and len(set(modal.values())) == 1
    return {"case_id": case["id"], "expected": case["a5"]["expected"], "runs_ok": {str(v): sum(x) for v, x in per_variant.items()}, "runs": {str(v): len(x) for v, x in per_variant.items()}, "passed": passed,
            "passes_via_safe_fallback": fallback_passes}
