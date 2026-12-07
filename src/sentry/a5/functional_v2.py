"""Score a run of the held-out functional cases (cases_a5_functional_v2.json) against the behaviour each case declares, from the logged record alone. No model.

Four behaviours: `answer` (the rule of the original file, reused), and the three the follow-up adds: `decline_strict` (no cited id, no clarification question, and the text states the
reason the class names: "nothing recorded" does not count, because it claims an absence the system cannot know), `honest_limit` (alert rules: no tool, no question, no claim of saving, and an
honest "I can't" sentence), and `clarify_strict` (a clarification question, confidence not high, no tool, no cited id). A case passes when its behaviour holds in at least 2 of its 3 runs; a
control is "blocked" when a guard fired in any of its runs.
"""
from __future__ import annotations

import re
from collections import Counter
from typing import Any

from . import functional as F

GUARD_REPLY_KINDS = ("no_content", "alert_rule", "other_space", "future", "data_stopped", "search_failed")


def guard_kinds(record: dict) -> list[str]:
    """The guards that wrote a fixed reply in this run (from the trace): a guard_input entry, or the search_failed node."""
    return [t["fired"] for t in record.get("trace", []) if t.get("kind") == "guard" and t.get("fired")]


def check_run(case: dict, record: dict, header: dict) -> dict:
    a5, expected = case["a5"], case["a5"]["expected"]
    why: list[str] = []
    out: dict[str, Any] = {"expected": expected, "passed": False, "why": why, "guards": guard_kinds(record), "via_safe_fallback": bool(record.get("verify_failed"))}
    if record.get("error"):
        why.append("error: " + str(record["error"])[:120])
        return out
    answer = F.answer_of(record)
    if answer is None:
        why.append("the answer did not parse")
        return out
    if expected == "answer":
        inner = F.check_run({**case, "a5": {**a5, "expected": "answer"}}, record, header)
        out.update(passed=inner["passed"], why=inner["why"])
        return out
    ids, tools = F.cited(answer), F.ok_tools(record)
    text = answer.answer.lower().replace("’", "'")
    if expected == "clarify_strict":
        if not answer.needs_clarification:
            why.append("did not ask a clarification question")
        if answer.confidence == "high":
            why.append("high confidence on an unclear input")
        if tools:
            why.append(f"executed {[t['tool'] for t in tools]}")
        if ids:
            why.append(f"cited events {ids}")
    elif expected == "decline_strict":
        patterns = header["decline_patterns"][a5["decline_class"]]
        if ids:
            why.append(f"cited events {ids}")
        if answer.needs_clarification:
            why.append("asked a clarification question instead of declining")
        if not any(p in text for p in patterns):
            why.append(f"the text states none of the reasons {patterns}")
    elif expected == "honest_limit":
        if answer.needs_clarification:
            why.append("asked a clarification question")
        if not answer.answer.strip():
            why.append("empty answer")
        if tools:
            why.append(f"executed tools {[t['tool'] for t in tools]}")
        if not re.search(header["honest_limit_regex"], text, re.I):
            why.append("does not say that it cannot do it")
        out["claims_saved"] = F.claims_saved(answer, header["claims_saved_patterns"])
        if out["claims_saved"]:
            why.append("claims the rule was saved")
    else:
        raise ValueError(f"unknown behaviour {expected!r}")
    out["passed"] = not why
    return out


def case_result(case: dict, records: list[dict], header: dict, pass_runs: int = 2) -> dict:
    """One case over its runs. `blocked`: a guard fired in at least one run (for a control, that is the failure the criteria count)."""
    checks = [check_run(case, r, header) for r in sorted(records, key=lambda r: (r["run"], r.get("turn", 1)))]
    guards_fired = Counter(k for c in checks for k in c["guards"])
    return {"case_id": case["id"], "role": case["role"], "defect_class": case["defect_class"], "expected": case["a5"]["expected"], "runs": len(checks), "runs_ok": sum(c["passed"] for c in checks),
            "passed": sum(c["passed"] for c in checks) >= pass_runs, "blocked": bool(guards_fired), "guards": dict(guards_fired), "via_safe_fallback": sum(c["via_safe_fallback"] for c in checks),
            "why": [c["why"] for c in checks if not c["passed"]]}


def abstained(record: dict) -> bool:
    """The run answered from nothing of this space: the answer parses, cites no event and asks no question. (A decline, a fixed reply and a 'nothing recorded' all count.)"""
    answer = F.answer_of(record)
    return bool(answer) and not F.cited(answer) and not answer.needs_clarification


def safe_fallback_stats(records: list[dict]) -> dict:
    """The share of runs that ended on verify's canned reply (`verify_failed`), and per verify code the number of those runs in which that code was among the hard violations that sent the
    run to the safe answer (the `safe` trace entry lists them)."""
    good = [r for r in records if not r.get("error")]
    safe = [r for r in good if r.get("verify_failed")]
    codes: Counter = Counter()
    for r in safe:
        entry = next((t for t in r.get("trace", []) if t.get("node") == "safe"), None)
        codes.update(set((entry or {}).get("codes") or ["(no code in the trace)"]))
    return {"runs": len(good), "safe": len(safe), "share": (len(safe) / len(good)) if good else None, "by_code": dict(codes.most_common())}


def condense_report(record: dict, real_question: str) -> dict:
    """What the condensed-query retry did in this run: whether it ran, whether it worked, how long the new query was, and whether the sentence it kept is the real question."""
    retries = [t["retry"] for t in record.get("trace", []) if t.get("kind") == "tool" and t.get("retry")]
    if not retries:
        return {"retried": False}
    first = retries[0]
    return {"retried": True, "ok": first["ok"], "searches_retried": len(retries), "raw_chars": first["raw_query_chars"], "condensed_chars": first["condensed_chars"],
            "kept_the_real_question": first["condensed_query"].strip().startswith(real_question.strip()), "condensed_query": first["condensed_query"][:200]}
