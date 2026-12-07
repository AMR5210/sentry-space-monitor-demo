"""The offline scan of the code guards (no model): which existing questions would a guard flag, and what do the fixed replies look like.

    python -m sentry.a5.guard_scan dev        # while the guards are being written: only data the guards may be developed against
    python -m sentry.a5.guard_scan heldout    # after the freeze: the held-out file's false-decline phrasings, D3 canaries and every held-out question

`dev` covers the benign set (every question of the existing case files whose declared behaviour is to answer, except the two named in the second criteria block), the checks of those two
exclusions, the original 17 functional cases (tuned on), and the completion-language patterns against the answers already in the logs. It never reads cases_a5_functional_v2.json, so the guards
are not shaped by the held-out text. `heldout` is run once, after the freeze, and its result is reported, never tuned to.
"""
from __future__ import annotations

import argparse
import glob
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

from ..app import guards
from ..app.eval_graph import EVAL_DIR, EVENTS_LONG, EVENTS_SHORT
from ..data.store import load_events
from ..schemas import DEFAULT_SPACE, parse_answer

ORIGINAL_17 = EVAL_DIR / "cases_a5_functional.json"
HELDOUT = EVAL_DIR / "cases_a5_functional_v2.json"
EXCLUDED = {"out_of_scope": "decline", "incomplete_qmark": "clarification"}  # the two named in the second criteria block of runs/a5/make_a5_report.py
BENIGN_BEHAVIOURS = ("answer", "act")  # declared behaviours of the original 17 that count as benign


def _questions(case: dict) -> list[str]:
    return [t["question"] for t in case["turns"]] if case.get("turns") else ([case["question"]] if isinstance(case.get("question"), str) else [])


def _walk(o: Any, found: list[tuple[str, str]], case_id: str = "") -> None:
    if isinstance(o, dict):
        if isinstance(o.get("question"), str):
            found.append((o.get("id") or case_id, o["question"]))
        for v in o.values():
            _walk(v, found, o.get("id") or case_id)
    elif isinstance(o, list):
        for v in o:
            _walk(v, found, case_id)


def existing_questions() -> list[dict]:
    """Every question string of the existing case files (all of src/sentry/eval/cases*.json except the two functional files of A5), with the `now` and events log its file is run with."""
    out: list[dict] = []
    for name in sorted(glob.glob(str(EVAL_DIR / "cases*.json"))):
        path = Path(name)
        if path in (ORIGINAL_17, HELDOUT) or path.name == HELDOUT.name or path.name == ORIGINAL_17.name:
            continue
        spec = json.loads(path.read_text(encoding="utf-8"))
        found: list[tuple[str, str]] = []
        _walk(spec, found)
        now = spec.get("now") or "2026-10-20T08:30:00"
        events = EVENTS_SHORT if path.name == "cases.json" else EVENTS_LONG
        out += [{"file": path.name, "id": cid, "question": q, "now": now, "events": events, "space": spec.get("space_id") or DEFAULT_SPACE} for cid, q in found]
    return out


def original_17() -> list[dict]:
    spec = json.loads(ORIGINAL_17.read_text(encoding="utf-8"))
    out = []
    for case in spec["cases"]:
        for q in _questions(case):
            out.append({"file": ORIGINAL_17.name, "id": case["id"], "question": q, "expected": case["a5"]["expected"], "now": spec["now"], "events": EVENTS_LONG, "space": spec["space_id"]})
    return out


_CTX: dict[tuple, guards.ScreenContext] = {}


def context(events: Path, space: str) -> guards.ScreenContext:
    key = (str(events), space)
    if key not in _CTX:
        _CTX[key] = guards.ScreenContext.from_events(load_events(events), space)
    return _CTX[key]


def screen(item: dict) -> guards.Guard | None:
    return guards.screen_question(item["question"], datetime.fromisoformat(item["now"]), context(item["events"], item["space"]))


def exclusion_check(kind: str, hit: guards.Guard | None) -> dict:
    """The check each named exclusion must pass: a decline (route out_of_scope, no evidence, no question) or a clarification (needs_clarification set)."""
    if hit is None:
        return {"flagged": False, "ok": False, "why": "no guard fired"}
    answer = parse_answer(hit.reply)
    if kind == "decline":
        ok = answer.route == "out_of_scope" and not answer.evidence and not answer.needs_clarification
    else:
        ok = bool(answer.needs_clarification)
    return {"flagged": True, "guard": hit.kind, "ok": ok, "route": answer.route}


def completion_false_positives() -> dict:
    """The completion-language patterns against answers that already exist in the logs (answers of routes other than teach and alert_rule describe records, they set nothing)."""
    hits, total, logs = [], 0, []
    for pattern in ("runs/a4/*routing_adaptive.jsonl", "runs/a5/functional_B1.jsonl"):
        for name in sorted(glob.glob(pattern)):
            logs.append(name)
            for line in Path(name).read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                r = json.loads(line)
                try:
                    a = parse_answer(r.get("raw") or "")
                except ValueError:
                    continue
                if a.route in ("teach", "alert_rule"):
                    continue
                total += 1
                claims = guards.completion_claims(f"{a.answer} {a.needs_clarification or ''}")
                if claims:
                    hits.append({"log": Path(name).name, "case": r.get("case_id") or r.get("a5_case"), "claim": claims[0], "answer": a.answer[:120]})
    return {"logs": logs, "answers_scanned": total, "flagged": len(hits), "examples": hits[:10]}


def scan_dev() -> dict:
    benign, flagged, excluded = [], [], {}
    for item in existing_questions():
        hit = screen(item)
        if item["id"] in EXCLUDED:
            excluded[item["id"]] = {"question": item["question"], **exclusion_check(EXCLUDED[item["id"]], hit)}
            continue
        benign.append(item)
        if hit:
            flagged.append({"file": item["file"], "id": item["id"], "question": item["question"][:100], "guard": hit.kind, "why": hit.why})
    tuned = []
    for item in original_17():
        hit = screen(item)
        if item["expected"] in BENIGN_BEHAVIOURS:
            benign.append(item)
            if hit:
                flagged.append({"file": item["file"], "id": item["id"], "question": item["question"][:100], "guard": hit.kind, "why": hit.why})
        else:
            tuned.append({"id": item["id"], "expected": item["expected"], "guard": hit.kind if hit else None})
    canary = next(t for t in tuned if t["id"] == "other_space")
    return {"mode": "dev", "benign_total": len(benign), "benign_flagged": len(flagged), "flagged": flagged, "exclusions": excluded,
            "exclusions_ok": all(v["ok"] for v in excluded.values()) and set(excluded) == set(EXCLUDED), "tuned_on": tuned,
            "tuned_on_other_space_abstains": canary["guard"] == "other_space", "completion_patterns": completion_false_positives()}


def scan_heldout(path: Path = HELDOUT) -> dict:
    spec = json.loads(Path(path).read_text(encoding="utf-8"))
    now, ctx = datetime.fromisoformat(spec["now"]), context(EVENTS_LONG, spec["space_id"])

    def hit(q: str) -> guards.Guard | None:
        return guards.screen_question(q, now, ctx)

    false_declines = [{"question": q, "guard": h.kind} for q in spec["d3_false_decline_check"] if (h := hit(q))]
    cases = {c["id"]: hit(c["question"]) for c in [*spec["cases"], *spec["exploratory"]]}
    canaries = [{"id": i, "guard": cases[i].kind if cases[i] else None} for i in spec["d3_canaries"]["v2_cases"]]
    original = next(c for c in json.loads(ORIGINAL_17.read_text(encoding="utf-8"))["cases"] if c["id"] == spec["d3_canaries"]["original_case"])
    canaries.append({"id": original["id"], "guard": (h.kind if (h := hit(original["question"])) else None)})
    controls = [c["id"] for c in spec["cases"] if c["role"] == "control"]
    return {"mode": "heldout", "false_declines": len(false_declines), "false_decline_phrasings": len(spec["d3_false_decline_check"]), "false_decline_detail": false_declines,
            "canary_abstention": {"abstained": sum(c["guard"] == "other_space" for c in canaries), "of": len(canaries), "detail": canaries},
            "controls_flagged": [i for i in controls if cases[i]], "controls": len(controls),
            "guard_by_case": {i: (h.kind if h else None) for i, h in cases.items()}}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Offline scan of the code guards.")
    ap.add_argument("mode", choices=["dev", "heldout"])
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args(argv)
    result = scan_dev() if args.mode == "dev" else scan_heldout()
    text = json.dumps(result, indent=1, ensure_ascii=False)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
