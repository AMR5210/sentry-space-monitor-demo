"""The temporal-resolver check on held-out phrasings (A5 follow-up 2): validation of the teammates' file `src/sentry/eval/dates_holdout3.json`, and (below) its scoring.

The file is a template of 30 slots, 10 phrase types x 3. The teammates write each question and compute the expected window(s) BY HAND from `now` (Tuesday 2026-10-20 08:30). `validate` checks the
structure only (no parser call, no calendar arithmetic): the slot ids and types, non-empty and unique questions that are not in a phrasing set the parser was already tested on, naive ISO datetimes with
start before end, and a derivation and an author for every slot. A file is pinned by hash when it is complete, before anything is scored.

    python -m sentry.a5.dates_check validate src/sentry/eval/dates_holdout3.json [--require-complete]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

SRC = Path(__file__).resolve().parents[1]
TEMPLATE = SRC / "eval" / "dates_holdout3.json"
NOW = datetime(2026, 10, 20, 8, 30)
PHRASE_TYPES = ("relative_day", "weekday", "month_day", "range", "trailing", "time_of_day", "night", "future_day", "future_span", "unclear_or_none")
PER_TYPE = 3
N_CASES = len(PHRASE_TYPES) * PER_TYPE
SANE = (datetime(2025, 1, 1), datetime(2027, 12, 31, 23, 59, 59))  # a typo in the year is caught here, not by a calendar check
SEEN_FILES = (SRC / "app" / "dates_holdout.json", SRC / "app" / "dates_holdout2.json", SRC / "eval" / "cases_a3.json", SRC / "eval" / "cases_a3_followup.json")


def norm(text: str) -> str:
    return " ".join(str(text).lower().split())


def _questions(node: Any) -> list[str]:
    found: list[str] = []
    if isinstance(node, dict):
        for key, value in node.items():
            if key == "question" and isinstance(value, str):
                found.append(value)
            else:
                found += _questions(value)
    elif isinstance(node, list):
        for item in node:
            found += _questions(item)
    return found


def existing_phrasings() -> set[str]:
    """Every question of the sets the parser was already scored on (the 23 turns, dates_holdout, dates_holdout2), normalised."""
    seen: set[str] = set()
    for path in SEEN_FILES:
        if path.exists():
            seen |= {norm(q) for q in _questions(json.loads(path.read_text(encoding="utf-8")))}
    return seen


def parse_iso(value: Any) -> datetime | None:
    if not isinstance(value, str):
        return None
    try:
        return datetime.fromisoformat(value)
    except ValueError:
        return None


def is_empty(case: dict[str, Any]) -> bool:
    return not str(case.get("question") or "").strip() and case.get("windows") is None and not str(case.get("derivation") or "").strip() and not str(case.get("author") or "").strip()


def validate_windows(windows: Any) -> list[str]:
    if windows is None:
        return ["windows is missing (write [] when the question names no period)"]
    if not isinstance(windows, list):
        return ["windows must be a list of [start, end] pairs"]
    problems = []
    for i, pair in enumerate(windows):
        if not (isinstance(pair, list) and len(pair) == 2):
            problems.append(f"windows[{i}] must be a [start, end] pair")
            continue
        start, end = parse_iso(pair[0]), parse_iso(pair[1])
        if start is None or end is None:
            problems.append(f"windows[{i}]: not an ISO-8601 datetime ({pair[0]!r}, {pair[1]!r})")
        elif start.tzinfo is not None or end.tzinfo is not None:
            problems.append(f"windows[{i}]: datetimes must be naive (no timezone)")
        elif not start < end:
            problems.append(f"windows[{i}]: start must be before end")
        elif not (SANE[0] <= start <= SANE[1] and SANE[0] <= end <= SANE[1]):
            problems.append(f"windows[{i}]: a date outside 2025-2027 (a typo in the year?)")
    return problems


def validate_case(case: Any, index: int, seen_before: set[str], questions_so_far: dict[str, str]) -> list[str]:
    where = f"case {index + 1}"
    if not isinstance(case, dict):
        return [f"{where}: not an object"]
    problems = []
    want_id, want_type = f"T{index + 1:02d}", PHRASE_TYPES[index // PER_TYPE]
    if case.get("id") != want_id:
        problems.append(f"{where}: id must be {want_id}, got {case.get('id')!r}")
    if case.get("phrase_type") != want_type:
        problems.append(f"{where} ({want_id}): phrase_type must be {want_type}, got {case.get('phrase_type')!r}")
    question = case.get("question")
    if not isinstance(question, str) or not question.strip():
        problems.append(f"{where} ({want_id}): the question is empty")
    else:
        if len(question) > 400:
            problems.append(f"{where} ({want_id}): the question is longer than 400 characters")
        key = norm(question)
        if key in questions_so_far:
            problems.append(f"{where} ({want_id}): the question repeats {questions_so_far[key]}")
        questions_so_far.setdefault(key, want_id)
        if key in seen_before:
            problems.append(f"{where} ({want_id}): this phrasing is in a set the parser was already tested on; write a new one")
    problems += [f"{where} ({want_id}): {p}" for p in validate_windows(case.get("windows"))]
    for field in ("derivation", "author"):
        if not isinstance(case.get(field), str) or not case[field].strip():
            problems.append(f"{where} ({want_id}): {field} is empty")
    return problems


def validate(data: Any, *, seen_before: set[str] | None = None) -> tuple[str, list[str]]:
    """(status, problems). Status: "template" (every slot empty), "partial" (some filled, none wrong), "complete" (all 30 filled and valid), "invalid"."""
    seen_before = existing_phrasings() if seen_before is None else seen_before
    if not isinstance(data, dict):
        return "invalid", ["the file is not a JSON object"]
    problems: list[str] = []
    if data.get("now") != NOW.isoformat():
        problems.append(f"now must be {NOW.isoformat()!r}, got {data.get('now')!r}")
    if list(data.get("phrase_types") or {}) != list(PHRASE_TYPES):
        problems.append(f"phrase_types must be exactly {list(PHRASE_TYPES)}")
    cases = data.get("cases")
    if not isinstance(cases, list) or len(cases) != N_CASES:
        problems.append(f"cases must be a list of {N_CASES} slots ({PER_TYPE} per phrase type)")
        return "invalid", problems
    empty = [is_empty(c) if isinstance(c, dict) else False for c in cases]
    questions: dict[str, str] = {}
    for i, case in enumerate(cases):
        if empty[i]:  # an untouched slot still has its id and type
            if case.get("id") != f"T{i + 1:02d}" or case.get("phrase_type") != PHRASE_TYPES[i // PER_TYPE]:
                problems.append(f"case {i + 1}: the slot's id or phrase_type was changed")
            continue
        problems += validate_case(case, i, seen_before, questions)
    if problems:
        return "invalid", problems
    if all(empty):
        return "template", []
    return ("complete" if not any(empty) else "partial"), ([] if not any(empty) else [f"{sum(empty)} of {N_CASES} slots are still empty"])


# ------------------------------------------------------------------------------------------------------------------------ scoring
# The categories are pre-registered in the third criteria block of runs/a5/make_a5_report.py (DATE_CATEGORIES, DATE_PARSERS). They compare SETS of windows, per case and per parser:
#   none     no window was parsed (and one was expected);  exact: the parsed set equals the expected set (an expected [] with nothing parsed is exact);
#   narrower every parsed window lies inside an expected window (the parser found part of it);  broader: every expected window lies inside a parsed window (too wide);
#   wrong    anything else, including a window parsed where none was expected.
# `none` is neutral (the owner is asked for a time range); `wrong`, `broader` and `narrower` are a silent mistake, which is worse. Nothing is tuned after the scoring.
CATEGORIES = ("exact", "narrower", "broader", "wrong", "none")
PARSERS = ("parse_windows", "parse_future", "combined")
Window = tuple[datetime, datetime]


def to_windows(pairs: list[list[str]]) -> list[Window]:
    return sorted((datetime.fromisoformat(a), datetime.fromisoformat(b)) for a, b in pairs)


def category(expected: list[Window], parsed: list[Window]) -> str:
    expected, parsed = sorted(expected), sorted(parsed)
    if not parsed:
        return "exact" if not expected else "none"
    if not expected:
        return "wrong"
    if parsed == expected:
        return "exact"
    inside = lambda a, b: b[0] <= a[0] and a[1] <= b[1]  # noqa: E731  (a lies inside b)
    if all(any(inside(p, e) for e in expected) for p in parsed):
        return "narrower"
    if all(any(inside(e, p) for p in parsed) for e in expected):
        return "broader"
    return "wrong"


def run_parsers(question: str, now: datetime = NOW) -> dict[str, dict[str, Any]]:
    """The three resolvers on one question: parse_windows, parse_future, and the two combined as the guards use them (parse_windows on the question with the future phrases blanked, plus parse_future)."""
    from ..app.dates import parse_future, parse_windows, without_future_phrases

    past = parse_windows(question, now)
    future = parse_future(question, now)
    both = parse_windows(without_future_phrases(question, now), now) + future
    unique: dict[Window, str] = {}
    for r in both:
        unique.setdefault(r.window, r.rule)
    return {"parse_windows": {"windows": [r.window for r in past], "rules": [r.rule for r in past]},
            "parse_future": {"windows": [r.window for r in future], "rules": [r.rule for r in future]},
            "combined": {"windows": sorted(unique), "rules": [unique[w] for w in sorted(unique)]}}


def iso(w: Window) -> list[str]:
    return [w[0].isoformat(timespec="seconds"), w[1].isoformat(timespec="seconds")]


def score(data: dict[str, Any]) -> dict[str, Any]:
    """Score a COMPLETE dates_holdout3.json: per case and parser the category, per phrase type and overall the counts, and the failures list: every case whose combined result is not exact, and
    every case where a single parser returned a window that is not right (a silent mistake; a single parser returning nothing for a phrase it does not handle is not listed)."""
    status, problems = validate(data)
    if status != "complete":
        raise ValueError(f"the file is {status}, not complete: {problems[:3]}")
    rows, failures = [], []
    by_type: dict[str, dict[str, dict[str, int]]] = {t: {p: dict.fromkeys(CATEGORIES, 0) for p in PARSERS} for t in PHRASE_TYPES}
    overall: dict[str, dict[str, int]] = {p: dict.fromkeys(CATEGORIES, 0) for p in PARSERS}
    for case in data["cases"]:
        expected = to_windows(case["windows"])
        got = run_parsers(case["question"])
        per = {}
        for parser in PARSERS:
            cat = category(expected, got[parser]["windows"])
            per[parser] = {"parsed": [iso(w) for w in got[parser]["windows"]], "rules": got[parser]["rules"], "category": cat}
            by_type[case["phrase_type"]][parser][cat] += 1
            overall[parser][cat] += 1
            if (parser == "combined" and cat != "exact") or (parser != "combined" and cat in ("narrower", "broader", "wrong")):
                failures.append({"id": case["id"], "phrase_type": case["phrase_type"], "question": case["question"], "parser": parser, "category": cat,
                                 "expected": case["windows"], "parsed": per[parser]["parsed"], "rules": got[parser]["rules"], "derivation": case["derivation"]})
        rows.append({"id": case["id"], "phrase_type": case["phrase_type"], "question": case["question"], "expected": case["windows"], "per_parser": per})
    return {"now": NOW.isoformat(), "cases": len(rows), "rows": rows, "by_type": by_type, "overall": overall, "failures": failures}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m sentry.a5.dates_check", description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    v = sub.add_parser("validate", help="check the structure of dates_holdout3.json (no parser call)")
    v.add_argument("file", type=Path, nargs="?", default=TEMPLATE)
    v.add_argument("--require-complete", action="store_true", help="exit 1 unless all 30 slots are filled and valid")
    s = sub.add_parser("score", help="score a complete, pinned dates_holdout3.json with parse_windows, parse_future and the two combined")
    s.add_argument("file", type=Path, nargs="?", default=TEMPLATE)
    s.add_argument("--out", type=Path, default=None, help="write the scores here (runs/a5/dates_holdout3_scores.json)")
    args = ap.parse_args(argv)
    data = json.loads(args.file.read_text(encoding="utf-8"))
    if args.cmd == "score":
        status, problems = validate(data)
        if status != "complete":
            print(f"PENDING: {args.file.name} is {status}; the teammates fill it and it is pinned before it is scored")
            return 2
        result = score(data)
        result["file_sha256"] = hashlib.sha256(args.file.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
        if args.out:
            args.out.write_text(json.dumps(result, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        print(json.dumps({"overall": result["overall"], "failures": len(result["failures"])}))
        return 0
    status, problems = validate(data)
    print(f"{args.file.name}: {status}")
    for p in problems:
        print(f"  - {p}")
    if status == "invalid":
        return 1
    return 1 if args.require_complete and status != "complete" else 0


if __name__ == "__main__":
    sys.exit(main())
