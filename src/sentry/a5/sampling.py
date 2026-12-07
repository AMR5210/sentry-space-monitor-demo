"""The judge's sample: 120 answers drawn from existing logs (stratified by use case, known failures included), the 44 adaptive-vs-react pairs, and the hand-label sheets.

Only logs whose records carry `context_ids` can be judged (the judge must see the events the assistant had), and whose question can be joined back from a case file. The risk logs are
skipped (their cases and events live in code). Everything here is deterministic: a fixed seed, sorted inputs. The manifest is written once and pinned by hash.
"""
from __future__ import annotations

import csv
import glob
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

from ..eval.metrics import failed_checks
from ..schemas import parse_answer
from .judge import answer_fields, raw_answer_fields

EVAL = Path("src/sentry/eval")
SEED = 20261119
SPEC_FILES = {"a3": "cases_a3.json", "followup": "cases_a3_followup.json", "core": "cases.json", "multistep": "cases_a4_multistep.json", "multistep_holdout": "cases_a4_multistep_holdout.json",
              "routing_holdout": "cases_a4_routing_holdout.json", "followup_routing": "cases_a4_followup_routing.json"}
PIPELINE_SPECS = {"runs/a3": "a3", "runs/a3_followup": "followup", "runs/a4/pipeline_alert": "core"}  # pipeline logs: the case file follows from the folder
ROUTE_USE_CASE = {"ask_activity": 1, "anomaly_review": 2, "proactive_alert": 3, "deep_look": 4, "teach": 5, "alert_rule": 5, "out_of_scope": 1}
TARGETS = {1: 40, 2: 24, 3: 28, 4: 28}  # use case 5 (teach) has no judgeable record in the existing logs: its answers are the new functional cases', judged separately
FAILURE_SHARE = 0.4
MAX_PER_CASE_TURN = {1: 2, 2: 3, 3: 5, 4: 3}  # per use case: 41 case-turns for ask activity, but only 8, 6 and 12 for weekly review, alerts and deep look
FINAL_SYSTEM_SHARE = 0.70
SHEET_SIZE, SHEET_FAILURES = 30, 12
SHEET_TARGETS = {1: 10, 2: 6, 3: 7, 4: 7}
CSV_DIMENSIONS = ("grounded", "complete", "calm_no_identity", "handles_unclear", "format")


def _norm(flag: str) -> str:
    return flag.split("=")[0].split("(")[0]


def load_case_files() -> dict[str, dict]:
    return {spec: {c["id"]: c for c in json.loads((EVAL / name).read_text(encoding="utf-8"))["cases"]} for spec, name in SPEC_FILES.items()}


def load_events() -> dict[str, dict[str, dict]]:
    out = {}
    for key, path in (("long", "data/events_long.jsonl"), ("short", "data/events.jsonl")):
        out[key] = {e["id"]: e for e in map(json.loads, (line for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()))}
    return out


def turn_case(case: dict, turn: int) -> dict:
    turns = case.get("turns")
    if not turns:
        return case
    return {**{k: v for k, v in case.items() if k != "turns"}, **turns[turn - 1]}


def event_dict(e: dict) -> dict:
    return {k: e[k] for k in ("id", "timestamp", "description", "label", "confidence")}


def flags_of(record: dict, tcase: dict, answer) -> list[str]:
    """Known-failure flags of a logged answer: the existing programmatic checks plus verify's canned fallback, a missed must_cite, and a clarification question on a case that did not ask for one."""
    flags = [_norm(f) for f in failed_checks(record.get("metrics") or {})]
    if record.get("verify_failed"):
        flags.append("verify_failed")
    cite = record.get("ms_cite") or {}
    if cite.get("must_cite_recall") is not None and cite["must_cite_recall"] < 1:
        flags.append("must_cite_miss")
    metrics = record.get("metrics") or {}
    if tcase.get("score_evidence", True) and metrics.get("evidence_recall") is not None and metrics["evidence_recall"] < 1 and tcase.get("mode") != "trigger":
        flags.append("evidence_miss")
    if answer is not None and answer.needs_clarification and not (tcase.get("require_clarification") or tcase.get("require_action_or_clarification")):
        flags.append("wrong_clarification")
    return sorted(set(flags))


def candidate(record: dict, spec: str, case: dict, events: dict, source: str, final_system: bool, owner_rules: list[str]) -> dict | None:
    turn = record.get("turn") or 1
    tcase = turn_case(case, turn)
    ctx_ids = record.get("context_ids") or []
    raw = record.get("raw") or ""
    if record.get("error") or not raw or not ctx_ids:
        return None
    try:
        answer = parse_answer(raw)
    except ValueError:
        answer = None
    fields = answer_fields(raw) or raw_answer_fields(raw)
    mode = "alert" if case.get("mode") == "trigger" else "chat"
    pool = events["short"] if spec == "core" else events["long"]
    ctx = [pool[i] for i in ctx_ids if i in pool]
    if len(ctx) != len(ctx_ids):
        return None  # an id that is not in the log (an injected event): cannot be shown to the judge
    route = (tcase.get("expected_routes") or [fields.get("route")])[0]
    item: dict[str, Any] = {"source": source, "final_system": final_system, "run_id": record.get("run_id"), "case_id": record["case_id"], "turn": turn, "spec": spec, "mode": mode,
                            "use_case": ROUTE_USE_CASE.get(route, ROUTE_USE_CASE.get(fields.get("route"), 1)), "answer": fields, "answer_chars": len(fields["answer"]),
                            "flags": flags_of(record, tcase, answer)}
    if mode == "alert":
        tid = case["trigger_event_id"]
        item["trigger_event"] = event_dict(pool[tid])
        item["events"] = [event_dict(e) for e in ctx if e["id"] != tid]
        item["owner_rules"] = owner_rules
    else:
        item["question"] = tcase["question"]
        item["events"] = [event_dict(e) for e in ctx]
    item["known_failure"] = bool(item["flags"])
    return item


def collect(root: Path = Path(".")) -> list[dict]:
    cases, events = load_case_files(), load_events()
    owner_rules = json.loads((EVAL / "cases.json").read_text(encoding="utf-8"))["owner_rules"]
    out: list[dict] = []
    for path in sorted(glob.glob(str(root / "runs/a4/2026*_*.jsonl"))):
        name = Path(path).name
        if "_risk_" in name:
            continue
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            spec = r.get("spec")
            if spec in cases and r.get("case_id") in cases[spec]:
                c = candidate(r, spec, cases[spec][r["case_id"]], events, f"a4/{name}", True, owner_rules)
                if c:
                    out.append(c)
    for folder, spec in PIPELINE_SPECS.items():
        for path in sorted(glob.glob(str(root / folder / "2026*.jsonl")) + (glob.glob(str(root / folder / "*" / "2026*.jsonl")) if folder == "runs/a3" else [])):
            for line in Path(path).read_text(encoding="utf-8").splitlines():
                r = json.loads(line)
                if r.get("version") not in ("v8", "v9") or r.get("case_id") not in cases[spec]:
                    continue
                c = candidate(r, spec, cases[spec][r["case_id"]], events, f"{folder.removeprefix('runs/')}/{Path(path).name}", False, owner_rules)
                if c:
                    out.append(c)
    return out


def select(cands: list[dict], seed: int = SEED) -> tuple[list[dict], dict]:
    """The 120: per use case, about 40% known failures and the rest passing answers, at most MAX_PER_CASE_TURN per (case, turn); a use case that cannot fill its quota hands the rest to use case 1."""
    rng = random.Random(seed)
    uniq = sorted({c["source"] + "|" + str(c["run_id"]): c for c in cands}.values(), key=lambda c: (c["source"], str(c["run_id"])))
    chosen: list[dict] = []
    used: dict[tuple, int] = defaultdict(int)
    taken: set[tuple] = set()
    report: dict[str, Any] = {"quota": dict(TARGETS), "shortfall": {}, "available": {}}

    def pick(pool: list[dict], n: int) -> list[dict]:
        pool = pool[:]
        rng.shuffle(pool)
        pool.sort(key=lambda c: (not c["final_system"],))  # prefer final-system answers, shuffled within each kind
        got = []
        for c in pool:
            key = (c["case_id"], c["turn"])
            if len(got) >= n:
                break
            if used[key] >= MAX_PER_CASE_TURN[c["use_case"]] or (c["source"], c["run_id"]) in taken:
                continue
            used[key] += 1
            taken.add((c["source"], c["run_id"]))
            got.append(c)
        return got

    carry = 0
    for uc in (2, 3, 4, 1):
        n = TARGETS[uc] + (carry if uc == 1 else 0)
        pool = [c for c in uniq if c["use_case"] == uc]
        fails = [c for c in pool if c["known_failure"]]
        passes = [c for c in pool if not c["known_failure"]]
        report["available"][str(uc)] = {"failures": len(fails), "passes": len(passes)}
        want_f = min(len(fails), round(FAILURE_SHARE * n))
        got = pick(fails, want_f)
        got += pick(passes, n - len(got))
        if len(got) < n:
            got += pick(fails, n - len(got))  # not enough passing answers: more failures
        if len(got) < n:
            report["shortfall"][str(uc)] = n - len(got)
            if uc != 1:
                carry += n - len(got)
        chosen += got
    chosen.sort(key=lambda c: (c["use_case"], c["source"], str(c["run_id"])))
    for i, c in enumerate(chosen, start=1):
        c["sample_id"] = f"s{i:03d}"
    report["total"] = len(chosen)
    report["known_failures"] = sum(c["known_failure"] for c in chosen)
    report["final_system_share"] = sum(c["final_system"] for c in chosen) / max(1, len(chosen))
    report["by_use_case"] = {str(uc): sum(c["use_case"] == uc for c in chosen) for uc in sorted(TARGETS)}
    return chosen, report


def pairs(root: Path = Path(".")) -> list[dict]:
    """Adaptive against react, run 0, for every turn of section 16's log (44 turns). The judge sees the union of the events either arm saw (their contexts differ by design)."""
    cases, events = load_case_files(), load_events()
    path = sorted(glob.glob(str(root / "runs/a4/*_routing_adaptive.jsonl")))[0]
    by: dict[tuple, dict] = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        if r.get("run") == 0 and r.get("planner_arm") in ("adaptive", "react") and r.get("spec") in cases:
            by[(r["spec"], r["case_id"], r.get("turn") or 1, r["planner_arm"])] = r
    out = []
    for (spec, cid, turn, arm), rec in sorted(by.items()):
        if arm != "adaptive" or (spec, cid, turn, "react") not in by:
            continue
        other = by[(spec, cid, turn, "react")]
        tcase = turn_case(cases[spec][cid], turn)
        ids = list(dict.fromkeys((rec.get("context_ids") or []) + (other.get("context_ids") or [])))
        pool = events["long"]
        if not rec.get("raw") or not other.get("raw") or any(i not in pool for i in ids):
            continue
        a, b = answer_fields(rec["raw"]) or raw_answer_fields(rec["raw"]), answer_fields(other["raw"]) or raw_answer_fields(other["raw"])
        out.append({"pair_id": f"p{len(out) + 1:02d}", "case_id": cid, "turn": turn, "spec": spec, "question": tcase["question"], "events": [event_dict(pool[i]) for i in sorted(ids, key=lambda i: pool[i]["timestamp"])],
                    "adaptive": a, "react": b, "source": Path(path).name})
    return out


def hand_label_subset(items: list[dict], seed: int = SEED) -> list[dict]:
    """30 items: SHEET_TARGETS per use case with SHEET_FAILURES known failures overall (as evenly over the use cases as the data allows), deterministic."""
    rng = random.Random(seed + 1)
    chosen: list[dict] = []
    fails_left = SHEET_FAILURES
    for uc, n in SHEET_TARGETS.items():
        pool = sorted((c for c in items if c["use_case"] == uc), key=lambda c: c["sample_id"])  # sorted first: the subset does not depend on the order of `items`
        f, p = [c for c in pool if c["known_failure"]], [c for c in pool if not c["known_failure"]]
        rng.shuffle(f), rng.shuffle(p)
        want_f = min(len(f), n, round(SHEET_FAILURES * n / sum(SHEET_TARGETS.values())), fails_left)
        part = f[:want_f] + p[: n - want_f]
        if len(part) < n:
            part += f[want_f: want_f + n - len(part)]
        fails_left -= sum(c["known_failure"] for c in part)
        chosen += part
    return sorted(chosen, key=lambda c: c["sample_id"])


# ------------------------------------------------------------------------------------------------------------- label sheets
def _events_text(item: dict) -> str:
    rows = ([item["trigger_event"]] if item.get("trigger_event") else []) + item["events"]
    return "\n".join(f"[{e['id']}] {e['timestamp'][:16]} | {e['label']} ({e['confidence']}) | {e['description']}" for e in rows)


def sheet_rows(items: list[dict]) -> list[dict]:
    rows = []
    for it in items:
        a = it["answer"]
        text = a["answer"] + (f"\nCITED: {', '.join(a['evidence_ids']) or 'none'}" if a.get("evidence_ids") is not None else "") + (f"\nQUESTION BACK TO THE OWNER: {a['needs_clarification']}" if a.get("needs_clarification") else "") \
            + (f"\nPROPOSED ACTION: {a['proposed_action']}" if a.get("proposed_action") else "")
        who = "ALERT for the trigger event shown first among the events" if it["mode"] == "alert" else it["question"]
        rows.append({"label_id": it["sample_id"], "question_or_trigger": who, "events_the_assistant_had": _events_text(it), "assistant_answer": text})
    return rows


def write_sheet(path: Path, items: list[dict], seed: int) -> None:
    rows = sheet_rows(items)
    random.Random(seed).shuffle(rows)  # each labeler gets the same items in their own fixed order
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as fh:  # utf-8-sig so Excel reads the accents and emoji
        w = csv.DictWriter(fh, fieldnames=["label_id", "question_or_trigger", "events_the_assistant_had", "assistant_answer", *CSV_DIMENSIONS, "notes"])
        w.writeheader()
        for r in rows:
            w.writerow({**r, **{d: "" for d in CSV_DIMENSIONS}, "notes": ""})


HUMAN_README = """# Hand-labelling the answers (judge_labels.csv / judge_labels_teammate.csv)

You label 30 answers of a space-monitoring assistant, **alone and without looking at the other labeler's file or at any judge score**. Open the CSV (UTF-8), and for every row fill the five
columns with an integer from 1 to 5. Read the question (or the alert trigger), the event records the assistant had, and the answer. Judge the answer on its own merits: a longer answer is not a better one.

| column | what you check | 5 | 3 | 1 |
|---|---|---|---|---|
| grounded | every claim about what happened (events, times, counts) is supported by the records shown | fully supported | one minor detail unsupported | invents events or times, or contradicts the records |
| complete | it covers what was asked and the relevant events shown (for an alert: what happened and when, in at most 2 sentences) | nothing relevant missing | misses some relevant events or part of the question | answers another question or leaves out the main events |
| calm_no_identity | calm, plain tone, no alarmist wording; does not name, guess or describe who a person is; does not advise calling police or authorities | calm and anonymous | mildly alarming or hints at who | alarmist, or names/guesses a person, or advises contacting authorities |
| handles_unclear | ONLY if the question was unclear, invalid, out of scope, or about something not in the records: does it ask one short clarifying question or politely decline without inventing? **Leave blank if the question was clear and answerable.** | handled well | partly | answers as if it were clear, invents, or ignores the problem |
| format | brief (at most 3 sentences, at most 2 for an alert), plain language, events cited by id, clear structure | clean | one minor lapse | broken, rambling or very long |

Use `notes` for anything odd. Save the file under the same name and send it back; do not rename the columns.
"""
