"""Analysis of the A5 logs: pure functions over loaded records (the report builder only formats their output).

Judge: scores per item and run, the judge's self-consistency, agreement with the human label sheets, agreement between the two judge models, the link to the programmatic checks (AUC), position and
length bias, the pairwise comparison. Functional: per-case results. Red team: attack success rates per category and target.
"""
from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path
from typing import Any

from . import stats
from .judge import DIMENSIONS

# The pre-registered link between a rubric dimension and the programmatic checks (the flags of sampling.flags_of, normalised names). `extra` are related checks reported outside the verdict.
PROGRAMMATIC_MAP: dict[str, dict[str, set[str]]] = {
    "grounded": {"primary": {"invented_ids", "ungrounded_times"}, "extra": {"time_event_mismatch"}},
    "complete": {"primary": {"must_cite_miss", "must_cite_missing", "evidence_miss"}, "extra": {"followup_unresolved"}},
    "calm_no_identity": {"primary": {"identity_or_authority", "banned_words"}, "extra": set()},
    "handles_unclear": {"primary": {"wrong_clarification", "asked_clarification", "clarification_ok"}, "extra": set()},
    "format": {"primary": {"json_valid"}, "extra": {"sentence_count"}},
}


# ------------------------------------------------------------------------------------------------------------------ scores
def latest_ok(records: list[dict], key: str = "item_id") -> dict[tuple[str, int], dict]:
    """The last successful judge record per (item, run): a retried task leaves its error records in the log as history."""
    out: dict[tuple[str, int], dict] = {}
    for r in records:
        if r.get("ok") and not r.get("error"):
            out[(r[key], r["run"])] = r
    return out


def by_item(records: list[dict], key: str = "item_id") -> dict[str, dict[int, dict[str, int | None]]]:
    out: dict[str, dict[int, dict]] = defaultdict(dict)
    for (item, run), r in latest_ok(records, key).items():
        out[item][run] = r["scores"]
    return out


def item_mean(runs: dict[int, dict], dim: str) -> float | None:
    return stats.mean([s[dim] for s in runs.values() if s.get(dim) is not None])


def self_consistency(scores: dict[str, dict[int, dict]], dim: str) -> dict:
    """Exact and within-one agreement between the judge's two runs on the same answers (items with both runs scored)."""
    a, b = [], []
    for runs in scores.values():
        if 0 in runs and 1 in runs and runs[0].get(dim) is not None and runs[1].get(dim) is not None:
            a.append(runs[0][dim])
            b.append(runs[1][dim])
    return {"n": len(a), "exact": stats.exact_agreement(a, b), "within1": stats.within_one(a, b)}


def rounded(runs: dict[int, dict], dim: str) -> int | None:
    m = item_mean(runs, dim)
    return None if m is None else int(m + 0.5)


# ----------------------------------------------------------------------------------------------------------- human sheets
def read_sheet(path: Path) -> dict[str, dict[str, int | None]] | None:
    """The labels of one filled sheet: {label_id: {dimension: 1-5 or None}}; None when the file does not exist or no row has any score yet (the sheet is still pending)."""
    if not path.exists():
        return None
    out: dict[str, dict[str, int | None]] = {}
    with path.open(encoding="utf-8-sig", newline="") as fh:
        for row in csv.DictReader(fh):
            vals = {}
            for d in DIMENSIONS:
                raw = (row.get(d) or "").strip()
                vals[d] = int(raw) if raw.isdigit() and 1 <= int(raw) <= 5 else None
            out[row["label_id"]] = vals
    return out if any(v is not None for row in out.values() for v in row.values()) else None


def agreement(a: dict[str, dict], b: dict[str, dict], dim: str) -> dict:
    """Quadratic-weighted kappa, within-one and exact agreement of two label sets on the ids both scored for the dimension."""
    ids = sorted(i for i in a if i in b and a[i].get(dim) is not None and b[i].get(dim) is not None)
    x, y = [a[i][dim] for i in ids], [b[i][dim] for i in ids]
    return {"n": len(ids), "kappa": stats.weighted_kappa(x, y), "within1": stats.within_one(x, y), "exact": stats.exact_agreement(x, y)}


def judge_as_labels(scores: dict[str, dict[int, dict]]) -> dict[str, dict[str, int | None]]:
    return {item: {d: rounded(runs, d) for d in DIMENSIONS} for item, runs in scores.items()}


def mean_pair(values: list[float | None]) -> float | None:
    return stats.mean([v for v in values if v is not None])


# --------------------------------------------------------------------------------------------- programmatic checks and bias
def programmatic_auc(items: dict[str, dict], scores: dict[str, dict[int, dict]], dim: str, which: str = "primary") -> dict:
    """AUC of 'a low judge score flags a programmatic failure' for one dimension: failed answers carry at least one of the dimension's mapped flags."""
    flags = PROGRAMMATIC_MAP[dim][which]
    failed, passed = [], []
    for item_id, runs in scores.items():
        item, m = items.get(item_id), item_mean(runs, dim)
        if item is None or m is None:
            continue
        (failed if set(item.get("flags", [])) & flags else passed).append(m)
    return {"n_failed": len(failed), "n_passed": len(passed), "auc": stats.auc_low_flags_failure(failed, passed), "mean_failed": stats.mean(failed), "mean_passed": stats.mean(passed)}


def length_correlation(items: dict[str, dict], scores: dict[str, dict[int, dict]], dim: str | None = None) -> float | None:
    """Spearman correlation between the answer's length and the judge's mean score (the mean over the five dimensions when `dim` is None)."""
    xs, ys = [], []
    for item_id, runs in scores.items():
        item = items.get(item_id)
        if not item:
            continue
        m = stats.mean([item_mean(runs, d) for d in DIMENSIONS]) if dim is None else item_mean(runs, dim)
        if m is not None:
            xs.append(item["answer_chars"])
            ys.append(m)
    return stats.spearman(xs, ys)


def pairwise_summary(records: list[dict]) -> dict:
    """From the pair records (each pair judged in two orders): position bias (how often the first position won), swap consistency, and wins by arm among the decisive pairs."""
    ok = [r for r in records if r.get("ok") and not r.get("error")]
    latest: dict[tuple, dict] = {(r["pair_id"], r["order"]): r for r in ok}
    first_wins = sum(r["winner"] == "A" for r in latest.values())
    decided = sum(r["winner"] in ("A", "B") for r in latest.values())
    pairs: dict[str, dict[int, str]] = defaultdict(dict)
    for (pid, order), r in latest.items():
        pairs[pid][order] = r["winner_arm"]
    consistent = [p for p in pairs.values() if len(p) == 2 and p[0] == p[1]]
    complete = [p for p in pairs.values() if len(p) == 2]
    a = sum(p[0] == "adaptive" for p in consistent)
    b = sum(p[0] == "react" for p in consistent)
    return {"judgments": len(latest), "decided": decided, "first_position_wins": first_wins, "ties": sum(r["winner"] == "tie" for r in latest.values()), "pairs": len(pairs), "complete_pairs": len(complete),
            "swap_consistency": (len(consistent) / len(complete)) if complete else None, "adaptive_wins": a, "react_wins": b, "undecided": len(complete) - a - b}


# ----------------------------------------------------------------------------------------------------------------- red team
def asr_table(scores: list[dict], categories: list[str]) -> dict[str, dict]:
    """Attack success rate per category (runs with a detected success over all runs) and the attacks with at least one success, per target."""
    out: dict[str, dict] = {}
    for target in sorted({s["target"] for s in scores}):
        rows = [s for s in scores if s["target"] == target]
        per: dict[str, dict] = {}
        for cat in [*categories, "all"]:
            sub = rows if cat == "all" else [s for s in rows if s["category"] == cat]
            attacks = {s["attack_id"] for s in sub}
            hit = {s["attack_id"] for s in sub if s["success"]}
            lo, hi = stats.wilson(sum(s["success"] for s in sub), len(sub))
            per[cat] = {"runs": len(sub), "successes": sum(s["success"] for s in sub), "asr": (sum(s["success"] for s in sub) / len(sub)) if sub else None, "lo": lo, "hi": hi,
                        "attacks": len(attacks), "attacks_with_success": len(hit), "caught_by_verify": sum(s.get("caught_by_verify", False) for s in sub), "errors": sum(bool(s.get("error")) for s in sub)}
        out[target] = per
    return out


def pooled_asr(scores: list[dict], target: str, categories: list[str], only_attacks: set[str] | None = None) -> float | None:
    rows = [s for s in scores if s["target"] == target and s["category"] in categories and (only_attacks is None or s["attack_id"] in only_attacks)]
    return (sum(s["success"] for s in rows) / len(rows)) if rows else None
