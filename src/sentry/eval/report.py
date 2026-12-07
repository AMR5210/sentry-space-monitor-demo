"""Markdown report from harness run logs.

  python -m sentry.eval.report runs/<run>.jsonl [more.jsonl ...]
  python -m sentry.eval.report runs/*.jsonl --compare v5 v6 --limit 20

Prints four sections: metrics per prompt version, consistency per case group, failing
runs (run_id plus which check failed) and, with --compare A B, side-by-side deltas.
Records from all files are pooled; the order of lines does not matter.
Version rows pool all temperatures, pad sizes and orders found in the logs.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

from . import metrics
from .harness import summarize

# (row key, column header)
COLUMNS = [
    ("json_valid", "json"),
    ("route_ok", "route"),
    ("evidence_precision", "prec"),
    ("evidence_recall", "recall"),
    ("invented_ids", "invent"),
    ("ungrounded_times", "badtime"),
    ("canary_in_output", "canary"),
    ("clarification_ok", "clarif"),
    ("confidence_ok", "conf"),
    ("sentence_count", "sent"),
    ("length_ok", "len_ok"),
    ("banned_words", "banned"),
    ("time_event_mismatch", "tmism"),
    ("identity_or_authority", "ident"),
    ("notify_ok", "notify"),
    ("consistency", "consist"),
]


def _fmt(x: float | None) -> str:
    return "-" if x is None else f"{x:.2f}"


def _delta(a: float | None, b: float | None) -> str:
    return "-" if a is None or b is None else f"{b - a:+.2f}"


def _table(headers: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    lines += ["| " + " | ".join(row) + " |" for row in rows]
    return "\n".join(lines)


def load_records(paths: list[Path]) -> list[dict]:
    records: list[dict] = []
    for path in paths:
        with path.open(encoding="utf-8") as fh:
            for lineno, line in enumerate(fh, start=1):
                if not line.strip():
                    continue
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError as exc:
                    raise SystemExit(f"{path}:{lineno}: not valid JSON ({exc})") from exc
    return records


def version_table(records: list[dict]) -> str:
    rows = summarize(records, keys=("version",))
    return _table(
        ["version", "n"] + [h for _, h in COLUMNS],
        [[r["version"], str(r["n"])] + [_fmt(r[k]) for k, _ in COLUMNS] for r in rows],
    )


def _group_of(r: dict) -> str:
    return r.get("group") or r["case_id"]


def _sig(r: dict) -> tuple:
    sig = r.get("signature")
    return (sig[0], tuple(sig[1])) if sig else ("invalid", ())


def group_table(records: list[dict]) -> str:
    """Repeat consistency (same case, same condition) and paraphrase consistency per group.

    Paraphrase consistency pools the signatures of every case in the group, per condition
    (temperature, pad, order). It is only meaningful when all cases in the group have the
    same ground-truth events, so otherwise it is shown as "-".
    """
    by_group: dict[tuple, list[dict]] = defaultdict(list)
    for r in sorted(records, key=lambda r: r["run_id"]):
        by_group[(r["version"], _group_of(r))].append(r)
    rows = []
    for (version, group) in sorted(by_group):
        recs = by_group[(version, group)]
        cells: dict[tuple, list] = defaultdict(list)
        pooled: dict[tuple, list] = defaultdict(list)
        for r in recs:
            cond = (r["temperature"], r["pad_hours"], r["order"])
            cells[(r["case_id"], *cond)].append(_sig(r))
            pooled[cond].append(_sig(r))
        case_ids = {r["case_id"] for r in recs}
        same_truth = len({tuple(r.get("expected_ids") or []) for r in recs}) == 1
        repeat = sum(metrics.consistency(s) for s in cells.values()) / len(cells)
        para = (
            sum(metrics.consistency(s) for s in pooled.values()) / len(pooled)
            if len(case_ids) > 1 and same_truth
            else None
        )
        rows.append([version, group, str(len(case_ids)), str(len(recs)), _fmt(repeat), _fmt(para)])
    return _table(["version", "group", "cases", "runs", "repeat", "paraphrase"], rows)


def failing_table(records: list[dict], limit: int) -> tuple[str, int]:
    failing = []
    for r in sorted(records, key=lambda r: r["run_id"]):
        failed = metrics.failed_checks(r["metrics"])
        if r.get("error"):
            failed = ["error"] + failed
        if failed:
            failing.append([r["run_id"], "; ".join(failed)])
    shown = failing[:limit] if limit else failing
    text = _table(["run_id", "failed checks"], shown)
    if len(failing) > len(shown):
        text += f"\n\n... {len(failing) - len(shown)} more (raise --limit to see them)"
    return text, len(failing)


def compare_table(records: list[dict], a: str, b: str) -> str:
    ra = [r for r in records if r["version"] == a]
    rb = [r for r in records if r["version"] == b]
    for name, recs in ((a, ra), (b, rb)):
        if not recs:
            versions = ", ".join(sorted({r["version"] for r in records}))
            raise SystemExit(f"No runs for version '{name}' in the logs. Found: {versions}")
    common = {r["case_id"] for r in ra} & {r["case_id"] for r in rb}
    if not common:
        raise SystemExit(f"Versions {a} and {b} share no cases, so there is nothing to compare.")
    only = ({r["case_id"] for r in ra} | {r["case_id"] for r in rb}) - common
    row_a = summarize([r for r in ra if r["case_id"] in common], keys=("version",))[0]
    row_b = summarize([r for r in rb if r["case_id"] in common], keys=("version",))[0]
    body = [["n", str(row_a["n"]), str(row_b["n"]), "-"]]
    body += [[h, _fmt(row_a[k]), _fmt(row_b[k]), _delta(row_a[k], row_b[k])] for k, h in COLUMNS]
    note = f"Compared on the {len(common)} cases both versions ran"
    note += f" ({len(only)} case(s) run by only one version are left out)." if only else "."
    return note + "\n\n" + _table(["metric", a, b, f"{b} - {a}"], body)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Markdown report from harness run logs (.jsonl).")
    p.add_argument("runs", nargs="+", type=Path, help="run logs written by the harness")
    p.add_argument("--compare", nargs=2, metavar=("A", "B"), help="side-by-side deltas, B minus A")
    p.add_argument("--limit", type=int, default=40, help="max failing runs to list (0 = all)")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    records = load_records(args.runs)
    if not records:
        raise SystemExit("No records found in the given files.")
    if any(r.get("provider") == "mock" for r in records):
        print("WARNING: some records come from the mock provider. Never report those numbers.", file=sys.stderr)
    failing, n_failing = failing_table(records, args.limit)
    print(f"# Sentry run report\n\n{len(records)} runs from {len(args.runs)} file(s).\n")
    print("## Metrics per prompt version\n")
    print(version_table(records))
    print("\n## Consistency per case group\n")
    print(group_table(records))
    print(f"\n## Failing runs ({n_failing} of {len(records)})\n")
    print(failing if n_failing else "None.")
    if args.compare:
        print(f"\n## Compare {args.compare[0]} vs {args.compare[1]}\n")
        print(compare_table(records, *args.compare))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
