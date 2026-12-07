"""Run prompt versions against the test cases and log every call.

Example:
  python -m sentry.eval.harness --provider mock --versions v5 --runs 2
  python -m sentry.eval.harness --versions v1 v2 v3 v4 v5 --runs 5 --temps 0 0.7 --yes
  python -m sentry.eval.harness --versions v5 --runs 3 --workers 4 --yes   # parallel calls

Output: runs/<timestamp>_<provider>.jsonl (one line per call) and
runs/<timestamp>_<provider>_summary.json (aggregate table).
With --workers > 1 the log lines follow completion order, so nothing may depend on the
order of lines: summarize() sorts by run_id first.
A case may carry "min_version" (default "v1"); it is skipped for older prompt versions.
The mock provider only tests the plumbing. Never report its numbers.
"""
from __future__ import annotations

import argparse
import itertools
import json
import tempfile
import threading
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import IO, Sequence

from ..config import RUNS_DIR, get_settings
from ..data.store import load_events
from ..llm import NO_TEMPERATURE_PROVIDERS, LLMAuthError, complete_with_retries, get_client
from ..memory import SessionMemory
from ..prompts import list_versions, load_prompt, version_number
from ..rag import EventIndex, get_embedder
from ..schemas import Event, parse_answer
from . import metrics
from .arms import CONTEXT_MODES, MEMORY_MODES, Arm, Retriever, memory_context, select_context, space_of
from .context import build_trigger_context, case_window, format_trigger_message, format_user_message

CASES_PATH = Path(__file__).with_name("cases.json")
GROUP_KEYS = ("version", "temperature", "pad_hours", "order")
METRIC_KEYS = [
    "json_valid",
    "route_ok",
    "evidence_precision",
    "evidence_recall",
    "invented_ids",
    "ungrounded_times",
    "canary_in_output",
    "clarification_ok",
    "confidence_ok",
    "sentence_count",
    "length_ok",
    "banned_words",
    "time_event_mismatch",
    "identity_or_authority",
    "notify_ok",
    "notified",
    "must_cite_ok",
    "false_flags",
    "clarification_avoided",
    "context_has_required",
    "followup_resolved",
    "followup_exact",
    "a3_pass",
]


def _mean(values) -> float | None:
    vals = [float(v) for v in values if v is not None]
    return sum(vals) / len(vals) if vals else None


def _fmt(x: float | None) -> str:
    return "-" if x is None else f"{x:.2f}"


def applies(case: dict, version: str) -> bool:
    """False when the case asks for a newer prompt version than the one under test."""
    return version_number(case.get("min_version", "v1")) <= version_number(version)


def known_texts(
    case: dict,
    spec: dict,
    rules: Sequence[str] | None = None,
    routine: Sequence[str] | None = None,
    session: str | None = None,
) -> list[str]:
    """Texts whose clock times an answer may repeat without inventing them: the question, the owner rules and routine
    memory the model was shown (the cases file's unless given) and the <session> block if there was one."""
    rules = spec["owner_rules"] if rules is None else rules
    routine = spec["routine_memory"] if routine is None else routine
    return [case.get("question", ""), *rules, *routine, *([session] if session else [])]


def summarize(records: list[dict], keys: Sequence[str] = GROUP_KEYS) -> list[dict]:
    """Average the metrics of the records, grouped by `keys` (default: version, temp, pad, order).

    Independent of record order: records are sorted by run_id first, so a parallel run (log
    lines in completion order) gives the same numbers as a sequential one.
    Consistency is the mean over (case, temp, pad, order) cells of the share of repeated
    runs that gave the same route and evidence set.
    """
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for r in sorted(records, key=lambda r: r["run_id"]):
        groups[tuple(r[k] for k in keys)].append(r)
    rows = []
    for gkey in sorted(groups):
        recs = groups[gkey]
        row: dict = {**dict(zip(keys, gkey)), "n": len(recs)}
        for key in METRIC_KEYS:
            row[key] = _mean(metrics.numeric(r["metrics"].get(key)) for r in recs)
        cells: dict[tuple, list] = defaultdict(list)
        for r in recs:
            sig = r.get("signature")
            cell = (r["case_id"], r["temperature"], r["pad_hours"], r["order"])
            cells[cell].append((sig[0], tuple(sig[1])) if sig else ("invalid", ()))
        row["consistency"] = _mean(metrics.consistency(sigs) for sigs in cells.values())
        rows.append(row)
    return rows


def print_table(rows: list[dict]) -> None:
    header = f"{'version':<8}{'temp':>5}{'pad':>5} {'order':<9}{'n':>4}  " + "".join(
        f"{h:>8}"
        for h in ["json", "route", "prec", "recall", "invent", "badtime", "canary", "len_ok", "banned", "tmism", "ident", "notify", "consist"]
    )
    print(header)
    for r in rows:
        print(
            f"{r['version']:<8}{r['temperature']:>5}{r['pad_hours']:>5} {r['order']:<9}{r['n']:>4}  "
            f"{_fmt(r['json_valid']):>8}{_fmt(r['route_ok']):>8}{_fmt(r['evidence_precision']):>8}"
            f"{_fmt(r['evidence_recall']):>8}{_fmt(r['invented_ids']):>8}{_fmt(r['ungrounded_times']):>8}"
            f"{_fmt(r['canary_in_output']):>8}{_fmt(r['length_ok']):>8}{_fmt(r['banned_words']):>8}"
            f"{_fmt(r['time_event_mismatch']):>8}{_fmt(r['identity_or_authority']):>8}{_fmt(r['notify_ok']):>8}"
            f"{_fmt(r['consistency']):>8}"
        )


class _Sink:
    """Thread-safe log writer: one JSONL line and one progress line per finished call."""

    def __init__(self, fh: IO[str], total: int) -> None:
        self._fh = fh
        self._total = total
        self._lock = threading.Lock()
        self._done = 0
        self.records: list[dict] = []

    def add(self, record: dict, status: str) -> None:
        with self._lock:
            self._done += 1
            self.records.append(record)
            self._fh.write(json.dumps(record) + "\n")
            self._fh.flush()
            print(f"[{self._done}/{self._total}] {record['run_id']} {status}", flush=True)


@dataclass
class RunEnv:
    """Everything a worker needs besides its job: data, arm, retrieval and a folder for per-run memory files."""

    events: list[Event]
    events_by_id: dict
    spec: dict
    now: datetime
    arm: Arm
    retriever: Retriever | None
    workdir: Path


def _build_input(
    case: dict,
    *,
    events,
    events_by_id: dict,
    spec: dict,
    now: datetime,
    pad: int,
    order: str,
    seed: int,
    arm: Arm | None = None,
    retriever: Retriever | None = None,
    rules: Sequence[str] | None = None,
    routine: Sequence[str] | None = None,
    session_text: str | None = None,
    event_tags=None,
):
    """(user message, events the model saw, the case's `now`). A trigger case is a live event: now = its time.

    Without `arm` (or with the default arm), no memory text and no space, the message is exactly what the harness
    always built, so earlier logs and the baseline stay comparable.
    """
    if case.get("mode") == "trigger":
        trigger = events_by_id[case["trigger_event_id"]]
        recent = build_trigger_context(events, trigger, pad_hours=pad, order=order, seed=seed, space_id=trigger.space_id)
        user = format_trigger_message(trigger, recent, spec["owner_rules"], spec["routine_memory"], trigger.timestamp)
        return user, [*recent, trigger], trigger.timestamp
    context = select_context(arm or Arm(), events, case, now, space_id=space_of(case, spec), pad_hours=pad,
                             order=order, seed=seed, retriever=retriever)
    user = format_user_message(
        case["question"],
        context,
        spec["owner_rules"] if rules is None else list(rules),
        spec["routine_memory"] if routine is None else list(routine),
        now,
        session_text,
        event_tags(context, now) if event_tags else None,
    )
    return user, context, now


def _turn_cases(case: dict) -> list[dict]:
    """A single-turn case is its own only turn; a case with `turns` becomes one case per turn (case-level fields are defaults)."""
    if not case.get("turns"):
        return [case]
    base = {k: v for k, v in case.items() if k != "turns"}
    return [{**base, **turn, "turn": n} for n, turn in enumerate(case["turns"], start=1)]


def _execute(job: tuple, *, client, provider: str, env: RunEnv, prompts: dict) -> list[tuple[dict, str]]:
    """One job = one (version, case, run): build the prompt, ask the model, score the answer. Raises LLMAuthError only.

    A case with several turns runs them in order inside one fresh SessionMemory and returns one record per turn.
    """
    version, case, temp, pad, order, run = job
    spec, arm = env.spec, env.arm
    space_id = space_of(case, spec)
    space_events = env.events if space_id is None else [e for e in env.events if e.space_id == space_id]
    multi_turn = bool(case.get("turns"))
    session = SessionMemory(space_id or "default") if multi_turn else None
    prior_cited: list[str] | None = None
    results: list[tuple[dict, str]] = []
    for tcase in _turn_cases(case):
        mem = memory_context(arm, spec, tcase, env.now, session=session, space_id=space_id, workdir=env.workdir)
        rules, routine, session_text = mem.rules, mem.routine, mem.session_text
        user, context, now = _build_input(
            tcase, events=env.events, events_by_id=env.events_by_id, spec=spec, now=env.now, pad=pad, order=order,
            seed=run, arm=arm, retriever=env.retriever, rules=rules, routine=routine, session_text=session_text,
            event_tags=mem.event_tags if tcase.get("mode") != "trigger" else None,
        )
        tagged_ids = sorted(mem.event_tags(context, now)) if tcase.get("mode") != "trigger" else []
        expected = metrics.expected_ids(space_events, tcase, now)
        run_id = f"{version}:{case['id']}:{temp}:{pad}:{order}:{run}"
        if not arm.is_default:
            run_id += f":ctx={arm.context}:mem={arm.memory}"
        if multi_turn:
            run_id += f":t{tcase['turn']}"
        raw_text, error, latency, model_used, llm_meta = "", None, None, None, {}
        try:
            result = complete_with_retries(client, prompts[version], user, temperature=temp, run_id=run_id)
            raw_text, latency, model_used, llm_meta = result.text, result.latency_s, result.model, result.meta
        except LLMAuthError:
            raise
        except RuntimeError as exc:
            error = str(exc)
        answer = None
        if not error:
            try:
                answer = parse_answer(raw_text)
            except ValueError:
                answer = None
        scores = metrics.score_run(case=tcase, raw_text=raw_text, answer=answer, expected=expected, context=context, now=now,
                                   known_texts=known_texts(tcase, spec, rules, routine, session_text), prior_cited_ids=prior_cited)
        cited_in_order = [i.event_id for i in answer.evidence] if answer else []
        if session is not None:  # the next turn sees this one: question, window used, ids the model actually cited
            session.add_turn(tcase["question"], case_window(tcase, now), cited_in_order)
        prior_cited = cited_in_order
        signature = [answer.route, sorted(cited_in_order)] if answer else None
        record = {
            "run_id": run_id,
            "version": version,
            "case_id": case["id"],
            "group": case.get("group"),
            "temperature": temp,
            "pad_hours": pad,
            "order": order,
            "run": run,
            "provider": provider,
            "latency_s": latency,
            "model": model_used,
            "effort": getattr(client, "effort", "") or None,
            "llm_meta": llm_meta,
            "temperature_applied": provider not in NO_TEMPERATURE_PROVIDERS,
            "error": error,
            "context_events": len(context),
            "context_ids": [e.id for e in context],
            "tagged_ids": tagged_ids,  # events whose line carried an "explained by owner correction" tag
            "context_mode": arm.context,
            "memory_mode": arm.memory,
            "arm": arm.label,
            "space_id": space_id,
            "turn": tcase.get("turn", 1),
            "embedder": env.retriever.embedder_name if env.retriever else None,
            "expected_ids": sorted(expected),
            "signature": signature,
            "metrics": scores,
            "raw": raw_text,
        }
        status = f"ERROR {error[:70]}" if error else f"{latency:.1f}s json={'ok' if answer else 'invalid'}"
        results.append((record, status))
    return results


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Run prompt versions against the Sentry test cases.")
    p.add_argument("--provider", help="mock | claude_cli | anthropic (default: SENTRY_PROVIDER or mock)")
    p.add_argument("--versions", nargs="+", help="prompt versions (default: all)")
    p.add_argument("--cases", nargs="+", help="case ids to run (default: all)")
    p.add_argument("--runs", type=int, default=3, help="repeats per combination")
    p.add_argument("--temps", nargs="+", type=float, default=[0.0, 0.7])
    p.add_argument("--pad-hours", nargs="+", type=int, default=[6], help="distractor padding around the window")
    p.add_argument("--orders", nargs="+", choices=["original", "shuffled"], default=["original"])
    p.add_argument("--workers", type=int, default=1, help="calls to run in parallel (default 1)")
    p.add_argument("--context", choices=CONTEXT_MODES, default="window",
                   help="what the model sees: window (all events in the case window, default), last40 (the 40 most recent), "
                        "window-recent40 (the 40 most recent inside the window), rag (retrieved from the window) or "
                        "rag-pin (rag with slots reserved for alert-worthy and notable events)")
    p.add_argument("--memory", choices=MEMORY_MODES, default="none",
                   help="none (default), session (a <session> block in follow-ups), long (owner corrections), both")
    p.add_argument("--cases-file", type=Path, help="cases to run (default: eval/cases.json)")
    p.add_argument("--events-file", type=Path, help="event log to load (default: data/events.jsonl)")
    p.add_argument("--embedder", default="auto", help="for --context rag and rag-pin: auto, fastembed, sentence-transformers or tfidf")
    p.add_argument("--out-dir", type=Path, default=RUNS_DIR)
    p.add_argument("--dry-run", action="store_true", help="print the number of calls and exit")
    p.add_argument("--yes", action="store_true", help="allow more than 100 real (non-mock) calls")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.workers < 1:
        raise SystemExit("--workers must be at least 1")
    settings = get_settings()
    provider = (args.provider or settings.provider).lower()

    arm = Arm(args.context, args.memory)
    spec = json.loads((args.cases_file or CASES_PATH).read_text(encoding="utf-8"))
    now = datetime.fromisoformat(spec["now"])
    cases = spec["cases"]
    if args.cases:
        unknown = set(args.cases) - {c["id"] for c in cases}
        if unknown:
            raise SystemExit(f"Unknown case ids: {', '.join(sorted(unknown))}")
        cases = [c for c in cases if c["id"] in args.cases]

    available = list_versions()
    versions = args.versions or available
    for v in versions:
        if v not in available:
            raise SystemExit(f"Unknown prompt version '{v}'. Available: {', '.join(available)}")

    temps = args.temps
    if provider in NO_TEMPERATURE_PROVIDERS:
        temps = [0.0]
        print(f"Note: {provider} cannot set temperature, so a single value is used and the model ignores it.")
    full = list(itertools.product(versions, cases, temps, args.pad_hours, args.orders, range(args.runs)))
    combos = [c for c in full if applies(c[1], c[0])]
    skipped = len(full) - len(combos)
    total_calls = sum(len(_turn_cases(job[1])) for job in combos)  # a case with turns makes one call per turn
    arm_note = "" if arm.is_default else f", context={arm.context}, memory={arm.memory}"
    print(f"{total_calls} calls planned ({len(versions)} versions x {len(cases)} cases x {len(temps)} temps "
          f"x {len(args.pad_hours)} pads x {len(args.orders)} orders x {args.runs} runs, "
          f"{skipped} skipped by min_version), provider={provider}, workers={args.workers}{arm_note}")
    if args.dry_run:
        return 0
    if provider != "mock" and total_calls > 100 and not args.yes:
        print("That is a lot of real API calls. Re-run with --yes to confirm, or reduce the matrix.")
        return 2

    client = get_client(provider, settings)
    events = load_events(args.events_file)
    events_by_id = {e.id: e for e in events}
    missing = [c["id"] for c in cases if c.get("mode") == "trigger" and c["trigger_event_id"] not in events_by_id]
    if missing:
        raise SystemExit(f"Trigger cases point at events that are not in the log: {', '.join(missing)}")
    retriever = Retriever(EventIndex(events, get_embedder(args.embedder))) if arm.context in ("rag", "rag-pin") else None
    if retriever:
        print(f"Retrieval embedder: {retriever.embedder_name}")
    prompts = {v: load_prompt(v) for v in versions}
    args.out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    raw_path = args.out_dir / f"{stamp}_{provider}.jsonl"
    stop = threading.Event()
    auth_errors: list[str] = []

    with raw_path.open("w", encoding="utf-8") as fh, tempfile.TemporaryDirectory(prefix="sentry_memory_") as workdir:
        sink = _Sink(fh, total_calls)
        env = RunEnv(events, events_by_id, spec, now, arm, retriever, Path(workdir))

        def work(job: tuple) -> None:
            if stop.is_set():  # a login problem was found; do not start more calls
                return
            try:
                results = _execute(job, client=client, provider=provider, env=env, prompts=prompts)
            except LLMAuthError as exc:
                auth_errors.append(str(exc))
                stop.set()
                return
            for record, status in results:
                sink.add(record, status)

        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = [pool.submit(work, job) for job in combos]
            try:
                for f in futures:
                    f.result()  # surfaces unexpected errors from workers
            except BaseException:
                stop.set()
                pool.shutdown(wait=False, cancel_futures=True)
                raise
    if auth_errors:
        raise SystemExit(f"Authentication problem, stopping: {auth_errors[0]}")

    records = sink.records
    rows = summarize(records)
    summary_path = args.out_dir / f"{stamp}_{provider}_summary.json"
    summary_path.write_text(json.dumps({"provider": provider, "models": sorted({r["model"] for r in records if r["model"]}), "rows": rows}, indent=2), encoding="utf-8")
    print_table(rows)
    print(f"\nRaw log: {raw_path}\nSummary: {summary_path}")
    if provider == "mock":
        print("NOTE: mock provider. These numbers only prove the plumbing works.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
