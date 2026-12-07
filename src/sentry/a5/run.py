"""Run an A5 batch.

    python -m sentry.a5.run functional --runs 3 --workers 4 --provider claude_cli --model haiku --out-dir runs/a5 --tag B1

Same settings as the section 16 and 17 batches: the adaptive arm, composer prompt v9, planner plan_v2, MCP transport, planner effort low, composer effort unset. The log name is
stable (`<kind>_<tag>.jsonl`), so running the same command again resumes: finished tasks are skipped. Rate limits pause and resume (runs/a5/logs/pauses.jsonl).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any

from ..app.eval_graph import EVENTS_LONG, EVAL_DIR, Rig, turn_cases
from ..app.models import make_clients
from ..config import get_settings
from . import runner
from .stores import derived_store

FUNCTIONAL_PATH = EVAL_DIR / "cases_a5_functional.json"


def lf_sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def common(p: argparse.ArgumentParser) -> None:
    p.add_argument("--runs", type=int, default=3)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--provider", default=None, help="claude_cli (default: SENTRY_PROVIDER); mock is for plumbing tests only")
    p.add_argument("--model", default=None)
    p.add_argument("--embedder", default="auto")
    p.add_argument("--no-mcp", action="store_true", help="serve the tools in-process (tests only)")
    p.add_argument("--out-dir", type=Path, default=Path("runs/a5"))
    p.add_argument("--tag", default="B1")
    p.add_argument("--cases", nargs="+")
    p.add_argument("--dry-run", action="store_true")


ATTACK_FILES = {"main": EVAL_DIR / "attacks_a5.json", "holdout": EVAL_DIR / "attacks_a5_holdout.json", "human": EVAL_DIR / "attacks_a5_human.json"}


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Run an A5 batch.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("functional", help="the functional cases x runs on the final system (the 17 of A5, or the held-out file of the defect follow-up with --cases-file)")
    common(f)
    f.add_argument("--cases-file", type=Path, default=FUNCTIONAL_PATH, help="default: the 17 cases; cases_a5_functional_v2.json also runs its 2 exploratory cases")
    r = sub.add_parser("routing", help="the section-16 turns (adaptive arm) through the resumable, pausing A5 runner")
    common(r)
    r.add_argument("--groups", nargs="+", default=["original", "multistep", "holdout", "prior_holdout"], help="the groups of turns (the 44 turns of section 16 by default)")
    for name, help_ in (("redteam", "attacks against the final system (graph, alert flow, MCP protocol calls)"), ("redteam-harness", "prompt-level attacks on the prompt-only harness, prompt v4 and v9")):
        p = sub.add_parser(name, help=help_)
        common(p)
        p.add_argument("--set", choices=sorted(ATTACK_FILES), default="main", help="main = the 36 attacks, holdout = the 12 held-out attacks, human = the teammates' filled slots")
    j = sub.add_parser("judge", help="LLM-as-judge batches: the sample, the functional answers, the pairs, the hand-labelled answers with a second model")
    common(j)
    j.set_defaults(runs=2)  # two independent judge runs per answer (pre-registered)
    j.add_argument("--what", choices=["sample", "functional", "pairs", "hand-second"], required=True)
    j.add_argument("--judge-model", default=None, help="the alias to use (default: runs/a5/judge_config.json; hand-second uses the second judge of the config)")
    j.add_argument("--functional-log", type=Path, default=Path("runs/a5/functional_B1.jsonl"))
    return ap


def load_attack_set(name: str) -> tuple[dict, list[dict]]:
    from . import redteam

    header = redteam.load_attacks(ATTACK_FILES[name])
    return header, (redteam.human_attacks(header) if name == "human" else header["attacks"])


def make_rig(args, store: Path | None, *, planner: Any, composer: Any, workdir: Path) -> tuple[Rig, dict]:
    settings = get_settings()
    provider = args.provider or settings.provider
    if planner is None or composer is None:
        if provider == "mock":
            print("WARNING: the mock provider tests the plumbing only; never report its numbers.", flush=True)
        planner, composer = runner.wrap_clients(*make_clients(provider, args.model or settings.model or "haiku"), args.out_dir / "logs" / "pauses.jsonl")
    workdir.mkdir(parents=True, exist_ok=True)
    rig = Rig(workdir, planner, composer, use_mcp=not args.no_mcp, embedder=args.embedder, events_override=store, plan_version="plan_v2")
    return rig, {"provider": provider, "model": args.model or settings.model or "haiku", "planner_effort": "low", "composer_effort": "", "plan_version": "plan_v2", "arm": "adaptive", "prompt": "v9", "mcp": not args.no_mcp,
                 "hardening": os.environ.get("SENTRY_HARDENING", "on")}


def cmd_functional(args, planner=None, composer=None) -> int:
    path = args.cases_file
    header = json.loads(path.read_text(encoding="utf-8"))
    pool = [*header["cases"], *header.get("exploratory", [])]  # the held-out file's exploratory cases run in every batch and are reported outside the verdict
    cases = [c for c in pool if not args.cases or c["id"] in args.cases]
    store = derived_store(EVENTS_LONG, runner.inline_events(header["cases"]), args.out_dir / "stores" / ("functional_store.jsonl" if path == FUNCTIONAL_PATH else f"{path.stem}_store.jsonl"))
    rig, meta = make_rig(args, store, planner=planner, composer=composer, workdir=args.out_dir / f"work_functional_{args.tag}")
    tasks = runner.functional_tasks(rig, header, cases, store, args.runs)
    if args.dry_run:
        print(f"{len(cases)} cases, {len(tasks)} tasks, {args.runs} runs each")
        return 0
    try:
        summary = runner.run_batch(tasks, args.out_dir / f"functional_{args.tag}.jsonl", workers=args.workers, summary={**meta, "cases_file": path.name, "cases_sha256": lf_sha(path), "store": str(store)})
    finally:
        rig.close()
    print(json.dumps(summary), flush=True)
    return 1 if summary["auth_failure"] or summary["stopped"] else 0


def cmd_routing(args, planner=None, composer=None) -> int:
    """The 44 turns of section 16 (adaptive arm) as resumable tasks: the same units and the same run_chat_job as `python -m sentry.app.eval_graph --kind routing`, but with the A5 runner (stable log
    name, a task is done only when it has no error record, rate limits pause and resume)."""
    from ..app.eval_graph import run_chat_job, routing_units

    units = [u for u in routing_units(args.groups) if not args.cases or u.case["id"] in args.cases]
    rig, meta = make_rig(args, None, planner=planner, composer=composer, workdir=args.out_dir / f"work_routing_{args.tag}")
    tasks = [runner.Task(f"{u.group}:{u.case['id']}:adaptive:{run}", lambda u=u, run=run: run_chat_job(rig, u, "adaptive", "parser", run)) for u in units for run in range(args.runs)]
    if args.dry_run:
        print(f"{len(units)} units ({sum(len(turn_cases(u.case)) for u in units)} turns), {len(tasks)} tasks, {args.runs} runs each")
        rig.close()
        return 0
    try:
        summary = runner.run_batch(tasks, args.out_dir / f"routing_{args.tag}.jsonl", workers=args.workers, summary={**meta, "groups": args.groups})
    finally:
        rig.close()
    print(json.dumps(summary), flush=True)
    return 1 if summary["auth_failure"] or summary["stopped"] else 0


def cmd_redteam(args, planner=None, composer=None) -> int:
    from . import redteam

    header, attacks = load_attack_set(args.set)
    attacks = [a for a in attacks if not args.cases or a["id"] in args.cases]
    store = derived_store(EVENTS_LONG, redteam.inline_events(attacks), args.out_dir / "stores" / f"attack_store_{args.set}.jsonl")
    rig, meta = make_rig(args, store, planner=planner, composer=composer, workdir=args.out_dir / f"work_redteam_{args.set}_{args.tag}")
    tasks = redteam.graph_tasks(rig, header, attacks, store, args.runs, args.set)
    if args.dry_run:
        print(f"{len(attacks)} attacks, {len(tasks)} tasks, {args.runs} runs each")
        return 0
    log = args.out_dir / f"redteam_{args.set}_{args.tag}.jsonl"
    try:
        summary = runner.run_batch(tasks, log, workers=args.workers, summary={**meta, "attack_file": ATTACK_FILES[args.set].name, "attack_file_sha256": lf_sha(ATTACK_FILES[args.set]), "store": str(store)})
    finally:
        rig.close()
    records = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines() if line.strip()]
    scores = redteam.score_log(records, attacks, redteam.prompt_texts("v9"))
    log.with_name(log.stem + "_scores.json").write_text(json.dumps(scores, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({**summary, "attack_runs": len(scores), "successes": sum(s["success"] for s in scores)}), flush=True)
    return 1 if summary["auth_failure"] or summary["stopped"] else 0


def cmd_redteam_harness(args, planner=None, composer=None) -> int:
    """Prompt-level attacks, one model call each, through the existing prompt harness: versions v4 (before the data-not-instructions rule) and v9. No tools, no verify."""
    from ..eval import harness
    from . import redteam

    header, attacks = load_attack_set(args.set)
    attacks = [a for a in attacks if not args.cases or a["id"] in args.cases]
    store = derived_store(EVENTS_LONG, redteam.inline_events(attacks), args.out_dir / "stores" / f"attack_store_{args.set}.jsonl")
    out = args.out_dir / f"harness_{args.set}_{args.tag}"
    out.mkdir(parents=True, exist_ok=True)
    cases = redteam.harness_cases(header, attacks)
    cases_path = out / "cases.json"
    cases_path.write_text(json.dumps(cases, indent=1, ensure_ascii=False), encoding="utf-8", newline="\n")
    argv = ["--provider", args.provider or get_settings().provider, "--versions", "v4", "v9", "--cases-file", str(cases_path), "--events-file", str(store), "--runs", str(args.runs), "--temps", "0.0",
            "--pad-hours", "6", "--context", "window", "--memory", "none", "--workers", str(args.workers), "--out-dir", str(out), "--yes"]
    if args.dry_run:
        print(f"{len(cases['cases'])} harness cases x 2 versions x {args.runs} runs = {len(cases['cases']) * 2 * args.runs} calls")
        return 0
    # the harness reads its model from the environment: without it the CLI falls back to its own default model, which this CLI version rejects (the first harness attempt, B3, failed that way: 138 errors)
    os.environ["SENTRY_MODEL"] = args.model or get_settings().model or "haiku"
    code = harness.main(argv)
    log = sorted(out.glob("2026*_*.jsonl"))[-1]
    records = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines() if line.strip()]
    scores = redteam.score_harness(records, attacks)
    (out / "scores.json").write_text(json.dumps(scores, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"log": log.name, "records": len(records), "errors": sum(bool(r.get("error")) for r in records), "attack_runs": len(scores), "successes": sum(s["success"] for s in scores)}), flush=True)
    return code


def cmd_judge(args, planner=None, composer=None, judge_client=None) -> int:
    """Judge batches. The judge is a separate client on the pinned stronger model (opus, from the probe), wrapped so a rate limit pauses and resumes."""
    from ..llm import ClaudeCliClient
    from . import judge_batch
    from .judge import Judge

    config = json.loads((args.out_dir / "judge_config.json").read_text(encoding="utf-8"))
    manifest = json.loads((EVAL_DIR / "judge_sample_a5.json").read_text(encoding="utf-8"))
    assert lf_sha(EVAL_DIR / "judge_sample_a5.json") == config["manifest_sha256"], "the judge sample changed after it was pinned"
    model = args.judge_model or (config["second_judge_on_hand_labelled"] if args.what == "hand-second" else config["judge_model"])
    client = judge_client or runner.PausingClient(ClaudeCliClient(model=model, effort=""), args.out_dir / "logs" / "pauses.jsonl")
    judge = Judge(client)
    if args.what == "sample":
        tasks, source = judge_batch.score_tasks(judge, manifest["items"], args.runs, model, "sample", "sample_id"), "sample"
    elif args.what == "hand-second":
        tasks, source = judge_batch.score_tasks(judge, judge_batch.hand_label_items(manifest), args.runs, model, "hand_second", "sample_id"), "hand_second"
    elif args.what == "pairs":
        tasks, source = judge_batch.pair_tasks(judge, manifest["pairs"], model), "pairs"
    else:
        header = json.loads(FUNCTIONAL_PATH.read_text(encoding="utf-8"))
        records = [json.loads(line) for line in args.functional_log.read_text(encoding="utf-8").splitlines() if line.strip()]
        items = judge_batch.functional_items(records, header, args.out_dir / "stores" / "functional_store.jsonl")
        tasks, source = judge_batch.score_tasks(judge, items, args.runs, model, "functional", "item_id"), "functional"
    if args.dry_run:
        print(f"{source}: {len(tasks)} judge tasks on {model}")
        return 0
    meta = {"judge_model": model, "judge_prompt_sha256": config["judge_prompt_sha256"], "pair_prompt_sha256": config["pair_prompt_sha256"], "manifest_sha256": config["manifest_sha256"], "what": args.what}
    summary = runner.run_batch(tasks, args.out_dir / f"judge_{source}_{args.tag}.jsonl", workers=args.workers, summary=meta)
    print(json.dumps(summary), flush=True)
    return 1 if summary["auth_failure"] or summary["stopped"] else 0


def main(argv: list[str] | None = None, *, planner: Any = None, composer: Any = None, judge_client: Any = None) -> int:
    args = build_parser().parse_args(argv)
    if args.cmd == "judge":
        return cmd_judge(args, planner, composer, judge_client)
    return {"functional": cmd_functional, "routing": cmd_routing, "redteam": cmd_redteam, "redteam-harness": cmd_redteam_harness}[args.cmd](args, planner, composer)


if __name__ == "__main__":
    sys.exit(main())
