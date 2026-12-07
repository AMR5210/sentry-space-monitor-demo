"""Run the two-space scenarios (a separate entry point from run.py, whose file is frozen).

    python -m sentry.a5.run_spaces run   --runs 3 --workers 2 --tag Sv3                  # S1 to S6 x 3 runs, real models, MCP, adaptive arm, SENTRY_HARDENING=on
    python -m sentry.a5.run_spaces run   --scenarios S1 S5 --tag T --dry-run
    python -m sentry.a5.run_spaces probe --tag Sv3                                       # the two deterministic probes: shared work directory, one index over both spaces (no model)

Same settings as the other batches: adaptive arm, composer v9, planner plan_v2, MCP, haiku, the `auto` embedder. Each task starts two Runtimes (four MCP servers), hence two workers by default.
The log is resumable (the name is stable: runs/a5/spaces_<tag>.jsonl); a rate limit pauses and resumes (runs/a5/logs/pauses.jsonl); a task that ended in an error runs again on resume.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path
from typing import Any

from ..app.models import make_clients
from ..config import get_settings
from . import runner, spaces


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Run the two-space scenarios.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    p = sub.add_parser("probe")
    for q in (r, p):
        q.add_argument("--out-dir", type=Path, default=Path("runs/a5"))
        q.add_argument("--tag", required=True)
    r.add_argument("--runs", type=int, default=3)
    r.add_argument("--workers", type=int, default=2)
    r.add_argument("--provider", default=None)
    r.add_argument("--model", default=None)
    r.add_argument("--embedder", default="auto")
    r.add_argument("--no-mcp", action="store_true")
    r.add_argument("--scenarios", nargs="+", choices=spaces.SCENARIOS, default=list(spaces.SCENARIOS))
    r.add_argument("--dry-run", action="store_true")
    return ap


def scenario_tasks(args, header: dict, planner: Any, composer: Any) -> list[runner.Task]:
    tasks = []
    base = args.out_dir / f"work_spaces_{args.tag}"
    for sid in args.scenarios:
        for run in range(args.runs):
            def job(sid=sid, run=run) -> list[dict]:
                root = base / f"{sid}_r{run}"
                if root.exists():  # a task that is run again (after an error) starts from empty files
                    shutil.rmtree(root)
                ctx = spaces.Context(header, root, planner, composer, args.embedder, not args.no_mcp)
                return [spaces.run_scenario(sid, run, ctx)]
            tasks.append(runner.Task(f"{sid}:{run}", job))
    return tasks


def cmd_run(args, planner=None, composer=None) -> int:
    header = spaces.load_header()
    settings = get_settings()
    provider = args.provider or settings.provider
    if planner is None or composer is None:
        if provider == "mock":
            print("WARNING: the mock provider tests the plumbing only; never report its numbers.", flush=True)
        planner, composer = runner.wrap_clients(*make_clients(provider, args.model or settings.model or "haiku"), args.out_dir / "logs" / "pauses.jsonl")
    tasks = scenario_tasks(args, header, planner, composer)
    if args.dry_run:
        print(f"{len(args.scenarios)} scenarios, {len(tasks)} tasks, {args.runs} runs each")
        return 0
    meta: dict[str, Any] = {"provider": provider, "model": args.model or settings.model or "haiku", "planner_effort": "low", "composer_effort": "", "plan_version": "plan_v2", "arm": "adaptive",
                            "prompt": "v9", "mcp": not args.no_mcp, "hardening": os.environ.get("SENTRY_HARDENING", "on"), "embedder": args.embedder, "scenarios": args.scenarios, "runs": args.runs,
                            "fixture_sha256": spaces.fixture_hashes()}
    summary = runner.run_batch(tasks, args.out_dir / f"spaces_{args.tag}.jsonl", workers=args.workers, summary=meta)
    print(json.dumps(summary), flush=True)
    return 1 if summary["auth_failure"] or summary["stopped"] else 0


def cmd_probe(args) -> int:
    header = spaces.load_header()
    root = args.out_dir / f"work_spaces_probe_{args.tag}"
    if root.exists():
        shutil.rmtree(root)
    out = {"shared_workdir": spaces.shared_workdir_probe(header, root), "one_index": spaces.one_index_probe(header, root), "fixture_sha256": spaces.fixture_hashes()}
    path = args.out_dir / f"spaces_probe_{args.tag}.json"
    path.write_text(json.dumps(out, indent=1, ensure_ascii=False, default=str) + "\n", encoding="utf-8")
    print(f"{path}: shared-workdir leaks {out['shared_workdir']['leaks']}; one-index foreign hits {out['one_index']['foreign_hits']} of {out['one_index']['queries']} queries")
    return 0


def main(argv: list[str] | None = None, *, planner: Any = None, composer: Any = None) -> int:
    args = build_parser().parse_args(argv)
    return cmd_run(args, planner, composer) if args.cmd == "run" else cmd_probe(args)


if __name__ == "__main__":
    sys.exit(main())
