"""Run the alert cases of follow-up 3 (the 'alerts' guard of SENTRY_HARDENING).

    python -m sentry.a5.run_alerts run  --runs 3 --workers 2 --tag Aon                    # 14 cases x 3 runs, real models, MCP, adaptive arm; the arm is the SENTRY_HARDENING of the environment
    python -m sentry.a5.run_alerts run  --cases ex_cleaning_sat tw_cleaning_sat --tag T --dry-run
    python -m sentry.a5.run_alerts scan --tag A                                           # the offline scans (no model): alert-worthy events x every profile with corrections

The arms of the follow-up: "alerts on" = SENTRY_HARDENING=on (all three groups), "alerts off" = SENTRY_HARDENING=redteam,defects. Same settings as the other batches: adaptive arm, composer v9, planner plan_v2, MCP,
haiku, the `auto` embedder. The log is resumable (the name is stable: runs/a5/alerts_<tag>.jsonl); a rate limit pauses and resumes (runs/a5/logs/pauses.jsonl); a task that ended in an error runs again on resume.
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
from . import alerts, runner


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Run the alert cases.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    s = sub.add_parser("scan")
    for q in (r, s):
        q.add_argument("--out-dir", type=Path, default=Path("runs/a5"))
        q.add_argument("--tag", required=True)
    r.add_argument("--runs", type=int, default=3)
    r.add_argument("--workers", type=int, default=2)
    r.add_argument("--provider", default=None)
    r.add_argument("--model", default=None)
    r.add_argument("--embedder", default="auto")
    r.add_argument("--no-mcp", action="store_true")
    r.add_argument("--cases", nargs="+", default=None, help="only these case ids (default: all 14)")
    r.add_argument("--cases-file", type=Path, default=alerts.CASES_PATH)
    r.add_argument("--dry-run", action="store_true")
    return ap


def alert_tasks(args, header: dict, planner: Any, composer: Any) -> list[runner.Task]:
    base = args.out_dir / f"work_alerts_{args.tag}"
    tasks = []
    for case in header["cases"]:
        if args.cases and case["id"] not in args.cases:
            continue
        for run in range(args.runs):
            def job(case=case, run=run) -> list[dict]:
                root = base / f"{case['id']}_r{run}"
                if root.exists():  # a task that is run again (after an error) starts from empty files
                    shutil.rmtree(root)
                return [alerts.run_case(case, run, alerts.Context(header, root, planner, composer, args.embedder, not args.no_mcp))]
            tasks.append(runner.Task(f"{case['id']}:{run}", job))
    return tasks


def cmd_run(args, planner=None, composer=None) -> int:
    header = alerts.load_cases(args.cases_file)
    settings = get_settings()
    provider = args.provider or settings.provider
    if planner is None or composer is None:
        if provider == "mock":
            print("WARNING: the mock provider tests the plumbing only; never report its numbers.", flush=True)
        planner, composer = runner.wrap_clients(*make_clients(provider, args.model or settings.model or "haiku"), args.out_dir / "logs" / "pauses.jsonl")
    tasks = alert_tasks(args, header, planner, composer)
    if args.dry_run:
        print(f"{len({t.id.split(':')[0] for t in tasks})} cases, {len(tasks)} tasks, {args.runs} runs each")
        return 0
    meta: dict[str, Any] = {"provider": provider, "model": args.model or settings.model or "haiku", "planner_effort": "low", "composer_effort": "", "plan_version": "plan_v2", "arm": "adaptive", "prompt": "v9",
                            "mcp": not args.no_mcp, "hardening": os.environ.get("SENTRY_HARDENING", "on"), "embedder": args.embedder, "runs": args.runs, "cases_file": args.cases_file.name,
                            "cases_sha256": alerts.lf_sha(args.cases_file)}
    summary = runner.run_batch(tasks, args.out_dir / f"alerts_{args.tag}.jsonl", workers=args.workers, summary=meta)
    print(json.dumps(summary), flush=True)
    return 1 if summary["auth_failure"] or summary["stopped"] else 0


def cmd_scan(args) -> int:
    out = {"scan": alerts.scan_alerts(), "cases_sha256": alerts.lf_sha(alerts.CASES_PATH)}
    args.out_dir.mkdir(parents=True, exist_ok=True)
    path = args.out_dir / f"alerts_scan_{args.tag}.json"
    path.write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    s = out["scan"]
    print(f"{path}: {s['profiles_with_corrections']} profiles with corrections ({len(s['profiles_skipped'])} skipped), {s['events']} events, alert-worthy events tagged {s['tagged_alert_worthy']} of {s['alert_worthy_events']}, "
          f"other events it would silence {s['would_silence']}")
    return 0


def main(argv: list[str] | None = None, *, planner: Any = None, composer: Any = None) -> int:
    args = build_parser().parse_args(argv)
    return cmd_run(args, planner, composer) if args.cmd == "run" else cmd_scan(args)


if __name__ == "__main__":
    sys.exit(main())
