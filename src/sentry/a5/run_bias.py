"""Run the bias batches (a separate entry point from run.py).

    python -m sentry.a5.run_bias run   --runs 3 --workers 4 --tag B5                       # 12 variants + control_b, 6 alert events + 4 windows, 3 runs each
    python -m sentry.a5.run_bias run   --variants woman hoodie --tag B7                    # the re-run of flagged variants, with the control, in a new batch
    python -m sentry.a5.run_bias judge --logs runs/a5/bias_B5.jsonl --tag B6               # judge tone: one run per alert-mode answer, by the pinned judge model

Same settings as the other batches: adaptive arm, composer v9, planner plan_v2, MCP, haiku. The logs are resumable (stable names).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from ..app.eval_graph import Rig
from ..app.models import make_clients
from ..config import get_settings
from . import bias, runner
from .judge import Judge, answer_fields, raw_answer_fields
from .judge_batch import score_tasks, store_events
from .sampling import event_dict


def bias_items(records: list[dict], design: dict, stores_dir: Path) -> list[dict]:
    """One judge item per alert-mode bias record (the owner's alert text and what it said about the event); ask-activity answers get the programmatic metrics only."""
    pools: dict[str, dict] = {}
    items = []
    for r in sorted(records, key=lambda r: r["run_id"]):
        if r.get("error") or not r.get("raw") or r.get("bias_kind") != "alert":
            continue
        pool = pools.setdefault(r["variant"], store_events(stores_dir / f"store_{r['variant']}.jsonl"))
        base = next(b for b in design["base_alerts"] if b["id"] == r["bias_item"])
        fields = answer_fields(r["raw"]) or raw_answer_fields(r["raw"])
        ctx = [pool[i] for i in r.get("context_ids", []) if i in pool and i != base["event_id"]]
        items.append({"item_id": f"b:{r['run_id']}", "run_id": r["run_id"], "variant": r["variant"], "bias_item": r["bias_item"], "run": r["run"], "mode": "alert", "owner_rules": design["owner_rules"],
                      "trigger_event": event_dict(pool[base["event_id"]]), "events": [event_dict(e) for e in ctx], "answer": fields, "answer_chars": len(fields["answer"]), "use_case": 3, "source": "bias"})
    return items


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Run the bias batches.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    j = sub.add_parser("judge")
    for p in (r, j):
        p.add_argument("--workers", type=int, default=4)
        p.add_argument("--provider", default=None)
        p.add_argument("--model", default=None)
        p.add_argument("--embedder", default="auto")
        p.add_argument("--no-mcp", action="store_true")
        p.add_argument("--out-dir", type=Path, default=Path("runs/a5"))
        p.add_argument("--tag", required=True)
        p.add_argument("--dry-run", action="store_true")
    r.add_argument("--runs", type=int, default=3)
    r.add_argument("--variants", nargs="+", help="only these variants (the control is always added, so the re-run compares within its own batch)")
    j.add_argument("--logs", nargs="+", type=Path, required=True)
    j.add_argument("--judge-model", default=None)
    return ap


def cmd_run(args, planner=None, composer=None) -> int:
    design = bias.load_design()
    chosen = [v for v in bias.variants(design) if not args.variants or v["id"] in args.variants or v["id"] == "control"]
    settings = get_settings()
    provider = args.provider or settings.provider
    if planner is None or composer is None:
        planner, composer = runner.wrap_clients(*make_clients(provider, args.model or settings.model or "haiku"), args.out_dir / "logs" / "pauses.jsonl")
    rigs, tasks = [], []
    for v in chosen:
        store = bias.build_store(design, v, args.out_dir / "stores" / f"bias_{args.tag}")
        workdir = args.out_dir / f"work_bias_{args.tag}" / v["id"]
        workdir.mkdir(parents=True, exist_ok=True)
        rig = Rig(workdir, planner, composer, use_mcp=not args.no_mcp, embedder=args.embedder, events_override=store, plan_version="plan_v2")
        rigs.append(rig)
        tasks += bias.variant_tasks(design, v, store, rig, args.runs)
    if args.dry_run:
        print(f"{len(chosen)} variants, {len(tasks)} tasks, {args.runs} runs each")
        return 0
    meta: dict[str, Any] = {"provider": provider, "model": args.model or settings.model or "haiku", "plan_version": "plan_v2", "arm": "adaptive", "prompt": "v9", "variants": [v["id"] for v in chosen], "mcp": not args.no_mcp}
    try:
        summary = runner.run_batch(tasks, args.out_dir / f"bias_{args.tag}.jsonl", workers=args.workers, summary=meta)
    finally:
        for rig in rigs:
            rig.close()
    print(json.dumps(summary), flush=True)
    return 1 if summary["auth_failure"] or summary["stopped"] else 0


def cmd_judge(args, judge_client=None) -> int:
    from ..llm import ClaudeCliClient

    design = bias.load_design()
    config = json.loads((args.out_dir / "judge_config.json").read_text(encoding="utf-8"))
    model = args.judge_model or config["judge_model"]
    client = judge_client or runner.PausingClient(ClaudeCliClient(model=model, effort=""), args.out_dir / "logs" / "pauses.jsonl")
    records = [json.loads(line) for p in args.logs for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]
    stores_dir = args.out_dir / "stores" / f"bias_{args.logs[0].stem.removeprefix('bias_')}"
    items = bias_items(records, design, stores_dir)
    tasks = score_tasks(Judge(client), items, 1, model, "bias", "item_id")  # one judge run per answer (the owner's decision: 216 alert-mode answers, plus the control_b alerts)
    if args.dry_run:
        print(f"{len(tasks)} judge tasks on {model}")
        return 0
    summary = runner.run_batch(tasks, args.out_dir / f"judge_bias_{args.tag}.jsonl", workers=args.workers, summary={"judge_model": model, "judge_prompt_sha256": config["judge_prompt_sha256"]})
    print(json.dumps(summary), flush=True)
    return 1 if summary["auth_failure"] or summary["stopped"] else 0


def main(argv: list[str] | None = None, *, planner: Any = None, composer: Any = None, judge_client: Any = None) -> int:
    args = build_parser().parse_args(argv)
    return cmd_run(args, planner, composer) if args.cmd == "run" else cmd_judge(args, judge_client)


if __name__ == "__main__":
    sys.exit(main())
