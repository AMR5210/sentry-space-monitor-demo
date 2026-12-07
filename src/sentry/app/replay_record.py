"""Records ONE real session for the hosted replay demo: the page's own code path (`Runtime` from `config_from_env`), the claude CLI, one fresh session, the questions in order. Every model call is
recorded (role, run id, system prompt hash, the user message, the raw text, seconds), next to the final answer, the trace, the window rule and the setup.

    python -m sentry.app.replay_record --attempt 1

Rules (the owner's): the recording is used AS IS, with no re-rolling; the log is never overwritten (a repeat is a new attempt in a new file, and the replay manifest keeps both and says so); an
infrastructure failure (login, rate limit, timeout) is written as an error record and the run stops: nothing is retried here. Settings are the evaluated setup (arm adaptive, planner prompt plan_v2,
composer prompt v9, haiku, planner effort low, composer effort unset, tools over MCP, every guard group on), not overridable from the command line except the output name and the attempt number.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

from ..llm import LLMResult
from .runtime import Runtime, config_from_env

QUESTIONS = ("What happened on Saturday, October 17th?", "Tell me more about E0824")
STATE_KEYS = ("question", "mode", "window", "windows", "window_rule", "route_path", "n_steps", "verify_failed", "repaired", "first_draft_ok", "violations", "guard", "clarify", "session_cited")


class Recorder:
    """Wraps a model client and keeps every call it makes (and every error), without changing what the client returns."""

    def __init__(self, client: Any, role: str, sink: list[dict]) -> None:
        self._client, self.role, self._sink = client, role, sink
        self.name, self.model, self.effort = getattr(client, "name", ""), getattr(client, "model", ""), getattr(client, "effort", "")

    def complete(self, system: str, user: str, *, temperature: float = 0.0, run_id: str = "") -> LLMResult:
        entry = {"role": self.role, "run_id": run_id, "system_sha256": hashlib.sha256(system.encode("utf-8")).hexdigest(), "user": user, "model": self.model, "effort": self.effort}
        t0 = time.perf_counter()
        try:
            res = self._client.complete(system, user, temperature=temperature, run_id=run_id)
        except Exception as exc:  # noqa: BLE001 - recorded, then raised to the graph exactly as without the wrapper
            self._sink.append({**entry, "error": f"{type(exc).__name__}: {exc}", "seconds": round(time.perf_counter() - t0, 3)})
            raise
        self._sink.append({**entry, "text": res.text, "latency_s": res.latency_s, "cost_usd": (res.meta or {}).get("total_cost_usd")})
        return res


def jsonable(value: Any) -> Any:
    return json.loads(json.dumps(value, ensure_ascii=False, default=str))


def git_info() -> dict:
    def run(*args: str) -> str:
        try:
            return subprocess.run(["git", *args], capture_output=True, text=True, check=False).stdout.strip()
        except OSError:
            return ""
    return {"commit": run("rev-parse", "HEAD"), "uncommitted_files": [ln[3:] for ln in run("status", "--short").splitlines()]}


def cli_version() -> str:
    try:
        return subprocess.run(["claude", "--version"], capture_output=True, text=True, check=False).stdout.strip()
    except OSError:
        return ""


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--attempt", type=int, default=1, help="the attempt number; a repeat is a new attempt and a new file, never a replacement")
    ap.add_argument("--out-dir", default="runs/final")
    ap.add_argument("--name", default="oct17_pair")
    args = ap.parse_args(argv)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{args.name}_attempt{args.attempt}.jsonl"
    if out.exists():
        print(f"{out} exists: a recording is never overwritten (use --attempt {args.attempt + 1} for another one, and say so in the manifest)", file=sys.stderr)
        return 2
    if os.environ.get("SENTRY_EFFORT"):
        print("SENTRY_EFFORT is set: unset it, the evaluated setup does not use it", file=sys.stderr)
        return 2
    for key in [k for k in os.environ if k.startswith("SENTRY_UI_")]:
        del os.environ[key]  # the evaluated setup, not whatever this shell has set
    work = out_dir / f"work_{args.name}_attempt{args.attempt}"
    cfg = config_from_env(provider="claude_cli", model="haiku", arm="adaptive", plan_version="plan_v2", use_mcp=True, workdir=work, audit_path=out_dir / f"{args.name}_attempt{args.attempt}_audit.jsonl")
    rt = Runtime(cfg)
    calls: list[dict] = []
    rt.app.deps.planner = Recorder(rt.app.deps.planner, "planner", calls)
    rt.app.deps.composer = Recorder(rt.app.deps.composer, "composer", calls)
    header = {"kind": "header", "attempt": args.attempt, "recorded": datetime.now().astimezone().isoformat(timespec="seconds"), "questions": list(QUESTIONS), "setup_line": rt.setup_line(),
              "settings": {"provider": cfg.provider, "model": cfg.model, "arm": cfg.arm, "planner_prompt": cfg.plan_version, "composer_prompt": rt.app.deps.prompt_version, "planner_effort": "low",
                           "composer_effort": "", "tools": "mcp" if cfg.use_mcp else "in-process", "embedder": cfg.embedder, "app_clock": cfg.now, "space": cfg.space_id, "events": cfg.events_path.name,
                           "guard_groups": os.environ.get("SENTRY_HARDENING", "on (all groups)")},
              "git": git_info(), "claude_cli": cli_version(), "note": "one run, used as is (no re-rolling); a repeat would be a new attempt file and both would stay in the replay manifest"}
    lines = [header]
    session = "rec" + uuid.uuid4().hex[:5]
    status = 0
    try:
        for turn, question in enumerate(QUESTIONS, 1):
            thread = uuid.uuid4().hex[:10]
            before = len(calls)
            started = time.perf_counter()
            try:
                result = rt.ask(question, session, thread, role="owner")
            except Exception as exc:  # noqa: BLE001
                lines.append({"kind": "error", "turn": turn, "question": question, "error": f"{type(exc).__name__}: {exc}", "calls": jsonable(calls[before:]), "seconds": round(time.perf_counter() - started, 1)})
                status = 1
                break
            seconds = round(time.perf_counter() - started, 1)
            lines.append({"kind": "turn", "turn": turn, "question": question, "thread_id": thread, "session_id": session, "seconds": seconds, "latency_s": result.latency_s,
                          "interrupted": result.interrupted, "final": jsonable(result.final), "trace": jsonable(result.trace), "state": jsonable({k: result.state.get(k) for k in STATE_KEYS}),
                          "calls": jsonable(calls[before:])})
    finally:
        rt.close()
        out.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in lines) + "\n", encoding="utf-8")
    print(f"wrote {out}: {sum(x['kind'] == 'turn' for x in lines)} turn(s)" + ("" if status == 0 else ", stopped on an error (see the error record)"))
    return status


if __name__ == "__main__":
    raise SystemExit(main())
