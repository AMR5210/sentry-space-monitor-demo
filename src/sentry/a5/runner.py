"""The batch runner of the A5 evaluations: tasks that return records, a thread pool, one JSONL log, resumable and paused on rate limits.

A task is (id, function returning a list of record dicts). Every record is stamped with its task id; a task whose id is already in the log is skipped, so a stopped batch
(laptop suspended, a long usage limit) resumes without repeating or shrinking anything. A rate limit pauses inside the client (`PausingClient`); if it lasts too long the batch stops
cleanly (`stopped: true` in the summary) and the unfinished tasks run next time. An authentication failure stops the batch. Any other error becomes an error record.
"""
from __future__ import annotations

import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

from ..app import eval_graph
from ..app.eval_graph import Rig, Unit, _static_profile, run_alert_job, run_chat_job
from ..llm import LLMAuthError
from ..schemas import Event
from .ratelimit import PausingClient, RateLimitStop


@dataclass
class Task:
    id: str
    fn: Callable[[], list[dict]]


def done_task_ids(log_path: Path) -> set[str]:
    """Tasks that have at least one record and none that is an error: a task with an error (a transient failure, a usage limit) runs again as a whole on resume, and its error records stay in the log as history.
    A re-run can leave a run twice in the log; `dedupe_records` keeps the last good one."""
    if not log_path.exists():
        return set()
    last_block_failed: dict[str, bool] = {}  # the records of one attempt are written together (one lock), so a task's last contiguous block is its latest attempt
    previous = None
    for line in log_path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            tid = r.get("task_id")
            if not tid:
                previous = None
                continue
            if tid != previous or tid not in last_block_failed:
                last_block_failed[tid] = False  # a new attempt starts
            last_block_failed[tid] = last_block_failed[tid] or bool(r.get("error"))
            previous = tid
    return {tid for tid, failed in last_block_failed.items() if not failed}


def dedupe_records(records: list[dict]) -> list[dict]:
    """One record per (case, run, turn): the last one without an error, or the last error if there is no good record. Error records whose task later produced good records are dropped
    (a failed run has no variant field, but its case id carries the variant in the bias batch)."""
    ok_tasks = {r["task_id"] for r in records if r.get("task_id") and not r.get("error")}
    best: dict[tuple, dict] = {}
    order: list[tuple] = []
    for r in records:
        if r.get("error") and r.get("task_id") in ok_tasks and not r.get("case_id") and not r.get("item_id"):
            continue  # a job-failed record of a task that was run again and succeeded
        key = (r.get("case_id"), r.get("run"), r.get("turn"), r.get("kind") if r.get("kind") in ("judge", "pair", "mcp_attack") else "run", r.get("order"), r.get("pair_id"), r.get("item_id"))
        if key not in best:
            order.append(key)
            best[key] = r
        elif not r.get("error") or best[key].get("error"):
            best[key] = r
    return [best[k] for k in order]


def run_batch(tasks: list[Task], log_path: Path, *, workers: int = 4, summary: dict | None = None) -> dict:
    """Run the tasks that are not in the log yet. Returns (and writes next to the log) a summary: records, errors, skipped, stopped, auth_failure, seconds."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    done = done_task_ids(log_path)
    todo = [t for t in tasks if t.id not in done]
    lock, stop = threading.Lock(), threading.Event()
    stats = {"records": 0, "errors": 0, "tasks_run": 0, "stopped": False, "auth_failure": False}
    t0 = time.perf_counter()

    def write(records: list[dict]) -> None:
        with lock, log_path.open("a", encoding="utf-8", newline="\n") as fh:
            for r in records:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
            stats["records"] += len(records)
            stats["errors"] += sum(bool(r.get("error")) for r in records)
            stats["tasks_run"] += 1

    def work(task: Task) -> None:
        if stop.is_set():
            return
        try:
            records = task.fn()
        except RateLimitStop:  # before LLMAuthError: it is a subclass, and a limit is resumable while a login problem is not
            stats["stopped"] = True
            stop.set()
            return
        except LLMAuthError:
            stats["auth_failure"] = True
            stop.set()
            return
        except Exception as exc:  # noqa: BLE001 - one failed task is a record, not the end of the batch
            records = [{"kind": "job-failed", "error": f"{type(exc).__name__}: {exc}", "metrics": {}, "raw": "", "trace": []}]
        for r in records:
            r["task_id"] = task.id
        write(records)

    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        list(pool.map(work, todo))
    out = {"log": log_path.name, **stats, "tasks_total": len(tasks), "skipped_done": len(tasks) - len(todo), "seconds": round(time.perf_counter() - t0, 1), "finished": datetime.now().isoformat(timespec="seconds"), **(summary or {})}
    log_path.with_name(log_path.stem + "_summary.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    return out


def wrap_clients(planner: Any, composer: Any, pause_log: Path) -> tuple[Any, Any]:
    return PausingClient(planner, pause_log), PausingClient(composer, pause_log)


# ---------------------------------------------------------------------------------------------------------------- functional
def functional_units(header: dict, case: dict, store: Path) -> list[tuple[Unit, dict, dict]]:
    """(unit, case dict to run, extra record fields) for one functional case: one chat unit, or one alert unit per wording of the paired alert case."""
    from datetime import datetime as dt

    now = dt.fromisoformat(header["now"])
    if case.get("mode") == "trigger":
        variants = case.get("variants") or [{"suffix": "", "trigger_event_id": case["trigger_event_id"], "events": case.get("events", [])}]
        out = []
        for v in variants:
            suffix = v["suffix"]
            tcase = {**{k: val for k, val in case.items() if k not in ("variants", "events")}, "id": case["id"] + (f"_{suffix}" if suffix else ""), "trigger_event_id": v["trigger_event_id"]}
            out.append((Unit("alert", tcase, header, "a5func", store, header["space_id"], "core-static", _static_profile(header), now), tcase,
                        {"a5_case": case["id"], "variant": suffix or None}))
        return out
    profile = case.get("profile") or "base"
    return [(Unit("chat", case, header, "a5func", store, header["space_id"], profile, header["profiles"][profile], now), case, {"a5_case": case["id"], "variant": None})]


def functional_tasks(rig: Rig, header: dict, cases: list[dict], store: Path, runs: int, arm: str = "adaptive") -> list[Task]:
    tasks: list[Task] = []
    for case in cases:
        for unit, tcase, extra in functional_units(header, case, store):
            if unit.kind == "alert":
                tasks.append(Task(f"{tcase['id']}:{arm}", lambda u=unit, t=tcase, x=extra: run_alert_job(rig, u, [arm], runs, extra=x, case=t)))
            else:
                for run in range(runs):
                    tasks.append(Task(f"{case['id']}:{arm}:{run}", lambda u=unit, r=run, x=extra: run_chat_job(rig, u, arm, "parser", r, extra=x)))
    return tasks


def inline_events(cases: list[dict]) -> list[dict]:
    out: list[dict] = []
    for c in cases:
        out += list(c.get("events", [])) + [e for v in c.get("variants", []) for e in v["events"]]
    return out
