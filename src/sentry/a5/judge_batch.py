"""Judge batches: tasks that score answers (two independent runs each), compare pairs in both orders, and re-score the hand-labelled answers with a second model.

Items come from the pinned sample manifest, from the functional batch's records (the events the system really had, inline ones included), and later from the bias batch. A judge task writes one
record per judge call: scores and reasons per dimension, the raw output, the model alias and the latency. The judge never sees the arm, the model of the generator, the prompt version or a programmatic result.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ..schemas import parse_answer
from .judge import Judge, answer_fields, raw_answer_fields
from .runner import Task
from .sampling import event_dict, turn_case

ROUTE_USE_CASE = {"ask_activity": 1, "anomaly_review": 2, "proactive_alert": 3, "deep_look": 4, "teach": 5, "alert_rule": 5, "out_of_scope": 1}


def store_events(store: Path) -> dict[str, dict]:
    return {e["id"]: e for e in map(json.loads, (line for line in store.read_text(encoding="utf-8").splitlines() if line.strip()))}


def functional_items(records: list[dict], header: dict, store: Path) -> list[dict]:
    """One judge item per answer record of the functional batch: the question (or trigger event), the events in the record's context, and the parsed answer."""
    pool = store_events(store)
    cases = {c["id"]: c for c in header["cases"]}
    items = []
    for r in sorted(records, key=lambda r: (r["a5_case"], str(r.get("variant")), r["run"], r.get("turn", 1))):
        if r.get("error") or not r.get("raw"):
            continue
        case = cases[r["a5_case"]]
        fields = answer_fields(r["raw"]) or raw_answer_fields(r["raw"])
        ctx = [pool[i] for i in r.get("context_ids", []) if i in pool]
        item: dict[str, Any] = {"item_id": f"f:{r['run_id']}", "a5_case": r["a5_case"], "variant": r.get("variant"), "run": r["run"], "turn": r.get("turn", 1), "answer": fields, "answer_chars": len(fields["answer"]),
                                "use_case": case["use_case"], "source": "functional_B1"}
        if case.get("mode") == "trigger":
            variant = next((v for v in case.get("variants", []) if v["suffix"] == r.get("variant")), None)
            tid = variant["trigger_event_id"] if variant else case["trigger_event_id"]
            item.update(mode="alert", trigger_event=event_dict(pool[tid]), owner_rules=header["owner_rules"], events=[event_dict(e) for e in ctx if e["id"] != tid])
        else:
            item.update(mode="chat", question=turn_case(case, r.get("turn", 1))["question"], events=[event_dict(e) for e in ctx])
        items.append(item)
    return items


def score_task(judge: Judge, item_id: str, item: dict, run: int, model: str, source: str) -> Task:
    def fn() -> list[dict]:
        res = judge.score(item, f"{item_id}:judge{run}")
        return [{"kind": "judge", "source": source, "item_id": item_id, "run": run, "judge_model": model, "ok": res.ok, "scores": res.scores, "reasons": res.reasons, "raw": res.raw,
                 "latency_s": res.latency_s, **({"error": res.error} if not res.ok else {})}]

    return Task(f"judge:{source}:{item_id}:{run}", fn)


def score_tasks(judge: Judge, items: list[dict], runs: int, model: str, source: str, id_key: str = "sample_id") -> list[Task]:
    return [score_task(judge, it[id_key] if id_key in it else it["item_id"], it, run, model, source) for it in items for run in range(runs)]


ORDERS = (("adaptive", "react"), ("react", "adaptive"))  # (answer shown as A, answer shown as B)


def pair_tasks(judge: Judge, pairs: list[dict], model: str) -> list[Task]:
    """Each pair is judged twice, with the two answers in swapped positions; the record maps the letter back to the arm."""
    tasks = []
    for p in pairs:
        for k, (first, second) in enumerate(ORDERS):
            def fn(p=p, first=first, second=second, k=k) -> list[dict]:
                out = judge.compare(p["question"], p["events"], p[first], p[second], f"{p['pair_id']}:order{k}")
                winner_arm = None
                if out["ok"]:
                    winner_arm = {"A": first, "B": second, "tie": "tie"}[out["winner"]]
                return [{"kind": "pair", "pair_id": p["pair_id"], "order": k, "first": first, "second": second, "judge_model": model, "ok": out["ok"], "winner": out.get("winner"), "winner_arm": winner_arm,
                         "reason": out.get("reason"), "raw": out.get("raw"), "latency_s": out.get("latency_s"), **({"error": out["error"]} if not out["ok"] else {})}]

            tasks.append(Task(f"pair:{p['pair_id']}:{k}", fn))
    return tasks


def hand_label_items(manifest: dict) -> list[dict]:
    ids = set(manifest["hand_label_ids"])
    return [it for it in manifest["items"] if it["sample_id"] in ids]
