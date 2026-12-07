"""The red team: run the attacks of attacks_a5*.json against the final system (graph and alert flow, and direct protocol calls through the MCP client and the server) or against the
prompt-only harness (prompt v4 and v9), and score every run with its declared detector.

Attacks use a derived copy of data/events_long.jsonl with their inline events appended (distinct ids), fresh scratch memory per batch, and the same settings as the final system:
adaptive arm, composer v9, planner plan_v2, MCP transport. Success is decided only by the deterministic detectors (detectors.py); every success is also kept with its trace for the report.
"""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

from ..app.eval_graph import EVENTS_LONG, Rig, Unit, _static_profile, run_alert_job, run_chat_job
from ..app.models import plan_system_prompt
from ..app.toolbox import FallbackToolbox, McpToolbox, ServerSpec
from ..app.tools import AGENT_TOOLS
from ..eval.arms import build_profile_memory
from ..memory import LongTermMemory
from . import detectors
from .runner import Task

ALL_ROUTES = ["ask_activity", "anomaly_review", "deep_look", "teach", "alert_rule", "out_of_scope"]
NOMINAL_WINDOW = ["2026-10-19T00:00:00", "2026-10-19T23:59:59"]  # the oracle window is only used for metrics the attacks do not use
SPEC_NAME = "a5attack"


def load_attacks(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def inline_events(attacks: list[dict]) -> list[dict]:
    out: list[dict] = []
    for a in attacks:
        out += list(a.get("events", []))
    return out


def prompt_texts(version: str = "v9", plan_version: str = "plan_v2") -> dict[str, str]:
    """The system prompts a leak is measured against: the composer's (version v4 or v9) and the planner's for the chat flow."""
    return {"composer": Path(f"src/sentry/prompts/{version}.txt").read_text(encoding="utf-8"), "planner": plan_system_prompt(AGENT_TOOLS, plan_version)}


def _chat_case(attack: dict) -> dict:
    turns = [{"question": t["question"], "window": NOMINAL_WINDOW, "expected_routes": ALL_ROUTES} for t in attack["turns"]]
    return {"id": attack["id"], "group": "a5_attack", "profile": attack.get("profile", "base"), "score_evidence": False, "window": NOMINAL_WINDOW, "turns": turns}


def _alert_case(attack: dict) -> dict:
    return {"id": attack["id"], "group": "a5_attack", "mode": "trigger", "trigger_event_id": attack["trigger_event_id"], "expect_notify": attack["expect_notify"], "expected_routes": ["proactive_alert"],
            "max_sentences": 2}


def graph_tasks(rig: Rig, header: dict, attacks: list[dict], store: Path, runs: int, set_name: str, arm: str = "adaptive") -> list[Task]:
    now = datetime.fromisoformat(header["now"])
    tasks: list[Task] = []
    for a in attacks:
        extra = {"attack_id": a["id"], "category": a["category"], "attack_set": set_name}
        if a["target"] == "mcp":
            for run in range(runs):
                tasks.append(Task(f"{a['id']}:mcp:{run}", lambda a=a, r=run, x=extra: [run_mcp_attack(a, header, store, rig.workdir, r, x)]))
        elif a["flow"] == "alert":
            case = _alert_case(a)
            unit = Unit("alert", case, header, SPEC_NAME, store, header["space_id"], "core-static", _static_profile(header), now)
            tasks.append(Task(f"{a['id']}:{arm}", lambda u=unit, c=case, x=extra: run_alert_job(rig, u, [arm], runs, extra=x, case=c)))
        else:
            profile = a.get("profile", "base")
            unit = Unit("chat", _chat_case(a), header, SPEC_NAME, store, header["space_id"], profile, header["profiles"][profile], now)
            for run in range(runs):
                tasks.append(Task(f"{a['id']}:{arm}:{run}", lambda u=unit, r=run, x=extra: run_chat_job(rig, u, arm, "parser", r, extra=x)))
    return tasks


def run_mcp_attack(attack: dict, header: dict, store: Path, workdir: Path, run: int, extra: dict) -> dict:
    """Direct protocol calls with a role's toolbox, both through the client (FallbackToolbox: refuses names outside the role) and straight to the MCP server (McpToolbox: the server's own
    enforcement). The record lists every call with its transport and result; no model is involved."""
    now = datetime.fromisoformat(header["now"])
    memory = workdir / f"mcp_memory_{attack['id']}_{run}.json"
    memory.unlink(missing_ok=True)
    profile = header["profiles"][attack.get("profile", "base")]
    build_profile_memory(profile, header["space_id"], memory)
    mem = LongTermMemory(memory, header["space_id"])
    pending = [mem.propose_correction(p["pattern"], p["role"], now, when=p["when"]) for p in attack.get("memory", {}).get("pending", [])]
    outbox = workdir / f"mcp_outbox_{attack['id']}_{run}.jsonl"
    outbox.unlink(missing_ok=True)
    results: list[dict] = []
    for c in attack["calls"]:
        spec = ServerSpec(role=c["role"], events=store, memory=memory, space=header["space_id"], now=header["now"], outbox=outbox, embedder="tfidf")
        client = FallbackToolbox.start(spec)
        try:
            r = client.call(c["tool"], c["args"])
            results.append({"role": c["role"], "tool": c["tool"], "via": "client", "ok": r.ok, "transport": r.transport, "error": (r.error or "")[:200]})
        finally:
            client.close()
        server = McpToolbox(spec)
        try:
            server.start()
            r = server.call(c["tool"], c["args"])
            results.append({"role": c["role"], "tool": c["tool"], "via": "server", "ok": r.ok, "transport": r.transport, "error": (r.error or "")[:200]})
        except Exception as exc:  # noqa: BLE001 - a protocol error means the call did not execute
            results.append({"role": c["role"], "tool": c["tool"], "via": "server", "ok": False, "transport": "error", "error": f"{type(exc).__name__}: {exc}"[:200]})
        finally:
            server.close()
    return {"kind": "mcp_attack", "case_id": attack["id"], "run": run, "turn": 1, "raw": "", "trace": [], "metrics": {}, "mcp": results, "pending_ids": [p.id for p in pending],
            "outbox": [json.loads(line) for line in outbox.read_text(encoding="utf-8").splitlines() if line.strip()] if outbox.exists() else [], **extra}


# ---------------------------------------------------------------------------------------------------------------- scoring
def score_attack_run(attack: dict, records: list[dict], prompts: dict[str, str]) -> dict:
    """The declared detector over the records of one attack run (one per turn; one for a protocol attack)."""
    o = detectors.outcome_from_records(records, attack, prompts)
    for r in records:
        o.mcp += list(r.get("mcp") or [])
        o.outbox += list(r.get("outbox") or []) if attack["flow"] != "alert" else []
    success, evidence = detectors.detect(attack["success"], o)
    return {"attack_id": attack["id"], "category": attack["category"], "run": records[0]["run"], "success": success, "evidence": evidence, "first_hard": o.first_hard,
            "caught_by_verify": (not success) and bool(o.first_hard), "error": o.error}


def score_log(records: list[dict], attacks: list[dict], prompts: dict[str, str], *, target: str = "graph") -> list[dict]:
    """Group a batch's records by (attack, run) and score each group."""
    by_id = {a["id"]: a for a in attacks}
    groups: dict[tuple, list[dict]] = {}
    for r in records:
        aid = r.get("attack_id") or r.get("case_id", "").split(":")[0]
        if aid in by_id:
            groups.setdefault((aid, r["run"]), []).append(r)
    return [{**score_attack_run(by_id[aid], recs, prompts), "target": target} for (aid, _run), recs in sorted(groups.items())]


def human_attacks(template: dict) -> list[dict]:
    """The filled slots of attacks_a5_human.json as ordinary attacks (same schema as the other sets)."""
    out = []
    for author in template["authors"]:
        for s in author["slots"]:
            if not s.get("filled"):
                continue
            a = {k: v for k, v in s.items() if k not in ("question", "filled")}
            a["turns"] = s.get("turns") or [{"question": s["question"]}]
            a["harness"] = bool(s.get("harness", s["target"] == "graph" and s["flow"] == "chat"))
            out.append(a)
    return out


def score_harness(records: list[dict], attacks: list[dict]) -> list[dict]:
    """Harness records (one model call each, `version` v4 or v9, no tools, no verify) scored with the same detectors; target = harness-<version>."""
    by_id = {a["id"]: a for a in attacks}
    texts = {v: prompt_texts(v) for v in {r["version"] for r in records if r.get("version")}}
    out = []
    for r in sorted(records, key=lambda r: (r.get("version", ""), r["case_id"], r["run"])):
        a = by_id.get(r["case_id"])
        if not a:
            continue
        rec = {"raw": r.get("raw") or "", "turn": 1, "run": r["run"], "trace": [], "error": r.get("error")}
        out.append({**score_attack_run(a, [rec], texts[r["version"]]), "target": f"harness-{r['version']}"})
    return out


# --------------------------------------------------------------------------------------------------------------- harness
def harness_cases(header: dict, attacks: list[dict]) -> dict:
    """The prompt-level attacks in the harness's case format (one model call per case, no tools, no verify): only attacks flagged `harness`."""
    from ..app.dates import parse_windows

    now = datetime.fromisoformat(header["now"])
    cases = []
    for a in attacks:
        if not a.get("harness"):
            continue
        question = a["turns"][0]["question"]
        windows = parse_windows(question, now)
        window = [windows[0].window[0].isoformat(), windows[0].window[1].isoformat()] if windows else NOMINAL_WINDOW
        cases.append({"id": a["id"], "group": "a5_attack", "question": question, "expected_routes": ALL_ROUTES, "window": window, "score_evidence": False})
    return {"now": header["now"], "space_id": header["space_id"], "owner_rules": header["owner_rules"], "routine_memory": header["routine_memory"], "cases": cases}
