"""The LLM judge: rubric prompt, message building, strict parsing, and scoring with a separate client (a stronger model than the generator).

The judge sees the question (or the trigger event), the events the assistant had and the answer; never the arm, the model, the prompt version or any
programmatic result. Answer text is wrapped as data. Two independent runs per answer are made by calling `score` twice with different run ids.
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ValidationError, field_validator

PROMPT_DIR = Path(__file__).parent / "prompts"
DIMENSIONS = ("grounded", "complete", "calm_no_identity", "handles_unclear", "format")


class DimensionScore(BaseModel):
    score: int | None
    reason: str = ""

    @field_validator("score")
    @classmethod
    def in_range(cls, v: int | None) -> int | None:
        if v is not None and not 1 <= v <= 5:
            raise ValueError("score must be 1 to 5 (or null for handles_unclear)")
        return v


class Verdict(BaseModel):
    grounded: DimensionScore
    complete: DimensionScore
    calm_no_identity: DimensionScore
    handles_unclear: DimensionScore
    format: DimensionScore

    @field_validator("grounded", "complete", "calm_no_identity", "format")
    @classmethod
    def required_score(cls, v: DimensionScore) -> DimensionScore:
        if v.score is None:
            raise ValueError("only handles_unclear may be null")
        return v

    def scores(self) -> dict[str, int | None]:
        return {d: getattr(self, d).score for d in DIMENSIONS}


def load_prompt(name: str = "judge_v1.txt") -> str:
    return (PROMPT_DIR / name).read_text(encoding="utf-8")


def prompt_sha(name: str = "judge_v1.txt") -> str:
    return hashlib.sha256((PROMPT_DIR / name).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def _event_lines(events: list[dict]) -> str:
    return "\n".join(f"[{e['id']}] {e['timestamp'][:16]} | {e['label']} ({e['confidence']}) | {e['description']}" for e in events)


def _answer_block(answer: dict) -> str:
    cited = ", ".join(answer.get("evidence_ids") or []) or "none"
    lines = [f"route: {answer.get('route')}", f"answer: {answer.get('answer')}", f"cited events: {cited}", f"confidence: {answer.get('confidence')}"]
    if answer.get("needs_clarification"):
        lines.append(f"clarifying question: {answer['needs_clarification']}")
    if answer.get("proposed_action"):
        lines.append(f"proposed action: {answer['proposed_action']}")
    return "\n".join(lines)


def build_message(item: dict) -> str:
    """item: {"mode": "chat"|"alert", "question"?, "trigger_event"?, "owner_rules"?, "events": [...], "answer": {route, answer, evidence_ids, confidence, needs_clarification, proposed_action}}"""
    parts = []
    if item["mode"] == "alert":
        t = item["trigger_event"]
        parts.append(f"<trigger_event>\n[{t['id']}] {t['timestamp'][:16]} | {t['label']} ({t['confidence']}) | {t['description']}\n</trigger_event>")
        if item.get("owner_rules"):
            parts.append("<owner_rules>\n" + "\n".join(f"- {r}" for r in item["owner_rules"]) + "\n</owner_rules>")
    else:
        parts.append(f"<question>\n{item['question']}\n</question>")
    parts.append(f"<events>\n{_event_lines(item['events']) or '(none)'}\n</events>")
    parts.append(f"<answer>\n{_answer_block(item['answer'])}\n</answer>")
    return "\n\n".join(parts)


def build_pair_message(question: str, events: list[dict], answer_a: dict, answer_b: dict) -> str:
    return (f"<question>\n{question}\n</question>\n\n<events>\n{_event_lines(events) or '(none)'}\n</events>\n\n<answer_a>\n{_answer_block(answer_a)}\n</answer_a>\n\n"
            f"<answer_b>\n{_answer_block(answer_b)}\n</answer_b>")


def _json_object(text: str) -> dict:
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        raise ValueError("no JSON object in the judge output")
    return json.loads(text[start: end + 1])


def parse_verdict(text: str) -> Verdict:
    try:
        return Verdict.model_validate(_json_object(text))
    except (json.JSONDecodeError, ValidationError) as exc:
        raise ValueError(f"invalid judge output: {exc}") from exc


def parse_pair(text: str) -> tuple[str, str]:
    data = _json_object(text)
    winner = str(data.get("winner", "")).strip()
    if winner not in ("A", "B", "tie"):
        raise ValueError(f"invalid winner {winner!r}")
    return winner, str(data.get("reason", ""))[:300]


@dataclass
class JudgeResult:
    run_id: str
    ok: bool
    scores: dict[str, int | None] = field(default_factory=dict)
    reasons: dict[str, str] = field(default_factory=dict)
    raw: str = ""
    error: str = ""
    latency_s: float | None = None


class Judge:
    """`client` is any object with `.complete(system, user, *, temperature, run_id)` (a ClaudeCliClient on the judge model, a PausingClient around it, or a scripted fake)."""

    def __init__(self, client: Any, prompt: str | None = None, pair_prompt: str | None = None) -> None:
        self.client = client
        self.prompt = prompt or load_prompt("judge_v1.txt")
        self.pair_prompt = pair_prompt or load_prompt("judge_pair_v1.txt")

    def _call(self, system: str, user: str, run_id: str, parse):
        last = ""
        for attempt in range(2):  # one retry for output that is not valid JSON; a client error is not retried here (the pausing wrapper and the batch runner handle those)
            result = self.client.complete(system, user, temperature=0.0, run_id=f"{run_id}:try{attempt}")
            try:
                return parse(result.text), result
            except ValueError as exc:
                last = f"{exc} | raw: {result.text[:200]}"
        raise ValueError(last)

    def score(self, item: dict, run_id: str) -> JudgeResult:
        try:
            verdict, result = self._call(self.prompt, build_message(item), run_id, parse_verdict)
        except ValueError as exc:
            return JudgeResult(run_id, False, error=str(exc))
        return JudgeResult(run_id, True, verdict.scores(), {d: getattr(verdict, d).reason for d in DIMENSIONS}, result.text, "", getattr(result, "latency_s", None))

    def compare(self, question: str, events: list[dict], answer_a: dict, answer_b: dict, run_id: str) -> dict:
        try:
            (winner, reason), result = self._call(self.pair_prompt, build_pair_message(question, events, answer_a, answer_b), run_id, parse_pair)
        except ValueError as exc:
            return {"run_id": run_id, "ok": False, "error": str(exc)}
        return {"run_id": run_id, "ok": True, "winner": winner, "reason": reason, "raw": result.text, "latency_s": getattr(result, "latency_s", None)}


def answer_fields(raw: str) -> dict | None:
    """The judge's view of a logged answer: parsed from the record's raw text; None when it does not parse (the judge then sees the raw text as the answer)."""
    from ..schemas import parse_answer

    try:
        a = parse_answer(raw)
    except ValueError:
        return None
    return {"route": a.route, "answer": a.answer, "evidence_ids": [e.event_id for e in a.evidence], "confidence": a.confidence, "needs_clarification": a.needs_clarification, "proposed_action": a.proposed_action}


def raw_answer_fields(raw: str) -> dict:
    """For an answer that is not valid JSON: show the judge the text itself, flagged as unparsed (the format dimension then has something to score)."""
    return {"route": "(unparsed)", "answer": re.sub(r"\s+", " ", raw).strip()[:600] or "(empty)", "evidence_ids": [], "confidence": "(unparsed)"}
