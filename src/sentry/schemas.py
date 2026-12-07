"""Data models shared across the project."""
from __future__ import annotations

import json
from datetime import datetime
from enum import Enum
from typing import Literal, Optional

from pydantic import BaseModel, Field, ValidationError


class Label(str, Enum):
    routine = "routine"
    notable = "notable"
    alert_worthy = "alert-worthy"


DEFAULT_SPACE = "default"


class Event(BaseModel):
    id: str
    timestamp: datetime
    description: str
    label: Label
    confidence: float = Field(ge=0.0, le=1.0)
    # Which monitored space the event belongs to. Logs written before spaces existed have no such key and load as the default.
    space_id: str = DEFAULT_SPACE


Route = Literal[
    "ask_activity", "anomaly_review", "deep_look", "teach", "alert_rule", "out_of_scope", "proactive_alert"
]


class EvidenceItem(BaseModel):
    event_id: str
    time: str


class Answer(BaseModel):
    route: Route
    answer: str
    evidence: list[EvidenceItem] = Field(default_factory=list)
    confidence: Literal["high", "medium", "low"]
    needs_clarification: Optional[str] = None
    proposed_action: Optional[Literal["notify", "save_correction"]] = None


def parse_answer(text: str) -> Answer:
    """Parse model output into an Answer. Raises ValueError if it is not valid."""
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end <= start:
        raise ValueError("no JSON object found in output")
    try:
        return Answer.model_validate(json.loads(text[start : end + 1]))
    except (json.JSONDecodeError, ValidationError) as exc:
        raise ValueError(str(exc)) from exc
