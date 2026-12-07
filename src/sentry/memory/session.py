"""Session memory: the last few turns of one conversation about one space.

A session is an object: a new session is a new object (or reset()), so nothing carries over from an earlier one.
The prompt sees it as a <session> block that lets the model resolve references like "the night before".
"""
from __future__ import annotations

import uuid
from datetime import datetime

from pydantic import BaseModel, Field

MAX_TURNS = 5


class Turn(BaseModel):
    space_id: str
    question: str
    window: tuple[datetime, datetime] | None = None  # the time window that was used to answer
    cited_ids: list[str] = Field(default_factory=list)  # the event ids the answer cited


class SessionMemory:
    def __init__(self, space_id: str, max_turns: int = MAX_TURNS) -> None:
        if max_turns < 1:
            raise ValueError("max_turns must be at least 1")
        self.space_id = space_id
        self.max_turns = max_turns
        self.session_id = uuid.uuid4().hex[:8]
        self._turns: list[Turn] = []

    def add_turn(self, question: str, window: tuple[datetime, datetime] | None, cited_ids: list[str]) -> None:
        self._turns.append(Turn(space_id=self.space_id, question=question, window=window, cited_ids=list(cited_ids)))
        del self._turns[: -self.max_turns]  # keep only the most recent turns

    def turns(self) -> list[Turn]:
        return [t.model_copy(deep=True) for t in self._turns]

    def reset(self) -> None:
        """Start a new session: forget every turn."""
        self._turns.clear()
        self.session_id = uuid.uuid4().hex[:8]

    def __len__(self) -> int:
        return len(self._turns)

    def render(self) -> str | None:
        """The body of the <session> block, oldest turn first, or None when there is nothing to remember."""
        if not self._turns:
            return None
        lines = []
        for n, t in enumerate(self._turns, start=1):
            window = f"{t.window[0]:%Y-%m-%dT%H:%M} to {t.window[1]:%Y-%m-%dT%H:%M}" if t.window else "none"
            cited = ", ".join(t.cited_ids) if t.cited_ids else "none"
            question = " ".join(t.question.split())
            lines.append(f'{n}. question: "{question}" | window: {window} | cited: {cited}')
        return "\n".join(lines)
