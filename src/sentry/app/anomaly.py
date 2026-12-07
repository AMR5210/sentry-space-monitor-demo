"""Training-free anomaly scoring for the weekly review, and its comparison with the label filter.

An event's score is how unusual it is against the space's own history, using no labels and no model:
    rarity       -log of how often the same description occurred in the history (add-one smoothed), scaled to 0..1
    time rarity  -log of how often events fell in the same weekday and hour in the history (add-one smoothed), scaled to 0..1
    score        0.6 x rarity + 0.4 x time rarity
History = the events of the space before the window starts. The label filter is what the pipeline already uses: label notable or alert-worthy.

    python -m sentry.app.anomaly            # compare them on the 13 trailing 7-day windows of the 90-day log, print a summary and write the JSON
"""
from __future__ import annotations

import argparse
import json
import math
import re
from collections import Counter
from datetime import datetime, timedelta
from pathlib import Path
from typing import Iterable

from ..config import DATA_DIR, RUNS_DIR
from ..data.store import load_events
from ..schemas import Event, Label

W_RARITY, W_TIME = 0.6, 0.4
FLAGGED = (Label.notable, Label.alert_worthy)


def _norm(description: str) -> str:
    return re.sub(r"\s+", " ", description.strip().lower())


class History:
    """Counts of descriptions and of weekday-hour slots over the events before a window."""

    def __init__(self, events: Iterable[Event]) -> None:
        events = list(events)
        self.n = len(events)
        self.desc = Counter(_norm(e.description) for e in events)
        self.slot = Counter((e.timestamp.weekday(), e.timestamp.hour) for e in events)

    def rarity(self, event: Event) -> float:
        p = (self.desc[_norm(event.description)] + 1) / (self.n + 1)
        return -math.log(p) / math.log(self.n + 1)

    def time_rarity(self, event: Event) -> float:
        p = (self.slot[(event.timestamp.weekday(), event.timestamp.hour)] + 1) / (self.n + 7 * 24)
        return -math.log(p) / math.log(self.n + 7 * 24)


def score_events(events: list[Event], history: Iterable[Event]) -> dict[str, float]:
    """{event id: score in 0..1}; higher is more unusual."""
    h = History(history)
    return {e.id: W_RARITY * h.rarity(e) + W_TIME * h.time_rarity(e) for e in events}


def auc(scores: dict[str, float], positives: set[str]) -> float | None:
    """ROC AUC of the scores against the positives (ties count half); None when one class is empty."""
    pos = [s for i, s in scores.items() if i in positives]
    neg = [s for i, s in scores.items() if i not in positives]
    if not pos or not neg:
        return None
    wins = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg)
    return wins / (len(pos) * len(neg))


def compare_window(events: list[Event], start: datetime, end: datetime, space_id: str) -> dict | None:
    """Scoring vs the label filter on the events of one window; None if the window has no flagged events or too little history."""
    pool = [e for e in events if e.space_id == space_id]
    history = [e for e in pool if e.timestamp < start]
    inside = [e for e in pool if start <= e.timestamp <= end]
    flagged = {e.id for e in inside if e.label in FLAGGED}
    if not flagged or len(history) < 100:
        return None
    scores = score_events(inside, history)
    ranked = sorted(inside, key=lambda e: (-scores[e.id], e.timestamp, e.id))
    k = len(flagged)
    top = {e.id for e in ranked[:k]}
    by_id = {e.id: e for e in inside}
    return {
        "start": start.isoformat(timespec="minutes"), "end": end.isoformat(timespec="minutes"), "events": len(inside), "history": len(history), "flagged_by_label": k,
        "overlap_at_k": len(top & flagged) / k, "auc": auc(scores, flagged),
        "alert_worthy_ranks": {e.id: 1 + [x.id for x in ranked].index(e.id) for e in inside if e.label is Label.alert_worthy},
        "flagged_by_score_only": [{"id": i, "description": by_id[i].description, "label": by_id[i].label.value, "score": round(scores[i], 3)} for i in top - flagged],
        "flagged_by_label_only": [{"id": i, "description": by_id[i].description, "label": by_id[i].label.value, "score": round(scores[i], 3),
                                   "rank": 1 + [x.id for x in ranked].index(i)} for i in flagged - top],
    }


def weekly_windows(now: datetime, weeks: int = 13) -> list[tuple[datetime, datetime]]:
    return [(now - timedelta(days=7 * (i + 1)), now - timedelta(days=7 * i)) for i in range(weeks)]


def compare(events_path: Path, space_id: str, now: datetime, weeks: int = 13) -> dict:
    events = load_events(events_path)
    rows, skipped = [], []
    for start, end in weekly_windows(now, weeks):
        row = compare_window(events, start, end, space_id)
        (rows if row else skipped).append(row or {"start": start.isoformat(timespec="minutes"), "end": end.isoformat(timespec="minutes")})
    aucs = [r["auc"] for r in rows if r["auc"] is not None]
    return {"windows": rows, "skipped": skipped, "windows_compared": len(rows),
            "mean_overlap_at_k": sum(r["overlap_at_k"] for r in rows) / len(rows) if rows else None, "mean_auc": sum(aucs) / len(aucs) if aucs else None}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Compare training-free anomaly scoring with the label filter on weekly windows.")
    p.add_argument("--events", type=Path, default=DATA_DIR / "events_long.jsonl")
    p.add_argument("--space", default="workshop")
    p.add_argument("--now", default="2026-10-20T08:30:00")
    p.add_argument("--out", type=Path, default=RUNS_DIR / "a4" / "anomaly_comparison.json")
    args = p.parse_args(argv)
    result = compare(args.events, args.space, datetime.fromisoformat(args.now))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    print(f"{result['windows_compared']} windows compared, {len(result['skipped'])} skipped (no flagged event or under 100 history events); "
          f"mean overlap@k {result['mean_overlap_at_k']:.2f}, mean AUC {result['mean_auc']:.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
