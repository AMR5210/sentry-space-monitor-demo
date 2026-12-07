"""The rule-based router of the adaptive arm: code only, no model call.

For a chat question it chooses a path:

    fixed     every period the question names was read by code (`dates.parse_windows`): search each window, then compose
    planner   something needs the model to choose tool calls: the owner's corrections, a reference to the previous answer, no readable window, or a
              relative period code cannot resolve ("the night before", "a week earlier", "the following day")

and says which rules fired. The two rules that come from the parser (`no_window`, `relative_period`) are computed from its result; the other two are the table
`PLANNER_RULES` of (name, regex): a new tool whose questions must reach the planner adds one entry there and nothing else. Rule names are logged on every turn and
scored against hand labels written before this file existed (src/sentry/eval/cases_a4_router_labels.json).

Arms: `react` always takes the planner path, `fixed` always the fixed path, `adaptive` follows the rules. The decision the rules would make is logged for every arm.
`adaptive2` (router v2, written after section 16) follows the same rules with one difference: a question that refers to the previous answer, when a previous turn exists and no other planner rule fires
(`no_window` always comes with a follow-up and does not count), takes the **session path** instead of the planner: search the session's window as the fixed path does, then pin the events the previous answer
cited that the search did not return, by id, then compose. `adaptive` (v1) is unchanged.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from .dates import relative_references

PATHS = ("fixed", "planner", "session")
ARMS = ("react", "fixed", "adaptive")  # router v1; unchanged
ARMS_V2 = (*ARMS, "adaptive2")  # adaptive2 = the same rules, except that a recognised reference takes the session path

_ORDINAL = r"(?:first|second|third|fourth|fifth|sixth|last|next|previous|earlier|1st|2nd|3rd|4th)"
_THING = r"(?:event|one|item|thing|entry|alert|part|point|incident)s?"


@dataclass(frozen=True)
class Rule:
    name: str
    pattern: re.Pattern
    meaning: str


PLANNER_RULES: list[Rule] = [
    Rule("corrections", re.compile(
        r"\bcorrections?\b"
        r"|\b(?:my|the|saved|active|current)\s+(?:(?:cleaner|delivery|owner)\s+)?rules?\b"
        r"|\b(?:cleaner|delivery|owner)\s+rule\b"
        r"|\b(?:stop|quit)\s+flagging\b|\b(?:do not|don't|never)\s+flag\b"
        r"|\btreat\b[^.?!]{0,40}\bas\s+(?:routine|normal)\b"
        r"|\bthat\s+was\s+(?:our|the|my)\b", re.I), "asks about, or states, one of the owner's corrections"),
    Rule("reference", re.compile(
        rf"\b{_ORDINAL}\s+{_THING}\b[^.?!]{{0,40}}\b(?:you|that|those|your|above|before|earlier|listed|mentioned|rundown|list|answer)\b"
        r"|\byou\s+(?:mentioned|listed|said|brought\s+up|described|flagged|noted|gave|reported|told)\b"
        rf"|\b(?:tell|say|show|give)\s+me\s+(?:more|the\s+details?|the\s+full\s+record)\s+(?:about|on|of)\s+(?:that|it|this|those|the\s+(?:{_ORDINAL}|one|event|item|thing))\b"
        r"|\b(?:more|details?)\s+(?:about|on)\s+(?:that|it|this|those)\b|\bmore\s+(?:can|could)\s+you\s+(?:tell|say)\b"
        r"|\bexpand\s+on\b|\belaborate\b|\bsay\s+more\s+about\b|\btell\s+me\s+more\b"
        r"|\b(?:that|this|your|the\s+previous|the\s+last)\s+(?:rundown|list|summary|answer|reply|response|walk-?through)\b", re.I), "refers to the previous answer"),
]
RULE_NAMES = ("corrections", "reference", "no_window", "relative_period")


@dataclass(frozen=True)
class RouteDecision:
    path: str  # the path taken
    rules: tuple[str, ...]  # the rules that fired
    would_route: str  # the path the rules choose, whatever the arm
    n_windows: int
    decided_by: str  # "rules" (adaptive) or "arm" (react and fixed take one path always)


def fired_rules(question: str, n_windows: int) -> tuple[str, ...]:
    """Which planner triggers fire for a question the parser read `n_windows` windows from."""
    fired = [r.name for r in PLANNER_RULES if r.pattern.search(question)]
    if n_windows == 0:
        fired.append("no_window")
    if relative_references(question):
        fired.append("relative_period")
    return tuple(fired)


def decide(question: str, n_windows: int, arm: str, has_session: bool = False) -> RouteDecision:
    """`has_session`: a previous turn of this conversation exists. Only `adaptive2` reads it; the other arms decide exactly as before."""
    if arm not in ARMS_V2:
        raise ValueError(f"unknown arm {arm!r}; choose from {', '.join(ARMS_V2)}")
    rules = fired_rules(question, n_windows)
    would = "planner" if rules else "fixed"
    if arm == "react":
        return RouteDecision("planner", rules, would, n_windows, "arm")
    if arm == "fixed":
        return RouteDecision("fixed", rules, would, n_windows, "arm")
    if arm == "adaptive2" and has_session and "reference" in rules and not (set(rules) - {"reference", "no_window"}):
        # router v2: a reference to the previous answer (alone, or with the no-window rule it brings along) skips the planner; any other planner rule keeps the planner
        return RouteDecision("session", rules, "session", n_windows, "rules")
    return RouteDecision(would, rules, would, n_windows, "rules")
