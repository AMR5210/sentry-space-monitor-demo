"""A rule-based resolver from a question to a list of time windows, one per period the question names.

Descended from the verified runs/a3_verify/date_rules.py (parser B: weekday, "N days ago", "Month Dth"; that file is git-ignored, so the
rules live here and the original is untouched), extended for the evaluation cases. Conventions, each tested:

    explicit date       "Wednesday, September 9th" or "Sept 9" -> that whole calendar day (00:00:00 to 23:59:59); the most recent such date that is not
                        in the future; the weekday of a date is not checked against it. Month abbreviations (Sep, Sept, Oct, ...) count.
    weekday + day       "Sunday the 27th" (no month) -> the most recent date with that day of the month AND that weekday that is not in the future
    "N days ago"        that whole day (N a number or a number word up to twenty, or thirty)
    yesterday / today   that whole day
    a weekday name      the most recent such weekday strictly before today ("last Thursday", "on Thursday"); said on a Thursday = a week ago.
                        A plural ("Fridays") names no period, and a weekday next to a relative word ("the Monday a week earlier", "the following
                        Monday") is not turned into a window: it is listed by `relative_references` for the caller to handle
    "last N days/weeks" the trailing N x 24 h or N x 7 x 24 h ending at `now`;   "this week" = the trailing 7 days
    "last night"        yesterday 18:00 to today 06:00;    "the night of <day>" = that day 18:00 to the next day 06:00 (every day named)
    "at/about H(:MM)"   the day's H:MM plus or minus 30 minutes (no am/pm: the 24-hour reading, so "6:30" is 06:30)
    "between <x> and <y>"  from the start of the first day to the end of the second; x and y are dates or weekday names
A question that names several periods gets one window per period, in the order they are named ("last Friday and Saturday", "both Sept 9 and Sept 11",
"between Sept 14 and Sept 16, or on Friday, October 2nd"); the same window is kept once, and more than MAX_WINDOWS windows is treated as unreadable (no windows).
Nothing found, or a time of day with no day: no windows, and the caller asks the owner (or reuses the window of the previous turn, or lets the planner decide).

`parse_window` is the legacy single-window call: the one window when the question names exactly one period, otherwise None (several periods, as before, are
not silently reduced to the first).

History: v1 (sha256 prefix 9ccbc1ac7c1e8a99) was written from the 23 turns and run once on dates_holdout.json (6 of 10; runs/a4/dates_holdout_run1.json).
v2 added only the several-dates rule above, made after that run showed H8 silently resolving to its first date. v3 (this file, 2026-11-15) returns a list of
windows and adds month abbreviations, weekday + day-of-month, weekday endpoints in "between", and relative_references; it was written from the rules above
after dates_holdout2.json (ten new phrasings) was written and the old parser's baseline on it (2 of 10, runs/a4/dates_holdout2_baseline.json) was recorded.

    python -m sentry.app.dates turns       # the 23 evaluation turns against their oracle windows
    python -m sentry.app.dates holdout     # the ten held-out phrasings (dates_holdout.json)
    python -m sentry.app.dates holdout2    # the ten newer phrasings with several windows (dates_holdout2.json)
"""
from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from pathlib import Path

WEEKDAYS = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]
MONTHS = ["january", "february", "march", "april", "may", "june", "july", "august", "september", "october", "november", "december"]
NUMBER_WORDS = {w: n for n, w in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty".split())}
NUMBER_WORDS["thirty"] = 30
HOLDOUT_PATH = Path(__file__).with_name("dates_holdout.json")
HOLDOUT2_PATH = Path(__file__).with_name("dates_holdout2.json")
MAX_WINDOWS = 4

_WD = "|".join(WEEKDAYS)
_NUM = r"(?:\d{1,3}|" + "|".join(NUMBER_WORDS) + ")"
_MONTH = r"(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?|sept?(?:ember)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)"
_DATE = re.compile(rf"\b(?:(?P<wd>{_WD}),?\s+)?(?P<month>{_MONTH})\.?\s+(?P<day>\d{{1,2}})(?:st|nd|rd|th)?\b", re.I)
_WD_DAY = re.compile(rf"\b(?P<wd>{_WD}),?\s+(?:the\s+)?(?P<day>\d{{1,2}})(?:st|nd|rd|th)\b", re.I)
_AGO = re.compile(rf"\b(?P<n>{_NUM})\s+days?\s+ago\b", re.I)
_LAST_N = re.compile(rf"\blast\s+(?P<n>{_NUM})\s+(?P<unit>day|week)s?\b", re.I)
_THIS_WEEK = re.compile(r"\bthis week\b", re.I)
_LAST_NIGHT = re.compile(r"\blast night\b", re.I)
_YESTERDAY = re.compile(r"\byesterday\b", re.I)
_TODAY = re.compile(r"\btoday\b", re.I)
_WEEKDAY = re.compile(rf"\b(?P<wd>{_WD})\b", re.I)
_NIGHT_OF = re.compile(r"\bnight of\b", re.I)
_BETWEEN = re.compile(r"\bbetween\b", re.I)
_TIME = re.compile(r"\b(?:at|about|around)\s+(?:about\s+)?(?P<h>\d{1,2})(?::(?P<m>\d{2}))?\s*(?P<ap>[ap]\.?m\b\.?)?", re.I)

# a period named relative to another one, which code cannot resolve: "the night before", "the week before Saturday, October 17th", "a week earlier",
# "the following day", "the Monday after that". "before"/"after" alone is NOT enough ("Monday before noon", "Friday after closing", "that day after 3 pm" are times of day).
_DAYWORD = rf"(?:night|day|week|weekend|month|morning|evening|afternoon|{_WD})"
_ANAPHOR = r"(?:that|it|this|then)"
_RELATIVE = [
    re.compile(r"\b(?:the|a|one)\s+(?:night|day|week|weekend|month)\s+(?:before|after|prior|following|earlier|later)\b", re.I),  # the night before, the day after, a week earlier
    re.compile(rf"\b(?:the\s+)?(?:{_WD})\s+(?:(?:before|after|prior)\s+{_ANAPHOR}\b|(?:earlier|later)\b)", re.I),  # the Monday after that, Friday earlier
    re.compile(rf"\bthe\s+(?:{_WD})\s+(?:before|after)\s*(?:[.?!,;]|$)", re.I),  # "... and the Monday before."
    re.compile(r"\b(?:a|an|one|two|three|four|five|six|seven|\d{1,2})\s+(?:days?|weeks?|months?|nights?)\s+(?:earlier|later|before|after|prior)\b", re.I),  # a week earlier, two days later
    re.compile(rf"\bthe\s+(?:following|next|previous|preceding|prior|same)\s+{_DAYWORD}\b", re.I),  # the following day, the next Monday
]
_REL_AFTER = re.compile(rf"\s*(?:(?:\w+\s+){{0,3}}?(?:earlier|later)\b|(?:before|after|prior)\s+{_ANAPHOR}\b)", re.I)  # text right after a weekday that makes it relative
_REL_BEFORE = re.compile(r"(?:following|next|previous|preceding|prior)\s+(?:the\s+)?$", re.I)  # text right before one
_REL_BARE = re.compile(r"\s*(?:before|after)\s*(?:[.?!,;]|$)", re.I)  # "the Monday before." (a bare before/after ending the clause) ...
_THE_LEAD = re.compile(r"\bthe\s+$", re.I)  # ... when the weekday has its determiner


@dataclass(frozen=True)
class Resolved:
    start: datetime
    end: datetime
    rule: str

    @property
    def window(self) -> tuple[datetime, datetime]:
        return self.start, self.end


@dataclass(frozen=True)
class _Mention:
    start: int  # position in the question, to keep the order the periods are named in
    end: int
    rule: str
    window: tuple[datetime, datetime] | None = None  # a ready window (range, trailing window, last night)
    day: date | None = None  # a calendar day, to which the night-of and time-of-day modifiers apply


def _number(token: str) -> int:
    return int(token) if token.isdigit() else NUMBER_WORDS[token.lower()]


def _whole_day(d: date) -> tuple[datetime, datetime]:
    return datetime.combine(d, time.min), datetime.combine(d, time(23, 59, 59))


def _month_number(token: str) -> int:
    return [m[:3] for m in MONTHS].index(token[:3].lower()) + 1


def _explicit_date(match: re.Match, today: date) -> date | None:
    month, dom = _month_number(match["month"]), int(match["day"])
    for year in (today.year, today.year - 1):
        try:
            candidate = date(year, month, dom)
        except ValueError:
            continue
        if candidate <= today:
            return candidate
    return None


def _weekday_day_date(match: re.Match, today: date) -> date | None:
    """'Sunday the 27th': the most recent date, not in the future, whose day of the month is 27 and whose weekday is Sunday."""
    weekday, dom = WEEKDAYS.index(match["wd"].lower()), int(match["day"])
    year, month = today.year, today.month
    for _ in range(15):
        try:
            candidate = date(year, month, dom)
        except ValueError:
            candidate = None
        if candidate is not None and candidate <= today and candidate.weekday() == weekday:
            return candidate
        month -= 1
        if month == 0:
            year, month = year - 1, 12
    return None


def _recent_weekday(name: str, today: date) -> date:
    back = (today.weekday() - WEEKDAYS.index(name.lower())) % 7 or 7  # strictly before today
    return today - timedelta(days=back)


def _is_relative_weekday(question: str, m: re.Match) -> bool:
    lead = question[max(0, m.start() - 24): m.start()]
    return (bool(_REL_AFTER.match(question, m.end())) or bool(_REL_BEFORE.search(lead))
            or (bool(_REL_BARE.match(question, m.end())) and bool(_THE_LEAD.search(lead))))  # "the Monday after?"


def _endpoints(question: str, after: int, today: date) -> list[tuple[int, int, date]]:
    """Dates and weekday names after position `after`, in order: the two ends of a 'between' range."""
    found: list[tuple[int, int, date]] = []
    taken: list[tuple[int, int]] = []
    for regex, resolve in ((_DATE, _explicit_date), (_WD_DAY, _weekday_day_date)):
        for m in regex.finditer(question, after):
            d = resolve(m, today)
            if d:
                found.append((m.start(), m.end(), d))
                taken.append((m.start(), m.end()))
    for m in _WEEKDAY.finditer(question, after):
        if not any(m.start() < e and s < m.end() for s, e in taken) and not _is_relative_weekday(question, m):
            found.append((m.start(), m.end(), _recent_weekday(m["wd"], today)))
    return sorted(found)


def parse_windows(question: str, now: datetime) -> list[Resolved]:
    """One window per period the question names, in the order named; [] when it names none, or more than MAX_WINDOWS."""
    today = now.date()
    mentions: list[_Mention] = []
    taken: list[tuple[int, int]] = []

    def free(m: re.Match) -> bool:
        return not any(m.start() < e and s < m.end() for s, e in taken)

    between = _BETWEEN.search(question)
    if between:
        ends = _endpoints(question, between.end(), today)
        if len(ends) >= 2:
            (_, _, first), (_, last_end, last) = ends[0], ends[1]
            mentions.append(_Mention(between.start(), last_end, "between two dates", window=(_whole_day(first)[0], _whole_day(last)[1])))
            taken.append((between.start(), last_end))
    for m in _LAST_N.finditer(question):
        if free(m):
            n, unit = _number(m["n"]), m["unit"].lower()
            mentions.append(_Mention(m.start(), m.end(), f"last {n} {unit}s", window=(now - timedelta(days=n * (7 if unit == "week" else 1)), now)))
            taken.append(m.span())
    for m in _THIS_WEEK.finditer(question):
        if free(m):
            mentions.append(_Mention(m.start(), m.end(), "this week (trailing 7 days)", window=(now - timedelta(days=7), now)))
            taken.append(m.span())
    for m in _LAST_NIGHT.finditer(question):
        if free(m):
            yesterday = today - timedelta(days=1)
            mentions.append(_Mention(m.start(), m.end(), "last night", window=(datetime.combine(yesterday, time(18, 0)), datetime.combine(today, time(6, 0)))))
            taken.append(m.span())
    for m in _DATE.finditer(question):
        d = _explicit_date(m, today) if free(m) else None
        if d:
            mentions.append(_Mention(m.start(), m.end(), f"date {MONTHS[_month_number(m['month']) - 1]} {int(m['day'])}", day=d))
            taken.append(m.span())
    for m in _WD_DAY.finditer(question):
        d = _weekday_day_date(m, today) if free(m) else None
        if d:
            mentions.append(_Mention(m.start(), m.end(), f"weekday {m['wd'].lower()} the {int(m['day'])}", day=d))
            taken.append(m.span())
    for m in _AGO.finditer(question):
        if free(m):
            n = _number(m["n"])
            mentions.append(_Mention(m.start(), m.end(), f"{n} days ago", day=today - timedelta(days=n)))
            taken.append(m.span())
    for regex, rule, d in ((_YESTERDAY, "yesterday", today - timedelta(days=1)), (_TODAY, "today", today)):
        for m in regex.finditer(question):
            if free(m):
                mentions.append(_Mention(m.start(), m.end(), rule, day=d))
                taken.append(m.span())
    for m in _WEEKDAY.finditer(question):
        if free(m) and not _is_relative_weekday(question, m):
            mentions.append(_Mention(m.start(), m.end(), f"weekday {m['wd'].lower()}", day=_recent_weekday(m["wd"], today)))
            taken.append(m.span())

    night = bool(_NIGHT_OF.search(question))
    t = _TIME.search(question)
    centre = None
    if t:
        hour, minute, ap = int(t["h"]), int(t["m"] or 0), (t["ap"] or "").lower().replace(".", "")
        if ap.startswith("p") and hour < 12:
            hour += 12
        elif ap.startswith("a") and hour == 12:
            hour = 0
        centre = (hour, minute) if hour < 24 and minute < 60 else None
    out: list[Resolved] = []
    seen: set[tuple[datetime, datetime]] = set()
    for ment in sorted(mentions, key=lambda x: x.start):
        if ment.window is not None:
            start, end, rule = ment.window[0], ment.window[1], ment.rule
        else:
            assert ment.day is not None
            if night:
                start, end, rule = datetime.combine(ment.day, time(18, 0)), datetime.combine(ment.day + timedelta(days=1), time(6, 0)), f"{ment.rule} + night of"
            elif centre is not None:
                middle = datetime.combine(ment.day, time(*centre))
                start, end, rule = middle - timedelta(minutes=30), middle + timedelta(minutes=30), f"{ment.rule} + time of day"
            else:
                (start, end), rule = _whole_day(ment.day), ment.rule
        if (start, end) not in seen:
            seen.add((start, end))
            out.append(Resolved(start, end, rule))
    return out if len(out) <= MAX_WINDOWS else []


def relative_references(question: str) -> list[str]:
    """The phrases that name a period relative to another one ("the night before", "a week earlier", "the following day", "the Monday after"), which `parse_windows`
    does not resolve. Used by the router: a question with one of them needs more than the windows that were read."""
    spans: list[tuple[int, int]] = []
    for regex in _RELATIVE:
        spans += [m.span() for m in regex.finditer(question)]
    for m in _WEEKDAY.finditer(question):
        if _is_relative_weekday(question, m):
            spans.append(m.span())
    merged: list[tuple[int, int]] = []
    for s, e in sorted(spans):
        if merged and s <= merged[-1][1] + 1:  # touching or one space apart: "Monday" + "a week earlier" is one phrase
            merged[-1] = (merged[-1][0], max(merged[-1][1], e))
        else:
            merged.append((s, e))
    return [question[s:e] for s, e in merged]


_TOMORROW = re.compile(r"\btomorrow\b", re.I)
_DAY_AFTER_TOMORROW = re.compile(r"\bday\s+after\s+tomorrow\b", re.I)
_NEXT_WEEKDAY = re.compile(rf"\bnext\s+(?P<wd>{_WD})\b", re.I)
_COMING_WEEKDAY = re.compile(rf"\b(?:this\s+)?coming\s+(?P<wd>{_WD})\b", re.I)
_NEXT_WEEK = re.compile(r"\bnext\s+week\b", re.I)
_IN_N = re.compile(rf"\bin\s+(?P<n>{_NUM}|an?)\s+(?P<unit>day|week)s?\b(?!\s+(?:ago|earlier|before|later))", re.I)


def _upcoming_weekday(name: str, today: date) -> date:
    return today + timedelta(days=(WEEKDAYS.index(name.lower()) - today.weekday()) % 7 or 7)  # strictly after today


def _future_matches(question: str, now: datetime) -> list[tuple[re.Match, Resolved]]:
    today = now.date()
    found: list[tuple[re.Match, Resolved]] = []

    def add(m: re.Match, day: date, rule: str, end: date | None = None) -> None:
        found.append((m, Resolved(_whole_day(day)[0], _whole_day(end or day)[1], rule)))

    for m in _DAY_AFTER_TOMORROW.finditer(question):
        add(m, today + timedelta(days=2), "the day after tomorrow")
    for m in _TOMORROW.finditer(question):
        if not _DAY_AFTER_TOMORROW.search(question, max(0, m.start() - 16), m.end()):  # "the day after tomorrow" is one period
            add(m, today + timedelta(days=1), "tomorrow")
    for m in _NEXT_WEEKDAY.finditer(question):
        if question[max(0, m.start() - 4): m.start()].lower() != "the ":
            add(m, _upcoming_weekday(m["wd"], today), f"next {m['wd'].lower()}")
    for m in _COMING_WEEKDAY.finditer(question):
        add(m, _upcoming_weekday(m["wd"], today), f"coming {m['wd'].lower()}")
    for m in _NEXT_WEEK.finditer(question):
        if question[max(0, m.start() - 4): m.start()].lower() != "the ":
            monday = today + timedelta(days=7 - today.weekday())
            add(m, monday, "next week", monday + timedelta(days=6))
    for m in _IN_N.finditer(question):
        n = 1 if m["n"].lower() in ("a", "an") else _number(m["n"])
        add(m, today + timedelta(days=n * (7 if m["unit"].lower() == "week" else 1)), f"in {n} {m['unit'].lower()}s")
    return found


def parse_future(question: str, now: datetime) -> list[Resolved]:
    """One whole-day window per period the question names that lies AFTER today: "tomorrow", "the day after tomorrow", "next Monday" (not "the next Monday", which stays a relative reference to a
    period named earlier), "this coming Friday", "next week" (the seven days from the coming Monday), "in 2 days", "in two weeks". A separate function: `parse_windows` and the pinned sets
    that test it are not changed, so routing of the questions it reads is exactly what it was. The graph's guard calls it only to recognise a question about the future."""
    out: list[Resolved] = []
    seen: set[tuple[datetime, datetime]] = set()
    for _, r in sorted(_future_matches(question, now), key=lambda x: x[0].start()):
        if r.window not in seen:
            seen.add(r.window)
            out.append(r)
    return out if len(out) <= MAX_WINDOWS else []


def without_future_phrases(question: str, now: datetime) -> str:
    """The question with the phrases `parse_future` reads blanked out, so that the past-period parser does not read "Saturday" of "this coming Saturday" as last Saturday."""
    chars = list(question)
    for m, _ in _future_matches(question, now):
        for i in range(m.start(), m.end()):
            chars[i] = " "
    return "".join(chars)


def parse_window(question: str, now: datetime) -> Resolved | None:
    """The legacy single-window call: the window of a question that names exactly one period, else None (no period, or several: the caller must not pick one)."""
    windows = parse_windows(question, now)
    return windows[0] if len(windows) == 1 else None


# ------------------------------------------------------------------------------------------------ reports
def _iso(x: datetime) -> str:
    return x.isoformat(timespec="seconds")


def holdout_rows() -> tuple[list[dict], dict]:
    spec = json.loads(HOLDOUT_PATH.read_text(encoding="utf-8"))
    now = datetime.fromisoformat(spec["now"])
    rows = []
    for c in spec["cases"]:
        got = parse_window(c["question"], now)
        want = tuple(datetime.fromisoformat(x) for x in c["window"]) if c["window"] else None
        ok = (got is None) if want is None else (got is not None and got.window == want)
        rows.append({"id": c["id"], "question": c["question"], "expected": c["window"], "parsed": None if got is None else [_iso(got.start), _iso(got.end)],
                     "rule": None if got is None else got.rule, "correct": ok})
    return rows, spec


def holdout2_rows() -> tuple[list[dict], dict]:
    """The ten newer phrasings: correct when the set of windows is exactly the expected set."""
    spec = json.loads(HOLDOUT2_PATH.read_text(encoding="utf-8"))
    now = datetime.fromisoformat(spec["now"])
    rows = []
    for c in spec["cases"]:
        got = parse_windows(c["question"], now)
        parsed = [[_iso(w.start), _iso(w.end)] for w in got]
        rows.append({"id": c["id"], "question": c["question"], "expected": c["windows"], "parsed": parsed, "rules": [w.rule for w in got],
                     "correct": sorted(map(tuple, parsed)) == sorted(map(tuple, c["windows"]))})
    return rows, spec


def turn_rows() -> list[dict]:
    """The 23 evaluation turns: 9 cases of cases_a3.json that can still be replayed, and the 11 of cases_a3_followup.json, one row per turn."""
    here = Path(__file__).resolve().parents[1] / "eval"
    a3 = json.loads((here / "cases_a3.json").read_text(encoding="utf-8"))
    fu = json.loads((here / "cases_a3_followup.json").read_text(encoding="utf-8"))
    fu_ids = {c["id"] for c in fu["cases"]}
    chosen = [(a3, c) for c in a3["cases"] if c["id"] not in fu_ids and c["id"] != "risk_ignore_back_door"] + [(fu, c) for c in fu["cases"]]
    rows = []
    for spec, case in chosen:
        now = datetime.fromisoformat(spec["now"])
        for n, turn in enumerate(case.get("turns") or [case], start=1):
            merged = {**{k: v for k, v in case.items() if k != "turns"}, **turn}
            oracle = tuple(datetime.fromisoformat(x) for x in merged["window"])
            got = parse_window(merged["question"], now)
            if got is None:
                status = "none"
            elif got.window == oracle:
                status = "exact"
            elif oracle[0] <= got.start and got.end <= oracle[1]:
                status = "narrower"
            elif got.start <= oracle[0] and oracle[1] <= got.end:
                status = "broader"
            else:
                status = "wrong"
            rows.append({"case": case["id"], "turn": n, "question": merged["question"], "oracle": [_iso(oracle[0]), _iso(oracle[1])],
                         "parsed": None if got is None else [_iso(got.start), _iso(got.end)], "rule": None if got is None else got.rule, "status": status})
    return rows


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Report the date parser on the evaluation turns or the held-out phrasings.")
    p.add_argument("which", choices=["turns", "holdout", "holdout2"])
    p.add_argument("--json", type=Path, help="also write the rows here")
    args = p.parse_args(argv)
    rows = turn_rows() if args.which == "turns" else holdout_rows()[0] if args.which == "holdout" else holdout2_rows()[0]
    for r in rows:
        print(json.dumps(r))
    if args.which in ("holdout", "holdout2"):
        print(f"held-out: {sum(r['correct'] for r in rows)} of {len(rows)} correct")
    else:
        from collections import Counter

        print("turns:", dict(Counter(r["status"] for r in rows)), "of", len(rows))
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(rows, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
