"""Small talk, answered by code before the graph is reached.

"hi" is not a question about the camera, and the model's reply to it ("I need a time range to check") was a poor first impression. A greeting, "how are you", thanks, a goodbye or "who are you / what
can you do / help" is answered here with a fixed reply: no model call, no tool call, nothing stored in session memory, nothing counted in the typical wait. The page (ui.py) calls `classify` first.

Only anchored patterns count: the whole message (ignoring case and the punctuation or emoji around it) must be small talk, so a question that merely contains "hi", "hello" or "help" ("this",
"history", "highlight", "help me find the back door events") is never intercepted. A greeting in front of a real question ("Hey, anything unusual while I was away?") is not small talk: `rest` carries the
question that follows it, unchanged, and that is what the graph receives.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Sequence

KINDS = ("greeting", "how_are_you", "thanks", "goodbye", "about", "help")

_GREET = r"(?:hi|hello|hey|howdy|yo|hiya|greetings|good (?:morning|afternoon|evening))"
_ADDRESS = r"(?:there|sentry|everyone|everybody|team|all)"
_NAME = r"(?:\s+sentry)?"
_PATTERNS = {
    "greeting": rf"{_GREET}(?:\s+{_ADDRESS})?",
    "how_are_you": rf"(?:how are you(?: doing)?(?: today)?|how(?:'s| is) it going|how are things){_NAME}",
    "thanks": rf"(?:(?:ok|okay|great|perfect|cool|awesome|nice)[,\s]+)?(?:thanks|thank you|thx|ty|cheers|many thanks|much appreciated)(?:\s+(?:a lot|so much|very much))?{_NAME}",
    "goodbye": rf"(?:bye|goodbye|good bye|see you(?: later| soon)?|see ya|good night|goodnight|take care|cya|talk later){_NAME}",
    "about": rf"(?:who are you|what are you|what can you do|what do you do|what can i ask(?: you)?|how do you work){_NAME}",
    "help": rf"(?:help|help me|i need help){_NAME}",
}
_COMPILED = {kind: re.compile(pattern) for kind, pattern in _PATTERNS.items()}
# a leading greeting, then either punctuation (an address such as "team" may sit before it) or plain whitespace; never a bare hyphen ("hi-fi"), and the question must follow
_PREFIX = re.compile(rf"^\s*{_GREET}(?![\w'’-])(?:(?:\s+{_ADDRESS})?\s*[,!.:;]+\s*|\s+(?:[-–—]\s+)?)(?=\S)", re.I)

SENTENCES = {
    "greeting": "Hi, I'm Sentry.",
    "how_are_you": "I'm doing well, thank you for asking.",
    "thanks": "You're welcome.",
    "goodbye": "Goodbye, and come back whenever you want to check on the camera.",
    "about": "I'm Sentry, an assistant that answers questions about what this space's camera recorded.",
    "help": "Happy to help.",
}
CAPABILITIES = ("I answer only from the event log of this space, never from video: what happened on a day or at a time, whether anything unusual happened, and more detail about one event, "
                "for example \"Tell me more about E0824\". I can also record an owner correction (for example that cleaning supplies on Saturday mornings are routine); it stays pending until the owner "
                "confirms it.")
REPLAY_CAPABILITIES = ("I answer questions about what this space's camera recorded, from its event log and never from video. This hosted demo replays recorded answers, so only the recorded "
                       "questions get one.")
TRY = "Try one of these:"
LIVE_EXAMPLES = ("What happened on Monday, October 19th?", "What happened last night?", "Was anything unusual in the past week?")  # the first two are runtime.EXAMPLE_QUESTIONS (a test keeps them equal)
CAPTION = "Answered by code, no model call."


@dataclass(frozen=True)
class SmallTalk:
    kind: str  # one of KINDS
    rest: str | None = None  # the question that followed a greeting, unchanged, for the graph; None when the whole message is small talk


def _core(text: str) -> str:
    """The message as it is matched: lower case, apostrophes straightened, spaces collapsed, punctuation and emoji around it removed."""
    text = " ".join(text.casefold().replace("’", "'").split())
    return re.sub(r"^[\W_]+|[\W_]+$", "", text)


def _whole(text: str) -> str | None:
    core = _core(text)
    if not core:
        return None
    return next((kind for kind, rx in _COMPILED.items() if rx.fullmatch(core)), None)


def classify(text: str) -> SmallTalk | None:
    """The small talk in a message, or None (a real question, which goes to the graph as it is). A greeting before a real question gives SmallTalk("greeting", rest=<the question>): the page
    answers nothing itself and asks the graph the rest."""
    kind = _whole(text)
    if kind is not None:
        return SmallTalk(kind)
    m = _PREFIX.match(text)
    if m is None:
        return None
    rest = text[m.end():]
    inner = _whole(rest)
    return SmallTalk(inner) if inner is not None else SmallTalk("greeting", rest=rest)


def examples(recorded: Sequence[str] | None = None) -> list[str]:
    """The three example questions offered under a reply. In replay mode (`recorded`: the pinned questions) they are the first three that stand alone, so each button gets an answer; a follow-up
    such as "Tell me more about E0824" only makes sense after another answer."""
    if recorded is None:
        return list(LIVE_EXAMPLES)
    return [q for q in recorded if not q.lower().startswith("tell me more")][:3]


def reply(kind: str, replay: bool = False) -> str:
    """The fixed reply: one friendly sentence, what the assistant can do, and the line that introduces the example buttons."""
    if kind not in SENTENCES:
        raise ValueError(f"unknown small-talk kind {kind!r}")
    return f"{SENTENCES[kind]} {REPLAY_CAPABILITIES if replay else CAPABILITIES} {TRY}"
