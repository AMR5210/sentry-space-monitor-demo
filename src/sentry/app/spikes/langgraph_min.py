from typing import TypedDict

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from .common import SCENARIOS, StubModel, check, fallback, needs_confirmation, retrieve, summary, write_draft


class S(TypedDict, total=False):
    question: str
    events: list
    draft: str
    violations: list
    repaired: bool
    failed: bool
    human: str


def build(model):
    def get(s):
        return {"events": retrieve(s["question"])}

    def answer(s):
        return {"draft": write_draft(model, s["question"], s["events"])}

    def verify_step(s):
        return {"violations": check(s["draft"], s["events"])}

    def repair(s):
        return {"draft": write_draft(model, s["question"], s["events"], s["violations"]), "repaired": True}

    def safe(s):
        return {"draft": fallback(s["question"]), "failed": True}

    def confirm(s):
        approved = interrupt({"confirm": "correction"})
        return {"human": "confirmed" if approved else "rejected"}

    def route(s):
        if s["violations"]:
            return "safe" if s.get("repaired") else "repair"
        return "confirm" if needs_confirmation(s["draft"]) else END

    g = StateGraph(S)
    for name, fn in (("get", get), ("answer", answer), ("verify", verify_step), ("repair", repair), ("safe", safe), ("confirm", confirm)):
        g.add_node(name, fn)
    g.add_edge(START, "get")
    g.add_edge("get", "answer")
    g.add_edge("answer", "verify")
    g.add_conditional_edges("verify", route, ["safe", "repair", "confirm", END])
    g.add_edge("repair", "verify")
    g.add_edge("safe", END)
    g.add_edge("confirm", END)
    return g.compile(checkpointer=InMemorySaver())


def run(name):
    question, drafts, human = SCENARIOS[name]
    model = StubModel(drafts)
    app = build(model)
    cfg = {"configurable": {"thread_id": name}}
    state = app.invoke({"question": question}, cfg)
    if "__interrupt__" in state:  # paused for the human; resume with the decision
        state = app.invoke(Command(resume=human), cfg)
    return summary(state["draft"], repaired=bool(state.get("repaired")), failed=bool(state.get("failed")), human=state.get("human"), model_calls=model.calls)
