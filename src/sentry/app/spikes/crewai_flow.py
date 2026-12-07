import tempfile
from pathlib import Path

from crewai.flow import HumanFeedbackPending, HumanFeedbackProvider, human_feedback
from crewai.flow.flow import Flow, listen, or_, router, start
from crewai.flow.persistence import SQLiteFlowPersistence
from pydantic import BaseModel, PrivateAttr

from .common import SCENARIOS, StubModel, check, fallback, needs_confirmation, retrieve, summary, write_draft


class State(BaseModel):
    question: str = ""
    events: list = []
    draft: str = ""
    violations: list = []
    repaired: bool = False
    failed: bool = False
    human: str | None = None


class PauseForHuman(HumanFeedbackProvider):
    """Pauses the flow instead of blocking on input: the framework persists the state and kickoff() returns the pending object."""

    def request_feedback(self, context, flow):
        raise HumanFeedbackPending(context=context)


class Spike(Flow[State]):
    _model: object = PrivateAttr(default=None)

    @start()
    def get(self):
        self.state.events = retrieve(self.state.question)

    @listen(get)
    def answer(self):
        self.state.draft = write_draft(self._model, self.state.question, self.state.events)

    @router(or_(answer, "repair"))
    def verify_step(self):
        self.state.violations = check(self.state.draft, self.state.events)
        if self.state.violations:
            return "use_fallback" if self.state.repaired else "needs_repair"
        return "needs_human" if needs_confirmation(self.state.draft) else "done"

    @listen("needs_repair")
    def repair(self):
        self.state.draft = write_draft(self._model, self.state.question, self.state.events, self.state.violations)
        self.state.repaired = True

    @listen("use_fallback")
    def safe(self):
        self.state.draft = fallback(self.state.question)
        self.state.failed = True

    @listen("needs_human")
    @human_feedback(message="Confirm the correction?", provider=PauseForHuman())
    def confirm(self):
        return self.state.draft

    @listen(confirm)
    def decided(self, result):
        self.state.human = "confirmed" if result.feedback.strip() == "approve" else "rejected"


def run(name):
    question, drafts, human = SCENARIOS[name]
    model = StubModel(drafts)
    store = SQLiteFlowPersistence(str(Path(tempfile.mkdtemp()) / "flows.db"))
    flow = Spike(persistence=store)
    flow._model = model
    out = flow.kickoff(inputs={"question": question})
    if isinstance(out, HumanFeedbackPending):  # paused for the human: restore the flow from its saved state and resume with the decision
        flow = Spike.from_pending(flow.state.id, store)
        flow._model = model
        flow.resume("approve" if human else "reject")
    s = flow.state
    return summary(s.draft, repaired=s.repaired, failed=s.failed, human=s.human, model_calls=model.calls)
