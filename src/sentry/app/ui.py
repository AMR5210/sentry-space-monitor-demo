"""Streamlit UI for Sentry.

    streamlit run src/sentry/app/ui.py

Chat (follow-ups keep their session; example questions under the input), Alerts (simulate a new event and watch the alert branch decide, with the reason built by code shown apart from the model's
words), Corrections (pending, confirm, delete, with a message after every action), and a "Tool trace" expander under every answer. The page and its defaults are driven by sentry.app.runtime
(SENTRY_UI_* environment variables; with the claude_cli provider the page runs the evaluated setup, arm adaptive and planner prompt plan_v2, and the sidebar says which setup is running).
While a request runs a status line stays in view and counts the seconds. "Acting as" (owner or staff) is at the top of the page, with a one-click "Switch to staff" / "Switch to owner" button on the same line.
Alerts only ever write to a local outbox; nothing is sent anywhere. The "stub" provider is a rule-based stand-in, not a language model. The "replay" provider (the hosted demo,
`streamlit_app.py`, see src/sentry/app/replay.py) answers from recordings of real runs: the sidebar and the top of the page say REPLAY MODE and every answer says where it came from.
Small talk ("hi", thanks, "who are you") is answered by code before the graph (src/sentry/app/smalltalk.py): no model call, nothing stored in session memory. An answer is laid out as the model's
summary, one sentence per line, then "Events behind this answer": the events it cites, looked up by id in the log, by day, each with a time button that opens a placeholder clip (no video is
connected; src/sentry/app/answer_view.py has the rules, scripts/make_placeholder_clip.py makes the clip). The stored message text is the model's, unchanged: only how it is shown differs.
A question in the link (`?q=...`, sent by the landing page in landing/) is asked once when the page opens, exactly like a typed one, and then removed from the address bar.
"""
from __future__ import annotations

import os
import re
import uuid

import streamlit as st

from sentry.app import answer_view as av
from sentry.app import replay as replay_mod
from sentry.app import smalltalk
from sentry.app.roles import PermissionDenied, can
from sentry.app.runtime import (EXAMPLE_QUESTIONS, PRESETS, ROLE_LINE, Runtime, UiConfig, config_from_env, correction_message, follow_up_question, status_text,
                                trace_rows, wait_with_updates)
from sentry.memory import ROLES

SPINNER_TEXT = "Working..."  # the status line (top of the window, and the sidebar) carries the typical time and the seconds so far
ROLE_HELP = ("owner: everything. staff: can ask, propose a correction (it stays pending) and simulate an event, but cannot confirm, delete or reject a correction. "
             "A demo only: nothing verifies who you are.")
ARM_OPTIONS = ["adaptive", "react", "fixed"]
ARM_HELP = ("adaptive: rules choose the path per question (the evaluated setup); react: a model chooses the tool calls; fixed: one search over the resolved window")
BANNER_STYLE = ("position:fixed;top:3.4rem;left:50%;transform:translateX(-50%);z-index:1000000;padding:0.45rem 1rem;border-radius:0.5rem;background:#1f6feb;color:#ffffff;"
                "font-size:0.95rem;box-shadow:0 2px 10px rgba(0,0,0,0.35);max-width:90vw")


@st.cache_resource(show_spinner="Starting the tool servers and the model clients ...", max_entries=40, ttl=3600)  # replay mode makes one Runtime per browser session: keep few, and let old ones go
def get_runtime(key: tuple, cfg: UiConfig) -> Runtime:
    return Runtime(cfg)


def run_with_status(rt: Runtime, action: str, fn):
    """Run a slow call (a model answer, an alert, a resume) while a status line stays in view: a fixed banner at the top of the window and a copy in the sidebar, updated every second, quoting the
    typical time of this action for the provider in use (read once, before the call). Returns (result, seconds).
    `fn` runs in a worker thread, so it must not touch st.session_state; read what it needs before the call."""
    banner, side = st.empty(), st.sidebar.empty()
    typical, provider = rt.typical(action), rt.cfg.provider

    def update(elapsed: float) -> None:
        text = status_text(elapsed, action, typical, provider)
        banner.markdown(f'<div style="{BANNER_STYLE}">{text}</div>', unsafe_allow_html=True)
        side.info(text)

    try:
        with st.spinner(SPINNER_TEXT):
            return wait_with_updates(fn, update)
    finally:
        banner.empty()
        side.empty()


def flash(anchor: str, text: str) -> None:
    """A success message for the next run of the page, shown where `anchor` is rendered: beside the button that was pressed (see show_flash)."""
    st.session_state["flash"] = {"anchor": anchor, "text": text}


def show_flash(anchor: str) -> None:
    """Render the pending message if it belongs to this place, once. Anchors: "propose" (under the form's button), "row:<id>" (inside that correction's row), "gone:<n>" (where the deleted
    row n was), "chat" (where the pending correction's buttons were)."""
    pending = st.session_state.get("flash")
    if pending and pending["anchor"] == anchor:
        st.success(pending["text"])
        if anchor == "propose":
            # The new row is added ABOVE the form, so a Propose click moves the form (and the message under its button) down by one row: with a row already listed the message can land below the fold
            # (measured: 129 px lower, y 718 in a 676 px pane). A toast is fixed to the screen, wherever the page is scrolled, and shows the same words for ten seconds; the message under the button stays.
            st.toast(pending["text"], duration="long")
        del st.session_state["flash"]


def switch_role() -> None:
    """The button beside "Acting as": the other role, in one click. It is a callback, so it runs before the next run builds the selector and may set the selector's value; the page then audits the change
    (`role_change`) exactly as it does when the box is used."""
    st.session_state["role"] = "staff" if st.session_state.get("role", "owner") == "owner" else "owner"


def md_escape(text: str) -> str:
    return re.sub(r"([\\`*_{}\[\]<>#|~])", r"\\\1", str(text))


def render_trace(rows: list[dict], flags: dict | None = None, window: str | None = None) -> None:
    with st.expander("Tool trace"):
        if window:
            st.caption(f"Window: {window}")
        if flags:
            st.caption(", ".join(f"{k}: {v}" for k, v in flags.items() if v) or "no repair, no limit hit")
        st.dataframe(rows, width="stretch", hide_index=True)


def message_from(result, *, note: str = "", seconds: float | None = None) -> dict:
    final = result.final
    return {"role": "assistant", "text": (final["text"] if final else "No answer was produced.") + note, "trace": trace_rows(result),
            "flags": final["flags"] if final else None, "window": result.state.get("window_rule"), "seconds": seconds,
            "cited": list(final.get("cited_ids") or []) if final else [], "replay": result.state.get("replay"),
            "evidence": list(((final.get("answer") or {}).get("evidence")) or []) if final else []}  # the answer's own evidence list: the page drops the run-on line made from it, the text keeps it


def render_clip(when) -> None:
    """The placeholder clip, started at the position derived from the event's clock time. No network: the file is in data/replay."""
    kind, data = av.load_clip()
    if kind == "video":
        st.video(data, format="video/mp4", start_time=av.clip_offset(when))
    elif kind == "image":
        st.image(data)  # the fallback when no H.264 encoder was available to make the clip
    else:
        st.caption("The placeholder clip file is not in this checkout (data/replay/placeholder_clip.mp4).")


def render_event_row(r: av.EventRow, key: str) -> None:
    """One cited event: a time button (one st.popover, never nested, with a hover tooltip), the description, a label chip and the confidence. The popover holds the event, a banner that no video is
    connected, and the placeholder clip."""
    button, text = st.columns([2, 11], vertical_alignment="center")  # a long description wraps beside its button; on a phone Streamlit stacks the two (the button, then the text)
    with button:
        with st.popover(f"{r.time:%H:%M}", help=av.tooltip(r.time), key=f"clip_{key}_{r.id}"):
            st.markdown(f"**{md_escape(r.id)}** at {r.time:%H:%M}, {av.day_heading(r.time.date())}")
            st.markdown(md_escape(r.description))
            st.warning(av.BANNER)
            st.caption(av.clip_note(r.time))
            render_clip(r.time)
    # the log's own words (escaped: a description can hold sign text), the label chip and the confidence in ONE element, so a long description wraps inside it instead of pushing the chip and the
    # confidence onto lines of their own (the chip is a markdown badge, what st.badge draws)
    text.markdown(f"{md_escape(r.description)} :{av.chip_color(r.label)}-badge[{r.label}] :gray[confidence {r.confidence:.2f}]")


def render_events(rows: list[av.EventRow], key: str) -> None:
    """"Events behind this answer": the rows grouped by day; a day with more than 8 rows is collapsed into an expander. `key` keeps the widgets of one answer apart from another's."""
    if not rows:
        return
    st.markdown(f"**{av.EVENTS_HEADING}**")
    for day, group in av.group_by_day(rows):
        if day is None:
            for r in group:
                st.caption(f"{r.id}: not found in the log")
        elif av.collapsed(len(group)):
            with st.expander(f"{av.day_heading(day)}: {av.event_count(len(group))}"):
                for r in group:
                    render_event_row(r, key)
        else:
            st.markdown(f"**{av.day_heading(day)}**")
            for r in group:
                render_event_row(r, key)


def show_messages(messages: list[dict], rt: Runtime) -> str | None:
    """Every message of the chat. An answer is the model's summary one sentence per line, then (in the last real answer) the follow-up button that names its first cited event, then the events behind it;
    the stored text is not changed. Returns the question of a button clicked in the chat (the follow-up, or an example under a small-talk reply, which only the last message offers), else None."""
    clicked, lookup = None, None
    last_real = max((i for i, m in enumerate(messages) if m["role"] == "assistant" and not m.get("smalltalk")), default=None)  # a "thanks" in between keeps the follow-up button of the last real answer
    replay = rt.replay_manifest is not None  # in replay mode the recorded follow-ups are the example buttons: a button for an event nothing recorded would only say the model is off
    for i, m in enumerate(messages):
        with st.chat_message(m["role"]):
            if m["role"] == "assistant":
                st.markdown(av.summary_markdown(av.strip_evidence(m["text"], m.get("evidence"))))
            else:
                st.markdown(m["text"])
            if i == last_real and not replay:  # directly under the summary, above the events behind it, so it is on the first screen even after a 14-event answer; it names the first event the answer cited
                named = follow_up_question(m.get("cited"))
                if named and st.button(named, key="example_follow_up"):
                    clicked = named
            if m.get("cited"):
                lookup = lookup or av.event_lookup(rt.cfg.events_path, rt.live_events(), rt.cfg.space_id)
                render_events(av.rows_for(m["cited"], lookup), key=f"m{i}")
            if m.get("smalltalk"):
                if i == len(messages) - 1:
                    with st.container(horizontal=True):
                        for j, text in enumerate(m.get("examples") or []):
                            if st.button(text, key=f"smalltalk_{i}_{j}", wrap=True):  # a long question wraps in the button instead of being cut off on a phone
                                clicked = text
                st.caption(smalltalk.CAPTION)  # answered by code: no model call, no seconds, no tool trace
            elif m.get("replay"):
                st.caption(m["replay"]["label"])  # replay mode: where the answer came from (a recording, a guard, or nothing); the replay is instant, so no "Answered in"
            elif m.get("seconds") is not None:
                st.caption(f"Answered in {m['seconds']:.1f} s")
            if m.get("trace"):
                render_trace(m["trace"], m.get("flags"), m.get("window"))
    return clicked


def chat_tab(rt: Runtime, role: str) -> None:
    ss = st.session_state
    ss.setdefault("messages", [])
    ss.setdefault("session_id", uuid.uuid4().hex[:8])
    ss.setdefault("pending", None)
    replay = rt.replay_manifest is not None
    if replay:
        st.caption(f"Replay mode: pick a recorded question below (after the first Saturday answer the follow-up button appears), or type anything else: it will say the live model is off. "
                   f"App clock: {rt.cfg.now.replace('T', ' ')[:16]} (the end of the synthetic log).")
    else:
        st.caption(f"Ask about what the camera recorded. App clock: {rt.cfg.now.replace('T', ' ')[:16]} (the end of the synthetic log). Follow-ups such as "
                   "\"Tell me more about E0824\" reuse the previous window.")
    bubble_click = show_messages(ss.messages, rt)  # an example button under a small-talk reply
    pending = ss.pending
    if pending:
        c = pending["correction"]
        st.warning(f"Pending correction {c['id']}: events matching \"{c['pattern']}\" ({c['role']}, {c['schedule']}) are routine. It has no effect until you confirm it.")
        decision = None
        if can(role, "confirm"):
            left, right, _ = st.columns([1, 1, 4])
            if left.button("Confirm correction", key="confirm_pending"):
                decision = True
            if right.button("Reject", key="reject_pending"):
                decision = False
        else:
            st.info("Only the owner can confirm or reject this correction.")
        if decision is not None:
            thread_id, sid = pending["thread_id"], ss.session_id
            try:
                done, _ = run_with_status(rt, "resume", lambda: rt.resume(thread_id, decision, role=role, session_id=sid))
            except PermissionDenied as exc:
                st.error(str(exc))
            else:
                ss.pending = None
                ss.messages.append(message_from(done))
                flash("chat", correction_message("confirmed" if decision else "rejected", c["id"]))
                st.rerun()
    show_flash("chat")  # where the pending correction's buttons were
    typed = st.chat_input("Ask one of the recorded questions, or anything else" if replay else "Ask a question, for example: What happened on Monday, October 19th?")
    clicked = bubble_click
    examples = [(f"example_{i}", text) for i, text in enumerate(EXAMPLE_QUESTIONS)]  # the follow-up button that names an event is in the last answer (show_messages), not here
    if replay:  # the recorded questions (the follow-ups among them are the recorded ones); a button for an event nothing recorded would only say the model is off
        examples = [(f"example_{i}", text) for i, text in enumerate(rt.replay_examples())]
    st.caption("Or try an example:")
    with st.container(horizontal=True):
        for key, text in examples:
            if st.button(text, key=key):
                clicked = text
    linked = None
    if not ss.get("link_question_read"):  # a question handed over in the link (?q=..., the landing page's "Ask"): read once per browser session and asked like a typed one
        ss.link_question_read = True
        linked = (st.query_params.get("q") or "").strip() or None
        st.query_params.pop("q", None)  # out of the address bar, so a reload does not ask it again
    question = typed or clicked or linked
    if question:
        ss.messages.append({"role": "user", "text": question})
        thread_id, sid = uuid.uuid4().hex[:10], ss.session_id
        talk = smalltalk.classify(question)
        if talk is not None and talk.rest is None:  # small talk: answered here by code. No model call, no tool call, not stored in session memory, not counted in the typical wait.
            ss.messages.append({"role": "assistant", "text": smalltalk.reply(talk.kind, replay), "smalltalk": talk.kind,
                                "examples": smalltalk.examples(rt.replay_manifest.pinned_questions() if replay else None)})
            rt.audit.append("smalltalk", role=role, session_id=sid, args={"kind": talk.kind})  # the kind only, never the text
            st.rerun()
            return
        asked = talk.rest if talk is not None else question  # a greeting in front of a real question: the graph gets the rest, unchanged
        try:
            result, seconds = run_with_status(rt, "ask", lambda: rt.ask(asked, sid, thread_id, role=role))
        except Exception as exc:  # noqa: BLE001 - show the failure instead of a stack trace
            ss.messages.append({"role": "assistant", "text": f"The request failed: {exc}"})
            st.rerun()
            return
        if result.interrupted:
            ss.pending = {"thread_id": thread_id, "correction": result.interrupt["correction"]}
            ss.messages.append({"role": "assistant", "text": "I can record that correction, but it has no effect until the owner confirms it below.",
                                "trace": trace_rows(result), "window": result.state.get("window_rule"), "seconds": seconds})
        else:
            ss.messages.append(message_from(result, seconds=seconds))
        st.rerun()


def alerts_tab(rt: Runtime, role: str) -> None:
    st.caption("Simulate a new camera event and watch the alert branch decide. A notification is only a line in the local outbox below.")
    sid = st.session_state.setdefault("session_id", uuid.uuid4().hex[:8])
    presets = rt.alert_presets()  # the page's own PRESETS; in replay mode the events a recording exists for
    preset = st.selectbox("Event to simulate", list(presets), key="preset")
    label, text, confidence, recorded = presets[preset]
    description = st.text_area("Description", value=text, key=f"desc_{preset}")
    labels = ["routine", "notable", "alert-worthy"]
    chosen = st.selectbox("Label", labels, index=labels.index(label), key=f"label_{preset}")
    if st.button("Simulate new event and run the alert branch", key="simulate"):
        use_recorded = recorded if (recorded and description == text and chosen == label) else None  # an edited event has no recording: it gets the fixed sentence
        queued_before = len(rt.outbox_view())  # the outbox lines that exist before this alert: the lines after them are the ones it queues
        event = rt.simulate_event(chosen, description, confidence, role=role, session_id=sid, recorded=use_recorded)
        try:
            result, seconds = run_with_status(rt, "alert", lambda: rt.alert(event, role=role, session_id=sid))
            st.session_state.last_alert = {"event": event.model_dump(mode="json"), "final": result.final, "notified": result.state.get("notified"),
                                           "trace": trace_rows(result), "flags": result.final["flags"] if result.final else None, "seconds": seconds,
                                           "reason": rt.alert_reason(result), "replay": result.state.get("replay"), "outbox_start": queued_before}
        except Exception as exc:  # noqa: BLE001
            st.session_state.last_alert = {"event": event.model_dump(mode="json"), "error": str(exc), "outbox_start": queued_before}
    last = st.session_state.get("last_alert")
    outbox = rt.outbox_view()
    start = min(last.get("outbox_start", len(outbox)), len(outbox)) if last else len(outbox)  # this alert's own lines are outbox[start:]; everything before is the earlier history
    if last:
        event = last["event"]
        event_line = f"**New event {event['id']}** at {event['timestamp'][11:16]} ({event['label']}): {event['description']}"
        if last.get("error"):
            st.markdown(event_line)
            st.error(f"The alert branch failed: {last['error']}")
        elif (last.get("replay") or {}).get("mode") == "unmatched":
            st.markdown(event_line)
            st.info(last["replay"]["label"])  # replay mode and no recording for this event: no decision was made
        else:
            decision = (last["notified"] or {}).get("decision", "none")
            final = last["final"]
            body = av.strip_evidence(final["text"], (final.get("answer") or {}).get("evidence")) if final else ""  # the model's words as the chat shows them: no run-on Evidence line
            st.markdown("**The decision and the wording**")  # the decision and the line it queued come first, directly under the button: that is what the owner came to see
            summary = f"Decision: {decision}. {av.summary_markdown(body)}"
            if decision == "notify":
                st.success(summary)
            else:
                st.info(summary)
            if outbox[start:]:
                st.caption("Queued in the owner outbox by this alert:")
                st.table(outbox[start:])
            else:
                st.caption("Nothing was queued in the owner outbox for this event.")
            if last.get("replay"):
                st.caption(last["replay"]["label"])
            elif last.get("seconds") is not None:
                st.caption(f"Answered in {last['seconds']:.1f} s")
            st.markdown(event_line)
            if last.get("reason"):
                st.markdown("**Why (built by code from the label, the owner rules and the corrections; not the model's words)**")
                st.markdown("\n".join(f"- {line}" for line in last["reason"]))
            ids = [event["id"], *[c for c in ((final or {}).get("cited_ids") or []) if c != event["id"]]]  # the alert event itself, then anything else the answer cites
            render_events(av.rows_for(ids, av.event_lookup(rt.cfg.events_path, rt.live_events(), rt.cfg.space_id)), key=f"alert_{event['id']}")  # the same view as in the chat
            render_trace(last["trace"], last["flags"])
    history = outbox[:start]  # the earlier lines, kept below in a collapsed expander (all of them when no alert has run in this session)
    if history:
        with st.expander(f"Owner outbox: earlier lines ({len(history)})" if last else f"Owner outbox ({len(history)} line{'' if len(history) == 1 else 's'})"):
            st.table(history)
    elif not outbox and not last:
        st.caption("Empty: nothing has been queued.")  # a plain if/elif: a bare conditional expression would be printed by Streamlit's magic


def corrections_tab(rt: Runtime, role: str) -> None:
    sid = st.session_state.setdefault("session_id", uuid.uuid4().hex[:8])
    owner = can(role, "confirm")
    st.caption("Owner corrections for this space. The model can only propose a correction; confirming and deleting are the owner's, here." + ("" if owner else " You are using the staff role: you can propose, not confirm or delete."))
    rows = rt.corrections(role, sid)
    if not rows:
        st.info("No corrections yet.")
    for i, row in enumerate(rows):
        show_flash(f"gone:{i}")  # where a deleted row was: the pressed button went with the row, so its message takes the row's place
        with st.container(border=True):  # text on one wrapping line, buttons in a row that sizes to the labels: no column is ever narrower than its button
            st.markdown(f"**{md_escape(row['id'])}** · \"{md_escape(row['pattern'])}\" · {md_escape(row['role'])} · {md_escape(row['schedule'])} · **{md_escape(row['status'])}**")
            if not owner:
                st.caption("owner only")
                continue
            error = None
            with st.container(horizontal=True):
                if row["status"] == "pending" and st.button("Confirm", key=f"confirm_{row['id']}"):
                    done = rt.confirm(row["id"], role, sid)
                    if done.ok:
                        flash(f"row:{row['id']}", correction_message("confirmed", row["id"], done.data["correction"]["expires"]))
                        st.rerun()
                    error = done.error
                if st.button("Delete", key=f"delete_{row['id']}"):
                    done = rt.delete(row["id"], role, sid)
                    if done.ok:
                        flash(f"gone:{i}", correction_message("deleted", row["id"]))
                        st.rerun()
                    error = done.error
            show_flash(f"row:{row['id']}")  # right under this row's buttons
            if error:
                st.error(error)
    show_flash(f"gone:{len(rows)}")  # the deleted row was the last one
    with st.form("propose", clear_on_submit=True):
        st.markdown("**Propose a correction**")
        pattern = st.text_input("Words in the event description", value="cleaning supplies")
        person = st.selectbox("Role (never a name)", list(ROLES))
        when = st.text_input("When (weekday and times)", value="Saturday 06:00 to 07:00")
        submitted = st.form_submit_button("Propose (pending until confirmed)")
        show_flash("propose")  # right under the button that was pressed
        if submitted:
            result = rt.propose(pattern, person, when, actor=role, session_id=sid)
            if result.ok:
                flash("propose", correction_message("proposed", result.data["correction"]["id"]))
                st.rerun()
            st.error(result.error)


def main() -> None:
    st.set_page_config(page_title="Sentry", layout="wide")
    st.title("Sentry")
    base = config_from_env()
    arms = list(dict.fromkeys([*ARM_OPTIONS, base.arm]))
    lock = os.environ.get("SENTRY_UI_LOCK_PROVIDER") == "1"  # the hosted demo: replay only, nothing to choose
    providers = ["replay"] if lock else ["claude_cli", "stub", "replay"]
    ss = st.session_state
    sid = ss.setdefault("session_id", uuid.uuid4().hex[:8])  # a random token: the only identifier of a tester session in the audit log
    with st.sidebar:
        replay_slot = st.empty()  # filled below once the provider is known: the REPLAY MODE block sits at the top of the sidebar
        st.header("Settings")
        provider = st.selectbox("Model", providers, index=providers.index(base.provider) if base.provider in providers else 0, disabled=lock,
                                help="stub is a rule-based stand-in, not a language model; replay answers from recordings of real runs and calls no model")
        replay = provider == "replay"
        arm = st.selectbox("Planner", arms, index=arms.index(base.arm), help=ARM_HELP, disabled=replay)
        use_mcp = st.checkbox("Serve tools over MCP", value=False if replay else base.use_mcp, help="Off: the same tools are called in-process", disabled=replay)
    if replay:
        replay_slot.warning(f"**{replay_mod.SIDEBAR_TITLE}**: {replay_mod.SIDEBAR_TEXT}")
        st.info(f"**{replay_mod.SIDEBAR_TITLE}**: answers are recordings of real runs, and the live model is off in this hosted demo.")
    other = "staff" if ss.get("role", "owner") == "owner" else "owner"  # the role the button on this line switches to (read before the selector is built: the page opens as owner)
    with st.container(horizontal=True, vertical_alignment="bottom"):  # the selector and a one-click switch on one line, above the tabs: the pilot's agents had to guess which box made them Staff
        role = st.selectbox("Acting as", ["owner", "staff"], key="role", help=ROLE_HELP, width=220)
        st.button(f"Switch to {other}", key="switch_role", on_click=switch_role, help=f"Use the app as {other} instead (the same as choosing {other} in the box; nothing verifies who you are)")
    st.caption(ROLE_LINE)
    overrides = {"provider": provider, "arm": "adaptive" if replay else arm, "use_mcp": False if replay else use_mcp}
    if replay:  # one work directory and audit file per browser session: visitors do not share corrections, events or the outbox
        overrides.update(workdir=base.workdir / f"replay_{sid}", audit_path=base.workdir / f"replay_{sid}_audit.jsonl")
    cfg = config_from_env(**overrides)
    rt = get_runtime(cfg.key, cfg)
    if ss.get("audited_session") != sid:  # one audit record per browser session, and one more whenever the role changes
        rt.start_session(role, sid)
        ss.audited_session, ss.audited_role = sid, role
    elif ss.get("audited_role") != role:
        rt.audit.append("role_change", role=role, session_id=sid)
        ss.audited_role = role
    with st.sidebar:
        st.caption(f"Tool calls so far: {rt.transports() or 'none'}")
        st.caption(f"Space: {cfg.space_id}. Events: {cfg.events_path.name}")
        st.caption(rt.typical_line())
        st.caption(f"Setup: {rt.setup_line()}")
    tab_chat, tab_alerts, tab_corrections = st.tabs(["Chat", "Alerts", "Corrections"])
    with tab_chat:
        chat_tab(rt, role)
    with tab_alerts:
        alerts_tab(rt, role)
    with tab_corrections:
        corrections_tab(rt, role)
    ss.pop("flash", None)  # a message that no place showed in this run is dropped, so none lingers into a later run


main()
