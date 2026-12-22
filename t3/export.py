"""Build one trace with separate model histories for a verified T3 thread tree."""

from __future__ import annotations

import subprocess
from collections import defaultdict
from pathlib import Path

from judgment_core import flush, optin, redact, spans
from judgment_core.assemble import turn_key
from t3 import providers
from t3.store import Link, Turn, Unavailable, milliseconds


def field(span: dict, name: str) -> str:
    return next((attr["value"].get("stringValue", "") for attr in span["attributes"] if attr["key"] == name), "")


def customer_user(creds: dict) -> str:
    if creds.get("JUDGMENT_CUSTOMER_USER_ID"):
        return creds["JUDGMENT_CUSTOMER_USER_ID"]
    try:
        result = subprocess.run(["git", "config", "--global", "user.email"], capture_output=True, text=True, timeout=3)
    except (OSError, subprocess.TimeoutExpired):
        return ""
    return result.stdout.strip() if result.returncode == 0 else ""


def trace_spans(payload: dict) -> list[dict]:
    return payload["resourceSpans"][0]["scopeSpans"][0]["spans"]


def _host_span(group: list[dict], name: str, identity: str, start: str, end: str, status: str) -> dict:
    # T3 can report an event without a native tool ID. Do not count a second tool or model.
    root = group[-1]
    span = spans._span(
        trace_id=root["traceId"], span_id=spans._ident(16, root["traceId"], name, identity),
        parent=root["spanId"], name=name, start_ms=milliseconds(start), end_ms=milliseconds(end),
        attributes=spans._attrs([
            ("judgment.span_kind", "span"), ("judgment.session_id", field(root, "judgment.session_id")),
            ("gen_ai.conversation.id", field(root, "gen_ai.conversation.id")),
            ("judgment.customer_user_id", field(root, "judgment.customer_user_id")),
            ("judgment.input", identity), ("judgment.output", status),
        ]),
    )
    group.insert(-1, span)
    spans._contain(group)
    return span


def _link(link: Link, parent: list[dict], children: list[list[dict]]) -> None:
    task = spans._ident(32, "t3-task", link.task) if link.task else None
    message = spans._ident(32, "t3-message", link.message) if link.message else None
    matches = [s for s in parent if link.call_id and field(s, "gen_ai.tool.call.id") == link.call_id]
    if len(matches) > 1:
        raise Unavailable("Two tools refer to the same T3 launch.")
    if matches:
        invocation = matches[0]
    else:
        name = "T3 send" if message else "T3 delegation"
        invocation = _host_span(parent, name, message or task, link.start, link.end, link.status)
    source = next(s for s in parent if s["spanId"] == invocation["parentSpanId"])
    target = children[0][-1]
    if link.target_turn:
        # A steer arrives inside an existing turn. Its root still belongs to the original launch.
        target = _host_span(children[0], "T3 message", message, link.received_at, link.received_at, link.transport)
    if field(invocation, "judgment.link.target_span_id") or field(target, "judgment.link.source_span_id"):
        raise Unavailable("A T3 span has conflicting links.")
    invocation["attributes"].extend(spans._attrs([
        ("judgment.link.target_trace_id", target["traceId"]), ("judgment.link.target_span_id", target["spanId"]),
        ("agent.t3.task_id", task), ("agent.t3.task_status", link.status if task else None),
        ("agent.t3.completion_delivery", link.delivery), ("agent.t3.message_id", message),
        ("agent.t3.delivery", link.transport),
    ]))
    target["attributes"].extend(spans._attrs([
        ("judgment.link.source_trace_id", invocation["traceId"]), ("judgment.link.source_span_id", invocation["spanId"]),
        ("agent.t3.message_id", message), ("agent.t3.sender_agent_id", field(source, "judgment.agent_id") if message else None),
    ]))
    if not message:
        for group in children:
            group[-1]["attributes"].extend(spans._attrs([
                ("judgment.parent_agent_id", field(source, "judgment.agent_id")), ("agent.t3.task_id", task),
            ]))


def _connect(turns: dict[Turn, dict], links: list[Link]) -> None:
    by_turn = {turn.provider_turn: trace_spans(payload) for turn, payload in turns.items()}
    for link in links:
        parent = by_turn.get(link.provider_turn)
        children = [t for t in turns if t.thread == link.child]
        if link.message:
            children = [t for t in children if t.run == link.child_run and
                        (not link.target_turn or t.provider_turn == link.target_turn)]
        if not parent or not children or (link.child_run and children[0].run != link.child_run):
            raise Unavailable("T3 could not verify both ends of a link.")
        _link(link, parent, [by_turn[turn.provider_turn] for turn in children])


def _attribute_calls(group: list[dict]) -> None:
    # Trajectory Store takes attributes from the model call, without its ancestors.
    turn_keys = {"agent.harness", "agent.t3.thread_id", "agent.t3.run_id", "agent.t3.attempt", "agent.t3.task_id"}
    agent_keys = {"judgment.agent_id", "judgment.parent_agent_id", "agent.t3.message_id", "agent.t3.sender_agent_id"}
    turn = [a for a in group[-1]["attributes"] if a["key"] in turn_keys]
    agents = {s["spanId"]: s for s in group if field(s, "judgment.span_kind") == "agent"}
    for span in group:
        if field(span, "judgment.span_kind") == "llm":
            owner = agents[span["parentSpanId"]]
            span["attributes"].extend(turn)
            span["attributes"].extend(a for a in owner["attributes"] if a["key"] in agent_keys)


def thread_trace(turns: dict[Turn, dict], pending: set[Turn]) -> dict:
    """Send new turns and refresh only the host span when a thread resumes."""
    first = next(iter(turns))
    payload = turns[first]
    groups = {turn: trace_spans(body) for turn, body in turns.items()}
    coordinator = [group[-1] for turn, group in groups.items() if turn.thread == first.thread]
    root = coordinator[0]
    trace_id = root["traceId"]
    host = spans._span(
        trace_id=trace_id, span_id=spans._ident(16, trace_id, "host"), parent=None, name="T3 Code",
        start_ms=min(milliseconds(turn.start) for turn in turns),
        end_ms=max(milliseconds(turn.end) for turn in turns),
        attributes=spans._attrs([
            ("judgment.span_kind", "span"), ("judgment.session_id", field(root, "judgment.session_id")),
            ("judgment.customer_user_id", field(root, "judgment.customer_user_id")),
            ("judgment.input", field(root, "judgment.input")),
            ("judgment.output", field(coordinator[-1], "judgment.output")),
            ("judgment.update_id", len(turns)),
        ]),
    )
    # T3 can finish a launch before the child returns. Keep the actual tool and agent intervals.
    for turn, group in groups.items():
        group[-1]["parentSpanId"] = host["spanId"]
        if turn in pending:
            _attribute_calls(group)
    spans._contain([group[-1] for group in groups.values()] + [host])
    for attr in payload["resourceSpans"][0]["resource"]["attributes"]:
        if attr["key"] in ("service.name", "agent.harness"):
            attr["value"]["stringValue"] = "t3-code"
    trace_spans(payload)[:] = [s for turn, group in groups.items() if turn in pending for s in group] + [host]
    return payload


def check_sessions(cwd: Path, turns: list[Turn], config: dict) -> None:
    for worktree in {t.worktree for t in turns if t.worktree}:
        if optin.load_project(worktree / ".judgment/tracing.json") != config:
            raise Unavailable("A T3 worktree needs the same explicit tracing settings as the project.")
    if any(optin.read_session_mode(cwd, sid, config["sessionDefault"]) != "on" for sid in {t.session for t in turns}):
        raise Unavailable("Tracing is off for a provider session in this tree.")


def build(home: Path, cwd: Path, session: str, turns: list[Turn], links: list[Link],
          config: dict, creds: dict, user: str) -> dict[Turn, dict]:
    """Keep native conversation and span IDs. Conversation View selects calls by trace ID."""
    trace_id = spans._ident(32, "t3-trace", session)
    capture = config["capture"]
    rules = redact.ruleset(config)
    if rules.error:
        raise Unavailable("The project has invalid redaction rules.")
    check_sessions(cwd, turns, config)
    if not user.isprintable():
        user = ""
    secrets = redact.env_secrets(api_key=creds.get("JUDGMENT_API_KEY", ""))
    index = {}
    history = defaultdict(dict)
    result = {}
    for turn in turns:
        events = providers.events(home, turn, turn.worktree or cwd, None if capture == "full" else rules, links)
        missing = {e["response_id"] for e in events if e.get("is_error") and e.get("response_id") and "output" not in e}
        key = turn_key(events[0])
        if key in index:
            raise Unavailable("More than one T3 turn refers to the same native turn.")
        events[0].update(customer_user_id=user, environment=config["environment"])
        events = flush._replayable(index, key, session, events)
        if capture == "metadata":
            events = [redact.metadata_event(event, rules, secrets) for event in events]
        elif capture == "sanitized":
            events = redact.redact_events(events, rules, secrets)
        elif user:
            events[0]["customer_user_id"] = redact.redact_event({"customer_user_id": user}, rules, secrets).get("customer_user_id", "")
        audit = redact.turn_redaction(events) if capture != "full" else None
        past = history[turn.driver, turn.session]
        built = spans.build_request(events, history=past.get(""), agent_history=past, redaction=audit)
        if not built:
            raise Unavailable("The native turn has no usable spans.")
        index[key] = {"dest": session, "replay": "none" if capture == "metadata" else "transcript",
                      "hidden_calls": redact.hidden_calls(events)}
        if capture != "metadata" and built.messages:
            additions = built.messages if isinstance(built.messages, dict) else {"": built.messages}
            for agent, messages in additions.items():
                past.setdefault(agent, []).extend(messages)
        group = trace_spans(built.payload)
        for span in group:
            span["traceId"] = trace_id
            if field(span, "gen_ai.response.id") in missing:
                # A missing response has no output item. An empty assistant message changes the next call's history.
                span["attributes"] = [a for a in span["attributes"] if a["key"] != "judgment.output"]
                span["status"]["message"] = "Codex recorded token usage without a reply for this attempt."
                span["attributes"].append(spans._attr("error.type", "IncompleteResponse"))
            for attr in span["attributes"]:
                if attr["key"] == "judgment.session_id":
                    attr["value"]["stringValue"] = session
        group[-1]["attributes"].extend(spans._attrs([
            ("agent.harness", events[0]["harness"]),
            ("agent.t3.thread_id", spans._ident(32, "t3-thread", turn.thread)),
            ("agent.t3.run_id", spans._ident(32, "t3-run", turn.run)),
            ("agent.t3.attempt", turn.attempt),
        ]))
        result[turn] = built.payload
    _connect(result, links)
    return result
