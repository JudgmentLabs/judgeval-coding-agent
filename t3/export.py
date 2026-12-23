"""Build one trace with separate model histories for a verified T3 thread tree."""

from __future__ import annotations

import json
import re
import subprocess
from collections import defaultdict, deque
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, replace
from pathlib import Path

from judgment_core import __version__, flush, redact, spans
from judgment_core.assemble import turn_key
from judgment_core.messages import text_message
from t3 import antigravity, providers
from t3.store import SEND_TOOLS, STOPPED, T3_TOOLS, Link, Tree, Turn, Unavailable, milliseconds, tool_receipt


@dataclass
class LivePage:
    """Limit new request data per machine. Finish the current turn even if it exceeds the budget."""

    accepted: dict[str, bool]
    preview: bool = False
    refresh: frozenset[str] = frozenset()
    held: frozenset[str] = frozenset()
    remaining: int = 64 * 1024 * 1024


def binding(turn: Turn) -> str:
    return spans._ident(32, "t3-binding", turn.thread, turn.run, turn.provider_turn, turn.driver, turn.session, turn.native_turn)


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


class _InputPacker:
    """Store the repeated JSON prefix once per conversation, even for a single long turn."""

    def __init__(self):
        self.prefixes = {}
        self.packed_input_bytes = 0

    def pack(self, span: dict) -> None:
        if field(span, "judgment.span_kind") != "llm":
            return
        conversation = field(span, "gen_ai.conversation.id")
        for attr in span["attributes"]:
            if attr["key"] == "judgment.input":
                text = attr["value"]["stringValue"]
                prefix = self.prefixes.get(conversation)
                if prefix and text.startswith(prefix):
                    attr["value"] = {"inputSuffix": text[len(prefix):]}
                    self.packed_input_bytes += len(text.encode())
                self.prefixes[conversation] = text.removesuffix("]")
                return


def full_inputs(group: Iterable[dict]) -> Iterator[dict]:
    """Restore each input before redaction or upload. A turn always starts with a full input."""
    prefixes = {}
    for span in group:
        if field(span, "judgment.span_kind") == "llm":
            conversation = field(span, "gen_ai.conversation.id")
            for index, attr in enumerate(span["attributes"]):
                if attr["key"] != "judgment.input":
                    continue
                value = attr["value"]
                if "inputSuffix" in value:
                    text = prefixes[conversation] + value["inputSuffix"]
                    span["attributes"] = list(span["attributes"])
                    span["attributes"][index] = spans._attr("judgment.input", text)
                else:
                    text = value["stringValue"]
                prefixes[conversation] = text.removesuffix("]")
                break
        yield span


def edit_inputs(group: list[dict]) -> Iterator[dict]:
    # A replacement can change the prefix. Keep the original and the new prefix separate.
    packer = _InputPacker()
    for span in full_inputs(group):
        yield span
        packer.pack(span)


def _host_span(group: list[dict], name: str, identity: str, start: str, end: str, status: str,
               source: dict | None = None) -> dict:
    # T3 can report an event without a native tool ID. Do not count a second tool or model.
    root = source or group[-1]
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


def _native_results(output, wrapped: bool) -> Iterator[dict]:
    if isinstance(output, str):
        output = re.sub(r"^(?:Script completed\n)?Wall time:? [0-9.]+ seconds\nOutput:\n", "", output)
    if not wrapped or not isinstance(output, str):
        yield tool_receipt(output)
        return
    # Codex can join adjacent text blocks without a separator. Read complete JSON values only.
    decoder = json.JSONDecoder()
    start = re.compile(r"[\[{]")
    position = 0
    while match := start.search(output, position):
        try:
            value, position = decoder.raw_decode(output, match.start())
        except json.JSONDecodeError as exc:
            # Labels such as "[send]" are not receipts. Do not rescan a rejected JSON prefix.
            position = max(match.end(), exc.pos)
            continue
        except (ValueError, RecursionError):
            break
        for item in value if isinstance(value, list) else [value]:
            if isinstance(item, dict):
                yield tool_receipt(item)


def _native_receipts(events: list[dict], turn: Turn, links: list[Link]) -> dict:
    # A strong T3 ID can name a command inside a wrapper. Verify the native owner before redaction.
    own = [link for link in links if link.provider_turn == turn.provider_turn]
    if not own:
        return {}
    tools = [e for e in events if e["event"] == "tool" and not e.get("is_error")]
    bound = {e["tool_call_id"] for e in tools if e.get("tool_call_id")}
    missing = [link for link in own if link.call_id not in bound]
    if not missing:
        return {}
    codex_helpers = turn.driver == "codex" and any(e.get("agent_id") for e in tools)
    scripts = {(e.get("agent_id"), e["tool_call_id"]): e for e in tools
               if e.get("tool_name") == "exec" and e.get("tool_call_id")}
    candidates = defaultdict(list)
    unverified = set()
    for event in tools:
        tool = event.get("tool_name")
        name = T3_TOOLS.get(tool, tool)
        if name == "tool_call" and tool in T3_TOOLS and isinstance(event.get("tool_input"), dict):
            name = event["tool_input"].get("name")
        wrapped = codex_helpers and name in ("exec", "wait")
        if not wrapped and name not in ("delegate_task", *SEND_TOOLS):
            continue
        if wrapped:
            # A wait can collect a receipt after the T3 command ends. Use its original script's start.
            script = scripts.get((event.get("agent_id"), event.get("exec_call_id")))
            if script:
                event = dict(event, start_ts=script.get("start_ts", script["ts"]))
            if event.get("agent_id"):
                start = event.get("start_ts", event["ts"])
                end = event.get("end_ts", event["ts"])
                # An interrupted launch can leave a task without a completed T3 command.
                # In that case, only a matching receipt implicates the helper.
                unverified.update(link for link in missing
                                  if not link.inferred_launch and (not link.end or start <= milliseconds(link.end))
                                  and (not link.start or end >= milliseconds(link.start)))
        output = event.get("tool_output")
        if turn.driver == "antigravity" and isinstance(output, str):
            output = antigravity.result_body(output)
        for result in _native_results(output, wrapped):
            if wrapped:
                name = "t3_thread_send" if result.get("messageId") else "delegate_task"
            for link in missing:
                if wrapped:
                    # An unrelated command is not evidence. A later status query can echo the task ID.
                    if link.message:
                        if result.get("messageId") != link.message:
                            continue
                    elif not link.task or result.get("taskId") != link.task:
                        continue
                    if link.end and event.get("start_ts", event["ts"]) > milliseconds(link.end):
                        continue
                    if not link.message and not (result.get("childThreadId") or result.get("remoteChild")):
                        if event.get("agent_id"):
                            unverified.add(link)
                        continue
                if link.matches_receipt(name, result):
                    candidates[link].append((event, wrapped))
                    break
                if not wrapped and event.get("agent_id") and not result and bool(link.message) == (name in SEND_TOOLS):
                    unverified.add(link)
    calls = {}
    for link in missing:
        matches = candidates[link]
        key = delivery_id(link)
        if matches:
            # Native events are grouped by agent. An idempotent retry must not take the first caller's link.
            first, wrapped = min(matches, key=lambda m: m[0].get("start_ts", m[0]["ts"]))
            if any(e.get("agent_id") != first.get("agent_id") and
                   e.get("start_ts", e["ts"]) <= first.get("end_ts", first["ts"]) for e, _ in matches):
                calls[key] = None
            else:
                calls[key] = [first.get("tool_call_id"), first.get("agent_id") or turn.session, wrapped]
        elif link in unverified:
            calls[key] = None
    return calls


def delivery_id(link: Link) -> str:
    if link.message:
        return spans._ident(32, "t3-message", link.message)
    return spans._ident(32, "t3-task", link.task)


def _link(link: Link, parent: list[dict], children: list[list[dict]], arrival: list[dict] | None, owner: str,
          deferred: list[dict], previous: dict) -> None:
    task = spans._ident(32, "t3-task", link.task) if link.task else None
    message = spans._ident(32, "t3-message", link.message) if link.message else None
    source_turn = parent or deferred
    name = "T3 send" if message else "T3 delegation"
    verified = source_turn[-1].get("nativeReceipts", {}) if source_turn else {}
    match = verified.get(message or task, (link.call_id, None, False))
    if match is None:
        return
    call_id, agent, wrapped = match
    source = next((s for s in source_turn if agent and field(s, "judgment.agent_id") == agent
                   and field(s, "judgment.span_kind") == "agent"), None)
    if agent and not source:
        raise Unavailable("T3 cannot verify the native owner of a command.")
    matches = [s for s in source_turn if call_id and field(s, "gen_ai.tool.call.id") == call_id
               and (not source or s["parentSpanId"] == source["spanId"])]
    if len(matches) > 1:
        raise Unavailable("Two tools refer to the same T3 launch.")
    invocation = matches[0] if matches else None
    if invocation:
        source = next(s for s in source_turn if s["spanId"] == invocation["parentSpanId"])
        if field(source_turn[-1], "agent.harness") == "codex" and field(invocation, "gen_ai.tool.name") in ("exec", "wait"):
            wrapped = True
    # One wrapper can run multiple commands. Keep a separate host span for each delivery.
    if wrapped or (previous and spans._ident(16, source_turn[-1]["traceId"], name, message or task) in previous):
        invocation = None
    if not invocation and parent and link.end:
        outcome = link.transport if arrival and link.transport else link.status
        invocation = _host_span(parent, name, message or task, link.start, link.end, outcome, source)
    # An open turn has a verified session but no tool span. A deferred turn can already identify the owner.
    sender = field(source, "judgment.agent_id") if source else owner
    conversation = field(source, "gen_ai.conversation.id") if source else owner
    if not parent:
        invocation = None
    if not message:
        # A later run in the same child thread keeps the parent even if the launch was canceled.
        for group in children:
            group[-1]["attributes"].extend(spans._attrs([
                ("judgment.parent_agent_id", sender), ("agent.t3.parent_conversation_id", conversation),
            ]))
    if not arrival:
        if invocation:
            invocation["attributes"].extend(spans._attrs([("agent.t3.task_id", task), ("agent.t3.task_status", link.status)]))
        return
    target = arrival[-1]
    if link.transport == "steered":
        # A steer arrives inside an existing turn. Its root still belongs to the original launch.
        target = _host_span(arrival, "T3 message", message, link.received_at, link.received_at, link.transport)
        if not source_turn:
            # A native helper can send the message. Identify it when the source turn closes.
            sender = None
        if task and link.received_run == link.child_run:
            target["attributes"].append(spans._attr("agent.t3.task_id", task))
    if invocation:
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
        ]))
    if message:
        # Retries keep the opening message. Only one span records delivery.
        recipients = [target] if link.transport == "steered" else [group[-1] for group in children]
        for recipient in recipients:
            recipient["attributes"].extend(spans._attrs([
                ("agent.t3.message_id", message), ("agent.t3.sender_agent_id", sender),
            ]))


def connect(turns: dict[Turn, dict], tree: Tree, deferred: dict[Turn, list[dict]], sent: dict) -> None:
    bound = [turn for turn in tree.turns if turn.provider_turn]
    by_turn = {turn.provider_turn: turn for turn in bound}
    if len(by_turn) != len(bound):
        raise Unavailable("T3 reported a duplicate provider turn.")
    groups = {turn: trace_spans(payload) for turn, payload in turns.items()}
    tasks = {}
    openings = set()
    for link in tree.links:
        parent = by_turn.get(link.provider_turn)
        children = [t for t in tree.turns if t.thread == link.child]
        run = link.received_run or link.child_run
        if link.message:
            children = [t for t in children if t.run == run]
            if link.transport != "steered":
                children = [t for t in children if not t.opening_message or t.opening_message == link.message]
        arrival = next((t for t in children if t.run == run
                        and (not link.target_turn or t.provider_turn == link.target_turn)), None)
        if not parent or (link.message and not arrival and link.status not in STOPPED and link.received_run):
            raise Unavailable("T3 could not verify both ends of a link.")
        if link.message and (not link.received_run or (arrival and arrival not in groups)):
            continue
        if not link.message and arrival and (arrival != children[0] or arrival.sender_thread not in (None, parent.thread)):
            raise Unavailable("T3 could not verify the child run.")
        # A moved message keeps its source task. The destination run has its own task.
        if link.task and link.child_run:
            key = (link.child, link.child_run)
            if tasks.setdefault(key, link.task) != link.task:
                raise Unavailable("Two T3 tasks claim the same run.")
        if arrival and link.transport != "steered":
            openings.add((arrival.thread, arrival.run, arrival.opening_message))
        _link(link, groups.get(parent, []), [groups[t] for t in children if t in groups], groups.get(arrival),
              parent.session, deferred.get(parent, []), sent.get(parent, {}))
    for turn, group in groups.items():
        root = group[-1]
        root.pop("nativeReceipts", None)
        # The parent belongs to the thread. The task belongs to one run, including its retries.
        task = tasks.get((turn.thread, turn.run), turn.delegated_task)
        if turn.delegated_task and task != turn.delegated_task:
            raise Unavailable("The T3 run and its delivery refer to different tasks.")
        if task:
            root["attributes"].append(spans._attr("agent.t3.task_id", spans._ident(32, "t3-task", task)))
        # A terminal send can leave only the recipient's opening message. Never invent a source tool.
        if not turn.sender_thread or (turn.thread, turn.run, turn.opening_message) in openings:
            continue
        senders = {t.session for t in bound if t.thread == turn.sender_thread}
        if len(senders) == 1:
            root["attributes"].extend(spans._attrs([
                ("agent.t3.message_id", spans._ident(32, "t3-message", turn.opening_message)),
                ("agent.t3.sender_agent_id", senders.pop()),
            ]))


def _annotate_agents(group: list[dict], events: list[dict], session: providers.Session) -> None:
    # An explicit compaction can replace the entire context. Link the next real request to that turn.
    if session.compaction_span_id:
        for span in group:
            if span.get("parentSpanId") == group[-1]["spanId"] and field(span, "judgment.span_kind") == "llm":
                span["attributes"].append(spans._attr("agent.t3.compaction_span_id", session.compaction_span_id))
                session.compaction_span_id = None
                break
    # An idle parent has no span in this turn. Its earlier conversation still owns the child.
    parents = {e["agent_id"]: e["parent_agent_id"] for e in events
               if e["event"] == "subagent_start" and e.get("parent_agent_id")}
    agents = {field(s, "judgment.agent_id"): s for s in group if field(s, "judgment.span_kind") == "agent"}
    conversations = session.conversations
    conversations.update((agent, field(span, "gen_ai.conversation.id")) for agent, span in agents.items())
    for agent, span in agents.items():
        history = session.history.get("" if span is group[-1] else agent)
        if history and history.omitted_turns:
            span["attributes"].append(spans._attr("agent.t3.earlier_turns_omitted", history.omitted_turns))
        if history and history.omitted_messages:
            span["attributes"].append(spans._attr("agent.t3.earlier_messages_omitted", history.omitted_messages))
        if span is group[-1]:
            continue
        parent = parents.get(agent) or field(span, "judgment.parent_agent_id")
        if parent not in conversations or parent == agent:
            raise Unavailable("A native child has no verified parent conversation.")
        span["attributes"] = [a for a in span["attributes"] if a["key"] != "judgment.parent_agent_id"]
        span["attributes"].extend(spans._attrs([
            ("judgment.parent_agent_id", parent), ("agent.t3.parent_conversation_id", conversations[parent]),
        ]))


def _attribute_calls(group: list[dict]) -> None:
    # Trajectory Store takes attributes from the model call, without its ancestors.
    turn_keys = {"agent.harness", "agent.t3.environment_id", "agent.t3.thread_id", "agent.t3.run_id",
                 "agent.t3.attempt", "agent.t3.task_id"}
    agent_keys = {"judgment.agent_id", "judgment.parent_agent_id", "agent.t3.message_id",
                  "agent.t3.sender_agent_id", "agent.t3.parent_conversation_id",
                  "agent.t3.earlier_turns_omitted", "agent.t3.earlier_messages_omitted"}
    turn = [a for a in group[-1]["attributes"] if a["key"] in turn_keys]
    agents = {s["spanId"]: s for s in group if field(s, "judgment.span_kind") == "agent"}
    for span in group:
        if field(span, "judgment.span_kind") == "llm":
            owner = agents[span["parentSpanId"]]
            span["attributes"].extend(turn)
            span["attributes"].extend(a for a in owner["attributes"] if a["key"] in agent_keys)


def thread_trace(turns: dict[Turn, dict], pending: set[Turn], unchanged: set[str], *,
                 coordinator: str, active: bool, environment: str) -> dict:
    """Send new calls and refresh the spans that contain them."""
    groups = {turn: trace_spans(body) for turn, body in turns.items()}
    if len({s["spanId"] for group in groups.values() for s in group}) != sum(map(len, groups.values())):
        raise Unavailable("More than one event produced the same T3 span.")
    closed = [group[-1] for turn, group in groups.items() if turn.thread == coordinator]
    root = next(iter(groups.values()))[-1]
    trace_id = root["traceId"]
    host = spans._span(
        trace_id=trace_id, span_id=spans._ident(16, trace_id, "host"), parent=None, name="T3 Code",
        start_ms=min(milliseconds(turn.start) for turn in turns),
        end_ms=max(milliseconds(turn.end) for turn in turns),
        attributes=spans._attrs([
            ("judgment.span_kind", "span"), ("judgment.session_id", field(root, "judgment.session_id")),
            ("judgment.customer_user_id", field(root, "judgment.customer_user_id")),
            ("judgment.input", field(closed[0], "judgment.input") if closed else None),
            ("judgment.output", field(closed[-1], "judgment.output") if closed else None),
            ("agent.t3.snapshot", "partial" if active else None),
        ]),
    )
    # T3 can finish a launch before the child returns. Keep the actual tool and agent intervals.
    additions = []
    for turn, group in groups.items():
        group[-1]["parentSpanId"] = host["spanId"]
        if turn in pending:
            _attribute_calls(group)
            # A late reply can reuse the input of a call whose receipt excludes it from the upload.
            omit_models = any(s["spanId"] in unchanged and field(s, "judgment.span_kind") == "llm" for s in group)
            packer = _InputPacker()
            selected = full_inputs(s.copy() for s in group) if omit_models else group
            for span in selected:
                if span["spanId"] in unchanged:
                    continue
                if span.get("summaryOnly"):
                    raise Unavailable("A previously accepted model call has no matching receipt.")
                if omit_models:
                    packer.pack(span)
                additions.append(span)
    spans._contain([group[-1] for group in groups.values()] + [host])
    # A remote child can finish before the first local turn. Its fragment has no resource.
    resource = spans._attrs([
        ("service.name", "t3-code"), ("service.version", __version__), ("agent.harness", "t3-code"),
        ("deployment.environment.name", environment), ("telemetry.sdk.name", "judgment-tracing"),
        ("telemetry.sdk.version", __version__),
    ])
    scope = {"name": "judgment-tracing", "version": __version__}
    return {"resourceSpans": [{"resource": {"attributes": resource},
                               "scopeSpans": [{"scope": scope, "spans": additions + [host]}]}]}


def _failed_calls(events: list[dict], group: list[dict]) -> None:
    # The shared renderer can fill the last output from a previous answer. A failed request has no such reply.
    errors = defaultdict(deque)
    for event in events:
        if event["event"] == "model" and event.get("is_error"):
            errors[event.get("agent_id") or event["session_id"]].append(event)
    if not errors:
        return
    owners = {s["spanId"]: field(s, "judgment.agent_id") for s in group if field(s, "judgment.span_kind") == "agent"}
    for span in group:
        if field(span, "judgment.span_kind") != "llm" or span.get("status", {}).get("code") != 2:
            continue
        attempt = errors[owners[span["parentSpanId"]]].popleft()
        if attempt.get("output") or attempt.get("tool_calls"):
            continue
        span["attributes"] = [a for a in span["attributes"] if a["key"] != "judgment.output"]
        if attempt["harness"] == "codex" and attempt.get("response_id"):
            span["status"]["message"] = "Codex recorded token usage without a reply for this attempt."
            span["attributes"].append(spans._attr("error.type", "IncompleteResponse"))
        elif attempt["harness"] == "antigravity":
            span["status"]["message"] = "Antigravity recorded an error without a reply for this attempt."


def _envelopes(event: dict):
    for key in redact.MESSAGE_FIELDS:
        value = event.get(key)
        for message in value if isinstance(value, list) else [value]:
            if isinstance(message, dict):
                yield message
                yield from message.get("parts", ())
    yield from event.get("tool_calls") or ()
    yield from event.get("tool_results") or ()
    yield from event.get("tool_definitions") or ()


def _redact_events(events: list[dict], rules, secrets) -> list[dict]:
    # The readers build the GenAI envelopes. A literal match must only change the data inside them.
    cleaned = redact.redact_events(events, rules, secrets)
    for raw, event in zip(events, cleaned):
        if event.get("redaction_error") or not event.get("redactions"):
            continue
        for source, envelope in zip(_envelopes(raw), _envelopes(event)):
            # The shared scrubber preserves member order but can redact a key such as "arguments".
            if source.keys() != envelope.keys():
                if len(source) != len(envelope):
                    raise Unavailable("Redaction changed the T3 message structure.")
                fields = list(envelope.values())
                envelope.clear()
                envelope.update(zip(source, fields))
            for field in ("role", "type", "id"):
                if field in source:
                    envelope[field] = source[field]
    return cleaned


def build(home: Path, cwd: Path, session: str, turns: list[Turn], links: list[Link],
          config: dict, creds: dict, user: str, environment: str = "", *,
          page: LivePage | None = None, verified: frozenset[str] = frozenset()) -> tuple[dict[Turn, dict], dict[str, Path]]:
    """Keep native conversation and span IDs. Conversation View selects calls by trace ID."""
    trace_id = spans._ident(32, "t3-trace", session)
    capture = config["capture"]
    rules = redact.ruleset(config)
    if rules.error:
        raise Unavailable("The project has invalid redaction rules.")
    if not user.isprintable():
        user = ""
    secrets = redact.env_secrets(api_key=creds.get("JUDGMENT_API_KEY", ""))
    index = {}
    result = {}
    logs = {}
    preview = page is not None and page.preview
    if verified:
        links = [replace(link, call_id=None) if link.call_id and delivery_id(link) in verified else link for link in links]
    # A resume moves the native task to the open turn. Earlier calls still belong to the closed turns.
    closed = {(t.driver, t.session) for t in turns if t.end}
    turns = [t for t in turns if (t.driver, t.session) in closed]
    sessions = defaultdict(providers.Session)
    children = providers.codex_children(turns, cwd, sessions)
    claude_turns = defaultdict(list)
    for turn in turns:
        if turn.driver == "claudeAgent":
            claude_turns[turn.session].append(turn)
    for name, related in claude_turns.items():
        providers.prepare_claude(sessions["claudeAgent", name], related, cwd)
    for turn in turns:
        if not turn.end:
            continue
        native = replace(turn, agents=tuple(children[turn])) if turn in children else turn
        session_state = sessions[turn.driver, turn.session]
        key = binding(turn)
        previous = page.accepted.get(key) if page else None
        # A session switch overwrites the provider thread. Only a prior verified binding can select the old log.
        if turn.previous_session and previous is None and (not page or key not in verified):
            raise Unavailable("Use --live with the original checkpoint to verify the previous Antigravity binding.")
        deferred = page is not None and previous is None and (page.remaining <= 0 or key in page.held)
        summary = preview or deferred or (previous is not None and key not in page.refresh)
        compact = preview or deferred or (summary and previous)
        events = providers.events(home, native, turn.worktree or cwd, None if capture == "full" else rules,
                                  links, session_state, compact=compact)
        receipts = _native_receipts(events, turn, links)
        compaction_usage = events[0].pop("compaction_usage", [])
        compacted = events[0].get("turn_origin") == "compaction"
        if page or turn.driver == "antigravity":
            logs[turn.session] = Path(events[0]["transcript_path"])
        keys = {turn_key(e) for e in events if e["event"] == "turn_start"}
        if not keys.isdisjoint(index):
            raise Unavailable("More than one T3 turn refers to the same native turn.")
        # Each prompt in this turn uses the same destination and capture policy.
        replay = {"dest": session, "replay": "none" if capture == "metadata" else "transcript"}
        index.update(dict.fromkeys(keys, replay))
        events[0].update(customer_user_id=user, environment=config["environment"], capture=capture)
        events = flush._replayable(index, turn_key(events[0]), session, events)
        if compact:
            # A summary needs span IDs and tool ownership. Do not render a full history for each call.
            for event in events:
                if event["event"] == "model":
                    event["input_messages"] = []
        if capture == "metadata":
            events = [redact.metadata_event(event, rules, secrets) for event in events]
        elif capture == "sanitized":
            events = _redact_events(events, rules, secrets)
        elif user:
            events[0]["customer_user_id"] = redact.redact_event({"customer_user_id": user}, rules, secrets).get("customer_user_id", "")
        if turn.driver == "antigravity" and capture == "sanitized":
            for event in events:
                if event["event"] == "tool" and event.get("message_id"):
                    tool = {key: value for key, value in event.items() if key != "tool_output"}
                    session_state.task_tools[event.get("agent_id", ""), int(event["message_id"])] = [tool]
        audit = redact.turn_redaction(events) if capture != "full" else None
        if audit and audit.get("error"):
            replay["replay"] = "none"
        # A notice before the prompt is part of this turn. Keep the user prompt as the agent input.
        notices = [text_message("user", text) for text in events[0].get("received", [])]
        past = {} if summary else {agent: history.messages() for agent, history in session_state.history.items()}
        if notices:
            past.setdefault("", []).extend(notices)
        packer = _InputPacker() if page and not compact else None
        built = spans.build_request(events, history=past.get(""), agent_history=past,
                                    on_model=packer.pack if packer else None)
        if not built:
            raise Unavailable("The native turn has no usable spans.")
        replay["hidden_calls"] = redact.hidden_calls(events)
        group = trace_spans(built.payload)
        if receipts:
            group[-1]["nativeReceipts"] = receipts
        if audit is not None and not summary:
            spans._apply_redaction(edit_inputs(group) if packer else group, group[-1], audit)
        _annotate_agents(group, events, session_state)
        if compacted:
            session_state.compaction_span_id = group[-1]["spanId"]
        if capture != "metadata" and built.messages:
            additions = built.messages if isinstance(built.messages, dict) else {"": built.messages}
            for agent, messages in additions.items():
                if not agent and notices:
                    messages = notices + messages
                session_state.history.setdefault(agent, providers.AgentHistory()).append(messages)
        _failed_calls(events, group)
        for span in group:
            span["traceId"] = trace_id
            for attr in span["attributes"]:
                if attr["key"] == "judgment.session_id":
                    attr["value"]["stringValue"] = session
        group[-1]["attributes"].extend(spans._attrs([
            ("agent.harness", events[0]["harness"]),
            ("agent.t3.environment_id", spans._ident(32, "t3-environment", environment) if environment else None),
            ("agent.t3.thread_id", spans._ident(32, "t3-thread", turn.thread)),
            ("agent.t3.run_id", spans._ident(32, "t3-run", turn.run)),
            ("agent.t3.attempt", turn.attempt),
            # One native tool can run several T3 commands. Their IDs need not match the wrapper.
            ("agent.t3.failed_tools", turn.failed_tools or None),
        ]))
        if compaction_usage:
            for key in ("input_tokens", "output_tokens"):
                total = sum(int(usage.get(key, 0)) for usage in compaction_usage)
                group[-1]["attributes"].append(spans._attr("agent.t3.compaction." + key, total))
        if page:
            # A later request may need reconstructed history or the rules that hid an earlier call.
            # A Codex child has its own indexed rollout. Claude can move a helper between turns.
            independent = turn.driver == "codex" or (turn.driver == "claudeAgent" and not native.agents
                                                      and not any(e.get("agent_id") for e in events))
            exact = independent and not built.messages and not replay["hidden_calls"] and replay["replay"] == "transcript"
            group[-1]["livePage"] = {"deferred": deferred, "exact": exact}
            if summary:
                for span in group:
                    # The host span uses the coordinator's first prompt and latest reply.
                    if preview or deferred or span is not group[-1]:
                        span["attributes"] = [a for a in span["attributes"] if a["key"] not in
                                              (*spans._TEXT_KEYS, "judgment.llm.tool_calls")]
                    span["summaryOnly"] = True
            elif previous is None:
                page.remaining -= packer.packed_input_bytes + sum(len(field(s, "judgment.input").encode()) for s in group)
        result[turn] = built.payload
    # T3 moves an interrupted helper to the open turn that resumed it.
    for turn in turns:
        if not turn.end:
            sessions[turn.driver, turn.session].pending_tools.difference_update(
                agent.session or agent.ref for agent in turn.agents)
    # ACP can identify a native child before T3 records its provider thread.
    active = {t.session for t in turns if t.driver == "antigravity" and not t.end}
    for (_, parent), state in sessions.items():
        antigravity.check_deliveries(state, parent if parent in active else None)
        if state.pending_tools:
            raise Unavailable("The native log has no final response after a tool request yet.")
        logs.update((child, task.path) for child, task in state.children.items())
    return result, logs
