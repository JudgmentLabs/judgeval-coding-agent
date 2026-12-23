"""Build one trace with separate model histories for a verified T3 thread tree."""

from __future__ import annotations

import json
import re
import subprocess
from collections import defaultdict, deque
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, replace
from itertools import chain
from pathlib import Path

from judgment_core import __version__, flush, redact, spans
from judgment_core.assemble import turn_key
from judgment_core.codex_transcript import running_cell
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
    coordinator: str | None = None


def binding(turn: Turn) -> str:
    return spans._ident(32, "t3-binding", turn.thread, turn.run, turn.provider_turn, turn.driver, turn.session, turn.native_turn)


def unverified_sessions(turns: list[Turn], verified: frozenset[str], page: LivePage | None) -> list[Turn]:
    # A session switch overwrites the provider thread. A later turn can finish between two checks.
    # Verify the first turn of each old log. The ACP reader still checks each turn number and prompt.
    first = {}
    for turn in turns:
        if turn.previous_session:
            first.setdefault((turn.thread, turn.session), turn)
    return [t for t in first.values() if binding(t) not in verified and (not page or binding(t) not in page.accepted)]


def primary_delivery(turn: Turn, key: str) -> str:
    return spans._ident(32, "t3-primary", turn.thread, turn.session, turn.provider_turn, key)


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
        # A receipt needs a complete JSON object. Avoid a parse at every brace of a truncated script log.
        if wrapped and ("}" not in output or ("messageId" not in output and "taskId" not in output and "\\u" not in output)):
            return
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
                # An exec can also print unrelated MCP responses with several independent text blocks.
                try:
                    yield tool_receipt(item.get("text") if item.get("type") == "text" else item)
                except Unavailable:
                    continue


@dataclass
class _Command:
    """Only the fields needed to identify a T3 delivery. A later wait can complete a script."""

    turn: str
    name: str
    call: str | None
    agent: str | None
    start: int
    end: int | None
    results: list[dict]
    yielded: bool = False
    interrupted: bool = False

    @property
    def wrapped(self) -> bool:
        return self.name in ("exec", "wait")


def _command_tools(events: list[dict], driver: str) -> Iterator[dict]:
    """Include interrupted requests in attribution without adding tool results to the trace."""
    unfinished = set()
    for event in events:
        agent = event.get("agent_id") or None
        if event["event"] == "tool":
            # Codex emits a tool with an empty output even when the rollout has no result.
            if (agent, event.get("tool_call_id")) in unfinished:
                yield dict(event, event="tool_start", end_ts=None)
            else:
                yield event
        elif driver == "antigravity" and event["event"] == "tool_start" and "native_interval" in event:
            yield event
        elif driver != "antigravity" and event["event"] == "model" and event.get("tool_calls"):
            answered = {r["id"] for r in event.get("tool_results", [])}
            for call in event["tool_calls"]:
                if call["id"] in answered:
                    continue
                if driver == "codex":
                    unfinished.add((agent, call["id"]))
                else:
                    yield dict(event="tool_start", agent_id=agent, tool_name=call["name"], tool_call_id=call["id"],
                               tool_input=call.get("arguments"), ts=event.get("end_ts") or event["ts"], end_ts=None)


def _commands(events: list[dict], turn: Turn, cells: dict) -> Iterator[_Command]:
    for event in _command_tools(events, turn.driver):
        if event.get("is_error"):
            continue
        tool = event.get("tool_name")
        name = T3_TOOLS.get(tool, tool)
        args = event.get("tool_input")
        if name == "tool_call" and tool in T3_TOOLS and isinstance(args, dict):
            name = args.get("name")
        wrapped = turn.driver == "codex" and name in ("exec", "wait")
        if not wrapped and name not in ("delegate_task", *SEND_TOOLS):
            continue
        agent = event.get("agent_id") or None
        output = event.get("tool_output")
        if turn.driver == "antigravity" and isinstance(output, str):
            output = antigravity.result_body(output)
        # Keep one command in the turn that started the script. Each wait updates that command.
        pending = None
        if name == "wait" and isinstance(args, dict):
            key = turn.session, agent, str(args.get("cell_id"))
            # Codex can record the wait cancellation as a result. The cell can still run.
            aborted = isinstance(output, str) and re.fullmatch(r"aborted by user(?: after \d+(?:\.\d+)?s)?", output.strip())
            if key in cells and (event["event"] == "tool_start" or aborted):
                continue
            pending = cells.pop(key, None)
        # The T3 command can run between the native request and result. Prefer exact T3 times.
        start, end = event.get("native_interval", (event["ts"], event["ts"]))
        command = pending or _Command(turn.provider_turn, name, event.get("tool_call_id"), agent,
                                      event.get("start_ts", start), None, [])
        command.end = event.get("end_ts", end)
        command.interrupted = event["event"] == "tool_start"
        if wrapped:
            cell = running_cell(output) if isinstance(output, str) else None
            if cell:
                command.end = None
                command.yielded = True
                cells[turn.session, agent, cell] = command
        for result in _native_results(output, wrapped):
            if isinstance(result.get("messageId") or result.get("taskId"), str):
                command.results.append({k: result[k] for k in ("taskId", "childThreadId", "childRunId", "remoteChild",
                                                               "threadId", "messageId") if k in result})
        if pending is None:
            yield command


def _receipt_owner(turn: Turn, link: Link, matches: list[_Command], pending: list[_Command]) -> list | None:
    # A second agent can repeat the receipt before the original script returns.
    if link.start:
        start = milliseconds(link.start)
        active = [c for c in matches if c.start <= start and (c.end is None or c.end >= start)]
        if active:
            matches = active
            pending = [c for c in pending if c.start <= start]
            # Prefer a direct invocation. A wrapper can also print the result of a status query.
            direct = [c for c in active if not c.wrapped]
            if direct:
                matches, pending = direct, []
            elif link.call_id or link.message:
                # Use a matching command on the recorded thread only with a native tool ID or send ID.
                # A task record alone cannot distinguish overlapping scripts that printed the same result.
                projected = [c for c in active if c.agent == link.native_sender]
                if projected:
                    matches = projected
                    pending = [c for c in pending if not c.wrapped]
    first = min(matches, key=lambda c: c.start)
    if any(c.agent != first.agent and (first.end is None or c.start <= first.end) for c in chain(matches, pending)):
        return None
    # A background script can echo a receipt that the same agent already returned in the T3 turn.
    owner = next((c for c in matches if c.turn == turn.provider_turn and c.agent == first.agent), first)
    return [owner.turn, None if owner.wrapped else owner.call, owner.agent or turn.session]


def _native_receipts(commands: list[_Command], turn: Turn, links: list[Link], background: list[_Command],
                     codex_owners: dict, verified: frozenset[str]) -> dict:
    calls = {}
    if turn.driver == "antigravity":
        # ACP can publish a step before T3 records the corresponding command.
        for command in commands:
            if command.call and command.call.startswith("step-"):
                for result in command.results:
                    key = _delivery_id(result.get("messageId"), result.get("taskId"))
                    calls.setdefault(key, [command.turn, command.call, command.agent or turn.session])
    # An interrupted direct call can still have a verified task. It cannot identify a different launch.
    direct = {c.call for c in commands if c.name == "delegate_task" and not c.agent and not c.results}
    stopped = {t.stopped_task for t in turn.tools if t.stopped_task and t.call_id in direct}
    for link in links:
        key = delivery_id(link)
        calls.pop(key, None)
        if link.inferred_launch and link.task in stopped:
            continue
        # A projected tool and the Codex rollout can identify the exact turn without any printed output.
        native = link.native_sender, link.native_turn
        if native in codex_owners:
            owner = codex_owners[native]
            calls[key] = [owner, link.call_id, link.native_sender] if owner else None
            continue
        if link.call_id and any(c.call == link.call_id and c.end is not None and not c.interrupted
                                and (not link.native_sender or c.agent == link.native_sender) for c in commands):
            continue
        matches = []
        sender_turns = set()
        primary = not link.native_sender and primary_delivery(turn, key) in verified
        unverified = False
        pending = []
        # T3 can assign a command to a newer parent turn before the helper returns its receipt.
        start = milliseconds(link.start) if link.start else None
        end = milliseconds(link.end) if link.end else None
        for command in chain(commands, background):
            if primary and command.agent:
                continue
            if link.native_sender and command.agent != link.native_sender:
                continue
            overlap = ((end is None or command.start <= end)
                       and (start is None or command.end is None or command.end >= start))
            if command.wrapped:
                # A later status query can echo a task ID. Only the original command owns the link.
                if end is not None and command.start > end:
                    continue
                if command.turn != turn.provider_turn and not overlap:
                    continue
                if overlap and command.agent:
                    unverified = True
                if command.end is None or (command.interrupted and overlap):
                    pending.append(command)
            elif bool(link.message) != (command.name in SEND_TOOLS):
                continue
            elif link.call_id and command.call == link.call_id:
                # A strong direct tool ID also identifies a Claude helper after its parent resumes.
                matches.append(command)
                continue
            elif command.interrupted:
                if not overlap:
                    continue
                # A script can print the receipt of a direct call that never returned.
                pending.append(command)
                if command.agent:
                    unverified = True
            elif command.agent and not command.results and (overlap or command.turn == turn.provider_turn):
                unverified = True
            if link.native_sender and overlap:
                sender_turns.add(command.turn)
            for result in command.results:
                name = command.name
                if command.wrapped:
                    name = "t3_thread_send" if result.get("messageId") else "delegate_task"
                    if not link.message and not (result.get("childThreadId") or result.get("remoteChild")):
                        if command.agent and link.task and result.get("taskId") == link.task:
                            unverified = True
                        continue
                if link.matches_receipt(name, result):
                    matches.append(command)
                    break
        if matches:
            calls[key] = _receipt_owner(turn, link, matches, pending)
        elif link.native_sender:
            # T3 identified the helper but omitted the turn. A later resume can have its own commands.
            calls[key] = [sender_turns.pop(), link.call_id, link.native_sender] if len(sender_turns) == 1 else None
        elif unverified:
            calls[key] = None
        elif any(c.turn != turn.provider_turn for c in pending):
            # The coordinator is known. Only the source turn must wait for the script's result.
            calls[key] = [None, None, turn.session]
    return calls


def _delivery_id(message: str | None, task: str) -> str:
    return spans._ident(32, "t3-message", message) if message else spans._ident(32, "t3-task", task)


def delivery_id(link: Link) -> str:
    return _delivery_id(link.message, link.task)


def _steered_message(link: Link, arrival: list[dict]) -> dict:
    # A steer arrives inside an existing turn. Its root still belongs to the original launch.
    target = _host_span(arrival, "T3 message", delivery_id(link), link.received_at, link.received_at, link.transport)
    if link.task and link.received_run == link.child_run:
        target["attributes"].append(spans._attr("agent.t3.task_id", spans._ident(32, "t3-task", link.task)))
    return target


def _link(link: Link, parent: list[dict], children: list[list[dict]], arrival: list[dict] | None, owner: str,
          deferred: list[dict], previous: dict | None) -> list[dict]:
    """Connect a delivery. Return the source spans that can change the link to a peer turn."""
    task = spans._ident(32, "t3-task", link.task) if link.task else None
    message = spans._ident(32, "t3-message", link.message) if link.message else None
    source_turn = parent or deferred
    name = "T3 send" if message else "T3 delegation"
    call_id, agent = link.call_id, link.native_sender
    source = next((s for s in source_turn if agent and field(s, "judgment.agent_id") == agent
                   and field(s, "judgment.span_kind") == "agent"), None)
    if agent and source_turn and not source:
        raise Unavailable("T3 cannot verify the native owner of a command.")
    matches = [s for s in source_turn if call_id and field(s, "gen_ai.tool.call.id") == call_id
               and (not source or s["parentSpanId"] == source["spanId"])]
    if len(matches) > 1:
        raise Unavailable("Two tools refer to the same T3 launch.")
    invocation = matches[0] if matches else None
    if invocation:
        source = next(s for s in source_turn if s["spanId"] == invocation["parentSpanId"])
        # One wrapper can run multiple commands. Keep a separate host span for each delivery.
        if field(source_turn[-1], "agent.harness") == "codex" and field(invocation, "gen_ai.tool.name") in ("exec", "wait"):
            invocation = None
    # A policy-only receipt cannot tell us if the original tool ID was strong.
    # Use the same host ID for either case. The migration clears any old link on the tool.
    if (previous == {} and link.start and link.end) or (
        previous and spans._ident(16, source_turn[-1]["traceId"], name, message or task) in previous
    ):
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
        return []
    target = arrival[-1]
    if link.transport == "steered":
        target = _steered_message(link, arrival)
        if not source_turn:
            # A native helper can send the message. Identify it when the source turn closes.
            sender = None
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
        if invocation and link.transport != "steered":
            return [invocation, *matches]
    return []


def deliveries(tree: Tree) -> Iterator[tuple[Link, list[Turn], Turn | None]]:
    """A restart can change the opening message without a change to the run ID."""
    by_thread = defaultdict(list)
    for turn in tree.turns:
        by_thread[turn.thread].append(turn)
    for link in tree.links:
        children = by_thread[link.child]
        if link.awaiting_recipient:
            # A promoted message can open a new attempt. Only that attempt needs the sender on its model calls.
            yield link, [t for t in children if t.opening_message == link.message], None
            continue
        run = link.received_run or link.child_run
        if link.message:
            children = [t for t in children if t.run == run]
            if link.transport != "steered":
                children = [t for t in children if not t.opening_message or t.opening_message == link.message]
        arrival = next((t for t in children if t.run == run
                        and (not link.target_turn or t.provider_turn == link.target_turn)), None)
        yield link, children, arrival


def uses_legacy_links(receipt: dict | None, root: dict) -> bool:
    # A sibling delivery can upgrade a policy-only receipt before the helper confirms its own tool.
    return receipt is not None and (not receipt or receipt.get(root["spanId"], "").startswith("legacy-"))


def link_version(span: dict) -> str:
    # Task status, delivery, and both ends of a link can change after the model has finished.
    fields = [a for a in span["attributes"] if a["key"].startswith(("agent.t3.", "judgment.link."))]
    parts = [json.dumps(fields, sort_keys=True), span["startTimeUnixNano"], span["endTimeUnixNano"]]
    if span["name"] in ("T3 send", "T3 delegation"):
        # A helper can replace the projected sender without a change to the delivery or its timing.
        parts.extend([span["parentSpanId"], field(span, "gen_ai.conversation.id") or ""])
    version = spans._ident(16, *parts)
    # An ACP reply can extend the turn after its sender switches sessions. Retain the original proof separately.
    sender = field(span, "agent.t3.sender_agent_id")
    if sender and not field(span, "judgment.link.source_span_id"):
        version += ":" + spans._ident(16, "t3-sender", field(span, "agent.t3.message_id"), sender)
    return version


def sender_sessions(tree: Tree) -> dict[str, set[str]]:
    sessions = defaultdict(set)
    for turn in tree.turns:
        if turn.provider_turn and turn.session:
            sessions[turn.thread].add(turn.session)
    return sessions


def connect(turns: dict[Turn, dict], tree: Tree, deferred: dict[Turn, list[dict]], sent: dict) -> int:
    pending_links = 0
    bound = [turn for turn in tree.turns if turn.provider_turn]
    by_turn = {turn.provider_turn: turn for turn in bound}
    if len(by_turn) != len(bound):
        raise Unavailable("T3 reported a duplicate provider turn.")
    groups = {turn: trace_spans(payload) for turn, payload in turns.items()}
    sessions = sender_sessions(tree)
    tasks = {}
    openings = set()
    peer_sources = {}
    transfers = {}
    for link, children, arrival in deliveries(tree):
        if link.message and (not link.provider_turn or link.awaiting_recipient):
            pending_links += 1
            continue
        parent = by_turn.get(link.provider_turn)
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
        source = groups.get(parent) or deferred.get(parent)
        previous = sent.get(parent)
        if source and uses_legacy_links(previous, source[-1]):
            previous = {}
        verified = source[-1].get("nativeReceipts", {}) if source else {}
        key = delivery_id(link)
        if key in verified:
            name = "T3 send" if link.message else "T3 delegation"
            host = spans._ident(16, source[-1]["traceId"], name, key)
            published = sent.get(parent, {})
            if verified[key] is None:
                # An older exporter could assign this command to the projected turn.
                if host in published and link.start and link.end:
                    saved = _host_span(source, name, key, link.start, link.end, link.status)
                    saved["pendingSource"] = True
                if link.call_id and published:
                    for span in source:
                        if span["spanId"] in published and field(span, "gen_ai.tool.call.id") == link.call_id:
                            span["pendingSource"] = True
                if link.transport == "steered" and arrival in groups:
                    # A message inside a turn can arrive before the helper's receipt.
                    target = _steered_message(link, groups[arrival])
                    target["attributes"].append(spans._attr("agent.t3.message_id", key))
                    target["pendingSource"] = True
                    pending_links += 1
                elif any(child in sent for child in children):
                    # Older exporters could accept a child before they identified its parent or sender.
                    pending_links += 1
                    for child in children:
                        if child in sent and child in groups:
                            groups[child][-1]["pendingSource"] = True
                continue
            provider_turn, call, agent = verified[key]
            if provider_turn is None:
                pending_links += 1
                provider_turn = parent.provider_turn
                if host not in published:
                    link = replace(link, end=None)
            issuer = by_turn.get(provider_turn)
            if not issuer or issuer.thread != parent.thread or issuer.session != parent.session:
                raise Unavailable("A T3 command belongs to another provider session.")
            if issuer != parent and host in published:
                # Keep the host ID when the actual helper belongs to an earlier turn.
                transfers[parent, host] = issuer
            elif previous != {}:
                # A policy-only receipt on the projected turn can own an old host link for this helper.
                previous = sent.get(issuer)
            parent = issuer
            link = replace(link, call_id=call, native_sender=agent)
        sources = _link(link, groups.get(parent, []), [groups[t] for t in children if t in groups], groups.get(arrival),
                        parent.session, deferred.get(parent, []), previous)
        if sources:
            peer_sources[arrival] = sources
    for turn, group in groups.items():
        # Previews and uploads must both account for the spans in the last accepted graph.
        if previous := sent.get(turn):
            missing = previous.keys() - {s["spanId"] for s in group}
            for key in list(missing):
                owner = transfers.get((turn, key))
                if owner in groups and any(s["spanId"] == key for s in groups[owner]):
                    missing.remove(key)
            if missing:
                raise Unavailable(f"An exported turn lost a recorded span. Check span {min(missing)}.")
        root = group[-1]
        root.pop("nativeReceipts", None)
        if root.get("pendingSource"):
            # Keep both ends of a peer link while the original launch still needs proof.
            for span in peer_sources.get(turn, ()):
                span["pendingSource"] = True
        # The parent belongs to the thread. The task belongs to one run, including its retries.
        task = tasks.get((turn.thread, turn.run), turn.delegated_task)
        if turn.delegated_task and task != turn.delegated_task:
            raise Unavailable("The T3 run and its delivery refer to different tasks.")
        if task:
            root["attributes"].append(spans._attr("agent.t3.task_id", spans._ident(32, "t3-task", task)))
        # A terminal send can leave only the recipient's opening message. Never invent a source tool.
        if not turn.sender_thread or (turn.thread, turn.run, turn.opening_message) in openings:
            continue
        senders = sessions.get(turn.sender_thread, ())
        message = spans._ident(32, "t3-message", turn.opening_message)
        proof = sent.get(turn, {}).get(root["spanId"], "").removesuffix(":partial").partition(":")[2]
        for sender in senders:
            if len(senders) == 1 or proof == spans._ident(16, "t3-sender", message, sender):
                root["attributes"].extend(spans._attrs([
                    ("agent.t3.message_id", message), ("agent.t3.sender_agent_id", sender),
                ]))
                break
    return pending_links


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
          page: LivePage | None = None, verified: frozenset[str] = frozenset(),
          published: frozenset[str] = frozenset()) -> tuple[dict[Turn, dict], dict[str, Path]]:
    """Keep native conversation and span IDs. Conversation View selects calls by trace ID."""
    if unverified_sessions(turns, verified, page):
        raise Unavailable("Use the original receipt or checkpoint to verify the previous Antigravity binding.")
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
    sessions = defaultdict(lambda: providers.Session(published_spans=published))
    children = providers.codex_children(turns, cwd, sessions)
    by_turn = defaultdict(list)
    for link in links:
        by_turn[link.provider_turn].append(link)
    commands = {}
    cells = {}
    claude_turns = defaultdict(list)
    claude_ends = defaultdict(dict)
    for turn in turns:
        if turn.driver == "claudeAgent":
            claude_turns[turn.session].append(turn)
            for agent in turn.agents:
                if agent.end:
                    # T3 can move the task to a later turn. Only that turn has the actual stop time.
                    claude_ends[turn.session][agent.ref] = milliseconds(agent.end)
    for name, related in claude_turns.items():
        providers.prepare_claude(sessions["claudeAgent", name], related, cwd)
    for turn in turns:
        if not turn.end:
            continue
        native = replace(turn, agents=tuple(children[turn])) if turn in children else turn
        session_state = sessions[turn.driver, turn.session]
        key = binding(turn)
        previous = page.accepted.get(key) if page else None
        deferred = page is not None and previous is None and (page.remaining <= 0 or key in page.held)
        summary = preview or deferred or (previous is not None and key not in page.refresh)
        compact = preview or deferred or (summary and previous)
        events = providers.events(home, native, turn.worktree or cwd, None if capture == "full" else rules,
                                  links, session_state, compact=compact)
        # A later turn can collect a cell even if this turn has no T3 task yet.
        commands[turn] = list(_commands(events, turn, cells))
        for command in commands[turn]:
            if not command.interrupted:
                continue
            if not command.agent:
                command.end = milliseconds(turn.end)
            elif turn.driver == "codex":
                helper = session_state.codex_children[command.agent]
                stop = helper.command_ends.get(command.call, helper.task_end)
                command.end = milliseconds(stop) if stop else None
            elif turn.driver == "claudeAgent":
                command.end = claude_ends[turn.session].get(command.agent)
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
                    if preview or deferred or turn.thread != page.coordinator or span is not group[-1]:
                        span["attributes"] = [a for a in span["attributes"] if a["key"] not in
                                              (*spans._TEXT_KEYS, "judgment.llm.tool_calls")]
                    span["summaryOnly"] = True
            elif previous is None:
                page.remaining -= packer.packed_input_bytes + sum(len(field(s, "judgment.input").encode()) for s in group)
        result[turn] = built.payload
    # A later wait can finish an earlier command. A command that starts later cannot own an earlier delivery.
    background = defaultdict(list)
    for turn, tools in commands.items():
        earlier = background[turn.thread, turn.session]
        receipts = _native_receipts(tools, turn, by_turn[turn.provider_turn], earlier,
                                    sessions[turn.driver, turn.session].codex_owners, verified)
        earlier.extend(c for c in tools if c.agent or c.yielded)
        if receipts:
            trace_spans(result[turn])[-1]["nativeReceipts"] = receipts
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
        logs.update((ref.rsplit(":", 1)[-1], child.path) for ref, child in state.codex_children.items())
        logs.update((agent.ref, path) for agent, path in state.claude_logs.items())
    return result, logs
