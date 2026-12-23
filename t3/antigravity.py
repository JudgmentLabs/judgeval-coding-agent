"""Translate Antigravity ACP steps into the events that the CLI reader accepts."""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict, deque
from dataclasses import dataclass, field
from pathlib import Path

from judgment_core import antigravity_transcript as ag
from judgment_core import spans
from judgment_core.rows import records
from t3.store import SEND_TOOLS, STOPPED, Link, NativeAgent, Turn, Unavailable, milliseconds, tool_receipt


def _steps(path: Path) -> dict[int, dict]:
    # A later message can reach the log before an earlier tool result.
    rows = {row["step_index"]: row for row in records(path)}
    try:
        return {i: rows[i] for i in range(len(rows))}
    except KeyError:
        raise Unavailable("The Antigravity transcript has a missing step.") from None


def _children(output: str, cwd: Path) -> list[str]:
    # The launch JSON can have a trailing note. Never follow a file URI from a tool result.
    match = re.match(r"Created the following subagents?:\s*", output)
    value, _ = json.JSONDecoder().raw_decode(output, match.end() if match else 0)
    if isinstance(value, dict):
        if isinstance(value.get("conversationIds"), list):
            value = [{"conversationId": child, "workspaceUris": value.get("workspaceUris")} for child in value["conversationIds"]]
        else:
            value = next((value[key] for key in ("subagents", "Subagents", "results") if key in value), [value])
    if not isinstance(value, list) or not value or not all(isinstance(entry, dict) for entry in value):
        raise Unavailable("Antigravity has no verified launch record.")
    children = []
    for entry in value:
        child = entry.get("conversationId")
        if not re.fullmatch(r"[a-fA-F0-9]{8}(-[a-fA-F0-9]{4}){3}-[a-fA-F0-9]{12}", child or ""):
            raise Unavailable("Invalid Antigravity child ID.")
        if entry.get("workspaceUris") != [cwd.as_uri()]:
            raise Unavailable("Antigravity returned a child outside the selected workspace.")
        children.append(child)
    return children


def result_body(output: str) -> str:
    # ACP puts the duration before the result. Keep that header in the model's history.
    return output.partition("\n")[2] if output.startswith("Duration: ") else output


def _tool_result(call: dict, output: str, step: int, links: list[Link]) -> tuple[str, bool]:
    # A T3 result identifies the native invocation even when ACP omits the tool ID.
    fallback = f"step-{step}"
    if not call["name"].startswith("mcp_t3-code_"):
        return fallback, False
    name = call["name"].removeprefix("mcp_t3-code_")
    if name == "tool_call" and isinstance(call.get("args"), dict):
        name = call["args"].get("name")
    if name in ("delegate_task", *SEND_TOOLS):
        result = tool_receipt(output)
        if result.get("isError"):
            return fallback, True
        for link in links:
            if not link.call_id:
                continue
            if link.matches_receipt(name, result):
                # A retry can return the same delivery. Only the first tool owns the link.
                links.remove(link)
                return link.call_id, False
    return fallback, False


def _latest_step_ms(stamp: int) -> int:
    # ACP can omit fractional seconds. Use the full second for comparisons only.
    return stamp + 999 if stamp % 1000 == 0 else stamp


def _at_close(stamp: int, closed: int) -> bool:
    return _latest_step_ms(stamp) >= closed


def _send_time(request_ms, invocation, notice) -> int:
    # The recipient can see the message before ACP records the result of the send.
    invocation["ts"] = min(invocation["ts"], max(request_ms, milliseconds(notice["created_at"])))
    return invocation["ts"]


def _calls(seed: dict, steps: dict, links: list[Link], turn: Turn | NativeAgent | None,
           *, child: Child | None = None, deliveries: dict[int, int] | None = None, published: frozenset[str] = frozenset()):
    tools = {tool.call_id: tool for tool in turn.tools} if isinstance(turn, Turn) else {}
    results = {i for i, row in steps.items() if row.get("type") == "GENERIC" and row.get("source") == "MODEL"}
    ready = max(seed["ts"], child.next_request_ms) if child else seed["ts"]
    closed = milliseconds(turn.end) if turn else None
    for i, row in steps.items():
        if deliveries and i in deliveries:
            ready = max(ready, deliveries[i])
        if (row.get("type"), row.get("source")) not in (("PLANNER_RESPONSE", "MODEL"), ("ERROR_MESSAGE", "SYSTEM")):
            continue
        previous = steps.get(i - 1, {})
        if (row["type"] == "ERROR_MESSAGE" and str(row.get("error", "")).startswith("model output error:")
                and previous.get("type") == "PLANNER_RESPONSE" and not previous.get("content") and not previous.get("tool_calls")):
            # The shared reader marks the preceding empty response as failed. This record describes that same call.
            continue
        first = i
        while steps.get(first - 1, {}).get("type") == "SYSTEM_MESSAGE":
            first -= 1
        # A child's step zero opens the task. Only a later notice can wake it after an export.
        stamp = milliseconds(row["created_at"])
        wake = False
        for n in range(first, i):
            notice = steps[n]
            if not ag._trusted_message(notice):
                continue
            ready = max(ready, milliseconds(notice["created_at"]))
            wake = first > 0 and closed is not None and _at_close(stamp, closed)
        when = max(ready, stamp, closed if wake else 0)
        following = steps.get(i + 1, {})
        if not following and child and child.requests:
            following = child.requests[0].notice
        end = milliseconds(following["created_at"]) if following else closed or when
        # A notice can arrive long after the last request. An idle child can have no T3 end time.
        if closed is not None and when <= closed:
            end = closed if following.get("type") == "SYSTEM_MESSAGE" and _at_close(end, closed) else min(end, closed)
        elif following.get("type") == "SYSTEM_MESSAGE":
            end = when
        yield dict(seed, event="model_start", ts=when, message_id=str(first))
        for number, call in enumerate(row.get("tool_calls") or [], i + 1):
            result = steps.get(number, {})
            if not result and number > max(steps):
                # A stop or a later message can interrupt this request. Never invent a result.
                limit = max(when, _latest_step_ms(milliseconds(following["created_at"]))) if following else closed
                yield dict(seed, event="tool_start", message_id=str(number), tool_call_id=f"step-{number}",
                           tool_name=call["name"], tool_input=call.get("args", {}), ts=end, native_interval=(stamp, limit))
                continue
            if number not in results:
                raise Unavailable("Antigravity has no matching result at the tool step.")
            results.remove(number)
            output = ag._GENERIC_META.sub("", result.get("content") or "")
            body = result_body(output)
            failed = result.get("status") in ("FAILED", "ERROR", "CANCELED")
            call_id, rejected = _tool_result(call, body, number, [] if failed else links)
            if published and call_id != f"step-{number}":
                # A T3 launch can appear after the step has already reached Judgment.
                trace = spans._ident(32, "trace", seed["harness"], seed["session_id"], seed["turn_id"])
                if spans._ident(16, trace, "tool", seed.get("agent_id", ""), f"step-{number}") in published:
                    call_id = f"step-{number}"
            timing = tools.get(call_id)
            # A rounded result cannot precede the model call that requested the tool.
            result_ms = milliseconds(result["created_at"])
            step_start = max(when, result_ms)
            tool_start = milliseconds(timing.start) if timing and timing.start else step_start
            ready = max(ready, milliseconds(timing.end) if timing and timing.end else step_start)
            tool = dict(seed, message_id=str(number), tool_call_id=call_id,
                        tool_name=call["name"], tool_input=call.get("args", {}), ts=tool_start)
            yield dict(tool, event="tool_start")
            if not failed and call["name"] == "invoke_subagent":
                tool["bind_agent"] = _children(body, Path(seed["cwd"]))
            yield dict(tool, event="tool", ts=step_start, native_interval=(stamp, max(when, _latest_step_ms(result_ms))),
                       tool_output=output, is_error=failed or rejected)
        yield dict(seed, event="model", ts=max(when, end), message_id=str(first), post_turn_wake=wake)
        ready = max(ready, when + 1, end)
    if child:
        # A later delivery to this agent can have the same whole-second timestamp.
        child.next_request_ms = ready
    if results:
        # A delivery can separate a result from its request. ACP has no call ID to verify that pair.
        raise Unavailable("Antigravity has a result without a matching tool step.")


@dataclass
class Delivery:
    sender: str
    text: str | None
    notice: dict
    steps: dict = field(default_factory=dict)


@dataclass
class Child:
    path: Path
    parent: str
    requests: deque[Delivery]
    name: str | None = None
    unanswered: tuple[dict, ...] = ()
    next_request_ms: int = 0


def _launch(brain: Path, child: str, parent: str, snapshots: dict) -> Child:
    log = brain / child / ".system_generated/logs/transcript_full.jsonl"
    if log.resolve() != log or not log.is_file():
        raise Unavailable("Antigravity has no verified child transcript.")
    steps = _steps(log)
    if ag._step0_sender(steps) != parent or any(row.get("type") == "USER_INPUT" for row in steps.values()):
        raise Unavailable("Antigravity could not verify the sender of a child task.")
    snapshots[child] = steps
    # Verify each delivery separately. The next model request sees all messages since the previous call.
    requests = deque()
    notices = {}
    for index, row in steps.items():
        if row.get("type") == "SYSTEM_MESSAGE":
            notices[index] = row
            message = ag._trusted_message(row)
            if message and message[1] != "system" and not ag._is_task_sender(message[1]):
                requests.append(Delivery(message[1], message[2].rstrip() if index else None, row))
            continue
        request = requests[-1].steps
        request.update(notices)
        notices.clear()
        request[index] = row
    # Several deliveries can share a reply. Only the notices after the final call remain here.
    return Child(log, parent, requests, unanswered=tuple(notices.values()))


def _completed_tools(calls, group):
    # Process each request and its child events before the parent reads its next message.
    cursor = 0
    for event in calls:
        group.append(event)
        if event["event"] != "model":
            continue
        while cursor < len(group):
            item = group[cursor]
            cursor += 1
            if item["event"] == "model_start":
                request_ms = item["ts"]
            elif item["event"] == "tool_start":
                invocation = item
            elif item["event"] == "tool" and not item.get("is_error"):
                yield request_ms, invocation, item


def _parent_notices(rows):
    # A child can report in a later parent turn or before the parent logs a reply.
    notices = defaultdict(deque)
    for row in rows:
        message = ag._trusted_message(row)
        if message:
            notices[message[1], message[2].rstrip()].append(row)
    return notices


def _tree_calls(seed, steps, links, turn, session):
    group = []
    brain = Path(seed["transcript_path"]).parents[3]
    children = session.children
    notices = session.antigravity.notices
    tasks = {agent.session: agent for agent in turn.agents if agent.session}
    active = set()
    sent = defaultdict(deque)
    calls = _calls(seed, steps, links, turn, deliveries=session.parent_delivery_ms, published=session.published_spans)
    for request_ms, invocation, event in _completed_tools(calls, group):
        sender = event.get("agent_id", seed["session_id"])
        targets = ag.bound_agents(event)
        for child in targets:
            if child in children or child == seed["session_id"]:
                raise Unavailable("Antigravity has a duplicate child launch.")
            children[child] = _launch(brain, child, sender, session.antigravity.snapshots)
            sent[child, sender, None].append((request_ms, invocation))
        # A recipient in a tool argument alone can never authorize a transcript read.
        args = event.get("tool_input")
        if event["tool_name"] == "send_message" and isinstance(args, dict) and isinstance(args.get("Recipient"), str):
            recipient = args["Recipient"]
            text = str(args.get("Message", "")).rstrip()
            if recipient == seed["session_id"]:
                if notices[sender, text]:
                    notice = notices[sender, text].popleft()
                    session.parent_delivery_ms[notice["step_index"]] = _send_time(request_ms, invocation, notice)
                continue
            sent[recipient, sender, text].append((request_ms, invocation))
            targets = [recipient]
        for child in targets:
            if child not in children:
                continue
            task = children[child]
            # A sibling can send before the parent. The recipient transcript determines the order.
            while task.requests:
                request = task.requests[0]
                matches = sent.get((child, request.sender, request.text))
                if not matches:
                    break
                sent_ms = _send_time(*matches.popleft(), request.notice)
                task.requests.popleft()
                task.next_request_ms = max(task.next_request_ms, sent_ms)
                timing = tasks.get(child)
                start = milliseconds(timing.start) if timing else sent_ms
                agent = dict(seed, agent_id=child, parent_agent_id=task.parent, transcript_path=str(task.path), ts=start)
                if child not in active:
                    group.append(dict(agent, event="subagent_start"))
                    active.add(child)
                if request.steps:
                    group.extend(_calls(agent, request.steps, links, timing, child=task, published=session.published_spans))
    if any(queue for (recipient, _, _), queue in sent.items() if recipient in children):
        raise Unavailable("Antigravity could not match a child delivery to the sender.")
    if len(active) < len(turn.agents) or not tasks.keys() <= active:
        raise Unavailable("Antigravity has an unmatched native task.")
    return group


def _notices_before(rows, end):
    start = end
    while start and rows[start - 1].get("type") == "SYSTEM_MESSAGE":
        start -= 1
    return rows[start:end]


def awaiting_reply(notices, end: str) -> bool:
    # Only an active task must answer its notices. A later wake can add a new call.
    return any(ag._trusted_message(row) and not _at_close(milliseconds(row["created_at"]), milliseconds(end)) for row in notices)


def check_deliveries(session, active_parent: str | None) -> None:
    pending = Counter((child, req.sender, req.text) for child, task in session.children.items() for req in task.requests)
    if not pending:
        return
    # An open turn can resume a child or start a relay between children. Defer only those exact sends.
    if active_parent:
        sources = [(active_parent, session.antigravity.rows[session.antigravity.end:])]
        sources.extend((child, req.steps.values()) for child, task in session.children.items() for req in task.requests)
        for sender, steps in sources:
            for step in steps:
                if (step.get("type"), step.get("source")) != ("PLANNER_RESPONSE", "MODEL"):
                    continue
                for call in step.get("tool_calls") or []:
                    args = call.get("args")
                    if call.get("name") == "send_message" and isinstance(args, dict) and isinstance(args.get("Recipient"), str):
                        pending[args["Recipient"], sender, str(args.get("Message", "")).rstrip()] -= 1
    if any(count > 0 for count in pending.values()):
        raise Unavailable("Antigravity has an unmatched child request.")
    # A verified send in an open turn can resume a child after an interrupted tool call.
    session.pending_tools.difference_update(child for child, task in session.children.items() if task.requests)


def _messages_before(rows, index, policy):
    texts = [row["content"] for row in _notices_before(rows, index) if ag._trusted_message(row)]
    return [ag._task_message(text, policy)[0] for text in texts] if policy else texts


def _inline_messages(rows, inline, events, policy):
    # The native reader collects system messages after the last input. Keep the ones before it, too.
    for event in events:
        if not inline:
            break
        if event["event"] != "model" or event.get("agent_id"):
            continue
        received = []
        while inline and inline[0]["step_index"] < int(event["message_id"]):
            notice = inline.pop(0)
            received.extend(_messages_before(rows, notice["step_index"], policy))
            received.append(notice["content"])
        if received:
            event["received"] = received + event.get("received", [])


class Transcript:
    """Use one ACP snapshot per export. Read late replies again on the next export."""

    def __init__(self, path: Path):
        self.snapshots = {"": _steps(path)}
        self.rows = list(self.snapshots[""].values())
        self.inputs = [i for i, row in enumerate(self.rows)
                       if row.get("type") == "USER_INPUT" and row.get("source") == "USER_EXPLICIT"]
        self.notices = _parent_notices(self.rows)
        self.unanswered = []
        self.end = 0


def events(path: Path, turn: Turn, seed: dict, rules, links: list[Link], session) -> list[dict]:
    if session.antigravity is None:
        session.antigravity = Transcript(path)
    rows, inputs = session.antigravity.rows, session.antigravity.inputs
    match = re.fullmatch(re.escape(turn.session) + r":turn:([1-9][0-9]*)", turn.native_turn)
    if not match:
        raise Unavailable("The Antigravity turn has no matching user step.")
    offset = int(match[1]) - 1 + turn.acp_input_offset
    following = offset + 1 + len(turn.inline_inputs)
    if offset < 0 or following > len(inputs):
        raise Unavailable("The Antigravity turn has no matching user step.")
    start = inputs[offset]
    end = inputs[following] if following < len(inputs) else len(rows)
    session.antigravity.end = end
    inline = [rows[i] for i in inputs[offset + 1:following]]
    if any(not marker or marker not in row["content"] for marker, row in zip(turn.inline_inputs, inline)):
        raise Unavailable("Antigravity could not verify an in-turn delivery.")
    prompt = rows[start]
    if turn.opening_prompt and turn.opening_prompt not in prompt["content"]:
        raise Unavailable("The Antigravity prompt does not match the T3 turn.")
    step = prompt["step_index"] + 1
    seed.update(harness="antigravity", turn_id=f"step-{step}", transcript_path=str(path))
    group = [dict(seed, event="turn_start", prompt=prompt["content"])]
    steps = {row["step_index"]: row for row in _notices_before(rows, start) + rows[start:end]}
    group.extend(_tree_calls(seed, steps, links, turn, session))

    def prior(agent, indexes):
        task_tools = session.task_tools
        return {index: task_tools[agent, index] for index in indexes if (agent, index) in task_tools}

    prepared, policies = ag.enrich_antigravity_events(group, rules=rules, prior=prior, snapshots=session.antigravity.snapshots)
    for event in prepared:
        if event["event"] == "subagent_start":
            child = session.children[event["agent_id"]]
            child.name = event.get("agent_name") or child.name
            if child.name:
                event["agent_name"] = child.name
    # A notice between turns belongs to the request after the next prompt.
    policy = policies.get("")
    prepared[0]["received"] = session.antigravity.unanswered + _messages_before(rows, start, policy)
    _inline_messages(rows, inline, prepared, policy)
    if turn.status not in STOPPED and (inline or (end == len(rows) and awaiting_reply(_notices_before(rows, end), turn.end))):
        raise Unavailable("Antigravity has no reply to an in-turn message yet.")
    # A stop can interrupt the response after a delivery. The next request still sees that input.
    session.antigravity.unanswered = []
    for notice in inline:
        session.antigravity.unanswered.extend(_messages_before(rows, notice["step_index"], policy))
        session.antigravity.unanswered.append(notice["content"])
    return prepared
