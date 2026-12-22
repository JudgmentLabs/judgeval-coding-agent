"""Translate Antigravity ACP steps into the events that the CLI reader accepts."""

from __future__ import annotations

import json
import re
from collections import deque
from dataclasses import dataclass
from pathlib import Path

from judgment_core import antigravity_transcript as ag
from judgment_core.rows import records
from t3.store import Link, NativeAgent, Turn, Unavailable, milliseconds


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


def _call_id(call: dict, output: str, step: int, links: list[Link]) -> str:
    # A T3 result identifies the native invocation even when ACP omits the tool ID.
    if not links or not call["name"].startswith("mcp_t3-code_"):
        return f"step-{step}"
    name = call["name"].removeprefix("mcp_t3-code_")
    if name == "tool_call" and isinstance(call.get("args"), dict):
        name = call["args"].get("name")
    if name in ("delegate_task", "t3_thread_send") and output.startswith("{"):
        result = json.loads(output)
        for link in links:
            if not link.call_id:
                continue
            if link.message:
                if (name == "t3_thread_send" and result.get("messageId") == link.message and result.get("threadId") == link.child
                        and result.get("runId") == link.child_run):
                    return link.call_id
            elif name == "delegate_task" and result.get("taskId") == link.task and result.get("childThreadId") == link.child:
                return link.call_id
    return f"step-{step}"


def _calls(seed: dict, steps: dict, first_step: int, links: list[Link], turn: Turn | NativeAgent | None = None):
    tools = {tool.call_id: tool for tool in turn.tools} if isinstance(turn, Turn) else {}
    ready = seed["ts"]
    for i, row in steps.items():
        if (row.get("type"), row.get("source")) not in (("PLANNER_RESPONSE", "MODEL"), ("ERROR_MESSAGE", "SYSTEM")):
            continue
        previous = steps.get(i - 1, {})
        if (row["type"] == "ERROR_MESSAGE" and str(row.get("error", "")).startswith("model output error:")
                and previous.get("type") == "PLANNER_RESPONSE" and not previous.get("content") and not previous.get("tool_calls")):
            # The shared reader marks the preceding empty response as failed. This record describes that same call.
            continue
        # ACP timestamps mark step starts and can round down to the previous second.
        when = max(ready, milliseconds(row["created_at"]))
        following = steps.get(i + 1, {}).get("created_at")
        end = milliseconds(following) if following else milliseconds(turn.end) if turn else when
        first = i
        while first > first_step and steps.get(first - 1, {}).get("type") == "SYSTEM_MESSAGE":
            first -= 1
        yield dict(seed, event="model_start", ts=when, message_id=str(first))
        for number, call in enumerate(row.get("tool_calls") or [], i + 1):
            result = steps.get(number, {})
            if result.get("type") != "GENERIC" or result.get("source") != "MODEL":
                raise Unavailable("Antigravity has no matching result at the tool step.")
            output = ag._GENERIC_META.sub("", result.get("content") or "")
            body = output.partition("\n")[2] if output.startswith("Duration: ") else output
            failed = result.get("status") in ("FAILED", "ERROR", "CANCELED")
            call_id = _call_id(call, body, number, [] if failed else links)
            timing = tools.get(call_id)
            step_start = milliseconds(result["created_at"])
            tool_start = milliseconds(timing.start) if timing and timing.start else step_start
            ready = max(ready, milliseconds(timing.end) if timing and timing.end else step_start)
            tool = dict(seed, message_id=str(number), tool_call_id=call_id,
                        tool_name=call["name"], tool_input=call.get("args", {}), ts=tool_start)
            yield dict(tool, event="tool_start")
            if not failed and call["name"] == "invoke_subagent":
                tool["bind_agent"] = _children(body, Path(seed["cwd"]))
            yield dict(tool, event="tool", ts=step_start, tool_output=output, is_error=failed)
        yield dict(seed, event="model", ts=max(when, end), message_id=str(first))


@dataclass
class Child:
    path: Path
    parent: str
    requests: deque[dict]
    name: str | None = None


def _launch(brain: Path, child: str, parent: str) -> Child:
    log = brain / child / ".system_generated/logs/transcript_full.jsonl"
    if log.resolve() != log or not log.is_file():
        raise Unavailable("Antigravity has no verified child transcript.")
    steps = {row["step_index"]: row for row in records(log)}
    if next(iter(steps), None) != 0 or ag._step0_sender(steps) != parent or any(row.get("type") == "USER_INPUT" for row in steps.values()):
        raise Unavailable("Antigravity could not verify the sender of a child task.")
    # Each agent message starts a new request. Task notices and system events stay with it.
    requests = deque()
    for index, row in steps.items():
        message = ag._trusted_message(row)
        if message and message[1] != "system" and not ag._is_task_sender(message[1]):
            requests.append({})
        requests[-1][index] = row
    return Child(log, parent, requests)


def _child_calls(group, brain, seed, links, children, tasks):
    active = set()
    for event in group:
        if event["event"] != "tool" or event.get("is_error"):
            continue
        sender = event.get("agent_id", seed["session_id"])
        targets = ag.bound_agents(event)
        for child in targets:
            if child in children or child == seed["session_id"]:
                raise Unavailable("Antigravity has a duplicate child launch.")
            children[child] = _launch(brain, child, sender)
        # A recipient in a tool argument alone can never authorize a transcript read.
        args = event.get("tool_input")
        if event["tool_name"] == "send_message" and isinstance(args, dict) and args.get("Recipient") in children:
            targets = [args["Recipient"]]
        for child in targets:
            task = children[child]
            if not task.requests:
                raise Unavailable("Antigravity has no matching child delivery.")
            steps = task.requests.popleft()
            first = next(iter(steps))
            message = ag._trusted_message(steps[first])
            if message[1] != sender or (first and message[2].rstrip() != str(args.get("Message", "")).rstrip()):
                raise Unavailable("Antigravity could not match a child delivery to the sender.")
            timing = tasks.get(child)
            start = milliseconds(timing.start) if timing else event["ts"]
            agent = dict(seed, agent_id=child, parent_agent_id=task.parent, transcript_path=str(task.path), ts=start)
            if child not in active:
                group.append(dict(agent, event="subagent_start"))
                active.add(child)
            group.extend(_calls(agent, steps, first, links, timing))
    return active


def _inline_messages(steps, inline, events, policy):
    # The native reader collects system messages after the last input. Keep the ones before it, too.
    for event in events:
        if not inline:
            break
        if event["event"] != "model" or event.get("agent_id"):
            continue
        received = []
        while inline and inline[0]["step_index"] < int(event["message_id"]):
            notice = inline.pop(0)
            before = []
            index = notice["step_index"] - 1
            while steps.get(index, {}).get("type") == "SYSTEM_MESSAGE":
                if ag._trusted_message(steps[index]):
                    text = steps[index]["content"]
                    before.append(ag._task_message(text, policy)[0] if policy else text)
                index -= 1
            received.extend(reversed(before))
            received.append(notice["content"])
        if received:
            event["received"] = received + event.get("received", [])


def events(path: Path, turn: Turn, seed: dict, rules, links: list[Link], children: dict[str, Child], task_tools: dict) -> list[dict]:
    rows = records(path)
    match = re.fullmatch(re.escape(turn.session) + r":turn:([1-9][0-9]*)", turn.native_turn)
    inputs = [i for i, row in enumerate(rows) if row.get("type") == "USER_INPUT" and row.get("source") == "USER_EXPLICIT"]
    if not match:
        raise Unavailable("The Antigravity turn has no matching user step.")
    offset = int(match[1]) - 1 + turn.prior_inline_inputs
    following = offset + 1 + len(turn.inline_inputs)
    if following > len(inputs):
        raise Unavailable("The Antigravity turn has no matching user step.")
    start = inputs[offset]
    end = inputs[following] if following < len(inputs) else len(rows)
    inline = [rows[i] for i in inputs[offset + 1:following]]
    if any(not marker or marker not in row["content"] for marker, row in zip(turn.inline_inputs, inline)):
        raise Unavailable("Antigravity could not verify an in-turn delivery.")
    prompt = rows[start]
    if turn.opening_prompt and turn.opening_prompt not in prompt["content"]:
        raise Unavailable("The Antigravity prompt does not match the T3 turn.")
    step = prompt["step_index"] + 1
    seed.update(harness="antigravity", turn_id=f"step-{step}", transcript_path=str(path))
    group = [dict(seed, event="turn_start", prompt=prompt["content"])]
    steps = {row["step_index"]: row for row in rows[start:end]}
    group.extend(_calls(seed, steps, step, links, turn))
    tasks = {agent.session: agent for agent in turn.agents if agent.session}
    active = _child_calls(group, path.parents[3], seed, links, children, tasks)
    if len(active) < len(turn.agents) or not tasks.keys() <= active:
        raise Unavailable("Antigravity has an unmatched native task.")

    def prior(agent, indexes):
        return {index: task_tools[agent, index] for index in indexes if (agent, index) in task_tools}

    prepared, policies = ag.enrich_antigravity_events(group, rules=rules, prior=prior)
    for event in prepared:
        if event["event"] == "subagent_start":
            child = children[event["agent_id"]]
            child.name = event.get("agent_name") or child.name
            if child.name:
                event["agent_name"] = child.name
    _inline_messages(steps, inline, prepared, policies.get(""))
    return prepared
