"""Translate Antigravity ACP steps into the events that the CLI reader accepts."""

from __future__ import annotations

import json
import re
from pathlib import Path

from judgment_core import antigravity_transcript as ag
from judgment_core.rows import records
from t3.store import Link, Turn, Unavailable, milliseconds


def _children(output: str, cwd: Path) -> list[str]:
    # The launch JSON can have a trailing note. Never follow a file URI from a tool result.
    match = re.match(r"Created the following subagents?:\s*", output)
    value, _ = json.JSONDecoder().raw_decode(output, match.end() if match else 0)
    if isinstance(value, dict):
        value = value.get("subagents", [value])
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


def _call_id(name: str, output: str, step: int, links: list[Link]) -> str:
    # A T3 result identifies the native invocation even when ACP omits the tool ID.
    if name in ("mcp_t3-code_delegate_task", "mcp_t3-code_t3_thread_send") and output.startswith("{"):
        result = json.loads(output)
        for link in links:
            if not link.call_id:
                continue
            if link.message:
                if result.get("messageId") == link.message and result.get("threadId") == link.child:
                    return link.call_id
            elif result.get("taskId") == link.task and result.get("childThreadId") == link.child:
                return link.call_id
    return f"step-{step}"


def _calls(seed: dict, steps: dict, first_step: int, links: list[Link]):
    for i, row in steps.items():
        if (row.get("type"), row.get("source")) not in (("PLANNER_RESPONSE", "MODEL"), ("ERROR_MESSAGE", "SYSTEM")):
            continue
        when = milliseconds(row["created_at"])
        first = i
        while first > first_step and steps.get(first - 1, {}).get("type") == "SYSTEM_MESSAGE":
            first -= 1
        yield dict(seed, event="model_start", ts=when, message_id=str(first))
        for number, call in enumerate(row.get("tool_calls") or [], i + 1):
            result = steps.get(number, {})
            if result.get("type") != "GENERIC" or result.get("source") != "MODEL":
                raise Unavailable("Antigravity has no matching result at the tool step.")
            output = ag._GENERIC_META.sub("", result.get("content") or "")
            failed = result.get("status") in ("FAILED", "ERROR", "CANCELED")
            call_id = _call_id(call["name"], output, number, [] if failed else links)
            tool = dict(seed, message_id=str(number), tool_call_id=call_id,
                        tool_name=call["name"], tool_input=call.get("args", {}), ts=when)
            yield dict(tool, event="tool_start")
            if not failed and call["name"] == "invoke_subagent":
                tool["bind_agent"] = _children(output, Path(seed["cwd"]))
            yield dict(tool, event="tool", ts=milliseconds(result["created_at"]), tool_output=output, is_error=failed)
        yield dict(seed, event="model", ts=when, message_id=str(first))


def events(path: Path, turn: Turn, seed: dict, rules, links: list[Link]) -> list[dict]:
    rows = records(path)
    match = re.fullmatch(re.escape(turn.session) + r":turn:([1-9][0-9]*)", turn.native_turn)
    inputs = [i for i, row in enumerate(rows) if row.get("type") == "USER_INPUT" and row.get("source") == "USER_EXPLICIT"]
    if not match or int(match[1]) > len(inputs):
        raise Unavailable("The Antigravity turn has no matching user step.")
    offset = int(match[1]) - 1
    start = inputs[offset]
    end = inputs[offset + 1] if offset + 1 < len(inputs) else len(rows)
    prompt = rows[start]
    step = prompt["step_index"] + 1
    seed.update(harness="antigravity", turn_id=f"step-{step}", transcript_path=str(path))
    group = [dict(seed, event="turn_start", prompt=prompt["content"])]
    group.extend(_calls(seed, {row["step_index"]: row for row in rows[start:end]}, step, links))
    seen = {turn.session}
    brain = path.parents[3]
    for event in group:
        for child in ag.bound_agents(event):
            log = brain / child / ".system_generated/logs/transcript_full.jsonl"
            if child in seen or log.resolve() != log or not log.is_file():
                raise Unavailable("Antigravity has no unique child transcript.")
            seen.add(child)
            steps = {row["step_index"]: row for row in records(log)}
            parent = event.get("agent_id", turn.session)
            if ag._step0_sender(steps) != parent or any(row.get("type") == "USER_INPUT" for row in steps.values()):
                raise Unavailable("Antigravity could not verify the sender of a child task.")
            agent = dict(seed, agent_id=child, parent_agent_id=parent, transcript_path=str(log), ts=event["ts"])
            group.append(dict(agent, event="subagent_start"))
            group.extend(_calls(agent, steps, 0, links))
    if len(seen) - 1 < len(turn.agents):
        raise Unavailable("Antigravity has an unmatched native task.")
    prepared, _ = ag.enrich_antigravity_events(group, rules=rules, prior=lambda agent, steps: {})
    return prepared
