"""Match Antigravity PostInvocation hooks to model responses in their own transcript."""

from __future__ import annotations

import re
from pathlib import Path

from judgment_core.rows import records

_MESSAGE = re.compile(r"\[Message\] timestamp=\S+ sender=([A-Za-z0-9_-]+) priority=\S+ content=(.*?)</SYSTEM_MESSAGE>", re.S)


def _steps(events: list[dict]) -> dict[int, dict]:
    path = next((e["transcript_path"] for e in events if e.get("transcript_path")), "")
    if not path:
        return {}
    transcript = Path(path)
    conversation = events[0].get("agent_id") or events[0]["session_id"]
    if transcript.parent.parts[-3:] != (conversation, ".system_generated", "logs"):
        return {}
    if transcript.name not in ("transcript.jsonl", "transcript_full.jsonl"):
        return {}
    rows = records(transcript, since_ms=events[0].get("ts"))
    return {row["step_index"]: row for row in rows if isinstance(row.get("step_index"), int)}


def wake_sender(event: dict) -> str:
    """Only a message at this exact step can resume a background turn."""
    step = event.get("message_id")
    if not isinstance(step, str) or not step.isdecimal():
        return ""
    row = _steps([event]).get(int(step), {})
    if row.get("type") != "SYSTEM_MESSAGE":
        return ""
    match = _MESSAGE.search(str(row.get("content") or ""))
    return match.group(1) if match else ""


def _response(rows: dict[int, dict], step: int) -> tuple[dict, list[str]]:
    """Only system messages can precede this response. Never cross a prompt or a missing step."""
    messages = []
    while step in rows:
        row = rows[step]
        if row.get("type") == "PLANNER_RESPONSE" and row.get("source") == "MODEL":
            return row, messages
        if row.get("type") != "SYSTEM_MESSAGE":
            break
        text = row.get("content")
        if isinstance(text, str) and _MESSAGE.search(text):
            messages.append(text)
        step += 1
    return {}, []


def _model_fields(row: dict) -> dict:
    out = {}
    if isinstance(row.get("content"), str):
        out["output"] = row["content"]
    if isinstance(row.get("thinking"), str) and row["thinking"]:
        out["reasoning"] = [row["thinking"]]
    if row.get("status") in ("ERROR", "FAILED", "CANCELED"):
        out["is_error"] = True
    usage = {}
    # Antigravity reports non-cached input separately from the cache read.
    for source, dest in (("input_tokens", "input_tokens"), ("cache_read_tokens", "cache_read_input_tokens"),
                         ("output_tokens", "output_tokens"), ("thinking_tokens", "reasoning_tokens")):
        value = row.get(source)
        if type(value) is int and value >= 0:
            usage[dest] = value
    if usage:
        out["usage"] = usage
    return out


def _enrich_agent(events: list[dict], launch: dict) -> None:
    rows = _steps(events)
    child = None
    calls = {}
    start = None
    first_tool = None
    first_request = True
    for event in events:
        kind = event["event"]
        if kind == "subagent_start" and child is None:
            child = event
            args = launch.get("tool_input")
            if isinstance(args, dict):
                child.update(prompt=args.get("Prompt"), agent_name=args.get("Role"), agent_type=args.get("TypeName"))
            if launch.get("agent_id"):
                child["parent_agent_id"] = launch["agent_id"]
        elif kind == "model_start":
            calls = {}
            start = event
            first_tool = None
        elif kind in ("tool_start", "tool") and event.get("tool_call_id"):
            # The transcript lacks call IDs. Use the hook arguments, which already passed the capture policy.
            call_id = event["tool_call_id"]
            first_tool = first_tool or event.get("ts")
            calls[call_id] = {"id": call_id, "name": event.get("tool_name"), "arguments": event.get("tool_input")}
        elif kind == "model":
            if start and start.get("message_id") == event.get("message_id"):
                # The post hook runs after the tools, even when the model has already returned.
                event.update(start_ts=start.get("ts"), end_ts=first_tool or event.get("ts"))
            start = None
            if calls:
                event["tool_calls"] = list(calls.values())
                calls = {}
            row, messages = _response(rows, int(event["message_id"]))
            event.update(_model_fields(row))
            if child is not None and messages and first_request:
                initial = _MESSAGE.search(messages.pop(0))
                child["prompt"] = child.get("prompt") or initial.group(2).rstrip()
                if initial.group(1) != child["session_id"] and not child.get("parent_agent_id"):
                    child["parent_agent_id"] = initial.group(1)
            first_request = False
            if messages:
                event["received"] = messages


def enrich_antigravity_events(events: list[dict]) -> list[dict]:
    """Keep callback order across agents. Each conversation has independent step numbers."""
    out = [dict(event) for event in events]
    launches = {e["bind_agent"]: e for e in out if e.get("bind_agent") and e.get("tool_name") == "invoke_subagent"}
    agents = {}
    for event in out:
        agents.setdefault(event.get("agent_id"), []).append(event)
    for agent, group in agents.items():
        _enrich_agent(group, launches.get(agent, {}))
    return out
