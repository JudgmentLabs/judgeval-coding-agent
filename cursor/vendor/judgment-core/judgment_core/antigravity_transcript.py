"""Match Antigravity PostInvocation hooks to model responses in their own transcript."""

from __future__ import annotations

import re
from pathlib import Path

from judgment_core.rows import records

_MESSAGE = re.compile(r"<SYSTEM_MESSAGE>\s*\[Message\] timestamp=\S+ sender=([A-Za-z0-9_/-]+) priority=\S+ content=(.*?)</SYSTEM_MESSAGE>", re.S)
_MESSAGE_HEAD = re.compile(r"(<SYSTEM_MESSAGE>\s*\[Message\] timestamp=\S+ sender=([A-Za-z0-9_/-]+) priority=\S+ content=)(.*?)(</SYSTEM_MESSAGE>)", re.S)
_IDLE = re.compile(r"Subagent ([0-9a-fA-F-]{36}) has gone idle\.(?:\s|$)")
_TASK_START = re.compile(r"(?:^|\n)Tool is running as a background task with task id:\s*([A-Za-z0-9_/-]+)")
_GENERIC_META = re.compile(r"^(?:(?:Created|Completed) At:[^\n]*\n)+")
_BLANKED = {
    "[REDACTED:custom_path]": "custom_path",
    "[REDACTED:custom_command]": "custom_command",
}


def _steps(events: list[dict]) -> dict[int, dict]:
    path = next((e["transcript_path"] for e in events if e.get("transcript_path")), "")
    if not isinstance(path, str) or not path:
        return {}
    transcript = Path(path)
    conversation = events[0].get("agent_id") or events[0]["session_id"]
    if transcript.parent.parts[-3:] != (conversation, ".system_generated", "logs"):
        return {}
    if transcript.name not in ("transcript.jsonl", "transcript_full.jsonl"):
        return {}
    rows = records(transcript, since_ms=events[0].get("ts"))
    return {row["step_index"]: row for row in rows if isinstance(row.get("step_index"), int)}


def _step_index(event: dict) -> int | None:
    step = event.get("message_id")
    return int(step) if isinstance(step, str) and len(step) <= 16 and step.isdecimal() else None


def _turn_step(turn_id: str) -> int | None:
    if isinstance(turn_id, str) and turn_id.startswith("step-"):
        rest = turn_id[5:]
        if rest.isdecimal() and len(rest) <= 16:
            return int(rest)
    return None


def _is_task_sender(sender: str) -> bool:
    return "/" in sender


def _has_user_input_between(rows: dict[int, dict], start: int, end: int) -> bool:
    return any(start < idx < end and row.get("type") == "USER_INPUT" for idx, row in rows.items())


def _task_created_step(rows: dict[int, dict], task_id: str) -> int | None:
    for step, row in rows.items():
        if row.get("type") != "GENERIC":
            continue
        content = row.get("content")
        if not isinstance(content, str):
            continue
        match = _TASK_START.search(content)
        if match and match.group(1) == task_id:
            return step
    return None


def wake_kind(event: dict, previous: str = "") -> tuple[str, str]:
    """Identify a trusted wake message at this exact step for background turn resumption."""
    step = _step_index(event)
    prev_step = _turn_step(previous)
    if step is None or prev_step is None or step <= prev_step:
        return "", ""
    rows = _steps([event])
    if _has_user_input_between(rows, prev_step, step):
        return "", ""
    row = rows.get(step, {})
    if row.get("type") != "SYSTEM_MESSAGE" or row.get("source") != "SYSTEM":
        return "", ""
    match = _MESSAGE.search(str(row.get("content") or ""))
    if not match:
        return "", ""
    sender, body = match.group(1), match.group(2)
    if sender == "system":
        # The host names the idle child in the notice. The caller also checks the child's turn.
        idle = _IDLE.match(body)
        return ("agent", idle.group(1)) if idle else ("system", "system")
    if _is_task_sender(sender):
        owner = event.get("agent_id") or event["session_id"]
        if sender.partition("/")[0] != owner:
            return "", ""
        created = _task_created_step(rows, sender)
        if created is not None and created < prev_step:
            return "", ""
        return "task", sender
    return "agent", sender


def wake_sender(event: dict) -> str:
    """Only a message at this exact step can identify the agent that woke this conversation."""
    step = _step_index(event)
    if step is None:
        return ""
    row = _steps([event]).get(step, {})
    if row.get("type") != "SYSTEM_MESSAGE" or row.get("source") != "SYSTEM":
        return ""
    match = _MESSAGE.search(str(row.get("content") or ""))
    if not match:
        return ""
    sender = match.group(1)
    if sender == "system":
        idle = _IDLE.match(match.group(2))
        return idle.group(1) if idle else ""
    return "" if _is_task_sender(sender) else sender


def _step0_sender(rows: dict[int, dict]) -> str:
    row = rows.get(0, {})
    if row.get("type") != "SYSTEM_MESSAGE" or row.get("source") != "SYSTEM":
        return ""
    match = _MESSAGE.search(str(row.get("content") or ""))
    if not match:
        return ""
    sender = match.group(1)
    return "" if sender == "system" or _is_task_sender(sender) else sender


def _response(rows: dict[int, dict], step: int) -> tuple[dict, list[str]]:
    """Only system messages can precede this response or error. Never cross a prompt or a missing step."""
    messages = []
    while step in rows:
        row = rows[step]
        if row.get("type") == "PLANNER_RESPONSE" and row.get("source") == "MODEL":
            return row, messages
        if row.get("type") == "ERROR_MESSAGE" and row.get("source") == "SYSTEM":
            return row, messages
        if row.get("type") != "SYSTEM_MESSAGE" or row.get("source") != "SYSTEM":
            break
        text = row.get("content")
        if isinstance(text, str) and _MESSAGE.search(text):
            messages.append(text)
        step += 1
    return {}, []


def _model_fields(row: dict) -> dict:
    if row.get("type") == "ERROR_MESSAGE" and row.get("source") == "SYSTEM":
        return {"is_error": True}
    out = {}
    if isinstance(row.get("model"), str) and row["model"]:
        out["model"] = row["model"]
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


def _task_origins(events: list[dict], rows: dict[int, dict]) -> tuple[set[str], dict[str, str]]:
    """Classify background tasks created in this turn by the redaction status of their creating tool step."""
    by_step: dict[int, list[dict]] = {}
    for event in events:
        if event.get("event") in ("tool_start", "tool"):
            step = _step_index(event)
            if step is not None:
                by_step.setdefault(step, []).append(event)
    safe: set[str] = set()
    blocked: dict[str, str] = {}
    unverified: set[str] = set()
    for step, row in rows.items():
        if row.get("type") != "GENERIC":
            continue
        content = row.get("content")
        if not isinstance(content, str):
            continue
        match = _TASK_START.search(content)
        if not match:
            continue
        task_id = match.group(1)
        tools = by_step.get(step)
        if not tools:
            unverified.add(task_id)
            continue
        rule = next(
            (
                _BLANKED[val]
                for e in tools
                for val in (e.get("tool_input"), e.get("tool_output"))
                if isinstance(val, str) and val in _BLANKED
            ),
            "",
        )
        if rule:
            blocked[task_id] = rule
            continue
        if all(
            not e.get("redaction_error")
            and e.get("capture") != "metadata"
            and isinstance(e.get("tool_input"), dict)
            and e.get("tool_name") != "manage_task"
            for e in tools
        ):
            safe.add(task_id)
        else:
            unverified.add(task_id)
    safe -= set(blocked) | unverified
    return safe, blocked


def _task_generic_output(rows: dict[int, dict], step: int | None, task_id: str) -> str | None:
    if step is None:
        return None
    row = rows.get(step, {})
    if row.get("type") != "GENERIC":
        return None
    content = row.get("content")
    if not isinstance(content, str):
        return None
    body = _GENERIC_META.sub("", content)
    return body if task_id in body else None


def _sanitize_message(text: str, safe_tasks: set[str], blocked_tasks: dict[str, str], full_capture: bool) -> str:
    if full_capture:
        return text

    def _replace(match: re.Match) -> str:
        sender = match.group(2)
        if not _is_task_sender(sender) or sender in safe_tasks:
            return match.group(0)
        rule = blocked_tasks.get(sender, "task_output")
        return f"{match.group(1)}[REDACTED:{rule}]\n{match.group(4)}"

    return _MESSAGE_HEAD.sub(_replace, text)


def _bound_agents(event: dict) -> list[str]:
    raw = event.get("bind_agent")
    if isinstance(raw, str) and raw:
        return [raw]
    if isinstance(raw, list):
        return [item for item in raw if isinstance(item, str) and item]
    return []


def _launch_specs(event: dict, targets: list[str]) -> dict[str, dict]:
    args = event.get("tool_input")
    subagents = args.get("Subagents") if isinstance(args, dict) and isinstance(args.get("Subagents"), list) else None
    specs = {}
    for index, target in enumerate(targets):
        if subagents is not None:
            spec = subagents[index] if len(targets) == len(subagents) and isinstance(subagents[index], dict) else {}
        else:
            spec = args if len(targets) == 1 and isinstance(args, dict) else {}
        specs[target] = {"parent_agent_id": event.get("agent_id"), "args": spec}
    return specs


def _enrich_agent(events: list[dict], launch: dict, full_capture: bool) -> None:
    rows = _steps(events)
    safe_tasks, blocked_tasks = (set(), {}) if full_capture else _task_origins(events, rows)
    step0_parent = _step0_sender(rows)
    child = None
    calls = {}
    claimed = set()
    start = None
    first_tool = None
    first_request = True
    for event in events:
        kind = event["event"]
        if kind == "subagent_start" and child is None:
            child = event
            args = launch.get("args")
            if isinstance(args, dict):
                if args.get("Prompt") and not child.get("prompt"):
                    child["prompt"] = args["Prompt"]
                if args.get("Role"):
                    child["agent_name"] = args["Role"]
                if args.get("TypeName"):
                    child["agent_type"] = args["TypeName"]
            parent = launch.get("parent_agent_id") or child.get("parent_agent_id") or step0_parent
            if isinstance(parent, str) and parent and parent not in (child["session_id"], child.get("agent_id")):
                child["parent_agent_id"] = parent
        elif kind == "model_start":
            calls = {}
            start = event
            first_tool = None
        elif kind in ("tool_start", "tool") and event.get("tool_call_id"):
            if (
                kind == "tool"
                and event.get("tool_name") == "manage_task"
                and not full_capture
                and not event.get("is_error")
                and event.get("capture") != "metadata"
                and not event.get("redaction_error")
            ):
                args = event.get("tool_input")
                task_id = args.get("TaskId") if isinstance(args, dict) and isinstance(args.get("TaskId"), str) else ""
                if task_id and task_id in safe_tasks:
                    restored = _task_generic_output(rows, _step_index(event), task_id)
                    if restored is not None:
                        event["tool_output"] = restored
                elif task_id and task_id in blocked_tasks:
                    event["tool_output"] = f"[REDACTED:{blocked_tasks[task_id]}]"
                elif event.get("tool_output") not in (None, ""):
                    event["tool_output"] = "[REDACTED:task_output]"
            # The transcript lacks call IDs. Use the hook arguments, which already passed the capture policy.
            call_id = event["tool_call_id"]
            # A background tool can finish after the next invocation starts.
            if call_id in claimed:
                continue
            first_tool = first_tool or event.get("ts")
            calls[call_id] = {"id": call_id, "name": event.get("tool_name"), "arguments": event.get("tool_input")}
        elif kind == "model":
            if start and start.get("message_id") == event.get("message_id"):
                # The post hook runs after the tools, even when the model has already returned.
                event.update(start_ts=start.get("ts"), end_ts=first_tool or event.get("ts"))
            start = None
            if calls:
                event["tool_calls"] = list(calls.values())
                claimed.update(calls)
                calls = {}
            step = _step_index(event)
            if step is None:
                continue
            row, messages = _response(rows, step)
            messages = [_sanitize_message(item, safe_tasks, blocked_tasks, full_capture) for item in messages]
            event.update(_model_fields(row))
            if row and row.get("type") == "PLANNER_RESPONSE" and not event.get("output") and not event.get("tool_calls"):
                # The CLI can report DONE for an empty response and reject it in the next step.
                following = rows.get(row["step_index"] + 1, {})
                if (following.get("source") == "SYSTEM" and following.get("type") == "ERROR_MESSAGE"
                        and str(following.get("error") or "").startswith("model output error:")):
                    event["is_error"] = True
            if child is not None and messages and first_request:
                initial = _MESSAGE.search(messages[0])
                if initial and initial.group(1) == (child.get("parent_agent_id") or child["session_id"]):
                    messages.pop(0)
                    child["prompt"] = child.get("prompt") or initial.group(2).rstrip()
                elif not child.get("prompt"):
                    # A peer resumed this agent. Keep the sender in the first input.
                    child["prompt"] = messages.pop(0)
            first_request = False
            if messages:
                event["received"] = messages
    if child is None and events and events[0].get("agent_id"):
        parent = launch.get("parent_agent_id") or events[0].get("parent_agent_id") or step0_parent
        if isinstance(parent, str) and parent and parent not in (events[0]["session_id"], events[0].get("agent_id")):
            events[0]["parent_agent_id"] = parent


def enrich_antigravity_events(events: list[dict]) -> list[dict]:
    """Keep callback order across agents. Each conversation has independent step numbers."""
    full_capture = bool(events) and all(event.get("capture") == "full" for event in events)
    out = []
    seen = set()
    launches = {}
    agents = {}
    for original in events:
        event = dict(original)
        agent = event.get("agent_id")
        native_id = event.get("tool_call_id") or event.get("message_id")
        if native_id:
            key = (agent, event["event"], native_id)
            if key in seen:
                continue
            seen.add(key)
        if event.get("event") == "tool" and event.get("tool_name") == "invoke_subagent" and not event.get("is_error"):
            targets = _bound_agents(event)
            for target, spec in _launch_specs(event, targets).items():
                launches.setdefault(target, spec)
        out.append(event)
        agents.setdefault(agent, []).append(event)
    for agent, group in agents.items():
        _enrich_agent(group, launches.get(agent, {}), full_capture)
    return out
