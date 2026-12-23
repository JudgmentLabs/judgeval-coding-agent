"""Match Antigravity PostInvocation hooks to model responses in their own transcript."""

from __future__ import annotations

import re
from collections import Counter
from functools import cache
from pathlib import Path
from typing import Callable

from judgment_core import redact
from judgment_core.rows import records

_MESSAGE = re.compile(r"<SYSTEM_MESSAGE>\s*\[Message\] timestamp=\S+ sender=([A-Za-z0-9_/-]+) priority=\S+ content=(.*?)</SYSTEM_MESSAGE>", re.S)
_IDLE = re.compile(r"Subagent ([0-9a-fA-F-]{36}) has gone idle\.(?:\s|$)")
_TASK_START = re.compile(r"Tool is running as a background task with task id:\s*([A-Za-z0-9_/-]+)(?:\s|$)")
_GENERIC_META = re.compile(r"^(?:(?:Created|Completed) At:[^\n]*\n)+")
PriorTools = Callable[[str, set[int]], dict[int, list[dict]]]
_TaskRule = Callable[[str], str]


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


def _task_starts(rows: dict[int, dict]) -> dict[str, int | None]:
    """Accept only the launch record at the start of a tool result. Repeated IDs are ambiguous."""
    steps = {}
    for step, row in rows.items():
        if row.get("type") != "GENERIC" or not isinstance(row.get("content"), str):
            continue
        match = _TASK_START.match(_GENERIC_META.sub("", row["content"]))
        if match:
            task = match.group(1)
            steps[task] = step if task not in steps else None
    return steps


def _trusted_message(row: dict) -> re.Match[str] | None:
    if row.get("type") != "SYSTEM_MESSAGE" or row.get("source") != "SYSTEM":
        return None
    return _MESSAGE.search(str(row.get("content") or ""))


def wake_kind(event: dict, previous: str = "") -> tuple[str, str]:
    """Identify a trusted wake message at this exact step for background turn resumption."""
    step = _step_index(event)
    prev_step = _turn_step(previous)
    if step is None or prev_step is None or step <= prev_step:
        return "", ""
    rows = _steps([event])
    if _has_user_input_between(rows, prev_step, step):
        return "", ""
    match = _trusted_message(rows.get(step, {}))
    if not match:
        return "", ""
    sender, body = match.groups()
    if sender == "system":
        # The host names the idle child in the notice. The caller also checks the child's turn.
        idle = _IDLE.match(body)
        return ("agent", idle.group(1)) if idle else ("system", "system")
    if _is_task_sender(sender):
        owner = event.get("agent_id") or event["session_id"]
        if sender.partition("/")[0] != owner:
            return "", ""
        created = _task_starts(rows).get(sender)
        if created is None or not prev_step <= created < step:
            return "", ""
        return "task", sender
    return "agent", sender


def wake_sender(event: dict) -> str:
    """Only a message at this exact step can identify the agent that woke this conversation."""
    step = _step_index(event)
    if step is None:
        return ""
    match = _trusted_message(_steps([event]).get(step, {}))
    if not match:
        return ""
    sender = match.group(1)
    if sender == "system":
        idle = _IDLE.match(match.group(2))
        return idle.group(1) if idle else ""
    return "" if _is_task_sender(sender) else sender


def _step0_sender(rows: dict[int, dict]) -> str:
    match = _trusted_message(rows.get(0, {}))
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


def _task_policy(events: list[dict], rows: dict[int, dict], rules: redact.Ruleset, prior: PriorTools) -> _TaskRule:
    """A result can replay only if its recorded launch and the current project rules both allow it."""
    agent = str(events[0].get("agent_id") or "")
    owner = agent or events[0]["session_id"]
    starts = _task_starts(rows)
    current: dict[int, list[dict]] = {}
    for event in events:
        step = _step_index(event)
        if event.get("event") in ("tool_start", "tool") and step is not None:
            current.setdefault(step, []).append(event)

    @cache
    def earlier() -> dict[int, list[dict]]:
        steps = {step for step in starts.values() if step is not None and step not in current}
        return prior(agent, steps)

    @cache
    def rule(task: str) -> str:
        step = starts.get(task)
        if step is None or task.partition("/")[0] != owner:
            return "task_output"
        tools = current.get(step) or earlier().get(step, [])
        if not tools or not tools[0].get("tool_call_id") or len({event.get("tool_call_id") for event in tools}) != 1:
            return "task_output"
        for event in tools:
            args = event.get("tool_input")
            name = event.get("tool_name")
            if event.get("redaction_error") or event.get("capture") == "metadata" or name == "manage_task":
                return "task_output"
            # call_rule recognizes both saved placeholders and a new rule for an earlier call.
            found = redact.call_rule(name, args, rules)
            if found:
                return found
            if not isinstance(args, dict):
                return "task_output"
        return ""

    return rule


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
    return body if body.split("\n", 1)[0] == f"Task: {task_id}" else None


def _launch_notice(event: dict, rows: dict[int, dict], rule: _TaskRule | None) -> str:
    """Keep the native launch notice separate from the final tool output."""
    step = _step_index(event)
    row = rows.get(step, {}) if step is not None else {}
    if row.get("type") != "GENERIC" or row.get("source") != "MODEL" or row.get("status") != "RUNNING":
        return ""
    match = _TASK_START.match(_GENERIC_META.sub("", str(row.get("content") or "")))
    if not match or match[1].partition("/")[0] != (event.get("agent_id") or event["session_id"]):
        return ""
    reason = rule(match[1]) if rule else ""
    return redact.placeholder(reason) if reason else match[0].strip()


def _task_message(text: str, rule: _TaskRule) -> tuple[str, str]:
    message = _MESSAGE.search(text)
    if not message or not _is_task_sender(message[1]):
        return text, ""
    reason = rule(message[1])
    if not reason:
        return text, ""
    # A log can contain tags. Keep the host header and replace the complete body.
    return text[:message.start(2)] + redact.placeholder(reason) + "\n</SYSTEM_MESSAGE>", reason


def redact_task_history(history: list[list[dict]], rule: _TaskRule) -> list[dict]:
    """Apply a later project rule to cached task logs and completion notices before they enter another request."""
    counts: Counter = Counter()
    for turn in history:
        calls = {}
        for message in turn:
            for part in message.get("parts", []):
                kind = part.get("type")
                if kind == "tool_call" and part.get("name") == "manage_task" and part.get("id"):
                    calls[part["id"]] = rule(_task_id(part.get("arguments")))
                elif kind == "tool_call_response" and (reason := calls.get(part.get("id"))):
                    marker = redact.placeholder(reason)
                    if part.get("response") and part["response"] != marker:
                        part["response"] = marker
                        counts[reason] += 1
                elif kind == "text" and message.get("role") == "user" and isinstance(part.get("content"), str):
                    text, reason = _task_message(part["content"], rule)
                    if reason and text != part["content"]:
                        part["content"] = text
                        counts[reason] += 1
    return [{"field": "history", "rule": reason, "count": count} for reason, count in counts.items()]


def _task_id(args: object) -> str:
    task_id = args.get("TaskId") if isinstance(args, dict) else None
    return task_id if isinstance(task_id, str) else ""


def bound_agents(event: dict) -> list[str]:
    """A launch can return several IDs. A peer message has at most one recipient."""
    if event.get("event") != "tool" or event.get("is_error"):
        return []
    raw = event.get("bind_agent")
    items = raw if isinstance(raw, list) else [raw]
    return [item for item in items if isinstance(item, str) and item and item.isprintable()]


def launch_specs(event: dict, targets: list[str]) -> dict[str, dict]:
    """Keep each native launch with its parent. Only match positional arguments when the counts agree."""
    if event.get("tool_name") != "invoke_subagent":
        return {}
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


def _enrich_agent(events: list[dict], launch: dict, rows: dict[int, dict], task_rule: _TaskRule | None) -> None:
    step0_parent = _step0_sender(rows)
    child = None
    calls = {}
    notices = []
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
            notices = []
            start = event
            first_tool = None
        elif kind in ("tool_start", "tool") and event.get("tool_call_id"):
            if (
                kind == "tool"
                and event.get("tool_name") == "manage_task"
                and task_rule is not None
                and event.get("capture") != "metadata"
                and not event.get("redaction_error")
            ):
                task_id = _task_id(event.get("tool_input"))
                reason = task_rule(task_id)
                if reason and event.get("tool_output"):
                    event["tool_output"] = redact.placeholder(reason)
                elif not reason:
                    restored = _task_generic_output(rows, _step_index(event), task_id)
                    if restored is not None:
                        event["tool_output"] = restored
            # The transcript lacks call IDs. Use the hook arguments, which already passed the capture policy.
            call_id = event["tool_call_id"]
            # A background tool can finish after the next invocation starts.
            if call_id in claimed:
                continue
            first_tool = first_tool or event.get("ts")
            calls[call_id] = {"id": call_id, "name": event.get("tool_name"), "arguments": event.get("tool_input")}
            if kind == "tool_start" and (notice := _launch_notice(event, rows, task_rule)):
                notices.append({"id": call_id, "response": notice})
        elif kind == "model":
            if start and start.get("message_id") == event.get("message_id"):
                # The post hook runs after the tools, even when the model has already returned.
                event.update(start_ts=start.get("ts"), end_ts=first_tool or event.get("ts"))
            start = None
            if calls:
                event["tool_calls"] = list(calls.values())
                if notices:
                    event["tool_results"] = notices
                claimed.update(calls)
                calls = {}
                notices = []
            step = _step_index(event)
            if step is None:
                continue
            row, messages = _response(rows, step)
            if task_rule is not None:
                messages = [_task_message(item, task_rule)[0] for item in messages]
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


def enrich_antigravity_events(events: list[dict], *, rules: redact.Ruleset | None, prior: PriorTools,
                              snapshots: dict[str, dict] | None = None) -> tuple[list[dict], dict[str, _TaskRule]]:
    """Return the events in callback order and the same task rules for each agent's saved history."""
    policies = {}
    out = []
    seen = set()
    launches = {}
    agents = {}
    for original in events:
        event = dict(original)
        agent = event.get("agent_id") or ""
        native_id = event.get("tool_call_id") or event.get("message_id")
        if native_id:
            key = (agent, event["event"], native_id)
            if key in seen:
                continue
            seen.add(key)
        for target, spec in launch_specs(event, bound_agents(event)).items():
            launches.setdefault(target, spec)
        out.append(event)
        agents.setdefault(agent, []).append(event)
    for agent, group in agents.items():
        rows = snapshots[agent] if snapshots is not None else _steps(group)
        if rules is not None:
            policies[agent] = _task_policy(group, rows, rules, prior)
        _enrich_agent(group, launches.get(agent, {}), rows, policies.get(agent))
    return out, policies
