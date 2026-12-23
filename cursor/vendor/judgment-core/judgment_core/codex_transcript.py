"""Codex model requests, read from the rollout file.

Each request ends at its usage record. Older versions only report a
``token_count`` after the tools run. Do not count both events.
``item_completed`` rows repeat
``response_item`` rows and are skipped, except ``SubAgentActivity``, which ties a
``spawn_agent`` call id to the child thread.

With ``multi_agent_v2`` the spawn message and the child's ``NEW_TASK`` payload
are encrypted. Only the task name is plain, so the child agent span says
``Subagent task: <name>`` and encrypted text reads ``[encrypted]``.

``transcript_path`` is not a stable interface. See
https://developers.openai.com/codex/hooks.
"""

from __future__ import annotations

import html
import json
import re
import time
from datetime import datetime
from pathlib import Path
from typing import Callable

from judgment_core.identity import text_id
from judgment_core.messages import assistant_message, media_part, text_message, tool_message
from judgment_core.rows import parse_line
from judgment_core.rows import records as _records

ENCRYPTED = "[encrypted]"
# Stands in for the encrypted compaction item at the start of the history after a compaction.
COMPACTION_PLACEHOLDER = "[Earlier conversation compacted by Codex; summary is encrypted by OpenAI]"
_CALLS = ("function_call", "custom_tool_call", "local_shell_call")
_DELEGATED = re.compile(r"<codex_delegation>.*?<input>(.*?)</input>", re.S)


def _payload(row: dict) -> dict:
    return row["payload"] if isinstance(row.get("payload"), dict) else {}


def rollout_metadata(path: Path) -> dict:
    """Read only the header. Later tool results can contain the same keys."""
    try:
        if not path.is_file():
            return {}
        with path.open("rb") as handle:
            row = parse_line(handle.readline(1024 * 1024)) or {}
    except (OSError, ValueError):
        return {}
    if row.get("type") == "session_meta":
        return _payload(row)
    return row if "type" not in row and "agent_path" in row else {}


def _stamp(row: dict) -> int | None:
    value = row.get("timestamp")
    if not isinstance(value, str) or not value:
        return None
    try:
        return int(datetime.fromisoformat(value.replace("Z", "+00:00")).timestamp() * 1000)
    except ValueError:
        return None


def _redact(value: object) -> object:
    if isinstance(value, str):
        return ENCRYPTED if value.startswith("gAAAA") else value
    if isinstance(value, dict):
        return {key: _redact(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_redact(item) for item in value]
    return value


def _content_text(content: object) -> str:
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return ""
    parts = []
    for block in content:
        if isinstance(block, str):
            parts.append(block)
        elif isinstance(block, dict):
            if block.get("type") == "encrypted_content":
                parts.append(ENCRYPTED)
            elif block.get("text"):
                parts.append(str(block["text"]))
    return "".join(parts)


def _arguments(value: object) -> object:
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError:
            return {"input": value}
    return _redact(value if value is not None else {})


def _usage(row: dict) -> dict | None:
    payload = _payload(row)
    if row.get("type") == "token_usage_record":
        usage = payload.get("usage")
    elif payload.get("type") == "token_count":
        usage = (payload.get("info") or {}).get("last_token_usage") if isinstance(payload.get("info"), dict) else None
    else:
        return None
    return dict(usage) if isinstance(usage, dict) else None


def _task_text(row: dict) -> str:
    """The user message, or the ``NEW_TASK`` mail, that opened a turn."""
    payload = _payload(row)
    if row.get("type") != "response_item":
        return ""
    if payload.get("type") == "message" and payload.get("role") == "user":
        text = _content_text(payload.get("content"))
        return "" if text.lstrip().startswith(("<environment_context>", "# AGENTS.md")) else text
    if payload.get("type") == "agent_message":
        text = _content_text(payload.get("content"))
        return text if "NEW_TASK" in text else ""
    if payload.get("type") == "function_call_output" and payload.get("name") == "create_thread":
        # A thread another thread created opens with the request, not a user message, and runs no prompt hook.
        found = _DELEGATED.search(_content_text(payload.get("output")))
        return html.unescape(found.group(1).strip()) if found else ""
    return ""


def _root_turn(payload: dict) -> str:
    attribution = payload.get("turn_attribution") if isinstance(payload.get("turn_attribution"), dict) else {}
    return str(payload.get("root_turn_id") or attribution.get("root_turn_id") or "")


def _turn_chunks(rows: list[dict]) -> list[tuple[str, str, list[dict]]]:
    turns: list[tuple[str, str, list[dict]]] = []
    for row in rows:
        own = _turn_marker(row)
        if own and (not turns or turns[-1][0] != own):
            turns.append((own, _root_turn(_payload(row)), []))
        if turns:
            turns[-1][2].append(row)
    return turns


def _turn_rows(rows: list[dict], turn_id: str, prompt: str, root_turn_id: str = "") -> list[dict]:
    """Select one turn or all the child turns that belong to one root turn."""
    turns = _turn_chunks(rows)
    if not turns:
        if turn_id or root_turn_id:
            return []
        tasks = [task for row in rows if (task := _task_text(row))]
        return rows if tasks == [prompt] else []
    if root_turn_id:
        # A forked child starts with a copy of the parent's turn. That copy is not the child's work.
        mine = [row for own, root, chunk in turns if root == root_turn_id and own != root_turn_id for row in chunk]
        if mine or any(root or own == root_turn_id for own, root, _ in turns):
            return mine
        # A legacy child without root IDs is unambiguous only if it has a single turn.
        return turns[0][2] if len(turns) == 1 else []
    turns = [(own, chunk) for own, _root, chunk in turns]
    for own, chunk in turns:
        if turn_id and own == turn_id:
            return chunk
    if turn_id:
        # The rollout can lag the hook. Never export a different turn while we wait.
        return []
    if prompt:
        for _own, chunk in reversed(turns):
            if any(prompt == _task_text(row) for row in chunk):
                return chunk
        return []
    return turns[-1][1]


def _new_step() -> dict:
    return {
        "text": "",
        "tool_calls": [],
        "tool_results": [],
        "received": [],
        "usage": None,
        "start_ms": None,
        "end_ms": None,
        "call_ms": {},
        "input": None,
        "output": None,
        "tools": None,
    }


def _parts(content: object) -> list[dict]:
    """Message content as GenAI parts: text, and the images the model was shown."""
    if isinstance(content, str):
        return [{"type": "text", "content": content}]
    parts = []
    for block in content if isinstance(content, list) else []:
        if isinstance(block, str):
            parts.append({"type": "text", "content": block})
        elif not isinstance(block, dict):
            continue
        elif block.get("type") == "encrypted_content":
            parts.append({"type": "text", "content": ENCRYPTED})
        elif block.get("type") == "input_image" and block.get("image_url"):
            parts.append(media_part("image", str(block["image_url"])))
        elif block.get("text") is not None:
            parts.append({"type": "text", "content": str(block["text"])})
    return parts


def _tool_output(output: object) -> object:
    """A call's output as the model read it. Text joins into one string; output with images keeps its parts."""
    if not isinstance(output, list):
        return output if output is not None else ""
    parts = _parts(output)
    if all(part["type"] == "text" for part in parts):
        return _content_text(output)
    return parts


def _call(payload: dict) -> dict:
    kind = payload.get("type")
    call_id = str(payload.get("call_id") or payload.get("id") or "")
    if kind == "local_shell_call":
        action = payload.get("action") if isinstance(payload.get("action"), dict) else {}
        return {"id": call_id, "name": "local_shell", "arguments": action}
    raw = payload.get("arguments") if kind == "function_call" else payload.get("input")
    return {"id": call_id, "name": str(payload.get("name") or "tool"), "arguments": _arguments(raw)}


def _tool_definitions(payload: dict) -> list[dict]:
    """``additional_tools`` as AI SDK tool definitions. Namespaces are flattened; a freeform tool is a provider tool."""
    found: list[dict] = []

    def walk(tools: object) -> None:
        for tool in tools if isinstance(tools, list) else []:
            if not isinstance(tool, dict):
                continue
            kind = str(tool.get("type") or "")
            if kind == "namespace":
                walk(tool.get("tools"))
            elif kind == "function":
                item = {"type": "function", "name": str(tool.get("name") or "")}
                if tool.get("description"):
                    item["description"] = str(tool["description"])
                item["inputSchema"] = tool.get("parameters") if isinstance(tool.get("parameters"), dict) else {"type": "object"}
                if isinstance(tool.get("strict"), bool):
                    item["strict"] = tool["strict"]
                found.append(item)
            elif kind:
                args = {key: value for key, value in tool.items() if key not in ("type", "name")}
                found.append({"type": "provider", "id": f"openai.{kind}", "name": str(tool.get("name") or kind), "args": args})

    walk(payload.get("tools"))
    return found


class _History:
    """The model's input as the rollout records it: every history item, in order, since the last compaction.

    One request's reasoning, text, and calls become one assistant message, the
    same message its llm span reports as output.
    """

    def __init__(self) -> None:
        self.messages: list[dict] = []
        self.tools: list[dict] | None = None
        self.reasoning: list[str] = []
        self.text: list[str] = []
        self.calls: list[dict] = []

    def flush(self) -> dict | None:
        if not (self.reasoning or self.text or self.calls):
            return None
        message = assistant_message("\n".join(self.text), self.calls, self.reasoning)
        self.messages.append(message)
        self.reasoning, self.text, self.calls = [], [], []
        return message

    def output(self, payload: dict) -> None:
        kind = payload.get("type")
        if kind == "reasoning":
            # Only the readable summary. encrypted_content is opaque and never sent.
            summary = payload.get("summary") if isinstance(payload.get("summary"), list) else []
            self.reasoning.extend(str(item["text"]) for item in summary if isinstance(item, dict) and item.get("text"))
        elif kind == "message":
            text = _content_text(payload.get("content"))
            if text:
                self.text.append(text)
        else:
            self.calls.append(_call(payload))

    def item(self, payload: dict) -> dict | None:
        """One history item. Returns the assistant message it completed, if any: an input item ends the model's output."""
        kind = payload.get("type")
        if kind == "additional_tools":
            self.tools = _tool_definitions(payload)
            return None
        if kind in ("reasoning", *_CALLS) or (kind == "message" and payload.get("role") == "assistant"):
            self.output(payload)
            return None
        flushed = self.flush()
        if kind == "message":
            role = {"developer": "system", "system": "system"}.get(str(payload.get("role") or ""), "user")
            self.messages.append({"role": role, "parts": _parts(payload.get("content"))})
        elif kind == "agent_message":
            self.messages.append(text_message("user", _content_text(payload.get("content"))))
        elif kind in ("function_call_output", "custom_tool_call_output"):
            self.messages.append(tool_message(str(payload.get("call_id") or ""), _tool_output(payload.get("output"))))
        elif kind == "compaction":
            self.messages.append(text_message("user", COMPACTION_PLACEHOLDER))
        # Ghost snapshots never reach the model.
        return flushed

    def compact(self, payload: dict) -> None:
        self.reasoning, self.text, self.calls = [], [], []
        self.messages = []
        replacement = payload.get("replacement_history")
        if isinstance(replacement, list):
            for item in replacement:
                if isinstance(item, dict):
                    self.item(item)
            self.flush()
        elif payload.get("message"):
            # Older Codex keeps only a summary. The messages around it are not recorded.
            self.messages.append(text_message("user", str(payload["message"])))

    def close_inherited_launch(self) -> None:
        # Codex sends this result to the child but writes only turn_aborted in the copied rollout.
        pending = [call["id"] for call in self.calls if call["name"] == "spawn_agent" and call["id"]]
        if pending:
            self.flush()
            self.messages.extend(tool_message(call_id, "aborted") for call_id in pending)


def _is_compaction(row: dict) -> bool:
    """Where the model's history restarts."""
    return row.get("type") == "compacted"


def _turn_marker(row: dict) -> str:
    """The turn a ``task_started`` or ``turn_context`` row opens, or ""."""
    payload = _payload(row)
    if row.get("type") == "turn_context" or payload.get("type") == "task_started":
        return str(payload.get("turn_id") or "")
    return ""


def _is_tools(row: dict) -> bool:
    return row.get("type") == "response_item" and _payload(row).get("type") == "additional_tools"


def _pins(kept: list[dict]) -> Callable[[bytes], dict | None]:
    """Rows from before the compaction a large rollout is read back to that a reader still needs: the session's metadata,
    the latest tool list, and every turn's start (the compaction carries those turns forward)."""
    found = {"tools": False, "meta": False}

    def test(line: bytes) -> dict | None:
        markers = (b'"additional_tools"', b'"session_meta"', b'"task_started"', b'"turn_context"')
        if not any(marker in line for marker in markers):
            return None
        row = parse_line(line)
        if row is None:
            return None
        if _is_tools(row) and not found["tools"]:
            found["tools"] = True
            return row
        if row.get("type") == "session_meta" and not found["meta"]:
            found["meta"] = True
            return row
        return row if _turn_marker(row) else None

    return test


def _earlier_turns(rows: list[dict], mine: set[int], turn_id: str, root_turn_id: str) -> list[str]:
    """The turns before this one that its requests replay, by the turn id the hook reports for them (a child's turn
    counts as the parent turn it ran for). A child rollout's history from before its first turn was copied from its
    parent; nothing names that turn, so it reads as "?"."""
    last = max((index for index, row in enumerate(rows) if id(row) in mine), default=-1)
    found: set[str] = set()
    current = ""
    last_turn = ""
    for row in rows[:last]:
        if id(row) in mine:
            continue
        own = _turn_marker(row)
        if own:
            # turn_context can repeat a child turn ID without the root from task_started.
            root = _root_turn(_payload(row))
            if own == last_turn and not root:
                continue
            last_turn = own
            current = root or own
            if current not in (turn_id, root_turn_id):
                found.add(current)
        elif not current and row.get("type") == "response_item":
            payload = _payload(row)
            if payload.get("role") in ("user", "assistant") or payload.get("type") in ("reasoning", "agent_message", *_CALLS, "function_call_output", "custom_tool_call_output"):
                found.add("?")
    return sorted(found)


def running_cell(result: str) -> str | None:
    match = re.match(r"Script running with cell ID (\S+)", result)
    return match[1] if match else None


def _exec_windows(rows: list[dict], mine: set[int]) -> tuple[dict, dict]:
    """A yielded exec can run commands until the final wait. Cell IDs connect the calls across turns."""
    windows = {}
    scripts = set()
    cells = {}
    waits = {}
    for row in rows:
        if row.get("type") != "response_item":
            continue
        payload = _payload(row)
        call_id = str(payload.get("call_id") or "")
        if not call_id:
            continue
        kind = payload.get("type")
        if kind in _CALLS and payload.get("name") == "exec":
            scripts.add(call_id)
            if id(row) in mine:
                windows[call_id] = (_stamp(row), None)
        elif kind == "function_call" and payload.get("name") == "wait":
            args = _arguments(payload.get("arguments"))
            script = cells.get(str(args.get("cell_id"))) if isinstance(args, dict) else None
            if script:
                waits[call_id] = script
                if id(row) in mine:
                    windows.setdefault(script, (_stamp(row), None))
        elif kind in ("custom_tool_call_output", "function_call_output"):
            script = call_id if call_id in scripts else waits.get(call_id)
            if not script:
                continue
            result = _content_text(payload.get("output"))
            running = running_cell(result)
            if running:
                cells[running] = script
            elif script in windows:
                windows[script] = (windows[script][0], _stamp(row))
    return windows, waits


def read_thread(path: Path | None, *, turn_id: str = "", prompt: str = "", root_turn_id: str = "",
                since_ms: int | None = None, rows: list[dict] | None = None) -> dict:
    """The model requests of one turn in one rollout.

    ``task`` is the message that opened the turn. ``task_name`` is the
    ``agent_path`` leaf of a child rollout. ``model`` comes from ``turn_context``.
    ``spawned`` maps a spawn call id to the child thread id. ``complete`` turns
    true at ``task_complete``.
    """
    if rows is None:
        rows = _records(path, since_ms, _is_compaction, _pins)
    meta = next((_payload(row) for row in rows if row.get("type") == "session_meta"), {})
    source = meta.get("source")
    subagent = source.get("subagent") if isinstance(source, dict) else None
    spawn = subagent.get("thread_spawn") if isinstance(subagent, dict) else None
    spawn = spawn if isinstance(spawn, dict) else {}
    agent_path = str(meta.get("agent_path") or spawn.get("agent_path") or "")
    base = meta.get("base_instructions") if isinstance(meta.get("base_instructions"), dict) else {}
    instructions = str(base.get("text") or "")
    # Nested forks can copy several ancestors' turns with the same root ID.
    # Keep those rows in model history, but count only this child's work.
    own_rows = rows
    first = meta.get("subagent_history_start_ordinal")
    if root_turn_id and type(first) is int and first > 0:
        own_rows = [row for row in rows if type(row.get("ordinal")) is int and row["ordinal"] >= first]
    chunk = _turn_rows(own_rows, turn_id, prompt, root_turn_id)
    mine = {id(row) for row in chunk}
    scripts, waits = _exec_windows(rows, mine)
    model = next((str(_payload(row)["model"]) for row in chunk if row.get("type") == "turn_context" and _payload(row).get("model")), "")
    thread = {
        "task": "",
        "task_name": agent_path.rsplit("/", 1)[-1],
        "parent_agent_id": str(spawn.get("parent_thread_id") or ""),
        "model": model,
        "steps": [],
        "spawned": {},
        "compactions": [],
        "contexts": [],
        "scripts": scripts,
        "waits": waits,
        "complete": False,
        "instructions": instructions,
        "replay_turns": _earlier_turns(rows, mine, turn_id, root_turn_id),
    }
    history = _History()
    step = _new_step()
    last_input = None
    unmatched = None
    for row in rows:
        payload = _payload(row)
        kind = str(payload.get("type") or "")
        is_record = row.get("type") == "token_usage_record"
        if row.get("type") == "compacted":
            history.compact(payload)
        elif spawn and row.get("type") == "event_msg" and kind == "turn_aborted" and id(row) not in mine:
            history.close_inherited_launch()
        elif is_record:
            # The request finished here, so its output is complete.
            output = history.flush()
            if output is not None and id(row) in mine:
                step["output"] = output
        elif row.get("type") == "response_item":
            if kind in ("reasoning", "message", *_CALLS) and id(row) in mine and step["input"] is None:
                if kind != "message" or payload.get("role") == "assistant":
                    history.flush()
                    step["input"] = list(history.messages)
                    step["tools"] = history.tools
            flushed = history.item(payload)
            # A tool output ends the request's output before its token_count arrives, when there is no token_usage_record.
            if flushed is not None and id(row) in mine and step["input"] is not None and step["output"] is None:
                step["output"] = flushed
        if id(row) not in mine:
            continue
        stamp = _stamp(row)
        if _is_compaction(row):
            if unmatched:
                thread["compactions"].append(unmatched)
            last_input = stamp
        if _is_compaction(row) or row.get("type") == "response_item":
            unmatched = None
            # A hook can report an attempt with no rollout response. Save a position, not a copy per row.
            if stamp is not None and history.messages and step["input"] is None:
                thread["contexts"].append((stamp, history.messages, len(history.messages), history.tools))
        usage = _usage(row)
        if usage is not None:
            if step["input"] is None:
                # A duplicate token_count or compaction has no new model output.
                if is_record:
                    unmatched = payload.get("response_id")
                continue
            output = history.flush()
            if output is not None:
                step["output"] = output
            if is_record:
                step["response_id"] = payload.get("response_id")
                step["model"] = payload.get("model")
            step["usage"] = usage
            step["end_ms"] = step["end_ms"] or stamp
            step["start_ms"] = step["start_ms"] if step["start_ms"] is not None else last_input
            thread["steps"].append(step)
            step = _new_step()
            last_input = stamp
        elif kind == "task_complete":
            thread["complete"] = True
        elif kind == "task_started":
            last_input = stamp
        elif kind == "item_completed":
            item = payload.get("item") if isinstance(payload.get("item"), dict) else {}
            if item.get("type") == "SubAgentActivity" and item.get("kind") == "started" and item.get("agent_thread_id"):
                thread["spawned"][str(item.get("id") or "")] = str(item["agent_thread_id"])
        elif row.get("type") != "response_item":
            continue
        elif _task_text(row):
            thread["task"] = thread["task"] or _task_text(row)
            last_input = stamp
        elif kind in ("function_call_output", "custom_tool_call_output"):
            call_id = str(payload.get("call_id") or "")
            output = payload.get("output")
            owner = next((item for item in (step, *reversed(thread["steps"])) if call_id in item["call_ms"]), step)
            owner["tool_results"].append({"id": call_id, "response": _content_text(output) if isinstance(output, list) else (output if output is not None else "")})
            if call_id in owner["call_ms"]:
                owner["call_ms"][call_id] = (owner["call_ms"][call_id][0], stamp)
            last_input = stamp
        elif kind == "agent_message":
            # A child's FINAL_ANSWER, or another agent's mail. The next request reads it.
            text = _content_text(payload.get("content"))
            if text:
                step["received"].append(text)
            last_input = stamp
        elif kind in ("message", "reasoning", *_CALLS):
            if step["start_ms"] is None:
                step["start_ms"] = last_input if last_input is not None else stamp
            if kind == "message" and payload.get("role") == "assistant":
                text = _content_text(payload.get("content"))
                if text:
                    step["text"] = f"{step['text']}\n{text}" if step["text"] else text
            elif kind in _CALLS:
                call = _call(payload)
                step["tool_calls"].append(call)
                step["call_ms"][call["id"]] = (stamp, stamp)
    # A later send can pick up requests that have no usage record yet.
    return thread


def _read(path: Path | None, turn_id: str, prompt: str, attempts: int, pause: float, want: int, root_turn_id: str = "", since_ms: int | None = None) -> dict:
    thread = read_thread(path, turn_id=turn_id, prompt=prompt, root_turn_id=root_turn_id, since_ms=since_ms)
    for _ in range(max(attempts, 1) - 1):
        if thread["complete"] and len(thread["steps"]) + len(thread["compactions"]) >= want:
            break
        time.sleep(pause)
        thread = read_thread(path, turn_id=turn_id, prompt=prompt, root_turn_id=root_turn_id, since_ms=since_ms)
    return thread


def _set_model_input(item: dict, thread: dict, messages: list[dict], tools: list[dict]) -> None:
    item["input_messages"] = messages
    item["replay_turns"] = thread["replay_turns"]
    if tools:
        item["tool_definitions"] = tools
    instructions = thread["instructions"]
    if instructions and not any(message["role"] == "system" and message["parts"] == [{"type": "text", "content": instructions}] for message in messages):
        item["system_instructions"] = instructions
    if item.get("agent_id") and thread["parent_agent_id"]:
        item["parent_agent_id"] = thread["parent_agent_id"]


def _model_events(thread: dict, seed: dict, agent_id: str, model: str) -> list[dict]:
    model = thread["model"] or model
    events = []
    for step in thread["steps"]:
        usage = dict(step["usage"]) if step["usage"] else None
        if usage is not None:
            usage["input_includes_cache"] = True
        item = {
            "v": 1,
            "harness": "codex",
            "event": "model",
            "session_id": seed.get("session_id"),
            "turn_id": seed.get("turn_id"),
            "model": step.get("model") or model,
            "provider": "openai",
            "output": step["text"],
            "tool_calls": step["tool_calls"],
            "tool_results": step["tool_results"],
            "usage": usage,
        }
        if step.get("response_id"):
            item["response_id"] = step["response_id"]
        if step["received"]:
            item["received"] = step["received"]
        if agent_id:
            item["agent_id"] = agent_id
        if step["input"] is not None:
            _set_model_input(item, thread, step["input"], step["tools"])
            item["output_message"] = step["output"] or assistant_message(step["text"], step["tool_calls"])
        end = step["end_ms"] if step["end_ms"] is not None else step["start_ms"]
        if step["start_ms"] is not None:
            item["start_ts"] = step["start_ms"]
        if end is not None:
            item["ts"] = item["end_ts"] = end
        events.append(item)
    return events


def _belongs_to_child(meta: dict, agent: str, session: str) -> bool:
    return meta.get("id") == agent and (not meta.get("session_id") or meta["session_id"] == session)


def child_root_turn(event: dict) -> str:
    """A follow-up can start a new child turn without another SubagentStart."""
    transcript = event.get("agent_transcript_path") or event.get("transcript_path")
    if not isinstance(transcript, str) or not transcript:
        return ""
    path = Path(transcript)
    if not _belongs_to_child(rollout_metadata(path), event["agent_id"], event["session_id"]):
        return ""
    rows = _records(path, event.get("ts") if isinstance(event.get("ts"), int) else None)
    roots = {_root_turn(_payload(row)) for row in rows if _turn_marker(row) == event["turn_id"]}
    roots.discard("")
    return roots.pop() if len(roots) == 1 else ""


def _child_path(source: list[dict], agent_id: str, parent: Path | None) -> Path | None:
    mine = [e for e in source if e.get("agent_id") == agent_id]
    session = next((e["session_id"] for e in mine if e.get("session_id")), "")

    def verified(path: Path) -> bool:
        return path != parent and _belongs_to_child(rollout_metadata(path), agent_id, session)

    # A start can carry the child's file in transcript_path. A stop can put the parent's file there.
    for key in ("agent_transcript_path", "transcript_path"):
        for value in dict.fromkeys(e[key] for e in mine if isinstance(e.get(key), str) and e[key]):
            path = Path(value)
            if verified(path):
                return path
    if not parent or not re.fullmatch(r"[A-Za-z0-9_-]+", agent_id):
        return None
    try:
        matches = [path for path in parent.parent.glob("rollout-*.jsonl")
                   if path.name.endswith(f"-{agent_id}.jsonl") and not path.is_symlink() and verified(path)]
    except OSError:
        return None
    return matches[0] if len(matches) == 1 else None


def _set_hook_context(event: dict, thread: dict) -> None:
    """Restore the last recorded input before a hook-only attempt. Apply the same replay restrictions as a rollout."""
    when = event.get("ts")
    if not isinstance(when, int):
        return
    for stamp, messages, length, tools in reversed(thread["contexts"]):
        if stamp <= when:
            _set_model_input(event, thread, messages[:length], tools)
            return


def _swap_models(events: list[dict], agent_id: str, fresh: list[dict], thread: dict) -> list[dict]:
    """Put rollout model events where the thread's first hook model event was."""

    def hook_model(event: dict) -> bool:
        return str(event.get("agent_id") or "") == agent_id and event.get("event") in ("model", "model_start")

    # A failed attempt might have no rollout row. The final response can arrive before its usage row, too.
    responses = {item["response_id"]: item for item in fresh if item.get("response_id")}
    missing = []
    for event in events:
        if not hook_model(event) or event["event"] != "model":
            continue
        response_id = event.get("response_id")
        if response_id in thread["compactions"]:
            continue
        if response_id in responses:
            if event.get("is_error"):
                responses[response_id]["is_error"] = True
        elif event.get("is_error") or (response_id and len(responses) == len(fresh)):
            _set_hook_context(event, thread)
            missing.append(event)
    if missing:
        fresh = sorted([*fresh, *missing], key=lambda event: event.get("ts") or 0)
    at = next((index for index, event in enumerate(events) if hook_model(event)), None)
    kept = [event for event in events if not hook_model(event)]
    if at is None and agent_id:
        at = next((index + 1 for index, event in enumerate(kept) if str(event.get("agent_id") or "") == agent_id and event.get("event") == "subagent_start"), len(kept))
    elif at is None:
        at = len(kept)
    return kept[:at] + fresh + kept[at:]


def enrich_codex_events(
    events: list[dict],
    *,
    attempts: int = 20,
    pause: float = 0.1,
    parent: dict | None = None,
    child_threads: dict[str, dict] | None = None,
) -> list[dict]:
    if not any(event.get("harness") == "codex" for event in events):
        return events
    main = [event for event in events if not event.get("agent_id")]
    seed = next((event for event in main if event.get("session_id") and event.get("turn_id")), {})
    path_value = next((event.get("transcript_path") for event in main if event.get("transcript_path")), "")
    parent_path = Path(str(path_value)) if path_value else None
    turn_id = str(seed.get("turn_id") or "")
    if turn_id == seed.get("session_id"):
        turn_id = ""
    prompt = next((str(event.get("prompt")) for event in main if event.get("event") == "turn_start" and event.get("prompt")), "")
    model = next((str(event.get("model")) for event in main if event.get("model")), "")
    hook_models = sum(1 for event in main if event.get("event") == "model" and not event.get("is_error"))
    since = min((int(event["ts"]) for event in main if isinstance(event.get("ts"), int)), default=None)
    if parent is None and parent_path:
        parent = _read(parent_path, turn_id, prompt, attempts, pause, hook_models, since_ms=since)

    out = [dict(event) for event in events]
    children: dict[str, list[dict]] = {}
    for event in out:
        if event.get("agent_id"):
            children.setdefault(str(event["agent_id"]), []).append(event)
        if event.get("tool_input") is not None:
            event["tool_input"] = _redact(event["tool_input"])
    windows: dict[str, dict[str, tuple[int, int]]] = {}
    threads = {"": parent} if parent else {}
    if parent and parent["steps"]:
        fresh = _model_events(parent, seed, "", model)
        if not prompt and parent["task"]:
            fresh[0]["prompt"] = parent["task"]
        out = _swap_models(out, "", fresh, parent)
        windows[""] = {call_id: span for step in parent["steps"] for call_id, span in step["call_ms"].items()}

    spawned = parent["spawned"] if parent else {}
    names = {}
    for event in events:
        tool_input = event.get("tool_input")
        if event.get("event") == "tool" and "spawn_agent" in str(event.get("tool_name") or "") and isinstance(tool_input, dict):
            names[spawned.get(str(event.get("tool_call_id") or ""), "")] = str(tool_input.get("task_name") or "")
    for agent_id, mine in children.items():
        stopped = any(event.get("event") == "subagent_end" for event in mine)
        want = sum(1 for event in mine if event.get("event") == "model" and not event.get("is_error"))
        if child_threads is None:
            child_path = _child_path(mine, agent_id, parent_path)
            child = _read(child_path, "", "", attempts if stopped else 1, pause, want, root_turn_id=turn_id) if child_path else None
        else:
            child = child_threads[agent_id]
        name = (child["task_name"] if child else "") or names.get(agent_id, "")
        asked = next((str(event["prompt"]) for event in mine if event.get("event") == "subagent_prompt" and event.get("prompt")), "")
        task = (child["task"] if child else "") or asked
        agent_type = next((str(event["agent_type"]) for event in mine if event.get("agent_type")), "subagent")
        if name:
            label = f"Subagent task: {name}"
        elif task and ENCRYPTED not in task:
            label = asked or task
        else:
            label = f"Subagent task: {agent_type}"
        for event in mine:
            if event.get("event") in ("subagent_start", "subagent_end", "subagent_prompt"):
                event["prompt"] = label
                if name:
                    event["agent_name"] = name
        if not child:
            continue
        threads[agent_id] = child
        if child["steps"]:
            fresh = _model_events(child, seed, agent_id, next((str(event["model"]) for event in mine if event.get("model")), model))
            fresh[0]["prompt"] = task or label
            out = _swap_models(out, agent_id, fresh, child)
            windows[agent_id] = {call_id: span for step in child["steps"] for call_id, span in step["call_ms"].items()}

    for event in out:
        if event.get("event") != "model":
            continue
        thread = threads.get(str(event.get("agent_id") or ""))
        if thread and not thread["steps"]:
            # Preserve both hook timestamps when the rollout has no complete request.
            _set_hook_context(event, thread)
        # The same response can arrive through a hook first and a more precise rollout timestamp later.
        if event.get("response_id"):
            event["message_id"] = text_id(str(event["response_id"]))

    starts = {(str(event.get("agent_id") or ""), str(event.get("tool_call_id") or "")): event.get("ts") for event in events if event.get("event") == "tool_start"}
    hooked = {(str(event.get("agent_id") or ""), str(event.get("tool_call_id") or "")) for event in events if event.get("event") == "tool"}
    for event in out:
        if event.get("event") not in ("tool_start", "tool"):
            continue
        agent = str(event.get("agent_id") or "")
        own = str(event.get("tool_call_id") or "")
        if own in windows.get(agent, {}):
            continue
        started = starts.get((agent, own)) or event.get("ts")
        if not isinstance(started, int) or agent not in threads:
            continue
        scripts = threads[agent]["scripts"]
        matches = [call_id for call_id, (begin, end) in scripts.items()
                   if begin is not None and begin <= started and (end is None or started <= end)]
        if len(matches) == 1:
            event["parent_call_id"] = matches[0]
        # A second script can collect the command output with write_stdin.
        finished = event.get("ts")
        if isinstance(finished, int) and finished != started:
            matches.extend(call_id for call_id, (begin, end) in scripts.items()
                           if begin is not None and begin <= finished and (end is None or finished <= end)
                           and call_id not in matches)
        if matches and matches != [event.get("parent_call_id")]:
            event["possible_exec_ids"] = matches
    nested = {(str(event.get("agent_id") or ""), event["parent_call_id"]) for event in out if event.get("event") == "tool" and event.get("parent_call_id")}

    extra = []
    for event in out:
        if event.get("event") != "model" or "start_ts" not in event:
            continue
        agent = str(event.get("agent_id") or "")
        for call in event.get("tool_calls") or []:
            call_id = str(call.get("id") or "")
            if not call_id or (agent, call_id) in hooked or (agent, call_id) in nested:
                continue
            hooked.add((agent, call_id))
            result = next((item.get("response") for item in event.get("tool_results") or [] if str(item.get("id") or "") == call_id), "")
            begin, end = windows.get(agent, {}).get(call_id, (event["start_ts"], event.get("end_ts")))
            tool = {
                "v": 1,
                "harness": "codex",
                "event": "tool",
                "session_id": event.get("session_id"),
                "turn_id": event.get("turn_id"),
                "tool_name": call.get("name") or "tool",
                "tool_call_id": call_id,
                "tool_input": call.get("arguments"),
                "tool_output": result if result is not None else "",
                "start_ts": begin,
                "ts": end,
                "end_ts": end,
            }
            if agent:
                tool["agent_id"] = agent
            extra.append(tool)
    out.extend(extra)
    for event in out:
        thread = threads.get(str(event.get("agent_id") or ""))
        if thread and event.get("event") == "tool":
            script = thread["waits"].get(str(event.get("tool_call_id") or ""))
            if script:
                event["exec_call_id"] = script
    return out
