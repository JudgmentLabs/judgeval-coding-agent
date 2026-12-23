"""Fill Claude Code model, tokens, and timing from the session transcript.

The hook payload for a main turn has no token counts. The transcript does,
and it is read here, after the turn has been spooled, not inside the hook.
"""

from __future__ import annotations

import hashlib
import json
import re
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

from judgment_core.messages import assistant_message, media_part, tool_message
from judgment_core.rows import parse_line
from judgment_core.rows import records as _records


def _tool_uses(message: dict) -> list[dict]:
    content = message.get("content")
    if not isinstance(content, list):
        return []
    calls = []
    for block in content:
        if not isinstance(block, dict) or block.get("type") != "tool_use":
            continue
        calls.append(
            {
                "id": str(block.get("id") or ""),
                "name": str(block.get("name") or "tool"),
                "arguments": block.get("input") if block.get("input") is not None else {},
            }
        )
    return calls


def _blocks(message: dict) -> str:
    content = message.get("content")
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return ""
    parts = []
    for block in content:
        if isinstance(block, str):
            parts.append(block)
        elif isinstance(block, dict) and block.get("type") == "text" and block.get("text"):
            parts.append(str(block["text"]))
    return "\n".join(parts)


def _result_text(content: object) -> str:
    """A tool_result block's content as the model read it. Images become "[image]"."""
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return ""
    parts = []
    for block in content:
        if isinstance(block, str):
            parts.append(block)
        elif isinstance(block, dict) and block.get("type") == "image":
            parts.append("[image]")
        elif isinstance(block, dict) and block.get("text"):
            parts.append(str(block["text"]))
    return "\n".join(parts)


def _tool_results(rows: list[dict], groups: list[dict], turn_id: str) -> dict[str, str]:
    """Read only results after the first selected request and before the next prompt."""
    if not groups:
        return {}
    first = groups[0]["rows"][0]
    found = {}
    active = False
    for row in rows:
        if row is first:
            active = True
        if not active:
            continue
        if _ends_turn(row, turn_id):
            break
        content = _message(row).get("content") if _role(row) == "user" else None
        if not isinstance(content, list):
            continue
        for block in content:
            if isinstance(block, dict) and block.get("type") == "tool_result" and block.get("tool_use_id"):
                found[str(block["tool_use_id"])] = _result_text(block.get("content"))
    return found


def _attach_results(groups: list[dict], results: dict[str, str]) -> None:
    for group in groups:
        group["tool_results"] = [
            {"id": call["id"], "response": results[call["id"]]} for call in group.get("tool_calls") or [] if call.get("id") in results
        ]


def _usage(message: dict) -> dict | None:
    raw = message.get("usage")
    if not isinstance(raw, dict):
        return None
    found = {}
    for key in (
        "input_tokens",
        "output_tokens",
        "cache_read_input_tokens",
        "cache_creation_input_tokens",
    ):
        if raw.get(key) is not None:
            found[key] = raw[key]
    details = raw.get("output_tokens_details")
    if isinstance(details, dict) and details.get("thinking_tokens") is not None:
        found["reasoning_tokens"] = details["thinking_tokens"]
    return found or None


def _role(row: dict) -> str:
    if row.get("type") in ("user", "assistant"):
        return str(row["type"])
    # Other row types, such as api-request-blob, copy request messages. They are not the conversation.
    if row.get("type"):
        return ""
    message = row.get("message")
    if isinstance(message, dict) and message.get("role") in ("user", "assistant"):
        return str(message["role"])
    return ""


def _is_prompt(row: dict) -> bool:
    """Return whether a user row can start a turn."""
    return _role(row) == "user" and not _is_tool_result(row) and not row.get("isCompactSummary")


def _queued_task(row: dict) -> str:
    """Only Claude's recorded task notices can share a prompt without a separate hook."""
    origin = row.get("origin")
    if (row.get("queueTranscriptOnly") is not True or row.get("promptSource") != "system"
            or row.get("rowSource") != "recorded" or not isinstance(origin, dict)
            or origin.get("kind") != "task-notification" or row.get("turnPromptId") or row.get("turnOrigin")):
        return ""
    match = re.match(r"<task-notification>\s*<task-id>([A-Za-z0-9_-]+)</task-id>", _user_text(row))
    return match[1] if match else ""


def _bind_queued_notices(
    rows: list[dict], stop_time: Callable[[str], int | None],
) -> dict[tuple[str, str], tuple[str, str]]:
    """Bind each verified notice to its request. A peer can receive the original notice ID as its prompt ID."""
    if not any(row.get("queueTranscriptOnly") is True for row in rows):
        return {}
    pending = []
    peer_turns = {}

    def bind(owner: str) -> None:
        for task, notice in pending:
            session = str(notice.get("sessionId") or "")
            queued = str(notice.get("promptId") or "")
            if session and queued:
                peer_turns[session, queued] = task, owner
            notice["promptId"] = owner
        pending.clear()

    prompts = set()
    launches = set()
    agents = set()
    result_owner = ""
    for row in rows:
        role = _role(row)
        if role == "assistant" and pending and result_owner:
            # An interrupted request can end at the tool result. Only a recorded stop can confirm a later reply.
            stop = stop_time(result_owner)
            stamp = _timestamp_ms(row)
            if stop is not None and stamp is not None and stamp <= stop:
                bind(result_owner)
        if role == "assistant" or row.get("type") in ("system", "api-request"):
            pending.clear()
            result_owner = ""
        if role == "assistant":
            launches.update(call["id"] for call in _tool_uses(_message(row)) if call["name"] in ("Agent", "Task") and call["id"])
        if role != "user":
            continue
        prompt_id = str(row.get("promptId") or "")
        result = _is_tool_result(row)
        if result and prompt_id in prompts:
            tool = row.get("toolUseResult")
            if isinstance(tool, dict) and tool.get("agentId") and any(
                isinstance(part, dict) and str(part.get("tool_use_id")) in launches for part in _message(row).get("content") or []
            ):
                agents.add(str(tool["agentId"]))
        task = _queued_task(row)
        if task in agents:
            pending.append((task, row))
        elif prompt_id and (result or row.get("turnPromptId") == prompt_id):
            bind(prompt_id)
            result_owner = prompt_id if result else ""
        elif not row.get("isMeta"):
            pending.clear()
            result_owner = ""
        if prompt_id and _is_prompt(row) and not row.get("queueTranscriptOnly"):
            prompts.add(prompt_id)
    return peer_turns


def _bind_peer_prompts(rows: list[dict], session: str, agent: str, peer_turns: dict) -> None:
    """Claude can stamp a delivery with the queued notice ID of either peer."""
    for row in rows:
        if row.get("sessionId") != session or row.get("agentId") != agent or row.get("isSidechain") is not True:
            continue
        origin = row.get("origin")
        if not (row.get("isMeta") is True and isinstance(origin, dict) and origin.get("kind") == "peer" and _is_prompt(row)):
            continue
        queued = str(row.get("promptId") or "")
        task, owner = peer_turns.get((session, queued), ("", ""))
        if task and task in (agent, origin.get("senderTaskId")):
            row["promptId"] = owner


def _ends_turn(row: dict, prompt_id: str) -> bool:
    """Rows of one prompt share its promptId, including messages injected mid-turn. Without ids, a meta row is not a prompt."""
    if not _is_prompt(row):
        return False
    if prompt_id and row.get("promptId"):
        return row["promptId"] != prompt_id
    return not row.get("isMeta")


def _message(row: dict) -> dict:
    message = row.get("message")
    return message if isinstance(message, dict) else {}


def _user_text(row: dict) -> str:
    return _blocks(_message(row))


def _is_tool_result(row: dict) -> bool:
    """Tool results are stored as user rows. They are not the next prompt."""
    if _role(row) != "user":
        return False
    content = _message(row).get("content")
    if isinstance(content, list) and content:
        saw = False
        for block in content:
            if not isinstance(block, dict) or block.get("type") != "tool_result":
                return False
            saw = True
        return saw
    return row.get("toolUseResult") is not None and not _user_text(row)


def _message_id(row: dict) -> str:
    message = _message(row)
    mid = message.get("id") or message.get("message_id") or ""
    return str(mid) if mid else ""


def _request_id(row: dict) -> str:
    message = _message(row)
    for source in (row, message):
        if not isinstance(source, dict):
            continue
        for key in ("requestId", "request_id"):
            if source.get(key):
                return str(source[key])
    return ""


def _group_keys(row: dict) -> list[str]:
    keys = []
    request_id = _request_id(row)
    message_id = _message_id(row)
    if request_id:
        keys.append("req:" + request_id)
    if message_id:
        keys.append("msg:" + message_id)
    return keys


def _extend_calls(group: dict, calls: list[dict]) -> None:
    existing = group.setdefault("tool_calls", [])
    seen = {str(call.get("id")) for call in existing if call.get("id")}
    for call in calls:
        call_id = str(call.get("id") or "")
        if call_id and call_id in seen:
            continue
        existing.append(call)
        if call_id:
            seen.add(call_id)


def _agent_of(row: dict) -> str:
    side = row.get("isSidechain") is True or row.get("is_sidechain") is True
    explicit = row.get("agentId") or row.get("agent_id") or ""
    if explicit:
        return str(explicit)
    if side:
        return "sidechain"
    return ""


def _timestamp_ms(row: dict) -> int | None:
    raw = row.get("timestamp")
    if raw is None:
        return None
    if isinstance(raw, (int, float)) and not isinstance(raw, bool):
        value = int(raw)
        if value < 10_000_000_000:
            value *= 1000
        return value
    if not isinstance(raw, str) or not raw.strip():
        return None
    text = raw.strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return int(parsed.timestamp() * 1000)


def _drop_internal_forks(events: list[dict]) -> list[dict]:
    """Drop SubagentStop for Claude's internal forks.

    Prompt suggestions and similar forks emit SubagentStop with an empty
    agent_type and no SubagentStart or Agent tool. A user-visible subagent
    has a type, or a start event, before that stop arrives.
    """
    launched: set[str] = set()
    for event in events:
        agent_id = str(event.get("agent_id") or "")
        if not agent_id:
            continue
        if event.get("event") == "subagent_start" or event.get("agent_type"):
            launched.add(agent_id)
    kept = []
    for event in events:
        agent_id = str(event.get("agent_id") or "")
        if event.get("event") == "subagent_end" and not event.get("agent_type") and agent_id not in launched:
            continue
        kept.append(event)
    return kept


def _file_sig(path: Path | None) -> tuple[int, int] | None:
    if path is None or not path.is_file():
        return None
    try:
        stat = path.stat()
    except OSError:
        return None
    return (getattr(stat, "st_mtime_ns", int(stat.st_mtime * 1_000_000_000)), stat.st_size)


def _contains_assistant(rows: list[dict], needle: str) -> bool:
    if not needle:
        return True
    if _contains(rows, needle):
        return True
    parts = [text for row in rows if _role(row) == "assistant" and (text := _blocks(_message(row)))]
    return needle in "\n".join(parts)


def _read_settled(resolve, final: str, attempts: int, pause: float) -> list[dict]:
    """Read until the final assistant text is present and the file has stopped growing.

    A subagent file often gains its last request just after SubagentStop. Stopping
    at the first non-empty read drops that request, and nothing flushes again.
    """
    previous = None
    rows: list[dict] = []
    path = None
    for attempt in range(max(attempts, 1)):
        path = resolve()
        rows = _records(path) if path is not None else []
        sig = _file_sig(path)
        groups = _assistant_after(rows, "") if rows else []
        quiet = sig is not None and sig == previous
        if groups and _contains_assistant(rows, final) and quiet:
            return rows
        previous = sig
        if attempt + 1 < attempts:
            time.sleep(pause)
    if path is not None and _file_sig(path) != previous:
        time.sleep(pause)
        rows = _records(path)
    return rows


def _subagent_transcript(main: Path | None, agent_id: str, explicit: str) -> Path | None:
    candidates: list[Path] = []
    if explicit:
        candidates.append(Path(explicit))
    if main is not None:
        candidates.append(main.parent / "subagents" / f"agent-{agent_id}.jsonl")
        candidates.append(main.parent / main.stem / "subagents" / f"agent-{agent_id}.jsonl")
    for path in candidates:
        if path.is_file():
            return path
    return None


def _media(block: dict) -> dict | None:
    source = block.get("source") if isinstance(block.get("source"), dict) else {}
    modality = "image" if block.get("type") == "image" else "file"
    media_type = str(source.get("media_type") or "") or None
    if source.get("type") == "base64" and source.get("data"):
        return media_part(modality, f"data:{media_type or ''};base64,{source['data']}", media_type)
    if source.get("url"):
        return media_part(modality, str(source["url"]), media_type)
    if source.get("type") == "text" and source.get("data") is not None:
        return {"type": "text", "content": str(source["data"])}
    return None


def _result_value(content: object) -> object:
    """A tool_result as the model read it: text, or its parts when it holds an image or file."""
    if not isinstance(content, list) or all(not isinstance(block, dict) or block.get("type") == "text" for block in content):
        return _result_text(content)
    parts = []
    for block in content:
        if isinstance(block, str):
            parts.append({"type": "text", "content": block})
        elif isinstance(block, dict) and block.get("type") == "text":
            parts.append({"type": "text", "content": str(block.get("text") or "")})
        elif isinstance(block, dict):
            media = _media(block)
            if media:
                parts.append(media)
    return parts


def _assistant_of(content: object) -> dict:
    """An Anthropic assistant message as one GenAI message. Thinking keeps its text only; empty or redacted thinking and signatures are dropped."""
    if isinstance(content, str):
        return assistant_message(content, [])
    blocks = [block for block in content if isinstance(block, dict)] if isinstance(content, list) else []
    reasoning = [str(block["thinking"]) for block in blocks if block.get("type") == "thinking" and block.get("thinking")]
    text = "\n".join(str(block["text"]) for block in blocks if block.get("type") == "text" and block.get("text"))
    calls = [
        {"id": str(block.get("id") or ""), "name": str(block.get("name") or "tool"), "arguments": block.get("input") if block.get("input") is not None else {}}
        for block in blocks
        if block.get("type") in ("tool_use", "server_tool_use")
    ]
    return assistant_message(text, calls, reasoning)


def _converted(message: dict) -> list[dict]:
    """One Anthropic message as GenAI messages. A user message's tool results become tool messages, in place."""
    content = message.get("content")
    if message.get("role") == "assistant":
        return [_assistant_of(content)]
    role = "system" if message.get("role") == "system" else "user"
    if isinstance(content, str):
        return [{"role": role, "parts": [{"type": "text", "content": content}]}]
    out: list[dict] = []
    parts: list[dict] = []
    for block in content if isinstance(content, list) else []:
        if isinstance(block, str):
            parts.append({"type": "text", "content": block})
            continue
        if not isinstance(block, dict):
            continue
        if block.get("type") == "tool_result":
            if parts:
                out.append({"role": role, "parts": parts})
                parts = []
            out.append(tool_message(str(block.get("tool_use_id") or ""), _result_value(block.get("content"))))
        elif block.get("type") == "text":
            parts.append({"type": "text", "content": str(block.get("text") or "")})
        else:
            media = _media(block)
            if media:
                parts.append(media)
    if parts:
        out.append({"role": role, "parts": parts})
    return out


def _tool_definition(tool: dict) -> dict:
    if "input_schema" not in tool:
        # A server tool such as web search: Anthropic names its type.
        return {"type": "provider", "id": f"anthropic.{tool.get('type') or tool.get('name')}", "name": str(tool.get("name") or ""), "args": {key: value for key, value in tool.items() if key not in ("name", "type")}}
    item = {"type": "function", "name": str(tool.get("name") or "")}
    if tool.get("description"):
        item["description"] = str(tool["description"])
    item["inputSchema"] = tool["input_schema"]
    return item


def _call_ids(content: object) -> tuple[str, ...]:
    return tuple(str(block.get("id")) for block in content if isinstance(block, dict) and block.get("type") == "tool_use") if isinstance(content, list) else ()


def _exact_requests(rows: list[dict]) -> tuple[dict[str, dict], dict[tuple[str, ...], dict]]:
    """Each logged API request by id (its system prompt, tools, and messages), and each logged reply by its tool call ids.

    A transcript row fills in a call's default arguments. The logged reply is what the model wrote.

    Claude Code logs a request as a shape (system and tools), the messages it
    kept from a base request, and new messages by content hash.
    """
    shapes = {str(row.get("shapeHash")): row.get("shape") for row in rows if row.get("type") == "api-request-shape" and isinstance(row.get("shape"), dict)}
    blobs = {str(row.get("hash")): row.get("message") for row in rows if row.get("type") == "api-request-blob" and isinstance(row.get("message"), dict)}
    # A reused ID cannot identify the original arguments. Keep each transcript row in that case.
    replies = [(_call_ids(message.get("content")), message) for message in blobs.values() if message.get("role") == "assistant"]
    counts = Counter(ids for ids, _ in replies)
    occurrences = Counter(_call_ids(_message(row).get("content")) for row in rows if _role(row) == "assistant")
    sent_replies = {ids: message for ids, message in replies if ids and counts[ids] == 1 and occurrences[ids] <= 1}
    logged = {str(row.get("id")): row for row in rows if row.get("type") == "api-request" and row.get("id")}
    # A message the transcript already holds is not logged as a blob: a request names it by its hash. That is a user
    # row's message as written, or with the user rows since the last reply joined into one list of blocks, and an
    # assistant message as one row wrote it or as the rows of one reply add up to.
    merged: dict[tuple[str, str], list[dict]] = {}
    run: list = []
    for row in rows:
        message = _message(row)
        if _role(row) == "user":
            content = message.get("content")
            # ponytail: every user row re-hashes the run so far, the square of a run with no reply in it. Runs are short
            # in real transcripts; cap the run if one ever is not.
            run = run + ([{"type": "text", "text": content}] if isinstance(content, str) else content if isinstance(content, list) else [])
            for form in (message, {"role": "user", "content": run}):
                blobs.setdefault(_blob_hash(form), form)
        elif _role(row) == "assistant":
            run = []
        if _role(row) == "assistant" and isinstance(message.get("content"), list):
            blobs.setdefault(_blob_hash({"role": "assistant", "content": message["content"]}), {"role": "assistant", "content": message["content"]})
            for key in (("request", str(row.get("requestRef") or "")), ("message", _message_id(row))):
                if key[1]:
                    merged.setdefault(key, []).extend(message["content"])
    for content in merged.values():
        blobs.setdefault(_blob_hash({"role": "assistant", "content": content}), {"role": "assistant", "content": content})
    built: dict[str, list[dict] | None] = {}

    def own(row: dict, base: list[dict]) -> list[dict] | None:
        """The request's messages from its base's: the first ``keep`` of them, then its new ones."""
        try:
            keep = int(row.get("keep") or 0)
        except (TypeError, ValueError):
            return None
        tail = [blobs.get(str(key)) for key in row.get("tail") or []]
        if keep < 0 or keep > len(base) or any(blob is None for blob in tail):
            return None
        return base[:keep] + tail

    def messages(request_id: str) -> list[dict] | None:
        """Walk the chain of bases down to a built or base-less request, then build back up. A long session chains
        thousands of requests, so this is a loop, not recursion. A missing base, or a cycle, leaves the chain missing."""
        chain: list[str] = []
        seen: set[str] = set()
        current = request_id
        while current not in built:
            row = logged.get(current)
            if row is None or current in seen:
                built.update(dict.fromkeys(chain))
                return None
            seen.add(current)
            chain.append(current)
            if not row.get("base"):
                break
            current = str(row["base"])
        base = built[current] if current in built else []
        for ident in reversed(chain):
            found = own(logged[ident], base) if base is not None else None
            built[ident] = found
            base = found
        return built[request_id]

    # The system prompt and tools are known whenever the shape is, whether or not every message was found: ``messages``
    # is None when one was not, and the caller rebuilds them from the transcript.
    found = {}
    for request_id, row in logged.items():
        shape = shapes.get(str(row.get("shapeHash"))) or {}
        found[request_id] = {
            "messages": messages(request_id),
            "system": _system_text(shape.get("system")),
            "tools": [_tool_definition(tool) for tool in shape.get("tools") or [] if isinstance(tool, dict)],
        }
    return found, sent_replies


def _blob_hash(message: dict) -> str:
    """The hash Claude Code names a request message by."""
    return hashlib.sha256(json.dumps(message, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")).hexdigest()


def _system_text(system: object) -> str:
    """A request's system prompt: a string, or a list of text blocks."""
    if isinstance(system, str):
        return system
    return "\n".join(str(block.get("text") or "") for block in system or [] if isinstance(block, dict) and block.get("type") == "text") if isinstance(system, list) else ""


def _is_compaction(row: dict) -> bool:
    """Where the model's history restarts. Rows before the last one are not in a request."""
    return row.get("type") == "system" and row.get("subtype") == "compact_boundary"


def _pins(kept: list[dict]) -> Callable[[bytes], dict | None]:
    """Rows from before the compaction a large transcript is read back to that a reader still needs: the shapes, blobs,
    and base requests the kept logged requests point to, and every earlier prompt (the compaction summary holds its turn)."""
    shapes: set[str] = set()
    blobs: set[str] = set()
    requests: set[str] = set()

    def want(row: dict) -> None:
        shapes.add(str(row.get("shapeHash")))
        blobs.update(str(key) for key in row.get("tail") or [])
        if row.get("base"):
            requests.add(str(row["base"]))

    for row in kept:
        if row.get("type") == "api-request":
            want(row)

    def test(line: bytes) -> dict | None:
        if b'"api-request' in line:
            row = parse_line(line)
            kind = row.get("type") if row else None
            if kind == "api-request" and str(row.get("id")) in requests:
                want(row)
                return row
            if (kind == "api-request-shape" and str(row.get("shapeHash")) in shapes) or (kind == "api-request-blob" and str(row.get("hash")) in blobs):
                return row
            return None
        # Every earlier prompt, with a promptId or not: one without names a turn nothing can vouch for, and the reader
        # must see it to say so. A tool result is a user row too. An escaped quote inside a string never reads as "user".
        if b'"user"' in line and b'"type":"tool_result"' not in line and b'"type": "tool_result"' not in line:
            row = parse_line(line)
            return row if row is not None and _is_prompt(row) else None
        return None

    return test


def _earlier_turns(rows: list[dict], before: int, turn_id: str, *, main: bool) -> list[str]:
    """The turns whose prompts come before ``rows[before]``: what the request replays, its compaction summary included.

    Each is named by its prompt id, which is the hook's turn id. A main-thread prompt with no id names a turn nothing can
    find, as "?". A subagent's file holds only the tasks its parent gave it, each stamped with that turn's prompt id.
    """
    found: set[str] = set()
    for row in rows[:before]:
        if not _is_prompt(row):
            continue
        prompt_id = str(row.get("promptId") or "")
        if prompt_id:
            if prompt_id != turn_id:
                found.add(prompt_id)
        elif main and not row.get("isMeta"):
            found.add("?")
    return sorted(found)


def _replayed(rows: list[dict], requests: set[int]) -> dict[int, list[dict]]:
    """Convert a transcript once. Each request sees only the prior messages of its sidechain since compaction."""
    inputs = {}
    histories = {}
    partial = {}
    for row in rows:
        if _is_compaction(row):
            histories.clear()
            partial.clear()
            continue
        role = _role(row)
        if role not in ("user", "assistant"):
            continue
        agent = str(row.get("agentId") or "") if row.get("isSidechain") is True else None
        messages = histories.setdefault(agent, [])
        if id(row) in requests:
            inputs[id(row)] = list(messages)
            if len(inputs) == len(requests):
                break
        content = _message(row).get("content")
        if role == "user":
            messages.extend(_converted({"role": role, "content": content}))
            partial.pop(agent, None)
            continue
        blocks = [{"type": "text", "text": content}] if isinstance(content, str) else content if isinstance(content, list) else []
        mid = _message_id(row)
        prior, earlier = partial.get(agent, ("", []))
        if mid and mid == prior:
            # Replace a split reply without changing the messages of an earlier request.
            blocks = earlier + blocks
            messages.pop()
        messages.append(_assistant_of(blocks))
        partial[agent] = mid, blocks
    return inputs


def _add_context(rows: list[dict], groups: list[dict], turn_id: str, *, main: bool, fork: dict | None = None) -> None:
    """Set each request's exact input messages, output message, system prompt, tools, and stop reason, and the earlier
    turns those input messages hold (``replay_turns``): the sender checks each was traced before it sends them."""
    exact, sent_replies = _exact_requests(rows) if any(row.get("type") == "api-request" for row in rows) else ({}, {})
    position = {id(row): index for index, row in enumerate(rows)}
    replayed = None
    for group in groups:
        own = group.get("rows") or []
        if not own:
            continue
        blocks = [block for row in own for block in (_message(row).get("content") or []) if isinstance(block, dict)]
        call_ids = _call_ids(blocks)
        reply = sent_replies.get(call_ids) if call_ids else None
        group["output_message"] = _assistant_of(reply["content"] if reply else blocks)
        stop = next((_message(row).get("stop_reason") for row in reversed(own) if _message(row).get("stop_reason")), None)
        if stop:
            group["finish_reason"] = str(stop)
        logged = exact.get(str(own[0].get("requestRef") or "")) or {}
        if logged.get("system"):
            group["system_instructions"] = logged["system"]
        if logged.get("tools"):
            group["tool_definitions"] = logged["tools"]
        sent = logged.get("messages")
        if sent is None:
            if replayed is None:
                replayed = _replayed(rows, {id(g["rows"][0]) for g in groups if g.get("rows")})
            group["input_messages"] = replayed[id(own[0])]
        else:
            group["input_messages"] = [converted for message in sent for converted in _converted(message)]
        before = position[id(own[0])]
        earlier = _earlier_turns(rows, before, turn_id, main=main)
        if fork:
            earlier = sorted(set(earlier).union(fork["replay_turns"]))
            if logged.get("messages") is None and not any(_is_compaction(row) for row in rows[:before]):
                group["input_messages"] = fork["input_messages"] + group["input_messages"]
        group["replay_turns"] = earlier


def _fork_context(
    rows: list[dict], child: list[dict], session: str, turn: str, agent: str, parent_requests: list[dict],
) -> dict | None:
    """A fork references its parent's input and copies the launch into its own transcript."""
    if not child or child[0].get("type") != "fork-context-ref":
        return None
    ref = child[0]
    unknown = {"input_messages": [], "replay_turns": ["?"]}
    if ref.get("agentId") != agent or ref.get("parentSessionId") != session or not ref.get("parentLastUuid"):
        return unknown
    copied = next((row for row in child if _role(row) == "assistant"), {})
    if not _message_id(copied):
        return unknown
    launches = [row for row in rows if _role(row) == "assistant" and row.get("sessionId") == session
                and row.get("parentUuid") == ref["parentLastUuid"] and _message_id(row) == _message_id(copied)]
    if len(launches) != 1:
        return unknown
    # Reuse the exact request when this turn includes the launch. A resumed fork can refer to an earlier turn.
    for request in parent_requests:
        if request["rows"][0] is launches[0]:
            return request
    launch = {"rows": launches}
    _add_context(rows, [launch], turn, main=True)
    return launch


def _model_event(seed: dict, assistant: dict, *, prompt: str) -> dict:
    item = {
        "v": 1,
        "harness": "claude-code",
        "provider": "anthropic",
        "event": "model",
        "session_id": seed.get("session_id"),
        "turn_id": seed.get("turn_id"),
        "cwd": seed.get("cwd"),
        "project_root": seed.get("project_root"),
        "environment": seed.get("environment") or "production",
        "model": assistant["model"],
        "prompt": prompt,
        "output": assistant["text"],
        "usage": assistant["usage"],
        "message_id": assistant["id"],
    }
    if assistant.get("tool_calls"):
        item["tool_calls"] = assistant["tool_calls"]
    if assistant.get("tool_results"):
        item["tool_results"] = assistant["tool_results"]
    if assistant.get("agent_id"):
        item["agent_id"] = assistant["agent_id"]
    for key in ("input_messages", "output_message", "system_instructions", "tool_definitions", "finish_reason", "response_id"):
        if assistant.get(key):
            item[key] = assistant[key]
    if "input_messages" in item:
        item["replay_turns"] = list(assistant.get("replay_turns") or [])
    start_ms = assistant.get("start_ms")
    end_ms = assistant.get("end_ms")
    if start_ms is not None:
        item["ts"] = start_ms
    if start_ms is not None and end_ms is not None and end_ms > start_ms:
        item["end_ts"] = end_ms
    return item


def _task_text(rows: list[dict], turn_id: str) -> str:
    """The invocation's task. A resumed subagent's file holds one task per turn, each stamped with that turn's prompt id."""
    tasks = [row for row in rows if _role(row) == "user" and not _is_tool_result(row)]
    own = next((row for row in tasks if turn_id and _row_turn_id(row) == turn_id), None)
    row = own or (tasks[0] if tasks else None)
    return _user_text(row) if row else ""


def enrich_claude_events(
    events: list[dict],
    *,
    attempts: int = 4,
    pause: float = 0.25,
    prior_stop: Callable[[str], int | None] | None = None,
    parent_rows: list[dict] | None = None,
    parent_peers: dict | None = None,
    agent_rows: dict[str, list[dict]] | None = None,
    include_context: bool = True,
) -> list[dict]:
    if not any(event.get("harness") == "claude-code" for event in events):
        return events
    events = _drop_internal_forks(events)
    source = events
    main = [event for event in source if not event.get("agent_id")]
    path_value = next((event.get("transcript_path") for event in main if event.get("transcript_path")), "")
    path = Path(str(path_value)) if path_value else None
    prompt = next(
        (str(event.get("prompt")) for event in source if event.get("event") == "turn_start" and event.get("prompt")),
        "",
    )
    final = next(
        (str(event.get("output")) for event in reversed(source) if event.get("event") == "turn_end" and event.get("output")),
        "",
    )
    anchor = next((event.get("ts") for event in source if event.get("event") == "turn_start" and event.get("ts") is not None), None)
    end_ms = next((event.get("ts") for event in reversed(source) if event.get("event") == "turn_end" and event.get("ts") is not None), None)
    turn_id = next((str(event["turn_id"]) for event in (main or source) if event.get("turn_id")), "")
    session_id = next((str(event.get("session_id")) for event in source if event.get("session_id")), "")
    if turn_id and turn_id == session_id:
        turn_id = ""
    added: list[dict] = []
    results: dict[str, dict[str, str]] = {}
    seed = main[0] if main else (source[0] if source else {})

    def stop_time(prompt_id: str) -> int | None:
        if prompt_id != turn_id:
            return prior_stop(prompt_id) if prior_stop else None
        if any(event.get("interrupted") for event in main):
            return None
        return _as_int(end_ms)

    # A late flush rebuilds the turn, so the main requests have to be in that
    # payload too. Otherwise the resent root starts at the hook time and the
    # model span already stored still starts at the earlier transcript time.
    rows: list[dict] = []
    assistants: list[dict] = []
    peer_turns = {}
    if path is not None and path.is_file():
        since = min((_as_int(event.get("ts")) or 0 for event in source), default=0) or None
        for attempt in range(max(attempts, 1)):
            source_rows = parent_rows if parent_rows is not None else _records(path, since, _is_compaction, _pins)
            # A queued notice can acquire a different prompt ID in each turn of a shared snapshot.
            rows = [dict(row) if row.get("queueTranscriptOnly") else row for row in source_rows if not _agent_of(row)]
            peer_turns = parent_peers if parent_peers is not None else _bind_queued_notices(rows, stop_time)
            assistants = _assistant_after(rows, prompt, anchor_ms=_as_int(anchor), end_ms=_as_int(end_ms), turn_id=turn_id)
            if assistants and (not final or final in assistants[-1]["text"]):
                break
            if attempt + 1 < attempts:
                time.sleep(pause)
        if turn_id and any(_is_prompt(row) and _row_turn_id(row) == turn_id and row.get("turnOrigin") == "task_notification" for row in rows):
            events = [{**event, "turn_origin": "task_notification"} if event.get("event") == "turn_start" else event for event in events]
        results[""] = _tool_results(rows, assistants, turn_id)
        _attach_results(assistants, {**_agent_answers(assistants, source), **results[""]})
        if include_context:
            _add_context(rows, assistants, turn_id, main=True)
        for index, assistant in enumerate(assistants):
            added.append(_model_event(seed, assistant, prompt=prompt if index == 0 else ""))
        if added and not added[-1].get("output") and not added[-1].get("tool_calls") and final:
            added[-1]["output"] = final

    seen_agents: set[str] = set()
    for event in source:
        agent_id = str(event.get("agent_id") or "")
        if not agent_id or agent_id in seen_agents:
            continue
        if event.get("event") not in ("subagent_start", "subagent_prompt", "subagent_end", "tool", "model"):
            continue
        seen_agents.add(agent_id)
        explicit = next(
            (
                str(item.get("agent_transcript_path"))
                for item in source
                if str(item.get("agent_id") or "") == agent_id and item.get("agent_transcript_path")
            ),
            "",
        )
        directory_ready = bool(explicit) or bool(
            path and ((path.parent / "subagents").is_dir() or (path.parent / path.stem / "subagents").is_dir())
        )
        final_output = next(
            (
                str(item.get("output"))
                for item in reversed(events)
                if item.get("event") == "subagent_end"
                and str(item.get("agent_id") or "") == agent_id
                and item.get("output")
            ),
            "",
        )
        if agent_rows is not None:
            # Each turn can assign a different prompt ID to a delivery in the same snapshot.
            sub_rows = [dict(row) if row.get("isMeta") or row.get("queueTranscriptOnly") else row
                        for row in agent_rows[agent_id]]
        elif final_output and directory_ready:
            sub_rows = _read_settled(
                lambda: _subagent_transcript(path, agent_id, explicit),
                final_output,
                attempts,
                pause,
            )
        else:
            sub_path = _subagent_transcript(path, agent_id, explicit)
            sub_rows = _records(sub_path) if sub_path is not None else []
        sub_rows = [row for row in sub_rows if row.get("type") == "fork-context-ref" or _agent_of(row) in ("", "sidechain", agent_id)]
        _bind_queued_notices(sub_rows, stop_time)
        if peer_turns:
            _bind_peer_prompts(sub_rows, session_id, agent_id, peer_turns)
        # The copied launch belongs to the parent. The fork starts work after the first user row.
        forked = sub_rows and sub_rows[0].get("type") == "fork-context-ref"
        start = next((i for i, row in enumerate(sub_rows) if _role(row) == "user"), len(sub_rows)) if forked else 0
        groups = _assistant_after(sub_rows[start:], "", turn_id=turn_id) if sub_rows else []
        if not groups:
            continue
        events = [
            item
            for item in events
            if not (item.get("event") == "model" and str(item.get("agent_id") or "") == agent_id)
        ]
        task = _task_text(sub_rows, turn_id)
        # SubagentStart carries no prompt, and a resume through SendMessage has no Agent call that would.
        events = [
            {**item, "prompt": task}
            if item.get("event") == "subagent_start" and str(item.get("agent_id") or "") == agent_id and not item.get("prompt")
            else item
            for item in events
        ]
        results[agent_id] = _tool_results(sub_rows, groups, turn_id)
        _attach_results(groups, {**_agent_answers(groups, source, agent_id), **results[agent_id]})
        if include_context:
            fork = _fork_context(rows, sub_rows, session_id, turn_id, agent_id, assistants)
            _add_context(sub_rows, groups, turn_id, main=False, fork=fork)
        for index, assistant in enumerate(groups):
            assistant["agent_id"] = assistant.get("agent_id") or agent_id
            added.append(_model_event(seed, assistant, prompt=task if index == 0 else ""))
    if not added:
        return events
    return [_as_seen(event, results.get(str(event.get("agent_id") or ""), {})) for event in events] + added


def _as_seen(event: dict, results: dict[str, str]) -> dict:
    """A hook tool output is the harness's envelope. Keep the text the model read instead."""
    call_id = str(event.get("tool_call_id") or "")
    if event.get("event") != "tool" or call_id not in results:
        return event
    return {**event, "tool_output": results[call_id]}


def _agent_answers(assistants: list[dict], source: list[dict], parent: str = "") -> dict[str, str]:
    """Match a missing tool result by launch ID. Older hooks only have the task text."""
    found: dict[str, str] = {}
    answers: dict[str, list[str]] = {}
    for event in source:
        if event.get("event") != "subagent_end" or not event.get("output"):
            continue
        if (event.get("parent_agent_id") or "") != parent:
            continue
        if event.get("tool_call_id"):
            found[str(event["tool_call_id"])] = str(event["output"])
        elif event.get("prompt"):
            answers.setdefault(str(event["prompt"]), []).append(str(event["output"]))
    candidates: dict[str, list[str]] = {}
    for assistant in assistants:
        for call in assistant.get("tool_calls") or []:
            arguments = call.get("arguments") if isinstance(call.get("arguments"), dict) else {}
            prompt = arguments.get("prompt")
            if call.get("name") in ("Agent", "Task") and isinstance(prompt, str) and prompt in answers:
                candidates.setdefault(prompt, []).append(call["id"])
    for prompt, ids in candidates.items():
        if len(ids) == len(answers[prompt]) == 1:
            found.setdefault(ids[0], answers[prompt][0])
    return found


def _as_int(value: object) -> int | None:
    if value is None:
        return None
    try:
        return int(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None


def _contains(rows: list[dict], needle: str) -> bool:
    if not needle:
        return True
    for row in rows:
        if needle in _blocks(_message(row)):
            return True
    return False


def _row_turn_id(row: dict) -> str:
    for key in ("promptId", "prompt_id", "uuid"):
        if row.get(key):
            return str(row[key])
    return ""


def _choose_user_row(rows: list[dict], prompt: str, anchor_ms: int | None, end_ms: int | None, turn_id: str) -> tuple[int, int | None] | None:
    """Pick the user row for this turn. The same prompt text can occur more than once."""
    matches: list[tuple[int, int | None]] = []
    for index, row in enumerate(rows):
        if not _is_prompt(row):
            continue
        if turn_id and _row_turn_id(row) == turn_id:
            return index, _timestamp_ms(row)
        if prompt and prompt.strip() == _user_text(row).strip():
            matches.append((index, _timestamp_ms(row)))
    if not matches:
        return None
    dated = [(index, stamp) for index, stamp in matches if stamp is not None]
    if anchor_ms is not None and dated:
        slack = 15_000
        window = []
        for index, stamp in dated:
            if end_ms is not None and stamp > end_ms + slack:
                continue
            if stamp + slack >= anchor_ms:
                window.append((index, stamp))
        return min(window, key=lambda item: (abs(item[1] - anchor_ms), -item[0]), default=None)
    return matches[-1]


def _assistant_after(
    rows: list[dict],
    prompt: str,
    *,
    anchor_ms: int | None = None,
    end_ms: int | None = None,
    turn_id: str = "",
) -> list[dict]:
    start = 0
    boundary = None
    prompt_id = turn_id
    if turn_id:
        # A delayed transcript can still end at an older turn with the same prompt.
        known = {_row_turn_id(row) for row in rows if _is_prompt(row) and (row.get("promptId") or row.get("prompt_id"))}
        if known and turn_id not in known:
            return []
    match = _choose_user_row(rows, prompt, anchor_ms, end_ms, turn_id)
    if match:
        index, boundary = match
        start = index + 1
        prompt_id = turn_id or str(rows[index].get("promptId") or "")
    elif prompt and any(_is_prompt(row) for row in rows):
        return []
    groups: list[dict] = []
    index_by_id: dict[str, int] = {}
    for row in rows[start:]:
        if _ends_turn(row, prompt_id):
            if groups or (prompt_id and row.get("promptId")):
                break
            stamp = _timestamp_ms(row)
            if stamp is not None:
                boundary = stamp
            continue
        if _is_tool_result(row):
            stamp = _timestamp_ms(row)
            if stamp is not None:
                boundary = stamp
            continue
        if _role(row) != "assistant":
            continue
        message = _message(row)
        usage = _usage(message)
        model = str(message.get("model") or row.get("model") or "")
        text = _blocks(message)
        calls = _tool_uses(message)
        if not usage and not model and not text and not calls:
            continue
        agent = _agent_of(row)
        stamp = _timestamp_ms(row)
        keys = _group_keys(row)
        found = next((index_by_id[key] for key in keys if key in index_by_id), None)
        # Parallel tool calls are sometimes separate rows with no shared id.
        # They stay one request until a later row brings its own usage.
        if found is None and not keys and groups and (not usage or not groups[-1].get("usage")):
            found = len(groups) - 1
        if found is not None:
            group = groups[found]
            if text:
                group["text"] = f"{group['text']}\n{text}" if group["text"] else text
            if usage and not group["usage"]:
                group["usage"] = usage
            if model and not group["model"]:
                group["model"] = model
            if not group["response_id"]:
                group["response_id"] = _message_id(row)
            if calls:
                _extend_calls(group, calls)
            group["rows"].append(row)
            for key in keys:
                index_by_id[key] = found
            if stamp is not None:
                group["end_ms"] = stamp
                if group["start_ms"] is None or (boundary is not None and boundary < group["start_ms"]):
                    group["start_ms"] = boundary if boundary is not None and boundary < stamp else group["start_ms"]
                boundary = stamp
            continue
        start_ms = boundary if boundary is not None and (stamp is None or boundary < stamp) else stamp
        group = {
            "id": _message_id(row) or _request_id(row),
            "response_id": _message_id(row),
            "model": model,
            "text": text,
            "usage": usage,
            "start_ms": start_ms,
            "end_ms": stamp if stamp is not None else start_ms,
            "agent_id": agent,
            "tool_calls": calls,
            "rows": [row],
        }
        groups.append(group)
        for key in keys:
            index_by_id[key] = len(groups) - 1
        if stamp is not None:
            boundary = stamp
    return groups
