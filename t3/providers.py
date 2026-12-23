"""Bind a T3 turn to its native log before the shared readers reconstruct model requests."""

from __future__ import annotations

import json
import os
import re
from collections import defaultdict, deque
from dataclasses import dataclass, field, replace
from functools import cached_property
from pathlib import Path

from judgment_core import claude_transcript as claude
from judgment_core import codex_transcript as codex
from judgment_core import flush, optin
from judgment_core.rows import records
from t3 import antigravity
from t3.store import STOPPED, Link, NativeAgent, Turn, Unavailable, milliseconds


@dataclass
class AgentHistory:
    """Keep recent turns for requests that need reconstructed input."""

    turns: deque[tuple[int, list[dict]]] = field(default_factory=deque)
    size: int = 0
    omitted_turns: int = 0
    omitted_messages: int = 0

    def append(self, messages: list[dict]) -> None:
        # Each message accounts for a JSON separator or the two list brackets.
        sizes = [len(json.dumps(m, ensure_ascii=False).encode("utf-8")) + 2 for m in messages]
        size = sum(sizes)
        while self.turns and self.size + size > flush.HISTORY_BYTES:
            length, _ = self.turns.popleft()
            self.size -= length
            self.omitted_turns += 1
            self.omitted_messages = 0
        if size > flush.HISTORY_BYTES:
            # Keep the end of an oversized turn. A tool result must stay with its request.
            for start, length in enumerate(sizes):
                if size <= flush.HISTORY_BYTES and messages[start]["role"] != "tool":
                    messages = messages[start:]
                    self.omitted_messages = start
                    break
                size -= length
            else:
                self.omitted_turns += 1
                return
        self.turns.append((size, messages))
        self.size += size

    def messages(self) -> list[dict]:
        return [message for _, turn in self.turns for message in turn]


@dataclass
class CodexChild:
    path: Path
    rows: list[dict]
    by_root: dict[str, list[dict]]
    task_end: str | None

    @cached_property
    def command_ends(self) -> dict[str, str | None]:
        # A usage record can close the displayed span before a tool runs. Only a stop or a new turn bounds it.
        ends = {}
        stop = self.task_end
        for _, _, chunk in reversed(codex._turn_chunks(self.rows)):
            for row in reversed(chunk):
                if _ends_codex_turn(row):
                    stop = row["timestamp"]
                elif row.get("type") == "response_item" and row["payload"].get("type") in codex._CALLS:
                    call = row["payload"].get("call_id") or row["payload"].get("id")
                    if call:
                        ends.setdefault(call, stop)
            stop = chunk[0]["timestamp"]
        return ends


@dataclass
class Session:
    """The native agents and earlier requests of one provider session in this export."""

    history: dict[str, AgentHistory] = field(default_factory=dict)
    conversations: dict[str, str] = field(default_factory=dict)
    compaction_span_id: str | None = None
    claude_stops: dict[str, int | None] = field(default_factory=dict)
    claude_logs: dict[NativeAgent, Path] = field(default_factory=dict)
    claude_rows: dict[str, list[dict]] = field(default_factory=dict)
    claude_deliveries: dict[tuple[str, str], int | None] = field(default_factory=dict)
    claude_result_times: dict[tuple[str, str], int] = field(default_factory=dict)
    claude_command_ends: dict[tuple[str, str], int] = field(default_factory=dict)
    claude_prompts: dict[str, tuple[list[dict], str]] = field(default_factory=dict)
    claude_peers: dict = field(default_factory=dict)
    claude_path: Path | None = None
    rows: list[dict] | None = None
    chunks: dict[str, list[dict]] = field(default_factory=dict)
    codex_children: dict[str, CodexChild] = field(default_factory=dict)
    codex_owners: dict[tuple[str, str], str | None] = field(default_factory=dict)
    antigravity: antigravity.Transcript | None = None
    published_spans: frozenset[str] = frozenset()
    children: dict[str, antigravity.Child] = field(default_factory=dict)
    parent_delivery_ms: dict[int, int] = field(default_factory=dict)
    task_tools: dict = field(default_factory=dict)
    pending_tools: set[str] = field(default_factory=set)


class _MissingTranscript(Unavailable):
    """The provider has not created a log yet."""


def _one_path(base: Path, *patterns: str) -> Path:
    files = {p.resolve() for pattern in patterns for p in base.glob(pattern) if p.is_file() and not p.is_symlink()}
    if not files and not base.is_symlink():
        raise _MissingTranscript("The native transcript is missing.")
    if len(files) != 1 or base.is_symlink() or not next(iter(files)).is_relative_to(base.resolve()):
        raise Unavailable("The native transcript is missing or ambiguous.")
    path = files.pop()
    if not path.stat().st_size:
        raise _MissingTranscript("The native transcript is empty.")
    return path


def _codex_file(session: str, cwd: Path) -> Path:
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", session):
        raise Unavailable("Invalid native session ID.")
    base = Path(os.environ.get("CODEX_HOME") or Path.home() / ".codex")
    name = f"rollout-*-{session}.jsonl"
    path = _one_path(base, f"sessions/*/*/*/{name}", f"archived_sessions/{name}")
    meta = codex.rollout_metadata(path)
    if meta.get("id") != session or meta.get("cwd") != str(cwd):
        raise Unavailable("The Codex rollout does not match its session.")
    return path


def _codex_child(agent: NativeAgent, turn: Turn, cwd: Path) -> Path:
    child = agent.ref.rsplit(":", 1)[-1]
    if agent.session and agent.session != child:
        raise Unavailable("T3 and Codex disagree about the native child.")
    log = _codex_file(child, cwd)
    meta = codex.rollout_metadata(log)
    source = meta.get("source")
    subagent = source.get("subagent") if isinstance(source, dict) else None
    spawn = subagent.get("thread_spawn") if isinstance(subagent, dict) else None
    parent = agent.parent.rsplit(":", 1)[-1] if agent.parent else turn.session
    if (not isinstance(spawn, dict) or meta.get("session_id") not in (None, turn.session)
            or spawn.get("parent_thread_id") != parent):
        raise Unavailable("Codex could not verify a native parent.")
    return log


def _codex_child_turns(chunks: list[tuple[str, str, list[dict]]], agent: NativeAgent,
                       turn: Turn, owners: dict) -> dict[str, str]:
    # Ignore copies of parent turns before the child starts.
    turns = {}
    for native, root, _ in chunks:
        if (turn.thread, turn.session, native) in owners:
            continue
        if turns.setdefault(native, root) != root:
            raise Unavailable("A native Codex turn has two parent turns.")

    # T3 can close a task before Codex appends its last turn. A receipt would hide the late calls.
    if any(turn_id not in turns for turn_id in agent.expected_turn_ids):
        raise Unavailable("The Codex rollout is missing a child turn recorded by T3.")
    roots = turns.values()
    if any(roots):
        if any(not root or native == root for native, root in turns.items()):
            raise Unavailable("A native Codex child turn has no matching parent turn.")
        # Without native turn IDs, only a direct child has a known current parent turn.
        if (turn.end and not agent.expected_turn_ids and not agent.parent
                and agent.status == "completed" and turn.native_turn not in roots):
            raise Unavailable("The Codex rollout is missing the resumed child turn.")
    return turns


def _ends_codex_turn(row: dict) -> bool:
    return row.get("type") == "event_msg" and row["payload"].get("type") in ("task_complete", "turn_aborted")


def _codex_child_end(rows: list[dict]) -> dict:
    # A stopped child can lack a terminal record. Ignore later metadata and earlier turns.
    last_activity = None
    for row in reversed(rows):
        if _ends_codex_turn(row):
            return row
        if codex._turn_marker(row):
            return last_activity or row
        if last_activity is None and row.get("type") in ("response_item", "token_usage_record"):
            last_activity = row
    raise Unavailable("A native Codex turn has no start record.")


def codex_children(turns: list[Turn], cwd: Path, sessions: dict) -> dict[Turn, list[NativeAgent]]:
    # T3 moves a resumed child's task to the latest run. Codex keeps the root turn on each request.
    # Open attempts can share a missing native ID. Each can still have a task from an earlier turn.
    children = {turn: [] for turn in turns if turn.driver == "codex"}
    owners = {(t.thread, t.session, t.native_turn): t for t in children if t.native_turn}
    waiting = {(t.thread, t.session) for t in children if not t.end and not t.native_turn}
    claimed = set()
    for turn in children:
        for agent in turn.agents:
            try:
                log = _codex_child(agent, turn, turn.worktree or cwd)
            except _MissingTranscript:
                if agent.expected_turn_ids or ((turn.end or agent.end) and agent.status not in STOPPED):
                    raise
                continue
            # Keep the fork prefix for full requests. Only the child's own turns count toward its usage.
            child = CodexChild(log, records(log), {}, agent.end)
            state = sessions[turn.driver, turn.session]
            identity = agent.ref.rsplit(":", 1)[-1]
            state.codex_children[identity] = child
            rows = child.rows
            first = codex.rollout_metadata(log).get("subagent_history_start_ordinal")
            if type(first) is int and first > 0:
                rows = [r for r in rows if type(r.get("ordinal")) is int and r["ordinal"] >= first]
            roots = set()
            chunks = codex._turn_chunks(rows)
            for child_turn, root in _codex_child_turns(chunks, agent, turn, owners).items():
                key = (turn.session, child_turn)
                if key in claimed:
                    raise Unavailable("Two Codex child logs claim the same turn.")
                claimed.add(key)
                if root and root != child_turn:
                    roots.add(root)
                    owner = owners.get((turn.thread, turn.session, root))
                    state.codex_owners[identity, child_turn] = (
                        owner.provider_turn if owner and owner.end else None)
            if not roots:
                child.by_root[turn.native_turn] = codex._turn_rows(rows, "", "", turn.native_turn)
                children[turn].append(agent)
                continue
            for native, root, chunk in chunks:
                if root in roots and native != root:
                    child.by_root.setdefault(root, []).extend(chunk)
            for root in roots:
                owner = owners.get((turn.thread, turn.session, root))
                # A resumed helper can log its new root before T3 confirms the open turn ID.
                # Export only the work that belongs to a verified closed turn.
                if not owner and (turn.thread, turn.session) in waiting:
                    continue
                if not owner:
                    raise Unavailable("A native Codex task has no matching parent turn.")
                if not owner.end:
                    continue
                if (owner.worktree or cwd) != (turn.worktree or cwd):
                    raise Unavailable("The Codex rollout belongs to another workspace.")
                # Use the same Codex timestamps before and after T3 moves the task to a later run.
                chunk = child.by_root.get(root)
                if not chunk:
                    raise Unavailable("A native Codex turn has no matching requests.")
                end = _codex_child_end(chunk)
                status = agent.status
                if owner != turn:
                    # The parent can resume alone. A final child turn without a stop record keeps its T3 status.
                    if _ends_codex_turn(end):
                        status = "interrupted" if end["payload"]["type"] == "turn_aborted" else "completed"
                    elif chunk[-1] is not rows[-1]:
                        status = "interrupted"
                children[owner].append(replace(agent, start=chunk[0]["timestamp"], end=end["timestamp"], status=status))
    return children


def _codex_attempts(rows: list[dict], seed: dict, status: str):
    # A steer can interrupt a request before any assistant text reaches the rollout.
    # The native reader reconciles these attempts with rendered responses by response ID.
    seen = set()
    start = seed["ts"]
    child = seed.get("agent_id")
    turn_id = seed["turn_id"]
    unfinished = None
    for row in rows:
        marker = codex._turn_marker(row)
        if marker:
            turn_id = marker
            # One parent request can resume the child. Only its last turn can still be open.
            unfinished = turn_id
        if _ends_codex_turn(row) and (row["payload"].get("turn_id") or turn_id) == unfinished:
            unfinished = None
        if row.get("type") != "token_usage_record":
            continue
        payload = row["payload"]
        response = payload.get("response_id")
        if (not response or response in seen or payload.get("thread_id") != (child or seed["session_id"])
                or payload.get("session_id", seed["session_id"]) != seed["session_id"]
                or payload.get("turn_id") != turn_id):
            continue
        seen.add(response)
        end = codex._stamp(row)
        if end is None:
            raise Unavailable("A Codex request has no timestamp.")
        yield dict(seed, event="model", response_id=response, ts=end, start_ts=start, end_ts=end,
                   model=payload["model"], provider="openai", usage=dict(payload["usage"], input_includes_cache=True))
        start = end
    if unfinished and status not in STOPPED:
        raise Unavailable("The Codex rollout has no completion record yet.")


def _codex_events(seed: dict, path: Path, turn: Turn, session: Session, compact: bool) -> list[dict]:
    logs = {}
    chunks = {}
    child_threads = {}
    for agent in turn.agents:
        identity = agent.ref.rsplit(":", 1)[-1]
        child = session.codex_children[identity]
        logs[agent] = child.path
        chunks[agent] = child.by_root[turn.native_turn]
        source = child.rows[:1] + chunks[agent] if compact else child.rows
        child_threads[identity] = codex.read_thread(child.path, root_turn_id=turn.native_turn, rows=source)
    if session.rows is None:
        session.rows = records(path)
        current = None
        for row in session.rows:
            marker = codex._turn_marker(row)
            if marker and marker != current:
                if marker in session.chunks:
                    raise Unavailable("The Codex rollout has a repeated turn.")
                current = marker
                session.chunks[current] = []
            if current:
                session.chunks[current].append(row)
    rows = session.chunks.get(turn.native_turn, [])
    attempts = list(_codex_attempts(rows, seed, turn.status))
    source = session.rows[:1] + rows if compact else session.rows
    thread = codex.read_thread(path, turn_id=turn.native_turn, rows=source)
    start = dict(seed, event="turn_start")
    if any(codex._is_compaction(row) for row in rows):
        # A manual compaction can have a bill and no assistant step. Keep its usage on the turn.
        ids = set(thread["compactions"])
        start["compaction_usage"] = [e["usage"] for e in attempts if e["response_id"] in ids]
        attempts = [e for e in attempts if e["response_id"] not in ids]
        if thread["complete"] and not (thread["steps"] or attempts or turn.agents or turn.tools):
            start.update(turn_origin="compaction", prompt=turn.opening_prompt or "")
    elif turn.compacted:
        raise Unavailable("The Codex rollout has no compaction record yet.")
    prepared = codex.enrich_codex_events([start, *attempts, *_native_events(seed, logs, chunks)], attempts=1,
                                         parent=thread, child_threads=child_threads)
    interrupted = {}
    for event in prepared:
        if event["event"] != "model":
            continue
        agent = event.get("agent_id")
        previous = interrupted.pop(agent, None)
        if previous is not None:
            # The next response can inherit the interrupted request's start in the rollout.
            event["start_ts"] = max(previous, event.get("start_ts", previous))
        # An interrupted request can have a usage record and only opaque reasoning.
        # An empty assistant message would appear as a lost reply in the next request.
        if not event.get("output") and not event.get("tool_calls") and not event.get("output_message", {}).get("parts"):
            event["is_error"] = True
            interrupted[agent] = event["end_ts"]
    return prepared


def _usage_matches(turn: Turn, models: list[dict], compactions: list[dict]) -> bool:
    inputs = outputs = 0
    for index, model in enumerate(models):
        # A native notice after the T3 turn closed can start a new request outside its token totals.
        if index and model.get("post_turn_wake") and turn.tokens == (inputs, outputs):
            return True
        usage = model.get("usage") or {}
        inputs += usage.get("input_tokens", 0)
        if turn.driver != "codex":
            inputs += usage.get("cache_read_input_tokens", 0) + usage.get("cache_creation_input_tokens", 0)
        outputs += usage.get("output_tokens", 0)
    if turn.tokens == (inputs, outputs):
        return True
    # Some T3 totals include compaction. Only count requests that the native reader identified as such.
    for usage in compactions:
        inputs += usage.get("input_tokens", 0)
        outputs += usage.get("output_tokens", 0)
    return turn.tokens == (inputs, outputs)


def _main_prompt(row: dict) -> bool:
    return (claude._is_prompt(row) and bool(row.get("promptId")) and not claude._agent_of(row)
            and not row.get("queueTranscriptOnly") and not row.get("isMeta") and not row.get("interruptedByCancel"))


def _command_text(row: dict) -> str:
    # Skills put the message before the command name. Built-in commands put it after the name.
    message = r"(?:<command-message>[^<]*</command-message>\s*)?"
    pattern = message + r"<command-name>(/[^<]+)</command-name>\s*" + message + r"(?:<command-args>(.*)</command-args>)?"
    match = re.fullmatch(pattern, claude._user_text(row).strip(), re.DOTALL)
    return f"{match[1]} {match[2] or ''}".strip() if match else ""


def _claude_command(turn: Turn, target: dict) -> str:
    if turn.status != "completed" or not (turn.opening_prompt or "").startswith("/"):
        return ""
    if turn.compacted:
        return "compaction"
    if target.get("sessionId") == turn.session and (
            target.get("subtype") == "local_command" or claude._message(target).get("model") == "<synthetic>"):
        return "local_command"
    return ""


def _claude_unbound(rows: dict, turn: Turn, stops: dict, origin: str) -> list[dict]:
    # A stop or a command can leave a placeholder ID. Match only the prompts delivered in this turn.
    start, end = milliseconds(turn.start), milliseconds(turn.end)
    prompts = {}
    for row in rows.values():
        if row.get("sessionId") != turn.session or not _main_prompt(row) or row["promptId"] in stops:
            continue
        stamp = claude._timestamp_ms(row)
        if stamp is None or stamp < start:
            raise Unavailable("Claude has an unmatched prompt before this T3 turn.")
        if stamp <= end:
            prompts.setdefault(row["promptId"], row)
    found = list(prompts.values())
    if not origin:
        expected = (turn.opening_prompt, *turn.inline_inputs)
        if len(found) > len(expected):
            raise Unavailable("Claude has an unmatched prompt in a stopped turn.")
        for text, row in zip(expected, found):
            if text:
                command = _command_text(row)
                matches = command == text.strip() if command else text in claude._user_text(row)
                if not matches:
                    raise Unavailable("Claude has an unmatched prompt in a stopped turn.")
        return found
    if len(found) != 1 or _command_text(found[0]) != turn.opening_prompt.strip():
        raise Unavailable("Claude could not verify the command prompt.")
    prompt = found[0]
    if origin == "compaction":
        if not any(r.get("isCompactSummary") and r.get("promptId") == prompt["promptId"]
                   and claude._is_compaction(rows.get(r.get("parentUuid"), {})) for r in rows.values()):
            raise Unavailable("Claude has no compaction summary for the command.")
    elif rows[turn.native_turn].get("parentUuid") != prompt["uuid"]:
        raise Unavailable("Claude could not match the local command result.")
    return found


def _claude_prompts(rows: dict, turn: Turn, stops: dict) -> tuple[list[dict], str]:
    # A steer can start a second prompt before T3 closes the provider turn.
    current = turn.native_turn
    if not (turn.tools or turn.agents or any(turn.tokens or ())):
        origin = _claude_command(turn, rows.get(current, {}))
        if origin or (current not in rows and turn.status in STOPPED):
            return _claude_unbound(rows, turn, stops, origin), origin
    prompts = {}
    seen = set()
    while current in rows and current not in seen:
        seen.add(current)
        row = rows[current]
        if row.get("sessionId") != turn.session:
            break
        if _main_prompt(row):
            if row["promptId"] in stops:
                break
            if prompts and (claude._timestamp_ms(row) or 0) < milliseconds(turn.start):
                raise Unavailable("Claude has an unmatched prompt before this T3 turn.")
            prompts[row["promptId"]] = row
        current = row.get("parentUuid")
        if not current and claude._is_compaction(row):
            current = row.get("logicalParentUuid")
    if not prompts:
        raise Unavailable("The Claude turn has no verified prompt.")
    return list(reversed(prompts.values())), ""


def _claude_tools(events: list[dict], session: Session) -> list[dict]:
    tools = []
    for event in events:
        if event["event"] != "model":
            continue
        results = {result["id"]: result["response"] for result in event.get("tool_results", [])}
        for call in event.get("tool_calls", []):
            if call["id"] in results:
                agent = event.get("agent_id", "")
                request = event.get("end_ts") or event.get("ts")
                result = session.claude_result_times.get((agent, call["id"]), request)
                tools.append({
                    "event": "tool", "harness": "claude-code", "agent_id": agent,
                    "ts": request, "native_interval": (request, max(request, result)), "tool_name": call["name"],
                    "tool_call_id": call["id"], "tool_input": call["arguments"], "tool_output": results[call["id"]],
                })
    return tools


def _check_claude_workspace(folder: Path, cwd: Path) -> None:
    if (not folder.is_absolute() or not folder.resolve().is_relative_to(cwd)
            or optin.find_optin(folder) != optin.find_optin(cwd)):
        raise Unavailable("The Claude prompt belongs to another workspace.")


def _claude_children(session: Session, turns: list[Turn], cwd: Path) -> None:
    agents = {agent.ref: agent for turn in turns for agent in turn.agents}
    workspaces = {turn.worktree or cwd for turn in turns if turn.end}
    parent = turns[0].session
    for child, agent in agents.items():
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", child):
            raise Unavailable("Invalid native agent ID.")
        try:
            log = _one_path(session.claude_path.parent / parent, f"subagents/agent-{child}.jsonl")
        except _MissingTranscript:
            if agent.end and agent.status not in STOPPED:
                raise
            continue
        rows = records(log)
        prompts = [row for row in rows if claude._is_prompt(row)]
        # A fork can stop before its first prompt. An assistant record still needs a verified prompt.
        if not prompts and (not agent.end or agent.status in STOPPED) and all(
            row.get("agentId") in (None, child) and row.get("sessionId") in (None, parent)
            and row.get("parentSessionId") in (None, parent)
            and (not agent.end or row.get("type") == "fork-context-ref") for row in rows
        ):
            continue
        if not prompts or any(row.get("agentId") != child or row.get("sessionId") != parent for row in prompts):
            raise Unavailable("Claude could not verify a native task.")
        for folder in {row["cwd"] for row in prompts if row.get("cwd")}:
            for workspace in workspaces:
                _check_claude_workspace(Path(folder), workspace)
        # A second delivery can share the first prompt ID. The next call cannot precede that delivery.
        pending = None
        unanswered = set()
        for row in rows:
            message = claude._message(row)
            content = message.get("content")
            if claude._role(row) == "assistant":
                unanswered.update(call["id"] for call in claude._tool_uses(message) if call["id"])
            elif isinstance(content, list) and claude._role(row) == "user":
                stamp = claude._timestamp_ms(row)
                for block in content:
                    if not isinstance(block, dict) or block.get("type") != "tool_result":
                        continue
                    if stamp is not None and block.get("tool_use_id"):
                        call = str(block["tool_use_id"])
                        session.claude_result_times[child, call] = stamp
                        unanswered.discard(call)
            if claude._is_prompt(row) and not row.get("queueTranscriptOnly"):
                # A resume moves the T3 task. Its new stop time cannot extend an earlier interrupted command.
                if unanswered and (stamp := claude._timestamp_ms(row)) is not None:
                    for call in unanswered:
                        session.claude_command_ends[child, call] = stamp
                    unanswered.clear()
                pending = row
            elif pending and claude._role(row) == "assistant":
                message_id = claude._message_id(row) or claude._request_id(row)
                if message_id:
                    session.claude_deliveries[child, message_id] = claude._timestamp_ms(pending)
                pending = None
        if agent.end:
            for call in unanswered:
                session.claude_command_ends[child, call] = milliseconds(agent.end)
        if pending and agent.end and agent.status not in STOPPED:
            raise Unavailable("A Claude native task has no reply to its last message yet.")
        session.claude_logs[agent] = log
        session.claude_rows[child] = rows


def _native_events(seed: dict, logs: dict[NativeAgent, Path], chunks: dict | None = None) -> list[dict]:
    events = []
    for agent, log in logs.items():
        # The Codex reference is the spawn call and the child ID. Claude stores the child ID alone.
        child = agent.ref.rsplit(":", 1)[-1]
        parent = agent.parent.rsplit(":", 1)[-1] if agent.parent else ""
        event = dict(seed, agent_id=child, parent_agent_id=parent, agent_transcript_path=str(log))
        start = dict(event, event="subagent_start", ts=milliseconds(agent.start))
        events.append(start)
        if chunks is not None:
            events.extend(_codex_attempts(chunks[agent], start, agent.status))
        if agent.end:
            events.append(dict(event, event="subagent_end", ts=milliseconds(agent.end),
                               is_error=agent.status not in ("completed", "idle")))
    return events


def prepare_claude(session: Session, turns: list[Turn], cwd: Path) -> None:
    base = Path(os.environ.get("CLAUDE_CONFIG_DIR") or Path.home() / ".claude")
    session.claude_path = _one_path(base / "projects", f"*/{turns[0].session}.jsonl")
    session.rows = records(session.claude_path)
    _claude_children(session, turns, cwd)
    by_uuid = {row["uuid"]: row for row in session.rows if row.get("uuid")}
    stops = {}
    for turn in turns:
        if turn.end:
            prompts, origin = _claude_prompts(by_uuid, turn, stops)
            session.claude_prompts[turn.provider_turn] = prompts, origin
            for prompt in prompts:
                stops[prompt["promptId"]] = milliseconds(turn.end) if turn.status == "completed" else None
    # Bind peer notices across prompt boundaries before indexing the compact view. Keep the original rows for uploads.
    rows = [dict(row) if row.get("queueTranscriptOnly") else row for row in session.rows if not claude._agent_of(row)]
    session.claude_peers = claude._bind_queued_notices(rows, stops.get)
    chunk = []
    for row in rows:
        if _main_prompt(row):
            chunk = session.chunks.setdefault(row["promptId"], [])
        chunk.append(row)


def _claude_events(turn: Turn, seed: dict, cwd: Path, session: Session, compact: bool) -> list[dict]:
    # A SendMessage moves the T3 task to the latest run. The native prompt ID still owns each reply.
    stops = session.claude_stops
    current = {agent.ref for agent in turn.agents}
    prepared = []
    seed.update(harness="claude-code", transcript_path=str(session.claude_path))
    prompts, origin = session.claude_prompts[turn.provider_turn]
    for prompt in prompts:
        _check_claude_workspace(Path(prompt.get("cwd") or ""), cwd)
        seed["turn_id"] = prompt["promptId"]
        stop = dict(seed, event="turn_end", ts=milliseconds(turn.end), interrupted=turn.status != "completed")
        source = [dict(seed, event="turn_start", prompt=claude._user_text(prompt)), *_native_events(seed, session.claude_logs), stop]
        rows = session.chunks.get(seed["turn_id"]) if compact else None
        events = claude.enrich_claude_events(source, attempts=1, prior_stop=stops.get, parent_rows=rows or session.rows,
                                             parent_peers=session.claude_peers if rows else None,
                                             agent_rows=session.claude_rows, include_context=not compact)
        # Claude records a cancellation acknowledgment in the transcript without a model request.
        events = [event for event in events if event.get("model") != "<synthetic>"]
        if origin:
            events[0].update(turn_origin=origin, prompt=turn.opening_prompt)
        calls = defaultdict(list)
        for event in events:
            if event["event"] == "model":
                received = session.claude_deliveries.get((event.get("agent_id"), event.get("message_id")))
                if received is not None and event.get("ts", 0) < received <= event.get("end_ts", 0):
                    event["ts"] = received
                calls[event.get("agent_id")].append(event)
        for event in events:
            child = event.get("agent_id")
            if event["event"] == "turn_end" or (child and child not in calls):
                continue
            if child and child not in current:
                # Only the latest run has T3 task times. Earlier calls have their own native times.
                if event["event"] == "subagent_start":
                    event["ts"] = calls[child][0]["ts"]
                elif event["event"] == "subagent_end":
                    last = calls[child][-1]
                    event.update(ts=last.get("end_ts", last["ts"]), is_error=False)
            prepared.append(event)
        stops[prompt["promptId"]] = None if stop["interrupted"] else stop["ts"]
    prepared.extend(_claude_tools(prepared, session))
    return prepared or [dict(seed, event="turn_start")]


def _check_responses(turn: Turn, events: list[dict], session: Session) -> None:
    # A task can close in T3 before the provider writes the final response.
    last = {e.get("agent_id", ""): e for e in events if e["event"] == "model"}
    children = {e["agent_id"] for e in events if e["event"] == "subagent_start"}
    stopped = {a.session or a.ref.rsplit(":", 1)[-1] for a in turn.agents if a.status in STOPPED}
    if turn.status in STOPPED:
        stopped.add("")
        if turn.driver == "antigravity" and all(a.session or a.status in STOPPED for a in turn.agents):
            # A stop can precede a provider binding. A bound sibling can still need its final reply.
            stopped.update(children - {a.session for a in turn.agents})
    if turn.driver == "claudeAgent" and any(a.ref not in children and a.status not in STOPPED for a in turn.agents):
        raise Unavailable("Claude could not verify a native task.")
    if children - last.keys() - stopped:
        raise Unavailable("A native child has no complete model records.")
    if turn.driver == "antigravity":
        ends = {agent.session: agent.end for agent in turn.agents}
        for child in children - stopped:
            task = session.children[child]
            if not task.requests and antigravity.awaiting_reply(task.unanswered, ends.get(child, turn.end)):
                raise Unavailable("An Antigravity child has no reply to its last message yet.")
    if "" not in last and "" not in stopped and events[0].get("turn_origin") not in ("compaction", "local_command"):
        raise Unavailable("The native turn has no complete model records.")
    if turn.driver != "codex":
        # A later turn can resume a child after a tool request. Check its last request across the tree.
        session.pending_tools.difference_update(last)
        session.pending_tools.difference_update(stopped)
        session.pending_tools.update(agent for agent, response in last.items()
                                     if agent not in stopped and response.get("tool_calls") and not response.get("is_error"))


def events(home: Path, turn: Turn, cwd: Path, rules, links: list[Link], session: Session, *, compact: bool = False) -> list[dict]:
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", turn.session):
        raise Unavailable("Invalid native session ID.")
    seed = dict(session_id=turn.session, turn_id=turn.native_turn, cwd=str(cwd), ts=milliseconds(turn.start))
    if turn.driver == "codex":
        path = _codex_file(turn.session, cwd)
        seed.update(harness="codex", transcript_path=str(path))
        prepared = _codex_events(seed, path, turn, session, compact)
    elif turn.driver == "claudeAgent":
        prepared = _claude_events(turn, seed, cwd, session, compact)
    elif turn.driver == "antigravity":
        base = home / "userdata/providers/antigravity"
        path = _one_path(base, f"*/antigravity-acp/brain/{turn.session}/.system_generated/logs/transcript_full.jsonl")
        own = [link for link in links if link.provider_turn == turn.provider_turn]
        prepared = antigravity.events(path, turn, seed, rules, own, session)
    else:
        raise Unavailable("No native reader for this T3 provider.")
    # A failed send still has a native tool result. Only successful sends can have a delivery link.
    tools = {tool.call_id: tool for tool in turn.tools}
    for event in prepared:
        if event["event"] != "tool" or event.get("tool_call_id") not in tools:
            continue
        tool = tools[event["tool_call_id"]]
        if tool.start and tool.end:
            # ACP orders results by step. T3 can finish a tool after the next rounded ACP timestamp.
            event.update(start_ts=milliseconds(tool.start), end_ts=milliseconds(tool.end))
        if tool.status == "failed":
            event["is_error"] = True
    _check_responses(turn, prepared, session)
    models = [event for event in prepared if event["event"] == "model" and not event.get("agent_id")]
    if turn.tokens and not _usage_matches(turn, models, prepared[0].get("compaction_usage", [])):
        raise Unavailable(f"The {turn.driver} transcript does not match the T3 token totals.")
    prepared.append(dict(seed, event="turn_end", ts=milliseconds(turn.end), is_error=turn.status != "completed",
                         output=models[-1].get("output", "") if models else ""))
    return prepared
