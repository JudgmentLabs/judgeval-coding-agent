"""Read identities and launches from the local T3 Code projections."""

from __future__ import annotations

import json
import re
import sqlite3
from dataclasses import dataclass, field, replace
from datetime import datetime
from pathlib import Path
from urllib.parse import unquote


class Unavailable(Exception):
    """T3 or the native transcript cannot verify this tree."""


class Pending(Unavailable):
    """The session has a run or a task in progress."""


class SnapshotChanged(Pending):
    """T3 changed a selected turn while the reader built its spans."""


class InvalidRoot(Unavailable):
    """The selected thread cannot be the root of a local trace."""


STOPPED = {"cancelled", "interrupted", "failed"}
SEND_TOOLS = ("t3_thread_send", "t3_thread_send_attachments")
T3_TOOLS = {prefix + name: name for prefix in ("t3-code.", "t3-code-direct.", "mcp__t3-code__", "mcp_t3-code_")
            for name in ("delegate_task", *SEND_TOOLS, "tool_call")}


@dataclass(frozen=True)
class NativeAgent:
    ref: str
    parent: str | None
    start: str
    end: str | None
    status: str
    session: str | None = None
    expected_turn_ids: tuple[str, ...] = ()
    thread: str | None = None


@dataclass(frozen=True)
class Tool:
    call_id: str | None
    start: str
    end: str
    status: str
    stopped_task: str | None = None


@dataclass(frozen=True)
class Turn:
    thread: str
    run: str
    attempt: int
    provider_turn: str
    driver: str
    session: str
    native_turn: str
    start: str
    end: str | None
    status: str
    opening_message: str | None
    delegated_task: str | None
    sender_thread: str | None
    agents: tuple[NativeAgent, ...] = ()
    worktree: Path | None = None
    tools: tuple[Tool, ...] = ()
    tokens: tuple[int, int] | None = None
    opening_prompt: str | None = None
    compacted: bool = False
    acp_input_offset: int = 0
    previous_session: bool = False
    inline_inputs: tuple[str, ...] = ()
    native_tasks: int = 0
    awaiting_sender: bool = False
    # New tool events in an open turn do not change the completed part of the trace.
    tool_count: int = field(default=0, compare=False)
    failed_tools: int = field(default=0, compare=False)
    last_tool_at: str | None = field(default=None, compare=False)


@dataclass(frozen=True)
class Link:
    provider_turn: str | None
    task: str
    child: str
    status: str | None
    delivery: str | None
    start: str
    end: str | None
    child_run: str | None = None
    call_id: str | None = None
    message: str | None = None
    transport: str | None = None
    received_run: str | None = None
    target_turn: str | None = None
    received_at: str | None = None
    environment: str | None = None
    attachments: bool = False
    inferred_launch: bool = False
    awaiting_task: bool = False
    awaiting_recipient: bool = False
    native_sender: str | None = None
    native_turn: str | None = None
    sender_thread: str | None = None

    def matches_receipt(self, name: str, result: dict) -> bool:
        if self.message:
            # T3 can requeue the same message under a different run ID.
            return (name in SEND_TOOLS and result.get("messageId") == self.message
                    and result.get("threadId") == self.child)
        if name != "delegate_task" or not self.task or result.get("taskId") != self.task:
            return False
        remote = result.get("remoteChild")
        if remote is not None:
            return (isinstance(remote, dict) and remote.get("threadId") == self.child
                    and remote.get("environmentId") == self.environment
                    and (not remote.get("runId") or not self.child_run or remote["runId"] == self.child_run))
        # A compact receipt can retain just the task ID.
        child, run = result.get("childThreadId"), result.get("childRunId")
        if child is None:
            return run is None
        return child == self.child and (not run or not self.child_run or run == self.child_run)


@dataclass(frozen=True)
class Message:
    thread: str
    message: str
    sender: str | None
    sender_environment: str | None
    run: str
    turn: str | None
    received: str | None
    intent: str | None
    status: str
    run_status: str
    task: str | None


@dataclass
class Tree:
    turns: list[Turn]
    links: list[Link]
    outgoing: list[Link]
    incoming: list[Message]
    stopped: list[tuple[str, str, str | None]]
    launch_run: str | None = None
    active_tasks: int = 0
    attachment_tasks: list[Link] = field(default_factory=list)
    machines: dict[str, str] = field(default_factory=dict)


def session_ids(turns: list[Turn]) -> set[str]:
    ids = {turn.session for turn in turns if turn.session}
    ids.update(agent.session for turn in turns for agent in turn.agents if agent.session)
    ids.update(agent.ref.rsplit(":", 1)[-1] for turn in turns if turn.driver == "codex" for agent in turn.agents)
    return ids


def milliseconds(timestamp: str) -> int:
    if not isinstance(timestamp, str):
        raise Unavailable("A T3 event has no timestamp.")
    return int(datetime.fromisoformat(timestamp.replace("Z", "+00:00")).timestamp() * 1000)


def connect(home: Path) -> sqlite3.Connection:
    database = home / "userdata" / "statev2.sqlite"
    db = sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True, timeout=1)
    db.execute("PRAGMA query_only = ON")
    return db


def project_id(db: sqlite3.Connection, cwd: Path) -> str:
    projects = db.execute(
        "SELECT project_id FROM projection_projects WHERE workspace_root = ? AND deleted_at IS NULL",
        (str(cwd.resolve()),),
    ).fetchall()
    if len(projects) != 1:
        raise Unavailable("Select the root directory of one local T3 project.")
    return projects[0][0]


def roots(db: sqlite3.Connection, project: str, since: str) -> list[str]:
    """Only a new top-level thread can start a session in watch mode."""
    return [row[0] for row in db.execute("""
        SELECT thread_id FROM orchestration_v2_projection_threads
        WHERE project_id = ? AND created_at >= ? AND deleted_at IS NULL
          AND json_extract(payload_json, '$.lineage.parentThreadId') IS NULL
          AND json_extract(payload_json, '$.delegatedFrom') IS NULL
        ORDER BY created_at
    """, (project, since))]


def _tasks(db: sqlite3.Connection, thread: str) -> sqlite3.Cursor:
    return db.execute("""
        SELECT item.provider_turn_id, s.subagent_id, s.child_thread_id,
               s.status, s.completion_delivery_state, s.started_at, s.completed_at,
               json_extract(s.payload_json, '$.remoteChild'), s.origin, json_extract(s.payload_json, '$.nativeTaskRef.nativeId'),
               json_extract(s.payload_json, '$.nativeTaskRef.strength'),
               json_extract(parent.payload_json, '$.nativeTaskRef.nativeId'),
               json_extract(child.payload_json, '$.nativeThreadRef.nativeId'),
               CASE WHEN s.origin = 'provider_native' AND child.driver = 'codex' THEN (
                   SELECT json_group_array(json_extract(v.payload_json, '$.nativeTurnRef.nativeId'))
                   FROM orchestration_v2_projection_provider_turns v
                   WHERE v.thread_id = child.thread_id AND v.provider_thread_id = child.provider_thread_id
                     AND (s.completed_at IS NOT NULL OR v.completed_at IS NOT NULL)
                     AND json_extract(v.payload_json, '$.nativeTurnRef.driver') = 'codex'
                     AND json_extract(v.payload_json, '$.nativeTurnRef.strength') = 'strong'
               ) END
        FROM orchestration_v2_projection_subagents s
        LEFT JOIN orchestration_v2_projection_subagents parent
          ON parent.thread_id = s.thread_id AND parent.subagent_id = s.parent_node_id
        LEFT JOIN orchestration_v2_projection_provider_threads child
          ON child.thread_id = s.child_thread_id AND child.provider_thread_id = json_extract(s.payload_json, '$.providerThreadId')
          AND child.driver = json_extract(s.payload_json, '$.driver')
          AND child.driver = json_extract(child.payload_json, '$.nativeThreadRef.driver')
          AND json_extract(child.payload_json, '$.nativeThreadRef.strength') = 'strong'
        LEFT JOIN orchestration_v2_projection_turn_items item
          ON item.thread_id = s.thread_id AND item.run_id = s.run_id AND item.type = 'subagent'
          AND item.node_id = s.subagent_id
        WHERE s.thread_id = ?
    """, (thread,))


def stopped_before_start(stopped: list[tuple], link: Link) -> bool:
    # T3 can move a queued message to a new run before it cancels it. The message ID stays the same.
    for thread, run, message in stopped:
        if thread != link.child:
            continue
        if message and link.message:
            if message == link.message:
                return True
        elif run == link.child_run and run:
            return True
    return False


def _messages(db: sqlite3.Connection, thread: str):
    rows = db.execute("""
        SELECT i.thread_id, json_extract(i.payload_json, '$.messageId'),
               coalesce(json_extract(i.payload_json, '$.linkedSender.threadId'), json_extract(i.payload_json, '$.senderThreadId')),
               json_extract(i.payload_json, '$.linkedSender.environmentId'),
               i.run_id, i.provider_turn_id, json_extract(i.payload_json, '$.startedAt'),
               json_extract(i.payload_json, '$.inputIntent'), i.status, r.status,
               json_extract(r.payload_json, '$.delegatedTaskId')
        FROM orchestration_v2_projection_turn_items i
        JOIN orchestration_v2_projection_runs r ON r.thread_id = i.thread_id AND r.run_id = i.run_id
        WHERE i.thread_id = ? AND i.type = 'user_message'
          AND (json_extract(i.payload_json, '$.senderThreadId') IS NOT NULL
               OR json_extract(i.payload_json, '$.linkedSender') IS NOT NULL
               OR json_extract(i.payload_json, '$.inputIntent') IN ('steer', 'promoted_queued_to_steer')
               OR EXISTS (
                   SELECT 1 FROM orchestration_v2_projection_run_attempts a
                   WHERE a.thread_id = i.thread_id AND a.run_id = i.run_id AND a.attempt_ordinal > 1
                     AND json_extract(a.payload_json, '$.reason') = 'steering_restart'
                     AND json_extract(a.payload_json, '$.rootNodeId') = i.node_id
               ))
    """, (thread,))
    for row in rows:
        yield Message(*row)


def delivery(link: Link, targets: list[Message], provider_runs: dict, stopped: list[tuple],
             delegated: set[str]) -> Link | None:
    # T3 can move a message between runs. Its ID, sender, and recipient stay the same.
    if not targets:
        # T3 creates the queued run before it creates the user_message item. Do not claim delivery yet.
        openings = [turn for (thread, _), runs in provider_runs.items() if thread == link.child
                    for turn in runs if turn.opening_message == link.message]
        if openings and all(t.status == "queued" and not t.provider_turn and not t.end for t in openings):
            return link
        # A canceled queue entry cannot hide a run that already opened with this message.
        if not openings and stopped_before_start(stopped, link):
            return None
    if len(targets) != 1:
        raise Unavailable("T3 could not confirm the message recipient.")
    target = targets[0]
    run, turn, received, intent = target.run, target.turn, target.received, target.intent
    status, run_status, task = target.status, target.run_status, target.task
    # T3 can leave the item pending when it cancels a queued run.
    if status in STOPPED or (status == "pending" and intent == "queued_turn" and run_status in STOPPED):
        return None
    if target.sender is None:
        # A promoted message can reach the active turn before T3 records its sender.
        return replace(link, awaiting_recipient=True)
    turns = provider_runs.get((link.child, run), [])
    # A restart can stop before the provider starts. Earlier attempts have their own inputs.
    if (not turn and run_status in STOPPED and status in ("pending", "completed")
            and all(t.opening_message and t.opening_message != link.message for t in turns)):
        return None
    if status != "completed":
        if status == "pending" and any(not t.end for t in turns):
            # Keep the tool identity for ACP. Only a confirmed receipt can link the two spans.
            return link
        raise Pending("T3 has not confirmed delivery yet.")
    # T3 can move the same message between the queue and an active turn more than once.
    opens_attempt = any(t.opening_message == link.message for t in turns)
    delivery = link.transport
    if delivery is None:
        # Compact receipts and attachment receipts omit the delivery type.
        delivery = {"turn_start": "started", "queued_turn": "queued", "steer": "steered",
                    "promoted_queued_to_steer": "steered"}.get(intent)
    # Compact receipts can also omit the run. A moved message can have a different task.
    if (link.attachments and not link.child_run and not link.task and link.child in delegated
            and intent in ("turn_start", "queued_turn")):
        if not task:
            link = replace(link, awaiting_task=True)
        elif opens_attempt:
            link = replace(link, child_run=run)
    if not link.child_run and (intent == "turn_start" or (task and task == link.task)):
        link = replace(link, child_run=run)
    if link.attachments and not link.task and link.child_run == run and task and intent in ("turn_start", "queued_turn"):
        # The receiver knows its task ID. A moved message cannot claim the new run's task.
        link = replace(link, task=task, status=None)
    if delivery in ("queued", "steered") and intent == "promoted_queued_to_steer":
        delivery = "steered"
    elif link.child_run and run != link.child_run:
        if delivery not in ("queued", "steered") or intent not in ("queued_turn", "turn_start") or not opens_attempt:
            raise Unavailable("The T3 message does not match the receiving run.")
        delivery = "queued"
    # T3 can restart a provider attempt when it cannot steer the active turn.
    if delivery == "steered" and opens_attempt:
        delivery = "restarted"
    if delivery not in ("started", "queued", "steered", "restarted"):
        raise Unavailable("T3 did not confirm the delivery type.")
    if delivery == "steered" and not (turn and received):
        raise Unavailable("T3 could not confirm which turn received the message.")
    return replace(link, received_run=run, transport=delivery, target_turn=turn, received_at=received)


def _launch_without_run(db: sqlite3.Connection, link: Link) -> Link | None:
    # T3 uses the first run only if it has no spawn transfer. A canceled transfer can have no target.
    rows = db.execute("""
        SELECT CASE WHEN x.type IS NULL THEN r.run_id ELSE x.target_run_id END,
               json_extract(t.payload_json, '$.forkedFrom.nodeId')
        FROM orchestration_v2_projection_threads t
        LEFT JOIN orchestration_v2_projection_context_transfers x
          ON x.target_thread_id = t.thread_id AND x.type = 'subagent_spawn'
          AND x.source_thread_id = json_extract(t.payload_json, '$.lineage.parentThreadId')
        LEFT JOIN orchestration_v2_projection_runs r ON r.thread_id = t.thread_id AND r.ordinal = 1
        WHERE t.thread_id = ?
    """, (link.child,)).fetchall()
    if len(rows) != 1:
        raise Unavailable("T3 could not identify the child launch.")
    run, original = rows[0]
    if original and original != link.task:
        return None
    # A follow-up task can stop before its first provider turn.
    if not original and db.execute("""
        SELECT 1 FROM orchestration_v2_projection_runs
        WHERE thread_id = ? AND ordinal > 1 AND json_extract(payload_json, '$.delegatedTaskId') = ?
    """, (link.child, link.task)).fetchone():
        return None
    return replace(link, child_run=run)


def tool_receipt(value, depth: int = 0) -> dict:
    # T3 can retain the MCP envelope, its structured result, or Claude text blocks.
    if depth > 4:
        raise Unavailable("The T3 tool receipt has too many nested results.")
    if isinstance(value, str):
        if not value.lstrip().startswith(("{", "[")):
            return {}
        try:
            value = json.loads(value)
        except json.JSONDecodeError:
            # MCP text blocks can contain plain text alongside the receipt.
            return {}
    if isinstance(value, list):
        result = {}
        for block in value:
            if isinstance(block, dict) and block.get("type") == "text":
                item = tool_receipt(block.get("text"), depth + 1)
                if item.get("isError"):
                    return item
                if result and item and result != item:
                    raise Unavailable("The T3 tool returned conflicting receipts.")
                result = result or item
        return result
    if not isinstance(value, dict):
        return {}
    if (value.get("isError") is True or value.get("is_error") is True or value.get("error") is not None
            or value.get("_tag") == "OrchestratorMcpFailure"):
        return {"isError": True}
    for key in ("structuredContent", "content"):
        if value.get(key) is not None:
            return tool_receipt(value[key], depth + 1)
    return value


def _command_name(tool: str, wrapped: str | None) -> str | None:
    name = T3_TOOLS[tool]
    return wrapped if name == "tool_call" else name


def _stopped_task(tool: str, wrapped: str | None, output) -> str | None:
    if _command_name(tool, wrapped) != "delegate_task":
        return None
    try:
        task = tool_receipt(output).get("taskId")
    except (Unavailable, ValueError, RecursionError):
        # A canceled invocation can leave an incomplete result. It cannot prove the launch.
        return None
    return task if isinstance(task, str) else None


def _t3_calls(db: sqlite3.Connection, thread: str, native_sender: str | None = None) -> tuple[list, set]:
    rows = db.execute(f"""
        SELECT rowid, provider_turn_id, CASE WHEN json_extract(payload_json, '$.nativeItemRef.strength') = 'strong'
                   THEN json_extract(payload_json, '$.nativeItemRef.nativeId') END,
               json_extract(payload_json, '$.startedAt'), json_extract(payload_json, '$.completedAt'),
               json_extract(payload_json, '$.toolName'), json_extract(payload_json, '$.input.name'),
               json_extract(payload_json, '$.output'),
               coalesce(json_extract(payload_json, '$.input.environmentId'),
                        json_extract(payload_json, '$.input.arguments.environmentId'))
        FROM orchestration_v2_projection_turn_items
        WHERE thread_id = ? AND type = 'dynamic_tool' AND status = 'completed'
          AND json_extract(payload_json, '$.toolName') IN ({','.join('?' for _ in T3_TOOLS)})
        ORDER BY json_extract(payload_json, '$.startedAt'), json_extract(payload_json, '$.ordinal')
    """, (thread, *T3_TOOLS))
    calls = []
    rejected = set()
    for item, turn, call, start, end, tool, wrapped, output, environment in rows:
        name = _command_name(tool, wrapped)
        if name not in ("delegate_task", *SEND_TOOLS):
            continue
        result = tool_receipt(output)
        if result.get("isError"):
            rejected.add(item)
        elif result:
            native_turn = None
            if native_sender and turn:
                # Some projections use the provider's ID directly. Others store a reference to it.
                row = db.execute("""
                    SELECT CASE WHEN json_extract(payload_json, '$.nativeTurnRef.strength') = 'strong'
                                THEN json_extract(payload_json, '$.nativeTurnRef.nativeId') END
                    FROM orchestration_v2_projection_provider_turns WHERE thread_id=? AND provider_turn_id=?
                """, (thread, turn)).fetchone()
                native_turn = row[0] if row else turn
            calls.append((turn, call, start, end, name, result, environment, native_sender, native_turn))
    return calls, rejected


def _native_calls(db: sqlite3.Connection, turns: list[Turn], tasks: dict[str, Link]):
    # T3 can put a command on a native child thread without a run. The task stays on the app thread.
    by_turn = {t.provider_turn: t for t in turns if t.provider_turn}
    for parent in turns:
        for agent in parent.agents:
            if not agent.thread:
                continue
            sender = agent.session or agent.ref.rsplit(":", 1)[-1]
            commands, _ = _t3_calls(db, agent.thread, sender)
            for _, call, start, end, name, result, environment, sender, native_turn in commands:
                # A send can carry the original launch task even after the sender has changed sessions.
                task = tasks.get(result.get("taskId")) if name == "delegate_task" else None
                if task and not task.provider_turn:
                    raise Pending("T3 has not assigned the native launch to a provider turn yet.")
                owner = by_turn.get(task.provider_turn) if task else None
                if owner and owner.session != parent.session:
                    raise Unavailable("A native command belongs to another provider session.")
                if not owner:
                    # A background send can follow the parent reply. A later resume cannot claim it.
                    at = milliseconds(start) if start else None
                    candidates = (t for t in turns if t.session == parent.session and t.start
                                  and at is not None and milliseconds(t.start) <= at)
                    owner = max(candidates, key=lambda t: milliseconds(t.start), default=parent)
                yield owner.provider_turn, call, start, end, name, result, environment, sender, native_turn


def _links(db: sqlite3.Connection, calls: dict, tasks: dict[str, Link], turns: list[Turn], stopped: list[tuple]) -> Tree:
    # A peer can start a new task under the original parent. Only the actual send owns this link.
    links = []
    outgoing = []
    incoming = []
    local_messages = {}
    provider_runs = {}
    for turn in turns:
        provider_runs.setdefault((turn.thread, turn.run), []).append(turn)
    stopped = [row for row in stopped if row[:2] not in provider_runs]
    canceled = {(thread, run): message for thread, run, message in stopped}
    received = {(turn.thread, turn.opening_message) for turn in turns if turn.opening_message} if stopped else set()
    for thread in calls:
        messages = _messages(db, thread)
        if canceled:
            # A promoted message joins an active turn without changing its opening message.
            messages = list(messages)
            received.update((thread, item.message) for item in messages if (thread, item.run) in provider_runs)
        for item in messages:
            if (thread, item.run) in canceled and (
                canceled[thread, item.run] == item.message or (thread, item.message) in received
            ):
                continue
            if item.sender_environment or item.sender not in calls:
                incoming.append(item)
            if not item.sender_environment and (item.sender is None or item.sender in calls):
                local_messages.setdefault((item.thread, item.message, item.sender), []).append(item)
    seen = set()
    matched_tasks = set()
    delegated = {task.child for task in tasks.values()}
    sources = {(t.thread, t.provider_turn) for t in turns if t.provider_turn}
    for thread in sorted(calls):
        # Prefer a bound receipt if a duplicate of the same message still lacks its turn.
        calls[thread].sort(key=lambda row: ((thread, row[0]) not in sources, row[2] or ""))
        for turn, call, start, end, name, result, environment, native_sender, native_turn in calls[thread]:
            task = result.get("taskId")
            # A host span represents the tool call. Its task can last much longer.
            tool_times = {"start": start, "end": end} if start and end else {}
            if name == "delegate_task":
                child, run = result.get("childThreadId"), result.get("childRunId")
                link = tasks.get(task)
                if not link or (child is not None and child != link.child):
                    raise Unavailable("The T3 launch does not match the child task.")
                remote = result.get("remoteChild")
                if link.environment and remote is None and child is None and run is None:
                    # A compact receipt can keep just the task ID and status. The remote reader verifies the launch.
                    launch = link
                elif remote or link.environment:
                    if (not link.environment or not isinstance(remote, dict) or child or run
                            or remote.get("environmentId") != link.environment or remote.get("threadId") != link.child
                            or (remote.get("runId") and link.child_run and remote["runId"] != link.child_run)):
                        raise Unavailable("The T3 launch does not match the remote child.")
                    launch = replace(link, child_run=link.child_run or remote.get("runId"))
                else:
                    launch = replace(link, child_run=run) if run else _launch_without_run(db, link)
                if not launch:
                    raise Unavailable("The T3 launch refers to a follow-up task.")
                identity = (thread, task, launch.child, launch.child_run)
                if identity in seen:
                    continue
                if (thread, turn) not in sources:
                    raise Pending("T3 has not assigned the launch to a provider turn yet.")
                if turn != link.provider_turn:
                    raise Unavailable("The T3 launch does not match the provider turn.")
                seen.add(identity)
                matched_tasks.add(task)
                links.append(replace(launch, call_id=call, native_sender=native_sender, native_turn=native_turn, **tool_times))
                continue
            child, run, message = result.get("threadId"), result.get("runId"), result.get("messageId")
            if not child:
                continue
            if not message:
                if child in calls:
                    raise Unavailable("The T3 send has no message ID.")
                # An out-of-tree send matters only if a verified remote launch selects its recipient.
                outgoing.append(Link(turn, task or "", child, "completed", None, start, end, environment=environment))
                continue
            # A retry can return a different run after T3 moves the same message.
            identity = (thread, child, message)
            if identity in seen:
                continue
            seen.add(identity)
            # The recipient can identify a canceled send before T3 binds the sender's provider turn.
            source = turn if (thread, turn) in sources else None
            sent = Link(source, task or "", child, "completed", None, start, end, child_run=run, call_id=call,
                        sender_thread=thread,
                        native_sender=native_sender, native_turn=native_turn,
                        message=message, transport=result.get("delivery"), attachments=name == "t3_thread_send_attachments")
            if child not in calls:
                # The matching delivery can be in another part of this swarm. A send cannot select a new thread.
                owner = tasks.get(task)
                if owner:
                    if (not owner.environment or owner.child != child
                            or (environment and owner.environment != environment)
                            or (run and owner.child_run and run != owner.child_run)):
                        raise Unavailable("The T3 message does not match the remote task.")
                    matched_tasks.add(task)
                    environment = owner.environment
                    sent = replace(sent, child_run=owner.child_run or run, status=owner.status, delivery=owner.delivery,
                                   start=start or owner.start, end=end or owner.end)
                outgoing.append(replace(sent, environment=environment))
                continue
            targets = local_messages.get((child, message, thread)) or local_messages.get((child, message, None), [])
            confirmed = delivery(sent, targets, provider_runs, stopped, delegated)
            if (confirmed and confirmed.attachments and not task and confirmed.child_run
                    and (confirmed.transport not in ("steered", "restarted") or confirmed.child_run != confirmed.received_run)):
                # T3 omits the task from attachment receipts. Only the original run can supply it.
                source = db.execute("""
                    SELECT json_extract(payload_json, '$.delegatedTaskId')
                    FROM orchestration_v2_projection_runs WHERE thread_id = ? AND run_id = ?
                """, (child, confirmed.child_run)).fetchone()
                # A recipient can record its task before the sender projects the task status.
                task = source[0] if source and source[0] in tasks else None
            if task:
                owner = tasks.get(task)
                if not owner or owner.child != child:
                    raise Unavailable("The T3 message does not match the child task.")
                matched_tasks.add(task)
                if confirmed:
                    confirmed = replace(confirmed, task=task, status=owner.status, delivery=owner.delivery,
                                        start=start or owner.start, end=end or owner.end)
            if confirmed:
                links.append(confirmed)
            elif sent.call_id and sent.provider_turn:
                # Canceling an unread message does not remove the tool call from the sender's history.
                links.append(replace(sent, child_run=None))
    # T3 can record a follow-up task under the original parent without a matching tool.
    launched = {link.child for link in links if not link.message}
    attachment_tasks = []
    for link in sorted(tasks.values(), key=lambda item: item.start or ""):
        if link.task in matched_tasks:
            continue
        # An attachment send can omit both the task and run IDs. Only the receiver can confirm its run.
        if link.environment and any(
                send.attachments and not send.task and send.provider_turn == link.provider_turn
                and send.child == link.child and (not link.child_run or send.child_run in (None, link.child_run)) for send in outgoing):
            attachment_tasks.append(link)
            continue
        if link.child in launched:
            continue
        # A stop during delegate_task can leave only the task. The remote reader verifies its first run.
        launch = link if link.environment else _launch_without_run(db, link)
        if launch:
            links.append(replace(launch, inferred_launch=True))
            launched.add(launch.child)
    # A later queued turn can complete a task after the launch run stopped before provider start.
    for link in links:
        if link.environment or link.message or (link.child, link.child_run) in provider_runs:
            continue
        if link.status not in STOPPED and not stopped_before_start(stopped, link):
            raise Unavailable("T3 could not verify the child launch run.")
    return Tree(turns, links, outgoing, incoming, stopped, attachment_tasks=attachment_tasks)


def _message_id(kind: str, item: str | None, message: str | None) -> str | None:
    # A task notification can open a run. Its turn item encodes the message ID.
    if kind == "notification" and item and item.startswith("turn-item:message:"):
        return unquote(item.removeprefix("turn-item:message:"))
    return message


def _restart_inputs(db: sqlite3.Connection, thread: str) -> dict:
    # A restart overwrites the run's opening message. Each attempt keeps its original root node.
    rows = db.execute("""
        SELECT a.run_id, a.attempt_ordinal, i.type, json_extract(i.payload_json, '$.id'), json_extract(i.payload_json, '$.messageId'),
               coalesce(json_extract(i.payload_json, '$.linkedSender.threadId'),
                        json_extract(i.payload_json, '$.senderThreadId')), json_extract(i.payload_json, '$.text'),
               json_extract(i.payload_json, '$.createdBy'),
               coalesce(json_extract(i.payload_json, '$.scheduledTaskId'), json_extract(i.payload_json, '$.creationSource'))
        FROM orchestration_v2_projection_run_attempts a
        JOIN orchestration_v2_projection_runs r ON r.thread_id = a.thread_id AND r.run_id = a.run_id
        LEFT JOIN orchestration_v2_projection_turn_items i ON i.thread_id = a.thread_id AND i.run_id = a.run_id
          AND i.node_id = json_extract(a.payload_json, '$.rootNodeId')
          AND i.type IN ('user_message', 'notification') AND i.status = 'completed'
          AND (i.provider_turn_id IS NULL OR json_extract(i.payload_json, '$.inputIntent') IN ('turn_start', 'queued_turn')
               OR json_extract(i.payload_json, '$.messageId') = json_extract(r.payload_json, '$.userMessageId'))
        WHERE a.thread_id = ? AND (a.attempt_ordinal = 1 OR json_extract(a.payload_json, '$.reason') = 'steering_restart')
          AND a.run_id IN (
              SELECT run_id FROM orchestration_v2_projection_run_attempts
              WHERE thread_id = ? AND json_extract(payload_json, '$.reason') = 'steering_restart'
          )
    """, (thread, thread))
    starts = {}
    for run, attempt, kind, item, raw_message, sender, prompt, creator, source in rows:
        message = _message_id(kind, item, raw_message)
        attempts = starts.setdefault(run, {})
        if attempt in attempts or not message:
            raise Unavailable("T3 could not identify the input for a restarted attempt.")
        # A scheduled prompt or an external client can have an author without a sender thread.
        # A matching send receipt still requires sender confirmation in delivery().
        unknown_author = creator is None or (creator == "agent" and not source)
        # The attempt records the restart even when the message has become a turn start.
        unconfirmed = attempt > 1 and kind == "user_message" and unknown_author and not sender
        attempts[attempt] = (message, sender, prompt, unconfirmed)
    return starts


def _turn_inputs(db: sqlite3.Connection, turn: Turn, openings: set[str]) -> tuple[str | None, tuple[str, ...]]:
    rows = db.execute("""
        SELECT type, json_extract(payload_json, '$.inputIntent'), json_extract(payload_json, '$.messageId'),
               json_extract(payload_json, '$.id'), CASE type
            WHEN 'notification' THEN coalesce(json_extract(payload_json, '$.source.taskIds[0]'),
                                               json_extract(payload_json, '$.summary'))
            WHEN 'user_message' THEN json_extract(payload_json, '$.text') END
        FROM orchestration_v2_projection_turn_items
        WHERE thread_id = ? AND run_id = ? AND status = 'completed' AND type IN ('user_message', 'notification')
          AND (provider_turn_id IS NULL OR provider_turn_id = ?
               OR json_extract(payload_json, '$.inputIntent') IN ('turn_start', 'queued_turn'))
        ORDER BY json_extract(payload_json, '$.ordinal')
    """, (turn.thread, turn.run, turn.provider_turn))
    prompt = None
    inline = []
    for kind, intent, raw_message, item, text in rows:
        message = _message_id(kind, item, raw_message)
        if message in openings and message != turn.opening_message:
            continue
        if intent in ("turn_start", "queued_turn") or (message and message == turn.opening_message):
            prompt = text
        elif kind == "notification" or intent in ("steer", "promoted_queued_to_steer"):
            inline.append(text)
    return prompt, tuple(inline)


def _turns(db: sqlite3.Connection, thread: str, agents: dict, rejected: set, stopped: list[tuple],
           live: bool) -> list[Turn]:
    # A resume can move the task before T3 binds its new provider turn. It still owns earlier calls.
    if None in agents:
        raise Pending("A native task has no provider turn yet.")
    # Keep incomplete joins visible. A missing binding must never produce a partial session.
    rows = db.execute("""
        SELECT r.thread_id, r.run_id, a.attempt_ordinal, v.provider_turn_id, p.driver,
               json_extract(a.payload_json, '$.nativeThreadId'),
               CASE WHEN p.driver != 'codex' OR json_extract(v.payload_json, '$.nativeTurnRef.strength') = 'strong'
                    THEN json_extract(v.payload_json, '$.nativeTurnRef.nativeId') END,
               v.started_at, v.completed_at, v.status, json_extract(r.payload_json, '$.userMessageId'),
               json_extract(r.payload_json, '$.delegatedTaskId'),
               coalesce(json_extract(opening.payload_json, '$.linkedSender.threadId'),
                        json_extract(opening.payload_json, '$.senderThreadId')),
               r.completed_at, r.status, a.status, json_extract(v.payload_json, '$.turnTokenUsage'),
               json_extract(opening.payload_json, '$.text'), v.provider_thread_id, v.ordinal,
               json_extract(p.payload_json, '$.nativeThreadRef.nativeId')
        FROM orchestration_v2_projection_runs r
        LEFT JOIN orchestration_v2_projection_turn_items opening
          ON opening.thread_id = r.thread_id AND opening.run_id = r.run_id
          AND opening.type = 'user_message' AND opening.status = 'completed'
          AND json_extract(opening.payload_json, '$.messageId') = json_extract(r.payload_json, '$.userMessageId')
        LEFT JOIN orchestration_v2_projection_run_attempts a ON a.run_id = r.run_id AND a.thread_id = r.thread_id
        LEFT JOIN orchestration_v2_projection_provider_turns v
          ON v.run_attempt_id = a.attempt_id AND v.thread_id = a.thread_id
        LEFT JOIN orchestration_v2_projection_provider_threads p
          ON p.provider_thread_id = v.provider_thread_id AND p.thread_id = v.thread_id
          AND p.owner_node_id IS NULL
          AND json_extract(p.payload_json, '$.nativeThreadRef.strength') = 'strong'
          AND json_extract(p.payload_json, '$.nativeThreadRef.driver') = p.driver
          AND (json_extract(a.payload_json, '$.nativeThreadId') = json_extract(p.payload_json, '$.nativeThreadRef.nativeId')
               OR (p.driver = 'antigravity' AND json_extract(a.payload_json, '$.providerThreadId') = v.provider_thread_id
                   AND json_extract(v.payload_json, '$.nativeTurnRef.nativeId') =
                       json_extract(a.payload_json, '$.nativeThreadId') || ':turn:' || v.ordinal))
          AND json_extract(v.payload_json, '$.nativeTurnRef.driver') = p.driver
        WHERE r.thread_id = ?
        ORDER BY r.ordinal, a.attempt_ordinal, v.ordinal
    """, (thread,))
    tools = {}
    for item, turn_id, call, start, end, status, tool, wrapped, stopped_output in db.execute(f"""
        SELECT rowid, provider_turn_id, CASE WHEN json_extract(payload_json, '$.nativeItemRef.strength') = 'strong'
                   THEN json_extract(payload_json, '$.nativeItemRef.nativeId') END,
               json_extract(payload_json, '$.startedAt'), json_extract(payload_json, '$.completedAt'), status,
               json_extract(payload_json, '$.toolName'), json_extract(payload_json, '$.input.name'),
               CASE WHEN type = 'dynamic_tool' AND status IN ('cancelled', 'interrupted')
                    AND json_extract(payload_json, '$.toolName') IN ({','.join('?' for _ in T3_TOOLS)})
                   THEN json_extract(payload_json, '$.output') END
        FROM orchestration_v2_projection_turn_items
        WHERE thread_id = ? AND type IN ('dynamic_tool', 'command_execution', 'file_change')
    """, (*T3_TOOLS, thread)):
        # The MCP transport can succeed when the application rejects the request.
        if item in rejected:
            status = "failed"
        task = _stopped_task(tool, wrapped, stopped_output) if stopped_output else None
        tools.setdefault(turn_id, []).append(Tool(call, start, end, status, task))
    compactions = {row[0] for row in db.execute("""
        SELECT provider_turn_id FROM orchestration_v2_projection_turn_items
        WHERE thread_id = ? AND type = 'compaction' AND status = 'completed'
    """, (thread,))}
    turns = []
    input_offsets = {}
    acp_threads = set()
    restarts = _restart_inputs(db, thread)
    waiting = set()
    for *fields, completed, run_status, attempt_status, reported, opening, provider, ordinal, current in rows:
        if not completed and not live:
            raise Pending("A T3 run is still active.")
        turn = Turn(*fields)
        if not turn.provider_turn and (run_status in STOPPED or attempt_status in STOPPED):
            # A queue entry or a retry can end before the provider starts.
            if run_status in STOPPED:
                stopped.append((thread, turn.run, turn.opening_message))
            continue
        # A restart replaces the run's opening message even before the new attempt finishes.
        attempts = restarts.get(turn.run, {})
        if attempts:
            index = max((i for i in attempts if i <= turn.attempt), default=None)
            if index is None:
                raise Unavailable("T3 could not verify the original message before a restart.")
            message, sender, opening, unconfirmed = attempts[index]
            turn = replace(turn, opening_message=message, sender_thread=sender, awaiting_sender=unconfirmed)
        children = tuple(agents.pop(turn.provider_turn, ()))
        # All tools count toward progress. Only a strong ID can identify an individual native call.
        commands = tools.get(turn.provider_turn, ()) if turn.provider_turn else ()
        latest = max((t.end or t.start for t in commands if t.end or t.start), default=None)
        turn = replace(turn, agents=children, native_tasks=len(children), tool_count=len(commands),
                       failed_tools=sum(t.status == "failed" for t in commands), last_tool_at=latest)
        if not completed or any(not child.end for child in children) or turn.session in waiting:
            # Keep the verified owner for links and opt-outs. Never read an open turn or skip over it.
            if turn.provider_turn and not (turn.session == current and turn.driver in ("codex", "claudeAgent", "antigravity")
                                           and re.fullmatch(r"[A-Za-z0-9_-]{1,128}", turn.session or "")):
                raise Pending("An active T3 turn has no verified provider session yet.")
            waiting.add(turn.session)
            turns.append(replace(turn, end=None, status=run_status))
            continue
        if not (turn.driver and current and turn.session and turn.native_turn and turn.start and turn.end):
            raise Unavailable("A T3 run has no complete native binding.")
        openings = {row[0] for row in attempts.values()}
        if turn.driver == "antigravity":
            # ACP records every delivery as USER_INPUT. T3 increments the ordinal only for new turns.
            prompt, inline = _turn_inputs(db, turn, openings)
            # A new ACP session starts a fresh log. The T3 ordinal continues across sessions.
            if turn.session not in input_offsets and provider in acp_threads:
                if not prompt:
                    raise Unavailable("Antigravity has no opening prompt for the new session.")
                input_offsets[turn.session] = 1 - ordinal
            acp_threads.add(provider)
            offset = input_offsets.get(turn.session, 0)
            turn = replace(turn, opening_prompt=prompt, acp_input_offset=offset, inline_inputs=inline,
                           previous_session=turn.session != current)
            input_offsets[turn.session] = offset + len(inline)
        elif turn.driver == "claudeAgent" or turn.provider_turn in compactions:
            inline = _turn_inputs(db, turn, openings)[1] if turn.status in STOPPED else ()
            turn = replace(turn, opening_prompt=opening, inline_inputs=inline, compacted=turn.provider_turn in compactions)
        usage = json.loads(reported) if reported else {}
        tokens = None
        if usage.get("usageScope") == "main_agent" and usage.get("usageStatus") == "complete":
            tokens = (usage["inputTokens"], usage["outputTokens"])
        turns.append(replace(turn, tools=tuple(t for t in commands if t.call_id), tokens=tokens))
    if agents:
        raise Unavailable("A native task has no matching provider turn.")
    return turns


@dataclass(frozen=True)
class Origin:
    environment: str
    thread: str
    run: str | None


def _remote_launch(db, root: str, source: Origin, turns: list[Turn]) -> tuple[str, str]:
    # T3 can omit the run ID from a remote task. Only the original run can confirm this launch.
    first = db.execute("""
        SELECT run_id, status, json_extract(payload_json, '$.userMessageId')
        FROM orchestration_v2_projection_runs WHERE thread_id = ? AND ordinal = 1
    """, (root,)).fetchall()
    if len(first) != 1 or (source.run and first[0][0] != source.run):
        raise Unavailable("The remote T3 launch run does not match the parent task.")
    run, status, message = first[0]
    if turns and turns[0].run == run:
        message = turns[0].opening_message
    opening = [m for m in _messages(db, root) if m.message == message and m.run == run]
    if not opening and status in STOPPED and not any(turn.run == run for turn in turns):
        # T3 can stop before it creates a message. The thread and launch run still identify the parent.
        return run, status
    if len(opening) != 1 or (opening[0].sender_environment, opening[0].sender) != (source.environment, source.thread):
        raise Unavailable("T3 could not verify the remote launch sender.")
    return run, status


def _workspace(db, project: str, thread: str, parent: str | None, seen: set[str],
               origin: Origin | None = None) -> Path | None:
    if thread in seen:
        raise Unavailable("T3 reported a cycle or more than one launch for a child thread.")
    seen.add(thread)
    row = db.execute("""
        SELECT json_extract(payload_json, '$.lineage.parentThreadId'),
               json_extract(payload_json, '$.lineage.relationshipToParent'),
               json_extract(payload_json, '$.worktreePath'), json_extract(payload_json, '$.delegatedFrom')
        FROM orchestration_v2_projection_threads
        WHERE thread_id = ? AND project_id = ? AND deleted_at IS NULL
    """, (thread, project)).fetchone()
    if not row or (parent and row[:2] != (parent, "subagent")):
        raise Unavailable("The selected thread or a child is outside the verified T3 workspace.")
    if parent is None and row[1] == "subagent":
        raise InvalidRoot("A subagent cannot start a trace. Select its top-level T3 thread if available.")
    if origin:
        caller = json.loads(row[3]) if row[3] else {}
        if (row[0] or caller.get("threadId") != origin.thread or caller.get("environmentId") != origin.environment):
            raise Unavailable("The remote T3 thread does not belong to this parent.")
    elif row[3]:
        raise InvalidRoot("A remote T3 child belongs to its parent. Start the watcher on the parent machine.")
    if not row[2]:
        return None
    worktree = Path(row[2])
    if not worktree.is_absolute():
        raise Unavailable("The T3 worktree has no absolute path.")
    return worktree.resolve()


def _native_descendants(db, project, parent, child, owner, seen, live):
    # Native child threads can have their own task projections but no independent T3 runs.
    if not child:
        return
    _workspace(db, project, child, parent, seen)
    for *fields, remote, origin, ref, strength, caller, session, turn_ids in _tasks(db, child):
        launch = Link(*fields)
        if not launch.end and not live:
            raise Pending("A T3 task is still active.")
        if remote or origin != "provider_native" or strength != "strong" or not ref:
            raise Unavailable("A nested task has no verified native identity.")
        yield NativeAgent(ref, caller or owner, launch.start, launch.end, launch.status, session,
                          tuple(json.loads(turn_ids)) if turn_ids else (), launch.child)
        yield from _native_descendants(db, project, child, launch.child, ref, seen, live)


def tree(db: sqlite3.Connection, project: str, root: str, source: Origin | None = None, *, live: bool = False) -> Tree:
    """Walk only verified child edges within one T3 workspace."""
    turns = []
    tasks = {}
    calls = {}
    stopped = []
    launch_run = None
    pending = [(root, None)]
    seen = set()
    while pending:
        thread, parent = pending.pop()
        worktree = _workspace(db, project, thread, parent, seen, source if thread == root else None)
        agents = {}
        children = set()
        for *fields, remote, origin, ref, strength, owner, session, turn_ids in _tasks(db, thread):
            launch = Link(*fields)
            if not launch.end and not live:
                raise Pending("A T3 task is still active.")
            if remote is not None:
                target = json.loads(remote)
                if origin != "app_owned" or launch.child is not None or not all(
                    isinstance(target.get(key), str) and target[key] for key in ("environmentId", "threadId")
                ):
                    raise Unavailable("An invalid T3 task refers to a remote child.")
                launch = replace(launch, child=target["threadId"], child_run=target.get("runId"),
                                 environment=target["environmentId"])
            if origin == "app_owned" and launch.child:
                if launch.task in tasks:
                    raise Unavailable("The T3 task has two owners.")
                tasks[launch.task] = launch
                if not remote:
                    children.add(launch.child)
            elif origin == "provider_native" and strength == "strong" and ref:
                agent = NativeAgent(ref, owner, launch.start, launch.end, launch.status, session,
                                    tuple(json.loads(turn_ids)) if turn_ids else (), launch.child)
                group = agents.setdefault(launch.provider_turn, [])
                group.append(agent)
                group.extend(_native_descendants(db, project, thread, launch.child, ref, seen, live))
            else:
                raise Unavailable("A T3 task has no verified child identity.")
        pending.extend((child, thread) for child in sorted(children))
        calls[thread], rejected = _t3_calls(db, thread)
        current = _turns(db, thread, agents, rejected, stopped, live)
        calls[thread].extend(_native_calls(db, current, tasks))
        if source and thread == root:
            launch_run, status = _remote_launch(db, root, source, current)
            if not current and status in STOPPED:
                continue
        if not current:
            launches = [task for task in tasks.values() if task.child == thread]
            if launches and all(task.status in STOPPED for task in launches):
                continue
            raise Pending("A T3 thread has no runs yet.")
        if worktree:
            current = [replace(t, worktree=worktree) for t in current]
        turns.extend(current)
    result = _links(db, calls, tasks, turns, stopped)
    result.launch_run = launch_run
    result.active_tasks = sum(not task.end for task in tasks.values())
    result.active_tasks += sum(not agent.end for turn in turns for agent in turn.agents)
    return result
