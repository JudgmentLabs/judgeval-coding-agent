"""Read identities and launches from the local T3 Code projections."""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path


class Unavailable(Exception):
    """T3 or the native transcript cannot verify this tree."""


class Pending(Unavailable):
    """The session has a run or a task in progress."""


@dataclass(frozen=True)
class NativeAgent:
    ref: str
    parent: str | None
    start: str
    end: str
    status: str


@dataclass(frozen=True)
class Tool:
    call_id: str
    start: str
    end: str
    status: str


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
    end: str
    status: str
    agents: tuple[NativeAgent, ...] = ()
    worktree: Path | None = None
    tools: tuple[Tool, ...] = ()
    tokens: tuple[int, int] | None = None
    prior_inline_inputs: int = 0
    inline_inputs: tuple[str, ...] = ()


@dataclass(frozen=True)
class Link:
    provider_turn: str
    task: str
    child: str
    status: str
    delivery: str | None
    start: str
    end: str
    child_run: str | None = None
    call_id: str | None = None
    message: str | None = None
    transport: str | None = None
    target_turn: str | None = None
    received_at: str | None = None


def milliseconds(timestamp: str) -> int:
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
        ORDER BY created_at
    """, (project, since))]


def _tasks(db: sqlite3.Connection, thread: str) -> sqlite3.Cursor:
    return db.execute("""
        SELECT item.provider_turn_id, s.subagent_id, s.child_thread_id,
               s.status, s.completion_delivery_state, s.started_at, s.completed_at,
               s.origin, json_extract(s.payload_json, '$.nativeTaskRef.nativeId'),
               json_extract(s.payload_json, '$.nativeTaskRef.strength'),
               json_extract(parent.payload_json, '$.nativeTaskRef.nativeId')
        FROM orchestration_v2_projection_subagents s
        LEFT JOIN orchestration_v2_projection_subagents parent
          ON parent.thread_id = s.thread_id AND parent.subagent_id = s.parent_node_id
        LEFT JOIN orchestration_v2_projection_turn_items item
          ON item.thread_id = s.thread_id AND item.run_id = s.run_id AND item.type = 'subagent'
          AND item.node_id = s.subagent_id
        WHERE s.thread_id = ?
    """, (thread,))


def _links(db: sqlite3.Connection, threads: set[str], tasks: dict[str, Link]) -> list[Link]:
    # A peer can start a new task under the original parent. Only the actual send owns this link.
    links = []
    for thread in threads:
        calls = db.execute("""
            SELECT provider_turn_id, CASE WHEN json_extract(payload_json, '$.nativeItemRef.strength') = 'strong'
                       THEN json_extract(payload_json, '$.nativeItemRef.nativeId') END,
                   json_extract(payload_json, '$.startedAt'), json_extract(payload_json, '$.completedAt'),
                   coalesce(json_extract(payload_json, '$.output.structuredContent'),
                            json_extract(payload_json, '$.output'))
            FROM orchestration_v2_projection_turn_items
            WHERE thread_id = ? AND type = 'dynamic_tool' AND status = 'completed'
              AND json_extract(payload_json, '$.toolName') IN
              ('t3-code-direct.delegate_task', 't3-code.delegate_task', 'mcp__t3-code__delegate_task',
               't3-code.t3_thread_send', 'mcp__t3-code__t3_thread_send')
        """, (thread,))
        for turn, call, start, end, output in calls:
            if not isinstance(output, str) or not output.startswith("{"):
                continue
            result = json.loads(output)
            task = result.get("taskId")
            message = result.get("messageId")
            if not message:
                link = tasks.pop(task, None)
                if not link or result.get("childThreadId") != link.child or turn != link.provider_turn:
                    raise Unavailable("The T3 launch does not match the child task.")
                links.append(replace(link, call_id=call, child_run=result.get("childRunId")))
                continue
            child, run = result.get("threadId"), result.get("runId")
            if child not in threads:
                continue
            target = db.execute("""
                SELECT provider_turn_id, json_extract(payload_json, '$.startedAt')
                FROM orchestration_v2_projection_turn_items
                WHERE thread_id = ? AND run_id = ? AND type = 'user_message'
                  AND json_extract(payload_json, '$.messageId') = ?
                  AND json_extract(payload_json, '$.senderThreadId') = ?
            """, (child, run, message, thread)).fetchall()
            if len(target) != 1:
                raise Unavailable("T3 could not confirm the message recipient.")
            link = tasks.pop(task, None)
            if not task:
                link = Link(turn, "", child, "completed", None, start, end)
            if not link or link.child != child:
                raise Unavailable("The T3 message does not match the child task.")
            target_turn, received_at = target[0]
            if result.get("delivery") == "steered" and not (target_turn and received_at):
                raise Unavailable("T3 could not confirm which turn received the message.")
            links.append(replace(link, provider_turn=turn, call_id=call, child_run=run, message=message,
                                 transport=result.get("delivery"), target_turn=target_turn, received_at=received_at))
    # A provider can expose a host task without the corresponding tool call ID.
    return links + list(tasks.values())


def _antigravity_inputs(db: sqlite3.Connection, turn: Turn) -> tuple[str, ...]:
    # ACP records these deliveries as USER_INPUT. T3 increments the ordinal only for new turns.
    rows = db.execute("""
        SELECT CASE type
            WHEN 'notification' THEN json_extract(payload_json, '$.source.taskIds[0]')
            WHEN 'user_message' THEN json_extract(payload_json, '$.text') END
        FROM orchestration_v2_projection_turn_items
        WHERE thread_id = ? AND provider_turn_id = ? AND (
            (type = 'notification' AND json_extract(payload_json, '$.source.kind') = 'delegated_task')
            OR (type = 'user_message' AND json_extract(payload_json, '$.inputIntent') = 'steer'))
        ORDER BY json_extract(payload_json, '$.ordinal')
    """, (turn.thread, turn.provider_turn))
    return tuple(row[0] for row in rows)


def _turns(db: sqlite3.Connection, thread: str, agents: dict) -> list[Turn]:
    # Keep incomplete joins visible. A missing binding must never produce a partial session.
    rows = db.execute("""
        SELECT r.thread_id, r.run_id, a.attempt_ordinal, v.provider_turn_id, p.driver,
               json_extract(p.payload_json, '$.nativeThreadRef.nativeId'),
               json_extract(v.payload_json, '$.nativeTurnRef.nativeId'),
               v.started_at, v.completed_at, v.status, r.completed_at, json_extract(v.payload_json, '$.turnTokenUsage')
        FROM orchestration_v2_projection_runs r
        LEFT JOIN orchestration_v2_projection_run_attempts a ON a.run_id = r.run_id AND a.thread_id = r.thread_id
        LEFT JOIN orchestration_v2_projection_provider_turns v
          ON v.run_attempt_id = a.attempt_id AND v.thread_id = a.thread_id
        LEFT JOIN orchestration_v2_projection_provider_threads p
          ON p.provider_thread_id = v.provider_thread_id AND p.thread_id = v.thread_id
          AND p.owner_node_id IS NULL
          AND json_extract(p.payload_json, '$.nativeThreadRef.strength') = 'strong'
          AND json_extract(p.payload_json, '$.nativeThreadRef.driver') = p.driver
          AND (p.driver != 'codex' OR json_extract(v.payload_json, '$.nativeTurnRef.strength') = 'strong')
          AND json_extract(a.payload_json, '$.nativeThreadId') = json_extract(p.payload_json, '$.nativeThreadRef.nativeId')
          AND json_extract(v.payload_json, '$.nativeTurnRef.driver') = p.driver
        WHERE r.thread_id = ?
        ORDER BY r.ordinal, a.attempt_ordinal, v.ordinal
    """, (thread,))
    tools = {}
    for turn_id, *fields in db.execute("""
        SELECT provider_turn_id, json_extract(payload_json, '$.nativeItemRef.nativeId'),
               json_extract(payload_json, '$.startedAt'), json_extract(payload_json, '$.completedAt'), status
        FROM orchestration_v2_projection_turn_items
        WHERE thread_id = ? AND type = 'dynamic_tool'
          AND json_extract(payload_json, '$.nativeItemRef.strength') = 'strong'
    """, (thread,)):
        tools.setdefault(turn_id, []).append(Tool(*fields))
    turns = []
    prior_inputs = {}
    for *fields, completed, reported in rows:
        if not completed:
            raise Pending("A T3 run is still active.")
        turn = Turn(*fields)
        if not (turn.driver and turn.session and turn.native_turn and turn.start and turn.end):
            raise Unavailable("A T3 run has no complete native binding.")
        if turn.driver == "antigravity":
            inline = _antigravity_inputs(db, turn)
            prior = prior_inputs.get(turn.session, 0)
            turn = replace(turn, prior_inline_inputs=prior, inline_inputs=inline)
            prior_inputs[turn.session] = prior + len(inline)
        usage = json.loads(reported) if reported else {}
        tokens = None
        if usage.get("usageScope") == "main_agent" and usage.get("usageStatus") == "complete":
            tokens = (usage["inputTokens"], usage["outputTokens"])
        turns.append(replace(turn, agents=tuple(agents.pop(turn.provider_turn, ())),
                             tools=tuple(tools.get(turn.provider_turn, ())), tokens=tokens))
    if agents:
        raise Unavailable("A native task has no matching provider turn.")
    return turns


def tree(db: sqlite3.Connection, project: str, root: str) -> tuple[list[Turn], list[Link]]:
    """Walk only verified child edges within one T3 workspace."""
    turns = []
    tasks = {}
    pending = [(root, None)]
    seen = set()
    while pending:
        thread, parent = pending.pop()
        if thread in seen:
            raise Unavailable("T3 reported a cycle or more than one launch for a child thread.")
        seen.add(thread)
        row = db.execute("""
            SELECT json_extract(payload_json, '$.lineage.parentThreadId'),
                   json_extract(payload_json, '$.lineage.relationshipToParent'),
                   json_extract(payload_json, '$.worktreePath')
            FROM orchestration_v2_projection_threads
            WHERE thread_id = ? AND project_id = ? AND deleted_at IS NULL
        """, (thread, project)).fetchone()
        if not row or (parent and row[:2] != (parent, "subagent")):
            raise Unavailable("The selected thread or a child is outside the verified T3 workspace.")
        agents = {}
        children = set()
        for *fields, origin, ref, strength, owner in _tasks(db, thread):
            launch = Link(*fields)
            if not launch.end:
                raise Pending("A T3 task is still active.")
            if origin == "app_owned" and launch.child:
                if launch.task in tasks:
                    raise Unavailable("The T3 task has two owners.")
                tasks[launch.task] = launch
                children.add(launch.child)
            elif origin == "provider_native" and strength == "strong" and ref:
                agent = NativeAgent(ref, owner, launch.start, launch.end, launch.status)
                agents.setdefault(launch.provider_turn, []).append(agent)
            else:
                raise Unavailable("A T3 task has no verified child identity.")
        pending.extend((child, thread) for child in sorted(children))
        current = _turns(db, thread, agents)
        if not current:
            raise Pending("A T3 thread has no runs yet.")
        if row[2]:
            worktree = Path(row[2])
            if not worktree.is_absolute():
                raise Unavailable("The T3 worktree has no absolute path.")
            current = [replace(t, worktree=worktree.resolve()) for t in current]
        turns.extend(current)
    return turns, _links(db, seen, tasks)
