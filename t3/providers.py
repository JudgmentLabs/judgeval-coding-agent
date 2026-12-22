"""Bind a T3 turn to its native log before the shared readers reconstruct model requests."""

from __future__ import annotations

import os
import re
from pathlib import Path

from judgment_core import claude_transcript as claude
from judgment_core import codex_transcript as codex
from judgment_core.rows import records
from t3 import antigravity
from t3.store import Link, Turn, Unavailable, milliseconds


def _one_path(base: Path, *patterns: str) -> Path:
    files = {p.resolve() for pattern in patterns for p in base.glob(pattern) if p.is_file() and not p.is_symlink()}
    if len(files) != 1 or base.is_symlink() or not next(iter(files)).is_relative_to(base.resolve()):
        raise Unavailable("The native transcript is missing or ambiguous.")
    return files.pop()


def _codex_file(session: str, cwd: Path) -> Path:
    base = Path(os.environ.get("CODEX_HOME") or Path.home() / ".codex")
    name = f"rollout-*-{session}.jsonl"
    path = _one_path(base, f"sessions/*/*/*/{name}", f"archived_sessions/{name}")
    meta = codex.rollout_metadata(path)
    if meta.get("id") != session or meta.get("cwd") != str(cwd):
        raise Unavailable("The Codex rollout does not match its session.")
    return path


def _codex_attempts(path: Path, seed: dict):
    # A steer can interrupt a request before any assistant text reaches the rollout.
    # The native reader reconciles these attempts with rendered responses by response ID.
    seen = set()
    start = seed["ts"]
    rows = records(path, since_ms=start)
    for row in codex._turn_rows(rows, seed["turn_id"], ""):
        if row.get("type") != "token_usage_record":
            continue
        payload = row["payload"]
        response = payload.get("response_id")
        if (not response or response in seen or payload.get("thread_id") != seed["session_id"]
                or payload.get("session_id", seed["session_id"]) != seed["session_id"]
                or payload.get("turn_id") != seed["turn_id"]):
            continue
        seen.add(response)
        end = codex._stamp(row)
        if end is None:
            raise Unavailable("A Codex request has no timestamp.")
        yield dict(seed, event="model", response_id=response, ts=end, start_ts=start, end_ts=end,
                   model=payload["model"], provider="openai", usage=dict(payload["usage"], input_includes_cache=True))
        start = end


def _codex_events(seed: dict, path: Path, turn: Turn, cwd: Path) -> list[dict]:
    source = [dict(seed, event="turn_start"), *_codex_attempts(path, seed), *_native_events(turn, seed, path, cwd)]
    prepared = codex.enrich_codex_events(source, attempts=1)
    interrupted = None
    for event in prepared:
        if event["event"] != "model" or event.get("agent_id"):
            continue
        if interrupted is not None:
            # The next response can inherit the interrupted request's start in the rollout.
            event["start_ts"] = max(interrupted, event.get("start_ts", interrupted))
            interrupted = None
        if "output" not in event:
            event["is_error"] = True
            interrupted = event["end_ts"]
    return prepared


def _claude_prompt(path: Path, turn: Turn) -> dict:
    # T3 can identify the final assistant message instead of the Claude prompt.
    rows = {row["uuid"]: row for row in records(path) if row.get("uuid")}
    current = turn.native_turn
    while current in rows:
        row = rows.pop(current)
        if row.get("sessionId") != turn.session:
            break
        if claude._is_prompt(row) and row.get("promptId"):
            return row
        current = row.get("parentUuid")
    raise Unavailable("The Claude turn has no verified prompt.")


def _claude_tools(events: list[dict]) -> list[dict]:
    tools = []
    for event in events:
        if event["event"] != "model":
            continue
        results = {result["id"]: result["response"] for result in event.get("tool_results", [])}
        for call in event.get("tool_calls", []):
            if call["id"] in results:
                tools.append({
                    "event": "tool", "harness": "claude-code", "agent_id": event.get("agent_id", ""),
                    "ts": event.get("end_ts") or event.get("ts"), "tool_name": call["name"],
                    "tool_call_id": call["id"], "tool_input": call["arguments"], "tool_output": results[call["id"]],
                })
    return tools


def _native_events(turn: Turn, seed: dict, path: Path, cwd: Path) -> list[dict]:
    events = []
    for agent in turn.agents:
        # The Codex reference is the spawn call and the child ID. Claude stores the child ID alone.
        child = agent.ref.rsplit(":", 1)[-1]
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", child):
            raise Unavailable("Invalid native agent ID.")
        parent = agent.parent.rsplit(":", 1)[-1] if agent.parent else ""
        if turn.driver == "codex":
            log = _codex_file(child, cwd)
            meta = codex.rollout_metadata(log)
            spawn = meta.get("source", {}).get("subagent", {}).get("thread_spawn", {})
            if meta.get("session_id") != turn.session or spawn.get("parent_thread_id") != (parent or turn.session):
                raise Unavailable("Codex could not verify a native parent.")
        else:
            log = _one_path(path.parent / turn.session, f"subagents/agent-{child}.jsonl")
            if not any(row.get("agentId") == child and row.get("sessionId") == turn.session
                       and row.get("promptId") == seed["turn_id"] for row in records(log)):
                raise Unavailable("Claude could not verify a native task.")
        event = dict(seed, agent_id=child, parent_agent_id=parent, agent_transcript_path=str(log))
        events.append(dict(event, event="subagent_start", ts=milliseconds(agent.start)))
        events.append(dict(event, event="subagent_end", ts=milliseconds(agent.end), is_error=agent.status not in ("completed", "idle")))
    return events


def events(home: Path, turn: Turn, cwd: Path, rules, links: list[Link]) -> list[dict]:
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", turn.session):
        raise Unavailable("Invalid native session ID.")
    seed = dict(session_id=turn.session, turn_id=turn.native_turn, cwd=str(cwd), ts=milliseconds(turn.start))
    if turn.driver == "codex":
        path = _codex_file(turn.session, cwd)
        seed.update(harness="codex", transcript_path=str(path))
        prepared = _codex_events(seed, path, turn, cwd)
    elif turn.driver == "claudeAgent":
        base = Path(os.environ.get("CLAUDE_CONFIG_DIR") or Path.home() / ".claude")
        path = _one_path(base / "projects", f"*/{turn.session}.jsonl")
        prompt = _claude_prompt(path, turn)
        if prompt.get("cwd") != str(cwd):
            raise Unavailable("The Claude prompt belongs to another workspace.")
        seed.update(harness="claude-code", turn_id=prompt["promptId"], transcript_path=str(path))
        source = [dict(seed, event="turn_start", prompt=claude._user_text(prompt)), *_native_events(turn, seed, path, cwd)]
        prepared = claude.enrich_claude_events(source, attempts=1)
        prepared.extend(_claude_tools(prepared))
    elif turn.driver == "antigravity":
        base = home / "userdata/providers/antigravity"
        path = _one_path(base, f"*/antigravity-acp/brain/{turn.session}/.system_generated/logs/transcript_full.jsonl")
        own = [link for link in links if link.provider_turn == turn.provider_turn]
        prepared = antigravity.events(path, turn, seed, rules, own)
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
    models = [event for event in prepared if event["event"] == "model" and not event.get("agent_id")]
    children = {e["agent_id"] for e in prepared if e["event"] == "subagent_start"}
    child_calls = {e.get("agent_id") for e in prepared if e["event"] == "model"}
    if children - child_calls:
        raise Unavailable("A native child has no complete model records.")
    if not models:
        raise Unavailable("The native turn has no complete model records.")
    if turn.tokens:
        # Codex includes cached input in its total. Claude and Antigravity report it separately.
        usage = [model.get("usage") or {} for model in models]
        inputs = sum(item.get("input_tokens", 0) for item in usage)
        if turn.driver != "codex":
            inputs += sum(item.get("cache_read_input_tokens", 0) + item.get("cache_creation_input_tokens", 0)
                          for item in usage)
        outputs = sum(item.get("output_tokens", 0) for item in usage)
        if (inputs, outputs) != turn.tokens:
            raise Unavailable(f"The {turn.driver} transcript does not match the T3 token totals.")
    prepared.append(dict(seed, event="turn_end", ts=milliseconds(turn.end), is_error=turn.status != "completed",
                         output=models[-1].get("output", "")))
    return prepared
