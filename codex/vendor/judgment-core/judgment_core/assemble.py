"""Assign hook events to turns.

Hooks record what happened and decide nothing. The flusher folds the events,
in the order they happened, through ``Fold.step``. The fold owns every
routing rule: which turn an event belongs to, when a child agent joins its
parent's turn, when a turn is held for a running child, and when a turn is
ready to send. Its state is one small dict saved between runs, so each run
only folds the events that arrived since the last one.
"""

from __future__ import annotations

import re
from pathlib import Path

from judgment_core.antigravity_transcript import bound_agents, launch_specs, wake_kind, wake_sender
from judgment_core.codex_transcript import child_root_turn, rollout_metadata
from judgment_core.identity import text_id

_EMPTY = {
    "open": {},  # session -> open main turn
    "binds": {},  # "session\tagent" -> parent turn
    "pending": {},  # "session\tagent" -> parent turn, while that child runs
    "ended": {},  # "session\tagent" -> parent turn once that child stopped on it
    "codex_turns": {},  # "session\tagent\tchild turn" -> root turn, including earlier runs of the same child
    "spawn": {},  # "session\ttask path" -> spawning turn (Codex v2)
    "child": {},  # Cursor child conversation -> [parent session, parent turn, agent type]
    "task_open": {},  # Cursor session -> [turn, call id] while a Task runs
    "bg": {},  # session -> turn that can resume after a background message
    "active": {},  # Cursor session -> current run
    "seq": {},  # Cursor session -> last minted run number
    "done": {},  # Cursor session -> last finished turn
    "models": {},  # session -> model announced at session start
    "closed": {},  # "harness\tsession\tturn" -> true once the turn ended
    "hidden": {},  # session -> true for a thread the agent app started on its own
    "seen": {},  # session -> last event time, for pruning
    "inbox": {},  # "done" -> ids (name.mtime_ns) of the inbox files the last run folded
    "ag_calls": {},  # "session\tagent\tcall_id" -> turn (Antigravity tool call owner)
    "ag_agents": {},  # "session\tagent" -> original launch metadata (Antigravity)
}

_KEEP_MS = 7 * 24 * 3600 * 1000


def empty_state() -> dict:
    return {key: {} for key in _EMPTY}


def _key(*parts: str) -> str:
    return "\t".join(parts)


def turn_key(event: dict) -> str:
    return _key(str(event.get("harness") or "agent"), str(event.get("session_id") or ""), str(event.get("turn_id") or ""))


def _cursor_parent_of(event: dict) -> str:
    """A Task child's transcript lives at ``<parent>/subagents/<child>.jsonl``."""
    path = str(event.get("transcript_path") or "")
    session = str(event.get("session_id") or "")
    if not session or not path.endswith(f"/subagents/{session}.jsonl"):
        return ""
    return Path(path).parent.parent.name


def _task_route(value: str) -> str:
    return value if re.fullmatch(r"task:[0-9a-f]{32}", value) else "task:" + text_id(value)


def _agent_path(event: dict) -> str:
    transcript = event.get("agent_transcript_path") or event.get("transcript_path")
    if event.get("harness") != "codex" or not isinstance(transcript, str) or not transcript:
        return ""
    meta = rollout_metadata(Path(transcript))
    if meta.get("id") and meta["id"] != event.get("agent_id"):
        return ""
    source = meta.get("source")
    subagent = source.get("subagent") if isinstance(source, dict) else None
    spawn = subagent.get("thread_spawn") if isinstance(subagent, dict) else None
    path = meta.get("agent_path") or (spawn.get("agent_path") if isinstance(spawn, dict) else "")
    return "task:" + text_id(path) if isinstance(path, str) and path else ""


def _destination(event: dict) -> list:
    return [event.get(field) for field in ("export_url", "export_org", "export_project", "capture")]


class Fold:
    """Route one event at a time. ``step`` returns the routed event and the turns to send."""

    def __init__(self, state: dict | None = None):
        self.s = empty_state()
        for key, value in (state or {}).items():
            if key in self.s and isinstance(value, dict):
                self.s[key] = value
        self.s["spawn"] = {_key(key.partition("\t")[0], _task_route(key.partition("\t")[2])): turn
                           for key, turn in self.s["spawn"].items() if "\t" in key}
        self.sent: set[str] = set()  # turns sent at least once; a late event sends them again
        self.unsent_keys: set[str] = set()  # turns stored but not sent yet

    def state(self, now_ms: int, live: set[str]) -> dict:
        """The state to save. ``live`` is every turn still kept on disk.

        Routing entries for turns already dropped go, and so does everything
        for a session idle for a week.
        """
        old = {session for session, seen in self.s["seen"].items() if now_ms - int(seen) > _KEEP_MS}
        turns = {tuple(key.split("\t")[1:]) for key in live}
        self.s["closed"] = {key: value for key, value in self.s["closed"].items() if key in live}
        for name in ("binds", "pending", "ended", "spawn", "codex_turns", "ag_calls"):
            self.s[name] = {key: turn for key, turn in self.s[name].items() if (key.split("\t")[0], turn) in turns}
        if old:
            for name, table in self.s.items():
                self.s[name] = {key: value for key, value in table.items() if key.split("\t")[0] not in old}
        return self.s

    def running(self, key: str) -> bool:
        """Whether a child of this turn is still running."""
        _harness, session, turn = key.split("\t")
        return any(owner == turn and name.startswith(session + "\t") for name, owner in self.s["pending"].items())

    def step(self, event: dict) -> tuple[dict | None, list[str], list[dict]]:
        """Return (event to store or None, keys of turns now ready, extra events to store first)."""
        event = dict(event)
        for field in ("harness", "session_id", "turn_id", "agent_id", "parent_agent_id", "bind_agent", "bind_task"):
            # Ids join routing keys with tabs. A tab or newline inside one would split a key.
            if isinstance(event.get(field), str) and ("\t" in event[field] or "\n" in event[field]):
                event[field] = event[field].replace("\t", " ").replace("\n", " ")
        harness = str(event.get("harness") or "agent")
        session = str(event.get("session_id") or "")
        kind = str(event.get("event") or "")
        if not session or not kind:
            return None, [], []
        try:
            self.s["seen"][session] = int(event.get("ts") or 0)
        except (TypeError, ValueError):
            pass
        if kind == "turn_start" and event.get("hidden"):
            self.s["hidden"][session] = True
        if self.s["hidden"].get(session):
            return None, [], []
        if not event.get("model") and self.s["models"].get(session):
            event["model"] = self.s["models"][session]

        if harness == "cursor":
            event = self._cursor_turn(event)
        routed = bool(event.get("agent_id") or event.get("bind_agent") or event.get("bind_task") or harness == "cursor" or kind == "subagent_start")
        if harness == "antigravity":
            self._antigravity_turn(event)
        elif routed:
            event = self._route_child(event)

        if kind == "session_end" and event.get("session_id") != session:
            kind = event["event"] = "subagent_end"
            ended_key = _key(str(event["session_id"]), str(event.get("agent_id") or ""))
            self.s["pending"].pop(ended_key, None)
            if event.get("turn_id"):
                self.s["ended"][ended_key] = str(event["turn_id"])
        session = str(event.get("session_id") or session)
        turn = str(event.get("turn_id") or "")
        ready: list[str] = []
        extra: list[dict] = []
        if kind == "turn_start" and not routed and turn:
            if harness == "claude-code":
                extra = self._close_interrupted(event, turn)
            self.s["open"][session] = turn
            self.s["bg"].pop(session, None)
        elif not routed and turn and turn != session and kind in ("model_start", "model", "tool_start", "tool", "thought"):
            previous = self.s["open"].get(session, "")
            if (not previous or self.s["closed"].get(_key(harness, session, previous))) and not self.s["closed"].get(_key(harness, session, turn)):
                self.s["open"][session] = turn
        elif harness == "claude-code" and kind == "session_end":
            extra = self._close_interrupted(event, "")
        ready += [turn_key(item) for item in extra]

        if kind == "session_model":
            if event.get("model"):
                self.s["models"][session] = event["model"]
            return None, ready, extra
        if kind == "session_end":
            # Every turn of this session not sent yet goes out now.
            prefix = _key(harness, session, "")
            ready += [key for key in self.unsent_keys if key.startswith(prefix)]
            return None, ready, extra
        if not turn:
            return None, ready, extra

        key = turn_key(event)
        if key in self.sent and (harness != "antigravity" or kind in ("tool", "model", "subagent_end", "turn_end")):
            ready.append(key)  # a late line for a turn already sent: send it again
        if kind == "turn_end":
            if self.s["closed"].get(key):
                # A second stop on one turn is a Cursor background wake ending: its children are done.
                for name in [name for name, owner in self.s["pending"].items() if owner == turn and name.startswith(session + "\t")]:
                    self.s["pending"].pop(name)
                    self.s["ended"][name] = turn
            self.s["closed"][key] = True
        if kind in ("turn_end", "subagent_end") and self.s["closed"].get(key):
            ready.append(key)
        return event, ready, extra

    def _close_interrupted(self, event: dict, turn: str) -> list[dict]:
        """Claude sends no Stop when the user interrupts. Close the open turn at the next prompt or session end."""
        session = str(event.get("session_id") or "")
        previous = self.s["open"].get(session, "")
        if not previous or previous == turn:
            return []
        key = _key("claude-code", session, previous)
        if self.s["closed"].get(key) or key not in self.unsent_keys | self.sent:
            return []
        self.s["closed"][key] = True
        end = {
            "v": 1,
            "harness": "claude-code",
            "event": "turn_end",
            "session_id": session,
            "turn_id": previous,
            "interrupted": True,
            "ts": event.get("ts"),
        }
        for field in ("export_fp", "export_project", "export_url", "export_org", "capture", "environment", "project_root"):
            if event.get(field):
                end[field] = event[field]
        return [end]

    def _antigravity_bg_wake(self, event: dict, session: str, previous: str) -> bool:
        kind, sender = wake_kind(event, previous)
        if kind == "agent":
            return bool(sender and self.s["binds"].get(_key(session, sender)) == previous)
        return kind in ("system", "task")

    def _antigravity_turn(self, event: dict) -> None:
        """Only the first invocation names the turn. A child can still report after the parent stops."""
        session = event["session_id"]
        if event["event"] == "turn_start":
            # The CLI can restart the parent at invocation zero with the previous user prompt.
            previous = self.s["bg"].get(session)
            if previous and self._antigravity_bg_wake(event, session, previous):
                event["turn_id"] = previous
                event.pop("prompt", None)
            return
        agent = event.get("agent_id")
        call_id = str(event.get("tool_call_id") or "")
        call_key = _key(session, str(agent or ""), call_id) if call_id else ""
        turn = self.s["open"].get(session)
        if agent:
            key = _key(session, agent)
            if event["event"] == "subagent_start":
                # The recipient can resume before the sender reports the delivery.
                sender = wake_sender(event)
                parent_turn = turn or self.s["bg"].get(session)
                source_turn = parent_turn if sender == session else self.s["binds"].get(_key(session, sender))
                if source_turn:
                    self.s["binds"][key] = source_turn
                elif parent_turn and key not in self.s["binds"]:
                    self.s["binds"][key] = parent_turn
                saved = self.s["ag_agents"].get(key)
                if isinstance(saved, dict):
                    parent = saved.get("parent")
                    if isinstance(parent, str) and parent and parent not in (session, agent):
                        event.setdefault("parent_agent_id", parent)
                    if event.get("capture") != "metadata" and not event.get("redaction_error") and saved.get("destination") == _destination(event):
                        if saved.get("name"):
                            event.setdefault("agent_name", saved["name"])
                        if saved.get("type"):
                            event.setdefault("agent_type", saved["type"])
            turn = self.s["binds"].get(key)
        if event["event"] == "tool" and call_key and call_key in self.s["ag_calls"]:
            turn = self.s["ag_calls"][call_key]
        elif not agent and not turn and event["event"] == "tool":
            turn = self.s["bg"].get(session)
        if not turn:
            return
        event["turn_id"] = turn
        if event["event"] == "tool_start" and call_key:
            self.s["ag_calls"][call_key] = turn
        targets = bound_agents(event)
        specs = launch_specs(event, targets)
        launcher = agent or session
        for target in targets:
            if target != session:
                self.s["binds"][_key(session, target)] = turn
            if target in specs and target != session and target != launcher:
                spec = specs[target]["args"]
                meta = {"parent": launcher, "destination": _destination(event)}
                if isinstance(spec.get("Role"), str) and spec["Role"]:
                    meta["name"] = spec["Role"]
                if isinstance(spec.get("TypeName"), str) and spec["TypeName"]:
                    meta["type"] = spec["TypeName"]
                self.s["ag_agents"].setdefault(_key(session, target), meta)
        if event["event"] == "turn_end":
            self.s["open"].pop(session, None)
            if event.get("background"):
                self.s["bg"][session] = turn

    def _cursor_turn(self, event: dict) -> dict:
        """One Cursor request is one turn.

        Headless events disagree on generation id, and a headless resume fires
        no sessionStart, so an event with no open turn starts a new run.
        afterAgentResponse can land just after stop, so the finished turn's own
        generation id stays on that turn.
        """
        session = str(event.get("session_id") or "")
        kind = str(event.get("event") or "")
        turn = str(event.get("turn_id") or "")
        if event.get("agent_id") or session in self.s["child"] or _cursor_parent_of(event):
            return event
        active = self.s["active"]
        if kind == "turn_start":
            if turn:
                active[session] = turn
            return event
        done = self.s["done"].get(session, "")
        if kind == "session_model" or (
            session not in active and session not in self.s["bg"] and turn != done and kind not in ("session_end", "turn_end")
        ):
            number = int(self.s["seq"].get(session, 0)) + 1
            self.s["seq"][session] = number
            active[session] = f"{session}:run-{number}"
        if kind != "session_model" and active.get(session) and turn and active[session] != turn:
            event["turn_id"] = active[session]
        if kind == "turn_end":
            self.s["done"][session] = str(event.get("turn_id") or "")
        if kind in ("session_end", "turn_end"):
            active.pop(session, None)
        return event

    def _bind_child(self, key: str, turn: str) -> None:
        """A duplicate launch must not reopen a child that already finished on this turn."""
        self.s["binds"][key] = turn
        if self.s["ended"].get(key) != turn:
            self.s["ended"].pop(key, None)
            self.s["pending"][key] = turn

    def _route_child(self, event: dict) -> dict:
        """Fold a child agent into the parent turn.

        Codex and Claude children share the parent session and carry agent_id.
        Cursor children arrive under their own conversation id, under the
        parent's ``subagents/`` folder.
        """
        s = self.s
        harness = str(event.get("harness") or "")
        kind = str(event.get("event") or "")
        turn = str(event.get("turn_id") or "")
        session = str(event.get("session_id") or "")
        agent = str(event.get("agent_id") or "")
        parent_agent = str(event.get("parent_agent_id") or "")
        bind_agent = str(event.get("bind_agent") or "")
        bind_task = str(event.get("bind_task") or "")
        if bind_task:
            bind_task = event["bind_task"] = _task_route(bind_task)
        background = event.get("background") is True

        if kind == "turn_start" and turn and not agent and session not in s["child"] and not _cursor_parent_of(event):
            s["open"][session] = turn
            s["bg"].pop(session, None)

        parent_turn = ""
        parent_session = ""
        if harness == "cursor" and session in s["child"]:
            parent_session, parent_turn = s["child"][session][0], s["child"][session][1]
        elif harness == "cursor" and _cursor_parent_of(event):
            owner = _cursor_parent_of(event)
            owner_turn = (s["task_open"].get(owner) or [""])[0] or s["active"].get(owner, "")
            if owner_turn:
                parent_session, parent_turn = owner, owner_turn
                s["child"][session] = [owner, owner_turn, "subagent"]
                agent = session

        effective_session = parent_session or session
        open_turn = s["open"].get(effective_session, "")
        bound = _key(effective_session, agent)
        parent_bound = _key(effective_session, parent_agent) if parent_agent else ""

        child_key = ""
        if harness == "codex" and agent and turn and turn != session:
            child_key = _key(session, agent, turn)
            parent_turn = s["codex_turns"].get(child_key, "")
            if not parent_turn and kind != "subagent_start" and turn != open_turn:
                root = child_root_turn(event)
                if root and (root == open_turn or _key(harness, session, root) in s["closed"]):
                    parent_turn = root
                    s["codex_turns"][child_key] = root
                    if root == open_turn:
                        # A fresh native turn can resume an idle agent in the same parent turn.
                        s["ended"].pop(bound, None)
                        self._bind_child(bound, root)

        # A start with no spawn waiting on it belongs to the open turn, even when the id was bound before.
        if not parent_turn and agent and bound in s["binds"]:
            old_turn = s["binds"][bound]
            if bound in s["pending"]:
                parent_turn = old_turn
            elif kind != "subagent_start":
                rebind = (
                    harness in ("claude-code", "codex")
                    and bool(open_turn)
                    and open_turn != old_turn
                    and (
                        (turn == open_turn and turn != effective_session)
                        or (bool(parent_bound) and s["binds"].get(parent_bound) == open_turn)
                    )
                )
                if rebind:
                    parent_turn = open_turn
                    s["binds"][bound] = open_turn
                    s["ended"].pop(bound, None)
                else:
                    parent_turn = old_turn

        # A self-binding launch already names its root turn, even after the user opens another turn.
        if kind == "subagent_start" and agent and bind_agent == agent and turn:
            parent_turn = turn
        if not parent_turn and kind == "subagent_start" and agent:
            path = _agent_path(event)
            if path:
                parent_turn = s["spawn"].pop(_key(effective_session, path), "")
            if not parent_turn and turn and turn != effective_session and s["ended"].get(bound) == turn:
                parent_turn = turn
            parent_turn = parent_turn or s["binds"].get(parent_bound) or open_turn
            if parent_turn:
                self._bind_child(bound, parent_turn)

        if kind == "subagent_prompt" and agent:
            call_id = str(event.get("tool_call_id") or "")
            if not (call_id and agent == call_id):
                can_bind = harness == "claude-code" or bool(call_id) or not any(key.startswith(effective_session + "\t") for key in s["spawn"])
                if not parent_turn and can_bind:
                    if parent_bound and parent_bound in s["binds"]:
                        parent_turn = s["binds"][parent_bound]
                    elif turn and turn != effective_session and (not open_turn or turn == open_turn or harness == "claude-code"):
                        parent_turn = turn
                    elif open_turn:
                        parent_turn = open_turn
                if parent_turn:
                    self._bind_child(bound, parent_turn)

        if harness == "cursor" and not parent_turn and kind != "turn_start" and s["bg"].get(session):
            parent_turn = s["bg"][session]

        effective_turn = parent_turn or turn
        if bind_agent and effective_turn:
            target = _key(effective_session, bind_agent)
            self._bind_child(target, effective_turn)
            if harness == "cursor":
                s["child"][bind_agent] = [effective_session, effective_turn, str(event.get("agent_type") or "")]
                s["task_open"].pop(effective_session, None)
                if background:
                    s["bg"][effective_session] = effective_turn
        if bind_task and effective_turn:
            s["spawn"][_key(effective_session, bind_task)] = effective_turn
        if harness == "cursor" and kind == "tool" and not bind_agent and event.get("tool_name") == "Task":
            s["task_open"].pop(effective_session, None)  # a failed Task reports no agentId
        if harness == "cursor" and kind == "tool_start" and event.get("task_pending") is True:
            s["task_open"][effective_session] = [effective_turn, str(event.get("tool_call_id") or "")]

        # A fallback binding can belong to the previous turn while the rollout catches up.
        if child_key and kind == "subagent_start" and parent_turn and parent_turn != turn:
            s["codex_turns"][child_key] = parent_turn
        if kind == "subagent_end" and agent and not background and s["binds"].get(bound, parent_turn) == parent_turn:
            s["pending"].pop(bound, None)
            ended_turn = parent_turn or (turn if turn and turn == open_turn else "")
            if ended_turn:
                s["binds"].setdefault(bound, ended_turn)
                s["ended"][bound] = ended_turn

        if parent_session and parent_session != session:
            event["session_id"] = parent_session
            event.setdefault("agent_id", agent or session)
        if parent_turn and parent_turn != turn:
            event["turn_id"] = parent_turn
        return event
