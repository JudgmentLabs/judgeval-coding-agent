"""Collect provider spans from explicit SSH hosts. Only the root watcher uploads to Judgment."""

from __future__ import annotations

import json
import re
import subprocess
import time
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, replace

from judgment_core import redact, spans
from t3 import export, store

RECHECK_SECONDS = 60


@dataclass
class Host:
    alias: str
    project: str
    retry_at: float = 0


def hosts(values: list[str]) -> dict[str, Host]:
    result = {}
    for value in values:
        environment, _, address = value.partition("=")
        alias, _, project = address.partition(":")
        if (not environment or environment in result or not project.startswith("/")
                or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9._-]*", alias)):
            raise store.Unavailable("Use --remote ENVIRONMENT=SSH_ALIAS:/absolute/project once per T3 environment.")
        result[environment] = Host(alias, project)
    return result


def request(host: Host, data: dict) -> dict:
    if time.monotonic() < host.retry_at:
        raise store.Unavailable(f"The T3 watcher will retry SSH on {host.alias}.")
    # The user's SSH config selects the host and key. No value from T3 enters the shell command.
    command = ["ssh", "-T", "-C", "-oBatchMode=yes", "-oStrictHostKeyChecking=yes", "-oConnectTimeout=8",
               "-oClearAllForwardings=yes", "-oForwardAgent=no", "--", host.alias,
               'exec "$HOME/.local/bin/judgment-trace" t3 --fragment']
    try:
        result = subprocess.run(command, input=json.dumps(dict(data, project=host.project)).encode(),
                                capture_output=True, timeout=90, check=True)
        reply = json.loads(result.stdout)
    except (OSError, subprocess.SubprocessError, ValueError) as error:
        # SSH uses 255 for a connection error. A worker failure can affect just one swarm.
        if isinstance(error, OSError) or (isinstance(error, subprocess.CalledProcessError) and error.returncode == 255):
            host.retry_at = time.monotonic() + RECHECK_SECONDS
            raise store.Unavailable(f"Cannot reach {host.alias}. Check SSH and the remote installation.") from None
        raise store.Unavailable(f"The T3 exporter on {host.alias} did not return a valid result for this swarm.") from None
    if reply.get("error"):
        if data.get("live") and reply.get("changed"):
            raise store.SnapshotChanged("A remote T3 thread changed during export.")
        raise store.Unavailable(f"T3 on {host.alias}: {reply['error']}")
    return reply


def encode(tree: store.Tree, groups: dict) -> dict:
    # Never serialize a raw Turn. It can include prompts, file paths, and provider data.
    keys = ("thread", "run", "attempt", "provider_turn", "driver", "session", "native_turn", "start", "end",
            "status", "opening_message", "delegated_task", "sender_thread", "awaiting_sender", "native_tasks",
            "tool_count", "failed_tools", "last_tool_at")
    return {
        "turns": [[{key: getattr(t, key) for key in keys}, export.trace_spans(groups[t]) if t.end else None]
                  for t in tree.turns],
        "links": [asdict(link) for link in tree.links],
        "outgoing": [asdict(link) for link in tree.outgoing],
        "attachment_tasks": [asdict(link) for link in tree.attachment_tasks],
        "incoming": [asdict(message) for message in tree.incoming],
        "stopped": tree.stopped,
        "launch_run": tree.launch_run,
        "active_tasks": tree.active_tasks,
    }


def _payload(value, pairs: list, counts: Counter):
    """A tool's data can contain a secret in either a key or a value."""
    if isinstance(value, dict):
        clean = {_payload(k, pairs, counts): _payload(v, pairs, counts) for k, v in value.items()}
        if len(clean) == len(value):
            return clean
    elif isinstance(value, list):
        return [_payload(item, pairs, counts) for item in value]
    else:
        text = value if isinstance(value, str) else json.dumps(value)
        try:
            clean = redact.apply_counted(text, pairs, counts)
            return value if clean == text else clean
        except redact.RedactionLimit:
            pass
    # Ambiguous overlaps or duplicate keys after redaction cost only this value.
    counts["redaction_error"] += 1
    return redact.placeholder("redaction_error")


def _redact_text(key: str, text: str, kind: str, pairs: list, counts: Counter) -> str:
    # The envelope identifies the speaker and the tool. Only the payload contains the message text.
    if kind != "llm":
        if kind == "tool" and key in ("judgment.input", "judgment.output"):
            try:
                data = json.loads(text)
                if isinstance(data, (dict, list)):
                    matches = Counter()
                    clean = _payload(data, pairs, matches)
                    if clean != data:
                        result = json.dumps(clean, ensure_ascii=False)
                        counts.update(matches)
                        return result
            except (ValueError, RecursionError):
                # Plain text and deeply nested tool results still need the literal check below.
                pass
        return _payload(text, pairs, counts)
    value = json.loads(text)
    for item in value:
        for part in item.get("parts", [item]):
            for field in ("content", "arguments", "response", "uri", "mime_type", "name", "description", "args", "inputSchema"):
                if field in part:
                    part[field] = _payload(part[field], pairs, counts)
    return json.dumps(value, ensure_ascii=False)


def _environment_pairs(options: dict, creds: dict) -> list[redact.Pair]:
    allow = redact.ruleset(options).allow
    secrets = []
    for name, value in redact.env_secrets(api_key=creds.get("JUDGMENT_API_KEY", "")):
        if value in allow:
            continue
        rule = "env:" + name
        # Count the original value, the nested JSON layers, the tool text, and the GenAI envelope.
        # Each JSON layer can use literal Unicode or ASCII escapes.
        variants = {value}
        for _ in range(redact.rules()["limits"]["depth"] + 3):
            secrets.extend(redact.Pair(v, redact.placeholder(rule), rule) for v in variants)
            encoded = {json.dumps(v, ensure_ascii=ascii_only)[1:-1] for v in variants for ascii_only in (False, True)}
            if encoded == variants:
                break
            variants = encoded
    return redact._order(secrets)


def protect(groups: dict, options: dict, creds: dict) -> None:
    """Apply the coordinator's environment rules without sharing its secret values with a worker."""
    if options["capture"] == "full":
        return
    secrets = _environment_pairs(options, creds)
    if not secrets:
        return
    text_keys = (*spans._TEXT_KEYS, "judgment.llm.tool_calls", "gen_ai.tool.name",
                 "judgment.agent_class_name", "agent.workspace_name")
    for body in groups.values():
        group = export.trace_spans(body)
        counts = Counter()
        for span in export.edit_inputs(group):
            kind = export.field(span, "judgment.span_kind")
            if kind == "tool" or (kind == "agent" and span is not group[-1]):
                span["name"] = _payload(span["name"], secrets, counts)
            for attr in span["attributes"]:
                key = attr["key"]
                if key not in text_keys:
                    continue
                text = attr["value"]["stringValue"]
                if any(pair.found in text for pair in secrets):
                    attr["value"]["stringValue"] = _redact_text(key, text, kind, secrets, counts)
        if not counts:
            continue
        records = [{"rule": rule, "field": "remote_spans", "count": n} for rule, n in counts.items() if rule]
        previous = json.loads(export.field(group[-1], "judgment.redactions") or "[]")
        for span in group:
            span["attributes"] = [a for a in span["attributes"] if a["key"] not in
                                  ("judgment.redacted", "judgment.redaction_count", "judgment.redactions")]
        audit = redact.turn_redaction([], previous + records)
        if counts["redaction_error"] and not any(a["key"] == "judgment.redaction_error" for a in group[-1]["attributes"]):
            audit["error"] = True
        spans._apply_redaction(export.edit_inputs(group), group[-1], audit)


def decode(reply: dict, root: str, session: str, *, live: bool = False) -> tuple[store.Tree, dict]:
    trace_id = spans._ident(32, "t3-trace", session)
    groups = {}
    turns = []
    for fields, group in reply["turns"]:
        turn = store.Turn(**fields)
        turns.append(turn)
        if not turn.end:
            if not live or group is not None or (turn.provider_turn and not turn.session):
                raise store.Unavailable("The remote T3 exporter returned an invalid active turn.")
            continue
        if (turn in groups or not group or any(s["traceId"] != trace_id for s in group)
                or export.field(group[-1], "judgment.session_id") != session
                or export.field(group[-1], "agent.t3.thread_id") != spans._ident(32, "t3-thread", turn.thread)
                or export.field(group[-1], "agent.t3.run_id") != spans._ident(32, "t3-run", turn.run)):
            raise store.Unavailable("The remote T3 spans do not match the requested trace.")
        groups[turn] = {"resourceSpans": [{"scopeSpans": [{"spans": group}]}]}
    if turns and turns[0].thread != root:
        raise store.Unavailable("The remote T3 exporter returned the wrong thread.")
    tree = store.Tree(turns, [store.Link(**data) for data in reply["links"]],
                      [store.Link(**data) for data in reply["outgoing"]],
                      [store.Message(**data) for data in reply["incoming"]], [tuple(row) for row in reply["stopped"]],
                      reply["launch_run"], reply.get("active_tasks", 0),
                      [store.Link(**data) for data in reply.get("attachment_tasks", [])])
    return tree, groups


def _attachment(link: store.Link, target: store.Message, tasks: list[store.Link], machine: str) -> store.Link:
    run = link.child_run or target.run
    # The active task owns its launch. A steer to that run does not create a second task.
    if run == target.run and target.intent in ("steer", "promoted_queued_to_steer"):
        return link
    matches = [task for task in tasks if task.child_run == run
               or (not task.child_run and target.run == run and task.task == target.task)]
    if len(matches) > 1:
        raise store.Unavailable("Two T3 attachment tasks claim the same run.")
    if not matches:
        if not target.task and any(not task.child_run for task in tasks):
            return replace(link, awaiting_task=True)
        return link
    task = matches[0]
    if task.environment != machine or (target.run == run and target.task and target.task != task.task):
        raise store.Unavailable("The T3 attachment task does not match its recipient.")
    return replace(link, task=task.task, child_run=run, status=task.status, delivery=task.delivery)


def assemble(environment: str, tree: store.Tree, read) -> tuple[dict, store.Tree]:
    """Walk verified launches first. Only then can a peer message refer to a known recipient."""
    machines = {}
    provider_runs = {}
    by_turn = {}
    links = []
    sends = []
    attachment_tasks = defaultdict(list)
    messages = {}
    stopped = []
    groups = {}
    turns = []
    active_tasks = 0
    pending = [(environment, tree, {})]
    launches = {}
    inferred = []
    while pending:
        # A wide swarm needs one SSH connection per machine at this depth.
        fetch = defaultdict(dict)
        new_launches = []
        for machine, part, rendered in pending:
            turns.extend(part.turns)
            active_tasks += part.active_tasks
            threads = {turn.thread for turn in part.turns}
            if threads.intersection(machines):
                raise store.Unavailable("Two T3 launches claim the same thread.")
            machines.update(dict.fromkeys(threads, machine))
            for turn in part.turns:
                if turn.provider_turn:
                    if turn.provider_turn in by_turn:
                        raise store.Unavailable("T3 reported a duplicate provider turn.")
                    by_turn[turn.provider_turn] = turn
                provider_runs.setdefault((turn.thread, turn.run), []).append(turn)
            groups.update(rendered)
            for message in part.incoming:
                key = (message.thread, message.message, message.sender, message.sender_environment or machine)
                messages.setdefault(key, []).append(message)
            sends.extend(part.outgoing)
            for task in part.attachment_tasks:
                attachment_tasks[task.provider_turn, task.child].append(task)
            stopped.extend(part.stopped)
            for launch in part.links:
                if not launch.environment:
                    links.append(launch)
                elif launch.inferred_launch:
                    inferred.append(launch)
                else:
                    new_launches.append(launch)
        if not new_launches:
            # A send can stop before T3 saves its receipt. A known peer already has a verified owner.
            new_launches = [task for task in inferred if machines.get(task.child) != task.environment]
            inferred.clear()
        for launch in new_launches:
            sender = by_turn.get(launch.provider_turn)
            if not sender:
                raise store.Pending("A remote task has no provider turn yet.")
            machine = machines[sender.thread]
            if launch.child in launches or launch.child in machines or launch.environment == machine:
                raise store.Unavailable("T3 reported a repeated remote launch or a cycle.")
            launches[launch.child] = launch
            fetch[launch.environment][launch.child] = store.Origin(machine, sender.thread, launch.child_run)
        pending = []
        for target, sources in fetch.items():
            parts = read(target, sources)
            if parts.keys() != sources.keys():
                raise store.Unavailable("T3 did not return the requested remote threads.")
            for child, (part, bodies) in parts.items():
                launch = launches[child]
                if not part.launch_run or launch.child_run not in (None, part.launch_run):
                    raise store.Unavailable("A remote T3 worker reported a different launch run.")
                if not part.turns and launch.status not in store.STOPPED:
                    raise store.Unavailable("The remote T3 child has no verified provider turn.")
                links.append(replace(launch, child_run=part.launch_run))
                pending.append((target, part, bodies))
    for _, _, sender, expected in messages:
        if sender in machines and expected != machines[sender]:
            raise store.Unavailable("The T3 message recipient recorded a different sender environment.")
    delegated = {link.child for link in links if not link.message}
    for link in sends:
        if link.child not in machines:
            continue
        if not link.message:
            raise store.Unavailable("The T3 send has no message ID.")
        if link.environment and link.environment != machines[link.child]:
            raise store.Unavailable("The T3 send refers to the wrong environment.")
        source = by_turn.get(link.provider_turn)
        sender = source.thread if source else link.sender_thread
        if sender not in machines or (link.sender_thread and link.sender_thread != sender):
            raise store.Unavailable("T3 could not verify the sender thread.")
        key = (link.child, link.message, sender, machines[sender])
        targets = messages.get(key, [])
        if link.attachments and not link.task and len(targets) == 1:
            link = _attachment(link, targets[0], attachment_tasks[link.provider_turn, link.child], machines[link.child])
        if not targets:
            targets = messages.get((link.child, link.message, None, machines[link.child]), [])
        confirmed = store.delivery(link, targets, provider_runs, stopped, delegated)
        if confirmed:
            links.append(confirmed)
    return groups, store.Tree(turns, links, [], [], stopped, active_tasks=active_tasks, machines=machines)
