"""Collect provider spans from explicit SSH hosts. Only the root watcher uploads to Judgment."""

from __future__ import annotations

import json
import re
import subprocess
import time
from collections import defaultdict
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
        raise store.Pending("The T3 watcher will retry the SSH connection.")
    # The user's SSH config selects the host and key. No value from T3 enters the shell command.
    command = ["ssh", "-T", "-C", "-oBatchMode=yes", "-oStrictHostKeyChecking=yes", "-oConnectTimeout=8",
               "-oClearAllForwardings=yes", "-oForwardAgent=no", "--", host.alias,
               'exec "$HOME/.local/bin/judgment-trace" t3 --fragment']
    try:
        result = subprocess.run(command, input=json.dumps(dict(data, project=host.project)).encode(),
                                capture_output=True, timeout=90, check=True)
        reply = json.loads(result.stdout)
    except (OSError, subprocess.SubprocessError, ValueError):
        host.retry_at = time.monotonic() + RECHECK_SECONDS
        raise store.Unavailable(f"Cannot run the T3 exporter on {host.alias}. Check SSH and the remote installation.") from None
    if reply.get("error"):
        raise store.Unavailable(f"T3 on {host.alias}: {reply['error']}")
    return reply


def encode(tree: store.Tree, groups: dict) -> dict:
    # Never serialize a raw Turn. It can include prompts, file paths, and provider data.
    keys = ("thread", "run", "attempt", "provider_turn", "driver", "session", "native_turn", "start", "end",
            "status", "opening_message", "delegated_task", "sender_thread")
    return {
        "turns": [[{key: getattr(t, key) for key in keys}, export.trace_spans(groups[t])] for t in tree.turns],
        "links": [asdict(link) for link in tree.links],
        "outgoing": [asdict(link) for link in tree.outgoing],
        "incoming": [asdict(message) for message in tree.incoming],
        "stopped": tree.stopped,
        "launch_run": tree.launch_run,
    }


def protect(groups: dict, options: dict, creds: dict) -> None:
    """Apply the coordinator's environment rules without sharing its secret values with a worker."""
    if options["capture"] == "full":
        return
    allow = redact.ruleset(options).allow
    # The worker has already serialized messages and nested tool arguments into OTLP strings.
    secrets = {(name, redact.escaped(value, depth))
               for name, value in redact.env_secrets(api_key=creds.get("JUDGMENT_API_KEY", "")) if value not in allow
               for depth in range(redact.rules()["limits"]["depth"] + 2)}
    for body in groups.values():
        group = export.trace_spans(body)
        text = "\n".join(redact.blob_items(group))
        matches = sorted((name, value) for name, value in secrets if value in text)
        if not matches:
            continue
        try:
            clean, records = redact.scrub_fields({"remote_spans": group}, redact.Ruleset(()), matches, redact.sender_budget())
        except redact.RedactionLimit:
            raise store.Unavailable("The coordinator could not redact a remote turn.") from None
        group[:] = clean["remote_spans"]
        previous = json.loads(export.field(group[-1], "judgment.redactions") or "[]")
        for span in group:
            span["attributes"] = [a for a in span["attributes"] if a["key"] not in
                                  ("judgment.redacted", "judgment.redaction_count", "judgment.redactions")]
        spans._apply_redaction(group, group[-1], redact.turn_redaction([], previous + records))


def decode(reply: dict, root: str, session: str) -> tuple[store.Tree, dict]:
    trace_id = spans._ident(32, "t3-trace", session)
    groups = {}
    for fields, group in reply["turns"]:
        turn = store.Turn(**fields)
        if (turn in groups or not group or any(s["traceId"] != trace_id for s in group)
                or export.field(group[-1], "judgment.session_id") != session
                or export.field(group[-1], "agent.t3.thread_id") != spans._ident(32, "t3-thread", turn.thread)
                or export.field(group[-1], "agent.t3.run_id") != spans._ident(32, "t3-run", turn.run)):
            raise store.Unavailable("The remote T3 spans do not match the requested trace.")
        groups[turn] = {"resourceSpans": [{"scopeSpans": [{"spans": group}]}]}
    if groups and next(iter(groups)).thread != root:
        raise store.Unavailable("The remote T3 exporter returned the wrong thread.")
    tree = store.Tree(list(groups), [store.Link(**data) for data in reply["links"]],
                      [store.Link(**data) for data in reply["outgoing"]],
                      [store.Message(**data) for data in reply["incoming"]], [tuple(row) for row in reply["stopped"]],
                      reply["launch_run"])
    return tree, groups


def assemble(environment: str, tree: store.Tree, read) -> tuple[dict, list[store.Link]]:
    """Walk verified launches first. Only then can a peer message refer to a known recipient."""
    machines = {}
    provider_runs = {}
    by_turn = {}
    links = []
    sends = []
    messages = {}
    stopped = []
    groups = {}
    pending = [(environment, tree, {})]
    launches = {}
    while pending:
        # A wide swarm needs one SSH connection per machine at this depth.
        fetch = defaultdict(dict)
        for machine, part, rendered in pending:
            threads = {turn.thread for turn in part.turns}
            if threads.intersection(machines):
                raise store.Unavailable("Two T3 launches claim the same thread.")
            machines.update(dict.fromkeys(threads, machine))
            for turn in part.turns:
                if turn.provider_turn in by_turn:
                    raise store.Unavailable("T3 reported a duplicate provider turn.")
                by_turn[turn.provider_turn] = turn
                provider_runs.setdefault((turn.thread, turn.run), []).append(turn)
            groups.update(rendered)
            for message in part.incoming:
                key = (message.thread, message.message, message.sender, message.sender_environment or machine)
                messages.setdefault(key, []).append(message)
            sends.extend(part.outgoing)
            stopped.extend(part.stopped)
            for launch in part.links:
                if not launch.environment:
                    links.append(launch)
                    continue
                if launch.child in launches or launch.child in machines or launch.environment == machine:
                    raise store.Unavailable("T3 reported a repeated remote launch or a cycle.")
                launches[launch.child] = launch
                sender = by_turn[launch.provider_turn]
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
    for link in sends:
        if link.child not in machines:
            continue
        if link.environment and link.environment != machines[link.child]:
            raise store.Unavailable("The T3 send refers to the wrong environment.")
        sender = by_turn[link.provider_turn].thread
        key = (link.child, link.message, sender, machines[sender])
        confirmed = store.delivery(link, messages.get(key, []), provider_runs, stopped)
        if confirmed:
            links.append(confirmed)
    return groups, links
