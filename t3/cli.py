"""Trace a T3 Code thread and its local and remote children in one Judgment trace."""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import math
import os
import re
import sqlite3
import sys
import time
from dataclasses import asdict, replace
from datetime import datetime, timezone
from pathlib import Path

from judgment_core import config, flush, optin, redact, spans
from t3 import export, remote, store

_LOCAL_ERRORS = (sqlite3.Error, OSError, ValueError, TypeError, LookupError, AttributeError, RecursionError)


class _RejectedBatch(store.Unavailable):
    """Do not retry a partial success or a single oversized span."""


def _check_ack(response) -> None:
    # A collector can reject spans in a successful HTTP response. Do not log its response text.
    limit = 4 * 1024 * 1024
    body = response.read(limit + 1)
    if len(body) > limit:
        raise _RejectedBatch("The collector acknowledgment exceeds 4 MiB. Check the stored trace before you retry.")
    # A bounded read can succeed after EOF even when the body is shorter than Content-Length.
    if getattr(response, "length", 0):
        raise OSError("The collector acknowledgment ended early.")
    try:
        result = json.loads(body or b"{}")
        partial = result.get("partialSuccess")
        if partial is None:
            partial = {}
        if result.get("status", "success") != "success" or partial.get("rejectedSpans", 0) not in (0, "0"):
            raise _RejectedBatch("The collector rejected spans in this batch. Check the stored trace before you retry.")
    except (ValueError, AttributeError, RecursionError):
        raise _RejectedBatch("The collector returned an invalid acknowledgment. Check the stored trace before you retry.") from None


def _wire_span(span: dict) -> dict:
    # Some collectors convert nanoseconds to a float before division. A rounded start can tie the previous call.
    wire = span.copy()
    for key in ("startTimeUnixNano", "endTimeUnixNano"):
        nanos = int(span[key])
        if int(float(nanos) / 1_000_000) < nanos // 1_000_000:
            wire[key] = str(int(math.nextafter(nanos, math.inf)))
    return wire


def _send(folder: Path, payload: dict, creds: dict) -> None:
    headers = {
        "Authorization": "Bearer " + creds["JUDGMENT_API_KEY"],
        "X-Project-Id": creds["JUDGMENT_PROJECT_ID"],
        "Content-Type": "application/json", "Content-Encoding": "gzip",
    }
    if creds.get("JUDGMENT_ORG_ID"):
        headers["X-Organization-Id"] = creds["JUDGMENT_ORG_ID"]
    url = config.traces_url(creds["JUDGMENT_API_URL"])
    # A receipt requires every batch. Never mark a trace complete after a rejected span.
    wire = (_wire_span(span) for span in export.trace_spans(payload))
    for chunk in flush._batches(export.full_inputs(wire)):
        batches = [chunk]
        while batches:
            batch = batches.pop(0)
            status = flush._post_retrying(folder, url, flush._body(payload, batch), headers, check_ack=_check_ack)
            if status == 413:
                if len(batch) == 1:
                    raise _RejectedBatch(f"Judgment rejected span {batch[0]['spanId']} (HTTP 413). Check its size before you retry.")
                middle = len(batch) // 2
                batches[:0] = [batch[:middle], batch[middle:]]
                continue
            if status != 200:
                raise store.Unavailable(f"Judgment did not accept the trace (HTTP {status}).")


def _settings(cwd: Path, preview: bool) -> tuple[dict, dict]:
    found = optin.find_optin(cwd)
    options = optin.load_project(found[1]) if found else None
    if not options or not options["enabled"] or optin.tracing_forced_off():
        raise store.Unavailable("Enable tracing for this workspace before you trace T3.")
    creds = config.load_credentials()
    if not preview and not (creds.get("JUDGMENT_PROJECT_ID") and creds.get("JUDGMENT_API_KEY")):
        raise store.Unavailable("Set the Judgment project ID and API key.")
    return options, creds


@contextlib.contextmanager
def _lock(folder: Path, checkpoint: Path, saved: dict):
    flush._private_state(folder)
    with (folder / "export.lock").open("a") as handle:
        if not flush._try_lock(handle.fileno()):
            raise store.Pending("Another T3 export is active.")
        if checkpoint.exists() and json.loads(checkpoint.read_text()) != saved:
            raise store.Pending("Another watcher updated the T3 trace.")
        yield


def _check_sessions(cwd: Path, turns: list[store.Turn], options: dict, sessions: set[str]) -> None:
    for worktree in {t.worktree for t in turns if t.worktree}:
        if optin.load_project(worktree / ".judgment/tracing.json") != options:
            raise store.Unavailable("A T3 worktree needs the same explicit tracing settings as the project.")
    if any(optin.read_session_mode(cwd, sid, options["sessionDefault"]) != "on" for sid in sessions):
        raise store.Unavailable("Tracing is off for a provider session in this tree.")
    # Native hooks write events before the flusher adds the session to its index.
    state = optin.state_dir()
    for path in (state / "inbox").glob("*.json"):
        try:
            modified = path.stat().st_mtime
            event = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(event, dict):
                raise ValueError("Expected a native event object.")
        except FileNotFoundError:
            continue
        except ValueError:
            # The native flusher discards stale partial writes. A T3 preview must leave them alone.
            if time.time() - modified > flush.PARTIAL_SECONDS:
                continue
            raise store.Pending("A native event is still incomplete.") from None
        if event.get("session_id") in sessions:
            raise store.Unavailable("A native plugin has pending events for a session in this tree.")
    index = state / "index.json"
    if index.exists() and any(key.split("\t")[1] in sessions for key in json.loads(index.read_text()) if key.count("\t") == 2):
        raise store.Unavailable("A native plugin already owns a session in this tree.")


def _read_receipt(path: Path, policy: str, driver: str) -> dict[str, str]:
    if path.is_symlink():
        raise store.Unavailable("A T3 receipt must not be a symbolic link.")
    destination, _, identifiers = path.read_text().partition("\n")
    if destination != policy or (driver == "antigravity" and not identifiers):
        raise store.Unavailable("A turn uses another T3 session, destination, capture policy, or trace format.")
    sent = {}
    for line in identifiers.splitlines():
        span_id, _, version = line.partition(":")
        if not re.fullmatch("[0-9a-f]{16}", span_id):
            raise store.Unavailable("A T3 receipt has an invalid span ID.")
        sent[span_id] = version
    return sent


def _sent_turns(receipts: dict[store.Turn, Path], policy: str) -> dict[store.Turn, dict[str, str]]:
    return {turn: _read_receipt(path, policy, turn.driver) for turn, path in receipts.items() if path.exists()}


def _previous_receipts(folder: Path, policy: str, requested: list) -> tuple[set[str], set[str]]:
    # A worker can request only receipt hashes. Never use a remote path to find local state.
    bindings, published = set(), set()
    for key, name in requested:
        if not re.fullmatch("[0-9a-f]{32}", name) or not re.fullmatch("[0-9a-f]{32}", key):
            raise store.Unavailable("T3 returned an invalid Antigravity binding.")
        path = folder / name
        if not path.is_file():
            raise store.Unavailable("The previous Antigravity binding has no receipt or checkpoint.")
        ids = _read_receipt(path, policy, "antigravity")
        bindings.add(key)
        if not any(ids.values()):
            published.update(ids)
    return bindings, published


def _new_receipts(groups: dict, sent: dict, policy: str, active: bool) -> tuple[dict[store.Turn, str], set[str]]:
    # A later export can add a link even if the first export saw a settled swarm.
    pending = {}
    unchanged = set()
    for turn, body in groups.items():
        previous = sent.get(turn)
        group = export.trace_spans(body)
        ids = {s["spanId"] for s in group}
        # Earlier releases kept only the policy and, for Antigravity, the span IDs.
        legacy = previous is not None and not any(previous.values())
        # A policy-only receipt does not identify the original source tool. Clear its link on the first host update.
        migrate_tools = previous == {} and any(export.field(s, "judgment.link.target_span_id")
                                               or export.field(s, "agent.t3.task_status") for s in group)
        versions = {}
        for span in group:
            key = span["spanId"]
            kind = export.field(span, "judgment.span_kind")
            if previous and key in previous and kind == "agent" and span is not group[-1] and turn.driver == "claudeAgent":
                # Claude moves the task to the resumed turn. Its log cannot restore the earlier stop time or status.
                versions[key] = previous[key]
                unchanged.add(key)
                continue
            recorded = previous is not None and (not previous or key in previous)
            waiting = span.pop("pendingSource", False)
            if waiting and not recorded:
                # Publish the new tool, but wait for its recipient before adding either direction of the link.
                span["attributes"] = [a for a in span["attributes"] if not a["key"].startswith("judgment.link.")]
            version = export.link_version(span) if kind in ("tool", "span", "agent") else ""
            if span is group[-1] and export.uses_legacy_links(previous, span):
                version = "legacy-" + version
            if waiting and recorded:
                # A policy-only receipt cannot prove which span held the link. Refresh it after confirmation.
                marker = "legacy-pending" if version.startswith("legacy-") else "pending"
                versions[key] = previous.get(key, "").removesuffix(":partial") or marker
                unchanged.add(key)
                continue
            versions[key] = version
            if previous and kind == "agent" and ids != previous.keys():
                continue
            if legacy and recorded:
                # Save the sender even when only the incoming message identifies it.
                if (export.field(span, "judgment.link.source_span_id") or export.field(span, "judgment.link.target_span_id")
                        or export.field(span, "agent.t3.sender_agent_id") or (migrate_tools and kind in ("tool", "span"))):
                    continue
                unchanged.add(key)
                continue
            if previous and key in previous:
                if previous[key] and previous[key].removesuffix(":partial") != version:
                    continue
                unchanged.add(key)
        if legacy and ids <= unchanged:
            continue
        if active and versions != previous:
            # Finalize the host once the swarm settles. Keep link versions for late receipts.
            versions[group[-1]["spanId"]] += ":partial"
        if versions != previous:
            lines = [key + (":" + value if value else "") for key, value in versions.items()]
            pending[turn] = "\n".join([policy, *sorted(lines)])
    return pending, unchanged


def _possible_helper_senders(swarm: store.Tree) -> set[str]:
    # ACP can start a helper before T3 records it. Other providers can resume a helper from an earlier turn.
    return {t.thread for t in swarm.turns if t.native_tasks or t.driver == "antigravity"}


def _select_page(groups: dict, swarm: store.Tree, sent: dict, preview: bool, unverified: set[str]) -> tuple[dict, dict, bool, set[str]]:
    hints = {t: export.trace_spans(body)[-1].pop("livePage", None) for t, body in groups.items()}
    if None in hints.values():
        raise store.Unavailable("Use the same live exporter on all machines.")
    # A native helper can own the launch or send. The stored model call cannot change its parent later.
    senders = _possible_helper_senders(swarm)
    unknown = {t.provider_turn for t in swarm.turns if not t.end and t.thread in senders and t.provider_turn}
    # T3 can deliver a message before it binds the new sender session to a provider turn.
    senders.update(t.thread for t in swarm.turns if not t.provider_turn)
    # An incoming message identifies a thread. After a session change, only the send identifies its conversation.
    senders.update(thread for thread, sessions in export.sender_sessions(swarm).items() if len(sessions) > 1)
    openings = set()
    launches = set()
    messages = {turn for turn in swarm.turns if turn.awaiting_sender}
    for link, recipients, arrival in export.deliveries(swarm):
        if link.awaiting_recipient:
            messages.update(recipients)
            continue
        if arrival and link.transport != "steered":
            openings.add((arrival.thread, arrival.run, arrival.opening_message))
        if not link.provider_turn or link.awaiting_task or link.provider_turn in unknown or export.delivery_id(link) in unverified:
            if not link.message:
                launches.add(link.child)
            elif link.transport != "steered":
                messages.update(recipients)
    accepted = {}
    deferred = {}
    more = False
    waiting = set()
    blocked_sessions = set()
    for turn, hint in hints.items():
        opening = (turn.thread, turn.run, turn.opening_message)
        # A later request can replay the held message. Keep that conversation in order.
        # A helper that starts later cannot withdraw a delivery we have already exported.
        if turn not in sent and (turn.session in blocked_sessions or turn.thread in launches or turn in messages
                                 or (turn.sender_thread in senders and opening not in openings)):
            blocked_sessions.add(turn.session)
            waiting.add(export.binding(turn))
            if not preview:
                deferred[turn] = export.trace_spans(groups.pop(turn))
                continue
        if hint["deferred"]:
            deferred[turn] = export.trace_spans(groups.pop(turn))
            more = True
            continue
        root = export.trace_spans(groups[turn])[-1]
        machine = export.field(root, "agent.t3.environment_id")
        accepted.setdefault(machine, {})[export.binding(turn)] = hint["exact"]
    return accepted, deferred, more, waiting


def _antigravity_bindings(turns: list[store.Turn]):
    for turn in turns:
        if turn.driver == "antigravity" and turn.provider_turn and turn.session and turn.native_turn:
            yield turn, export.binding(turn)


def _remember_sessions(checkpoint: Path, saved: dict, groups: dict, policy: str, environment: str, swarm: store.Tree) -> None:
    # A session can change while its sender is open or before Judgment acknowledges the first upload.
    verified = {machine: set(keys) for machine, keys in saved.get("verified", {}).items()}
    # A helper that appears later in this same turn cannot claim a delivery we saw before it existed.
    senders = _possible_helper_senders(swarm)
    primary = {t.provider_turn: t for t in swarm.turns if not t.end and t.provider_turn and t.session and t.thread not in senders}
    if primary:
        for link, _, arrival in export.deliveries(swarm):
            sender = primary.get(link.provider_turn)
            if sender and arrival in groups and not link.native_sender and not link.awaiting_task:
                machine = spans._ident(32, "t3-environment", swarm.machines.get(sender.thread, environment))
                verified.setdefault(machine, set()).add(export.primary_delivery(sender, export.delivery_id(link)))
    for turn, binding in _antigravity_bindings(swarm.turns):
        if turn.previous_session and turn not in groups:
            continue
        # A restart can replace the session before the first turn closes. Save its verified identity without reading the log.
        machine = spans._ident(32, "t3-environment", swarm.machines.get(turn.thread, environment))
        bindings = verified.setdefault(machine, set())
        bindings.add(binding)
        if turn in groups:
            root = export.trace_spans(groups[turn])[-1]
            # Keep the ACP step ID if T3 confirms its own tool ID after the first upload.
            bindings.update(key for key, match in root.get("nativeReceipts", {}).items() if match)
    keys = {machine: sorted(values) for machine, values in verified.items()}
    if keys != saved.get("verified", {}):
        saved.update(verified=keys, policy=policy)
        flush._private_write(checkpoint, json.dumps(saved))


def _progress(session: str, swarm: store.Tree, groups: dict, sent: dict, waiting: set[str], environment: str) -> dict:
    """Report native call coverage without prompts. A receipt does not prove conversation storage."""
    trace = spans._ident(32, "t3-trace", session)
    host = spans._ident(16, trace, "host")
    span_ids = [host] if groups else []
    graph = [f"{host}:::\n"] if groups else []
    links = 0
    conversations = {}
    for turn, body in groups.items():
        group = export.trace_spans(body)
        for span in group:
            span_ids.append(span["spanId"])
            target = export.field(span, "judgment.link.target_span_id")
            links += bool(target)
            parent = host if span is group[-1] else span["parentSpanId"]
            source = export.field(span, "judgment.link.source_span_id")
            graph.append(f"{span['spanId']}:{parent}:{target}:{source}\n")
            if export.field(span, "judgment.span_kind") != "llm":
                continue
            conversation = export.field(span, "gen_ai.conversation.id")
            row = conversations.setdefault(conversation, {
                "driver": turn.driver, "thread": export.field(group[-1], "agent.t3.thread_id"),
                "machine": export.field(group[-1], "agent.t3.environment_id"), "calls": [], "accepted": 0,
            })
            row["calls"].append(span["spanId"])
            if turn in sent and (not sent[turn] or span["spanId"] in sent[turn]):
                row["accepted"] += 1
    for row in conversations.values():
        ids = sorted(row["calls"])
        row["calls"] = len(ids)
        row["span_ids_sha256"] = hashlib.sha256("".join(ids).encode("ascii")).hexdigest()
    active, held = [], []
    for turn in swarm.turns:
        if turn.end and export.binding(turn) not in waiting:
            continue
        row = {
            "driver": turn.driver, "thread": spans._ident(32, "t3-thread", turn.thread),
            "machine": spans._ident(32, "t3-environment", swarm.machines.get(turn.thread, environment)),
            "run": spans._ident(32, "t3-run", turn.run), "status": turn.status, "started_at": turn.start,
            "tools": turn.tool_count, "failed_tools": turn.failed_tools, "last_tool_at": turn.last_tool_at,
        }
        (held if turn.end else active).append(row)
    return {"trace_id": trace, "session_id": session, "spans": len(span_ids), "links": links,
            "span_ids_sha256": hashlib.sha256("".join(sorted(span_ids)).encode("ascii")).hexdigest(),
            "graph_sha256": hashlib.sha256("".join(sorted(graph)).encode("ascii")).hexdigest(),
            "completed_turns": len(groups), "awaiting_sender": len(held), "held_turns": held,
            "active_tasks": swarm.active_tasks, "open_turns": active,
            "conversations": conversations}


def _read(db, project: str, root: str, source: store.Origin | None = None, *, live: bool = False) -> store.Tree:
    db.execute("BEGIN")
    try:
        return store.tree(db, project, root, source, live=live)
    finally:
        db.rollback()


def _receipt(folder: Path, turn: store.Turn) -> Path:
    return folder / spans._ident(32, turn.driver, turn.session, turn.native_turn)


def _reserve_revision(path: Path, saved: dict, group: list[dict], size: int) -> int:
    # A lost acknowledgment can leave an older task status in Judgment. Only identical updates can reuse a revision.
    updates = [span for span in group if export.field(span, "judgment.span_kind") in ("agent", "tool", "span")]
    digest = hashlib.sha256()
    for span in updates:
        digest.update(json.dumps(span, sort_keys=True).encode())
    attempt = digest.hexdigest()
    # The page index can be rebuilt. Keep the last attempted revision with the durable export state.
    previous = json.loads(path.read_text()) if path.exists() else saved
    revision = max(previous.get("revision", 0), saved.get("revision", 0))
    if previous.get("attempt") != attempt:
        # Older releases use the span count.
        revision = max(size, revision + 1)
        flush._private_write(path, json.dumps(dict(revision=revision, attempt=attempt, policy=saved.get("policy"),
                                                  verified=saved.get("verified", {}))))
    for span in updates:
        span["attributes"].append(spans._attr("judgment.update_id", revision))
    return revision


def _rules(options: dict) -> str:
    return spans._ident(32, "t3-rules", json.dumps([options, redact.rules()], sort_keys=True))


def _policy(session: str, options: dict, creds: dict) -> str:
    return spans._ident(32, "thread-trace", session, json.dumps(options, sort_keys=True), creds["JUDGMENT_API_URL"],
                        creds.get("JUDGMENT_ORG_ID", ""), creds.get("JUDGMENT_PROJECT_ID", ""))


def _fragments(home: Path, data: dict) -> dict:
    cwd = Path(data["project"]).resolve()
    if (home / "userdata/environment-id").read_text().strip() != data["environment"]:
        raise store.Unavailable("The configured host has the wrong T3 environment ID.")
    options, creds = _settings(cwd, True)
    if _rules(options) != data["rules"] or optin.load_project(cwd / ".judgment/tracing.json") != options:
        raise store.Unavailable("The remote project needs the same explicit tracing settings.")
    if creds.get("JUDGMENT_PROJECT_ID") and _policy(data["session"], options, creds) != data["policy"]:
        raise store.Unavailable("The remote exporter uses another Judgment project.")
    sources = {root: store.Origin(**source) for root, source in data["sources"].items()}
    live = data.get("live", False)
    page = export.LivePage(data["accepted"], data["summary"], refresh=frozenset(data["refresh"]),
                           held=frozenset(data["held"])) if live else None
    with contextlib.closing(store.connect(home)) as db:
        project = store.project_id(db, cwd)
        trees = {root: _read(db, project, root, source, live=live) for root, source in sources.items()}
        turns = [turn for tree in trees.values() for turn in tree.turns]
        folder = optin.state_dir() / "t3"
        _sent_turns({turn: _receipt(folder, turn) for turn in turns if turn.end}, data["policy"])
        sessions = store.session_ids(turns)
        _check_sessions(cwd, turns, options, sessions)
        verified = frozenset(data.get("verified", ()))
        # The coordinator holds the original receipts. Request proof before opening an old ACP transcript.
        missing = export.unverified_sessions(turns, verified, page)
        if missing:
            return {"previousReceipts": [(export.binding(t), _receipt(folder, t).name) for t in missing]}
        result = {}
        for root, tree in trees.items():
            groups, logs = export.build(home, cwd, data["session"], tree.turns, tree.links + tree.outgoing,
                                        options, creds, "", data["environment"],
                                        page=page, verified=verified,
                                        published=frozenset(data.get("published", ())))
            sessions.update(logs)
            result[root] = remote.encode(tree, groups)
        if any(_read(db, project, root, source, live=live) != trees[root] for root, source in sources.items()):
            raise store.SnapshotChanged("A remote T3 thread changed during export.")
    if _settings(cwd, True) != (options, creds):
        raise store.Unavailable("The remote settings changed during export.")
    _check_sessions(cwd, turns, options, sessions)
    return result


def collect(db, home: Path, cwd: Path, project: str, root: str, preview: bool, watched: dict | None = None,
            hosts: dict[str, remote.Host] | None = None, live: bool = False) -> int:
    total = 0
    restored: dict[str, set[str]] = {}
    while True:
        plan = export.LivePage({}, preview) if live else None
        count = None
        while count is None:
            count, more = _collect_page(db, home, cwd, project, root, preview, watched, hosts, plan, restored)
        total += count
        if not more or watched is not None:
            return total


def _collect_page(db, home, cwd, project, root, preview, watched, hosts, plan: export.LivePage | None,
                  restored: dict[str, set[str]]) -> tuple[int | None, bool]:
    """Return the number of uploaded turns, or None to rebuild this page with the revised plan."""
    live = plan is not None
    options, creds = _settings(cwd, preview)
    environment = (home / "userdata/environment-id").read_text().strip()
    if not environment:
        raise store.Unavailable("The T3 environment has no ID.")
    if root.startswith("t3-thread://"):
        prefix = f"t3-thread://v2/{environment}/"
        if not root.startswith(prefix):
            raise store.InvalidRoot("Select a thread from this local T3 environment.")
        root = root[len(prefix):]
    tree = _read(db, project, root, live=live)
    turns = [t for t in tree.turns if t.end]
    distributed = any(link.environment for link in tree.links)
    if distributed and not hosts:
        raise store.Unavailable("This T3 thread has remote children. Configure --remote for each machine.")

    session = spans._ident(32, "t3", environment, project, root)
    policy = _policy(session, options, creds)
    folder = optin.state_dir() / "t3"
    # Key receipts by native identity so an overlapping subtree cannot claim the same turn.
    receipts = {turn: _receipt(folder, turn) for turn in turns}
    _sent_turns(receipts, policy)
    # A cancellation or a new launch can change links without a new completed turn.
    generation = hash((tuple(tree.turns), tuple(tree.links), tuple(tree.outgoing),
                       tuple(tree.incoming), tuple(tree.stopped), tuple(tree.attachment_tasks), tree.active_tasks))
    if not preview and not (plan and (plan.accepted or plan.refresh or plan.held)):
        if not distributed and not turns and not any(t.driver == "antigravity" for t in tree.turns):
            return 0, False
        # A remote worker or Antigravity can wake without a new turn on the parent machine.
        if watched and root in watched:
            checked, paths, prior = watched[root]
            # ACP can append a reply within the same file timestamp as an earlier read.
            recheck = distributed or any(t.driver == "antigravity" for t in turns)
            due = recheck and time.time_ns() - checked >= remote.RECHECK_SECONDS * 10**9
            if prior == generation and not due:
                try:
                    if all(path.stat().st_mtime_ns < checked for path in paths):
                        return 0, False
                except FileNotFoundError:
                    # Codex can move a rollout to archived_sessions between checks.
                    watched.pop(root)
    started = time.time_ns()
    checkpoint = folder / "checkpoints" / session
    reservation = folder / "revisions" / session
    source = checkpoint if checkpoint.exists() else reservation
    saved = json.loads(source.read_text()) if source.exists() else {}
    summary = live and preview
    index = saved if saved.get("policy") == policy else {}

    def verified(machine: str) -> list[str]:
        return index.get("verified", {}).get(spans._ident(32, "t3-environment", machine), [])

    def page_for(machine: str) -> export.LivePage | None:
        if not plan:
            return None
        key = spans._ident(32, "t3-environment", machine)
        return replace(plan, coordinator=root, accepted={**plan.accepted, **index.get("turns", {}).get(key, {})})

    sessions = store.session_ids(tree.turns)
    _check_sessions(cwd, tree.turns, options, sessions)
    swarm = tree
    children = {}
    if distributed:
        # An SSH outage can outlast a local ACP session. Save only the current binding after consent checks.
        # The first revision can have no policy or bindings if the checkpoint is missing.
        unbound = source == reservation and saved.get("policy") is None and not saved.get("verified")
        if live and not preview and (unbound or saved.get("policy") == policy):
            known = set(verified(environment))
            if any(key not in known and not t.previous_session for t, key in _antigravity_bindings(tree.turns)):
                with _lock(folder, checkpoint, saved):
                    _remember_sessions(checkpoint, saved, {}, policy, environment, tree)

        def read(target: str, sources: dict[str, store.Origin]):
            page = page_for(target)
            data = dict(environment=target, sources={k: asdict(v) for k, v in sources.items()}, rules=_rules(options),
                        policy=policy, session=session, live=live, summary=summary, verified=verified(target))
            if target in restored:
                data["published"] = sorted(restored[target])
            if page:
                data.update(accepted=page.accepted, refresh=sorted(page.refresh), held=sorted(page.held))

            def request():
                if target == environment:
                    return _fragments(home, dict(data, project=str(cwd)))
                if target in hosts:
                    return remote.request(hosts[target], data)
                raise store.Unavailable("A T3 child belongs to an environment without a --remote entry.")

            reply = request()
            if isinstance(reply.get("previousReceipts"), list):
                bindings, published = _previous_receipts(folder, policy, reply["previousReceipts"])
                restored.setdefault(target, set()).update(published)
                data.update(verified=sorted(bindings.union(data["verified"])), published=sorted(restored[target]))
                reply = request()
                if isinstance(reply.get("previousReceipts"), list):
                    raise store.SnapshotChanged("The remote Antigravity bindings changed during export.")
            return {child: remote.decode(part, child, session, live=live) for child, part in reply.items()}

        try:
            children, swarm = remote.assemble(environment, tree, read)
        except store.Pending as error:
            if live and isinstance(error, store.SnapshotChanged):
                raise
            # A remote agent can delegate back to this machine. Its active child delays the full swarm.
            raise store.Unavailable(str(error)) from None
        remote.protect(children, options, creds)
        receipts.update({turn: _receipt(folder, turn) for turn in children})

    if not live and any(link.awaiting_task for link in swarm.links):
        raise store.Unavailable("T3 has not confirmed the run for the attachment task.")
    if not live and any(link.message and not link.provider_turn for link in swarm.links):
        raise store.Pending("T3 has not assigned the send to a provider turn yet.")
    if not live and any(link.awaiting_recipient for link in swarm.links):
        raise store.Pending("T3 has not confirmed the recipient of the send yet.")
    if not live and any(t.awaiting_sender for t in swarm.turns):
        raise store.Pending("T3 has not confirmed the sender of a restarted attempt yet.")

    # SSH can take time. Keep the upload lock free and check ownership again after collection.
    with contextlib.nullcontext() if preview else _lock(folder, checkpoint, saved):
        sent = _sent_turns(receipts, policy)
        # The previous exporter stored Antigravity span IDs without link versions.
        # Only the original machine can match those IDs to its ACP steps.
        # A delegation back to this machine also produces a fragment before we read its receipts.
        retry = False
        for turn, ids in sent.items():
            if turn.driver == "antigravity" and not any(ids.values()):
                if turn in children and ids.keys() <= {s["spanId"] for s in export.trace_spans(children[turn])}:
                    continue
                machine = swarm.machines.get(turn.thread, environment)
                published = restored.setdefault(machine, set())
                if not ids.keys() <= published:
                    published.update(ids)
                    retry |= turn in children
        if retry:
            return None, True
        label = folder / "users" / session
        user = label.read_text() if label.exists() else export.customer_user(creds)
        bindings = set(verified(environment))
        bindings.update(export.binding(turn) for turn in sent if turn.previous_session)
        groups, logs = export.build(home, cwd, session, tree.turns, tree.links + tree.outgoing,
                                    options, creds, user, environment,
                                    page=page_for(environment), verified=frozenset(bindings),
                                    published=frozenset(restored.get(environment, ())))
        sessions.update(logs)
        # New text in an open turn cannot change a closed Codex or Claude turn. ACP can append late replies.
        open_logs = set()
        for turn in tree.turns:
            if not turn.end and turn.driver != "antigravity":
                open_logs.add(turn.session)
                open_logs.update(agent.ref.rsplit(":", 1)[-1] for agent in turn.agents if not agent.end)
        watch_paths = tuple(path for key, path in logs.items() if key not in open_logs)
        if (distributed or live) and _read(db, project, root, live=live) != tree:
            raise store.SnapshotChanged("The T3 swarm changed during export.")
        if distributed:
            if groups:
                user = export.field(export.trace_spans(next(iter(groups.values())))[-1], "judgment.customer_user_id")
            elif not label.exists():
                secrets = redact.env_secrets(api_key=creds.get("JUDGMENT_API_KEY", ""))
                user = redact.redact_event({"customer_user_id": user}, redact.ruleset(options), secrets).get("customer_user_id", "")
            for body in children.values():
                spans._stamp_session(export.trace_spans(body), session, user, None)
            groups.update(children)
        if not preview:
            if saved.get("policy") != policy:
                saved.pop("verified", None)
                saved.pop("turns", None)
            _remember_sessions(checkpoint, saved, groups, policy, environment, swarm)
        if plan and not preview:
            # A prior export can leave receipts beyond this page without an index. Recover their links
            # and replay rules before any new upload. A receipt alone cannot prove exact history.
            recover = {export.binding(t) for t in sent
                       if export.trace_spans(groups[t])[-1].get("livePage", {}).get("deferred")}
            if recover.intersection(plan.accepted):
                raise store.Unavailable("The T3 exporter did not restore an accepted turn.")
            if recover:
                plan.accepted.update(dict.fromkeys(recover, False))
                return None, True
        unverified = {key for body in groups.values()
                      for key, match in export.trace_spans(body)[-1].get("nativeReceipts", {}).items() if match is None}
        # A canceled send or a launch without a child has no delivery to attribute.
        if not live and unverified and any(
            export.delivery_id(link) in unverified
            for link, children, _ in export.deliveries(swarm)
            if link.received_run or (not link.message and children)
        ):
            raise store.Unavailable("T3 cannot confirm which native helper issued this request.")
        accepted, deferred, more, waiting = _select_page(groups, swarm, sent, summary, unverified) if live else ({}, {}, False, set())
        pending_links = export.connect(groups, swarm, deferred, sent)
        if summary:
            report = _progress(session, swarm, groups, sent, waiting, environment)
            report["awaiting_link"] = pending_links
            print(json.dumps(report, sort_keys=True))
            return len(groups), False
        if preview:
            sent.clear()
        active = bool(more or waiting or pending_links or swarm.active_tasks or any(not t.end for t in swarm.turns))
        pending, unchanged = _new_receipts(groups, sent, policy, active)
        # A link update or late reply needs the original fields and redaction audit. Rebuild only those turns.
        missing = {export.binding(t) for t in pending if t in sent and
                   any(s.get("summaryOnly") and s["spanId"] not in unchanged for s in export.trace_spans(groups[t]))}
        if plan and missing - plan.refresh:
            plan.refresh |= missing
            return None, True
        if not pending:
            if plan and more and waiting - plan.held:
                # A held recipient can fill the page before an unrelated worker gets a slot.
                plan.held |= waiting
                return None, True
            if live and not preview and accepted and accepted != saved.get("turns"):
                # Rebuild the index from receipts even if another worker must wait for its sender.
                flush._private_write(checkpoint, json.dumps(dict(saved, turns=accepted, policy=policy)))
            if not more and watched is not None:
                watched[root] = started, watch_paths, generation
            return 0, more
        conversations = {
            export.field(s, "gen_ai.conversation.id")
            for body in groups.values() for s in export.trace_spans(body)
            if export.field(s, "judgment.span_kind") == "llm"
        }
        payload = export.thread_trace(groups, set(pending), unchanged, coordinator=root, active=active,
                                      environment=options["environment"])
        group = export.trace_spans(payload)
        calls = sum(export.field(s, "judgment.span_kind") == "llm" for s in group)
        if _settings(cwd, preview) != (options, creds):
            raise store.Unavailable("The Judgment settings changed during this export.")
        _check_sessions(cwd, tree.turns, options, sessions)
        if not preview:
            if not label.exists():
                flush._private_write(label, export.field(group[-1], "judgment.customer_user_id"))
            size = sum(len(export.trace_spans(body)) for body in groups.values())
            revision = _reserve_revision(reservation, saved, group, size)
            _send(folder, payload, creds)
            for turn, record in pending.items():
                flush._private_write(receipts[turn], record)
            # The checkpoint keeps verified bindings. Only the per-turn receipts authorize omissions.
            flush._private_write(checkpoint, json.dumps(dict(revision=revision, turns=accepted, policy=policy,
                                                            verified=saved.get("verified", {}))))
            if not more and watched is not None:
                watched[root] = started, watch_paths, generation
        verb = "Preview" if preview else "Sent"
        drivers = ", ".join(sorted({turn.driver for turn in pending}))
        print(f"{verb} {drivers} · model calls {calls} · conversations in trace {len(conversations)} · "
              f"trace {group[-1]['traceId']} · session {session}", flush=True)
        return len(pending), more


def _database_locked(error: sqlite3.OperationalError) -> bool:
    code = getattr(error, "sqlite_errorcode", None)
    if code is None:  # Python 3.9 and 3.10 do not expose SQLite error codes.
        return str(error) in ("database is locked", "database table is locked")
    return code & 0xFF in (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED)


def main() -> int:
    parser = argparse.ArgumentParser(prog="judgment-trace t3", description=__doc__)
    parser.add_argument("--thread", help="Select a local top-level thread by ID or link. Include its delegated children.")
    parser.add_argument("--follow", action="store_true", help="Watch this thread or start with new workspace threads.")
    parser.add_argument("--live", action="store_true", help="Export completed turns while other T3 runs remain active.")
    parser.add_argument("--dry-run", action="store_true", help="Check the selected tree without uploads to Judgment.")
    parser.add_argument("--remote", action="append", default=[], metavar="ENVIRONMENT=SSH_ALIAS:/project",
                        help="Read remote children from this trusted T3 environment through SSH.")
    parser.add_argument("--fragment", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    home = Path(os.environ.get("T3CODE_HOME") or Path.home() / ".t3")
    if args.fragment:
        try:
            print(json.dumps(_fragments(home, json.load(sys.stdin)), separators=(",", ":")))
        except store.Unavailable as error:
            print(json.dumps({"error": str(error), "changed": isinstance(error, store.SnapshotChanged)}))
        except _LOCAL_ERRORS as error:
            print(json.dumps({"error": f"Cannot read T3 data ({type(error).__name__})."}))
        return 0
    hosts = remote.hosts(args.remote)
    if not args.thread and not args.follow:
        parser.error("Select --thread ID or --follow.")
    if args.dry_run and args.follow:
        parser.error("Use --dry-run with --thread only.")
    since = datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")
    cwd = Path.cwd().resolve()
    settings = _settings(cwd, args.dry_run)
    with contextlib.closing(store.connect(home)) as db:
        if not args.follow:
            project = store.project_id(db, cwd)
            count = collect(db, home, cwd, project, args.thread, args.dry_run, hosts=hosts, live=args.live)
            if not count and not (args.dry_run and args.live):
                print("No new turns.")
            return 0
        project = None
        locked = False
        deferrals = {}
        rejected = set()
        watched = {}
        while True:
            if _settings(cwd, False) != settings:
                raise store.Unavailable("The Judgment settings changed. Restart the T3 command.")
            try:
                if project is None:
                    project = store.project_id(db, cwd)
                    print("Watching T3 Code. Press Ctrl+C to stop.", flush=True)
                threads = [args.thread] if args.thread else store.roots(db, project, since)
            except sqlite3.OperationalError as error:
                if not _database_locked(error):
                    raise
                if not locked:
                    print("The T3 database is locked. The watcher will retry.", file=sys.stderr, flush=True)
                locked = True
                time.sleep(3)
                continue
            locked = False
            for thread in threads:
                previous, retry_at = deferrals.get(thread, (None, 0))
                if thread in rejected or time.monotonic() < retry_at:
                    continue
                try:
                    collect(db, home, cwd, project, thread, False, watched, hosts, args.live)
                    deferrals.pop(thread, None)
                except store.Pending as error:
                    if args.live and previous != str(error):
                        print(f"T3 export deferred. {error}", file=sys.stderr, flush=True)
                        deferrals[thread] = (str(error), 0)
                    continue
                except _RejectedBatch as error:
                    if args.thread:
                        raise
                    rejected.add(thread)
                    print(f"{error} The watcher skipped thread {thread!r}. Retry with --thread.", file=sys.stderr, flush=True)
                except (store.Unavailable, *_LOCAL_ERRORS) as error:
                    if args.thread and isinstance(error, store.InvalidRoot):
                        raise
                    reason = str(error) if isinstance(error, store.Unavailable) else type(error).__name__
                    if previous != reason:
                        print(f"T3 export deferred. {reason}", file=sys.stderr, flush=True)
                    # A retry reads the entire swarm, including the machines that already replied.
                    retry_at = time.monotonic() + remote.RECHECK_SECONDS if hosts else 0
                    deferrals[thread] = (reason, retry_at)
            time.sleep(3)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(0)
    except store.Unavailable as error:
        sys.exit(str(error))
    except _LOCAL_ERRORS as error:
        sys.exit(f"Cannot read local T3 data or send the trace ({type(error).__name__}).")
