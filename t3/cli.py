"""Trace a T3 Code thread and its local and remote children in one Judgment trace."""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import sqlite3
import sys
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

from judgment_core import config, flush, optin, redact, spans
from t3 import export, remote, store

_LOCAL_ERRORS = (sqlite3.Error, OSError, ValueError, TypeError, LookupError, AttributeError, RecursionError)


class _SpanTooLarge(store.Unavailable):
    """The server rejected a batch that cannot be split further."""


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
    batches = flush._batches([_wire_span(span) for span in export.trace_spans(payload)])
    while batches:
        batch = batches.pop(0)
        status = flush._post_retrying(folder, url, flush._body(payload, batch), headers)
        if status == 413:
            if len(batch) == 1:
                raise _SpanTooLarge("Judgment rejected a single span (HTTP 413). Check the request size before you retry.")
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
def _lock(folder: Path):
    flush._private_state(folder)
    with (folder / "export.lock").open("a") as handle:
        if not flush._try_lock(handle.fileno()):
            raise store.Pending("Another T3 export is active.")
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


def _sent_turns(receipts: dict[store.Turn, Path], policy: str) -> dict[store.Turn, set[str]]:
    sent = {}
    for turn, path in receipts.items():
        if path.exists():
            destination, _, identifiers = path.read_text().partition("\n")
            if destination != policy or (turn.driver == "antigravity" and not identifiers):
                raise store.Unavailable("A turn uses another T3 session, destination, capture policy, or trace format.")
            sent[turn] = set(identifiers.splitlines())
    return sent


def _new_receipts(groups: dict, sent: dict, policy: str) -> dict[store.Turn, str]:
    # Antigravity can append calls after the T3 turn closes. Keep span IDs, never transcript text.
    pending = {}
    for turn, body in groups.items():
        if turn.driver != "antigravity":
            if turn not in sent:
                pending[turn] = policy
            continue
        ids = {s["spanId"] for s in export.trace_spans(body)}
        previous = sent.get(turn, set())
        if not previous <= ids:
            raise store.Unavailable("An exported Antigravity turn lost a recorded span.")
        if ids != previous:
            pending[turn] = "\n".join([policy, *sorted(ids)])
    return pending


def _read(db, project: str, root: str, source: store.Origin | None = None) -> store.Tree:
    db.execute("BEGIN")
    try:
        return store.tree(db, project, root, source)
    finally:
        db.rollback()


def _receipt(folder: Path, turn: store.Turn) -> Path:
    return folder / spans._ident(32, turn.driver, turn.session, turn.native_turn)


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
    with contextlib.closing(store.connect(home)) as db:
        project = store.project_id(db, cwd)
        trees = {root: _read(db, project, root, source) for root, source in sources.items()}
        turns = [turn for tree in trees.values() for turn in tree.turns]
        folder = optin.state_dir() / "t3"
        _sent_turns({turn: _receipt(folder, turn) for turn in turns}, data["policy"])
        sessions = store.session_ids(turns)
        _check_sessions(cwd, turns, options, sessions)
        result = {}
        for root, tree in trees.items():
            groups, logs = export.build(home, cwd, data["session"], tree.turns, tree.links + tree.outgoing,
                                        options, creds, "", data["environment"])
            sessions.update(logs)
            result[root] = remote.encode(tree, groups)
        if any(_read(db, project, root, source) != trees[root] for root, source in sources.items()):
            raise store.Pending("A remote T3 thread changed during export.")
    if _settings(cwd, True) != (options, creds):
        raise store.Unavailable("The remote settings changed during export.")
    _check_sessions(cwd, turns, options, sessions)
    return result


def collect(db, home: Path, cwd: Path, project: str, root: str, preview: bool, watched: dict | None = None,
            hosts: dict[str, remote.Host] | None = None) -> int:
    options, creds = _settings(cwd, preview)
    environment = (home / "userdata/environment-id").read_text().strip()
    if not environment:
        raise store.Unavailable("The T3 environment has no ID.")
    if root.startswith("t3-thread://"):
        prefix = f"t3-thread://v2/{environment}/"
        if not root.startswith(prefix):
            raise store.InvalidRoot("Select a thread from this local T3 environment.")
        root = root[len(prefix):]
    tree = _read(db, project, root)
    turns = tree.turns
    distributed = any(link.environment for link in tree.links)
    if distributed and not hosts:
        raise store.Unavailable("This T3 thread has remote children. Configure --remote for each machine.")

    session = spans._ident(32, "t3", environment, project, root)
    policy = _policy(session, options, creds)
    folder = optin.state_dir() / "t3"
    # Key receipts by native identity so an overlapping subtree cannot claim the same turn.
    receipts = {turn: _receipt(folder, turn) for turn in turns}
    sent = _sent_turns(receipts, policy)
    if not preview and len(sent) == len(turns):
        if not distributed and not any(sent.values()):
            return 0
        # A remote worker or Antigravity can wake without a new turn on the parent machine.
        if watched and root in watched:
            checked, paths = watched[root]
            due = distributed and time.time_ns() - checked >= remote.RECHECK_SECONDS * 10**9
            if not due and all(path.stat().st_mtime_ns < checked for path in paths):
                return 0
    started = time.time_ns()
    sessions = store.session_ids(turns)
    _check_sessions(cwd, turns, options, sessions)
    links = tree.links
    children = {}
    if distributed:
        def read(target: str, sources: dict[str, store.Origin]):
            data = dict(environment=target, sources={k: asdict(v) for k, v in sources.items()}, rules=_rules(options),
                        policy=policy, session=session)
            if target == environment:
                reply = _fragments(home, dict(data, project=str(cwd)))
            elif target in hosts:
                reply = remote.request(hosts[target], data)
            else:
                raise store.Unavailable("A T3 child belongs to an environment without a --remote entry.")
            return {child: remote.decode(part, child, session) for child, part in reply.items()}

        try:
            children, links = remote.assemble(environment, tree, read)
        except store.Pending as error:
            # A remote agent can delegate back to this machine. Its active child delays the full swarm.
            raise store.Unavailable(str(error)) from None
        remote.protect(children, options, creds)
        receipts.update({turn: _receipt(folder, turn) for turn in children})

    # SSH can take time. Keep the upload lock free and check ownership again after collection.
    with contextlib.nullcontext() if preview else _lock(folder):
        sent = _sent_turns(receipts, policy)
        if preview:
            sent.clear()
        label = folder / "users" / session
        user = label.read_text() if label.exists() else export.customer_user(creds)
        groups, logs = export.build(home, cwd, session, turns, tree.links + tree.outgoing,
                                    options, creds, user, environment if distributed else "")
        sessions.update(logs)
        if distributed:
            if _read(db, project, root) != tree:
                raise store.Pending("The T3 swarm changed during export.")
            user = export.field(export.trace_spans(next(iter(groups.values())))[-1], "judgment.customer_user_id")
            for body in children.values():
                spans._stamp_session(export.trace_spans(body), session, user, None)
            groups.update(children)
        export.connect(groups, links)
        pending = _new_receipts(groups, sent, policy)
        if not pending:
            if watched is not None:
                watched[root] = started, tuple(logs.values())
            return 0
        conversations = {
            export.field(s, "gen_ai.conversation.id")
            for body in groups.values() for s in export.trace_spans(body)
            if export.field(s, "judgment.span_kind") == "llm"
        }
        payload = export.thread_trace(groups, set(pending), set().union(*sent.values()))
        group = export.trace_spans(payload)
        calls = sum(export.field(s, "judgment.span_kind") == "llm" for s in group)
        if _settings(cwd, preview) != (options, creds):
            raise store.Unavailable("The Judgment settings changed during this export.")
        _check_sessions(cwd, turns, options, sessions)
        if not preview:
            if not label.exists():
                flush._private_write(label, export.field(group[-1], "judgment.customer_user_id"))
            _send(folder, payload, creds)
            for turn, record in pending.items():
                flush._private_write(receipts[turn], record)
            if watched is not None and (logs or distributed):
                watched[root] = started, tuple(logs.values())
        verb = "Preview" if preview else "Sent"
        drivers = ", ".join(sorted({turn.driver for turn in pending}))
        print(f"{verb} {drivers} · model calls {calls} · conversations in trace {len(conversations)} · "
              f"trace {group[-1]['traceId']} · session {session}", flush=True)
        return len(pending)


def _database_locked(error: sqlite3.OperationalError) -> bool:
    code = getattr(error, "sqlite_errorcode", None)
    if code is None:  # Python 3.9 and 3.10 do not expose SQLite error codes.
        return str(error) in ("database is locked", "database table is locked")
    return code & 0xFF in (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED)


def main() -> int:
    parser = argparse.ArgumentParser(prog="judgment-trace t3", description=__doc__)
    parser.add_argument("--thread", help="Select a local top-level thread by ID or link. Include its delegated children.")
    parser.add_argument("--follow", action="store_true", help="Watch this thread or start with new workspace threads.")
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
            print(json.dumps({"error": str(error)}))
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
            if not collect(db, home, cwd, project, args.thread, args.dry_run, hosts=hosts):
                print("No new turns.")
            return 0
        project = None
        locked = False
        deferrals = {}
        oversized = set()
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
                if thread in oversized or time.monotonic() < retry_at:
                    continue
                try:
                    collect(db, home, cwd, project, thread, False, watched, hosts)
                    deferrals.pop(thread, None)
                except store.Pending:
                    continue
                except _SpanTooLarge as error:
                    if args.thread:
                        raise
                    oversized.add(thread)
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
