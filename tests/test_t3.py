"""Exercise the T3 command against small local projections and real provider log formats."""

from __future__ import annotations

import hashlib
import http.client
import io
import json
import os
import sqlite3
import subprocess
import unittest
from contextlib import ExitStack
from functools import partial
from pathlib import Path
from unittest import mock
from urllib.error import HTTPError

from fake_sink import Sink, attrs, roots
from support import REPO, SECRETS, Sandbox, claude_transcript, iso
from t3 import cli

PREFIX = "orchestration_v2_projection_"
START = 1767225600000
END = iso(START + 6000)


def agents(spans: list[dict]) -> list[dict]:
    return [span for span in spans if attrs(span)["judgment.span_kind"] == "agent"]


def stored_graph(sink: Sink) -> str:
    latest = {s["spanId"]: s for s in sink.spans()}
    rows = []
    for span in latest.values():
        target = attrs(span).get("judgment.link.target_span_id", "")
        source = attrs(span).get("judgment.link.source_span_id", "")
        rows.append(f"{span['spanId']}:{span.get('parentSpanId', '')}:{target}:{source}\n")
    return hashlib.sha256("".join(sorted(rows)).encode("ascii")).hexdigest()


def write_log(path: Path, rows: list[dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


def append_steps(log, stamp, *steps):
    rows = [json.loads(line) for line in log.read_text().splitlines()]
    for step in steps:
        rows.append(dict(step, step_index=len(rows), created_at=stamp))
    write_log(log, rows)


def request(content):
    return {"type": "USER_INPUT", "source": "USER_EXPLICIT", "content": content}


def response(content, *calls):
    return {"type": "PLANNER_RESPONSE", "source": "MODEL", "model": "gemini-4-carbon-high",
            "content": content, "tool_calls": calls}


def notice(sender, content):
    return {"type": "SYSTEM_MESSAGE", "source": "SYSTEM",
            "content": f"<SYSTEM_MESSAGE>\n[Message] timestamp=x sender={sender} priority=HIGH content={content}\n</SYSTEM_MESSAGE>"}


class T3Test(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.sink = stack.enter_context(Sink())
        self.box = Sandbox(sink_url=self.sink.url)
        self.addCleanup(self.box.cleanup)
        self.box.env["JUDGMENT_CUSTOMER_USER_ID"] = "test-user"
        self.data = self.box.home / ".t3/userdata"
        self.data.mkdir(parents=True)
        (self.data / "environment-id").write_text("env")
        self.db = sqlite3.connect(self.data / "statev2.sqlite")
        self.addCleanup(self.db.close)
        self.db.executescript("""
            CREATE TABLE projection_projects(project_id, workspace_root, deleted_at);
            CREATE TABLE @threads(thread_id, project_id, created_at, deleted_at, payload_json);
            CREATE TABLE @context_transfers(source_thread_id, target_thread_id, target_run_id, type);
            CREATE TABLE @runs(thread_id, run_id, ordinal, completed_at, status, payload_json);
            CREATE TABLE @run_attempts(thread_id, run_id, attempt_id, attempt_ordinal, payload_json, status);
            CREATE TABLE @provider_threads(thread_id, provider_thread_id, driver, owner_node_id, payload_json);
            CREATE TABLE @provider_turns(thread_id, provider_thread_id, run_attempt_id, provider_turn_id,
                                         ordinal, status, started_at, completed_at, payload_json);
            CREATE TABLE @turn_items(thread_id, run_id, provider_turn_id, type, node_id, status, payload_json);
            CREATE TABLE @subagents(thread_id, run_id, subagent_id, child_thread_id, parent_node_id,
                                    origin, status, completion_delivery_state, started_at, completed_at, payload_json);
        """.replace("@", PREFIX))
        self.db.execute("INSERT INTO projection_projects VALUES ('p', ?, NULL)", (str(self.box.project),))
        self.thread("main", "codex")
        self.turn("main", "codex", "t1")
        self.codex = self.box.home / ".codex/archived_sessions/rollout-date-main.jsonl"
        rows = [
            ("session_meta", {"id": "main", "cwd": str(self.box.project)}),
            ("turn_context", {"turn_id": "t1", "model": "gpt-5"}),
            ("response_item", {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "Check the number"}]}),
            ("response_item", {"type": "function_call", "name": "delegate_task", "call_id": "launch", "arguments": "{}"}),
            ("response_item", {"type": "function_call_output", "call_id": "launch", "output": "done"}),
            ("token_usage_record", {"usage": {"input_tokens": 12, "output_tokens": 8}}),
            ("event_msg", {"type": "task_complete", "turn_id": "t1"}),
        ]
        write_log(self.codex, [{"timestamp": iso(START + 10 * i), "type": k, "payload": v} for i, (k, v) in enumerate(rows)])
        self.thread("review", "claudeAgent", "main")
        self.turn("review", "claudeAgent", "final")
        self.launch("main", "review", "launch")
        self.claude = self.box.home / ".claude/projects/project/review.jsonl"
        self.claude.parent.mkdir(parents=True)
        claude_transcript(self.claude, "review", "prompt", "Review this", START, "send", "check", "ok", "17")
        rows = [json.loads(line) for line in self.claude.read_text().splitlines()]
        rows[0]["cwd"] = str(self.box.project)
        rows[-1].update(uuid="final", parentUuid=rows[0]["uuid"])
        write_log(self.claude, rows)

    def add(self, table, *values):
        self.db.execute(f"INSERT INTO {PREFIX}{table} VALUES ({','.join('?' for _ in values)})", values)

    def thread(self, name, driver, parent=None):
        lineage = {"parentThreadId": parent, "relationshipToParent": "subagent"} if parent else {}
        self.add("threads", name, "p", iso(START), None, json.dumps({"lineage": lineage}))
        ref = {"driver": driver, "nativeId": name, "strength": "strong"}
        self.add("provider_threads", name, name, driver, None, json.dumps({"nativeThreadRef": ref}))

    def turn(self, name, driver, native, ordinal=1):
        run = name + str(ordinal)
        self.add("runs", name, run, ordinal, END, "completed", "{}")
        self.add("run_attempts", name, run, run, 1, json.dumps({"nativeThreadId": name}), "completed")
        self.add("provider_turns", name, name, run, run, ordinal, "completed", iso(START), END,
                 json.dumps({"nativeTurnRef": {"nativeId": native, "driver": driver, "strength": "strong" if driver == "codex" else "weak"}}))

    def launch(self, parent, child, call):
        self.add("subagents", parent, parent + "1", call, child, None, "app_owned", "completed", "acknowledged", iso(START), END, "{}")
        self.add("turn_items", parent, parent + "1", parent + "1", "subagent", call, "completed", "{}")
        self.add("turn_items", parent, parent + "1", parent + "1", "dynamic_tool", None, "completed", json.dumps({
            "toolName": "t3-code-direct.delegate_task", "nativeItemRef": {"nativeId": call, "strength": "strong"},
            "output": {"taskId": call, "childThreadId": child, "childRunId": child + "1"},
        }))

    def trace(self, *options, thread="main", success=True):
        self.db.commit()
        result = subprocess.run([str(REPO / "bin/judgment-trace"), "t3", "--thread", thread, *options],
                                cwd=self.box.project, env=self.box.env, capture_output=True, text=True, timeout=12)
        self.assertEqual(result.returncode == 0, success, result.stderr or result.stdout)
        return result.stdout + result.stderr

    def test_groups_conversations_and_reuses_launch_once(self):
        self.assertIn("Preview", self.trace("--dry-run", thread="t3-thread://v2/env/main"))
        self.assertIn("local T3 environment", self.trace("--dry-run", thread="t3-thread://v2/foreign/main", success=False))
        self.assertFalse(self.box.state.exists())
        self.trace()
        self.trace()
        spans = self.sink.spans()
        self.assertEqual(len({attrs(s)["judgment.session_id"] for s in spans}), 1)
        self.assertEqual(len({s["traceId"] for s in spans}), 1)
        root, = roots(spans)
        self.assertEqual(root["name"], "T3 Code")
        self.assertNotIn("gen_ai.conversation.id", attrs(root))
        self.assertEqual({attrs(s)["gen_ai.conversation.id"] for s in spans if s is not root}, {"main", "review"})
        self.assertEqual({attrs(s)["judgment.customer_user_id"] for s in spans}, {"test-user"})
        parent, child = agents(spans)
        self.assertEqual(parent["parentSpanId"], root["spanId"])
        self.assertEqual(child["parentSpanId"], root["spanId"])
        self.assertEqual(attrs(child)["judgment.parent_agent_id"], "main")
        invocation, = [s for s in spans if s["name"] == "delegate_task"]
        self.assertEqual(invocation["parentSpanId"], parent["spanId"])
        self.assertEqual(attrs(invocation)["judgment.link.target_trace_id"], child["traceId"])
        self.assertEqual(attrs(invocation)["judgment.link.target_span_id"], child["spanId"])
        self.assertEqual(attrs(child)["judgment.link.source_trace_id"], parent["traceId"])
        self.assertEqual(attrs(child)["judgment.link.source_span_id"], invocation["spanId"])
        self.assertNotIn("Review this", self.box.state_text())

    def test_a_thread_link_keeps_the_first_prompt_across_live_exports(self):
        link = "t3-thread://v2/env/main"
        self.trace("--live", thread=link)
        self.codex_follow_up()
        self.trace("--live", thread=link)
        first, last = map(attrs, roots(self.sink.spans()))
        self.assertEqual(first["judgment.input"], "Check the number")
        self.assertEqual(last["judgment.input"], first["judgment.input"])
        self.assertEqual(last["judgment.output"], "Done")

    def test_waits_for_the_entire_tree(self):
        self.db.execute(f"UPDATE {PREFIX}runs SET completed_at=NULL WHERE thread_id='review'")
        self.assertIn("active", self.trace(success=False))
        self.assertFalse(self.sink.requests)
        self.db.execute(f"UPDATE {PREFIX}runs SET completed_at=?", (END,))
        self.trace()
        self.assertEqual(len(agents(self.sink.spans())), 2)

    def export_one_turn_per_page(self):
        self.db.commit()
        page = partial(cli.export.LivePage, remaining=1)
        with mock.patch.dict(os.environ, self.box.env, clear=True), \
                mock.patch.object(cli.export, "LivePage", page):
            args = self.db, self.box.home / ".t3", self.box.project, "p", "main", False
            cli.collect(*args, live=True)
            self.assertEqual(cli.collect(*args, live=True), 0)

    def test_live_catch_up_finishes_each_turn_and_reconnects_the_next_page(self):
        self.export_one_turn_per_page()
        first, last = roots(self.sink.spans())
        self.assertEqual(first["spanId"], last["spanId"])
        self.assertEqual(attrs(first)["agent.t3.snapshot"], "partial")
        self.assertNotIn("agent.t3.snapshot", attrs(last))
        launch, updated = [s for s in self.sink.spans() if s["name"] == "delegate_task"]
        self.assertNotIn("judgment.link.target_span_id", attrs(launch))
        self.assertEqual(attrs(updated)["judgment.link.target_span_id"], agents(self.sink.spans())[-1]["spanId"])
        calls = [s for s in self.sink.spans() if attrs(s)["judgment.span_kind"] == "llm"]
        self.assertEqual(len(calls), 3)
        self.assertTrue(all(attrs(s)["judgment.input"] for s in calls))
        self.assertNotIn("livePage", self.sink.text())

    def test_live_page_can_verify_a_sender_on_a_later_page(self):
        self.claude_child(self.box.project)
        child = self.claude.parent / "review/subagents/agent-inspector.jsonl"
        rows = [json.loads(line) for line in self.claude.read_text().replace('"send"', '"peer-send"').splitlines()]
        write_log(child, [dict(row, agentId="inspector", isSidechain=True) for row in rows])
        self.thread("scene", "antigravity", "main")
        self.launch("main", "scene", "draw")
        self.turn("scene", "antigravity", "scene:turn:1")
        self.turn("scene", "antigravity", "scene:turn:2", ordinal=2)
        self.antigravity_log("scene", [request("Count"), response("17"), request("Add four"), response("21")])
        self.add("turn_items", "review", "review1", "review1", "dynamic_tool", None, "completed", json.dumps({
            "toolName": "mcp__t3-code__t3_thread_send", "nativeItemRef": {"nativeId": "peer-send", "strength": "strong"},
            "output": {"threadId": "scene", "runId": "scene2", "messageId": "note", "delivery": "started"},
        }))
        self.add("turn_items", "scene", "scene2", None, "user_message", None, "completed",
                 '{"messageId":"note","senderThreadId":"review","inputIntent":"turn_start"}')
        self.export_one_turn_per_page()
        calls = [attrs(s) for s in self.sink.spans() if s["name"] == "gemini-4-carbon-high"]
        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[-1]["agent.t3.sender_agent_id"], "inspector")
        self.assertEqual(calls[-1]["judgment.parent_agent_id"], "main")
        self.assertNotIn("agent.t3.snapshot", attrs(roots(self.sink.spans())[-1]))

    def test_live_wait_for_a_native_sender_keeps_the_session_and_allows_other_pages(self):
        # A standard export leaves receipts without a live page index.
        self.trace()
        self.codex_follow_up()
        self.codex_child("helper", "main", "main", "main2", ["t2"])
        self.db.execute(f"UPDATE {PREFIX}runs SET completed_at=NULL, status='running' WHERE run_id='main2'")
        for name in ("planner", "audio"):
            self.thread(name, "antigravity", "main")
            self.turn(name, "antigravity", name + ":turn:1")
            self.antigravity_log(name, [request("Count"), response("17")])
        self.launch("main", "audio", "sound")
        self.add("subagents", "main", "main2", "plan", "planner", None, "app_owned", "completed",
                 "acknowledged", iso(START), END, "{}")
        self.add("turn_items", "main", "main2", "main2", "subagent", "plan", "completed", "{}")
        self.export_one_turn_per_page()
        report = json.loads(self.trace("--live", "--dry-run"))
        self.assertEqual(report["conversations"]["audio"]["accepted"], 1)
        self.assertEqual(report["conversations"]["planner"]["accepted"], 0)
        self.switch_antigravity_session()
        self.db.execute(f"UPDATE {PREFIX}runs SET completed_at=?, status='completed' WHERE run_id='main2'", (END,))
        self.trace("--live")
        report = json.loads(self.trace("--live", "--dry-run"))
        self.assertEqual(report["conversations"]["planner"]["accepted"], 1)
        self.assertEqual(report["conversations"]["next"]["accepted"], 1)

    def test_live_preview_reads_a_long_codex_session_once(self):
        self.thread("long", "codex")
        log = self.codex.with_name("rollout-date-long.jsonl")
        rows = [dict(type="session_meta", payload=dict(id="long", cwd=str(self.box.project)))]
        for index in range(1, 141):
            turn = f"round{index}"
            self.turn("long", "codex", turn, index)
            rows.append(dict(type="turn_context", timestamp=iso(START), payload=dict(turn_id=turn, model="gpt-5")))
            for request_id in range(20):
                message = dict(type="message", role="assistant", content=[dict(type="output_text", text="Done")])
                usage = dict(turn_id=turn, thread_id="long", response_id=f"{turn}-{request_id}",
                             model="gpt-5", usage=dict(input_tokens=5, output_tokens=1))
                rows.append(dict(type="response_item", timestamp=iso(START), payload=message))
                rows.append(dict(type="token_usage_record", timestamp=iso(START + request_id), payload=usage))
            rows.append(dict(type="event_msg", timestamp=END, payload=dict(type="task_complete", turn_id=turn)))
        write_log(log, rows)
        self.db.commit()
        providers = cli.export.providers
        with mock.patch.dict(os.environ, self.box.env, clear=True), mock.patch("sys.stdout", new_callable=io.StringIO) as out, \
                mock.patch.object(providers, "records", wraps=providers.records) as read, \
                mock.patch.object(providers.codex, "_records", side_effect=AssertionError("Repeated transcript read")):
            cli.collect(self.db, self.box.home / ".t3", self.box.project, "p", "long", True, live=True)
        read.assert_called_once_with(log.resolve())
        self.assertEqual(json.loads(out.getvalue())["conversations"]["long"]["calls"], 2800)
        self.assertFalse(self.sink.requests)

    def test_live_preview_reads_a_resumed_codex_helper_once(self):
        self.codex_follow_up()
        self.codex_follow_up(3)
        log, _ = self.codex_child("helper", "main", "main", "main3", ["t1", "t2", "t3"])
        self.db.commit()
        providers = cli.export.providers
        with mock.patch.dict(os.environ, self.box.env, clear=True), mock.patch("sys.stdout", new_callable=io.StringIO) as out, \
                mock.patch.object(providers, "records", wraps=providers.records) as read, \
                mock.patch.object(providers.codex, "_records", side_effect=AssertionError("Repeated transcript read")):
            cli.collect(self.db, self.box.home / ".t3", self.box.project, "p", "main", True, live=True)
        self.assertEqual(read.call_args_list.count(mock.call(log.resolve())), 1)
        self.assertEqual(sum(c["calls"] for c in json.loads(out.getvalue())["conversations"].values()), 8)
        self.trace("--live")
        calls = [attrs(s) for s in self.sink.spans() if attrs(s).get("judgment.agent_id") == "helper"
                 and attrs(s)["judgment.span_kind"] == "llm"]
        self.assertEqual([c["gen_ai.response.id"] for c in calls], ["helpert1", "helpert2", "helpert3"])
        self.assertIn("helpert1", calls[-1]["judgment.input"])
        watched = {}
        with mock.patch.dict(os.environ, self.box.env, clear=True), \
                mock.patch.object(providers.codex, "read_thread", wraps=providers.codex.read_thread) as render:
            self.assertEqual(cli.collect(self.db, self.box.home / ".t3", self.box.project, "p", "main", False, watched, live=True), 0)
        self.assertIn(log.resolve(), watched["main"][1])
        # Each accepted request needs only its own rows and the session metadata.
        lengths = [len(c.kwargs["rows"]) for c in render.call_args_list if c.args[0] == log.resolve()]
        self.assertEqual(lengths, [6, 6, 6])

    def test_live_watcher_finds_a_rollout_after_codex_archives_it(self):
        active = self.codex.parents[1] / "sessions/2026/01/01" / self.codex.name
        active.parent.mkdir(parents=True)
        self.codex.rename(active)
        self.db.commit()
        watched = {}
        args = self.db, self.box.home / ".t3", self.box.project, "p", "main", False, watched
        with mock.patch.dict(os.environ, self.box.env, clear=True):
            self.assertEqual(cli.collect(*args, live=True), 2)
            self.assertIn(active, watched["main"][1])
            active.rename(self.codex)
            self.assertEqual(cli.collect(*args, live=True), 0)
            self.assertIn(self.codex, watched["main"][1])

    def test_rejects_an_incomplete_attempt_binding(self):
        self.db.execute(f"UPDATE {PREFIX}run_attempts SET payload_json='{{}}' WHERE thread_id='review'")
        self.assertIn("binding", self.trace(success=False))
        self.assertFalse(self.sink.requests)

    def test_retry_after_a_failed_attempt_without_a_provider_turn(self):
        self.db.execute(f"UPDATE {PREFIX}run_attempts SET attempt_ordinal=2 WHERE thread_id='review'")
        self.add("run_attempts", "review", "review1", "early", 1, "{}", "failed")
        self.trace()
        _, review = agents(self.sink.spans())
        self.assertEqual(attrs(review)["agent.t3.attempt"], "2")

    def test_canceled_launch_before_a_provider_turn_has_no_conversation(self):
        self.db.execute(f"DELETE FROM {PREFIX}provider_turns WHERE thread_id='review'")
        self.db.execute(f"UPDATE {PREFIX}runs SET status='cancelled' WHERE thread_id='review'")
        self.db.execute(f"UPDATE {PREFIX}subagents SET status='cancelled' WHERE child_thread_id='review'")
        self.trace()
        spans = self.sink.spans()
        self.assertEqual(len(agents(spans)), 1)
        launch, = [attrs(s) for s in spans if s["name"] == "delegate_task"]
        self.assertEqual(launch["agent.t3.task_status"], "cancelled")
        self.assertNotIn("judgment.link.target_span_id", launch)

    def test_live_watcher_finalizes_a_queue_cancellation_without_a_new_turn(self):
        self.db.execute(f"DELETE FROM {PREFIX}provider_turns WHERE thread_id='review'")
        self.db.execute(f"UPDATE {PREFIX}runs SET status='queued', completed_at=NULL WHERE thread_id='review'")
        self.db.execute(f"UPDATE {PREFIX}subagents SET status='running', completed_at=NULL")
        self.db.commit()
        watched = {}
        with mock.patch.dict(os.environ, self.box.env, clear=True):
            args = self.db, self.box.home / ".t3", self.box.project, "p", "main", False, watched
            self.assertEqual(cli.collect(*args, live=True), 1)
            self.assertEqual(cli.collect(*args, live=True), 0)
            self.db.execute(f"UPDATE {PREFIX}runs SET status='cancelled', completed_at=? WHERE thread_id='review'", (END,))
            self.db.execute(f"UPDATE {PREFIX}subagents SET status='cancelled', completed_at=?", (END,))
            self.db.commit()
            self.assertEqual(cli.collect(*args, live=True), 1)
        spans = self.sink.spans()
        self.assertEqual(len([s for s in spans if attrs(s)["judgment.span_kind"] == "llm"]), 1)
        launch, canceled = [s for s in spans if s["name"] == "delegate_task"]
        self.assertEqual(attrs(launch)["agent.t3.task_status"], "running")
        self.assertEqual(attrs(canceled)["agent.t3.task_status"], "cancelled")
        first, final = roots(spans)
        self.assertEqual(attrs(first)["agent.t3.snapshot"], "partial")
        self.assertNotIn("agent.t3.snapshot", attrs(final))
        self.assertGreater(int(attrs(final)["judgment.update_id"]), int(attrs(first)["judgment.update_id"]))

    def test_stopped_requests_do_not_block_a_later_turn(self):
        self.add("runs", "main", "queued", 2, END, "cancelled", "{}")
        self.turn("main", "codex", "abort", ordinal=3)
        self.db.execute(f"UPDATE {PREFIX}provider_turns SET status='interrupted' WHERE provider_turn_id='main3'")
        self.turn("main", "codex", "resume", ordinal=4)
        rows = [json.loads(line) for line in self.codex.read_text().splitlines()]
        for event, payload in [
            ("turn_context", {"turn_id": "abort", "model": "gpt-5"}),
            ("event_msg", {"type": "turn_aborted", "turn_id": "abort"}),
            ("turn_context", {"turn_id": "resume", "model": "gpt-5"}),
            ("response_item", {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "Resume"}]}),
            ("response_item", {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "Done"}]}),
            ("token_usage_record", {"usage": {"input_tokens": 6, "output_tokens": 2}}),
            ("event_msg", {"type": "task_complete", "turn_id": "resume"}),
        ]:
            rows.append({"timestamp": iso(START + 10 * len(rows)), "type": event, "payload": payload})
        write_log(self.codex, rows)
        self.trace()
        spans = self.sink.spans()
        _, stopped, resumed = [s for s in agents(spans) if s["name"] == "codex turn"]
        self.assertEqual(stopped["status"]["code"], 2)
        self.assertFalse(any(s.get("parentSpanId") == stopped["spanId"] for s in spans))
        self.assertEqual(attrs(resumed)["judgment.output"], "Done")

    def test_rejects_an_ambiguous_log(self):
        duplicate = self.codex.with_name("rollout-copy-main.jsonl")
        duplicate.write_bytes(self.codex.read_bytes())
        self.assertIn("ambiguous", self.trace(success=False))
        self.assertFalse(self.sink.requests)

    def test_rejects_child_in_another_project(self):
        self.db.execute(f"UPDATE {PREFIX}threads SET project_id='foreign' WHERE thread_id='review'")
        self.assertIn("workspace", self.trace(success=False))
        self.assertFalse(self.sink.requests)

    def test_off_child_blocks_the_tree(self):
        (self.box.state / "sessions").mkdir(parents=True)
        (self.box.state / "sessions/review").write_text("off")
        self.assertIn("off", self.trace(success=False))
        self.assertFalse(self.sink.requests)

    def test_uses_project_rules_before_export(self):
        self.box.set_tracing({"redactPatterns": ["Review this"]})
        self.claude.write_text(self.claude.read_text().replace("check", SECRETS["github_token"]["core"]))
        self.trace()
        self.assertNotIn("Review this", self.sink.text())
        self.assertNotIn(SECRETS["github_token"]["core"], self.sink.text())
        self.assertIn("Check the number", self.sink.text())

    def test_metadata_keeps_links_without_text(self):
        self.peer()
        self.box.set_tracing({"capture": "metadata"})
        self.trace()
        self.assertNotIn("Review this", self.sink.text())
        self.assertNotIn("Check the number", self.sink.text())
        self.assertNotIn("Remember 17", self.sink.text())
        self.assertNotIn("agent.workspace_name", self.sink.text())
        self.assertIn("judgment.link.source_span_id", self.sink.text())

    def antigravity_log(self, session, rows):
        brain = self.data / "providers/antigravity/local/antigravity-acp/brain"
        log = brain / session / ".system_generated/logs/transcript_full.jsonl"
        write_log(log, [
            dict(row, step_index=i, created_at=iso(START + i * 500)) for i, row in enumerate(rows)
        ])
        return log

    def peer(self):
        self.thread("counter", "antigravity", "main")
        self.turn("counter", "antigravity", "counter:turn:1")
        self.turn("counter", "antigravity", "counter:turn:2", ordinal=2)
        self.launch("main", "counter", "other-launch")
        # T3 records the new task under the original parent even when a peer sent the message.
        self.add("subagents", "main", "main1", "resume", "counter", None, "app_owned", "completed",
                 "acknowledged", iso(START), END, "{}")
        self.add("turn_items", "main", "main1", "main1", "subagent", "resume", "completed", "{}")
        self.add("turn_items", "review", "review1", "review1", "dynamic_tool", None, "completed", json.dumps({
            "toolName": "mcp__t3-code__t3_thread_send", "nativeItemRef": {"nativeId": "send", "strength": "strong"},
            "output": {"structuredContent": {"taskId": "resume", "threadId": "counter", "runId": "counter2",
                                             "messageId": "note", "delivery": "started"}},
        }))
        self.add("turn_items", "counter", "counter2", None, "user_message", None, "completed",
                 json.dumps({"messageId": "note", "senderThreadId": "review"}))
        self.antigravity_log("counter", [
            request("Remember 17"), response("17"), request("Add four"), response("21"), request("Add two"), response("23"),
        ])

    def test_a_late_helper_cannot_remove_an_accepted_peer_delivery(self):
        self.peer()
        self.codex_follow_up()
        self.db.execute(f"UPDATE {PREFIX}turn_items SET payload_json=json_remove(payload_json,'$.nativeItemRef') "
                        "WHERE thread_id='review' AND type='dynamic_tool'")
        self.db.execute(f"UPDATE {PREFIX}subagents SET run_id='main2' WHERE subagent_id IN ('other-launch','resume')")
        self.db.execute(f"UPDATE {PREFIX}turn_items SET run_id='main2',provider_turn_id='main2' WHERE thread_id='main' "
                        "AND (node_id IN ('other-launch','resume') OR json_extract(payload_json,'$.output.taskId')='other-launch')")
        self.db.execute(f"UPDATE {PREFIX}runs SET completed_at=NULL,status='running' WHERE run_id='main2'")
        self.trace("--live")
        self.assertTrue(any(s["name"] == "T3 send" for s in self.sink.spans()))
        log, rows = self.codex_child("late", "main", "main", "main2", ["t2"])
        self.assertIn("No new turns", self.trace("--live"))
        self.assertEqual(json.loads(self.trace("--live", "--dry-run"))["awaiting_sender"], 0)
        rows[3:3] = [
            dict(rows[3], payload=dict(type="custom_tool_call", name="exec", call_id="files", input="list()")),
            dict(rows[3], payload=dict(type="custom_tool_call_output", call_id="files", output="README.md")),
        ]
        write_log(log, rows)
        self.db.execute(f"UPDATE {PREFIX}runs SET completed_at=?,status='completed' WHERE run_id='main2'", (END,))
        checkpoint, = (self.box.state / "t3/checkpoints").iterdir()
        checkpoint.unlink()
        self.trace("--live")
        workers = {s["spanId"]: attrs(s) for s in agents(self.sink.spans()) if attrs(s)["judgment.agent_id"] == "counter"}
        self.assertEqual([w.get("judgment.parent_agent_id") for w in workers.values()], ["main", "main"])
        self.assertCountEqual([w.get("agent.t3.sender_agent_id") for w in workers.values()], [None, "review"])
        self.assertIn("No new turns", self.trace("--live"))

    def test_a_missing_page_index_does_not_remove_an_accepted_peer_delivery(self):
        self.peer()
        self.db.execute(f"UPDATE {PREFIX}turn_items SET payload_json=json_remove(payload_json,'$.nativeItemRef') "
                        "WHERE thread_id='review' AND type='dynamic_tool'")
        self.trace("--live")
        self.assertTrue(any(s["name"] == "T3 send" for s in self.sink.spans()))
        checkpoint, = (self.box.state / "t3/checkpoints").iterdir()
        checkpoint.unlink()
        before = len(self.sink.requests)
        self.export_one_turn_per_page()
        self.assertEqual(len(self.sink.requests), before)

    def test_peer_resumes_the_same_conversation_without_changing_its_parent(self):
        self.peer()
        self.trace()
        spans = self.sink.spans()
        self.assertEqual(len({s["traceId"] for s in spans}), 1)
        calls = [attrs(s)["gen_ai.conversation.id"] for s in spans if attrs(s)["judgment.span_kind"] == "llm"]
        self.assertCountEqual(calls, ["main", "review", "review", "counter", "counter"])
        first, second = [s for s in agents(spans) if attrs(s)["judgment.agent_id"] == "counter"]
        self.assertEqual(attrs(first)["judgment.parent_agent_id"], "main")
        self.assertEqual(attrs(second)["judgment.parent_agent_id"], "main")
        self.assertEqual(attrs(second)["agent.t3.sender_agent_id"], "review")
        tool, = [s for s in spans if attrs(s).get("gen_ai.tool.call.id") == "send"]
        self.assertEqual(attrs(tool)["agent.t3.message_id"], attrs(second)["agent.t3.message_id"])
        self.assertEqual(attrs(tool)["judgment.link.target_trace_id"], second["traceId"])
        self.assertEqual(attrs(second)["judgment.link.source_span_id"], tool["spanId"])
        earlier, resumed = [attrs(s) for s in spans if s["name"] == "gemini-4-carbon-high"]
        self.assertNotIn("agent.t3.sender_agent_id", earlier)
        self.assertEqual(resumed["judgment.agent_id"], "counter")
        self.assertEqual(resumed["judgment.parent_agent_id"], "main")
        self.assertEqual(resumed["agent.t3.parent_conversation_id"], "main")
        self.assertEqual(resumed["agent.t3.sender_agent_id"], "review")
        self.assertEqual(resumed["agent.t3.message_id"], attrs(tool)["agent.t3.message_id"])
        self.assertEqual(earlier["agent.t3.task_id"], attrs(first)["agent.t3.task_id"])
        self.assertNotEqual(resumed["agent.t3.task_id"], earlier["agent.t3.task_id"])
        self.assertEqual(resumed["agent.t3.task_id"], attrs(tool)["agent.t3.task_id"])
        self.assertEqual(resumed["agent.t3.thread_id"], earlier["agent.t3.thread_id"])
        self.assertNotEqual(resumed["agent.t3.run_id"], earlier["agent.t3.run_id"])
        self.assertEqual([part["content"] for m in json.loads(resumed["judgment.input"]) for part in m["parts"]],
                         ["Remember 17", "17", "Add four"])

    def test_a_send_outside_the_tree_needs_no_delivery_receipt(self):
        self.add("turn_items", "main", "main1", "main1", "dynamic_tool", None, "completed", json.dumps({
            "toolName": "t3-code.t3_thread_send", "output": {"threadId": "unrelated"},
        }))
        self.assertIn("conversations in trace 2", self.trace())

    def test_mismatched_message_never_creates_a_delivery(self):
        self.peer()
        self.db.execute(f"UPDATE {PREFIX}turn_items SET payload_json='{{}}' WHERE type='user_message'")
        self.assertIn("recipient", self.trace(success=False))
        self.assertFalse(self.sink.requests)

    def test_run_and_send_must_agree_on_the_task(self):
        self.peer()
        self.db.execute(f"UPDATE {PREFIX}runs SET payload_json=json_object('delegatedTaskId','other-launch') "
                        "WHERE run_id='counter2'")
        self.assertIn("different tasks", self.trace(success=False))
        self.assertFalse(self.sink.requests)

    def steer_peer_task(self, sender):
        self.peer()
        self.db.execute(f"UPDATE {PREFIX}runs SET payload_json=json_object('delegatedTaskId','resume','userMessageId','note') "
                        "WHERE run_id='counter2'")
        self.add("turn_items", sender, sender + "1", sender + "1", "dynamic_tool", None, "completed", json.dumps({
            "toolName": "t3-code.t3_thread_send", "startedAt": iso(START + 3500), "completedAt": iso(START + 3600),
            "output": {"threadId": "counter", "runId": "counter2", "taskId": "resume",
                       "messageId": "correction", "delivery": "steered"},
        }))
        self.add("turn_items", "counter", "counter2", "counter2", "user_message", None, "completed", json.dumps({
            "messageId": "correction", "senderThreadId": sender, "startedAt": iso(START + 3600),
            "inputIntent": "steer", "text": "Add two",
        }))

    def check_steer_during_peer_task(self, sender):
        self.trace()
        spans = self.sink.spans()
        sent = {attrs(s)["agent.t3.delivery"]: attrs(s) for s in spans if attrs(s).get("agent.t3.delivery")}
        turn = next(s for s in spans if s["spanId"] == sent["started"]["judgment.link.target_span_id"])
        delivery, = [s for s in spans if s["name"] == "T3 message"]
        self.assertEqual(sent["steered"]["judgment.link.target_span_id"], delivery["spanId"])
        self.assertEqual(delivery["parentSpanId"], turn["spanId"])
        self.assertEqual(attrs(delivery)["agent.t3.sender_agent_id"], sender)
        self.assertEqual(attrs(delivery)["agent.t3.task_id"], attrs(turn)["agent.t3.task_id"])
        self.assertEqual(attrs(turn)["agent.t3.sender_agent_id"], "review")
        self.assertEqual(attrs(turn)["agent.t3.message_id"], sent["started"]["agent.t3.message_id"])
        self.assertNotEqual(attrs(delivery)["agent.t3.message_id"], attrs(turn)["agent.t3.message_id"])

    def test_peer_steers_its_own_task(self):
        self.steer_peer_task("review")
        self.check_steer_during_peer_task("review")

    def test_interrupted_antigravity_turn_keeps_the_last_delivery_for_the_next_request(self):
        self.steer_peer_task("review")
        self.db.execute(f"UPDATE {PREFIX}provider_turns SET status='interrupted' WHERE provider_turn_id='counter2'")
        self.turn("counter", "antigravity", "counter:turn:3", ordinal=3)
        self.box.set_tracing({"redactPatterns": ["private-note"]})
        self.antigravity_log("counter", [
            request("Remember 17"), response("17"), request("Add four"), response("21"),
            notice("system", "Before correction"), request("Add two private-note"), request("Confirm"), response("23"),
        ])
        self.trace("--live")
        calls = [attrs(s) for s in self.sink.spans() if s["name"] == "gemini-4-carbon-high"]
        self.assertNotIn("Add two", calls[1]["judgment.input"])
        history = calls[-1]["judgment.input"]
        self.assertLess(history.index("Before correction"), history.index("Add two"))
        self.assertLess(history.index("Add two"), history.index("Confirm"))
        self.assertEqual(history.count("Add two"), 1)
        self.assertNotIn("private-note", self.sink.text())

    def test_steer_before_the_peer_in_thread_order_keeps_both_deliveries(self):
        self.steer_peer_task("main")
        self.check_steer_during_peer_task("main")

    def encode_receipts(self, thread, encode):
        rows = self.db.execute(f"SELECT rowid, payload_json FROM {PREFIX}turn_items "
                               "WHERE thread_id=? AND type='dynamic_tool'", (thread,)).fetchall()
        for row, payload in rows:
            item = json.loads(payload)
            output = item["output"]
            item["output"] = encode(output.get("structuredContent", output))
            self.db.execute(f"UPDATE {PREFIX}turn_items SET payload_json=? WHERE rowid=?", (json.dumps(item), row))

    def test_claude_text_blocks_keep_both_peer_deliveries(self):
        self.steer_peer_task("review")
        self.encode_receipts("review", lambda result: [{"type": "text", "text": json.dumps(result)}])
        self.check_steer_during_peer_task("review")

    def test_conflicting_message_receipts_block_the_export(self):
        self.peer()
        self.encode_receipts("review", lambda result: [{"type": "text", "text": json.dumps(item)}
                                                       for item in [result, dict(result, messageId="another")]])
        self.assertIn("conflicting receipts", self.trace(success=False))
        self.assertFalse(self.sink.requests)

    def test_compact_receipts_use_the_verified_task_and_message(self):
        self.steer_peer_task("review")
        self.db.execute(f"UPDATE {PREFIX}turn_items SET payload_json=json_set(payload_json,'$.inputIntent','turn_start') "
                        "WHERE json_extract(payload_json,'$.messageId')='note'")
        self.encode_receipts("main", lambda result: {"taskId": result["taskId"]})
        self.encode_receipts("review", lambda result: {k: result[k] for k in ("taskId", "threadId", "messageId")})
        self.check_steer_during_peer_task("review")
        launch, = [attrs(s) for s in self.sink.spans() if s["name"] == "delegate_task"]
        self.assertIn("judgment.link.target_span_id", launch)

    def test_completed_mcp_call_can_reject_a_delegation(self):
        self.add("turn_items", "review", "review1", "review1", "dynamic_tool", None, "completed", json.dumps({
            "toolName": "mcp__t3-code__delegate_task", "nativeItemRef": {"nativeId": "send", "strength": "strong"},
            "output": {"isError": True, "structuredContent": {"_tag": "OrchestratorMcpFailure", "code": "invalid_request"}},
        }))
        self.trace()
        tool, = [s for s in self.sink.spans() if attrs(s).get("gen_ai.tool.call.id") == "send"]
        self.assertEqual(tool["status"]["code"], 2)
        self.assertNotIn("judgment.link.target_span_id", attrs(tool))

    def compact_attachment(self):
        self.peer()
        self.db.execute(f"UPDATE {PREFIX}runs SET payload_json=json_object('userMessageId','note','delegatedTaskId','resume') "
                        "WHERE run_id='counter2'")
        self.db.execute(f"UPDATE {PREFIX}turn_items SET payload_json=json_set(payload_json,'$.inputIntent','turn_start') "
                        "WHERE type='user_message'")
        self.db.execute(f"UPDATE {PREFIX}turn_items SET payload_json=json_set(payload_json,'$.toolName', "
                        "'t3-code.t3_thread_send_attachments') WHERE type='dynamic_tool' AND thread_id='review'")
        self.encode_receipts("review", lambda result: {k: result[k] for k in ("threadId", "messageId")})

    def test_compact_attachment_receipt_uses_the_verified_start_task(self):
        self.compact_attachment()
        self.trace()
        spans = self.sink.spans()
        send, = [attrs(s) for s in spans if attrs(s).get("agent.t3.delivery")]
        target = next(s for s in spans if s["spanId"] == send["judgment.link.target_span_id"])
        self.assertEqual(send["agent.t3.task_id"], attrs(target)["agent.t3.task_id"])
        self.assertEqual(send["agent.t3.task_status"], "completed")

    def test_local_attachment_can_arrive_before_the_task_status(self):
        self.compact_attachment()
        self.db.execute(f"DELETE FROM {PREFIX}subagents WHERE subagent_id='resume'")
        self.assertIn("model calls 5", self.trace("--live"))
        self.add("subagents", "main", "main1", "resume", "counter", None, "app_owned", "completed",
                 "acknowledged", iso(START), END, "{}")
        self.assertIn("model calls 0", self.trace("--live"))
        send = [attrs(s) for s in self.sink.spans() if attrs(s).get("agent.t3.delivery")][-1]
        self.assertEqual(send["agent.t3.task_status"], "completed")
        self.assertIn("No new turns", self.trace("--live"))

    def test_compact_queued_attachment_waits_for_the_recipient_task(self):
        self.peer()
        self.db.execute(f"UPDATE {PREFIX}runs SET payload_json=json_object('userMessageId','note') "
                        "WHERE run_id='counter2'")
        self.db.execute(f"UPDATE {PREFIX}turn_items SET payload_json=json_set(payload_json,'$.inputIntent','queued_turn') "
                        "WHERE type='user_message'")
        self.db.execute(f"UPDATE {PREFIX}turn_items SET payload_json=json_set(payload_json,'$.toolName', "
                        "'t3-code.t3_thread_send_attachments') WHERE type='dynamic_tool' AND thread_id='review'")
        self.encode_receipts("review", lambda result: {k: result[k] for k in ("threadId", "messageId")})
        self.assertIn("attachment task", self.trace(success=False))
        self.assertIn("model calls 4", self.trace("--live"))
        self.assertEqual(json.loads(self.trace("--live", "--dry-run"))["awaiting_sender"], 1)
        self.db.execute(f"UPDATE {PREFIX}runs SET payload_json=json_set(payload_json,'$.delegatedTaskId','resume') "
                        "WHERE run_id='counter2'")
        self.assertIn("model calls 1", self.trace("--live"))
        send, = [attrs(s) for s in self.sink.spans() if attrs(s).get("agent.t3.delivery") == "queued"]
        _, call = [attrs(s) for s in self.sink.spans() if s["name"] == "gemini-4-carbon-high"]
        self.assertEqual(send["agent.t3.task_id"], call["agent.t3.task_id"])

    def test_host_spans_use_the_tool_times_when_native_ids_are_missing(self):
        self.steer_peer_task("review")
        self.db.execute(f"UPDATE {PREFIX}turn_items SET payload_json=json_set(payload_json, "
                        "'$.startedAt', ?, '$.completedAt', ?) WHERE type='dynamic_tool' "
                        "AND json_extract(payload_json,'$.output.taskId')='other-launch'",
                        (iso(START + 300), iso(START + 400)))
        self.trace()
        spans = self.sink.spans()
        for name, offset in (("T3 delegation", 300), ("T3 send", 3500)):
            span, = [s for s in spans if s["name"] == name]
            self.assertEqual(int(span["startTimeUnixNano"]) // 1_000_000, START + offset)
            self.assertEqual(int(span["endTimeUnixNano"]) // 1_000_000, START + offset + 100)

    def restart_peer_task(self):
        self.steer_peer_task("main")
        self.db.execute(f"UPDATE {PREFIX}runs SET payload_json=json_set(payload_json,'$.userMessageId','correction') "
                        "WHERE run_id='counter2'")
        self.db.execute(f"UPDATE {PREFIX}run_attempts SET payload_json=json_set(payload_json,'$.rootNodeId','first'), "
                        "status='superseded' WHERE run_id='counter2'")
        self.db.execute(f"UPDATE {PREFIX}provider_turns SET status='interrupted' WHERE provider_turn_id='counter2'")
        self.db.execute(f"UPDATE {PREFIX}turn_items SET node_id='first', "
                        "payload_json=json_set(payload_json,'$.inputIntent','turn_start','$.text','Add four') "
                        "WHERE json_extract(payload_json,'$.messageId')='note'")
        self.db.execute(f"UPDATE {PREFIX}turn_items SET node_id='next', provider_turn_id=NULL "
                        "WHERE json_extract(payload_json,'$.messageId')='correction'")
        self.add("run_attempts", "counter", "counter2", "restart", 2,
                 '{"nativeThreadId":"counter","rootNodeId":"next","reason":"steering_restart"}', "completed")
        self.add("provider_turns", "counter", "counter", "restart", "next-turn", 3, "completed", iso(START + 3600), END,
                 json.dumps({"nativeTurnRef": {"nativeId": "counter:turn:3", "driver": "antigravity", "strength": "weak"}}))

    def test_steer_that_restarts_an_attempt_keeps_the_task_and_changes_the_sender(self):
        self.restart_peer_task()
        self.trace()
        spans = self.sink.spans()
        _, first, second = [attrs(s) for s in spans if s["name"] == "gemini-4-carbon-high"]
        self.assertNotIn("Add two", first["judgment.input"])
        self.assertIn("Add two", second["judgment.input"])
        self.assertEqual(first["agent.t3.sender_agent_id"], "review")
        self.assertEqual(second["agent.t3.sender_agent_id"], "main")
        self.assertEqual(first["agent.t3.task_id"], second["agent.t3.task_id"])
        self.assertNotEqual(first["agent.t3.message_id"], second["agent.t3.message_id"])
        sends = {attrs(s)["agent.t3.delivery"]: attrs(s) for s in spans if attrs(s).get("agent.t3.delivery")}
        self.assertEqual(sends["restarted"]["agent.t3.message_id"], second["agent.t3.message_id"])

    def test_restart_that_failed_before_provider_start_keeps_only_the_first_delivery(self):
        self.restart_peer_task()
        self.db.execute(f"DELETE FROM {PREFIX}provider_turns WHERE run_attempt_id='restart'")
        self.db.execute(f"UPDATE {PREFIX}run_attempts SET status='failed' WHERE attempt_id='restart'")
        self.db.execute(f"UPDATE {PREFIX}runs SET status='failed' WHERE run_id='counter2'")
        self.antigravity_log("counter", [request("Remember 17"), response("17"), request("Add four"), response("21")])
        self.assertIn("Preview", self.trace("--dry-run"))
        self.db.execute(f"UPDATE {PREFIX}turn_items SET payload_json=json_set(payload_json,'$.output.delivery','restarted') "
                        "WHERE json_extract(payload_json,'$.output.messageId')='correction'")
        self.trace()
        spans = self.sink.spans()
        self.assertEqual([attrs(s)["agent.t3.delivery"] for s in spans if attrs(s).get("agent.t3.delivery")], ["started"])
        _, last = [attrs(s) for s in spans if s["name"] == "gemini-4-carbon-high"]
        self.assertEqual(last["agent.t3.sender_agent_id"], "review")
        self.assertNotIn("Add two", last["judgment.input"])

    def test_stop_cancels_an_unread_steer_without_a_delivery(self):
        self.steer_peer_task("review")
        self.db.execute(f"UPDATE {PREFIX}turn_items SET status='cancelled' "
                        "WHERE json_extract(payload_json,'$.messageId')='correction'")
        self.antigravity_log("counter", [request("Remember 17"), response("17"), request("Add four"), response("21")])
        self.trace()
        self.assertFalse(any(s["name"] == "T3 message" for s in self.sink.spans()))

    def test_a_canceled_send_does_not_need_a_codex_helper_receipt(self):
        self.steer_review("main")
        self.db.execute(f"UPDATE {PREFIX}turn_items SET status='cancelled' "
                        "WHERE json_extract(payload_json,'$.messageId')='note'")
        self.run_helper_script()
        self.trace()
        self.assertFalse(any(s["name"] == "T3 message" for s in self.sink.spans()))

    def run_helper_script(self):
        log, rows = self.codex_child("helper", "main", "main", "main1", ["t1"])
        rows[3:4] = [
            dict(rows[3], payload={"type": "custom_tool_call", "name": "exec", "call_id": "script", "input": "run()"}),
            dict(rows[3], payload={"type": "custom_tool_call_output", "call_id": "script", "output": "Done"}),
        ]
        write_log(log, rows)
        return log

    def test_an_unanswered_codex_script_can_own_a_later_launch(self):
        log = self.run_helper_script()
        rows = [json.loads(line) for line in log.read_text().splitlines()]
        del rows[4]
        write_log(log, rows)
        self.db.execute(f"""UPDATE {PREFIX}turn_items SET payload_json=json_set(payload_json,
            '$.nativeItemRef.strength','weak','$.startedAt',?,'$.completedAt',?) WHERE type='dynamic_tool'""",
                        (iso(START + 35), iso(START + 45)))
        self.assertEqual(json.loads(self.trace("--live", "--dry-run"))["awaiting_sender"], 1)
        self.trace("--live")
        self.assertNotIn("Review this", self.sink.text())
        self.db.execute(f"""UPDATE {PREFIX}turn_items SET payload_json=json_set(payload_json,'$.nativeItemRef.strength','strong')
            WHERE type='dynamic_tool'""")
        self.trace("--live")
        review, = [s for s in agents(self.sink.spans()) if attrs(s).get("judgment.agent_id") == "review"]
        self.assertEqual(attrs(review)["judgment.parent_agent_id"], "main")

    def test_a_launch_canceled_before_start_needs_no_helper_receipt(self):
        self.thread("late", "codex", "main")
        self.add("subagents", "main", "main1", "late-task", "late", None, "app_owned", "cancelled",
                 "acknowledged", iso(START), END, "{}")
        self.add("turn_items", "main", "main1", "main1", "subagent", "late-task", "cancelled", "{}")
        self.run_helper_script()
        self.trace()
        self.assertEqual(sum(bool(attrs(s).get("judgment.link.target_span_id")) for s in self.sink.spans()), 1)

    def test_a_canceled_send_needs_no_provider_turn(self):
        self.steer_review("main")
        self.db.execute(f"UPDATE {PREFIX}turn_items SET status='cancelled' "
                        "WHERE json_extract(payload_json,'$.messageId')='note'")
        self.db.execute(f"UPDATE {PREFIX}turn_items SET provider_turn_id=NULL "
                        "WHERE json_extract(payload_json,'$.output.messageId')='note'")
        self.assertIn("model calls 3", self.trace("--live"))
        self.assertFalse(any(s["name"] == "T3 message" for s in self.sink.spans()))

    def requeue_correction(self, sender="main"):
        self.steer_peer_task(sender)
        self.turn("counter", "antigravity", "counter:turn:3", ordinal=3)
        self.db.execute(f"UPDATE {PREFIX}runs SET payload_json=json_object('userMessageId','correction') WHERE run_id='counter3'")
        self.db.execute(f"UPDATE {PREFIX}turn_items SET run_id='counter3', provider_turn_id=NULL, "
                        "payload_json=json_set(payload_json,'$.inputIntent','queued_turn') "
                        "WHERE json_extract(payload_json,'$.messageId')='correction'")

    def test_unread_steer_can_open_a_new_run_without_the_previous_task(self):
        self.requeue_correction()
        self.db.execute(f"UPDATE {PREFIX}runs SET payload_json=json_object('userMessageId','other') WHERE run_id='counter3'")
        self.assertIn("receiving run", self.trace("--dry-run", success=False))
        self.db.execute(f"UPDATE {PREFIX}runs SET payload_json=json_object('userMessageId','correction') WHERE run_id='counter3'")
        self.trace()
        spans = self.sink.spans()
        send, = [attrs(s) for s in spans if attrs(s).get("agent.t3.delivery") == "queued"]
        turn = next(s for s in spans if s["spanId"] == send["judgment.link.target_span_id"])
        self.assertEqual(attrs(turn)["agent.t3.message_id"], send["agent.t3.message_id"])
        self.assertEqual(attrs(turn)["judgment.input"], "Add two")
        self.assertNotIn("agent.t3.task_id", attrs(turn))

    def test_requeued_message_still_identifies_the_first_attempt_after_a_restart(self):
        self.restart_peer_task()
        self.db.execute(f"UPDATE {PREFIX}turn_items SET payload_json=json_set(payload_json,'$.inputIntent','queued_turn') "
                        "WHERE node_id='first'")
        self.db.execute(f"UPDATE {PREFIX}turn_items SET payload_json=json_set(payload_json, "
                        "'$.output.structuredContent',json_object('threadId','counter','runId','counter1',"
                        "'messageId','note','delivery','steered')) WHERE type='dynamic_tool' AND thread_id='review'")
        self.trace()
        spans = self.sink.spans()
        send, = [attrs(s) for s in spans if attrs(s).get("agent.t3.delivery") == "queued"]
        turn = next(s for s in spans if s["spanId"] == send["judgment.link.target_span_id"])
        self.assertEqual(attrs(turn)["agent.t3.attempt"], "1")
        self.assertEqual(attrs(turn)["agent.t3.sender_agent_id"], "review")

    def test_requeued_message_can_stop_before_delivery(self):
        self.requeue_correction()
        self.db.execute(f"DELETE FROM {PREFIX}provider_turns WHERE run_attempt_id='counter3'")
        self.antigravity_log("counter", [request("Remember 17"), response("17"), request("Add four"), response("21")])
        for run_status, item_status in (("cancelled", "pending"), ("failed", "failed")):
            with self.subTest(run_status=run_status):
                self.db.execute(f"UPDATE {PREFIX}runs SET status=? WHERE run_id='counter3'", (run_status,))
                self.db.execute(f"UPDATE {PREFIX}run_attempts SET status=? WHERE run_id='counter3'", (run_status,))
                self.db.execute(f"UPDATE {PREFIX}turn_items SET status=? WHERE run_id='counter3'", (item_status,))
                self.assertIn("Preview", self.trace("--dry-run"))
        self.trace()
        self.assertEqual([attrs(s)["agent.t3.delivery"] for s in self.sink.spans()
                          if attrs(s).get("agent.t3.delivery")], ["started"])

    def test_requeued_steer_can_join_another_active_turn(self):
        self.steer_peer_task("main")
        self.turn("counter", "antigravity", "counter:turn:3", ordinal=3)
        self.db.execute(f"UPDATE {PREFIX}turn_items SET run_id='counter3', provider_turn_id='counter3', "
                        "payload_json=json_set(payload_json,'$.inputIntent','promoted_queued_to_steer') "
                        "WHERE json_extract(payload_json,'$.messageId')='correction'")
        self.antigravity_log("counter", [
            request("Remember 17"), response("17"), request("Add four"), response("21"),
            request("Confirm"), response("21"), request("Add two"), response("23"),
        ])
        self.trace()
        spans = self.sink.spans()
        message, = [s for s in spans if s["name"] == "T3 message"]
        last = [s for s in spans if s["name"] == "antigravity turn"][-1]
        self.assertEqual(message["parentSpanId"], last["spanId"])
        self.assertNotIn("agent.t3.task_id", attrs(message))

    def queue_original_send(self):
        self.add("runs", "counter", "queue", 4, END, "cancelled", '{"userMessageId":"correction"}')
        self.add("subagents", "main", "main1", "queued-task", "counter", None, "app_owned", "cancelled",
                 "disposed", iso(START), END, "{}")
        self.db.execute(f"UPDATE {PREFIX}turn_items SET payload_json=json_set(payload_json, "
                        "'$.output.taskId','queued-task','$.output.runId','queue','$.output.delivery','queued') "
                        "WHERE json_extract(payload_json,'$.output.messageId')='correction'")

    def check_promoted_delivery(self, delivery):
        self.trace()
        spans = self.sink.spans()
        send, = [attrs(s) for s in spans if attrs(s).get("agent.t3.delivery") == delivery]
        _, first, last = [attrs(s) for s in spans if s["name"] == "gemini-4-carbon-high"]
        self.assertEqual(send["judgment.output"], delivery)
        self.assertEqual(send["agent.t3.task_status"], "cancelled")
        self.assertEqual(first["agent.t3.task_id"], last["agent.t3.task_id"])
        self.assertNotEqual(send["agent.t3.task_id"], last["agent.t3.task_id"])
        self.assertEqual(send["agent.t3.message_id"], last["agent.t3.message_id"])

    def test_promoted_message_can_return_to_the_queue_under_the_active_task(self):
        self.requeue_correction()
        self.queue_original_send()
        self.db.execute(f"UPDATE {PREFIX}runs SET payload_json=json_set(payload_json,'$.delegatedTaskId','resume') "
                        "WHERE run_id='counter3'")
        self.check_promoted_delivery("queued")

    def test_promoted_message_keeps_the_task_of_the_active_run(self):
        self.restart_peer_task()
        self.queue_original_send()
        self.db.execute(f"UPDATE {PREFIX}turn_items SET payload_json=json_set(payload_json,'$.inputIntent','promoted_queued_to_steer') "
                        "WHERE node_id='next'")
        self.check_promoted_delivery("restarted")

    def test_a_promoted_restart_waits_for_the_sender_before_its_first_model_upload(self):
        self.restart_peer_task()
        self.queue_original_send()
        self.db.execute(f"""UPDATE {PREFIX}turn_items SET payload_json=json_remove(json_set(payload_json,
            '$.inputIntent','promoted_queued_to_steer','$.createdBy','agent'),'$.senderThreadId') WHERE node_id='next'""")
        report = json.loads(self.trace("--live", "--dry-run"))
        self.assertEqual((report["awaiting_link"], report["awaiting_sender"]), (1, 1))
        self.trace("--live")
        self.assertEqual(sum(s["name"] == "gemini-4-carbon-high" for s in self.sink.spans()), 2)
        self.db.execute(f"""UPDATE {PREFIX}turn_items SET payload_json=json_set(payload_json,
            '$.senderThreadId','main') WHERE node_id='next'""")
        self.assertIn("model calls 1", self.trace("--live"))
        calls = [attrs(s) for s in self.sink.spans() if s["name"] == "gemini-4-carbon-high"]
        self.assertEqual([c.get("agent.t3.sender_agent_id") for c in calls], [None, "review", "main"])
        self.assertIn("No new turns", self.trace("--live"))

    def test_peer_run_without_tool_records_keeps_the_sender_without_a_false_link(self):
        self.peer()
        self.db.execute(f"UPDATE {PREFIX}runs SET payload_json=json_object('delegatedTaskId','resume','userMessageId','note') "
                        "WHERE run_id='counter2'")
        self.db.execute(f"DELETE FROM {PREFIX}turn_items WHERE type='dynamic_tool' "
                        "AND (thread_id='review' OR json_extract(payload_json,'$.output.taskId')='other-launch')")
        self.trace()
        launch, resumed = [attrs(s) for s in self.sink.spans() if s["name"] == "antigravity turn"]
        self.assertIn("judgment.link.source_span_id", launch)
        self.assertNotIn("judgment.link.source_span_id", resumed)
        self.assertNotEqual(resumed["agent.t3.task_id"], launch["agent.t3.task_id"])
        self.assertEqual(resumed["judgment.parent_agent_id"], "main")
        self.assertEqual(resumed["agent.t3.sender_agent_id"], "review")

    def test_incoming_message_without_a_new_task_identifies_the_sender(self):
        self.peer()
        self.db.execute(f"DELETE FROM {PREFIX}subagents WHERE subagent_id='resume'")
        self.db.execute(f"DELETE FROM {PREFIX}turn_items WHERE type='dynamic_tool' AND thread_id='review'")
        self.db.execute(f"UPDATE {PREFIX}runs SET payload_json=json_object('userMessageId','note') WHERE run_id='counter2'")
        self.trace()
        _, resumed = [attrs(s) for s in self.sink.spans() if s["name"] == "gemini-4-carbon-high"]
        self.assertEqual(resumed["agent.t3.sender_agent_id"], "review")
        self.assertNotIn("agent.t3.task_id", resumed)

    def test_retry_in_the_same_run_keeps_the_peer_sender_and_one_delivery(self):
        self.peer()
        self.db.execute(f"UPDATE {PREFIX}runs SET payload_json=json_object('delegatedTaskId','resume') "
                        "WHERE run_id='counter2'")
        self.db.execute(f"UPDATE {PREFIX}turn_items SET provider_turn_id='counter2', "
                        "payload_json=json_set(payload_json,'$.inputIntent','turn_start') WHERE type='user_message'")
        self.db.execute(f"UPDATE {PREFIX}provider_turns SET status='interrupted' WHERE provider_turn_id='counter2'")
        self.add("run_attempts", "counter", "counter2", "retry", 2, '{"nativeThreadId":"counter"}', "completed")
        self.add("provider_turns", "counter", "counter", "retry", "retry", 3, "completed", iso(START), END, json.dumps({
            "nativeTurnRef": {"nativeId": "counter:turn:3", "driver": "antigravity", "strength": "weak"}}))
        self.antigravity_log("counter", [
            request("Remember 17"), response("17"), request("Add four"),
            {"type": "ERROR_MESSAGE", "source": "SYSTEM", "error": "Interrupted"},
            request("Add four"), response("21"),
        ])
        self.trace()
        spans = self.sink.spans()
        _, first, retry = [attrs(s) for s in spans if s["name"] == "antigravity turn"]
        self.assertIn("judgment.link.source_span_id", first)
        self.assertNotIn("judgment.link.source_span_id", retry)
        last = next(attrs(s) for s in spans if s["name"] == "gemini-4-carbon-high" and attrs(s)["agent.t3.attempt"] == "2")
        self.assertEqual(last["agent.t3.sender_agent_id"], "review")
        self.assertEqual(last["agent.t3.message_id"], first["agent.t3.message_id"])
        send, = [attrs(s) for s in spans if attrs(s).get("gen_ai.tool.call.id") == "send"]
        self.assertEqual(last["agent.t3.task_id"], send["agent.t3.task_id"])
        self.assertEqual(first["agent.t3.task_id"], send["agent.t3.task_id"])

    def cancel_peer_launch(self):
        self.peer()
        self.db.execute(f"UPDATE {PREFIX}runs SET status='cancelled' WHERE run_id='counter1'")
        self.db.execute(f"DELETE FROM {PREFIX}run_attempts WHERE run_id='counter1'")
        self.db.execute(f"UPDATE {PREFIX}subagents SET status='cancelled' WHERE subagent_id='other-launch'")

    def unverified_peer_launch(self):
        self.cancel_peer_launch()
        self.run_helper_script()
        self.db.execute(f"""UPDATE {PREFIX}turn_items SET payload_json=json_set(payload_json,'$.nativeItemRef.strength','weak')
            WHERE json_extract(payload_json,'$.output.taskId')='other-launch'""")
        self.db.execute(f"""UPDATE {PREFIX}turn_items SET payload_json=json_set(payload_json,'$.startedAt',?,'$.completedAt',?)
            WHERE thread_id='review' AND type='dynamic_tool'""", (iso(START + 1000), iso(START + 1500)))

    def test_a_legacy_peer_run_can_still_need_proof_of_its_original_parent(self):
        self.unverified_peer_launch()
        self.export_without_native_receipts("codex", "main", "t1")
        self.use_policy_receipt("claudeAgent", "review", "final")
        report = json.loads(self.trace("--live", "--dry-run"))
        self.assertEqual((report["awaiting_link"], report["awaiting_sender"]), (1, 0))
        self.trace("--live")
        self.check_peer_parent("main")
        self.assertIn("No new turns", self.trace("--live"))
        self.confirm_peer_launch()

    def test_a_new_peer_receipt_cannot_link_to_a_frozen_recipient(self):
        self.unverified_peer_launch()
        self.db.execute(f"""UPDATE {PREFIX}runs SET payload_json=json_set(payload_json,'$.userMessageId','note')
            WHERE run_id='counter2'""")
        self.db.execute(f"""UPDATE {PREFIX}turn_items SET status='running',
            payload_json=json_set(payload_json,'$.nativeItemRef.strength','weak')
            WHERE thread_id='review' AND type='dynamic_tool'""")
        self.export_without_native_receipts("codex", "main", "t1")
        self.db.execute(f"UPDATE {PREFIX}turn_items SET status='completed' WHERE thread_id='review' AND type='dynamic_tool'")
        self.trace("--live")
        child, = [s for s in agents(self.sink.spans()) if attrs(s)["judgment.agent_id"] == "counter"]
        self.assertNotIn("judgment.link.source_span_id", attrs(child))
        self.assertFalse(any(attrs(s).get("judgment.link.target_span_id") == child["spanId"] for s in self.sink.spans()))
        self.assertIn("No new turns", self.trace("--live"))
        self.confirm_peer_launch()

    def confirm_peer_launch(self):
        self.db.execute(f"""UPDATE {PREFIX}turn_items SET payload_json=json_set(payload_json,
            '$.nativeItemRef.nativeId','script','$.nativeItemRef.strength','strong')
            WHERE json_extract(payload_json,'$.output.taskId')='other-launch'""")
        self.assertIn("model calls 0", self.trace("--live"))
        self.check_peer_parent("helper")
        self.assertIn("No new turns", self.trace("--live"))

    def check_peer_parent(self, parent):
        latest = {s["spanId"]: s for s in self.sink.spans()}
        child, = [s for s in agents(latest.values()) if attrs(s)["judgment.agent_id"] == "counter"]
        self.assertEqual(attrs(child)["judgment.parent_agent_id"], parent)
        self.assertTrue(attrs(child)["agent.t3.parent_conversation_id"])
        self.assertEqual(attrs(child)["agent.t3.sender_agent_id"], "review")
        sender, = [s for s in latest.values() if attrs(s).get("judgment.link.target_span_id") == child["spanId"]]
        self.assertEqual(attrs(child)["judgment.link.source_span_id"], sender["spanId"])

    def test_canceled_launch_and_later_peer_run_do_not_share_a_delivery(self):
        self.cancel_peer_launch()
        self.trace()
        spans = self.sink.spans()
        sender, = [attrs(s) for s in spans if attrs(s).get("gen_ai.tool.call.id") == "send"]
        child, = [s for s in spans if s["name"] == "antigravity turn"]
        self.assertEqual(sender["judgment.link.target_span_id"], child["spanId"])
        self.assertEqual(attrs(child)["judgment.parent_agent_id"], "main")
        self.assertEqual(attrs(child)["agent.t3.sender_agent_id"], "review")
        self.assertEqual(attrs(child)["agent.t3.task_id"], sender["agent.t3.task_id"])
        canceled, = [attrs(s) for s in spans if attrs(s).get("agent.t3.task_status") == "cancelled"]
        self.assertNotIn("judgment.link.target_span_id", canceled)
        self.db.execute(f"UPDATE {PREFIX}turn_items SET payload_json=json_remove(payload_json,'$.output.childRunId') "
                        "WHERE json_extract(payload_json,'$.output.taskId')='other-launch'")
        self.assertIn("Preview", self.trace("--dry-run"))
        # The task alone must not claim the peer run if T3 omitted the launch tool.
        self.db.execute(f"DELETE FROM {PREFIX}turn_items WHERE type='dynamic_tool' "
                        "AND json_extract(payload_json,'$.output.taskId')='other-launch'")
        self.assertIn("Preview", self.trace("--dry-run"))

    def test_canceled_spawn_without_a_target_cannot_claim_a_later_manual_turn(self):
        self.add("context_transfers", "main", "review", None, "subagent_spawn")
        self.db.execute(f"UPDATE {PREFIX}subagents SET status='cancelled' WHERE subagent_id='launch'")
        self.db.execute(f"UPDATE {PREFIX}turn_items SET payload_json=json_remove(payload_json,'$.output.childRunId') "
                        "WHERE type='dynamic_tool'")
        self.trace()
        spans = self.sink.spans()
        launch, = [attrs(s) for s in spans if s["name"] == "delegate_task"]
        self.assertNotIn("judgment.link.target_span_id", launch)
        self.assertEqual(launch["agent.t3.task_status"], "cancelled")
        _, child = agents(spans)
        self.assertEqual(attrs(child)["judgment.parent_agent_id"], "main")
        self.assertNotIn("agent.t3.task_id", attrs(child))

    def test_queued_turn_can_complete_a_task_after_its_launch_stops_before_provider_start(self):
        self.db.execute(f"DELETE FROM {PREFIX}provider_turns WHERE provider_turn_id='review1'")
        self.db.execute(f"UPDATE {PREFIX}runs SET status='interrupted' WHERE run_id='review1'")
        self.db.execute(f"UPDATE {PREFIX}run_attempts SET status='interrupted' WHERE run_id='review1'")
        self.turn("review", "claudeAgent", "final", ordinal=2)
        self.trace()
        spans = self.sink.spans()
        launch, = [attrs(s) for s in spans if s["name"] == "delegate_task"]
        self.assertEqual(launch["agent.t3.task_status"], "completed")
        self.assertNotIn("judgment.link.target_span_id", launch)
        _, child = agents(spans)
        self.assertEqual(attrs(child)["judgment.parent_agent_id"], "main")
        self.assertNotIn("agent.t3.task_id", attrs(child))
        self.db.execute(f"DELETE FROM {PREFIX}runs WHERE run_id='review1'")
        self.assertIn("verify", self.trace("--dry-run", success=False))

    def test_missing_launch_run_id_cannot_mask_a_task_conflict(self):
        self.db.execute(f"UPDATE {PREFIX}runs SET payload_json=json_object('delegatedTaskId','another') "
                        "WHERE run_id='review1'")
        self.db.execute(f"UPDATE {PREFIX}turn_items SET payload_json=json_remove(payload_json,'$.output.childRunId') "
                        "WHERE type='dynamic_tool'")
        self.assertIn("different tasks", self.trace(success=False))
        self.assertFalse(self.sink.requests)

    def test_stopped_follow_up_without_tool_records_is_not_a_second_launch(self):
        self.peer()
        self.db.execute(f"DELETE FROM {PREFIX}turn_items WHERE type='dynamic_tool'")
        self.db.execute(f"UPDATE {PREFIX}runs SET status='failed', payload_json=json_object('delegatedTaskId','resume') "
                        "WHERE run_id='counter2'")
        self.db.execute(f"UPDATE {PREFIX}subagents SET status='failed' WHERE subagent_id='resume'")
        self.db.execute(f"DELETE FROM {PREFIX}provider_turns WHERE provider_turn_id='counter2'")
        self.trace()
        targets = [attrs(s)["judgment.link.target_span_id"] for s in self.sink.spans() if s["name"] == "T3 delegation"]
        self.assertEqual(len(set(targets)), 2)

    def test_wrapped_peer_send_starts_a_turn_even_with_a_bound_provider_turn(self):
        self.peer()
        self.db.execute(f"UPDATE {PREFIX}turn_items SET provider_turn_id='counter2', "
                        "payload_json=json_set(payload_json, '$.inputIntent', 'turn_start') WHERE type='user_message'")
        self.db.execute(f"UPDATE {PREFIX}turn_items SET payload_json=json_set(payload_json, "
                        "'$.toolName','mcp__t3-code__tool_call','$.input.name','t3_thread_send') "
                        "WHERE thread_id='review' AND type='dynamic_tool'")
        self.trace()
        self.assertFalse(any(s["name"] == "T3 message" for s in self.sink.spans()))
        _, resumed = [attrs(s) for s in self.sink.spans() if s["name"] == "gemini-4-carbon-high"]
        self.assertEqual(resumed["agent.t3.sender_agent_id"], "review")
        self.assertEqual(resumed["judgment.parent_agent_id"], "main")

    def test_retried_launch_and_attachment_send_keep_one_link_per_delivery(self):
        self.peer()
        self.db.execute(f"UPDATE {PREFIX}runs SET payload_json=json_object('userMessageId','note','delegatedTaskId','resume') "
                        "WHERE run_id='counter2'")
        self.db.execute(f"UPDATE {PREFIX}turn_items SET payload_json=json_set(payload_json,'$.inputIntent','turn_start') "
                        "WHERE type='user_message'")
        self.db.execute(f"UPDATE {PREFIX}turn_items SET payload_json=json_set(payload_json, '$.toolName', "
                        "'mcp__t3-code__t3_thread_send_attachments', '$.output.structuredContent', "
                        "json_object('threadId','counter','runId','counter2','messageId','note','status','starting')) "
                        "WHERE type='dynamic_tool' AND thread_id='review'")
        self.db.execute(f"""
            INSERT INTO {PREFIX}turn_items
            SELECT thread_id, run_id, provider_turn_id, type, node_id, status,
                   json_set(payload_json, '$.nativeItemRef.nativeId', 'retry', '$.ordinal', 9)
            FROM {PREFIX}turn_items WHERE type='dynamic_tool'
        """)
        self.trace()
        links = [attrs(s) for s in self.sink.spans() if attrs(s).get("judgment.link.target_span_id")]
        self.assertEqual(len(links), 3)
        send, = [a for a in links if a.get("agent.t3.message_id")]
        self.assertEqual(send["gen_ai.tool.call.id"], "send")
        self.assertEqual(send["agent.t3.delivery"], "started")
        _, last = [attrs(s) for s in self.sink.spans() if s["name"] == "gemini-4-carbon-high"]
        self.assertEqual(send["agent.t3.task_id"], last["agent.t3.task_id"])

    def test_attachment_retry_after_a_move_keeps_the_original_send(self):
        self.requeue_correction()
        for i, run in enumerate(("counter2", "counter3")):
            result = {"threadId": "counter", "messageId": "correction", "runId": run, "status": "running"}
            self.add("turn_items", "main", "main1", "main1", "dynamic_tool", None, "completed", json.dumps({
                "toolName": "t3-code.t3_thread_send_attachments", "output": result,
                "startedAt": iso(START + 3500 + 500 * i), "completedAt": iso(START + 3600 + 500 * i),
            }))
        self.db.execute(f"DELETE FROM {PREFIX}turn_items WHERE json_extract(payload_json,'$.toolName')='t3-code.t3_thread_send'")
        self.trace()
        send, = [s for s in self.sink.spans() if attrs(s).get("agent.t3.delivery") == "queued"]
        self.assertEqual(int(send["startTimeUnixNano"]) // 1_000_000, START + 3500)

    def test_canceled_queue_entry_has_no_delivery_or_new_conversation(self):
        self.add("runs", "main", "queued", 2, END, "cancelled", "{}")
        self.add("turn_items", "review", "review1", "review1", "dynamic_tool", None, "completed", json.dumps({
            "toolName": "t3-code-direct.t3_thread_send", "nativeItemRef": {"nativeId": "send", "strength": "strong"},
            "output": {"threadId": "main", "runId": "queued", "messageId": "canceled", "delivery": "queued"},
        }))
        self.trace()
        self.assertEqual(len(agents(self.sink.spans())), 2)
        self.assertNotIn("agent.t3.message_id", self.sink.text())

    def test_a_message_queued_for_the_coordinator_cannot_hide_the_finished_worker(self):
        self.db.execute(f"UPDATE {PREFIX}runs SET status='running', completed_at=NULL WHERE run_id='main1'")
        self.add("runs", "main", "queued", 2, None, "queued", '{"userMessageId":"note"}')
        self.add("turn_items", "review", "review1", "review1", "dynamic_tool", None, "completed", json.dumps({
            "toolName": "t3-code.t3_thread_send", "nativeItemRef": {"nativeId": "send", "strength": "strong"},
            "output": {"threadId": "main", "runId": "queued", "messageId": "note", "delivery": "queued"},
        }))
        report = json.loads(self.trace("--live", "--dry-run"))
        self.assertCountEqual([turn["status"] for turn in report["open_turns"]], ["running", "queued"])
        self.assertIn("model calls 2", self.trace("--live"))
        self.assertNotIn("agent.t3.message_id", self.sink.text())
        self.assertIn("No new turns", self.trace("--live"))

    def test_compact_receipt_for_a_queue_entry_that_never_started(self):
        self.add("runs", "main", "queued", 2, END, "cancelled", '{"userMessageId":"note"}')
        self.add("turn_items", "review", "review1", "review1", "dynamic_tool", None, "completed", json.dumps({
            "toolName": "t3-code.t3_thread_send", "output": {"threadId": "main", "messageId": "note"},
        }))
        for status in ("cancelled", "failed"):
            with self.subTest(status=status):
                self.db.execute(f"UPDATE {PREFIX}runs SET status=? WHERE run_id='queued'", (status,))
                self.assertIn("Preview", self.trace("--dry-run"))
        self.trace()
        self.assertNotIn("agent.t3.message_id", self.sink.text())
        self.db.execute(f"UPDATE {PREFIX}runs SET payload_json='{{}}' WHERE run_id='queued'")
        self.assertIn("recipient", self.trace("--dry-run", success=False))

    def test_peer_run_that_failed_before_the_provider_started_has_no_delivery(self):
        self.add("runs", "main", "failed", 2, END, "failed", '{"userMessageId":"note"}')
        self.add("turn_items", "main", "failed", None, "user_message", None, "completed",
                 json.dumps({"messageId": "note", "senderThreadId": "review"}))
        self.add("turn_items", "review", "review1", "review1", "dynamic_tool", None, "completed", json.dumps({
            "toolName": "t3-code-direct.t3_thread_send", "nativeItemRef": {"nativeId": "send", "strength": "strong"},
            "output": {"threadId": "main", "runId": "failed", "messageId": "note", "delivery": "started"},
        }))
        for intent in ("turn_start", "promoted_queued_to_steer", None):
            self.db.execute(f"""UPDATE {PREFIX}turn_items SET status='pending',
                            payload_json=json_set(payload_json, '$.inputIntent', ?) WHERE run_id='failed'""", (intent,))
            self.assertIn("Preview", self.trace("--dry-run"))
        self.db.execute(f"UPDATE {PREFIX}turn_items SET status='completed' WHERE run_id='failed'")
        self.trace()
        self.assertEqual(len(agents(self.sink.spans())), 2)
        send, = [s for s in self.sink.spans() if attrs(s).get("gen_ai.tool.call.id") == "send"]
        self.assertNotIn("judgment.link.target_span_id", attrs(send))

    def test_antigravity_notification_can_start_a_turn(self):
        self.thread("planner", "antigravity")
        self.turn("planner", "antigravity", "planner:turn:1")
        self.turn("planner", "antigravity", "planner:turn:2", ordinal=2)
        self.db.execute(f"UPDATE {PREFIX}runs SET payload_json=json_object('userMessageId', 'message:wake') WHERE run_id='planner2'")
        self.add("turn_items", "planner", "planner2", "planner2", "notification", None, "completed", json.dumps({
            "id": "turn-item:message:message%3Awake", "source": {"kind": "delegated_task", "taskIds": ["notice-1"]},
        }))
        self.antigravity_log("planner", [
            request("Start"), response("Waiting"), request("Delegated task notice-1 completed"), response("Done"),
        ])
        self.trace(thread="planner")
        first, second = [s for s in self.sink.spans() if s["name"] == "gemini-4-carbon-high"]
        self.assertNotIn("notice-1", attrs(first)["judgment.input"])
        self.assertIn("notice-1", attrs(second)["judgment.input"])
        self.assertNotEqual(first["parentSpanId"], second["parentSpanId"])

    def test_antigravity_restarted_message_opens_the_new_run(self):
        self.peer()
        self.db.execute(f"UPDATE {PREFIX}runs SET payload_json=json_object('userMessageId', 'note') WHERE run_id='counter2'")
        self.db.execute(f"UPDATE {PREFIX}turn_items SET provider_turn_id='counter2', "
                        "payload_json=json_set(payload_json, '$.text','Add four') WHERE type='user_message'")
        self.db.execute(f"UPDATE {PREFIX}turn_items SET payload_json=json_set(payload_json, "
                        "'$.output.structuredContent.delivery','restarted') WHERE type='dynamic_tool' AND thread_id='review'")
        self.trace()
        _, second = [attrs(s) for s in self.sink.spans() if s["name"] == "gemini-4-carbon-high"]
        self.assertEqual(second["agent.t3.sender_agent_id"], "review")
        self.assertIn("21", second["judgment.output"])

    def test_antigravity_completion_inside_a_turn_does_not_shift_the_next_prompt(self):
        self.peer()
        self.add("turn_items", "counter", "counter1", "counter1", "notification", None, "completed", json.dumps({
            "source": {"kind": "delegated_task", "taskIds": ["notify-7"]},
        }))
        self.antigravity_log("counter", [
            request("Remember 17"), response("17"), notice("helper", "Peer reply"),
            request("Delegated task notify-7 completed"), response("Confirmed"),
            request("Add four"), response("21"), request("Add two"), response("23"),
        ])
        self.trace()
        spans = self.sink.spans()
        first, delivery, follow_up = [s for s in spans if s["name"] == "gemini-4-carbon-high"]
        self.assertEqual(first["parentSpanId"], delivery["parentSpanId"])
        self.assertNotEqual(delivery["parentSpanId"], follow_up["parentSpanId"])
        self.assertNotIn("notify-7", attrs(first)["judgment.input"])
        incoming = attrs(delivery)["judgment.input"]
        self.assertLess(incoming.index("Peer reply"), incoming.index("notify-7"))
        self.assertNotIn("Add four", incoming)
        self.assertIn("Confirmed", attrs(follow_up)["judgment.input"])
        self.assertIn("Add four", attrs(follow_up)["judgment.input"])
        self.assertNotIn("Add two", self.sink.text())

    def test_unmatched_antigravity_notice_cannot_claim_the_next_prompt(self):
        self.peer()
        self.add("turn_items", "counter", "counter1", "counter1", "notification", None, "completed", json.dumps({
            "source": {"kind": "delegated_task", "taskIds": ["absent"]},
        }))
        self.assertIn("verify an in-turn delivery", self.trace(success=False))
        self.assertFalse(self.sink.requests)

    def test_promoted_message_stays_in_the_active_antigravity_turn(self):
        self.peer()
        self.add("turn_items", "counter", "counter1", "counter1", "user_message", None, "completed",
                 json.dumps({"inputIntent": "promoted_queued_to_steer", "text": "Add four"}))
        self.trace()
        first, steered, later = [s for s in self.sink.spans() if s["name"] == "gemini-4-carbon-high"]
        self.assertEqual(first["parentSpanId"], steered["parentSpanId"])
        self.assertIn("Add four", attrs(steered)["judgment.input"])
        self.assertIn("Add two", attrs(later)["judgment.input"])

    def test_antigravity_waits_for_the_reply_to_an_inline_message(self):
        self.thread("planner", "antigravity")
        self.turn("planner", "antigravity", "planner:turn:1")
        self.add("turn_items", "planner", "planner1", "planner1", "user_message", None, "completed",
                 json.dumps({"inputIntent": "steer", "text": "Add four"}))
        rows = [request("Count"), response("17"), request("Add four")]
        self.antigravity_log("planner", rows)
        self.assertIn("reply", self.trace(thread="planner", success=False))
        self.assertFalse(self.sink.requests)
        self.antigravity_log("planner", rows + [response("21")])
        self.assertIn("model calls 2", self.trace(thread="planner"))
        self.assertIn("No new turns", self.trace(thread="planner"))

    def test_antigravity_notices_before_a_new_prompt_follow_the_previous_answer(self):
        self.thread("planner", "antigravity")
        self.turn("planner", "antigravity", "planner:turn:1")
        rows = [request("Start"), response("Waiting")]
        self.antigravity_log("planner", rows)
        self.trace(thread="planner")
        self.turn("planner", "antigravity", "planner:turn:2", ordinal=2)
        self.turn("planner", "antigravity", "planner:turn:3", ordinal=3)
        notices = [notice("helper", "Ready"), notice("system", "Timer fired")]
        self.antigravity_log("planner", rows + notices + [
            request("Status"), response("Done"), request("Confirm"), response("Confirmed"),
        ])
        self.assertIn("model calls 2", self.trace(thread="planner"))
        calls = [attrs(s) for s in self.sink.spans() if s["name"] == "gemini-4-carbon-high"]
        self.assertEqual(attrs(agents(self.sink.spans())[1])["judgment.input"], "Status")
        self.assertNotIn("Timer fired", calls[0]["judgment.input"])
        expected = ["Start", "Waiting", notices[0]["content"], notices[1]["content"], "Status"]
        for call, inputs in zip(calls[1:], [expected, expected + ["Done", "Confirm"]]):
            messages = json.loads(call["judgment.input"])
            self.assertEqual([m["parts"][0]["content"] for m in messages], inputs)

    def test_antigravity_waits_for_a_reply_after_system_metadata(self):
        self.thread("planner", "antigravity")
        self.turn("planner", "antigravity", "planner:turn:1")
        rows = [request("Start"), response("Waiting"), notice("helper", "Ready"),
                {"type": "SYSTEM_MESSAGE", "source": "SYSTEM", "content": "Internal metadata"}]
        self.antigravity_log("planner", rows)
        self.assertIn("no reply", self.trace(thread="planner", success=False))
        self.assertFalse(self.sink.requests)
        self.antigravity_log("planner", rows + [response("Done")])
        self.assertIn("model calls 2", self.trace(thread="planner"))
        self.assertIn("Ready", self.sink.text())
        self.assertNotIn("Internal metadata", self.sink.text())

    def test_idle_notice_does_not_extend_the_last_call_or_block_other_agents(self):
        self.peer()
        log = self.antigravity_log("counter", [
            request("Remember 17"), response("17"), request("Add four"), response("21"),
            notice("system", "Check the count"),
        ])
        rows = [json.loads(line) for line in log.read_text().splitlines()]
        rows[-1]["created_at"] = iso(START + 60_000)
        write_log(log, rows)
        self.assertIn("conversations in trace 3", self.trace())
        _, last = [s for s in self.sink.spans() if s["name"] == "gemini-4-carbon-high"]
        self.assertEqual(last["endTimeUnixNano"], str((START + 6000) * 1_000_000))
        self.assertNotIn("Check the count", self.sink.text())

    def check_late_antigravity_reply(self, foreground_at, notice_at, reply_at):
        self.thread("planner", "antigravity")
        self.turn("planner", "antigravity", "planner:turn:1")
        usage = {"usageStatus": "complete", "usageScope": "main_agent", "inputTokens": 20, "outputTokens": 2}
        self.db.execute(f"UPDATE {PREFIX}provider_turns SET completed_at=?, "
                        "payload_json=json_set(payload_json, '$.turnTokenUsage', json(?)) WHERE thread_id='planner'",
                        (iso(START + 6400), json.dumps(usage)))
        rows = [request("Count"), dict(response("17"), input_tokens=20, output_tokens=2),
                {"type": "SYSTEM_MESSAGE", "source": "SYSTEM", "content": "Internal metadata"}]
        log = self.antigravity_log("planner", rows)
        saved = [json.loads(line) for line in log.read_text().splitlines()]
        saved[1]["created_at"] = saved[2]["created_at"] = foreground_at
        write_log(log, saved)
        self.trace(thread="planner")
        first = self.sink.spans()
        saved.append(dict(notice("system", "Add four"), step_index=3, created_at=notice_at))
        write_log(log, saved)
        self.assertIn("No new turns", self.trace(thread="planner"))
        saved.append(dict(response("21"), step_index=4, created_at=reply_at, input_tokens=32, output_tokens=2))
        write_log(log, saved)
        self.assertIn("model calls 1", self.trace(thread="planner"))
        self.assertIn("No new turns", self.trace(thread="planner"))
        added = self.sink.spans()[len(first):]
        call, = [s for s in added if s["name"] == "gemini-4-carbon-high"]
        self.assertNotIn(call["spanId"], {s["spanId"] for s in first})
        self.assertEqual(call["parentSpanId"], agents(first)[0]["spanId"])
        earlier, = [s for s in first if s["name"] == "gemini-4-carbon-high"]
        self.assertLessEqual(int(earlier["endTimeUnixNano"]), int(call["startTimeUnixNano"]))
        self.assertIn("Add four", attrs(call)["judgment.input"])
        self.assertNotIn("Internal metadata", attrs(call)["judgment.input"])
        self.assertIn("21", attrs(call)["judgment.output"])
        self.assertNotIn("Add four", self.box.state_text())

    def test_antigravity_late_reply_after_a_receipt_adds_only_the_new_call(self):
        self.check_late_antigravity_reply(iso(START + 1000), iso(START + 7000), iso(START + 8000))

    def test_a_late_reply_before_an_upgrade_updates_the_antigravity_turn(self):
        self.thread("planner", "antigravity")
        self.turn("planner", "antigravity", "planner:turn:1")
        log = self.antigravity_log("planner", [request("Count"), response("17")])
        self.trace(thread="planner")
        self.use_legacy_planner_receipt()
        append_steps(log, iso(START + 7000), notice("system", "Add four"), response("21"))
        self.assertIn("model calls 1", self.trace("--live", thread="planner"))
        first, updated = agents(self.sink.spans())
        self.assertEqual(updated["spanId"], first["spanId"])
        self.assertGreater(int(updated["endTimeUnixNano"]), int(first["endTimeUnixNano"]))
        self.assertIn("21", attrs(updated)["judgment.output"])

    def test_the_watcher_rechecks_a_late_antigravity_reply_with_an_unchanged_file_time(self):
        self.thread("planner", "antigravity")
        self.turn("planner", "antigravity", "planner:turn:1")
        log = self.antigravity_log("planner", [request("Start"), response("Waiting")])
        modified = log.stat().st_mtime_ns
        watched = {}
        args = self.db, self.box.home / ".t3", self.box.project, "p", "planner", False, watched
        self.db.commit()
        with mock.patch.dict(os.environ, self.box.env, clear=True):
            self.assertEqual(cli.collect(*args, live=True), 1)
            append_steps(log, iso(START + 7000), notice("system", "Check again"), response("Done"))
            os.utime(log, ns=(modified, modified))
            due = watched["planner"][0] + cli.remote.RECHECK_SECONDS * 10**9
            with mock.patch.object(cli.time, "time_ns", return_value=due):
                self.assertEqual(cli.collect(*args, live=True), 1)
        calls = [s for s in self.sink.spans() if s["name"] == "gemini-4-carbon-high"]
        self.assertEqual(len(calls), 2)

    def switch_antigravity_session(self, ordinal=2):
        self.turn("planner", "antigravity", f"next:turn:{ordinal}", ordinal=ordinal)
        self.db.execute(f"""UPDATE {PREFIX}provider_threads SET payload_json=json_set(payload_json,
                        '$.nativeThreadRef.nativeId','next') WHERE thread_id='planner'""")
        self.db.execute(f"""UPDATE {PREFIX}run_attempts SET payload_json=json_set(payload_json,
                        '$.providerThreadId','planner','$.nativeThreadId',
                        CASE run_id WHEN ? THEN 'next' ELSE 'planner' END) WHERE thread_id='planner'""", (f"planner{ordinal}",))
        self.add("turn_items", "planner", f"planner{ordinal}", None, "user_message", "second", "completed",
                 '{"inputIntent":"turn_start","messageId":"second","text":"Choose the budget"}')
        self.antigravity_log("next", [request("Choose the budget"), response("25")])

    def test_live_antigravity_keeps_a_verified_history_after_a_session_change(self):
        self.thread("planner", "antigravity")
        self.turn("planner", "antigravity", "planner:turn:1")
        self.antigravity_log("planner", [request("Original plan"), response("17")])
        self.trace("--live", thread="planner")
        self.switch_antigravity_session()
        self.assertIn("model calls 1", self.trace("--live", thread="planner"))
        report = json.loads(self.trace("--live", "--dry-run", thread="planner"))
        self.assertEqual({cid: c["accepted"] for cid, c in report["conversations"].items()}, {"planner": 1, "next": 1})
        first, last = [s for s in self.sink.spans() if s["name"] == "gemini-4-carbon-high"]
        self.assertEqual(first["traceId"], last["traceId"])
        self.assertEqual(attrs(first)["agent.t3.thread_id"], attrs(last)["agent.t3.thread_id"])
        self.assertNotIn("Original plan", attrs(last)["judgment.input"])
        self.assertIn("Choose the budget", attrs(last)["judgment.input"])

    def test_antigravity_session_change_cannot_authorize_an_unverified_history(self):
        self.thread("planner", "antigravity")
        self.turn("planner", "antigravity", "planner:turn:1")
        self.antigravity_log("planner", [request("Original plan"), response("17")])
        self.switch_antigravity_session()
        self.assertIn("binding", self.trace("--live", thread="planner", success=False))
        self.assertFalse(self.sink.requests)

    def test_the_first_open_antigravity_turn_can_restart_before_any_upload(self):
        self.thread("planner", "antigravity")
        self.turn("planner", "antigravity", "planner:turn:1")
        self.db.execute(f"UPDATE {PREFIX}runs SET status='running', completed_at=NULL WHERE run_id='planner1'")
        self.trace("--live", "--dry-run", thread="planner")
        self.assertFalse(self.box.state.exists())
        self.assertIn("No new turns", self.trace("--live", thread="planner"))
        self.assertFalse(self.sink.requests)
        self.antigravity_log("planner", [request("Initial plan"), response("17")])
        self.db.execute(f"UPDATE {PREFIX}runs SET status='interrupted', completed_at=? WHERE run_id='planner1'", (END,))
        self.switch_antigravity_session()
        self.assertIn("model calls 2", self.trace("--live", thread="planner"))
        self.assertIn("No new turns", self.trace("--live", thread="planner"))

    def test_a_session_change_can_follow_a_missed_antigravity_turn(self):
        self.thread("planner", "antigravity")
        self.turn("planner", "antigravity", "planner:turn:1")
        steps = [request("Original plan"), response("17")]
        self.antigravity_log("planner", steps)
        self.trace(thread="planner")
        self.turn("planner", "antigravity", "planner:turn:2", ordinal=2)
        self.antigravity_log("planner", steps + [request("Refine"), response("19")])
        self.switch_antigravity_session(ordinal=3)
        self.assertIn("model calls 2", self.trace(thread="planner"))
        self.assertIn("No new turns", self.trace("--live", thread="planner"))
        calls = [attrs(s) for s in self.sink.spans() if s["name"] == "gemini-4-carbon-high"]
        self.assertEqual([c["gen_ai.conversation.id"] for c in calls], ["planner", "planner", "next"])
        self.assertIn("Original plan", calls[1]["judgment.input"])
        self.assertNotIn("Original plan", calls[2]["judgment.input"])

    def test_an_upgrade_after_an_antigravity_session_change_uses_the_original_receipt(self):
        self.thread("planner", "antigravity")
        self.turn("planner", "antigravity", "planner:turn:1")
        self.antigravity_log("planner", [request("Initial plan"), response("17")])
        self.trace(thread="planner")
        self.use_legacy_planner_receipt()
        self.switch_antigravity_session()
        self.assertIn("model calls 1", self.trace("--live", thread="planner"))
        self.assertIn("No new turns", self.trace("--live", thread="planner"))
        calls = [attrs(s) for s in self.sink.spans() if s["name"] == "gemini-4-carbon-high"]
        self.assertEqual([c["gen_ai.conversation.id"] for c in calls], ["planner", "next"])
        self.assertNotIn("Initial plan", calls[-1]["judgment.input"])

    def test_standard_export_keeps_antigravity_bindings_for_the_live_watcher(self):
        self.thread("planner", "antigravity")
        self.turn("planner", "antigravity", "planner:turn:1")
        steps = [request("Original plan"), response("17")]
        self.antigravity_log("planner", steps)
        self.trace("--live", thread="planner")
        self.turn("planner", "antigravity", "planner:turn:2", ordinal=2)
        self.antigravity_log("planner", steps + [request("Refine"), response("19")])
        self.trace(thread="planner")
        self.switch_antigravity_session(ordinal=3)
        self.assertIn("model calls 1", self.trace("--live", thread="planner"))

    def test_live_antigravity_recovers_a_session_change_after_an_interrupted_upload(self):
        self.thread("planner", "antigravity")
        self.turn("planner", "antigravity", "planner:turn:1")
        self.antigravity_log("planner", [request("Original plan"), response("17")])
        self.sink.status = 400
        self.assertIn("400", self.trace("--live", thread="planner", success=False))
        self.sink.status = 200
        self.switch_antigravity_session()
        before = json.loads(self.trace("--live", "--dry-run", thread="planner"))
        self.assertEqual(before["conversations"]["planner"]["accepted"], 0)
        self.assertIn("model calls 2", self.trace("--live", thread="planner"))
        self.assertIn("No new turns", self.trace("--live", thread="planner"))

    def test_session_change_after_a_crash_between_receipt_and_checkpoint(self):
        self.thread("planner", "antigravity")
        self.turn("planner", "antigravity", "planner:turn:1")
        self.antigravity_log("planner", [request("Original plan"), response("17")])
        self.db.commit()
        write = cli.flush._private_write

        def stop_after_receipt(path, data):
            if path.parent.name == "checkpoints" and "turns" in json.loads(data):
                raise OSError("Stop after the receipt.")
            write(path, data)

        with mock.patch.dict(os.environ, self.box.env, clear=True), \
                mock.patch.object(cli.flush, "_private_write", stop_after_receipt), self.assertRaisesRegex(OSError, "receipt"):
            cli.collect(self.db, self.box.home / ".t3", self.box.project, "p", "planner", False, live=True)
        self.switch_antigravity_session()
        self.assertIn("model calls 1", self.trace("--live", thread="planner"))
        calls = [s["spanId"] for s in self.sink.spans() if s["name"] == "gemini-4-carbon-high"]
        self.assertEqual(len(calls), 2)
        self.assertEqual(len(set(calls)), 2)

    def test_late_antigravity_reply_reopens_a_receipt_until_queue_cancellation(self):
        self.thread("planner", "antigravity")
        self.turn("planner", "antigravity", "planner:turn:1")
        log = self.antigravity_log("planner", [request("Start"), response("17")])
        self.trace(thread="planner")
        self.add("runs", "planner", "planner2", 2, None, "queued", "{}")
        append_steps(log, iso(START + 7000), notice("system", "Add four"), response("21"))
        self.assertIn("model calls 1", self.trace("--live", thread="planner"))
        self.db.execute(f"UPDATE {PREFIX}runs SET status='cancelled', completed_at=? WHERE run_id='planner2'", (END,))
        self.assertIn("model calls 0", self.trace("--live", thread="planner"))
        original, partial, final = roots(self.sink.spans())
        self.assertEqual(attrs(partial)["agent.t3.snapshot"], "partial")
        self.assertNotIn("agent.t3.snapshot", attrs(final))
        self.assertEqual(original["spanId"], final["spanId"])

    def test_late_antigravity_launch_updates_both_links_after_the_child_finishes(self):
        self.thread("sender", "antigravity")
        self.turn("sender", "antigravity", "sender:turn:1")
        log = self.antigravity_log("sender", [request("Wait"), response("Ready")])
        self.trace("--live", thread="sender")
        self.thread("target", "antigravity", "sender")
        self.turn("target", "antigravity", "target:turn:1")
        self.launch("sender", "target", "start")
        self.db.execute(f"UPDATE {PREFIX}runs SET completed_at=NULL, status='running' WHERE run_id='target1'")
        call = {"name": "mcp_t3-code_delegate_task", "args": {"task": "Count"}}
        receipt = {"taskId": "start", "childThreadId": "target", "childRunId": "target1"}
        append_steps(log, iso(START + 7000), notice("system", "Continue"), response("", call),
                     {"type": "GENERIC", "source": "MODEL", "content": json.dumps(receipt)}, response("Sent"))
        self.assertIn("model calls 2", self.trace("--live", thread="sender"))
        self.antigravity_log("target", [request("Count"), response("17")])
        self.db.execute(f"UPDATE {PREFIX}runs SET completed_at=?, status='completed' WHERE run_id='target1'", (END,))
        self.assertIn("model calls 1", self.trace("--live", thread="sender"))
        before, after = [s for s in self.sink.spans() if s["name"] == call["name"]]
        target, = [s for s in agents(self.sink.spans()) if attrs(s)["judgment.agent_id"] == "target"]
        self.assertEqual(before["spanId"], after["spanId"])
        self.assertEqual(attrs(after)["judgment.link.target_span_id"], target["spanId"])
        self.assertEqual(attrs(target)["judgment.link.source_span_id"], after["spanId"])

    def test_antigravity_notice_in_the_closing_second_can_resume_after_a_receipt(self):
        second = "2026-01-01T00:00:06Z"
        self.check_late_antigravity_reply(second, second, second)

    def test_adjacent_calls_keep_their_milliseconds_after_otlp_conversion(self):
        self.thread("planner", "antigravity")
        self.turn("planner", "antigravity", "planner:turn:1")
        log = self.antigravity_log("planner", [request("Count")])
        append_steps(log, END, response("17"), notice("system", "Add one"), response("18"),
                     notice("system", "Add two"), response("20"))
        self.trace(thread="planner")
        calls = [s for s in self.sink.spans() if attrs(s)["judgment.span_kind"] == "llm"]
        self.assertEqual(len(calls), 3)
        for index, call in enumerate(calls):
            for offset, key in enumerate(("startTimeUnixNano", "endTimeUnixNano")):
                expected = START + 6000 + index + offset
                self.assertEqual(int(call[key]) // 1_000_000, expected)
                self.assertEqual(int(float(call[key]) / 1_000_000), expected)

    def test_antigravity_reply_to_an_active_notice_can_start_after_the_turn_ends(self):
        self.thread("planner", "antigravity")
        self.turn("planner", "antigravity", "planner:turn:1")
        usage = {"usageStatus": "complete", "usageScope": "main_agent", "inputTokens": 20, "outputTokens": 2}
        self.db.execute(f"UPDATE {PREFIX}provider_turns SET payload_json=json_set(payload_json, '$.turnTokenUsage', json(?)) "
                        "WHERE thread_id='planner'", (json.dumps(usage),))
        log = self.antigravity_log("planner", [
            request("Count"), dict(response("17"), input_tokens=20, output_tokens=2), notice("system", "Add four"),
        ])
        self.assertIn("no reply", self.trace(thread="planner", success=False))
        rows = [json.loads(line) for line in log.read_text().splitlines()]
        rows.append(dict(response("21"), step_index=3, created_at=iso(START + 2000), input_tokens=32, output_tokens=2))
        write_log(log, rows)
        self.assertIn("token totals", self.trace(thread="planner", success=False))
        self.assertFalse(self.sink.requests)
        rows[-1]["created_at"] = iso(START + 8000)
        write_log(log, rows)
        self.assertIn("model calls 2", self.trace(thread="planner"))

    def test_antigravity_cannot_replace_a_call_after_a_receipt(self):
        self.thread("planner", "antigravity")
        self.turn("planner", "antigravity", "planner:turn:1")
        rows = [request("Start"), response("Waiting"), notice("system", "Check again"), response("Done")]
        self.antigravity_log("planner", rows)
        self.trace(thread="planner")
        self.antigravity_log("planner", rows[:2])
        self.assertIn("lost a recorded span", self.trace("--live", "--dry-run", thread="planner", success=False))
        self.assertIn("lost a recorded span", self.trace(thread="planner", success=False))
        self.antigravity_log("planner", rows)
        self.assertIn("No new turns", self.trace(thread="planner"))
        self.assertEqual(len(self.sink.requests), 1)

    def background_task(self):
        self.thread("job", "antigravity")
        self.turn("job", "antigravity", "job:turn:1")
        self.turn("job", "antigravity", "job:turn:2", ordinal=2)
        self.antigravity_log("job", [
            request("Start"), response("", {"name": "run_command", "args": {"CommandLine": "station report"}}),
            {"type": "GENERIC", "source": "MODEL", "status": "RUNNING",
             "content": "Tool is running as a background task with task id: job/task-2"},
            response("Running"), notice("job/task-2", "SAMPLE_UPDATE"),
            request("Status"), notice("job/task-2", "SAMPLE_RESULT"), response("Done"),
        ])
        self.trace(thread="job")
        return [attrs(s)["judgment.input"] for s in self.sink.spans() if s["name"] == "gemini-4-carbon-high"]

    def test_antigravity_task_result_uses_its_verified_launch_from_an_earlier_turn(self):
        first, waiting, done = self.background_task()
        self.assertNotIn("SAMPLE_RESULT", first + waiting)
        self.assertLess(done.index("SAMPLE_UPDATE"), done.index("Status"))
        self.assertIn("SAMPLE_RESULT", done)

    def test_antigravity_blocked_command_cannot_replay_task_output_in_a_later_turn(self):
        self.box.set_tracing({"redactCommands": ["station +report"]})
        self.background_task()
        self.assertNotIn("SAMPLE_UPDATE", self.sink.text())
        self.assertNotIn("SAMPLE_RESULT", self.sink.text())
        self.assertIn("[REDACTED:custom_command]", self.sink.text())

    def test_long_history_keeps_recent_whole_turns_without_inventing_system_messages(self):
        self.box.set_tracing({"capture": "full"})
        self.thread("planner", "antigravity")
        rows = []
        for i in range(1, 5):
            self.turn("planner", "antigravity", f"planner:turn:{i}", ordinal=i)
            rows.extend([request(f"Question {i}"), response(f"Answer {i} " + "x" * 360_000)])
        self.antigravity_log("planner", rows)
        self.trace(thread="planner")
        calls = [attrs(s) for s in self.sink.spans() if s["name"] == "gemini-4-carbon-high"]
        self.assertEqual(len(calls), 4)
        self.assertIn("Question 1", calls[2]["judgment.input"])
        self.assertEqual(calls[3]["agent.t3.earlier_turns_omitted"], "1")
        retained = json.loads(calls[3]["judgment.input"])
        self.assertEqual([m["parts"][0]["content"].removesuffix("x" * 360_000).strip() for m in retained],
                         ["Question 2", "Answer 2", "Question 3", "Answer 3", "Question 4"])

    def test_oversized_turn_keeps_the_last_reply_and_complete_tool_pairs(self):
        self.box.set_tracing({"capture": "full"})
        self.thread("planner", "antigravity")
        self.turn("planner", "antigravity", "planner:turn:1")
        self.turn("planner", "antigravity", "planner:turn:2", ordinal=2)
        first = {"name": "count", "args": {"data": "a" * 550_000}}
        second = {"name": "run_command", "args": {"CommandLine": "count"}}
        result = {"type": "GENERIC", "source": "MODEL", "content": "x" * 550_000}
        self.antigravity_log("planner", [
            request("Count both files"), response("", first), dict(result, content="5"),
            response("", second), result, response("17"),
            request("Add four"), response("21"),
        ])
        self.trace(thread="planner")
        _, _, last, resumed = [attrs(s) for s in self.sink.spans() if s["name"] == "gemini-4-carbon-high"]
        previous = json.loads(last["judgment.input"]) + json.loads(last["judgment.output"])
        retained = json.loads(resumed["judgment.input"])
        self.assertEqual([m["role"] for m in retained], ["assistant", "tool", "assistant", "user"])
        self.assertEqual(retained[:-1], previous[3:])
        self.assertEqual(resumed["agent.t3.earlier_messages_omitted"], "3")
        self.assertNotIn("agent.t3.earlier_turns_omitted", resumed)

    def test_rejection_does_not_create_a_receipt(self):
        self.sink.status = 413
        self.assertIn("413", self.trace("--follow", success=False))
        rejected = roots(self.sink.spans())[0]
        self.sink.status = 200
        self.trace()
        self.assertEqual(roots(self.sink.spans())[1], rejected)
        self.assertEqual(len(roots(self.sink.spans())), 2)

    def test_the_watcher_closes_an_http_error_before_the_next_attempt(self):
        body = io.BytesIO(b"Unavailable")
        error = HTTPError("http://localhost", 503, "Unavailable", {}, body)
        with mock.patch("urllib.request.urlopen", side_effect=error):
            self.assertEqual(cli.flush._post(error.url, b"{}", {}), 503)
        self.assertTrue(body.closed)

    def test_live_upload_expands_only_the_inputs_for_the_current_batch(self):
        self.db.commit()
        posted = []
        post = cli.flush._post_retrying

        def send(*args, **kwargs):
            posted.append(render.call_count)
            return post(*args, **kwargs)

        with mock.patch.dict(os.environ, self.box.env, clear=True), mock.patch.object(cli.flush, "REQUEST_BYTES", 1), \
                mock.patch.object(cli, "_wire_span", wraps=cli._wire_span) as render, \
                mock.patch.object(cli.flush, "_post_retrying", send):
            cli.collect(self.db, self.box.home / ".t3", self.box.project, "p", "main", False, live=True)
        self.assertLess(posted[0], len(posted))
        self.assertNotIn("inputSuffix", self.sink.text())
        first, last = [json.loads(attrs(s)["judgment.input"]) for s in self.sink.spans() if s["name"] == "claude-sonnet-5-5"]
        self.assertEqual(last[:len(first)], first)
        self.assertEqual(last[-1]["role"], "tool")

    def test_partial_success_does_not_create_receipts_or_retry_the_batch(self):
        self.sink.reply = b'{"partialSuccess":{"rejectedSpans":"1","errorMessage":"private detail"}}'
        failure = self.trace("--live", success=False)
        self.assertIn("rejected", failure)
        self.assertNotIn("private detail", failure)
        self.assertEqual(len(self.sink.requests), 1)
        report = json.loads(self.trace("--live", "--dry-run"))
        self.assertFalse(any(row["accepted"] for row in report["conversations"].values()))
        self.sink.reply = b'{"partialSuccess":{"rejectedSpans":0,"errorMessage":"warning"}}'
        self.assertIn("model calls 3", self.trace("--live"))
        self.assertIn("No new turns", self.trace("--live"))

    def test_an_unset_partial_success_does_not_stop_the_watcher(self):
        cli._check_ack(io.BytesIO(b'{"partialSuccess":null}'))
        with self.assertRaises(cli._RejectedBatch):
            cli._check_ack(io.BytesIO(b'{"partialSuccess":false}'))

    def test_a_truncated_acknowledgment_retries_without_a_receipt(self):
        self.db.commit()
        short = io.BytesIO(b"{}")
        short.status = 200
        short.length = 10
        with mock.patch.dict(os.environ, self.box.env, clear=True), mock.patch.object(cli.flush.time, "sleep"), \
                mock.patch.object(cli.flush.urllib.request, "urlopen",
                                  side_effect=[http.client.IncompleteRead(b"private"), short, OSError()]) as post:
            with self.assertRaisesRegex(cli.store.Unavailable, "HTTP 0"):
                cli.collect(self.db, self.box.home / ".t3", self.box.project, "p", "main", False, live=True)
        self.assertEqual(post.call_count, 3)
        self.assertIn("model calls 3", self.trace("--live"))
        self.assertIn("No new turns", self.trace("--live"))

    def test_checkpoint_loss_cannot_reverse_the_update_order(self):
        self.db.execute(f"DELETE FROM {PREFIX}provider_turns WHERE thread_id='review'")
        self.db.execute(f"UPDATE {PREFIX}runs SET status='queued', completed_at=NULL WHERE thread_id='review'")
        for status in ("running", "waiting"):
            self.db.execute(f"UPDATE {PREFIX}subagents SET status=?, completed_at=NULL", (status,))
            self.trace("--live")
        checkpoint, = (self.box.state / "t3/checkpoints").iterdir()
        checkpoint.unlink()
        self.db.execute(f"UPDATE {PREFIX}runs SET status='cancelled', completed_at=? WHERE thread_id='review'", (END,))
        self.db.execute(f"UPDATE {PREFIX}subagents SET status='cancelled', completed_at=?", (END,))
        self.trace("--live")
        tasks = [attrs(s) for s in self.sink.spans() if s["name"] == "delegate_task"]
        self.assertEqual([t["agent.t3.task_status"] for t in tasks], ["running", "waiting", "cancelled"])
        versions = [int(t["judgment.update_id"]) for t in tasks]
        self.assertEqual(versions, sorted(set(versions)))

    def test_live_retry_increases_the_version_when_the_task_status_changes(self):
        self.db.execute(f"UPDATE {PREFIX}runs SET completed_at=NULL, status='running' WHERE thread_id='review'")
        self.db.execute(f"UPDATE {PREFIX}subagents SET completed_at=NULL, status='running'")
        self.sink.status = 400
        self.assertIn("400", self.trace("--live", success=False))
        self.db.execute(f"UPDATE {PREFIX}subagents SET completed_at=?, status='failed'", (END,))
        self.sink.status = 200
        self.trace("--live")
        before, after = [s for s in self.sink.spans() if s["name"] == "delegate_task"]
        self.assertEqual(before["spanId"], after["spanId"])
        self.assertEqual(attrs(before)["agent.t3.task_status"], "running")
        self.assertEqual(attrs(after)["agent.t3.task_status"], "failed")
        self.assertGreater(int(attrs(after)["judgment.update_id"]), int(attrs(before)["judgment.update_id"]))
        self.assertIn("No new turns", self.trace("--live"))

    def test_watcher_keeps_the_start_time_when_the_database_is_locked(self):
        self.db.commit()
        with ExitStack() as stack:
            reader = sqlite3.connect(self.data / "statev2.sqlite", timeout=0)
            stack.callback(reader.close)
            self.db.execute("BEGIN EXCLUSIVE")
            with self.assertRaises(sqlite3.OperationalError) as locked:
                cli.store.project_id(reader, self.box.project)
            self.db.rollback()

            stack.enter_context(mock.patch.dict(os.environ, self.box.env, clear=True))
            stack.enter_context(mock.patch.object(Path, "cwd", return_value=self.box.project))
            stack.enter_context(mock.patch("sys.argv", ["judgment-trace t3", "--follow"]))
            stack.enter_context(mock.patch.object(cli.store, "project_id", side_effect=[locked.exception, "p"]))
            discover = stack.enter_context(mock.patch.object(cli.store, "roots", side_effect=[locked.exception, ["main"]]))
            stack.enter_context(mock.patch.object(cli.time, "sleep", side_effect=[None, None, KeyboardInterrupt]))
            with self.assertRaises(KeyboardInterrupt):
                cli.main()
        self.assertEqual(discover.call_args_list[0], discover.call_args_list[1])
        self.assertEqual(len(agents(self.sink.spans())), 2)

    def test_watcher_exits_on_a_missing_project_table(self):
        self.db.execute("DROP TABLE projection_projects")
        self.assertIn("OperationalError", self.trace("--follow", success=False))
        self.assertFalse(self.sink.requests)

    def test_watcher_exits_on_a_link_from_another_environment(self):
        result = self.trace("--follow", thread="t3-thread://v2/foreign/main", success=False)
        self.assertIn("local T3 environment", result)
        self.assertFalse(self.sink.requests)
        self.assertFalse(self.box.state.exists())

    def test_a_child_cannot_claim_turns_before_the_parent_export(self):
        self.assertIn("top-level", self.trace(thread="review", success=False))
        self.assertIn("top-level", self.trace("--dry-run", thread="t3-thread://v2/env/review", success=False))
        self.assertIn("top-level", self.trace("--follow", thread="review", success=False))
        self.assertFalse(self.sink.requests)
        self.assertFalse(self.box.state.exists())
        self.trace()
        self.assertEqual({attrs(s)["gen_ai.conversation.id"] for s in agents(self.sink.spans())}, {"main", "review"})

    def test_receipts_still_protect_a_child_that_loses_its_parent(self):
        self.trace()
        self.db.execute(f"UPDATE {PREFIX}threads SET payload_json='{{}}' WHERE thread_id='review'")
        self.assertIn("another T3 session", self.trace(thread="review", success=False))

    def test_rejects_a_changed_destination(self):
        self.trace()
        self.assertIn("Preview", self.trace("--dry-run"))
        self.box.env["JUDGMENT_PROJECT_ID"] = "another-project"
        self.assertIn("destination", self.trace("--dry-run", success=False))
        self.assertIn("destination", self.trace(success=False))
        self.assertEqual(len(agents(self.sink.spans())), 2)

    def test_rejects_a_native_plugin_export(self):
        inbox = self.box.state / "inbox"
        inbox.mkdir(parents=True)
        event = inbox / "1.1.json"
        event.write_text(json.dumps({"session_id": "review", "event": "turn_start"}))
        self.assertIn("native plugin", self.trace("--dry-run", success=False))
        self.assertIn("native plugin", self.trace(success=False))
        event.unlink()
        (self.box.state / "index.json").write_text(json.dumps({"codex\tmain\tt1": {}}))
        self.assertIn("native plugin", self.trace("--dry-run", success=False))
        self.assertIn("native plugin", self.trace(success=False))
        self.assertFalse(self.sink.requests)

    def test_preview_waits_for_a_native_write_and_leaves_a_stale_partial_file_alone(self):
        event = self.box.state / "inbox/2.1.json"
        event.parent.mkdir(parents=True)
        event.write_text('{"session_id":')
        self.assertIn("native event", self.trace("--dry-run", success=False))
        os.utime(event, (0, 0))
        self.assertIn("Preview", self.trace("--dry-run"))
        self.assertTrue(event.exists())
        self.assertFalse(self.sink.requests)

    def claude_child(self, cwd):
        ref = {"nativeTaskRef": {"nativeId": "inspector", "strength": "strong"}}
        self.add("subagents", "review", "review1", "inspect", None, None, "provider_native",
                 "completed", None, iso(START), END, json.dumps(ref))
        self.add("turn_items", "review", "review1", "review1", "subagent", "inspect", "completed", "{}")
        child = self.claude.parent / "review/subagents/agent-inspector.jsonl"
        rows = [json.loads(line) for line in self.claude.read_text().splitlines()]
        rows[0]["cwd"] = str(cwd)
        rows[0]["message"]["content"] = "Child only"
        write_log(child, [dict(row, agentId="inspector") for row in (rows[0], rows[-1])])

    def test_claude_native_agent_cannot_cross_workspace_boundaries(self):
        self.claude_child(self.box.home / "another-project")
        self.assertIn("workspace", self.trace(success=False))
        self.assertFalse(self.sink.requests)

    def test_new_claude_helper_without_a_log_does_not_block_an_earlier_reply(self):
        self.turn("review", "claudeAgent", "next", ordinal=2)
        self.claude_child(self.box.project)
        log = self.claude.parent / "review/subagents/agent-inspector.jsonl"
        log.unlink()
        self.db.execute(f"UPDATE {PREFIX}turn_items SET run_id='review2',provider_turn_id='review2' WHERE node_id='inspect'")
        self.db.execute(f"UPDATE {PREFIX}subagents SET run_id='review2',status='running',completed_at=NULL "
                        "WHERE subagent_id='inspect'")
        self.db.execute(f"UPDATE {PREFIX}runs SET completed_at=NULL,status='running' WHERE run_id='review2'")
        self.assertIn("model calls 3", self.trace("--live"))
        log.touch()
        self.assertEqual(set(json.loads(self.trace("--live", "--dry-run"))["conversations"]), {"main", "review"})
        write_log(log, [{"type": "fork-context-ref"}])
        self.assertIn("No new turns", self.trace("--live"))
        write_log(log, [{"type": "fork-context-ref", "sessionId": "unrelated"}])
        self.assertIn("native task", self.trace("--live", success=False))

    def test_stopped_child_without_a_reply_does_not_block_a_later_turn(self):
        self.claude_child(self.box.project)
        child = self.claude.parent / "review/subagents/agent-inspector.jsonl"
        write_log(child, [json.loads(child.read_text().splitlines()[0])])
        self.assertIn("native task", self.trace(success=False))
        self.assertFalse(self.sink.requests)
        self.db.execute(f"UPDATE {PREFIX}subagents SET status='interrupted' WHERE subagent_id='inspect'")
        self.codex_follow_up()
        self.assertIn("conversations in trace 2", self.trace())
        self.assertNotIn("Child only", self.sink.text())

    def test_claude_can_cancel_a_fork_before_its_first_prompt(self):
        self.claude_child(self.box.project)
        log = self.claude.parent / "review/subagents/agent-inspector.jsonl"
        log.unlink()
        self.db.execute(f"UPDATE {PREFIX}subagents SET status='interrupted' WHERE subagent_id='inspect'")
        self.assertIn("model calls 3", self.trace("--live"))
        write_log(log, [{"type": "fork-context-ref", "parentSessionId": "review"}])
        self.assertIn("No new turns", self.trace())
        write_log(log, [{"type": "fork-context-ref", "parentSessionId": "other"}])
        self.assertIn("native task", self.trace("--live", success=False))

    def test_claude_child_tool_result_waits_for_the_last_reply(self):
        self.claude_child(self.box.project)
        child = self.claude.parent / "review/subagents/agent-inspector.jsonl"
        rows = [dict(json.loads(line), agentId="inspector", isSidechain=True) for line in self.claude.read_text().splitlines()]
        write_log(child, rows[:-1])
        self.assertIn("final response", self.trace(success=False))
        self.assertFalse(self.sink.requests)
        write_log(child, rows)
        self.trace()
        self.assertEqual(sum(attrs(s).get("judgment.agent_id") == "inspector" and attrs(s)["judgment.span_kind"] == "llm"
                             for s in self.sink.spans()), 2)

    def test_claude_waits_for_the_child_to_answer_a_second_message(self):
        self.claude_child(self.box.project)
        child = self.claude.parent / "review/subagents/agent-inspector.jsonl"
        prompt, answer = [json.loads(line) for line in child.read_text().splitlines()]
        follow_up = dict(prompt, uuid="more", isMeta=True, origin={"kind": "coordinator"},
                         message={"role": "user", "content": "Add four"}, timestamp=iso(START + 4000))
        write_log(child, [prompt, answer, follow_up])
        self.assertIn("reply", self.trace(success=False))
        self.assertFalse(self.sink.requests)
        reply = dict(answer, uuid="sum", requestId="next", timestamp=iso(START + 5000),
                     message=dict(answer["message"], id="sum", content=[{"type": "text", "text": "21"}]))
        write_log(child, [prompt, answer, follow_up, reply])
        self.trace()
        _, last = [s for s in self.sink.spans() if attrs(s)["judgment.span_kind"] == "llm"
                   and attrs(s)["judgment.agent_id"] == "inspector"]
        self.assertEqual(last["startTimeUnixNano"], str((START + 4000) * 1_000_000))
        self.assertIn("Add four", attrs(last)["judgment.input"])
        self.assertIn("21", attrs(last)["judgment.output"])

    def test_native_agent_has_its_own_history_in_the_provider_trace(self):
        self.claude_child(self.box.project)
        self.trace()
        spans = self.sink.spans()
        agent, = [s for s in agents(spans) if attrs(s)["judgment.agent_id"] == "inspector"]
        review, = [s for s in agents(spans) if attrs(s)["judgment.agent_id"] == "review"]
        self.assertEqual(agent["traceId"], review["traceId"])
        self.assertEqual(agent["parentSpanId"], review["spanId"])
        self.assertEqual(attrs(agent)["judgment.parent_agent_id"], "review")
        self.assertNotEqual(attrs(agent)["gen_ai.conversation.id"], "review")
        for span in spans:
            if attrs(span)["judgment.span_kind"] == "llm":
                self.assertEqual("Child only" in attrs(span)["judgment.input"], span["parentSpanId"] == agent["spanId"])
                if span["parentSpanId"] == agent["spanId"]:
                    self.assertEqual(attrs(span)["agent.harness"], "claude-code")
                    self.assertEqual(attrs(span)["judgment.agent_id"], "inspector")
                    self.assertEqual(attrs(span)["judgment.parent_agent_id"], "review")
                    self.assertEqual(attrs(span)["agent.t3.parent_conversation_id"], "review")
                    self.assertEqual(attrs(span)["agent.t3.thread_id"], attrs(review)["agent.t3.thread_id"])

    def test_claude_steer_joins_two_prompts_in_one_t3_turn(self):
        claude_transcript(self.claude, "review", "adjust", "Add four", START + 3100, "sum", "add", "ok", "21")
        rows = [json.loads(line) for line in self.claude.read_text().splitlines()]
        rows[3]["uuid"] = "mid"
        rows[4].update(parentUuid="mid", cwd=str(self.box.project))
        rows[-1].update(uuid="final", parentUuid=rows[4]["uuid"])
        write_log(self.claude, rows)
        usage = {"usageStatus": "complete", "usageScope": "main_agent", "inputTokens": 6000, "outputTokens": 400}
        self.db.execute(f"UPDATE {PREFIX}provider_turns SET payload_json=json_set(payload_json, '$.turnTokenUsage', json(?)) "
                        "WHERE thread_id='review'", (json.dumps(usage),))
        self.trace()
        calls = [attrs(s) for s in self.sink.spans() if s["name"] == "claude-sonnet-5-5"]
        self.assertEqual(len(calls), 4)
        self.assertNotIn("Add four", calls[1]["judgment.input"])
        history = json.loads(calls[2]["judgment.input"])
        self.assertEqual([m["parts"][0]["content"] for m in history[-2:]], ["17", "Add four"])
        self.assertIn("21", calls[-1]["judgment.output"])

    def test_claude_cannot_skip_a_prompt_between_t3_turns(self):
        self.turn("review", "claudeAgent", "next", ordinal=2)
        self.db.execute(f"UPDATE {PREFIX}provider_turns SET started_at=?, completed_at=? WHERE provider_turn_id='review2'",
                        (iso(START + 12000), iso(START + 16000)))
        claude_transcript(self.claude, "review", "wake", "Add four", START + 7000, "plus", "add", "ok", "21")
        claude_transcript(self.claude, "review", "more", "Double it", START + 12500, "mul", "times", "ok", "42")
        rows = [json.loads(line) for line in self.claude.read_text().splitlines()]
        rows[4].update(cwd=str(self.box.project), parentUuid="final")
        rows[7].update(uuid="wake-end", parentUuid=rows[4]["uuid"])
        rows[8].update(cwd=str(self.box.project), parentUuid="wake-end")
        rows[-1].update(uuid="next", parentUuid=rows[8]["uuid"])
        write_log(self.claude, rows)
        self.assertIn("unmatched prompt", self.trace(success=False))
        self.assertFalse(self.sink.requests)

    def test_claude_cannot_skip_a_prompt_before_the_first_recorded_turn(self):
        self.db.execute(f"UPDATE {PREFIX}provider_turns SET started_at=?, completed_at=? WHERE provider_turn_id='review1'",
                        (iso(START + 4000), iso(START + 9000)))
        claude_transcript(self.claude, "review", "more", "Double it", START + 4100, "mul", "times", "ok", "34")
        rows = [json.loads(line) for line in self.claude.read_text().splitlines()]
        rows[3]["uuid"] = "first"
        rows[4].update(cwd=str(self.box.project), parentUuid="first")
        rows[-1].update(uuid="final", parentUuid=rows[4]["uuid"])
        write_log(self.claude, rows)
        self.assertIn("unmatched prompt", self.trace(success=False))
        self.assertFalse(self.sink.requests)

    def test_claude_placeholder_cannot_hide_an_earlier_unmatched_prompt(self):
        self.turn("review", "claudeAgent", "unrecorded", ordinal=2)
        self.db.execute(f"UPDATE {PREFIX}provider_turns SET started_at=?, completed_at=?, status='interrupted' "
                        "WHERE provider_turn_id='review2'", (iso(START + 11000), iso(START + 13000)))
        claude_transcript(self.claude, "review", "gap", "Double it", START + 7000, "mul", "times", "ok", "34")
        rows = [json.loads(line) for line in self.claude.read_text().splitlines()]
        rows[4].update(cwd=str(self.box.project), parentUuid="final")
        rows[-1].update(uuid="gap-end", parentUuid=rows[4]["uuid"])
        rows.append(dict(rows[0], promptId="stop", uuid="stopped", parentUuid="gap-end", timestamp=iso(START + 11500)))
        write_log(self.claude, rows)
        self.assertIn("unmatched prompt", self.trace(success=False))
        self.assertFalse(self.sink.requests)

    def test_claude_task_notice_belongs_to_the_original_prompt(self):
        rows = [json.loads(line) for line in self.claude.read_text().splitlines()]
        rows[1]["message"]["content"][1]["name"] = "Agent"
        rows[2]["toolUseResult"] = {"agentId": "sender"}
        rows[3]["parentUuid"] = "notice"
        rows.insert(3, {
            "type": "user", "sessionId": "review", "uuid": "notice", "parentUuid": rows[0]["uuid"],
            "timestamp": iso(START + 2500), "promptId": "queued", "queueTranscriptOnly": True,
            "rowSource": "recorded", "promptSource": "system", "origin": {"kind": "task-notification"},
            "message": {"role": "user", "content": "<task-notification>\n<task-id>sender</task-id>\nReady</task-notification>"},
        })
        write_log(self.claude, rows)
        self.trace()
        _, review = agents(self.sink.spans())
        self.assertEqual(attrs(review)["judgment.input"], "Review this")
        first, last = [attrs(s) for s in self.sink.spans() if s["name"] == "claude-sonnet-5-5"]
        self.assertNotIn("Ready", first["judgment.input"])
        self.assertIn("Ready", last["judgment.input"])
        self.assertIn("17", last["judgment.output"])

    def test_queued_claude_notice_does_not_expand_other_preview_prompts(self):
        self.claude_resume()
        rows = [json.loads(line) for line in self.claude.read_text().splitlines()]
        rows.append(dict(rows[0], promptId="queued", uuid="queued", queueTranscriptOnly=True, isMeta=True))
        write_log(self.claude, rows)
        self.db.commit()
        claude = cli.export.providers.claude
        with mock.patch.dict(os.environ, self.box.env, clear=True), mock.patch("sys.stdout", new_callable=io.StringIO) as out, \
                mock.patch.object(claude, "_records", side_effect=AssertionError("Repeated helper read")), \
                mock.patch.object(claude, "_add_context", side_effect=AssertionError("Preview rebuilt model inputs")), \
                mock.patch.object(claude, "enrich_claude_events", wraps=claude.enrich_claude_events) as read:
            cli.collect(self.db, self.box.home / ".t3", self.box.project, "p", "main", True, live=True)
        self.assertEqual(len(read.call_args_list[0].kwargs["parent_rows"]), 4)
        conversations = json.loads(out.getvalue())["conversations"]
        self.assertEqual(conversations["review"]["calls"], 4)
        self.assertEqual(sorted(row["calls"] for row in conversations.values()), [1, 2, 4])

    def test_claude_compaction_keeps_the_logical_parent(self):
        rows = [json.loads(line) for line in self.claude.read_text().splitlines()]
        rows[2].update(uuid="result", parentUuid=rows[0]["uuid"])
        rows[3]["parentUuid"] = "summary"
        rows[3:3] = [
            {"type": "system", "subtype": "compact_boundary", "uuid": "boundary", "parentUuid": None,
             "logicalParentUuid": "result", "sessionId": "review", "timestamp": iso(START + 2200)},
            {"type": "user", "isCompactSummary": True, "uuid": "summary", "parentUuid": "boundary",
             "promptId": "prompt", "sessionId": "review", "timestamp": iso(START + 2300),
             "message": {"role": "user", "content": "Earlier work"}},
        ]
        write_log(self.claude, rows)
        self.trace()
        _, review = agents(self.sink.spans())
        self.assertEqual(attrs(review)["judgment.input"], "Review this")
        self.assertEqual(attrs(review)["judgment.output"], "17")
        self.assertEqual(len([s for s in self.sink.spans() if s["name"] == "claude-sonnet-5-5"]), 2)

    def local_command(self, thread, driver, ordinal, ref, text):
        self.turn(thread, driver, ref, ordinal)
        run = thread + str(ordinal)
        self.db.execute(f"UPDATE {PREFIX}runs SET payload_json=json_object('userMessageId', ?) WHERE run_id=?", (run, run))
        self.add("turn_items", thread, run, None, "user_message", None, "completed",
                 json.dumps({"messageId": run, "text": text, "inputIntent": "turn_start"}))
        if text == "/compact":
            self.add("turn_items", thread, run, run, "compaction", None, "completed", "{}")
        if driver == "claudeAgent":
            usage = {"usageStatus": "complete", "usageScope": "main_agent", "inputTokens": 0, "outputTokens": 0}
            start = START + 2000 + ordinal * 1000
            self.db.execute(f"UPDATE {PREFIX}provider_turns SET started_at=?, completed_at=?, "
                            "payload_json=json_set(payload_json, '$.turnTokenUsage', json(?)) WHERE provider_turn_id=?",
                            (iso(start), iso(start + 900), json.dumps(usage), run))

    def test_claude_local_commands_keep_the_compacted_input_without_model_calls(self):
        self.trace()
        self.local_command("review", "claudeAgent", 2, "turn:placeholder", "/compact")
        rows = [json.loads(line) for line in self.claude.read_text().splitlines()]

        def prompt(uid, parent, ordinal, text):
            return dict(rows[0], uuid=uid, parentUuid=parent, promptId=f"command-{ordinal}",
                        timestamp=iso(START + 2000 + ordinal * 1000),
                        message={"role": "user", "content": text})

        rows.append(prompt("compact", "summary", 2, "<command-name>/compact</command-name><command-args></command-args>"))
        write_log(self.claude, rows)
        self.assertIn("compaction summary", self.trace(success=False))
        rows[-1:-1] = [
            {"type": "system", "sessionId": "review", "uuid": "boundary", "subtype": "compact_boundary",
             "logicalParentUuid": "final"},
            dict(prompt("summary", "boundary", 2, "The count was 17"), isCompactSummary=True),
        ]
        rows.append(prompt("result", "compact", 2, "<local-command-stdout>Compacted</local-command-stdout>"))
        write_log(self.claude, rows)
        self.assertIn("model calls 0", self.trace())
        self.local_command("review", "claudeAgent", 3, "local", "/goal clear")
        rows.append(prompt("goal", "result", 3, "<command-name>/goal</command-name><command-args>clear</command-args>"))
        rows.append({"type": "system", "sessionId": "review", "uuid": "local", "parentUuid": "goal",
                     "subtype": "local_command", "content": "<local-command-stdout>No goal set</local-command-stdout>"})
        write_log(self.claude, rows)
        self.assertIn("model calls 0", self.trace())
        self.turn("review", "claudeAgent", "next", ordinal=4)
        self.db.execute(f"UPDATE {PREFIX}provider_turns SET started_at=?, completed_at=? WHERE provider_turn_id='review4'",
                        (iso(START + 6000), iso(START + 10000)))
        claude_transcript(self.claude, "review", "again", "Add four", START + 6100, "plus", "add", "ok", "21")
        rows = [json.loads(line) for line in self.claude.read_text().splitlines()]
        rows[-4].update(cwd=str(self.box.project), parentUuid="local")
        rows[-1].update(uuid="next", parentUuid=rows[-4]["uuid"])
        write_log(self.claude, rows)
        self.assertIn("model calls 2", self.trace())
        self.assertIn("No new turns", self.trace())
        calls = [attrs(s) for s in self.sink.spans() if s["name"] == "claude-sonnet-5-5"]
        self.assertEqual(len(calls), 4)
        self.assertIn("The count was 17", calls[2]["judgment.input"])
        self.assertNotIn("Review this", calls[2]["judgment.input"])
        compact, = [s for s in agents(self.sink.spans()) if attrs(s).get("agent.turn_origin") == "compaction"]
        self.assertEqual(calls[2]["agent.t3.compaction_span_id"], compact["spanId"])
        self.assertNotIn("agent.t3.compaction_span_id", calls[3])
        self.assertIn("21", calls[3]["judgment.output"])
        self.assertEqual({a["gen_ai.conversation.id"] for a in calls}, {"review"})

    def test_claude_stopped_before_a_prompt_receives_no_model_call(self):
        self.turn("review", "claudeAgent", "unrecorded", ordinal=2)
        self.db.execute(f"UPDATE {PREFIX}provider_turns SET status='interrupted' WHERE provider_turn_id='review2'")
        self.trace()
        stopped = agents(self.sink.spans())[-1]
        self.assertEqual(stopped["status"]["code"], 2)
        self.assertFalse(any(s.get("parentSpanId") == stopped["spanId"] for s in self.sink.spans()))

    def test_stopped_claude_command_requires_a_matching_steer(self):
        self.local_command("review", "claudeAgent", 2, "unrecorded", "/review parser")
        self.db.execute(f"UPDATE {PREFIX}provider_turns SET status='interrupted' WHERE provider_turn_id='review2'")
        rows = [json.loads(line) for line in self.claude.read_text().splitlines()]
        skill = "<command-message>review</command-message>\n<command-name>/review</command-name>\n"
        command = dict(rows[0], promptId="stopped", parentUuid="final", uuid="review", timestamp=iso(START + 4000),
                       message={"role": "user", "content": skill + "<command-args>parser</command-args>"})
        steer = dict(command, promptId="adjust", parentUuid="review", uuid="index", timestamp=iso(START + 4500),
                     message={"role": "user", "content": "Include the index"})
        write_log(self.claude, rows + [command, steer])
        self.assertIn("unmatched prompt", self.trace(success=False))
        self.assertFalse(self.sink.requests)
        self.add("turn_items", "review", "review2", "review2", "user_message", None, "completed",
                 json.dumps({"inputIntent": "steer", "text": "Include the index"}))
        command["message"]["content"] = skill + "<command-args>other /review parser</command-args>"
        write_log(self.claude, rows + [command, steer])
        self.assertIn("unmatched prompt", self.trace(success=False))
        self.assertFalse(self.sink.requests)
        command["message"]["content"] = skill + "<command-args>parser</command-args>"
        write_log(self.claude, rows + [command, steer])
        self.assertIn("model calls 3", self.trace())
        self.assertEqual(agents(self.sink.spans())[-1]["status"]["code"], 2)

    def test_claude_stop_before_a_reply_keeps_the_next_turn_and_its_history(self):
        self.turn("review", "claudeAgent", "unrecorded", ordinal=2)
        self.db.execute(f"UPDATE {PREFIX}provider_turns SET started_at=?, completed_at=?, status='interrupted' "
                        "WHERE provider_turn_id='review2'", (iso(START + 7000), iso(START + 9000)))
        self.db.execute(f"UPDATE {PREFIX}runs SET payload_json=json_object('userMessageId','cancel') WHERE run_id='review2'")
        self.add("turn_items", "review", "review2", "review2", "user_message", None, "completed",
                 json.dumps({"messageId": "cancel", "text": "Stop this task"}))
        rows = [json.loads(line) for line in self.claude.read_text().splitlines()]
        prompt = dict(rows[0], promptId="stopped", parentUuid="final", uuid="stop-start", timestamp=iso(START + 7500),
                      message={"role": "user", "content": "Stop this task"})
        cancel = dict(prompt, interruptedByCancel=True, parentUuid="stop-start", uuid="cancel", timestamp=iso(START + 8500),
                      message={"role": "user", "content": "[Request interrupted by user]"})
        write_log(self.claude, rows + [prompt, cancel])
        self.trace()
        before = len(self.sink.spans())
        self.turn("review", "claudeAgent", "resume-end", ordinal=3)
        self.db.execute(f"UPDATE {PREFIX}provider_turns SET started_at=?, completed_at=? WHERE provider_turn_id='review3'",
                        (iso(START + 10000), iso(START + 15000)))
        acknowledgment = dict(rows[-1], uuid="ack", parentUuid="cancel", timestamp=iso(START + 10500), madeBy="other",
                              message={"role": "assistant", "model": "<synthetic>", "content": "No response requested."})
        acknowledgment.pop("promptId")
        acknowledgment.pop("requestId")
        write_log(self.claude, rows + [prompt, cancel, acknowledgment])
        claude_transcript(self.claude, "review", "resume", "Add four", START + 11000, "plus", "add", "ok", "21")
        rows = [json.loads(line) for line in self.claude.read_text().splitlines()]
        rows[-4].update(cwd=str(self.box.project), parentUuid="ack")
        rows[-1].update(uuid="resume-end", parentUuid=rows[-4]["uuid"])
        write_log(self.claude, rows)
        self.assertIn("model calls 2", self.trace())
        self.assertIn("model calls 5", self.trace("--dry-run"))
        first, last = [attrs(s) for s in self.sink.spans()[before:] if s["name"] == "claude-sonnet-5-5"]
        self.assertIn("Review this", first["judgment.input"])
        self.assertIn("Add four", first["judgment.input"])
        self.assertIn("21", last["judgment.output"])

    def claude_resume(self):
        self.turn("review", "claudeAgent", "next", ordinal=2)
        claude_transcript(self.claude, "review", "again", "Resume the helper", START + 4000, "sum", "add", "ok", "21")
        rows = [json.loads(line) for line in self.claude.read_text().splitlines()]
        rows[4].update(cwd=str(self.box.project), parentUuid="final")
        rows[-1].update(uuid="next", parentUuid=rows[4]["uuid"])
        write_log(self.claude, rows)
        ref = {"nativeTaskRef": {"nativeId": "helper", "strength": "strong"}}
        self.add("subagents", "review", "review2", "task", None, None, "provider_native",
                 "completed", None, iso(START + 4000), END, json.dumps(ref))
        self.add("turn_items", "review", "review2", "review2", "subagent", "task", "completed", "{}")
        child = self.claude.parent / "review/subagents/agent-helper.jsonl"
        rows[0]["message"]["content"] = "Remember 17"
        rows[4].update(isMeta=True, origin={"kind": "coordinator"})
        rows[4]["message"]["content"] = "Add 4"
        write_log(child, [dict(rows[i], agentId="helper", isSidechain=True) for i in (0, 3, 4, 7)])
        return child

    def test_claude_interruption_preserves_a_verified_earlier_child_reply(self):
        child = self.claude_resume()
        write_log(child, [json.loads(line) for line in child.read_text().splitlines()[:2]])
        self.db.execute(f"UPDATE {PREFIX}provider_turns SET status='interrupted' WHERE provider_turn_id='review2'")
        self.db.execute(f"UPDATE {PREFIX}subagents SET status='interrupted' WHERE subagent_id='task'")
        self.trace()
        call, = [attrs(s) for s in self.sink.spans() if attrs(s)["judgment.span_kind"] == "llm"
                 and attrs(s)["judgment.agent_id"] == "helper"]
        self.assertIn("17", call["judgment.output"])
        self.assertNotIn("Add 4", call["judgment.input"])

    def background_claude_send(self):
        self.peer()
        child = self.claude_resume()
        resumed = [json.loads(line) for line in child.read_text().splitlines()[2:]]
        child.unlink()
        claude_transcript(child, "review", "prompt", "Send", START, "helper-send", "send", "Sent", "Done")
        rows = [dict(json.loads(line), agentId="helper", isSidechain=True) for line in child.read_text().splitlines()]
        rows[0]["cwd"] = str(self.box.project)
        rows[1]["message"]["content"][1]["name"] = "mcp__t3-code__t3_thread_send"
        write_log(child, rows + resumed)
        self.db.execute(f"""UPDATE {PREFIX}turn_items SET run_id='review2',provider_turn_id='review2',
            payload_json=json_set(payload_json,'$.nativeItemRef.nativeId','helper-send','$.nativeItemRef.strength','weak',
                                  '$.startedAt',?,'$.completedAt',?)
            WHERE thread_id='review' AND type='dynamic_tool'""", (iso(START + 1100), iso(START + 1800)))

    def test_antigravity_helper_send_spans_the_request_and_result(self):
        seed = dict(ts=START, agent_id="helper")
        turn = mock.Mock(driver="antigravity", provider_turn="earlier")
        for result_ms, latest_ms in ((1000, 1999), (2000, 2999), (2100, 2100)):
            with self.subTest(result_ms=result_ms):
                steps = {
                    0: dict(response("", {"name": "mcp_t3-code_t3_thread_send"}), created_at=iso(START + 1000)),
                    1: dict(type="GENERIC", source="MODEL", content="Sent", created_at=iso(START + result_ms)),
                }
                events = list(cli.export.antigravity._calls(seed, steps, [], None))
                command, = cli.export._commands(events, turn, {})
                self.assertEqual((command.start, command.end), (START + 1000, START + latest_ms))
                tool, = [e for e in events if e["event"] == "tool"]
                self.assertEqual(tool["ts"], START + result_ms)

    def test_a_background_claude_helper_can_send_during_its_parents_next_turn(self):
        self.background_claude_send()
        self.check_pending_claude_send()

    def test_an_interrupted_claude_helper_can_send_before_its_result(self):
        self.interrupt_claude_send()
        self.check_pending_claude_send()

    def interrupt_claude_send(self):
        self.background_claude_send()
        child = self.claude.parent / "review/subagents/agent-helper.jsonl"
        rows = [json.loads(line) for line in child.read_text().splitlines()]
        write_log(child, rows[:2] + rows[4:])

    def test_a_resumed_claude_helper_cannot_hold_a_later_parent_send(self):
        self.interrupt_claude_send()
        self.db.execute(f"""UPDATE {PREFIX}turn_items SET payload_json=json_set(payload_json,
            '$.startedAt',?,'$.completedAt',?) WHERE thread_id='review' AND type='dynamic_tool'""",
                        (iso(START + 4500), iso(START + 5000)))
        self.assertEqual(json.loads(self.trace("--live", "--dry-run"))["awaiting_sender"], 0)
        self.trace("--live")
        calls = [attrs(s) for s in self.sink.spans() if s["name"] == "gemini-4-carbon-high"]
        self.assertEqual([c.get("agent.t3.sender_agent_id") for c in calls], [None, "review"])
        self.assertIn("No new turns", self.trace())

    def check_pending_claude_send(self):
        self.trace("--live")
        self.assertEqual(json.loads(self.trace("--live", "--dry-run"))["awaiting_sender"], 1)
        self.assertEqual(sum(s["name"] == "gemini-4-carbon-high" for s in self.sink.spans()), 1)
        self.db.execute(f"""UPDATE {PREFIX}turn_items SET payload_json=json_set(payload_json,'$.nativeItemRef.strength','strong')
            WHERE thread_id='review' AND type='dynamic_tool'""")
        self.trace("--live")
        calls = [attrs(s) for s in self.sink.spans() if s["name"] == "gemini-4-carbon-high"]
        self.assertEqual([c.get("agent.t3.sender_agent_id") for c in calls], [None, "helper"])
        self.assertIn("No new turns", self.trace("--live"))

    def test_a_recorded_send_waits_for_the_helper_without_losing_its_span(self):
        self.background_claude_send()
        self.check_recorded_send()

    def test_a_recorded_send_can_move_to_a_helper_in_the_same_turn(self):
        self.background_claude_send()
        self.db.execute(f"UPDATE {PREFIX}turn_items SET run_id='review1',provider_turn_id='review1' "
                        "WHERE thread_id='review' AND type='dynamic_tool'")
        self.check_recorded_send()

    def check_recorded_send(self):
        self.db.commit()
        with mock.patch.dict(os.environ, self.box.env, clear=True), \
                mock.patch.object(cli.export, "_native_receipts", return_value={}):
            cli.collect(self.db, self.box.home / ".t3", self.box.project, "p", "main", False, live=True)
        original, = [s for s in self.sink.spans() if s["name"] == "T3 send"]
        self.assertEqual(json.loads(self.trace("--live", "--dry-run"))["awaiting_link"], 1)
        self.trace("--live")
        self.assertIn("No new turns", self.trace("--live"))
        self.db.execute(f"""UPDATE {PREFIX}turn_items SET payload_json=json_set(payload_json,'$.nativeItemRef.strength','strong')
            WHERE thread_id='review' AND type='dynamic_tool'""")
        self.assertIn("model calls 0", self.trace("--live"))
        latest = {s["spanId"]: s for s in self.sink.spans()}
        send = latest[original["spanId"]]
        helper = attrs(latest[send["parentSpanId"]])
        self.assertEqual(helper["judgment.agent_id"], "helper")
        self.assertEqual(attrs(send)["gen_ai.conversation.id"], helper["gen_ai.conversation.id"])
        self.assertEqual(attrs(latest[attrs(send)["judgment.link.target_span_id"]])["judgment.link.source_span_id"], send["spanId"])
        self.assertEqual(json.loads(self.trace("--live", "--dry-run"))["graph_sha256"], stored_graph(self.sink))
        self.assertIn("No new turns", self.trace("--live"))

    def export_without_native_receipts(self, driver, session, turn):
        self.db.commit()
        # The previous exporter used the projected turn and had no native helper receipts.
        with mock.patch.dict(os.environ, self.box.env, clear=True), \
                mock.patch.object(cli.export, "_native_receipts", return_value={}):
            cli.collect(self.db, self.box.home / ".t3", self.box.project, "p", "main", False)
        self.use_policy_receipt(driver, session, turn)

    def use_policy_receipt(self, driver, session, turn):
        receipt = self.box.state / "t3" / cli.spans._ident(32, driver, session, turn)
        receipt.write_text(receipt.read_text().splitlines()[0])

    def export_legacy_claude_send(self):
        self.export_without_native_receipts("claudeAgent", "review", "next")
        original, = [s for s in self.sink.spans() if s["name"] == "T3 send"]
        return original

    def test_a_sibling_delivery_cannot_erase_the_legacy_link_of_a_claude_helper(self):
        self.background_claude_send()
        rows = [json.loads(row) for row in self.claude.read_text().splitlines()]
        rows[5]["message"]["content"][1]["name"] = "mcp__t3-code__t3_thread_send"
        write_log(self.claude, rows)
        self.add("turn_items", "review", "review2", "review2", "dynamic_tool", None, "completed", json.dumps({
            "toolName": "t3-code.t3_thread_send", "nativeItemRef": {"nativeId": "sum", "strength": "strong"},
            "startedAt": iso(START + 4400), "completedAt": END,
            "output": {"threadId": "main", "messageId": "second", "runId": "main1", "delivery": "steered"},
        }))
        self.add("turn_items", "main", "main1", "main1", "user_message", None, "completed", json.dumps({
            "messageId": "second", "senderThreadId": "review", "startedAt": iso(START + 4800),
        }))
        original = self.export_legacy_claude_send()
        target = attrs(original)["judgment.link.target_span_id"]
        self.trace("--live")
        self.assertEqual(json.loads(self.trace("--live", "--dry-run"))["awaiting_link"], 1)
        latest = {s["spanId"]: s for s in self.sink.spans()}
        self.assertEqual(attrs(latest[target]).get("judgment.link.source_span_id"), original["spanId"])
        self.db.execute(f"""UPDATE {PREFIX}turn_items SET payload_json=json_set(payload_json,'$.nativeItemRef.strength','strong')
            WHERE thread_id='review' AND type='dynamic_tool'""")
        self.assertIn("model calls 0", self.trace("--live"))
        latest = {s["spanId"]: s for s in self.sink.spans()}
        send, = [s for s in latest.values() if attrs(s).get("judgment.link.target_span_id") == target]
        self.assertEqual(send["spanId"], original["spanId"])
        self.assertEqual(attrs(latest[send["parentSpanId"]])["judgment.agent_id"], "helper")
        self.assertEqual(attrs(latest[target])["judgment.link.source_span_id"], send["spanId"])
        self.assertIn("No new turns", self.trace("--live"))

    def steer_from_background_claude(self):
        self.background_claude_send()
        self.db.execute(f"""UPDATE {PREFIX}turn_items SET provider_turn_id='counter2',
            payload_json=json_set(payload_json,'$.startedAt',?,'$.inputIntent','steer','$.text','Add two')
            WHERE run_id='counter2' AND type='user_message'""", (iso(START + 2500),))
        self.db.execute(f"""UPDATE {PREFIX}turn_items SET
            payload_json=json_set(payload_json,'$.output.structuredContent.delivery','steered')
            WHERE thread_id='review' AND type='dynamic_tool'""")

    def test_an_unverified_steer_reports_a_pending_link_before_the_first_upload(self):
        self.steer_from_background_claude()
        report = json.loads(self.trace("--live", "--dry-run"))
        self.assertEqual((report["awaiting_link"], report["awaiting_sender"]), (1, 0))
        self.trace("--live")
        root, = roots(self.sink.spans())
        self.assertEqual(attrs(root)["agent.t3.snapshot"], "partial")
        message, = [s for s in self.sink.spans() if s["name"] == "T3 message"]
        self.assertNotIn("agent.t3.sender_agent_id", attrs(message))
        self.assertIn("No new turns", self.trace("--live"))

    def test_an_unverified_legacy_steer_keeps_its_message_until_the_helper_is_known(self):
        self.steer_from_background_claude()
        original = self.export_legacy_claude_send()
        message = attrs(original)["judgment.link.target_span_id"]
        self.codex_follow_up()
        self.assertEqual(json.loads(self.trace("--live", "--dry-run"))["awaiting_link"], 1)
        self.assertIn("model calls 1", self.trace("--live"))
        latest = {s["spanId"]: s for s in self.sink.spans()}
        self.assertEqual(attrs(latest[message]).get("judgment.link.source_span_id"), original["spanId"])
        self.db.execute(f"""UPDATE {PREFIX}turn_items SET payload_json=json_set(payload_json,'$.nativeItemRef.strength','strong')
            WHERE thread_id='review' AND type='dynamic_tool'""")
        self.assertIn("model calls 0", self.trace("--live"))
        latest = {s["spanId"]: s for s in self.sink.spans()}
        self.assertEqual(attrs(latest[message])["agent.t3.sender_agent_id"], "helper")
        self.assertEqual(attrs(latest[message])["judgment.link.source_span_id"], original["spanId"])
        self.assertIn("No new turns", self.trace("--live"))

    def test_a_policy_only_recipient_keeps_a_pending_steer_during_a_launch_upgrade(self):
        self.background_claude_send()
        self.db.execute(f"""UPDATE {PREFIX}turn_items SET payload_json=json_remove(json_set(payload_json,
            '$.output.structuredContent.threadId','main','$.output.structuredContent.runId','main1',
            '$.output.structuredContent.delivery','steered','$.startedAt',?,'$.completedAt',?),
            '$.output.structuredContent.taskId') WHERE thread_id='review' AND type='dynamic_tool'""",
            (iso(START + 1000), iso(START + 1500)))
        self.db.execute(f"DELETE FROM {PREFIX}turn_items WHERE run_id='counter2' AND type='user_message'")
        self.add("turn_items", "main", "main1", "main1", "user_message", None, "completed", json.dumps({
            "messageId": "note", "senderThreadId": "review", "inputIntent": "steer", "startedAt": iso(START + 1500),
        }))
        original = self.export_legacy_claude_send()
        self.use_policy_receipt("codex", "main", "t1")
        message = attrs(original)["judgment.link.target_span_id"]
        self.assertIn("model calls 0", self.trace("--live"))
        latest = {s["spanId"]: s for s in self.sink.spans()}
        self.assertEqual(attrs(latest[message]).get("judgment.link.source_span_id"), original["spanId"])
        self.assertIn("No new turns", self.trace("--live"))

    def test_claude_send_message_moves_the_task_but_keeps_both_child_requests(self):
        self.claude_resume()
        self.trace()
        first, second = [attrs(s) for s in self.sink.spans() if attrs(s)["judgment.span_kind"] == "llm"
                         and attrs(s)["judgment.agent_id"] == "helper"]
        self.assertEqual(first["gen_ai.conversation.id"], second["gen_ai.conversation.id"])
        self.assertNotEqual(first["agent.t3.run_id"], second["agent.t3.run_id"])
        self.assertEqual([m["parts"][0]["content"] for m in json.loads(second["judgment.input"])],
                         ["Remember 17", "17", "Add 4"])
        self.assertIn("21", second["judgment.output"])

    def test_claude_child_can_resume_after_a_receipt_for_an_interrupted_tool(self):
        child = self.claude_resume()
        rows = [json.loads(line) for line in self.claude.read_text().splitlines()]
        resumed = [json.loads(line) for line in child.read_text().splitlines()][2:]
        original = [dict(row, agentId="helper", isSidechain=True) for row in rows[:3]]
        write_log(child, original)
        self.db.execute(f"DELETE FROM {PREFIX}runs WHERE run_id='review2'")
        self.db.execute(f"UPDATE {PREFIX}provider_turns SET status='interrupted' WHERE provider_turn_id='review1'")
        self.db.execute(f"UPDATE {PREFIX}subagents SET run_id='review1', status='interrupted' WHERE subagent_id='task'")
        self.db.execute(f"UPDATE {PREFIX}turn_items SET run_id='review1', provider_turn_id='review1' WHERE node_id='task'")
        self.trace()
        before = len(self.sink.spans())

        write_log(child, original + resumed)
        self.add("runs", "review", "review2", 2, None, "running", "{}")
        self.db.execute(f"UPDATE {PREFIX}subagents SET run_id='review2', status='running', completed_at=NULL WHERE subagent_id='task'")
        self.db.execute(f"UPDATE {PREFIX}turn_items SET run_id='review2', provider_turn_id='review2' WHERE node_id='task'")
        self.assertIn("No new turns", self.trace("--live"))
        self.db.execute(f"UPDATE {PREFIX}runs SET completed_at=?, status='completed' WHERE run_id='review2'", (END,))
        self.db.execute(f"UPDATE {PREFIX}subagents SET completed_at=?, status='completed' WHERE subagent_id='task'", (END,))
        self.assertIn("model calls 3", self.trace())
        calls = [attrs(s) for s in self.sink.spans()[before:] if attrs(s)["judgment.span_kind"] == "llm"]
        answer, = [c for c in calls if c["judgment.agent_id"] == "helper"]
        self.assertIn("Add 4", answer["judgment.input"])
        self.assertIn("21", answer["judgment.output"])
        self.assertIn("No new turns", self.trace())
        stopped, finished = [s for s in agents(self.sink.spans()) if attrs(s)["judgment.agent_id"] == "helper"]
        self.assertEqual(stopped["status"]["code"], 2)
        self.assertNotIn("status", finished)
        self.assertNotEqual(stopped["spanId"], finished["spanId"])

    def bind_antigravity_child(self, child, run, status, start_ms=START, end_ms=START + 6000):
        self.thread(child, "antigravity", "boss")
        task = "job-" + child
        ref = {"nativeTaskRef": {"nativeId": "call_" + child, "strength": "strong"},
               "driver": "antigravity", "providerThreadId": child}
        self.add("subagents", "boss", run, task, child, None, "provider_native", status, None,
                 iso(start_ms), iso(end_ms), json.dumps(ref))
        self.add("turn_items", "boss", run, run, "subagent", task, status, "{}")

    def antigravity_follow_up(self, *, incremental):
        self.thread("boss", "antigravity")
        self.turn("boss", "antigravity", "boss:turn:1")
        child = "11111111-1111-1111-1111-111111111111"
        launch = "Duration: 1s\n" + json.dumps({"results": [{"conversationId": child, "workspaceUris": [self.box.project.as_uri()]}]})
        main = [
            request("Start"),
            response("", {"name": "invoke_subagent", "args": {"Role": "Counter", "Prompt": "Remember 17"}}),
            {"type": "GENERIC", "source": "MODEL", "content": launch}, response("Ready"),
        ]
        first = [notice("boss", "Remember 17"), response("17")]
        if incremental:
            self.antigravity_log("boss", main)
            self.antigravity_log(child, first)
            self.trace(thread="boss")
        self.turn("boss", "antigravity", "boss:turn:2", ordinal=2)
        self.bind_antigravity_child(child, "boss2", "idle", START + 3100)
        self.antigravity_log("boss", main + [
            request("Continue"),
            response("", {"name": "send_message", "args": {"Recipient": child, "Message": "Add four"}}),
            {"type": "GENERIC", "source": "MODEL", "content": "Sent"}, response("Done"),
        ])
        self.antigravity_log(child, first + [notice("boss", "Add four"), response("21")])
        self.trace(thread="boss")
        calls = [s for s in self.sink.spans() if attrs(s)["judgment.span_kind"] == "llm" and attrs(s)["judgment.agent_id"] == child]
        before, after = map(attrs, calls)
        self.assertEqual([s["name"] for s in agents(self.sink.spans()) if attrs(s)["judgment.agent_id"] == child],
                         ["Counter", "Counter"])
        self.assertEqual(calls[-1]["endTimeUnixNano"], str((START + 6000) * 1_000_000))
        self.assertEqual(before["gen_ai.conversation.id"], after["gen_ai.conversation.id"])
        self.assertNotEqual(before["agent.t3.run_id"], after["agent.t3.run_id"])
        self.assertNotIn("Add four", before["judgment.input"])
        history = json.loads(after["judgment.input"])
        self.assertEqual([m["parts"][0]["content"] for m in history], ["Remember 17", "17", "Add four"])
        self.assertIn("21", after["judgment.output"])

    def test_antigravity_matches_each_child_reply_to_the_parent_turn(self):
        self.antigravity_follow_up(incremental=False)

    def test_antigravity_child_resumes_after_a_receipt(self):
        self.antigravity_follow_up(incremental=True)

    def resumed_antigravity_child(self):
        self.thread("boss", "antigravity")
        self.turn("boss", "antigravity", "boss:turn:1")
        self.turn("boss", "antigravity", "boss:turn:2", ordinal=2)
        child = "11111111-1111-1111-1111-111111111111"
        launch = {"conversationId": child, "workspaceUris": [self.box.project.as_uri()]}
        self.antigravity_log("boss", [
            request("Start"), response("", {"name": "invoke_subagent", "args": {"Prompt": "Count"}}),
            {"type": "GENERIC", "source": "MODEL", "content": json.dumps(launch)}, response("Ready"),
            request("Continue"), response("", {"name": "send_message", "args": {"Recipient": child, "Message": "Resume"}}),
            {"type": "GENERIC", "source": "MODEL", "content": "Sent"}, response("Done"),
        ])
        return child

    def test_live_antigravity_waits_for_the_turn_that_resumed_the_child(self):
        child = self.resumed_antigravity_child()
        self.db.execute(f"UPDATE {PREFIX}runs SET completed_at=NULL, status='running' WHERE run_id='boss2'")
        first = [notice("boss", "Count"), response("17")]
        self.antigravity_log(child, first + [notice("boss", "Resume"), response("21")])
        self.assertIn("model calls 3", self.trace("--live", thread="boss"))
        self.assertIn("17", self.sink.text())
        self.assertNotIn("Resume", self.sink.text())
        self.assertIn("No new turns", self.trace("--live", thread="boss"))
        self.db.execute(f"UPDATE {PREFIX}runs SET completed_at=?, status='completed' WHERE run_id='boss2'", (END,))
        self.assertIn("model calls 3", self.trace("--live", thread="boss"))
        calls = [attrs(s) for s in self.sink.spans() if attrs(s)["judgment.span_kind"] == "llm"
                 and attrs(s)["judgment.agent_id"] == child]
        self.assertEqual(len(calls), 2)
        self.assertIn("17", calls[0]["judgment.output"])
        self.assertIn("Resume", calls[1]["judgment.input"])
        self.assertIn("21", calls[1]["judgment.output"])

    def test_live_antigravity_still_rejects_an_unmatched_child_request(self):
        child = self.resumed_antigravity_child()
        self.db.execute(f"UPDATE {PREFIX}runs SET completed_at=NULL, status='running' WHERE run_id='boss2'")
        self.antigravity_log(child, [notice("boss", "Count"), response("17"), notice("other", "Resume"), response("21")])
        self.assertIn("unmatched child request", self.trace("--live", thread="boss", success=False))
        self.assertFalse(self.sink.requests)

    def test_live_antigravity_launch_waits_for_a_helper_without_a_t3_task(self):
        self.thread("boss", "antigravity")
        self.turn("boss", "antigravity", "boss:turn:1")
        child = "11111111-1111-1111-1111-111111111111"
        launch = {"conversationId": child, "workspaceUris": [self.box.project.as_uri()]}
        self.antigravity_log("boss", [
            request("Start"), response("", {"name": "invoke_subagent", "args": {"Prompt": "Count"}}),
            {"type": "GENERIC", "source": "MODEL", "content": json.dumps(launch)}, response("Ready"),
        ])
        self.thread("worker", "antigravity", "boss")
        self.turn("worker", "antigravity", "worker:turn:1")
        self.launch("boss", "worker", "work")
        self.antigravity_log("worker", [request("Count"), response("17")])
        self.antigravity_log(child, [
            notice("boss", "Count"), response("", {"name": "mcp_t3-code_delegate_task", "args": {}}),
            {"type": "GENERIC", "source": "MODEL", "content": '{"taskId":"work","childThreadId":"worker"}'},
            response("Sent"),
        ])
        self.db.execute(f"UPDATE {PREFIX}runs SET completed_at=NULL, status='running' WHERE run_id='boss1'")
        self.assertEqual(json.loads(self.trace("--live", "--dry-run", thread="boss"))["awaiting_sender"], 1)
        self.assertIn("No new turns", self.trace("--live", thread="boss"))
        self.db.execute(f"UPDATE {PREFIX}runs SET completed_at=?, status='completed' WHERE run_id='boss1'", (END,))
        self.trace("--live", thread="boss")
        call, = [attrs(s) for s in self.sink.spans() if attrs(s)["judgment.span_kind"] == "llm"
                 and attrs(s)["gen_ai.conversation.id"] == "worker"]
        self.assertEqual(call["judgment.parent_agent_id"], child)

    def test_an_antigravity_child_can_launch_a_worker_before_the_result(self):
        child = self.resumed_antigravity_child()
        self.antigravity_log(child, [
            notice("boss", "Count"), response("", {"name": "mcp_t3-code_delegate_task", "args": {"task": "Do work"}}),
            notice("boss", "Resume"), response("17"),
        ])
        self.thread("worker", "antigravity", "boss")
        self.turn("worker", "antigravity", "worker:turn:1")
        self.launch("boss", "worker", "work")
        self.db.execute(f"""UPDATE {PREFIX}turn_items SET payload_json=json_remove(payload_json,'$.nativeItemRef')
            WHERE thread_id='boss' AND type='dynamic_tool'""")
        self.antigravity_log("worker", [request("Do work"), response("42")])
        self.db.execute(f"UPDATE {PREFIX}runs SET completed_at=NULL,status='running' WHERE run_id='boss2'")
        report = json.loads(self.trace("--live", "--dry-run", thread="boss"))
        self.assertEqual(report["awaiting_sender"], 1)
        self.trace("--live", thread="boss")
        self.assertNotIn("worker", [attrs(s).get("gen_ai.conversation.id") for s in self.sink.spans()])

    def test_antigravity_child_can_resume_after_a_tool_request_without_a_result(self):
        child = self.resumed_antigravity_child()
        self.antigravity_log(child, [notice("boss", "Count"), response("", {"name": "run_command", "args": {}}),
                                     notice("boss", "Resume"), response("17")])
        self.db.execute(f"UPDATE {PREFIX}runs SET completed_at=NULL, status='running' WHERE run_id='boss2'")
        self.assertIn("model calls 3", self.trace("--live", thread="boss"))
        self.db.execute(f"UPDATE {PREFIX}runs SET completed_at=?, status='completed' WHERE run_id='boss2'", (END,))
        self.assertIn("model calls 3", self.trace("--live", thread="boss"))
        first, last = [attrs(s) for s in self.sink.spans() if attrs(s)["judgment.span_kind"] == "llm"
                       and attrs(s)["judgment.agent_id"] == child]
        self.assertIn("run_command", first["judgment.output"])
        self.assertIn("Resume", last["judgment.input"])
        self.assertNotIn("tool_call_response", last["judgment.input"])
        self.assertIn("17", last["judgment.output"])

    def test_antigravity_child_needs_a_matching_result_step_across_messages(self):
        child = self.resumed_antigravity_child()
        log = self.antigravity_log(child, [
            notice("boss", "Count"), response("", {"name": "run_command", "args": {}}),
            notice("boss", "Resume"), {"type": "GENERIC", "source": "MODEL", "content": "Counted 17"}, response("17"),
        ])
        self.assertIn("tool step", self.trace(thread="boss", success=False))
        self.assertFalse(self.sink.requests)
        # ACP can write a result after a message that has a later step number.
        rows = [json.loads(line) for line in log.read_text().splitlines()]
        rows[2]["step_index"], rows[3]["step_index"] = 3, 2
        write_log(log, rows[:3] + rows[4:])
        self.assertIn("missing step", self.trace(thread="boss", success=False))
        self.assertFalse(self.sink.requests)
        write_log(log, rows)
        self.trace(thread="boss")
        _, resumed = [attrs(s) for s in self.sink.spans() if attrs(s)["judgment.span_kind"] == "llm"
                      and attrs(s)["judgment.agent_id"] == child]
        history = json.loads(resumed["judgment.input"])
        self.assertEqual(history[-2]["parts"][0]["response"], "Counted 17")
        self.assertEqual(history[-1]["parts"][0]["content"], "Resume")

    def unbound_antigravity_child(self, *follow_up):
        self.thread("boss", "antigravity")
        self.turn("boss", "antigravity", "boss:turn:1")
        child = "11111111-1111-1111-1111-111111111111"
        launch = {"conversationId": child, "workspaceUris": [self.box.project.as_uri()]}
        log = self.antigravity_log("boss", [
            request("Start"), response("", {"name": "invoke_subagent", "args": {"Prompt": "Count"}}),
            {"type": "GENERIC", "source": "MODEL", "content": json.dumps(launch)}, response("Done"), *follow_up,
        ])
        return child, log

    def test_antigravity_waits_for_a_reply_after_a_system_notice(self):
        child, parent = self.unbound_antigravity_child(notice("system", "Check the count"))
        rows = [notice("boss", "Count"), response("17"), notice("system", "Confirm the count")]
        self.antigravity_log(child, rows)
        self.assertIn("in-turn message", self.trace(thread="boss", success=False))
        main = [json.loads(line) for line in parent.read_text().splitlines()]
        self.antigravity_log("boss", main + [response("Checked")])
        self.assertIn("child has no reply", self.trace(thread="boss", success=False))
        self.assertFalse(self.sink.requests)
        self.antigravity_log(child, rows + [response("Confirmed")])
        self.assertIn("model calls 5", self.trace(thread="boss"))
        self.assertIn("Confirm the count", self.sink.text())

    def test_antigravity_idle_child_can_reply_after_the_first_export(self):
        child, _ = self.unbound_antigravity_child()
        log = self.antigravity_log(child, [notice("boss", "Count"), response("17")])
        rows = [json.loads(line) for line in log.read_text().splitlines()]
        rows.append(dict(notice("system", "Check again"), step_index=2, created_at=iso(START + 8000)))
        write_log(log, rows)
        self.assertIn("model calls 3", self.trace(thread="boss"))
        rows.append(dict(response("Confirmed"), step_index=3, created_at=iso(START + 10000)))
        write_log(log, rows)
        self.assertIn("model calls 1", self.trace(thread="boss"))
        self.assertIn("No new turns", self.trace(thread="boss"))
        first, last = [attrs(s) for s in self.sink.spans() if s["name"] == "gemini-4-carbon-high"
                       and attrs(s)["judgment.agent_id"] == child]
        self.assertEqual(first["gen_ai.conversation.id"], last["gen_ai.conversation.id"])
        self.assertEqual(last["agent.t3.parent_conversation_id"], "boss")
        self.assertIn("Check again", last["judgment.input"])

    def test_antigravity_child_can_start_before_the_launch_result(self):
        child, parent = self.unbound_antigravity_child()
        self.bind_antigravity_child(child, "boss1", "idle", START + 1200)
        rows = [json.loads(line) for line in parent.read_text().splitlines()]
        rows[2]["created_at"] = iso(START + 4000)
        rows[3]["created_at"] = iso(START + 4500)
        write_log(parent, rows)
        log = self.antigravity_log(child, [])
        write_log(log, [dict(notice("boss", "Count"), step_index=0, created_at=iso(START + 1300)),
                        dict(response("17"), step_index=1, created_at=iso(START + 2000))])
        self.trace(thread="boss")
        launch, = [s for s in self.sink.spans() if s["name"] == "invoke_subagent"]
        reply, = [s for s in self.sink.spans() if s["name"] == "gemini-4-carbon-high"
                  and attrs(s)["judgment.agent_id"] == child]
        self.assertLessEqual(int(launch["startTimeUnixNano"]), (START + 1300) * 1_000_000)
        self.assertEqual(int(reply["startTimeUnixNano"]), (START + 2000) * 1_000_000)
        self.assertEqual(int(launch["endTimeUnixNano"]), (START + 4000) * 1_000_000)

    def test_antigravity_parent_cannot_answer_before_the_child_sends(self):
        child, parent = self.unbound_antigravity_child()
        self.bind_antigravity_child(child, "boss1", "idle", START + 1410)
        send = {"name": "send_message", "args": {"Recipient": "boss", "Message": "Counted 17"}}
        log = self.antigravity_log(child, [notice("boss", "Count")])
        append_steps(log, iso(START + 1700), response("", send))
        append_steps(log, iso(START + 3600), {"type": "GENERIC", "source": "MODEL", "content": "Sent"}, response("Done"))
        rows = [json.loads(line) for line in parent.read_text().splitlines()]
        second = "2026-01-01T00:00:01Z"
        rows[3]["created_at"] = second
        write_log(parent, rows)
        append_steps(parent, second, notice(child, "Counted 17"), response("Confirmed"))
        self.trace(thread="boss")
        calls = [s for s in self.sink.spans() if s["name"] == "gemini-4-carbon-high"]
        sender, = [s for s in calls if "send_message" in attrs(s)["judgment.output"]]
        answer, = [s for s in calls if "Confirmed" in attrs(s)["judgment.output"]]
        self.assertLessEqual(int(sender["startTimeUnixNano"]), int(answer["startTimeUnixNano"]))
        self.assertLess(int(answer["startTimeUnixNano"]), (START + 2000) * 1_000_000)

    def background_report(self):
        child, parent = self.unbound_antigravity_child()
        self.bind_antigravity_child(child, "boss1", "idle", START + 1410, START + 9800)
        send = {"name": "send_message", "args": {"Recipient": "boss", "Message": "Counted 17"}}
        log = self.antigravity_log(child, [notice("boss", "Count")])
        append_steps(log, iso(START + 7200), response("", send))
        append_steps(log, iso(START + 8100), {"type": "GENERIC", "source": "MODEL", "content": "Sent"}, response("Done"))
        return parent, notice(child, "Counted 17")

    def test_antigravity_parent_receives_a_report_in_its_next_turn(self):
        parent, report = self.background_report()
        self.turn("boss", "antigravity", "boss:turn:2", ordinal=2)
        self.db.execute(f"UPDATE {PREFIX}provider_turns SET started_at=?, completed_at=? WHERE provider_turn_id='boss2'",
                        (iso(START + 6800), iso(START + 10000)))
        self.db.execute(f"UPDATE {PREFIX}runs SET completed_at=? WHERE run_id='boss2'", (iso(START + 10000),))
        append_steps(parent, "2026-01-01T00:00:07Z", request("Check the count"), report, response("Confirmed"))
        self.trace(thread="boss")
        send, = [s for s in self.sink.spans() if s["name"] == "send_message"]
        reply, = [s for s in self.sink.spans() if s["name"] == "gemini-4-carbon-high"
                  and "Confirmed" in attrs(s)["judgment.output"]]
        self.assertIn("Counted 17", attrs(reply)["judgment.input"])
        self.assertEqual(int(send["startTimeUnixNano"]), (START + 7200) * 1_000_000)
        self.assertLessEqual(int(send["startTimeUnixNano"]), int(reply["startTimeUnixNano"]))

    def test_antigravity_report_time_survives_an_export_before_the_reply(self):
        parent, report = self.background_report()
        append_steps(parent, iso(START + 7300), report)
        self.trace(thread="boss")
        send, = [s for s in self.sink.spans() if s["name"] == "send_message"]
        self.assertEqual(int(send["startTimeUnixNano"]), (START + 7300) * 1_000_000)
        self.assertEqual(int(send["endTimeUnixNano"]), (START + 8100) * 1_000_000)
        append_steps(parent, iso(START + 7600), response("Confirmed"))
        self.assertIn("model calls 1", self.trace(thread="boss"))
        self.assertEqual([s for s in self.sink.spans() if s["name"] == "send_message"], [send])

    def test_antigravity_child_wake_respects_the_first_export_after_metadata(self):
        child, _ = self.unbound_antigravity_child()
        self.bind_antigravity_child(child, "boss1", "idle", end_ms=START + 6400)
        log = self.antigravity_log(child, [])
        second = "2026-01-01T00:00:06Z"
        append_steps(log, second, notice("boss", "Count"), response("17"))
        self.assertIn("model calls 3", self.trace(thread="boss"))
        append_steps(log, second, {"type": "SYSTEM_MESSAGE", "source": "SYSTEM", "content": "Internal metadata"},
                     notice("system", "Check again"), response("Confirmed"))
        self.assertIn("model calls 1", self.trace(thread="boss"))
        first, last = [s for s in self.sink.spans() if s["name"] == "gemini-4-carbon-high"
                       and attrs(s)["judgment.agent_id"] == child]
        self.assertEqual(int(first["startTimeUnixNano"]), (START + 6000) * 1_000_000)
        self.assertEqual(int(first["endTimeUnixNano"]), (START + 6400) * 1_000_000)
        self.assertLessEqual(int(first["endTimeUnixNano"]), int(last["startTimeUnixNano"]))

    def test_antigravity_rounded_delivery_cannot_precede_the_sender(self):
        child, parent = self.unbound_antigravity_child()
        self.bind_antigravity_child(child, "boss1", "idle", end_ms=START + 6500)
        self.db.execute(f"UPDATE {PREFIX}provider_turns SET completed_at=? WHERE provider_turn_id='boss1'",
                        (iso(START + 6400),))
        receiver = self.antigravity_log(child, [notice("boss", "Count"), response("17")])
        self.assertIn("model calls 3", self.trace(thread="boss"))

        second = "2026-01-01T00:00:06Z"
        send = {"name": "send_message", "args": {"Recipient": child, "Message": "Add four"}}
        append_steps(parent, second, notice("system", "Adjust"), response("", send),
                     {"type": "GENERIC", "source": "MODEL", "content": "Sent"}, response("Updated"))
        append_steps(receiver, second, notice("boss", "Add four"), response("21"))
        self.assertIn("model calls 3", self.trace(thread="boss"))
        spans = self.sink.spans()
        sender, = [s for s in spans if s["name"] == "gemini-4-carbon-high" and "send_message" in attrs(s)["judgment.output"]]
        tool, = [s for s in spans if s["name"] == "send_message"]
        previous, reply = [s for s in spans if s["name"] == "gemini-4-carbon-high" and attrs(s)["judgment.agent_id"] == child]
        self.assertIn("Add four", attrs(reply)["judgment.input"])
        self.assertLessEqual(int(sender["startTimeUnixNano"]), int(tool["startTimeUnixNano"]))
        self.assertLessEqual(int(tool["startTimeUnixNano"]), int(reply["startTimeUnixNano"]))
        self.assertLessEqual(int(previous["endTimeUnixNano"]), int(reply["startTimeUnixNano"]))

    def test_stopped_antigravity_child_without_a_provider_binding_keeps_its_request(self):
        child, _ = self.unbound_antigravity_child()
        self.antigravity_log(child, [notice("boss", "Count"), response("", {"name": "run_command", "args": {}})])
        self.db.execute(f"UPDATE {PREFIX}provider_turns SET status='interrupted' WHERE provider_turn_id='boss1'")
        ref = {"nativeTaskRef": {"nativeId": "call_1", "strength": "strong"}}
        self.add("subagents", "boss", "boss1", "job", None, None, "provider_native", "interrupted",
                 None, iso(START), END, json.dumps(ref))
        self.add("turn_items", "boss", "boss1", "boss1", "subagent", "job", "interrupted", "{}")
        self.trace(thread="boss")
        call, = [attrs(s) for s in self.sink.spans() if attrs(s)["judgment.span_kind"] == "llm"
                 and attrs(s)["judgment.agent_id"] == child]
        self.assertIn("run_command", call["judgment.output"])

    def test_antigravity_launch_without_a_t3_session_binding_respects_child_settings(self):
        child, _ = self.unbound_antigravity_child()
        self.antigravity_log(child, [notice("boss", "Count"), response("17")])
        (self.box.state / "sessions").mkdir(parents=True)
        (self.box.state / "sessions" / child).write_text("off")
        self.assertIn("off", self.trace(thread="boss", success=False))
        (self.box.state / "sessions" / child).write_text("on")
        (self.box.state / "index.json").write_text(json.dumps({f"antigravity\t{child}\tstep-1": {}}))
        self.assertIn("native plugin", self.trace("--dry-run", thread="boss", success=False))
        self.assertFalse(self.sink.requests)

    def antigravity_sibling_messages(self):
        self.thread("boss", "antigravity")
        self.turn("boss", "antigravity", "boss:turn:1")
        sender = "11111111-1111-1111-1111-111111111111"
        receiver = "22222222-2222-2222-2222-222222222222"
        launched = [{"conversationId": agent, "workspaceUris": [self.box.project.as_uri()]} for agent in (sender, receiver)]
        launch = {"name": "invoke_subagent", "args": {"Subagents": [{"Prompt": "Send"}, {"Prompt": "Wait"}]}}
        success = {"type": "GENERIC", "source": "MODEL", "content": "Sent"}

        def send(text):
            return {"name": "send_message", "args": {"Recipient": receiver, "Message": text}}

        self.antigravity_log("boss", [
            request("Start"), response("", launch), dict(success, content=json.dumps(launched)),
            response("", send("First"), send("Second")), success, success, response("Done"),
        ])
        self.antigravity_log(sender, [notice("boss", "Send"), response("", send("Sibling")), success, response("OK")])
        messages = [
            notice("boss", "Wait"), response("Ready"), notice(sender, "Sibling"), response("Received"),
            notice("system", "Task finished"), notice("boss", "First"), notice("boss", "Second"),
        ]
        return sender, receiver, messages

    def test_stopped_antigravity_child_does_not_need_a_reply_when_its_sibling_completed(self):
        sender, receiver, messages = self.antigravity_sibling_messages()
        self.antigravity_log(receiver, messages)
        self.db.execute(f"UPDATE {PREFIX}provider_turns SET status='interrupted' WHERE provider_turn_id='boss1'")
        self.bind_antigravity_child(sender, "boss1", "completed")
        self.trace(thread="boss")
        replies = [attrs(s)["judgment.output"] for s in self.sink.spans() if attrs(s)["judgment.span_kind"] == "llm"
                   and attrs(s)["judgment.agent_id"] == receiver]
        self.assertEqual(len(replies), 2)
        self.assertIn("Received", replies[-1])

    def test_antigravity_preserves_sibling_and_queued_parent_messages_in_recipient_order(self):
        _, receiver, messages = self.antigravity_sibling_messages()
        self.bind_antigravity_child(receiver, "boss1", "idle")
        self.antigravity_log(receiver, messages)
        self.assertIn("reply", self.trace(thread="boss", success=False))
        self.assertFalse(self.sink.requests)
        log = self.antigravity_log(receiver, messages + [response("Both")])
        # ACP can give several deliveries and replies the same whole-second timestamp.
        write_log(log, [dict(json.loads(line), created_at="2026-01-01T00:00:03Z")
                        for line in log.read_text().splitlines()])
        self.trace(thread="boss")
        spans = [s for s in self.sink.spans() if attrs(s)["judgment.span_kind"] == "llm"
                 and attrs(s)["judgment.agent_id"] == receiver]
        for previous, current in zip(spans, spans[1:]):
            self.assertLessEqual(int(previous["endTimeUnixNano"]), int(current["startTimeUnixNano"]))
        calls = [attrs(s) for s in spans]
        self.assertEqual(len(calls), 3)
        self.assertIn("Sibling", calls[1]["judgment.input"])
        self.assertNotIn("First", calls[1]["judgment.input"])
        incoming = calls[2]["judgment.input"]
        self.assertLess(incoming.index("Task finished"), incoming.index("First"))
        self.assertLess(incoming.index("First"), incoming.index("Second"))
        self.assertEqual(calls[2]["judgment.parent_agent_id"], "boss")

    def test_interrupted_antigravity_tool_request_has_no_invented_result(self):
        self.thread("boss", "antigravity")
        self.turn("boss", "antigravity", "boss:turn:1")
        self.db.execute(f"UPDATE {PREFIX}provider_turns SET status='interrupted' WHERE provider_turn_id='boss1'")
        self.antigravity_log("boss", [request("Start"), response("", {"name": "run_command", "args": {}})])
        self.trace(thread="boss")
        call, = [attrs(s) for s in self.sink.spans() if attrs(s)["judgment.span_kind"] == "llm"]
        self.assertIn("run_command", call["judgment.output"])
        self.assertNotIn("tool_call_response", self.sink.text())

    def test_antigravity_waits_for_the_response_after_a_tool_result(self):
        self.thread("boss", "antigravity")
        self.turn("boss", "antigravity", "boss:turn:1")
        rows = [request("Count"), response("", {"name": "run_command", "args": {"CommandLine": "count"}}),
                {"type": "GENERIC", "source": "MODEL", "content": "Counted 17"}]
        self.antigravity_log("boss", rows)
        self.assertIn("final response", self.trace(thread="boss", success=False))
        self.assertFalse(self.sink.requests)
        self.antigravity_log("boss", rows + [response("The total is 17")])
        self.trace(thread="boss")
        self.assertIn("The total is 17", self.sink.text())

    def test_antigravity_failure_has_no_previous_reply(self):
        self.thread("boss", "antigravity")
        self.turn("boss", "antigravity", "boss:turn:1")
        self.antigravity_log("boss", [
            request("Start"), response("Earlier answer"), {"type": "ERROR_MESSAGE", "source": "SYSTEM"},
        ])
        self.trace(thread="boss")
        first, error = [s for s in self.sink.spans() if s["name"] == "gemini-4-carbon-high"]
        self.assertIn("Earlier answer", attrs(first)["judgment.output"])
        self.assertEqual(error["status"]["code"], 2)
        self.assertNotIn("judgment.output", attrs(error))

    def test_antigravity_validation_error_belongs_to_the_empty_response(self):
        self.thread("boss", "antigravity")
        self.turn("boss", "antigravity", "boss:turn:1")
        self.antigravity_log("boss", [
            request("Continue"), dict(response(""), output_tokens=6, thinking="No reply"),
            {"type": "ERROR_MESSAGE", "source": "SYSTEM", "error": "model output error: empty response"},
            response("Complete"),
        ])
        self.trace(thread="boss")
        failed, retry = [s for s in self.sink.spans() if attrs(s)["judgment.span_kind"] == "llm"]
        self.assertEqual(failed["status"]["code"], 2)
        self.assertEqual(attrs(failed)["gen_ai.usage.output_tokens"], "6")
        self.assertNotIn("judgment.output", attrs(failed))
        self.assertEqual(attrs(retry)["judgment.input"], attrs(failed)["judgment.input"])

    def codex_child(self, name, parent, owner_thread, run, roots):
        child_thread = name + "-thread"
        self.thread(child_thread, "codex", owner_thread)
        ref = {"nativeTaskRef": {"nativeId": "spawn:" + name, "strength": "strong"}}
        self.add("subagents", owner_thread, run, name, child_thread, None, "provider_native", "completed",
                 None, iso(START), END, json.dumps(ref))
        self.add("turn_items", owner_thread, run, run, "subagent", name, "completed", "{}")
        source = {"subagent": {"thread_spawn": {"parent_thread_id": parent}}}
        events = [("session_meta", {"id": name, "cwd": str(self.box.project), "source": source})]
        for ordinal, root in enumerate(roots, 1):
            turn = f"{name}t{ordinal}"
            events.extend([
                ("event_msg", {"type": "task_started", "turn_id": turn, "root_turn_id": root}),
                ("response_item", {"type": "message", "role": "user", "content": [{"type": "input_text", "text": turn}]}),
                ("response_item", {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": turn}]}),
                ("token_usage_record", {"response_id": turn, "usage": {"input_tokens": 5, "output_tokens": 1}}),
                ("event_msg", {"type": "task_complete", "turn_id": turn}),
            ])
        path = self.codex.with_name(f"rollout-date-{name}.jsonl")
        rows = [
            {"timestamp": iso(START + 10 * i), "type": kind, "payload": data} for i, (kind, data) in enumerate(events)
        ]
        write_log(path, rows)
        return path, rows

    def codex_follow_up(self, ordinal=2):
        turn = f"t{ordinal}"
        self.turn("main", "codex", turn, ordinal)
        rows = [json.loads(line) for line in self.codex.read_text().splitlines()]
        start = START + 10 * len(rows)
        rows.extend([
            {"timestamp": iso(start), "type": "turn_context", "payload": {"turn_id": turn, "model": "gpt-5"}},
            {"timestamp": iso(start + 10), "type": "response_item", "payload": {
                "type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "Done"}]}},
            {"timestamp": iso(start + 20), "type": "token_usage_record", "payload": {"usage": {"output_tokens": 1}}},
            {"timestamp": iso(start + 21), "type": "event_msg", "payload": {"type": "task_complete", "turn_id": turn}},
        ])
        write_log(self.codex, rows)

    def test_codex_waits_for_the_child_completion_before_it_writes_receipts(self):
        path, rows = self.codex_child("helper", "main", "main", "main1", ["t1"])
        write_log(path, rows[:-1])
        self.assertIn("completion", self.trace(success=False))
        self.assertFalse(self.sink.requests)
        write_log(path, rows)
        self.assertIn("conversations in trace 3", self.trace())
        self.assertIn("No new turns", self.trace())

    def test_codex_child_uses_native_times_for_both_turns_after_a_resume(self):
        self.codex_follow_up()
        path, rows = self.codex_child("helper", "main", "main", "main2", ["t1", "t2"])
        stop = next(i for i, row in enumerate(rows) if row["payload"].get("type") == "task_complete")
        rows[stop]["payload"]["type"] = "turn_aborted"
        rows.insert(stop + 1, {"timestamp": iso(START + 55), "type": "world_state", "payload": {}})
        rows.append({"timestamp": END, "type": "world_state", "payload": {}})
        write_log(path, rows)
        self.trace()
        child = [s for s in agents(self.sink.spans()) if attrs(s)["judgment.agent_id"] == "helper"]
        intervals = [(int(s["startTimeUnixNano"]) // 1_000_000, int(s["endTimeUnixNano"]) // 1_000_000) for s in child]
        self.assertEqual(intervals, [(START + 10, START + 50), (START + 60, START + 100)])
        self.assertEqual(child[0]["status"]["code"], 2)

    def test_new_codex_helper_without_a_log_does_not_block_an_independent_worker(self):
        self.db.execute(f"UPDATE {PREFIX}runs SET completed_at=NULL,status='running' WHERE run_id='review1'")
        self.trace("--live")
        self.codex_follow_up()
        self.db.execute(f"UPDATE {PREFIX}runs SET completed_at=NULL,status='running' WHERE run_id='main2'")
        path, rows = self.codex_child("helper", "main", "main", "main2", ["t2"])
        path.unlink()
        self.db.execute(f"UPDATE {PREFIX}subagents SET completed_at=NULL,status='running' WHERE subagent_id='helper'")
        self.db.execute(f"UPDATE {PREFIX}runs SET completed_at=?,status='completed' WHERE run_id='review1'", (END,))
        self.assertIn("model calls 2", self.trace("--live"))
        path.touch()
        self.assertIn("No new turns", self.trace("--live"))
        self.db.execute(f"UPDATE {PREFIX}runs SET completed_at=?,status='completed' WHERE run_id='main2'", (END,))
        self.db.execute(f"UPDATE {PREFIX}subagents SET completed_at=?,status='completed' WHERE subagent_id='helper'", (END,))
        self.assertIn("transcript", self.trace("--live", success=False))
        write_log(path, rows)
        self.assertIn("model calls 2", self.trace("--live"))
        self.assertIn("No new turns", self.trace("--live"))

    def test_codex_can_cancel_a_helper_before_its_first_turn(self):
        path, _ = self.codex_child("helper", "main", "main", "main1", ["t1"])
        path.unlink()
        self.db.execute(f"UPDATE {PREFIX}subagents SET status='cancelled' WHERE subagent_id='helper'")
        self.assertIn("model calls 3", self.trace("--live"))
        self.assertIn("No new turns", self.trace())

    def test_live_resumed_codex_child_keeps_earlier_calls_while_a_sibling_finishes(self):
        log, rows = self.codex_child("helper", "main", "main", "main1", ["t1", "t2"])
        write_log(log, rows[:6])
        self.db.execute(f"UPDATE {PREFIX}runs SET completed_at=NULL WHERE run_id='review1'")
        self.trace("--live")
        self.codex_follow_up()
        self.db.execute(f"UPDATE {PREFIX}subagents SET run_id='main2', status='running', completed_at=NULL "
                        "WHERE subagent_id='helper'")
        self.db.execute(f"UPDATE {PREFIX}turn_items SET run_id='main2', provider_turn_id='main2' WHERE node_id='helper'")
        self.db.execute(f"UPDATE {PREFIX}runs SET completed_at=NULL WHERE run_id='main2'")
        self.db.execute(f"UPDATE {PREFIX}runs SET completed_at=? WHERE run_id='review1'", (END,))
        write_log(log, rows[:-1])
        self.assertIn("model calls 2", self.trace("--live"))
        report = json.loads(self.trace("--live", "--dry-run"))
        self.assertEqual(len(report["conversations"]), 3)
        self.assertNotIn("helpert2", self.sink.text())
        self.db.execute(f"UPDATE {PREFIX}runs SET completed_at=?", (END,))
        self.db.execute(f"UPDATE {PREFIX}subagents SET completed_at=?, status='completed'", (END,))
        write_log(log, rows)
        self.trace("--live")
        calls = [attrs(s)["gen_ai.response.id"] for s in self.sink.spans()
                 if attrs(s).get("judgment.agent_id") == "helper" and attrs(s)["judgment.span_kind"] == "llm"]
        self.assertEqual(calls, ["helpert1", "helpert2"])

    def test_live_claude_resume_keeps_only_the_closed_child_reply(self):
        child = self.claude_resume()
        self.db.execute(f"UPDATE {PREFIX}runs SET completed_at=NULL WHERE run_id='review2'")
        self.db.execute(f"UPDATE {PREFIX}subagents SET completed_at=NULL, status='running' WHERE subagent_id='task'")
        write_log(child, [json.loads(line) for line in child.read_text().splitlines()[:-1]])
        self.trace("--live")
        calls = [attrs(s) for s in self.sink.spans() if attrs(s).get("judgment.agent_id") == "helper"
                 and attrs(s)["judgment.span_kind"] == "llm"]
        self.assertEqual(len(calls), 1)
        self.assertIn("17", calls[0]["judgment.output"])
        self.assertNotIn("Add 4", self.sink.text())

    def test_live_resume_waits_for_the_provider_turn_of_a_moved_helper(self):
        self.claude_resume()
        self.db.execute(f"UPDATE {PREFIX}runs SET completed_at=NULL WHERE run_id='review2'")
        self.db.execute(f"DELETE FROM {PREFIX}provider_turns WHERE provider_turn_id='review2'")
        self.db.execute(f"UPDATE {PREFIX}turn_items SET provider_turn_id=NULL WHERE node_id='task'")
        self.assertIn("native task", self.trace("--live", success=False))
        self.assertFalse(self.sink.requests)

    def test_live_peer_waits_for_a_background_helper_from_an_earlier_turn(self):
        self.peer()
        self.claude_child(self.box.project)
        self.turn("review", "claudeAgent", "next", ordinal=2)
        self.db.execute(f"UPDATE {PREFIX}subagents SET status='running', completed_at=NULL WHERE subagent_id='inspect'")
        self.db.execute(f"UPDATE {PREFIX}runs SET completed_at=NULL WHERE run_id='review2'")
        self.db.execute(f"UPDATE {PREFIX}turn_items SET run_id='review2',provider_turn_id='review2' "
                        "WHERE thread_id='review' AND type='dynamic_tool'")
        self.trace("--live")
        self.assertNotIn("Add four", self.sink.text())
        self.assertEqual(json.loads(self.trace("--live", "--dry-run"))["awaiting_sender"], 1)

    def test_live_follow_up_cannot_skip_an_earlier_message_awaiting_its_sender(self):
        self.peer()
        self.claude_child(self.box.project)
        self.turn("counter", "antigravity", "counter:turn:3", ordinal=3)
        self.db.execute(f"UPDATE {PREFIX}runs SET completed_at=NULL WHERE run_id='review1'")
        self.trace("--live")
        self.assertEqual(json.loads(self.trace("--live", "--dry-run"))["awaiting_sender"], 2)
        self.assertNotIn("Add four", self.sink.text())
        self.assertNotIn("Add two", self.sink.text())
        self.db.execute(f"UPDATE {PREFIX}runs SET completed_at=? WHERE run_id='review1'", (END,))
        self.trace("--live")
        calls = [attrs(s) for s in self.sink.spans() if s["name"] == "gemini-4-carbon-high"]
        self.assertEqual(len(calls), 3)
        self.assertIn("Add four", calls[1]["judgment.input"])
        self.assertIn("Add two", calls[2]["judgment.input"])

    def test_stopped_codex_child_without_a_terminal_record_can_resume_after_export(self):
        path, rows = self.codex_child("helper", "main", "main", "main1", ["t1", "t2"])
        stop = next(i for i, row in enumerate(rows) if row["payload"].get("type") == "task_complete")
        rows[stop] = {"timestamp": iso(START + 55), "type": "world_state", "payload": {}}
        write_log(path, rows[:stop + 1])
        self.db.execute(f"UPDATE {PREFIX}subagents SET status='interrupted', completed_at=? WHERE subagent_id='helper'",
                        (iso(START + 45),))
        self.trace()
        first, = [s for s in agents(self.sink.spans()) if attrs(s)["judgment.agent_id"] == "helper"]
        self.assertEqual(int(first["endTimeUnixNano"]) // 1_000_000, START + 40)
        self.assertEqual(first["status"]["code"], 2)

        self.codex_follow_up()
        self.db.execute(f"UPDATE {PREFIX}subagents SET run_id='main2', status='completed', completed_at=? "
                        "WHERE subagent_id='helper'", (END,))
        self.db.execute(f"UPDATE {PREFIX}turn_items SET run_id='main2', provider_turn_id='main2' WHERE node_id='helper'")
        write_log(path, rows)
        self.trace()
        self.assertIn("No new turns", self.trace())
        calls = [attrs(s) for s in self.sink.spans() if attrs(s).get("judgment.agent_id") == "helper"
                 and attrs(s)["judgment.span_kind"] == "llm"]
        self.assertEqual([c["gen_ai.response.id"] for c in calls], ["helpert1", "helpert2"])
        self.assertEqual(len({c["gen_ai.conversation.id"] for c in calls}), 1)

    def test_stopped_codex_child_does_not_use_an_earlier_completion_in_the_same_parent_turn(self):
        path, rows = self.codex_child("helper", "main", "main", "main1", ["t1", "t1"])
        rows[-1] = {"timestamp": END, "type": "world_state", "payload": {}}
        write_log(path, rows)
        self.db.execute(f"UPDATE {PREFIX}subagents SET status='interrupted' WHERE subagent_id='helper'")
        self.trace()
        child, = [s for s in agents(self.sink.spans()) if attrs(s)["judgment.agent_id"] == "helper"]
        self.assertEqual(int(child["endTimeUnixNano"]) // 1_000_000, START + 90)

    def test_codex_child_can_resume_a_stopped_call_in_the_same_parent_turn(self):
        path, rows = self.codex_child("helper", "main", "main", "main1", ["t1", "t1"])
        rows.remove(next(row for row in rows if row["payload"].get("type") == "task_complete"))
        write_log(path, rows)
        self.trace()
        calls = [attrs(s)["gen_ai.response.id"] for s in self.sink.spans()
                 if attrs(s).get("judgment.agent_id") == "helper" and attrs(s)["judgment.span_kind"] == "llm"]
        self.assertEqual(calls, ["helpert1", "helpert2"])

    def test_resumed_codex_child_and_grandchild_use_their_original_root_turns(self):
        self.codex_follow_up()
        self.codex_child("helper", "main", "main", "main2", ["t1", "t2"])
        self.codex_child("nested", "helper", "helper-thread", None, ["t1"])
        self.trace()
        spans = self.sink.spans()
        first, second = [s for s in agents(spans) if attrs(s)["judgment.agent_id"] == "helper"]
        grandchild, = [s for s in agents(spans) if attrs(s)["judgment.agent_id"] == "nested"]
        self.assertEqual(grandchild["parentSpanId"], first["spanId"])
        nested, = [attrs(s) for s in spans if s.get("parentSpanId") == grandchild["spanId"]]
        self.assertEqual(nested["agent.t3.parent_conversation_id"], attrs(first)["gen_ai.conversation.id"])
        self.assertEqual(attrs(first)["gen_ai.conversation.id"], attrs(second)["gen_ai.conversation.id"])
        calls = {attrs(s)["gen_ai.response.id"]: s["parentSpanId"] for s in spans
                 if attrs(s)["judgment.span_kind"] == "llm" and attrs(s)["judgment.agent_id"] in ("helper", "nested")}
        self.assertEqual(calls, {"helpert1": first["spanId"], "helpert2": second["spanId"], "nestedt1": grandchild["spanId"]})

    def test_stopped_codex_grandchild_keeps_its_status_when_only_the_parent_resumes(self):
        self.codex_follow_up()
        self.codex_child("helper", "main", "main", "main2", ["t1", "t2"])
        path, rows = self.codex_child("nested", "helper", "helper-thread", None, ["t1"])
        write_log(path, rows[:-1])
        self.assertIn("completion", self.trace(success=False))
        self.assertFalse(self.sink.requests)
        self.db.execute(f"UPDATE {PREFIX}subagents SET status='interrupted' WHERE subagent_id='nested'")
        self.trace()
        child, = [s for s in agents(self.sink.spans()) if attrs(s)["judgment.agent_id"] == "nested"]
        self.assertEqual(child["status"]["code"], 2)
        self.assertEqual(int(child["endTimeUnixNano"]) // 1_000_000, START + 40)

    def test_resumed_grandchild_keeps_its_parent_conversation_when_the_parent_is_idle(self):
        self.codex_follow_up()
        self.codex_child("helper", "main", "main", "main1", ["t1"])
        self.codex_child("nested", "helper", "helper-thread", None, ["t1", "t2"])
        self.trace()
        calls = [attrs(s) for s in self.sink.spans() if attrs(s)["judgment.span_kind"] == "llm"]
        helper, = [c["gen_ai.conversation.id"] for c in calls if c["judgment.agent_id"] == "helper"]
        nested = [c for c in calls if c["judgment.agent_id"] == "nested"]
        self.assertEqual(len(nested), 2)
        self.assertEqual({c["judgment.parent_agent_id"] for c in nested}, {"helper"})
        self.assertEqual({c["agent.t3.parent_conversation_id"] for c in nested}, {helper})

    def test_native_codex_child_keeps_a_billed_attempt_without_a_reply(self):
        path, rows = self.codex_child("helper", "main", "main", "main1", ["t1"])
        rows[-2]["payload"].update(model="gpt-5", session_id="main", thread_id="helper", root_turn_id="t1", turn_id="helpert1")
        attempt = dict(rows[-2]["payload"], response_id="interrupted", usage={"input_tokens": 6, "output_tokens": 1})
        rows.insert(3, {"timestamp": iso(START + 25), "type": "token_usage_record", "payload": attempt})
        write_log(path, rows)
        self.trace()
        failed, retry = [s for s in self.sink.spans() if attrs(s).get("judgment.agent_id") == "helper"
                         and attrs(s)["judgment.span_kind"] == "llm"]
        self.assertEqual(attrs(failed)["error.type"], "IncompleteResponse")
        self.assertEqual(attrs(failed)["gen_ai.usage.input_tokens"], "6")
        self.assertNotIn("judgment.output", attrs(failed))
        self.assertEqual(attrs(failed)["judgment.input"], attrs(retry)["judgment.input"])
        self.assertLessEqual(int(failed["endTimeUnixNano"]), int(retry["startTimeUnixNano"]))

    def test_codex_waits_for_the_resumed_child_before_saving_the_parent_receipt(self):
        self.codex_follow_up()
        path, rows = self.codex_child("helper", "main", "main", "main2", ["t1", "t2"])
        second = next(i for i, row in enumerate(rows) if row["payload"].get("turn_id") == "helpert2")
        write_log(path, rows[:second])
        self.assertIn("child turn", self.trace(success=False))
        self.assertFalse(self.sink.requests)
        write_log(path, rows)
        self.trace()
        self.assertIn("No new turns", self.trace())
        calls = [attrs(s)["gen_ai.response.id"] for s in self.sink.spans()
                 if attrs(s).get("judgment.agent_id") == "helper" and attrs(s)["judgment.span_kind"] == "llm"]
        self.assertEqual(calls, ["helpert1", "helpert2"])

    def test_codex_checks_each_native_child_turn_even_when_the_parent_turn_did_not_change(self):
        path, rows = self.codex_child("helper", "main", "main", "main1", ["t1", "t1"])
        second = next(i for i, row in enumerate(rows) if row["payload"].get("turn_id") == "helpert2")
        self.db.execute(f"UPDATE {PREFIX}provider_threads SET payload_json=json_set(payload_json,"
                        "'$.nativeThreadRef.nativeId', 'helper') WHERE thread_id='helper-thread'")
        self.db.execute(f"UPDATE {PREFIX}subagents SET payload_json=json_set(payload_json, '$.driver', 'codex',"
                        "'$.providerThreadId', 'helper-thread') WHERE subagent_id='helper'")
        for ordinal, turn in enumerate(("helpert1", "helpert2"), 1):
            ref = {"driver": "codex", "nativeId": turn, "strength": "strong"}
            self.add("provider_turns", "helper-thread", "helper-thread", None, turn, ordinal, "completed",
                     iso(START), END, json.dumps({"nativeTurnRef": ref}))
        write_log(path, rows[:second])
        for status in ("completed", "interrupted", "cancelled", "failed"):
            with self.subTest(status=status):
                self.db.execute(f"UPDATE {PREFIX}provider_turns SET status=? WHERE provider_turn_id='helpert2'", (status,))
                self.assertIn("child turn", self.trace(success=False))
        self.assertFalse(self.sink.requests)
        write_log(path, rows)
        self.assertIn("model calls 5", self.trace())
        self.assertIn("No new turns", self.trace())

    def test_codex_rejects_an_unassigned_turn_before_a_resumed_child_turn(self):
        self.codex_follow_up()
        path, rows = self.codex_child("helper", "main", "main", "main2", ["t1", "t2"])
        del rows[1]["payload"]["root_turn_id"]
        write_log(path, rows)
        self.assertIn("parent turn", self.trace(success=False))
        self.assertFalse(self.sink.requests)

    def test_codex_rejects_a_child_turn_that_names_itself_as_its_parent(self):
        path, rows = self.codex_child("helper", "main", "main", "main1", ["t1", "t1"])
        second = next(row for row in rows if row["payload"].get("turn_id") == "helpert2")
        second["payload"]["root_turn_id"] = "helpert2"
        write_log(path, rows)
        self.assertIn("parent turn", self.trace(success=False))
        self.assertFalse(self.sink.requests)

    def test_codex_requires_a_fork_boundary_to_exclude_copied_child_turns(self):
        _, parent = self.codex_child("helper", "main", "main", "main1", ["t1"])
        path, rows = self.codex_child("nested", "helper", "helper-thread", None, ["t1"])
        inherited = parent[1:]
        rows[1:1] = inherited
        for ordinal, row in enumerate(rows):
            row["ordinal"] = ordinal
        write_log(path, rows)
        self.assertIn("same turn", self.trace(success=False))
        self.assertFalse(self.sink.requests)
        rows[0]["payload"]["subagent_history_start_ordinal"] = len(inherited) + 1
        write_log(path, rows)
        self.assertIn("model calls 5", self.trace())

    def test_native_child_cannot_cross_workspace_boundaries(self):
        self.codex_child("helper", "main", "main", "main1", ["t1"])
        self.db.execute(f"UPDATE {PREFIX}threads SET project_id='other' WHERE thread_id='helper-thread'")
        self.assertIn("workspace", self.trace(success=False))
        self.assertFalse(self.sink.requests)

    def test_native_child_with_its_own_session_override_can_block_the_export(self):
        self.codex_child("helper", "main", "main", "main1", ["t1"])
        (self.box.state / "sessions").mkdir(parents=True)
        (self.box.state / "sessions/helper").write_text("off")
        self.assertIn("off", self.trace(success=False))
        self.db.execute(f"UPDATE {PREFIX}provider_threads SET payload_json=json_set(payload_json, '$.nativeThreadRef.nativeId', "
                        "'helper') WHERE thread_id='helper-thread'")
        self.db.execute(f"UPDATE {PREFIX}subagents SET payload_json=json_set(payload_json, '$.driver', 'codex', "
                        "'$.providerThreadId', 'helper-thread') WHERE subagent_id='helper'")
        self.assertIn("off", self.trace(success=False))
        self.assertFalse(self.sink.requests)

    def test_worktree_requires_its_own_matching_project_settings(self):
        tree = self.box.home / "isolated"
        (tree / ".judgment").mkdir(parents=True)
        self.db.execute(f"UPDATE {PREFIX}threads SET payload_json=json_set(payload_json, '$.worktreePath', ?) WHERE thread_id='review'",
                        (str(tree),))
        self.claude.write_text(self.claude.read_text().replace(str(self.box.project), str(tree)))
        self.assertIn("worktree", self.trace(success=False))
        (tree / ".judgment/tracing.json").write_text('{"capture": "metadata"}')
        self.assertIn("worktree", self.trace(success=False))
        self.assertFalse(self.sink.requests)
        (tree / ".judgment/tracing.json").write_text('{"enabled": true}')
        self.trace()
        self.assertEqual(len(agents(self.sink.spans())), 2)

    def test_new_turn_keeps_the_first_sanitized_user(self):
        self.peer()
        self.box.set_tracing({"redactPatterns": ["test-user"]})
        self.trace()
        saved = attrs(roots(self.sink.spans())[0])["judgment.customer_user_id"]
        self.assertNotIn("test-user", self.box.state_text())
        self.assertNotIn("test-user", saved)
        self.box.env["JUDGMENT_CUSTOMER_USER_ID"] = "second-user"
        self.turn("counter", "antigravity", "counter:turn:3", ordinal=3)
        self.assertIn("Sent antigravity", self.trace())
        self.assertEqual({attrs(s)["judgment.customer_user_id"] for s in self.sink.spans()}, {saved})

    def test_follow_up_adds_only_new_calls_and_extends_the_same_trace(self):
        self.peer()
        self.trace()
        original = self.sink.spans()
        root, = roots(original)
        self.turn("counter", "antigravity", "counter:turn:3", ordinal=3)
        self.db.execute(f"UPDATE {PREFIX}provider_turns SET completed_at=? WHERE provider_turn_id='counter3'",
                        (iso(START + 9000),))
        self.assertIn("model calls 1 · conversations in trace 3", self.trace())
        self.assertIn("No new turns", self.trace())
        added = self.sink.spans()[len(original):]
        updated, = roots(added)
        self.assertEqual(root["spanId"], updated["spanId"])
        self.assertEqual({s["traceId"] for s in added}, {root["traceId"]})
        self.assertGreater(int(updated["endTimeUnixNano"]), int(root["endTimeUnixNano"]))
        self.assertGreater(int(attrs(updated)["judgment.update_id"]), int(attrs(root)["judgment.update_id"]))
        call, = [s for s in added if attrs(s)["judgment.span_kind"] == "llm"]
        self.assertEqual(attrs(call)["gen_ai.conversation.id"], "counter")
        self.assertIn("Add two", attrs(call)["judgment.input"])
        self.assertIn("21", attrs(call)["judgment.input"])

    def test_disabled_or_invalid_settings_block_the_export(self):
        self.box.env["JUDGMENT_TRACING"] = "off"
        self.assertIn("Enable tracing", self.trace(success=False))
        del self.box.env["JUDGMENT_TRACING"]
        self.box.set_tracing({"enabled": False})
        self.assertIn("Enable tracing", self.trace(success=False))
        self.box.set_tracing({"redactPatterns": ["("]})
        self.assertIn("invalid redaction", self.trace(success=False))
        self.assertFalse(self.sink.requests)

    def steer_review(self, sender):
        result = {"threadId": "review", "runId": "review1", "messageId": "note", "delivery": "steered"}
        self.add("turn_items", sender, sender + "1", sender + "1", "dynamic_tool", None, "completed", json.dumps({
            "toolName": "t3-code.t3_thread_send", "nativeItemRef": {"nativeId": "steer", "strength": "strong"},
            "startedAt": iso(START), "completedAt": END,
            "output": result,
        }))
        self.add("turn_items", "review", "review1", "review1", "user_message", None, "completed",
                 json.dumps({"messageId": "note", "senderThreadId": sender, "startedAt": iso(START + 2500)}))
        return result

    def test_steer_keeps_the_launch_link_and_adds_one_delivery(self):
        self.steer_review("main")
        self.trace()
        spans = self.sink.spans()
        launch, = [s for s in spans if s["name"] == "delegate_task"]
        review = agents(spans)[1]
        delivery, = [s for s in spans if s["name"] == "T3 message"]
        self.assertEqual(attrs(review)["judgment.link.source_span_id"], launch["spanId"])
        self.assertEqual(attrs(review)["agent.t3.task_id"], attrs(launch)["agent.t3.task_id"])
        self.assertNotIn("agent.t3.message_id", attrs(review))
        self.assertEqual(delivery["parentSpanId"], review["spanId"])
        sender, = [s for s in spans if attrs(s).get("agent.t3.delivery") == "steered"]
        self.assertEqual(attrs(sender)["judgment.link.target_span_id"], delivery["spanId"])
        self.assertEqual(attrs(sender)["agent.t3.message_id"], attrs(delivery)["agent.t3.message_id"])

    def test_a_local_upgrade_connects_a_late_send_between_two_accepted_turns(self):
        self.trace()
        for receipt in (self.box.state / "t3").iterdir():
            if receipt.is_file() and len(receipt.name) == 32:
                receipt.write_text(receipt.read_text().splitlines()[0])
        self.steer_review("main")
        self.assertIn("model calls 0", self.trace("--live"))
        self.assertIn("No new turns", self.trace("--live"))
        latest = {s["spanId"]: s for s in self.sink.spans()}
        delivery, = [s for s in latest.values() if s["name"] == "T3 message"]
        sender = latest[attrs(delivery)["judgment.link.source_span_id"]]
        self.assertEqual(attrs(sender)["judgment.link.target_span_id"], delivery["spanId"])

    def antigravity_planner(self):
        self.thread("planner", "antigravity")
        self.turn("planner", "antigravity", "planner:turn:1")
        result = {"taskId": "native-id", "childThreadId": "review", "childRunId": "review1"}
        return self.antigravity_log("planner", [
            request("Ask"), response("", {"name": "mcp_t3-code_delegate_task", "args": {}}),
            {"type": "GENERIC", "source": "MODEL", "content": "Duration: 0.42s\n" + json.dumps(result)}, response("17"),
        ])

    def launch_from_planner(self):
        self.db.execute(f"UPDATE {PREFIX}threads SET payload_json=json_set(payload_json,'$.lineage.parentThreadId','planner') "
                        "WHERE thread_id='review'")
        self.launch("planner", "review", "native-id")

    def use_legacy_planner_receipt(self):
        # The previous release only stored the policy and the span IDs for this turn.
        state = self.box.state / "t3"
        for folder in ("checkpoints", "revisions"):
            entry, = (state / folder).iterdir()
            entry.unlink()
        receipt = state / cli.spans._ident(32, "antigravity", "planner", "planner:turn:1")
        original = [line.partition(":")[0] for line in receipt.read_text().splitlines()]
        receipt.write_text("\n".join(original))

    def test_an_antigravity_upgrade_preserves_the_step_before_t3_confirms_the_launch(self):
        self.antigravity_planner()
        self.trace(thread="planner")
        self.use_legacy_planner_receipt()
        self.launch_from_planner()
        self.assertIn("model calls 2", self.trace("--live", thread="planner"))
        self.assertIn("No new turns", self.trace("--live", thread="planner"))
        first, linked = [s for s in self.sink.spans() if s["name"] == "mcp_t3-code_delegate_task"]
        self.assertEqual(linked["spanId"], first["spanId"])
        self.assertIn("judgment.link.target_span_id", attrs(linked))

    def test_a_stronger_antigravity_tool_id_keeps_the_published_step_in_later_requests(self):
        log = self.antigravity_planner()
        self.launch_from_planner()
        self.db.execute(f"UPDATE {PREFIX}turn_items SET payload_json=json_set(payload_json,'$.nativeItemRef.strength','weak') "
                        "WHERE thread_id='planner' AND type='dynamic_tool'")
        self.trace("--live", thread="planner")
        self.db.execute(f"UPDATE {PREFIX}turn_items SET payload_json=json_set(payload_json,'$.nativeItemRef.strength','strong') "
                        "WHERE thread_id='planner' AND type='dynamic_tool'")
        self.assertIn("No new turns", self.trace(thread="planner"))
        checkpoint, = (self.box.state / "t3/checkpoints").iterdir()
        checkpoint.unlink()
        self.turn("planner", "antigravity", "planner:turn:2", ordinal=2)
        append_steps(log, END, request("Confirm"), response("17"))
        self.assertIn("model calls 1", self.trace("--live", thread="planner"))
        spans = self.sink.spans()
        tool, = [attrs(s) for s in spans if s["name"] == "mcp_t3-code_delegate_task"]
        self.assertEqual(tool["gen_ai.tool.call.id"], "step-2")
        calls = [attrs(s) for s in spans if s["name"] == "gemini-4-carbon-high"]
        parts = [part for msg in json.loads(calls[-1]["judgment.input"]) for part in msg["parts"]]
        self.assertEqual([p["id"] for p in parts if p["type"].startswith("tool_call")], ["step-2", "step-2"])
        self.assertIn("Duration: 0.42s", calls[-1]["judgment.input"])

    def test_an_upgrade_keeps_an_antigravity_step_for_a_send_outside_the_tree(self):
        self.thread("planner", "antigravity")
        self.turn("planner", "antigravity", "planner:turn:1")
        result = {"threadId": "external", "messageId": "outside", "runId": "external1", "delivery": "started"}
        self.antigravity_log("planner", [
            request("Send"), response("", {"name": "mcp_t3-code_t3_thread_send", "args": {}}),
            {"type": "GENERIC", "source": "MODEL", "content": json.dumps(result)}, response("Sent"),
        ])
        self.trace(thread="planner")
        self.use_legacy_planner_receipt()
        self.add("turn_items", "planner", "planner1", "planner1", "dynamic_tool", None, "completed", json.dumps({
            "toolName": "t3-code.t3_thread_send", "nativeItemRef": {"nativeId": "native", "strength": "strong"},
            "output": result,
        }))
        self.assertIn("No new turns", self.trace("--live", thread="planner"))
        self.assertEqual(json.loads(self.trace("--live", "--dry-run", thread="planner"))["links"], 0)

    def test_a_canceled_steer_keeps_the_accepted_antigravity_call_id(self):
        self.thread("sender", "antigravity", "main")
        self.turn("sender", "antigravity", "sender:turn:1")
        self.launch("main", "sender", "start")
        result = self.steer_review("sender")
        self.antigravity_log("sender", [
            request("Send"), response("", {"name": "mcp_t3-code_t3_thread_send", "args": {}}),
            {"type": "GENERIC", "source": "MODEL", "content": json.dumps(result)}, response("Sent"),
        ])
        self.db.execute(f"UPDATE {PREFIX}runs SET completed_at=NULL,status='running' WHERE run_id='review1'")
        self.db.execute(f"""UPDATE {PREFIX}turn_items SET status='pending',
                            payload_json=json_set(payload_json,'$.inputIntent','steer')
                            WHERE json_extract(payload_json,'$.messageId')='note'""")
        self.trace("--live")
        self.db.execute(f"UPDATE {PREFIX}turn_items SET status='cancelled' WHERE status='pending'")
        self.db.execute(f"UPDATE {PREFIX}runs SET completed_at=?,status='completed' WHERE run_id='review1'", (END,))
        self.assertIn("model calls 2", self.trace("--live"))
        self.assertIn("No new turns", self.trace())
        sent, = [attrs(s) for s in self.sink.spans() if s["name"] == "mcp_t3-code_t3_thread_send"]
        self.assertEqual(sent["gen_ai.tool.call.id"], "steer")
        self.assertFalse(any(s["name"] == "T3 message" for s in self.sink.spans()))

    def test_antigravity_wrapper_links_only_the_first_send_to_the_recipient(self):
        self.thread("sender", "antigravity", "main")
        self.turn("sender", "antigravity", "sender:turn:1")
        self.launch("main", "sender", "start")
        result = self.steer_review("sender")
        call = {"name": "mcp_t3-code_tool_call", "args": {"name": "t3_thread_send", "arguments": {"threadId": "review"}}}
        reply = {"type": "GENERIC", "source": "MODEL", "content": json.dumps(result)}
        self.antigravity_log("sender", [
            request("Send the note"), response("", call), reply, response("", call), reply, response("Delivered"),
        ])
        self.trace()
        spans = self.sink.spans()
        self.assertEqual([attrs(s)["gen_ai.tool.call.id"] for s in spans if s["name"] == call["name"]], ["steer", "step-4"])
        sender, = [s for s in spans if attrs(s).get("agent.t3.delivery") == "steered"]
        delivery, = [s for s in spans if s["name"] == "T3 message"]
        self.assertEqual(sender["name"], call["name"])
        self.assertEqual(attrs(sender)["gen_ai.tool.call.id"], "steer")
        self.assertEqual(attrs(delivery)["judgment.link.source_span_id"], sender["spanId"])
        self.assertEqual(attrs(delivery)["agent.t3.sender_agent_id"], "sender")

    def test_live_steer_waits_for_the_native_sender_before_it_names_the_agent(self):
        self.thread("sender", "antigravity", "main")
        self.turn("sender", "antigravity", "sender:turn:1")
        self.launch("main", "sender", "start")
        result = self.steer_review("sender")
        child = "11111111-1111-1111-1111-111111111111"
        launch = {"conversationId": child, "workspaceUris": [self.box.project.as_uri()]}
        self.antigravity_log("sender", [
            request("Start"), response("", {"name": "invoke_subagent", "args": {"Prompt": "Send"}}),
            {"type": "GENERIC", "source": "MODEL", "content": json.dumps(launch)}, response("Done"),
        ])
        self.antigravity_log(child, [
            notice("sender", "Send"), response("", {"name": "mcp_t3-code_t3_thread_send", "args": {}}),
            {"type": "GENERIC", "source": "MODEL", "content": json.dumps(result)}, response("Sent"),
        ])
        self.db.execute(f"UPDATE {PREFIX}runs SET completed_at=NULL, status='running' WHERE run_id='sender1'")
        self.trace("--live")
        first, = [s for s in self.sink.spans() if s["name"] == "T3 message"]
        self.assertNotIn("agent.t3.sender_agent_id", attrs(first))
        self.db.execute(f"UPDATE {PREFIX}runs SET completed_at=?, status='completed' WHERE run_id='sender1'", (END,))
        self.trace("--live")
        _, final = [s for s in self.sink.spans() if s["name"] == "T3 message"]
        self.assertEqual(final["spanId"], first["spanId"])
        self.assertEqual(attrs(final)["agent.t3.sender_agent_id"], child)

    def test_compact_antigravity_send_keeps_the_native_call_id(self):
        self.thread("sender", "antigravity", "main")
        self.turn("sender", "antigravity", "sender:turn:1")
        self.launch("main", "sender", "start")
        self.steer_review("sender")
        receipt = {"threadId": "review", "messageId": "note"}
        self.encode_receipts("sender", lambda result: receipt)
        self.db.execute(f"UPDATE {PREFIX}turn_items SET payload_json=json_set(payload_json,'$.inputIntent','steer') "
                        "WHERE thread_id='review' AND type='user_message'")
        call = {"name": "mcp_t3-code_t3_thread_send", "args": {"threadId": "review"}}
        self.antigravity_log("sender", [
            request("Send the note"), response("", call),
            {"type": "GENERIC", "source": "MODEL", "content": json.dumps(receipt)}, response("Delivered"),
        ])
        self.trace()
        send, = [attrs(s) for s in self.sink.spans() if attrs(s).get("agent.t3.delivery")]
        self.assertEqual(send["gen_ai.tool.call.id"], "steer")
        self.assertEqual(send["agent.t3.delivery"], "steered")

    def test_antigravity_requeue_keeps_the_original_tool_after_a_run_change(self):
        self.thread("sender", "antigravity", "main")
        self.turn("sender", "antigravity", "sender:turn:1")
        self.launch("main", "sender", "start")
        self.requeue_correction("sender")
        self.db.execute(f"UPDATE {PREFIX}runs SET payload_json=json_set(payload_json,'$.delegatedTaskId','resume') "
                        "WHERE run_id='counter3'")
        self.db.execute(f"UPDATE {PREFIX}turn_items SET payload_json=json_set(payload_json, "
                        "'$.nativeItemRef',json_object('strength','strong','nativeId','original')) "
                        "WHERE thread_id='sender' AND type='dynamic_tool'")
        self.encode_receipts("sender", lambda result: {k: result[k] for k in ("threadId", "messageId", "taskId")})
        result = {"threadId": "counter", "runId": "counter2", "messageId": "correction", "taskId": "resume",
                  "delivery": "steered"}
        call = {"name": "mcp_t3-code_t3_thread_send", "args": {"threadId": "counter"}}
        self.antigravity_log("sender", [
            request("Correct the count"), response("", call),
            {"type": "GENERIC", "source": "MODEL", "content": json.dumps(result)}, response("Delivered"),
        ])
        self.trace()
        send, = [attrs(s) for s in self.sink.spans() if attrs(s).get("agent.t3.delivery") == "queued"]
        self.assertEqual(send["gen_ai.tool.call.id"], "original")

    def test_antigravity_keeps_a_rejected_mcp_result_as_an_error(self):
        self.thread("sender", "antigravity", "main")
        self.turn("sender", "antigravity", "sender:turn:1")
        self.launch("main", "sender", "start")
        call = {"name": "mcp_t3-code_t3_thread_send", "args": {"threadId": "review"}}
        self.antigravity_log("sender", [
            request("Send the note"), response("", call),
            {"type": "GENERIC", "source": "MODEL", "content": '{"_tag":"OrchestratorMcpFailure"}'}, response("Rejected"),
        ])
        self.trace()
        tool, = [s for s in self.sink.spans() if s["name"] == call["name"]]
        self.assertEqual(tool["status"]["code"], 2)
        self.assertNotIn("judgment.link.target_span_id", attrs(tool))

    def test_codex_preserves_billed_attempt_without_a_reply_before_steering(self):
        log = [json.loads(row) for row in self.codex.read_text().splitlines()]
        usage = dict(thread_id="main", turn_id="t1", model="gpt-5", usage={"input_tokens": 12, "output_tokens": 1})
        log[5]["payload"].update(usage, response_id="final")
        log[3:3] = [
            {"timestamp": iso(START + 21), "type": "token_usage_record", "payload": dict(usage, response_id="interrupted")},
            {"timestamp": iso(START + 24), "type": "response_item",
             "payload": {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "Adjustment"}]}},
        ]
        write_log(self.codex, log)
        self.trace()
        first, last = [s for s in self.sink.spans() if s["name"] == "gpt-5"]
        self.assertEqual(attrs(first)["gen_ai.response.id"], "interrupted")
        self.assertEqual(attrs(first)["gen_ai.usage.output_tokens"], "1")
        self.assertNotIn("judgment.output", attrs(first))
        self.assertEqual(first["status"]["code"], 2)
        self.assertEqual(attrs(first)["error.type"], "IncompleteResponse")
        self.assertIn("without a reply", first["status"]["message"])
        self.assertNotIn("Adjustment", attrs(first)["judgment.input"])
        self.assertIn("Adjustment", attrs(last)["judgment.input"])
        self.assertLessEqual(int(first["endTimeUnixNano"]), int(last["startTimeUnixNano"]))

    def test_codex_opaque_reasoning_before_a_steer_creates_no_empty_reply(self):
        rows = [json.loads(row) for row in self.codex.read_text().splitlines()]
        usage = dict(thread_id="main", turn_id="t1", model="gpt-5", usage={"input_tokens": 12, "output_tokens": 65})
        rows[5]["payload"].update(usage, response_id="final")
        rows[3:3] = [
            {"timestamp": iso(START + 21), "type": "response_item",
             "payload": {"type": "reasoning", "summary": [], "encrypted_content": "opaque"}},
            {"timestamp": iso(START + 22), "type": "token_usage_record", "payload": dict(usage, response_id="stopped")},
            {"timestamp": iso(START + 23), "type": "response_item",
             "payload": {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "Adjust"}]}},
        ]
        write_log(self.codex, rows)
        self.trace()
        first, last = [attrs(s) for s in self.sink.spans() if s["name"] == "gpt-5"]
        self.assertNotIn("judgment.output", first)
        self.assertEqual(first["error.type"], "IncompleteResponse")
        self.assertEqual(first["gen_ai.usage.output_tokens"], "65")
        self.assertNotIn("opaque", self.sink.text())
        self.assertIn("Adjust", last["judgment.input"])
        self.assertIn("delegate_task", last["judgment.output"])
        self.assertNotIn("error.type", last)

    def test_codex_counts_compaction_usage_without_an_extra_assistant_message(self):
        rows = [json.loads(line) for line in self.codex.read_text().splitlines()]
        request = dict(thread_id="main", turn_id="t1", model="gpt-5")
        rows[5]["payload"].update(request, response_id="first")
        rows[6:6] = [
            {"timestamp": iso(START + 51), "type": "token_usage_record", "payload": dict(
                request, response_id="compact", usage={"input_tokens": 30, "output_tokens": 4})},
            {"timestamp": iso(START + 52), "type": "compacted", "payload": {
                "replacement_history": [{"type": "compaction", "encrypted_content": "private summary"}]}},
            {"timestamp": iso(START + 53), "type": "response_item", "payload": {
                "type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "Done"}]}},
            {"timestamp": iso(START + 55), "type": "token_usage_record", "payload": dict(
                request, response_id="last", usage={"input_tokens": 5, "output_tokens": 1})},
        ]
        write_log(self.codex, rows)
        usage = {"usageStatus": "complete", "usageScope": "main_agent", "inputTokens": 47, "outputTokens": 13}
        self.db.execute(f"UPDATE {PREFIX}provider_turns SET payload_json=json_set(payload_json, '$.turnTokenUsage', json(?)) "
                        "WHERE thread_id='main'", (json.dumps(usage),))
        self.trace()
        calls = [attrs(s) for s in self.sink.spans() if s["name"] == "gpt-5"]
        self.assertEqual([a["gen_ai.response.id"] for a in calls], ["first", "last"])
        self.assertIn("compacted by Codex", calls[1]["judgment.input"])
        self.assertNotIn("private summary", self.sink.text())

    def test_codex_compaction_alone_is_not_an_interrupted_request(self):
        self.box.set_tracing({"capture": "metadata"})
        self.local_command("main", "codex", 2, "compact", "/compact")
        rows = [json.loads(line) for line in self.codex.read_text().splitlines()]
        for event, payload in [
            ("event_msg", {"type": "task_started", "turn_id": "compact"}),
            ("token_usage_record", {"thread_id": "main", "turn_id": "compact", "response_id": "summary", "model": "gpt-5",
                                    "usage": {"input_tokens": 30, "output_tokens": 4}}),
            ("compacted", {"replacement_history": [{"type": "compaction", "encrypted_content": "private summary"}]}),
            ("turn_context", {"turn_id": "compact", "model": "gpt-5"}),
            ("event_msg", {"type": "task_complete", "turn_id": "compact"}),
        ]:
            rows.append({"timestamp": iso(START + 10 * len(rows)), "type": event, "payload": payload})
        write_log(self.codex, rows[:-1])
        self.assertIn("completion record", self.trace(success=False))
        write_log(self.codex, [r for r in rows if r["type"] != "compacted"])
        self.assertIn("compaction record", self.trace(success=False))
        self.assertFalse(self.sink.requests)
        write_log(self.codex, rows)
        self.trace()
        spans = self.sink.spans()
        self.assertEqual(len([s for s in spans if s["name"] == "gpt-5"]), 1)
        _, compact = [s for s in agents(spans) if s["name"] == "codex turn"]
        self.assertEqual(attrs(compact)["agent.t3.compaction.input_tokens"], "30")
        self.assertEqual(attrs(compact)["agent.t3.compaction.output_tokens"], "4")
        self.assertNotIn("IncompleteResponse", self.sink.text())
        self.assertNotIn("private summary", self.sink.text())
        self.codex_follow_up(ordinal=3)
        self.assertIn("model calls 1", self.trace())
        _, call = [s for s in self.sink.spans() if s["name"] == "gpt-5"]
        self.assertEqual(attrs(call)["agent.t3.compaction_span_id"], compact["spanId"])
        self.assertNotIn("Done", self.sink.text())

    def test_failed_send_has_an_error_and_no_delivery(self):
        self.add("turn_items", "review", "review1", "review1", "dynamic_tool", None, "failed", json.dumps({
            "toolName": "mcp__t3-code__t3_thread_send", "nativeItemRef": {"nativeId": "send", "strength": "strong"},
            "startedAt": iso(START + 1200), "completedAt": iso(START + 1300),
        }))
        self.trace()
        tool, = [s for s in self.sink.spans() if attrs(s).get("gen_ai.tool.call.id") == "send"]
        self.assertEqual(tool["status"]["code"], 2)
        self.assertNotIn("judgment.link.target_trace_id", attrs(tool))
        self.assertNotIn("agent.t3.delivery", attrs(tool))
        self.assertEqual(int(tool["endTimeUnixNano"]) - int(tool["startTimeUnixNano"]), 100_000_000)

    def test_inner_command_failure_stays_visible_without_an_invented_tool_call(self):
        self.add("turn_items", "main", "main1", "main1", "command_execution", None, "failed", json.dumps({
            "nativeItemRef": {"nativeId": "exec-child", "strength": "weak"},
        }))
        self.add("turn_items", "main", "main1", "main1", "dynamic_tool", None, "completed", json.dumps({
            "toolName": "t3-code.t3_thread_send", "output": {"isError": True},
        }))
        self.db.execute(f"UPDATE {PREFIX}runs SET completed_at=NULL WHERE run_id='main1'")
        report = json.loads(self.trace("--live", "--dry-run"))
        self.assertEqual(report["open_turns"][0]["failed_tools"], 2)
        self.assertEqual(report["open_turns"][0]["machine"], cli.spans._ident(32, "t3-environment", "env"))
        self.db.execute(f"UPDATE {PREFIX}runs SET completed_at=? WHERE run_id='main1'", (END,))
        self.trace("--live")
        spans = self.sink.spans()
        parent, _ = agents(spans)
        self.assertEqual(attrs(parent)["agent.t3.failed_tools"], "2")
        self.assertNotIn("exec-child", self.sink.text())

    def test_claude_command_in_a_subdirectory_keeps_its_failure_and_duration(self):
        rows = [json.loads(line) for line in self.claude.read_text().splitlines()]
        rows[0]["cwd"] = str(self.box.project / "src")
        rows[2]["message"]["content"][0].update(is_error=True, content="Exit code 1")
        write_log(self.claude, rows)
        self.add("turn_items", "review", "review1", "review1", "command_execution", None, "failed", json.dumps({
            "nativeItemRef": {"nativeId": "send", "strength": "strong"},
            "startedAt": iso(START + 1000), "completedAt": iso(START + 2000),
        }))
        self.trace()
        tool, = [s for s in self.sink.spans() if s["name"] == "Bash"]
        self.assertEqual(tool["status"]["code"], 2)
        self.assertEqual(int(tool["endTimeUnixNano"]) - int(tool["startTimeUnixNano"]), 1_000_000_000)

    def test_complete_t3_usage_detects_a_missing_request_before_any_send(self):
        def report(total):
            counts = {"usageStatus": "complete", "usageScope": "main_agent", "inputTokens": total, "outputTokens": 8}
            self.db.execute(f"UPDATE {PREFIX}provider_turns SET payload_json=json_set(payload_json, '$.turnTokenUsage', json(?)) "
                            "WHERE thread_id='main'", (json.dumps(counts),))

        report(19)
        self.assertIn("token totals", self.trace(success=False))
        self.assertFalse(self.sink.requests)
        report(12)
        self.trace()
        self.assertEqual(len(agents(self.sink.spans())), 2)

    def test_antigravity_uses_the_launch_result_even_when_t3_finishes_later(self):
        self.thread("planner", "antigravity")
        self.turn("planner", "antigravity", "planner:turn:1")
        self.db.execute(f"UPDATE {PREFIX}threads SET payload_json=json_set(payload_json, '$.lineage.parentThreadId', 'planner') "
                        "WHERE thread_id='review'")
        self.launch("planner", "review", "host-call")
        self.db.execute(f"UPDATE {PREFIX}turn_items SET payload_json=json_set(payload_json, "
                        "'$.startedAt', ?, '$.completedAt', ?) WHERE thread_id='planner' AND type='dynamic_tool'",
                        (iso(START + 1200), iso(START + 3900)))
        result = "Duration: 15s\n" + json.dumps({"taskId": "host-call", "childThreadId": "review", "summary": "17"})
        self.antigravity_log("planner", [
            request("Ask the reviewer"), response("", {"name": "mcp_t3-code_delegate_task", "args": {}}),
            {"type": "GENERIC", "source": "MODEL", "content": result}, response("17"),
        ])
        self.trace(thread="planner")
        spans = self.sink.spans()
        tool, = [s for s in spans if attrs(s).get("gen_ai.tool.call.id") == "host-call"]
        self.assertEqual(attrs(tool)["judgment.link.target_trace_id"], agents(spans)[1]["traceId"])
        self.assertEqual(int(tool["endTimeUnixNano"]), (START + 3900) * 1_000_000)
        first, second = [s for s in spans if s["name"] == "gemini-4-carbon-high"]
        self.assertEqual(first["endTimeUnixNano"], tool["startTimeUnixNano"])
        self.assertEqual(second["endTimeUnixNano"], str((START + 6000) * 1_000_000))
        self.assertEqual(json.loads(attrs(first)["judgment.output"])[0]["parts"][0]["id"], "host-call")
        self.assertEqual(json.loads(attrs(second)["judgment.input"])[-1]["parts"][0]["response"], result)
