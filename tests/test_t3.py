"""Exercise the T3 command against small local projections and real provider log formats."""

from __future__ import annotations

import json
import sqlite3
import subprocess
import unittest
from contextlib import ExitStack
from pathlib import Path

from fake_sink import Sink, attrs, roots
from support import REPO, SECRETS, Sandbox, claude_transcript, iso

PREFIX = "orchestration_v2_projection_"
START = 1767225600000
END = iso(START + 6000)


def agents(spans: list[dict]) -> list[dict]:
    return [span for span in spans if attrs(span)["judgment.span_kind"] == "agent"]


def write_log(path: Path, rows: list[dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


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
            CREATE TABLE @runs(thread_id, run_id, ordinal, completed_at);
            CREATE TABLE @run_attempts(thread_id, run_id, attempt_id, attempt_ordinal, payload_json);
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
        self.add("runs", name, run, ordinal, END)
        self.add("run_attempts", name, run, run, 1, json.dumps({"nativeThreadId": name}))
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

    def test_waits_for_the_entire_tree(self):
        self.db.execute(f"UPDATE {PREFIX}runs SET completed_at=NULL WHERE thread_id='review'")
        self.assertIn("active", self.trace(success=False))
        self.assertFalse(self.sink.requests)
        self.db.execute(f"UPDATE {PREFIX}runs SET completed_at=?", (END,))
        self.trace()
        self.assertEqual(len(agents(self.sink.spans())), 2)

    def test_rejects_an_incomplete_attempt_binding(self):
        self.db.execute(f"UPDATE {PREFIX}run_attempts SET payload_json='{{}}' WHERE thread_id='review'")
        self.assertIn("binding", self.trace(success=False))
        self.assertFalse(self.sink.requests)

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
        self.box.set_tracing({"capture": "metadata"})
        self.trace()
        self.assertNotIn("Review this", self.sink.text())
        self.assertNotIn("Check the number", self.sink.text())
        self.assertIn("judgment.link.source_span_id", self.sink.text())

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
        log = self.data / "providers/antigravity/local/antigravity-acp/brain/counter/.system_generated/logs/transcript_full.jsonl"
        write_log(log, [
            {"step_index": 0, "type": "USER_INPUT", "source": "USER_EXPLICIT", "content": "Remember 17"},
            {"step_index": 1, "type": "PLANNER_RESPONSE", "source": "MODEL", "content": "17",
             "model": "gemini-4-carbon-high", "created_at": iso(START + 500)},
            {"step_index": 2, "type": "USER_INPUT", "source": "USER_EXPLICIT", "content": "Add four"},
            {"step_index": 3, "type": "PLANNER_RESPONSE", "source": "MODEL", "content": "21",
             "model": "gemini-4-carbon-high", "created_at": iso(START + 3500)},
            {"step_index": 4, "type": "USER_INPUT", "source": "USER_EXPLICIT", "content": "Add two"},
            {"step_index": 5, "type": "PLANNER_RESPONSE", "source": "MODEL", "content": "23",
             "model": "gemini-4-carbon-high", "created_at": iso(START + 5500)},
        ])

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
        self.assertEqual(resumed["agent.t3.sender_agent_id"], "review")
        self.assertEqual(resumed["agent.t3.message_id"], attrs(tool)["agent.t3.message_id"])
        self.assertEqual(resumed["agent.t3.thread_id"], earlier["agent.t3.thread_id"])
        self.assertNotEqual(resumed["agent.t3.run_id"], earlier["agent.t3.run_id"])
        self.assertEqual([part["content"] for m in json.loads(resumed["judgment.input"]) for part in m["parts"]],
                         ["Remember 17", "17", "Add four"])

    def test_mismatched_message_never_creates_a_delivery(self):
        self.peer()
        self.db.execute(f"UPDATE {PREFIX}turn_items SET payload_json='{{}}' WHERE type='user_message'")
        self.assertIn("recipient", self.trace(success=False))
        self.assertFalse(self.sink.requests)

    def test_antigravity_completion_inside_a_turn_does_not_shift_the_next_prompt(self):
        self.peer()
        self.add("turn_items", "counter", "counter1", "counter1", "notification", None, "completed", json.dumps({
            "source": {"kind": "delegated_task", "taskIds": ["notify-7"]},
        }))
        log = self.data / "providers/antigravity/local/antigravity-acp/brain/counter/.system_generated/logs/transcript_full.jsonl"
        rows = [json.loads(line) for line in log.read_text().splitlines()]
        rows[2:2] = [
            {"type": "USER_INPUT", "source": "USER_EXPLICIT", "content": "Delegated task notify-7 completed"},
            {"type": "PLANNER_RESPONSE", "source": "MODEL", "content": "Confirmed",
             "model": "gemini-4-carbon-high", "created_at": iso(START + 1500)},
        ]
        write_log(log, [dict(row, step_index=i) for i, row in enumerate(rows)])
        self.trace()
        spans = self.sink.spans()
        first, notice, follow_up = [s for s in spans if s["name"] == "gemini-4-carbon-high"]
        self.assertEqual(first["parentSpanId"], notice["parentSpanId"])
        self.assertNotEqual(notice["parentSpanId"], follow_up["parentSpanId"])
        self.assertNotIn("notify-7", attrs(first)["judgment.input"])
        self.assertIn("notify-7", attrs(notice)["judgment.input"])
        self.assertNotIn("Add four", attrs(notice)["judgment.input"])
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

    def test_rejection_does_not_create_a_receipt(self):
        self.sink.status = 413
        self.assertIn("413", self.trace(success=False))
        rejected = roots(self.sink.spans())[0]
        self.sink.status = 200
        self.trace()
        self.assertEqual(roots(self.sink.spans())[1], rejected)
        self.assertEqual(len(roots(self.sink.spans())), 2)

    def test_rejects_an_overlapping_export_or_a_changed_destination(self):
        self.trace()
        self.assertIn("another T3 session", self.trace(thread="review", success=False))
        self.box.env["JUDGMENT_PROJECT_ID"] = "another-project"
        self.assertIn("destination", self.trace(success=False))
        self.assertEqual(len(agents(self.sink.spans())), 2)

    def test_rejects_a_native_plugin_export(self):
        self.box.state.mkdir()
        (self.box.state / "index.json").write_text(json.dumps({"codex\tmain\tt1": {}}))
        self.assertIn("native plugin", self.trace(success=False))
        self.assertFalse(self.sink.requests)

    def test_native_agent_has_its_own_history_in_the_provider_trace(self):
        ref = {"nativeTaskRef": {"nativeId": "inspector", "strength": "strong"}}
        self.add("subagents", "review", "review1", "inspect", None, None, "provider_native",
                 "completed", None, iso(START), END, json.dumps(ref))
        self.add("turn_items", "review", "review1", "review1", "subagent", "inspect", "completed", "{}")
        child = self.claude.parent / "review/subagents/agent-inspector.jsonl"
        rows = [json.loads(line) for line in self.claude.read_text().splitlines()]
        rows[0]["message"]["content"] = "Child only"
        write_log(child, [dict(row, agentId="inspector") for row in (rows[0], rows[-1])])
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
                    self.assertEqual(attrs(span)["agent.t3.thread_id"], attrs(review)["agent.t3.thread_id"])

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
        self.assertEqual(delivery["parentSpanId"], review["spanId"])
        sender, = [s for s in spans if attrs(s).get("agent.t3.delivery") == "steered"]
        self.assertEqual(attrs(sender)["judgment.link.target_span_id"], delivery["spanId"])
        self.assertEqual(attrs(sender)["agent.t3.message_id"], attrs(delivery)["agent.t3.message_id"])

    def test_antigravity_wrapper_links_the_actual_peer_tool_to_the_recipient(self):
        self.thread("sender", "antigravity", "main")
        self.turn("sender", "antigravity", "sender:turn:1")
        self.launch("main", "sender", "start")
        result = self.steer_review("sender")
        log = self.data / "providers/antigravity/local/antigravity-acp/brain/sender/.system_generated/logs/transcript_full.jsonl"
        call = {"name": "mcp_t3-code_tool_call", "args": {"name": "t3_thread_send", "arguments": {"threadId": "review"}}}
        write_log(log, [
            {"step_index": 0, "type": "USER_INPUT", "source": "USER_EXPLICIT", "content": "Send the note"},
            {"step_index": 1, "type": "PLANNER_RESPONSE", "source": "MODEL", "model": "gemini-4-carbon-high",
             "created_at": iso(START + 1000), "tool_calls": [call]},
            {"step_index": 2, "type": "GENERIC", "source": "MODEL", "content": json.dumps(result), "created_at": iso(START + 2600)},
            {"step_index": 3, "type": "PLANNER_RESPONSE", "source": "MODEL", "model": "gemini-4-carbon-high",
             "created_at": iso(START + 3000), "content": "Delivered"},
        ])
        self.trace()
        spans = self.sink.spans()
        sender, = [s for s in spans if attrs(s).get("agent.t3.delivery") == "steered"]
        delivery, = [s for s in spans if s["name"] == "T3 message"]
        self.assertEqual(sender["name"], call["name"])
        self.assertEqual(attrs(sender)["gen_ai.tool.call.id"], "steer")
        self.assertEqual(attrs(delivery)["judgment.link.source_span_id"], sender["spanId"])
        self.assertEqual(attrs(delivery)["agent.t3.sender_agent_id"], "sender")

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
        log = self.data / "providers/antigravity/local/antigravity-acp/brain/planner/.system_generated/logs/transcript_full.jsonl"
        result = "Duration: 15s\n" + json.dumps({"taskId": "host-call", "childThreadId": "review", "summary": "17"})
        write_log(log, [
            {"step_index": 0, "type": "USER_INPUT", "source": "USER_EXPLICIT", "content": "Ask the reviewer"},
            {"step_index": 1, "type": "PLANNER_RESPONSE", "source": "MODEL", "model": "gemini-4-carbon-high",
             "created_at": iso(START + 1000), "tool_calls": [{"name": "mcp_t3-code_delegate_task", "args": {}}]},
            {"step_index": 2, "type": "GENERIC", "source": "MODEL", "content": result, "created_at": iso(START + 2000)},
            {"step_index": 3, "type": "PLANNER_RESPONSE", "source": "MODEL", "content": "17",
             "model": "gemini-4-carbon-high", "created_at": iso(START + 3000)},
        ])
        self.trace(thread="planner")
        spans = self.sink.spans()
        tool, = [s for s in spans if attrs(s).get("gen_ai.tool.call.id") == "host-call"]
        self.assertEqual(attrs(tool)["judgment.link.target_trace_id"], agents(spans)[1]["traceId"])
        self.assertEqual(int(tool["endTimeUnixNano"]), (START + 3900) * 1_000_000)
        first, second = [attrs(s) for s in spans if s["name"] == "gemini-4-carbon-high"]
        self.assertEqual(json.loads(first["judgment.output"])[0]["parts"][0]["id"], "host-call")
        self.assertEqual(json.loads(second["judgment.input"])[-1]["parts"][0]["response"], result)
