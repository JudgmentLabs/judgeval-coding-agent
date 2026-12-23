"""Run the real T3 command in two separate homes. Only the SSH transport is a stub."""

import json
import os
import shlex
import subprocess
import unittest
from contextlib import ExitStack
from pathlib import Path
from unittest import mock

import test_t3 as local
from fake_sink import attrs, roots
from support import REPO, SECRETS
from t3 import cli, remote, store
from test_t3 import END, PREFIX, START, agents, iso


class DistributedTest(unittest.TestCase):
    def setUp(self):
        self.mac = local.T3Test()
        self.dev = local.T3Test()
        for host in (self.mac, self.dev):
            self.addCleanup(host.doCleanups)
            host.setUp()
        self.parent = {"environmentId": "env", "threadId": "main"}
        self.child = {"environmentId": "box", "threadId": "review", "runId": "review1"}
        self.mac.db.execute(f"DELETE FROM {PREFIX}threads WHERE thread_id='review'")
        self.mac.claude.unlink()
        self.remote_task("launch", self.child)
        self.mac.db.execute(f"""UPDATE {PREFIX}turn_items SET payload_json=json_set(payload_json, '$.output', json(?))
                                WHERE type='dynamic_tool'""", (json.dumps({
            "taskId": "launch", "childThreadId": None, "childRunId": None, "remoteChild": self.child,
        }),))
        (self.dev.data / "environment-id").write_text("box")
        self.dev.db.execute(f"UPDATE {PREFIX}threads SET payload_json=? WHERE thread_id='review'",
                            (json.dumps({"delegatedFrom": self.parent}),))
        self.dev.db.execute(f"UPDATE {PREFIX}runs SET payload_json=? WHERE thread_id='review'",
                            (json.dumps({"userMessageId": "review"}),))
        self.incoming("review", "review1", "review", self.parent)
        self.remote = f"box=dev:{self.dev.box.project}"
        self.request = self.mac.box.dir / "request"
        self.reply = self.mac.box.dir / "reply"
        ssh = self.mac.box.dir / "ssh"
        ssh.write_text(f"""#!/bin/sh
set -eu
cat > {shlex.quote(str(self.request))}
exec env -i PATH="$PATH" HOME={shlex.quote(str(self.dev.box.home))} \
    JUDGMENT_STATE_DIR={shlex.quote(str(self.dev.box.state))} PYTHONDONTWRITEBYTECODE=1 \
    {shlex.quote(str(REPO / 'bin/judgment-trace'))} t3 --fragment \
    < {shlex.quote(str(self.request))} | tee {shlex.quote(str(self.reply))}
""")
        ssh.chmod(0o700)
        self.mac.box.env["PATH"] = str(ssh.parent) + os.pathsep + self.mac.box.env["PATH"]

    def remote_task(self, task, child):
        self.mac.db.execute(f"UPDATE {PREFIX}subagents SET child_thread_id=NULL, payload_json=? WHERE subagent_id=?",
                            (json.dumps({"remoteChild": child}), task))

    def incoming(self, thread, run, message, sender):
        self.dev.add("turn_items", thread, run, None, "user_message", None, "completed",
                     json.dumps({"messageId": message, "linkedSender": sender, "inputIntent": "turn_start"}))

    def trace(self, *args, success=True):
        self.dev.db.commit()
        return self.mac.trace("--remote", self.remote, *args, success=success)

    def test_one_trace_separate_histories_and_one_exporter(self):
        self.assertIn("conversations in trace 2", self.trace("--dry-run"))
        self.assertFalse(self.mac.sink.requests)
        self.assertFalse(self.mac.box.state.exists())
        self.trace()
        self.assertIn("No new turns", self.trace())
        spans = self.mac.sink.spans()
        self.assertEqual(len(roots(spans)), 1)
        self.assertEqual(len({s["traceId"] for s in spans}), 1)
        self.assertFalse(self.dev.sink.requests)
        self.assertFalse(self.dev.box.state.exists())
        parent, child = agents(spans)
        self.assertEqual(attrs(child)["judgment.parent_agent_id"], "main")
        launch, = [s for s in spans if s["name"] == "delegate_task"]
        self.assertEqual(attrs(launch)["judgment.link.target_span_id"], child["spanId"])
        self.assertEqual(attrs(child)["judgment.link.source_span_id"], launch["spanId"])
        calls = [attrs(s) for s in spans if attrs(s)["judgment.span_kind"] == "llm"]
        self.assertEqual(len({a["agent.t3.environment_id"] for a in calls}), 2)
        self.assertEqual({a["gen_ai.conversation.id"] for a in calls}, {"main", "review"})
        self.assertEqual(attrs(parent)["judgment.session_id"], attrs(child)["judgment.session_id"])

    def test_remote_child_cannot_start_a_second_trace(self):
        self.assertNotIn("review", store.roots(self.dev.db, "p", ""))
        self.assertIn("remote", self.dev.trace(thread="review", success=False))
        self.assertFalse(self.dev.sink.requests)

    def set_run(self, host, run, status):
        end = END if status == "completed" else None
        host.db.execute(f"UPDATE {PREFIX}runs SET completed_at=?, status=? WHERE run_id=?", (end, status, run))
        host.db.execute(f"UPDATE {PREFIX}provider_turns SET completed_at=?, status=? WHERE provider_turn_id=?",
                        (end, status, run))

    def test_live_remote_turn_finishes_after_the_parent(self):
        self.set_run(self.dev, "review1", "running")
        self.mac.db.execute(f"UPDATE {PREFIX}subagents SET completed_at=NULL, status='running'")
        self.assertIn("active", self.trace(success=False))
        report = json.loads(self.trace("--live", "--dry-run"))
        self.assertEqual(set(report["conversations"]), {"main"})
        self.assertEqual(report["conversations"]["main"]["accepted"], 0)
        self.assertEqual(report["active_tasks"], 1)
        self.assertEqual(report["open_turns"][0]["driver"], "claudeAgent")
        self.assertEqual(report["open_turns"][0]["machine"], cli.spans._ident(32, "t3-environment", "box"))
        self.assertFalse(self.mac.sink.requests)
        self.trace("--live")
        first = self.mac.sink.spans()
        self.assertNotIn("Review this", self.reply.read_text())
        self.assertNotIn("judgment.link.target_span_id", self.mac.sink.text())
        self.assertEqual(len(agents(first)), 1)
        self.assertIn("No new turns", self.trace("--live"))
        self.set_run(self.dev, "review1", "completed")
        self.mac.db.execute(f"UPDATE {PREFIX}subagents SET completed_at=?, status='completed'", (END,))
        self.trace()
        self.assertIn("No new turns", self.trace("--live"))
        spans = self.mac.sink.spans()
        calls = [s for s in spans if attrs(s)["judgment.span_kind"] == "llm"]
        self.assertEqual(len(calls), 3)
        self.assertEqual(len({s["spanId"] for s in calls}), 3)
        self.assertEqual(len({s["traceId"] for s in spans}), 1)
        launch, updated = [s for s in spans if s["name"] == "delegate_task"]
        self.assertEqual(updated["spanId"], launch["spanId"])
        self.assertEqual(attrs(updated)["agent.t3.task_status"], "completed")
        child, = [s for s in agents(spans) if attrs(s)["judgment.agent_id"] == "review"]
        self.assertEqual(attrs(updated)["judgment.link.target_span_id"], child["spanId"])
        self.assertEqual(attrs(child)["judgment.link.source_span_id"], updated["spanId"])
        self.assertGreater(int(attrs(updated)["judgment.update_id"]), 0)
        report = json.loads(self.trace("--live", "--dry-run"))
        self.assertEqual(report["conversations"]["review"]["machine"], cli.spans._ident(32, "t3-environment", "box"))

    def test_preview_verifies_the_parent_and_delivery_target_of_each_stored_span(self):
        report = json.loads(self.trace("--live", "--dry-run"))
        self.trace("--live")
        self.assertEqual(report["graph_sha256"], local.stored_graph(self.mac.sink))

    def test_live_child_appears_before_the_coordinator_closes(self):
        self.set_run(self.mac, "main1", "running")
        self.trace("--live")
        first = self.mac.sink.spans()
        child, = agents(first)
        self.assertEqual(attrs(child)["judgment.agent_id"], "review")
        self.assertNotIn("judgment.link.source_span_id", attrs(child))
        self.assertNotIn("Check the number", self.mac.sink.text())
        calls = [attrs(s) for s in first if attrs(s)["judgment.span_kind"] == "llm"]
        self.assertEqual([c["agent.t3.parent_conversation_id"] for c in calls], ["main", "main"])
        self.set_run(self.mac, "main1", "completed")
        self.trace("--live")
        spans = self.mac.sink.spans()
        self.assertEqual(len([s for s in spans if attrs(s)["judgment.span_kind"] == "llm"]), 3)
        launch, = [s for s in spans if s["name"] == "delegate_task"]
        updated = next(s for s in spans[len(first):] if s["spanId"] == child["spanId"])
        self.assertEqual(attrs(updated)["judgment.link.source_span_id"], launch["spanId"])
        self.assertEqual(attrs(launch)["judgment.link.target_span_id"], child["spanId"])
        self.assertEqual(len({s["traceId"] for s in spans}), 1)
        self.assertEqual(len({s["spanId"] for s in roots(spans)}), 1)

    def test_open_coordinator_log_writes_do_not_trigger_an_ssh_request(self):
        self.mac.codex_follow_up()
        self.set_run(self.mac, "main2", "running")
        child, _ = self.mac.codex_child("helper", "main", "main", "main2", ["t1", "t2"])
        self.mac.db.execute(f"UPDATE {PREFIX}subagents SET status='running',completed_at=NULL WHERE subagent_id='helper'")
        self.mac.db.commit()
        self.dev.db.commit()
        args = self.mac.db, self.mac.box.home / ".t3", self.mac.box.project, "p", "main", False, {}, remote.hosts([self.remote])
        with mock.patch.dict(os.environ, self.mac.box.env, clear=True), \
                mock.patch.object(remote, "request", wraps=remote.request) as request:
            cli.collect(*args, live=True)
            for path in (self.mac.codex, child):
                with path.open("a") as log:
                    log.write('{"type":"world_state","payload":{}}\n')
                self.assertEqual(cli.collect(*args, live=True), 0)
                self.assertEqual(request.call_count, 1)
            self.set_run(self.mac, "main2", "completed")
            self.mac.db.execute(f"UPDATE {PREFIX}subagents SET status='completed',completed_at=? WHERE subagent_id='helper'", (END,))
            self.mac.db.commit()
            self.assertGreater(cli.collect(*args, live=True), 0)
            self.assertEqual(request.call_count, 2)

    def native_helper_launch(self):
        log, helper = self.mac.codex_child("helper", "main", "main", "main1", ["t1"])
        main = [json.loads(line) for line in self.mac.codex.read_text().splitlines()]
        helper[3:4] = main[3:5]
        main[3:5] = [dict(main[3], payload={"type": "message", "role": "assistant",
                                          "content": [{"type": "output_text", "text": "Done"}]})]
        local.write_log(self.mac.codex, main)
        local.write_log(log, helper)
        return log, helper

    def test_an_echo_cannot_claim_an_interrupted_direct_helper_launch(self):
        log, helper = self.native_helper_launch()
        del helper[4]
        local.write_log(log, helper)
        rows = [json.loads(line) for line in self.mac.codex.read_text().splitlines()]
        receipt = json.dumps({"taskId": "launch", "remoteChild": self.child})
        rows[3:4] = [
            dict(rows[3], timestamp=iso(START + 35), payload=dict(
                type="custom_tool_call", name="exec", call_id="inspect", input="inspect_task()")),
            dict(rows[3], timestamp=iso(START + 58), payload=dict(
                type="custom_tool_call_output", call_id="inspect", output=receipt)),
        ]
        local.write_log(self.mac.codex, rows)
        self.check_interrupted_launch("helper")

    def test_a_helper_echo_cannot_claim_an_interrupted_coordinator_launch(self):
        log, helper = self.wrapped_helper({"taskId": "launch", "remoteChild": self.child})
        helper[3]["timestamp"] = iso(START + 35)
        helper[4]["timestamp"] = iso(START + 50)
        local.write_log(log, helper)
        rows = [json.loads(line) for line in self.mac.codex.read_text().splitlines()]
        del rows[4]
        rows[-1]["payload"]["type"] = "turn_aborted"
        local.write_log(self.mac.codex, rows)
        self.mac.db.execute(f"UPDATE {PREFIX}provider_turns SET status='interrupted' WHERE provider_turn_id='main1'")
        self.check_interrupted_launch("main")

    def check_interrupted_launch(self, owner):
        self.mac.db.execute(f"""UPDATE {PREFIX}turn_items SET payload_json=json_set(payload_json,
            '$.nativeItemRef.strength','weak','$.startedAt',?,'$.completedAt',?) WHERE type='dynamic_tool'""",
                            (iso(START + 40), iso(START + 50)))
        self.assertEqual(json.loads(self.trace("--live", "--dry-run"))["awaiting_sender"], 1)
        self.trace("--live")
        self.assertNotIn("Review this", self.mac.sink.text())
        self.mac.db.execute(f"""UPDATE {PREFIX}turn_items SET payload_json=json_set(payload_json,
            '$.nativeItemRef.strength','strong') WHERE type='dynamic_tool'""")
        self.trace("--live")
        calls = [attrs(s) for s in self.mac.sink.spans() if s["name"] == "claude-sonnet-5-5"]
        self.assertEqual([c["judgment.parent_agent_id"] for c in calls], [owner, owner])

    def test_live_remote_launch_waits_for_the_native_sender_identity(self):
        self.native_helper_launch()
        self.set_run(self.mac, "main1", "running")
        self.mac.db.execute(f"UPDATE {PREFIX}turn_items SET status='running' WHERE type='dynamic_tool'")
        self.assertIn("No new turns", self.trace("--live"))
        self.mac.db.execute(f"UPDATE {PREFIX}turn_items SET status='completed' WHERE type='dynamic_tool'")
        self.assertEqual(json.loads(self.trace("--live", "--dry-run"))["awaiting_sender"], 1)
        self.assertIn("No new turns", self.trace("--live"))
        self.assertFalse(self.mac.sink.requests)
        self.set_run(self.mac, "main1", "completed")
        self.trace("--live")
        spans = self.mac.sink.spans()
        parent, = [attrs(s) for s in agents(spans) if attrs(s)["judgment.agent_id"] == "helper"]
        calls = [attrs(s) for s in spans if attrs(s)["judgment.span_kind"] == "llm"
                 and attrs(s)["gen_ai.conversation.id"] == "review"]
        self.assertEqual(len(calls), 2)
        self.assertEqual({c["judgment.parent_agent_id"] for c in calls}, {"helper"})
        self.assertEqual({c["agent.t3.parent_conversation_id"] for c in calls}, {parent["gen_ai.conversation.id"]})

    def test_native_receipt_identifies_the_helper_before_t3_confirms_the_tool_id(self):
        log, helper = self.native_helper_launch()
        result = json.dumps({"taskId": "launch", "remoteChild": self.child})
        helper[4]["payload"]["output"] = "Wall time: 0.4 seconds\nOutput:\n" + result
        local.write_log(log, helper)
        self.mac.db.execute(f"UPDATE {PREFIX}turn_items SET payload_json=json_set(payload_json,'$.nativeItemRef.strength','weak') "
                            "WHERE type='dynamic_tool'")
        self.trace("--live")
        calls = [attrs(s) for s in self.mac.sink.spans() if attrs(s)["judgment.span_kind"] == "llm"
                 and attrs(s)["gen_ai.conversation.id"] == "review"]
        self.assertEqual([c["judgment.parent_agent_id"] for c in calls], ["helper", "helper"])
        self.assertNotIn("nativeReceipts", self.mac.sink.text())
        self.mac.db.execute(f"UPDATE {PREFIX}turn_items SET payload_json=json_set(payload_json,'$.nativeItemRef.strength','strong') "
                            "WHERE type='dynamic_tool'")
        self.assertIn("No new turns", self.trace("--live"))

    def wrapped_helper(self, *results, turn=1, parent="main"):
        log, helper = self.mac.codex_child("helper", parent, "main", f"main{turn}", [f"t{turn}"])
        helper[3:4] = [
            dict(helper[3], payload={"type": "custom_tool_call", "name": "exec", "call_id": "wrapper", "input": "run()"}),
            dict(helper[3], payload={"type": "custom_tool_call_output", "call_id": "wrapper", "output": [
                {"type": "input_text", "text": "Script completed\nWall time 0.4 seconds\nOutput:\n"},
                *[{"type": "input_text", "text": json.dumps(result)} for result in results],
            ]}),
        ]
        local.write_log(log, helper)
        return log, helper

    def remove_native_launch(self):
        rows = [json.loads(line) for line in self.mac.codex.read_text().splitlines()]
        rows[3:5] = [dict(rows[3], payload={"type": "message", "role": "assistant",
                                          "content": [{"type": "output_text", "text": "Done"}]})]
        local.write_log(self.mac.codex, rows)

    def test_wrapped_helper_owns_the_launch_when_the_strong_id_only_identifies_the_inner_command(self):
        self.remove_native_launch()
        self.wrapped_helper({"taskId": "launch", "remoteChild": self.child})
        self.trace("--live")
        group = self.mac.sink.spans()
        host, = [s for s in group if s["name"] == "T3 delegation"]
        owner = next(s for s in group if s["spanId"] == host["parentSpanId"])
        self.assertEqual(attrs(owner)["judgment.agent_id"], "helper")
        self.assertEqual([attrs(s)["judgment.parent_agent_id"] for s in group if s["name"] == "claude-sonnet-5-5"],
                         ["helper", "helper"])

    def test_wrapped_helper_can_send_a_message_without_becoming_the_parent(self):
        self.follow_up()
        self.resume("main")
        self.wrapped_helper({"messageId": "follow", "threadId": "review", "runId": "review2"})
        self.trace("--live")
        calls = [attrs(s) for s in self.mac.sink.spans() if s["name"] == "claude-sonnet-5-5"]
        self.assertEqual([c.get("agent.t3.sender_agent_id") for c in calls], [None, None, "helper", "helper"])
        self.assertEqual({c["judgment.parent_agent_id"] for c in calls}, {"main"})

    def test_a_native_child_can_hold_the_receipt_for_its_parents_remote_task(self):
        self.follow_up()
        self.resume("main")
        self.wrapped_helper({"messageId": "follow", "threadId": "review", "runId": "review2", "taskId": "resume"})
        # T3 puts the task on the parent and the tool on a native thread without a T3 run.
        self.mac.db.execute(f"""UPDATE {PREFIX}turn_items SET thread_id='helper-thread', run_id=NULL,
            provider_turn_id='helpert1' WHERE json_extract(payload_json,'$.toolName')='t3-code.t3_thread_send'""")
        self.trace("--live")
        calls = [attrs(s) for s in self.mac.sink.spans() if s["name"] == "claude-sonnet-5-5"]
        self.assertEqual([c.get("agent.t3.sender_agent_id") for c in calls], [None, None, "helper", "helper"])
        self.assertEqual({c["judgment.parent_agent_id"] for c in calls}, {"main"})
        self.check_late_delivery()

    def test_a_native_child_can_hold_the_receipt_for_a_remote_launch(self):
        self.remove_native_launch()
        self.wrapped_helper("Task started")
        self.record_task_on_next_turn("launch")
        self.mac.add("provider_turns", "helper-thread", "helper-thread", None, "projected", 1, "completed", iso(START),
                     END, '{"nativeTurnRef":{"nativeId":"helpert1","driver":"codex","strength":"strong"}}')
        self.mac.db.execute(f"""UPDATE {PREFIX}turn_items SET thread_id='helper-thread', run_id=NULL,
            provider_turn_id='projected' WHERE type='dynamic_tool'""")
        self.trace("--live")
        calls = [attrs(s) for s in self.mac.sink.spans() if s["name"] == "claude-sonnet-5-5"]
        self.assertEqual([c["judgment.parent_agent_id"] for c in calls], ["helper", "helper"])
        self.assertIn("No new turns", self.trace("--live"))

    def test_a_taskless_send_keeps_its_helper_turn_during_a_resume(self):
        self.resume("main")
        self.wrapped_helper("Sent")
        self.send("main", delivery="started")
        self.mac.db.execute(f"UPDATE {PREFIX}provider_turns SET completed_at=? WHERE provider_turn_id='main1'", (iso(START + 500),))
        self.mac.db.execute(f"""UPDATE {PREFIX}turn_items SET thread_id='helper-thread', run_id=NULL,
            provider_turn_id='helpert1' WHERE json_extract(payload_json,'$.output.messageId')='follow'""")
        self.trace("--live")
        before = json.loads(self.trace("--live", "--dry-run"))
        self.mac.codex_follow_up()
        self.set_run(self.mac, "main2", "running")
        self.mac.db.execute(f"UPDATE {PREFIX}provider_turns SET started_at=? WHERE provider_turn_id='main2'", (iso(START + 3000),))
        self.mac.db.execute(f"UPDATE {PREFIX}subagents SET run_id='main2',completed_at=NULL,status='running' WHERE subagent_id='helper'")
        self.mac.db.execute(f"UPDATE {PREFIX}turn_items SET run_id='main2',provider_turn_id='main2' WHERE node_id='helper'")
        self.trace("--live")
        after = json.loads(self.trace("--live", "--dry-run"))
        self.assertEqual(after["graph_sha256"], before["graph_sha256"])
        self.assertEqual(after["links"], 2)

    def test_a_send_without_a_turn_id_uses_the_helper_command_that_was_active(self):
        self.resume("main")
        self.mac.codex_follow_up()
        self.mac.db.execute(f"UPDATE {PREFIX}provider_turns SET started_at=?, completed_at=? WHERE provider_turn_id='main1'",
                            (iso(START + 100), iso(START + 600)))
        self.mac.db.execute(f"UPDATE {PREFIX}provider_turns SET started_at=? WHERE provider_turn_id='main2'",
                            (iso(START + 800),))
        log, rows = self.mac.codex_child("helper", "main", "main", "main2", ["t1", "t2"])
        for i, row in enumerate(rows):
            row["timestamp"] = iso(START + 500 * i)
        rows[3]["timestamp"], rows[4]["timestamp"] = iso(START + 2200), iso(START + 2300)
        for index, start, end, reply in [(8, 3800, 3900, "File list"), (3, 900, 2100, "Sent")]:
            call = f"script-{index}"
            rows[index:index] = [
                dict(rows[index], timestamp=iso(START + start),
                     payload=dict(type="custom_tool_call", name="exec", call_id=call, input="run()")),
                dict(rows[index], timestamp=iso(START + end),
                     payload=dict(type="custom_tool_call_output", call_id=call, output=reply)),
            ]
        local.write_log(log, rows)
        self.send("main", delivery="started")
        self.mac.db.execute(f"""UPDATE {PREFIX}turn_items SET thread_id='helper-thread', run_id=NULL,
            provider_turn_id=NULL WHERE json_extract(payload_json,'$.output.messageId')='follow'""")
        self.trace("--live")
        spans = {s["spanId"]: s for s in self.mac.sink.spans()}
        send, = [s for s in spans.values() if s["name"] == "T3 send"]
        helper = spans[send["parentSpanId"]]
        self.assertEqual(attrs(helper)["judgment.agent_id"], "helper")
        self.assertEqual(attrs(spans[helper["parentSpanId"]])["agent.t3.run_id"], cli.spans._ident(32, "t3-run", "main1"))
        self.check_late_delivery()

    def test_a_native_steer_can_reference_a_task_from_an_earlier_provider_session(self):
        self.mac.codex_follow_up()
        self.mac.add("provider_threads", "main", "fresh", "codex", None,
                     '{"nativeThreadRef":{"driver":"codex","nativeId":"fresh","strength":"strong"}}')
        self.mac.db.execute(f"UPDATE {PREFIX}provider_turns SET provider_thread_id='fresh' WHERE provider_turn_id='main2'")
        self.mac.db.execute(f"UPDATE {PREFIX}run_attempts SET payload_json=json_object('nativeThreadId','fresh') WHERE run_id='main2'")
        rows = [json.loads(line) for line in self.mac.codex.read_text().splitlines()]
        split = next(i for i, row in enumerate(rows) if row["payload"].get("turn_id") == "t2")
        local.write_log(self.mac.codex, rows[:split])
        meta = dict(rows[0], payload=dict(rows[0]["payload"], id="fresh"))
        local.write_log(self.mac.codex.with_name("rollout-date-fresh.jsonl"), [meta, *rows[split:]])
        receipt = dict(threadId="review", runId="review1", messageId="adjust", taskId="launch", delivery="steered")
        self.wrapped_helper(receipt, turn=2, parent="fresh")
        self.mac.add("turn_items", "helper-thread", None, "helpert1", "dynamic_tool", None, "completed", json.dumps({
            "toolName": "t3-code.t3_thread_send", "input": {"environmentId": "box"}, "output": receipt,
            "startedAt": iso(START + 1000), "completedAt": iso(START + 2000)}))
        self.dev.add("turn_items", "review", "review1", "review1", "user_message", None, "completed", json.dumps({
            "messageId": "adjust", "linkedSender": self.parent, "inputIntent": "steer", "startedAt": iso(START + 1500)}))
        self.trace("--live")
        delivery, = [attrs(s) for s in self.mac.sink.spans() if s["name"] == "T3 message"]
        self.assertEqual(delivery["agent.t3.sender_agent_id"], "helper")
        self.assertIn("No new turns", self.trace("--live"))

    def record_task_on_next_turn(self, task):
        self.mac.codex_follow_up()
        self.mac.db.execute(f"UPDATE {PREFIX}turn_items SET run_id='main2', provider_turn_id='main2' "
                            "WHERE json_extract(payload_json,'$.output.taskId')=? OR node_id=?", (task, task))
        self.mac.db.execute(f"UPDATE {PREFIX}subagents SET run_id='main2' WHERE subagent_id=?", (task,))

    def test_a_background_helper_can_launch_while_the_coordinator_starts_another_turn(self):
        self.remove_native_launch()
        self.wrapped_helper({"taskId": "launch", "remoteChild": self.child})
        self.record_task_on_next_turn("launch")
        self.trace("--live")
        spans = self.mac.sink.spans()
        calls = [attrs(s) for s in spans if s["name"] == "claude-sonnet-5-5"]
        self.assertEqual([c["judgment.parent_agent_id"] for c in calls], ["helper", "helper"])
        launch, = [s for s in spans if s["name"] == "T3 delegation"]
        issuer = next(s for s in spans if s["spanId"] == launch["parentSpanId"])
        self.assertEqual(attrs(issuer)["judgment.agent_id"], "helper")
        self.assertIn("No new turns", self.trace("--live"))

    def test_an_aborted_helper_cannot_hold_a_later_launch(self):
        log, rows = self.wrapped_helper()
        del rows[4]
        rows[-1]["payload"]["type"] = "turn_aborted"
        local.write_log(log, rows)
        self.remove_native_launch()
        self.record_task_on_next_turn("launch")
        self.mac.db.execute(f"""UPDATE {PREFIX}turn_items SET payload_json=json_set(payload_json,
            '$.nativeItemRef.strength','weak','$.startedAt',?,'$.completedAt',?) WHERE type='dynamic_tool'""",
                            (iso(START + 71), iso(START + 78)))
        self.assertEqual(json.loads(self.trace("--live", "--dry-run"))["awaiting_sender"], 0)
        self.trace("--live")
        calls = [attrs(s) for s in self.mac.sink.spans() if s["name"] == "claude-sonnet-5-5"]
        self.assertEqual([c["judgment.parent_agent_id"] for c in calls], ["main", "main"])
        self.assertIn("No new turns", self.trace())

    def test_the_last_usage_record_cannot_end_an_unanswered_helper_script(self):
        self.remove_native_launch()
        log, rows = self.wrapped_helper()
        del rows[4]
        del rows[-1]
        local.write_log(log, rows)
        self.mac.db.execute(f"UPDATE {PREFIX}subagents SET status='interrupted' WHERE subagent_id='helper'")
        self.mac.db.execute(f"""UPDATE {PREFIX}turn_items SET payload_json=json_set(payload_json,
            '$.nativeItemRef.strength','weak','$.startedAt',?,'$.completedAt',?) WHERE type='dynamic_tool'""",
                            (iso(START + 45), iso(START + 50)))
        self.assertEqual(json.loads(self.trace("--live", "--dry-run"))["awaiting_sender"], 1)
        self.collect_helper_receipt(log, rows, "Unrelated", ordinal=2)
        self.assertEqual(json.loads(self.trace("--live", "--dry-run"))["awaiting_sender"], 1)
        self.trace("--live")
        self.assertNotIn("Review this", self.mac.sink.text())

    def start_coordinator_script(self):
        self.record_task_on_next_turn("launch")
        self.mac.db.execute(f"""UPDATE {PREFIX}turn_items SET payload_json=json_set(payload_json,
            '$.startedAt',?,'$.completedAt',?) WHERE type='dynamic_tool'""", (iso(START + 30), iso(START + 50)))
        rows = [json.loads(line) for line in self.mac.codex.read_text().splitlines()]
        rows[3]["payload"] = dict(type="custom_tool_call", name="exec", call_id="script", input="launch()")
        rows[4]["payload"] = dict(type="custom_tool_call_output", call_id="script", output="Script running with cell ID g3:7\n")
        local.write_log(self.mac.codex, rows)

    def poll_coordinator_script(self, output):
        rows = [json.loads(line) for line in self.mac.codex.read_text().splitlines()]
        call = f"wait-{len(rows)}"
        start = START + (len(rows) - 4) * 10
        rows[-3:-3] = [
            dict(rows[3], timestamp=iso(start + 5), payload=dict(type="function_call", name="wait",
                 call_id=call, arguments='{"cell_id":"g3:7"}')),
            dict(rows[4], timestamp=iso(start + 6), payload=dict(type="function_call_output", call_id=call, output=output)),
        ]
        local.write_log(self.mac.codex, rows)

    def collect_coordinator_launch(self):
        self.poll_coordinator_script(json.dumps({"taskId": "launch", "remoteChild": self.child}))
        self.trace("--live")
        calls = [attrs(s) for s in self.mac.sink.spans() if s["name"] == "claude-sonnet-5-5"]
        self.assertEqual([c["judgment.parent_agent_id"] for c in calls], ["main", "main"])
        spans = {s["spanId"]: s for s in self.mac.sink.spans()}
        launch, = [s for s in spans.values() if s["name"] == "T3 delegation"]
        owner = attrs(spans[launch["parentSpanId"]])
        self.assertEqual(owner["agent.t3.run_id"], cli.spans._ident(32, "t3-run", "main1"))
        self.assertIn("No new turns", self.trace("--live"))

    def test_a_later_wait_identifies_a_coordinator_script_before_its_first_t3_task(self):
        self.start_coordinator_script()
        self.wrapped_helper("File list", turn=2)
        self.collect_coordinator_launch()

    def test_a_launch_between_a_coordinator_script_and_its_wait_keeps_the_original_turn(self):
        self.start_coordinator_script()
        self.poll_coordinator_script("Script running with cell ID g3:7\n")
        self.trace("--live")
        self.assertFalse(any(s["name"] == "T3 delegation" for s in self.mac.sink.spans()))
        report = json.loads(self.trace("--live", "--dry-run"))
        self.assertEqual(report["conversations"]["review"]["accepted"], 2)
        self.assertEqual(report["awaiting_link"], 1)
        self.mac.codex_follow_up(3)
        self.collect_coordinator_launch()

    def test_a_published_launch_survives_a_pending_coordinator_script(self):
        self.start_coordinator_script()
        self.poll_coordinator_script("Script running with cell ID g3:7\n")
        self.mac.db.commit()
        self.dev.db.commit()
        with mock.patch.dict(os.environ, self.mac.box.env, clear=True), \
                mock.patch.object(cli.export, "_native_receipts", return_value={}):
            cli.collect(self.mac.db, self.mac.box.home / ".t3", self.mac.box.project, "p", "main", False,
                        hosts=remote.hosts([self.remote]), live=True)
        self.assertEqual(json.loads(self.trace("--live", "--dry-run"))["awaiting_link"], 1)
        self.trace("--live")
        self.mac.codex_follow_up(3)
        self.collect_coordinator_launch()
        self.assertEqual(json.loads(self.trace("--live", "--dry-run"))["graph_sha256"], local.stored_graph(self.mac.sink))

    def test_an_unrelated_script_cannot_remove_the_parent_when_the_launch_turn_closes(self):
        self.start_coordinator_script()
        self.set_run(self.mac, "main2", "running")
        self.trace("--live")
        self.set_run(self.mac, "main2", "completed")
        self.trace("--live")
        workers = [attrs(s) for s in agents(self.mac.sink.spans()) if attrs(s)["judgment.agent_id"] == "review"]
        self.assertTrue(workers)
        self.assertTrue(all(w.get("judgment.parent_agent_id") == "main" for w in workers))
        self.mac.codex_follow_up(3)
        self.poll_coordinator_script("Tests passed")
        self.trace("--live")
        report = json.loads(self.trace("--live", "--dry-run"))
        self.assertEqual((report["links"], report["awaiting_link"]), (1, 0))

    def return_receipt_in_second_turn(self, receipt):
        self.mac.db.execute(f"""UPDATE {PREFIX}turn_items SET payload_json=json_set(payload_json,
            '$.startedAt',?,'$.completedAt',?) WHERE type='dynamic_tool'""", (iso(START + 75), iso(START + 76)))
        rows = [json.loads(line) for line in self.mac.codex.read_text().splitlines()]
        rows[-3:-3] = [
            dict(rows[3], timestamp=iso(START + 71), payload=dict(rows[3]["payload"], call_id="launch-now")),
            dict(rows[4], timestamp=iso(START + 78), payload=dict(rows[4]["payload"], call_id="launch-now", output=receipt)),
        ]
        local.write_log(self.mac.codex, rows)

    def test_a_background_script_cannot_move_a_launch_by_repeating_its_receipt(self):
        self.start_coordinator_script()
        receipt = json.dumps({"taskId": "launch", "remoteChild": self.child})
        self.return_receipt_in_second_turn(receipt)
        self.trace("--live")
        self.mac.codex_follow_up(3)
        self.poll_coordinator_script(receipt)
        self.trace("--live")
        launch, = [s for s in self.mac.sink.spans() if s["name"] == "T3 delegation"]
        owner = next(s for s in agents(self.mac.sink.spans()) if s["spanId"] == launch["parentSpanId"])
        self.assertEqual(attrs(owner)["agent.t3.run_id"], cli.spans._ident(32, "t3-run", "main2"))

    def test_an_older_helper_cannot_claim_the_coordinators_launch_or_send(self):
        self.start_coordinator_script()
        self.send("main", delivery="started")
        self.resume("main")
        self.mac.db.execute(f"""UPDATE {PREFIX}turn_items SET provider_turn_id='main2',run_id='main2'
                                WHERE json_extract(payload_json,'$.output.messageId')='follow'""")
        receipt = json.dumps([{"taskId": "launch", "remoteChild": self.child},
                              {"messageId": "follow", "threadId": "review", "runId": "review2"}])
        self.return_receipt_in_second_turn(receipt)
        log, helper, _ = self.yield_helper_command("Pending")
        self.trace("--live")
        self.assertEqual(json.loads(self.trace("--live", "--dry-run"))["links"], 2)
        self.collect_helper_receipt(log, helper, receipt, ordinal=3)
        self.trace("--live")
        self.check_late_delivery()
        self.assertEqual(json.loads(self.trace("--live", "--dry-run"))["links"], 2)
        calls = [attrs(s) for s in self.mac.sink.spans() if s["name"] == "claude-sonnet-5-5"]
        self.assertEqual([c.get("judgment.parent_agent_id") for c in calls], ["main"] * 4)
        self.assertEqual([c.get("agent.t3.sender_agent_id") for c in calls], [None, None, "main", "main"])

    def test_a_coordinator_receipt_in_a_third_turn_releases_a_launch_that_overlaps_a_helper(self):
        self.start_coordinator_script()
        self.wrapped_helper("File list", turn=2)
        self.trace("--live")
        self.assertEqual(json.loads(self.trace("--live", "--dry-run"))["awaiting_sender"], 1)
        self.mac.codex_follow_up(3)
        self.collect_coordinator_launch()

    def test_an_abandoned_helper_cell_does_not_hide_a_confirmed_coordinator_launch(self):
        self.start_coordinator_script()
        self.yield_helper_command("Unrelated")
        receipt = json.dumps({"taskId": "launch", "remoteChild": self.child})
        self.poll_coordinator_script(receipt)
        self.assertIn("model calls 5", self.trace("--live"))
        self.assertIn("No new turns", self.trace())
        calls = [attrs(s) for s in self.mac.sink.spans() if s["name"] == "claude-sonnet-5-5"]
        self.assertEqual([c["judgment.parent_agent_id"] for c in calls], ["main", "main"])

    def test_competing_script_receipts_need_a_verified_source(self):
        self.start_coordinator_script()
        receipt = json.dumps({"taskId": "launch", "remoteChild": self.child})
        self.return_receipt_in_second_turn(receipt)
        log, helper, _ = self.yield_helper_command("Pending")
        self.collect_helper_receipt(log, helper, receipt, ordinal=3)
        self.mac.db.execute(f"UPDATE {PREFIX}turn_items SET payload_json=json_set(payload_json,"
                            "'$.nativeItemRef.strength','weak') WHERE type='dynamic_tool'")
        self.trace("--live")
        self.assertEqual(json.loads(self.trace("--live", "--dry-run"))["awaiting_sender"], 1)
        self.assertNotIn("Review this", self.mac.sink.text())
        self.mac.db.execute(f"UPDATE {PREFIX}turn_items SET payload_json=json_set(payload_json,"
                            "'$.nativeItemRef.strength','strong') WHERE type='dynamic_tool'")
        self.assertIn("model calls 2", self.trace("--live"))
        self.assertIn("No new turns", self.trace("--live"))

    def test_one_helper_wrapper_can_print_adjacent_launch_and_send_receipts(self):
        self.follow_up()
        self.resume("main")
        self.remove_native_launch()
        self.wrapped_helper({"taskId": "launch", "remoteChild": self.child},
                            {"messageId": "follow", "threadId": "review", "runId": "review2"})
        self.trace("--live")
        spans = self.mac.sink.spans()
        helper, = [s for s in agents(spans) if attrs(s)["judgment.agent_id"] == "helper"]
        sources = [s for s in spans if attrs(s).get("judgment.link.target_span_id")]
        self.assertEqual([s["parentSpanId"] for s in sources], [helper["spanId"], helper["spanId"]])
        self.assertEqual(len({attrs(s)["judgment.link.target_span_id"] for s in sources}), 2)

    def test_unrelated_helper_command_cannot_block_an_interrupted_launch(self):
        self.mac.db.execute(f"UPDATE {PREFIX}turn_items SET status='cancelled' WHERE type='dynamic_tool'")
        self.wrapped_helper("file listing")
        self.trace("--live")
        calls = [attrs(s) for s in self.mac.sink.spans() if s["name"] == "claude-sonnet-5-5"]
        self.assertEqual([c["judgment.parent_agent_id"] for c in calls], ["main", "main"])

    def test_a_helper_receipt_cannot_replace_a_verified_interrupted_launch(self):
        self.mac.db.execute(f"""UPDATE {PREFIX}turn_items SET status='cancelled',
            payload_json=json_set(payload_json,'$.startedAt',?,'$.completedAt',?,
            '$.output',json_object('structuredContent',json_extract(payload_json,'$.output'))) WHERE type='dynamic_tool'""",
                            (iso(START + 30), iso(START + 40)))
        log, rows = self.wrapped_helper({"taskId": "launch", "remoteChild": self.child})
        for i, row in enumerate(rows):
            row["timestamp"] = iso(START + 1000 + i)
        local.write_log(log, rows)
        self.trace("--live")
        spans = {s["spanId"]: s for s in self.mac.sink.spans()}
        launch, = [s for s in spans.values() if s["name"] == "T3 delegation"]
        self.assertEqual(attrs(spans[launch["parentSpanId"]])["judgment.agent_id"], "main")
        calls = [attrs(s) for s in spans.values() if s["name"] == "claude-sonnet-5-5"]
        self.assertEqual([c["judgment.parent_agent_id"] for c in calls], ["main", "main"])

    def test_canceled_calls_with_multiple_text_blocks_cannot_block_an_unrelated_worker(self):
        blocks = [{"type": "text", "text": json.dumps({"taskId": key})} for key in ("one", "two")]
        for name in ("t3_thread_read", "delegate_task"):
            self.mac.add("turn_items", "main", "main1", "main1", "dynamic_tool", None, "cancelled", json.dumps({
                "toolName": "mcp__t3-code__tool_call", "input": {"name": name}, "output": {"content": blocks},
            }))
        self.assertIn("model calls 3", self.trace("--live"))
        self.assertEqual(json.loads(self.trace("--live", "--dry-run"))["links"], 1)

    def test_a_helper_echo_during_a_pending_launch_waits_for_the_original_receipt(self):
        self.start_coordinator_script()
        log, rows = self.wrapped_helper({"taskId": "launch", "remoteChild": self.child}, turn=2)
        for index, row in enumerate(rows):
            row["timestamp"] = iso(START + 35 + index)
        local.write_log(log, rows)
        self.trace("--live")
        self.assertNotIn("Review this", self.mac.sink.text())
        self.assertEqual(json.loads(self.trace("--live", "--dry-run"))["awaiting_sender"], 1)
        self.mac.codex_follow_up(3)
        self.collect_coordinator_launch()

    def test_a_helper_query_can_span_the_original_launch_and_return_before_the_wait(self):
        self.start_coordinator_script()
        self.mac.db.execute(f"""UPDATE {PREFIX}turn_items SET payload_json=json_set(payload_json,
            '$.startedAt',?,'$.completedAt',?) WHERE type='dynamic_tool'""", (iso(START + 85), iso(START + 86)))
        log, rows = self.wrapped_helper({"taskId": "launch", "remoteChild": self.child}, turn=2)
        for row, offset in zip(rows, [72, 73, 74, 75, 90, 91, 92]):
            row["timestamp"] = iso(START + offset)
        local.write_log(log, rows)
        self.trace("--live")
        report = json.loads(self.trace("--live", "--dry-run"))
        self.assertEqual(report["awaiting_sender"], 1)
        self.assertEqual(report["conversations"]["review"]["accepted"], 0)
        self.mac.codex_follow_up(3)
        self.collect_coordinator_launch()

    def test_a_helper_in_a_later_turn_cannot_take_an_interrupted_launch(self):
        self.mac.db.execute(f"""UPDATE {PREFIX}turn_items SET status='cancelled',
            payload_json=json_remove(payload_json,'$.output') WHERE type='dynamic_tool'""")
        self.trace("--live")
        self.mac.codex_follow_up()
        self.wrapped_helper("File list", turn=2)
        self.trace("--live")
        workers = [attrs(s) for s in agents(self.mac.sink.spans()) if attrs(s)["judgment.agent_id"] == "review"]
        self.assertEqual([w["judgment.parent_agent_id"] for w in workers], ["main"])
        self.assertIn("No new turns", self.trace("--live"))

    def test_wrapper_can_label_or_group_complete_receipts(self):
        launch = {"taskId": "launch", "remoteChild": self.child}
        send = {"messageId": "follow", "threadId": "review", "runId": "review2"}
        for output in (json.dumps([launch, send], indent=2),
                       f"worker {{review}}\n{json.dumps(launch)}\n[send] {json.dumps(send)}",
                       json.dumps([{"content": [{"type": "text", "text": json.dumps(launch)}]},
                                   {"structuredContent": send}]),
                       f"Launched: {json.dumps(launch, indent=2)}\nSent: {json.dumps(send)}"):
            self.assertEqual(list(cli.export._native_results(output, wrapped=True)), [launch, send])

    def test_unrelated_mcp_results_cannot_discard_a_receipt(self):
        launch = {"taskId": "launch", "remoteChild": self.child}
        unrelated = {"content": [{"type": "text", "text": json.dumps({"id": i})} for i in (1, 2)]}
        blocks = [{"type": "text", "text": json.dumps(launch)}]
        output = json.dumps(unrelated) + json.dumps(blocks)
        self.assertEqual(list(cli.export._native_results(output, wrapped=True)), [launch])

    def test_live_holds_a_launch_until_the_helper_returns_a_complete_receipt(self):
        self.remove_native_launch()
        log, rows = self.wrapped_helper({"taskId": "launch", "remoteChild": self.child})
        result = rows[4]["payload"]["output"][1]
        receipt = result["text"]
        result["text"] = receipt[:-9]
        local.write_log(log, rows)
        self.assertIn("native helper", self.trace(success=False))
        self.trace("--live")
        self.assertEqual(json.loads(self.trace("--live", "--dry-run"))["awaiting_sender"], 1)
        self.assertNotIn("Review this", self.mac.sink.text())
        self.mac.db.execute(f"UPDATE {PREFIX}turn_items SET status='cancelled' WHERE type='dynamic_tool'")
        self.assertEqual(json.loads(self.trace("--live", "--dry-run"))["awaiting_sender"], 1)
        result["text"] = "[launch] " + receipt
        local.write_log(log, rows)
        self.assertIn("model calls 2", self.trace("--live"))
        calls = [attrs(s) for s in self.mac.sink.spans() if s["name"] == "claude-sonnet-5-5"]
        self.assertEqual([c["judgment.parent_agent_id"] for c in calls], ["helper", "helper"])
        self.assertIn("No new turns", self.trace("--live"))

    def test_a_late_wait_keeps_the_helper_that_started_the_send(self):
        self.follow_up()
        self.resume("main")
        log, rows = self.wrapped_helper({"messageId": "follow", "threadId": "review", "runId": "review2"})
        output = rows[4]["payload"]["output"]
        rows[4]["payload"]["output"] = "Script running with cell ID g3:7\n"
        rows[5:5] = [
            dict(rows[3], timestamp=iso(START + 3000), payload={
                "type": "function_call", "name": "wait", "call_id": "collect", "arguments": '{"cell_id":"g3:7"}'}),
            dict(rows[4], timestamp=iso(START + 3100), payload={
                "type": "function_call_output", "call_id": "collect", "output": output}),
        ]
        for row in rows[7:]:
            row["timestamp"] = iso(START + 3200)
        local.write_log(log, rows)
        self.trace("--live")
        calls = [attrs(s) for s in self.mac.sink.spans() if s["name"] == "claude-sonnet-5-5"]
        self.assertEqual([c.get("agent.t3.sender_agent_id") for c in calls], [None, None, "helper", "helper"])
        self.check_late_delivery()

    def yield_helper_command(self, result):
        log, rows = self.wrapped_helper(result)
        receipt = rows[4]["payload"]["output"]
        rows[4]["payload"]["output"] = "Script running with cell ID g3:7\n"
        local.write_log(log, rows)
        return log, rows, receipt

    def collect_helper_receipt(self, log, rows, receipt, ordinal):
        self.mac.codex_follow_up(ordinal)
        run = f"main{ordinal}"
        self.mac.db.execute(f"UPDATE {PREFIX}subagents SET run_id=? WHERE subagent_id='helper'", (run,))
        self.mac.db.execute(f"UPDATE {PREFIX}turn_items SET run_id=?,provider_turn_id=? WHERE node_id='helper'", (run, run))
        for kind, payload in [
            ("event_msg", {"type": "task_started", "turn_id": "helpert2", "root_turn_id": f"t{ordinal}"}),
            ("response_item", {"type": "function_call", "name": "wait", "call_id": "collect", "arguments": '{"cell_id":"g3:7"}'}),
            ("response_item", {"type": "function_call_output", "call_id": "collect", "output": receipt}),
            ("token_usage_record", {"response_id": "helpert2", "usage": {"input_tokens": 5, "output_tokens": 1}}),
            ("event_msg", {"type": "task_complete", "turn_id": "helpert2"}),
        ]:
            rows.append(dict(timestamp=iso(START + 3000 + len(rows)), type=kind, payload=payload))
        local.write_log(log, rows)

    def test_a_receipt_in_the_next_turn_releases_the_original_send(self):
        self.follow_up()
        self.resume("main")
        pending = self.yield_helper_command({"messageId": "follow", "threadId": "review", "runId": "review2"})
        self.trace("--live")
        self.assertEqual(json.loads(self.trace("--live", "--dry-run"))["awaiting_sender"], 1)
        self.collect_helper_receipt(*pending, ordinal=2)
        self.assertEqual(json.loads(self.trace("--live", "--dry-run"))["awaiting_sender"], 0)
        self.trace("--live")
        calls = [attrs(s) for s in self.mac.sink.spans() if s["name"] == "claude-sonnet-5-5"]
        self.assertEqual([c.get("agent.t3.sender_agent_id") for c in calls], [None, None, "helper", "helper"])
        self.check_late_delivery()

    def test_a_background_launch_waits_for_the_receipt_after_the_coordinator_closes_another_turn(self):
        self.remove_native_launch()
        pending = self.yield_helper_command({"taskId": "launch", "remoteChild": self.child})
        self.record_task_on_next_turn("launch")
        self.check_background_launch(pending)

    def test_an_interrupted_wait_does_not_end_the_helpers_cell(self):
        self.interrupt_helper_wait(None)

    def test_a_codex_wait_abort_does_not_end_the_helpers_cell(self):
        self.interrupt_helper_wait("aborted by user after 0.1s")

    def test_a_wait_aborted_before_dispatch_does_not_end_the_helpers_cell(self):
        self.interrupt_helper_wait("aborted before dispatch")

    def interrupt_helper_wait(self, output):
        self.remove_native_launch()
        pending = self.yield_helper_command({"taskId": "launch", "remoteChild": self.child})
        log, rows, _ = pending
        rows.insert(5, dict(rows[3], timestamp=iso(START + 35), payload=dict(
            type="function_call", name="wait", call_id="first-wait", arguments='{"cell_id":"g3:7"}')))
        if output:
            rows.insert(6, dict(rows[4], timestamp=iso(START + 36), payload=dict(
                type="function_call_output", call_id="first-wait", output=output)))
        rows[-1]["payload"]["type"] = "turn_aborted"
        local.write_log(log, rows)
        self.record_task_on_next_turn("launch")
        self.mac.db.execute(f"""UPDATE {PREFIX}turn_items SET payload_json=json_set(payload_json,
            '$.startedAt',?,'$.completedAt',?) WHERE type='dynamic_tool'""", (iso(START + 91), iso(START + 95)))
        self.check_background_launch(pending)

    def check_background_launch(self, pending):
        self.trace("--live")
        self.assertNotIn("Review this", self.mac.sink.text())
        self.assertEqual(json.loads(self.trace("--live", "--dry-run"))["awaiting_sender"], 1)
        self.collect_helper_receipt(*pending, ordinal=3)
        self.trace("--live")
        calls = [attrs(s) for s in self.mac.sink.spans() if s["name"] == "claude-sonnet-5-5"]
        self.assertEqual([c["judgment.parent_agent_id"] for c in calls], ["helper", "helper"])
        self.assertIn("No new turns", self.trace("--live"))

    def test_an_unrelated_direct_launch_cannot_claim_an_interrupted_helper_task(self):
        self.mac.db.execute(f"""UPDATE {PREFIX}turn_items SET status='cancelled',
            payload_json=json_set(payload_json,'$.nativeItemRef.nativeId','inner') WHERE type='dynamic_tool'""")
        pending = self.yield_helper_command({"taskId": "launch", "remoteChild": self.child})
        self.trace("--live")
        self.assertNotIn("Review this", self.mac.sink.text())
        self.collect_helper_receipt(*pending, ordinal=2)
        self.trace("--live")
        calls = [attrs(s) for s in self.mac.sink.spans() if s["name"] == "claude-sonnet-5-5"]
        self.assertEqual([c["judgment.parent_agent_id"] for c in calls], ["helper", "helper"])
        self.assertIn("No new turns", self.trace("--live"))

    def test_a_background_send_holds_only_the_follow_up_until_the_helper_returns_the_receipt(self):
        self.follow_up()
        self.resume("main")
        pending = self.yield_helper_command({"messageId": "follow", "threadId": "review", "taskId": "resume"})
        self.record_task_on_next_turn("resume")
        self.trace("--live")
        self.assertIn("Review this", self.mac.sink.text())
        self.assertNotIn("Add 4", self.mac.sink.text())
        self.assertEqual(json.loads(self.trace("--live", "--dry-run"))["awaiting_sender"], 1)
        self.collect_helper_receipt(*pending, ordinal=3)
        self.trace("--live")
        calls = [attrs(s) for s in self.mac.sink.spans() if s["name"] == "claude-sonnet-5-5"]
        self.assertEqual([c["judgment.parent_agent_id"] for c in calls], ["main"] * 4)
        self.assertEqual([c.get("agent.t3.sender_agent_id") for c in calls], [None, None, "helper", "helper"])
        self.check_late_delivery()

    def test_incoming_message_waits_for_the_send_receipt_of_a_closed_helper(self):
        self.resume("main")
        self.wrapped_helper({"messageId": "follow", "threadId": "review", "runId": "review2"})
        self.trace("--live")
        self.assertNotIn("Add 4", self.mac.sink.text())
        self.assertEqual(json.loads(self.trace("--live", "--dry-run"))["awaiting_sender"], 1)
        self.send("main", delivery="started")
        self.assertIn("model calls 2", self.trace("--live"))
        calls = [attrs(s) for s in self.mac.sink.spans() if s["name"] == "claude-sonnet-5-5"]
        self.assertEqual([c.get("agent.t3.sender_agent_id") for c in calls], [None, None, "helper", "helper"])
        self.check_late_delivery()

    def check_late_delivery(self, delivery="started"):
        latest = {s["spanId"]: s for s in self.mac.sink.spans()}
        sender, = [s for s in latest.values() if attrs(s).get("agent.t3.delivery") == delivery]
        target = latest[attrs(sender)["judgment.link.target_span_id"]]
        self.assertEqual(attrs(target)["judgment.link.source_span_id"], sender["spanId"])
        self.assertIn("No new turns", self.trace("--live"))

    def test_a_late_send_links_a_known_sender_to_an_already_accepted_recipient(self):
        self.resume("main")
        self.assertIn("model calls 5", self.trace("--live"))
        self.send("main", delivery="started")
        self.assertIn("model calls 0", self.trace("--live"))
        self.check_late_delivery()

    def new_coordinator_session(self):
        self.mac.turn("main", "codex", "t2", ordinal=2)
        ref = {"nativeId": "next", "strength": "strong", "driver": "codex"}
        self.mac.add("provider_threads", "main", "new", "codex", None, json.dumps({"nativeThreadRef": ref}))
        self.mac.db.execute(f"UPDATE {PREFIX}provider_turns SET provider_thread_id='new' WHERE provider_turn_id='main2'")
        self.mac.db.execute(f"UPDATE {PREFIX}run_attempts SET payload_json=json_set(payload_json,'$.nativeThreadId','next') "
                            "WHERE run_id='main2'")
        rows = [json.loads(line) for line in self.mac.codex.read_text().splitlines()]
        rows[0]["payload"]["id"] = "next"
        rows[1]["payload"]["turn_id"] = rows[-1]["payload"]["turn_id"] = "t2"
        rows[3:5] = [dict(rows[3], payload={"type": "message", "role": "assistant",
                                          "content": [{"type": "output_text", "text": "Done"}]})]
        local.write_log(self.mac.codex.with_name("rollout-date-next.jsonl"), rows)

    def test_a_new_coordinator_session_does_not_erase_a_previously_verified_sender(self):
        self.resume("main")
        self.trace("--live")
        self.new_coordinator_session()
        self.trace("--live")
        review = [attrs(s) for s in agents(self.mac.sink.spans()) if attrs(s)["judgment.agent_id"] == "review"]
        self.assertEqual(review[-1]["agent.t3.sender_agent_id"], "main")

    def test_a_remote_upgrade_checks_the_coordinators_receipt_before_it_opens_the_previous_session(self):
        self.dev.thread("planner", "antigravity", "review")
        self.dev.turn("planner", "antigravity", "planner:turn:1")
        self.dev.launch("review", "planner", "plan")
        self.dev.antigravity_log("planner", [local.request("Initial plan"), local.response("17")])
        self.trace()
        self.mac.use_legacy_planner_receipt()
        # The second turn finished between the last export and the session change.
        self.dev.turn("planner", "antigravity", "planner:turn:2", ordinal=2)
        self.dev.antigravity_log("planner", [local.request("Initial plan"), local.response("17"),
                                            local.request("Refine"), local.response("19")])
        self.dev.switch_antigravity_session(ordinal=3)
        receipt = self.mac.box.state / "t3" / cli.spans._ident(32, "antigravity", "planner", "planner:turn:1")
        data = receipt.read_text()
        receipt.unlink()
        self.assertIn("binding", self.trace("--live", success=False))
        self.assertNotIn("Initial plan", self.reply.read_text())
        receipt.write_text("other\n" + data.partition("\n")[2])
        self.assertIn("another T3 session", self.trace("--live", success=False))
        receipt.write_text(data)
        self.assertIn("model calls 2", self.trace("--live"))
        self.assertIn("No new turns", self.trace("--live"))
        calls = [attrs(s) for s in self.mac.sink.spans() if s["name"] == "gemini-4-carbon-high"]
        self.assertEqual([c["gen_ai.conversation.id"] for c in calls], ["planner", "planner", "next"])
        self.assertIn("Refine", calls[1]["judgment.input"])
        self.assertNotIn("Initial plan", calls[-1]["judgment.input"])

    def test_a_remote_antigravity_session_can_restart_during_its_first_turn(self):
        self.dev.thread("planner", "antigravity", "review")
        self.dev.turn("planner", "antigravity", "planner:turn:1")
        self.dev.launch("review", "planner", "plan")
        self.set_run(self.dev, "planner1", "running")
        self.assertIn("model calls 3", self.trace("--live"))
        self.dev.antigravity_log("planner", [local.request("Initial plan"), local.response("17")])
        self.set_run(self.dev, "planner1", "completed")
        self.dev.switch_antigravity_session()
        self.assertIn("model calls 2", self.trace("--live"))
        self.mac.codex_follow_up()
        self.assertIn("model calls 1", self.trace("--live"))
        self.assertIn("No new turns", self.trace("--live"))

    def test_an_ssh_outage_cannot_erase_a_verified_local_antigravity_session(self):
        self.restart_local_planner_during_outage()
        self.assertIn("model calls 5", self.trace("--live"))
        self.assertIn("No new turns", self.trace("--live"))

    def test_an_ssh_outage_after_checkpoint_loss_keeps_a_new_local_session(self):
        self.assertIn("model calls 3", self.trace("--live"))
        checkpoint, = (self.mac.box.state / "t3/checkpoints").iterdir()
        checkpoint.unlink()
        self.restart_local_planner_during_outage()
        self.assertIn("model calls 2", self.trace("--live"))
        self.assertIn("No new turns", self.trace("--live"))

    def restart_local_planner_during_outage(self):
        before = len(self.mac.sink.requests)
        self.mac.thread("planner", "antigravity", "main")
        self.mac.turn("planner", "antigravity", "planner:turn:1")
        self.mac.launch("main", "planner", "plan")
        self.set_run(self.mac, "planner1", "running")
        ssh = self.mac.box.dir / "ssh"
        working = ssh.read_text()
        ssh.write_text("#!/bin/sh\nexit 255\n")
        self.assertIn("Cannot reach", self.trace("--live", success=False))
        self.assertEqual(len(self.mac.sink.requests), before)
        self.mac.antigravity_log("planner", [local.request("Initial plan"), local.response("17")])
        self.set_run(self.mac, "planner1", "completed")
        self.mac.switch_antigravity_session()
        ssh.write_text(working)

    def test_a_remote_binding_request_cannot_read_an_arbitrary_local_path(self):
        folder = self.mac.box.dir / "receipts"
        folder.mkdir()
        outside = self.mac.box.dir / "outside"
        outside.write_text("policy\n" + "a" * 16)
        key = "b" * 32
        with self.assertRaisesRegex(store.Unavailable, "invalid Antigravity binding"):
            cli._previous_receipts(folder, "policy", [(key, "../outside")])
        link = folder / ("c" * 32)
        link.symlink_to(outside)
        with self.assertRaisesRegex(store.Unavailable, "symbolic link"):
            cli._previous_receipts(folder, "policy", [(key, link.name)])

    def worker_with_incoming_message(self):
        self.mac.thread("worker", "antigravity", "main")
        self.mac.launch("main", "worker", "worker-launch")
        self.mac.turn("worker", "antigravity", "worker:turn:1")
        self.mac.turn("worker", "antigravity", "worker:turn:2", ordinal=2)
        self.mac.db.execute(f"UPDATE {PREFIX}runs SET payload_json=json_object('userMessageId','note') WHERE run_id='worker2'")
        self.mac.add("turn_items", "worker", "worker2", None, "user_message", None, "completed",
                     '{"messageId":"note","senderThreadId":"main","inputIntent":"turn_start","text":"Add four"}')
        return self.mac.antigravity_log("worker", [
            local.request("Count"), local.response("17"), local.request("Add four"), local.response("21"),
        ])

    def check_late_reply_sender(self, log):
        self.new_coordinator_session()
        local.append_steps(log, iso(START + 7000), local.notice("system", "Check again"), local.response("Confirmed"))
        self.assertIn("model calls 2", self.trace("--live"))
        worker = [attrs(s) for s in self.mac.sink.spans() if attrs(s).get("gen_ai.conversation.id") == "worker"]
        calls = [s for s in worker if s["judgment.span_kind"] == "llm"]
        self.assertEqual([s.get("agent.t3.sender_agent_id") for s in calls], [None, "main", "main"])
        self.assertEqual(worker[-1]["agent.t3.sender_agent_id"], "main")

    def test_a_late_antigravity_reply_keeps_its_sender_after_a_coordinator_session_change(self):
        log = self.worker_with_incoming_message()
        self.trace("--live")
        self.check_late_reply_sender(log)

    def test_an_upgrade_saves_the_sender_before_a_late_antigravity_reply(self):
        log = self.worker_with_incoming_message()
        self.trace()
        receipt = self.mac.box.state / "t3" / cli.spans._ident(32, "antigravity", "worker", "worker:turn:2")
        receipt.write_text("\n".join(line.partition(":")[0] for line in receipt.read_text().splitlines()))
        self.trace("--live")
        self.check_late_reply_sender(log)

    def test_a_late_send_after_a_session_change_identifies_the_sender_on_each_call(self):
        def check_wait():
            self.trace("--live")
            report = json.loads(self.trace("--live", "--dry-run"))
            self.assertEqual(report["awaiting_sender"], 1)
            self.assertEqual(report["conversations"]["review"]["accepted"], 2)

        self.new_coordinator_session()
        self.set_run(self.mac, "main2", "running")
        self.resume("main")
        # The worker can finish before the new session has a provider turn.
        turn = self.mac.db.execute(f"SELECT * FROM {PREFIX}provider_turns WHERE provider_turn_id='main2'").fetchone()
        self.mac.db.execute(f"DELETE FROM {PREFIX}provider_turns WHERE provider_turn_id='main2'")
        check_wait()
        self.mac.add("provider_turns", *turn)
        check_wait()
        self.send("main", delivery="started")
        self.mac.db.execute(f"""UPDATE {PREFIX}turn_items SET provider_turn_id='main2',run_id='main2'
                                WHERE json_extract(payload_json,'$.output.messageId')='follow'""")
        self.set_run(self.mac, "main2", "completed")
        self.trace("--live")
        calls = [attrs(s) for s in self.mac.sink.spans() if s["name"] == "claude-sonnet-5-5"]
        self.assertEqual([c.get("agent.t3.sender_agent_id") for c in calls], [None, None, "next", "next"])
        self.check_late_delivery()

    def test_an_unbound_send_outside_the_swarm_cannot_delay_a_remote_worker(self):
        self.set_run(self.mac, "main1", "running")
        self.mac.add("turn_items", "main", "main1", None, "dynamic_tool", None, "completed", json.dumps({
            "toolName": "t3-code.t3_thread_send",
            "output": {"threadId": "outside", "messageId": "note", "runId": "outside1", "delivery": "started"},
        }))
        self.assertIn("model calls 2", self.trace("--live"))
        report = json.loads(self.trace("--live", "--dry-run"))
        self.assertEqual(report["conversations"]["review"]["accepted"], 2)
        self.assertEqual(report["awaiting_sender"], 0)
        self.assertEqual(report["awaiting_link"], 0)

    def test_an_unbound_send_holds_only_the_remote_recipient_turn(self):
        self.resume("main")
        self.send("main", delivery="started")
        self.mac.db.execute(f"""UPDATE {PREFIX}turn_items SET provider_turn_id=NULL
                                WHERE json_extract(payload_json,'$.output.messageId')='follow'""")
        self.assertIn("provider turn", self.trace(success=False))
        self.assertFalse(self.mac.sink.requests)
        self.assertIn("model calls 3", self.trace("--live"))
        report = json.loads(self.trace("--live", "--dry-run"))
        self.assertEqual(report["awaiting_sender"], 1)
        self.assertEqual(report["conversations"]["review"]["accepted"], 2)
        # A retry can leave both the unbound record and the verified receipt for the same message.
        self.send("main", delivery="started")
        self.assertIn("model calls 2", self.trace("--live"))
        self.check_late_delivery()

    def test_live_can_add_a_link_to_a_turn_from_a_standard_export(self):
        self.assertIn("model calls 3", self.trace())
        self.follow_up()
        self.resume("main")
        self.assertIn("model calls 2", self.trace("--live"))
        self.check_late_delivery()

    def use_policy_receipts(self):
        for path in (self.mac.box.state / "t3").iterdir():
            if path.is_file() and len(path.name) == 32:
                path.write_text(path.read_text().splitlines()[0])

    def check_upgraded_launch(self):
        report = json.loads(self.trace("--live", "--dry-run"))
        self.assertIn("model calls 0", self.trace("--live"))
        self.assertIn("No new turns", self.trace("--live"))
        latest = {s["spanId"]: s for s in self.mac.sink.spans()}
        self.assertEqual(report["spans"], len(latest))
        source, = [s for s in latest.values() if attrs(s).get("judgment.link.target_span_id")]
        target = latest[attrs(source)["judgment.link.target_span_id"]]
        self.assertEqual(attrs(target)["judgment.link.source_span_id"], source["spanId"])
        return source

    def test_a_stronger_tool_id_cannot_duplicate_a_launch_after_an_upgrade(self):
        self.mac.db.execute(f"UPDATE {PREFIX}turn_items SET payload_json=json_set(payload_json,'$.nativeItemRef.strength','weak') "
                            "WHERE type='dynamic_tool'")
        self.trace()
        original, = [s for s in self.mac.sink.spans() if s["name"] == "T3 delegation"]
        self.use_policy_receipts()
        self.mac.db.execute(f"UPDATE {PREFIX}turn_items SET payload_json=json_set(payload_json,'$.nativeItemRef.strength','strong') "
                            "WHERE type='dynamic_tool'")
        self.assertEqual(self.check_upgraded_launch()["spanId"], original["spanId"])

    def test_a_new_delivery_can_link_to_an_older_receipt_without_span_ids(self):
        self.trace()
        self.use_policy_receipts()
        self.check_upgraded_launch()
        self.follow_up()
        self.resume("main")
        self.assertIn("model calls 2", self.trace("--live"))
        self.check_late_delivery()

    def antigravity_sender(self):
        self.mac.thread("counter", "antigravity", "main")
        self.mac.launch("main", "counter", "count")
        self.mac.turn("counter", "antigravity", "counter:turn:1")
        child = "11111111-1111-1111-1111-111111111111"
        launch = {"conversationId": child, "workspaceUris": [self.mac.box.project.as_uri()]}
        log = self.mac.antigravity_log("counter", [
            local.request("Start"), local.response("", {"name": "invoke_subagent", "args": {"Prompt": "Count"}}),
            {"type": "GENERIC", "source": "MODEL", "content": json.dumps(launch)}, local.response("Ready"),
        ])
        helper = self.mac.antigravity_log(child, [local.notice("counter", "Count"), local.response("17")])
        return log, helper, child

    def append_helper_send(self, log, helper, child, receipt):
        stamp = iso(START + 7000)
        local.append_steps(log, stamp, local.notice("system", "Continue"),
                           local.response("", {"name": "send_message", "args": {"Recipient": child, "Message": "Send"}}),
                           {"type": "GENERIC", "source": "MODEL", "content": "Sent"}, local.response("Done"))
        local.append_steps(helper, stamp, local.notice("counter", "Send"),
                           local.response("", {"name": "mcp_t3-code_t3_thread_send", "args": {"threadId": "review"}}),
                           {"type": "GENERIC", "source": "MODEL", "content": "Duration: 1s\n" + json.dumps(receipt)},
                           local.response("Sent"))

    def restart_review(self, sender):
        self.resume(sender)
        self.dev.db.executescript(f"""
            UPDATE {PREFIX}runs SET payload_json='{{"userMessageId":"follow"}}' WHERE run_id='review1';
            UPDATE {PREFIX}run_attempts SET payload_json=json_set(payload_json,'$.rootNodeId','start'),
                status='superseded' WHERE run_id='review1';
            UPDATE {PREFIX}turn_items SET node_id='start' WHERE run_id='review1';
            UPDATE {PREFIX}run_attempts SET run_id='review1',attempt_ordinal=2,
                payload_json=json_set(payload_json,'$.rootNodeId','retry','$.reason','steering_restart') WHERE run_id='review2';
            UPDATE {PREFIX}turn_items SET node_id='retry',run_id='review1' WHERE run_id='review2';
            DELETE FROM {PREFIX}runs WHERE run_id='review2';
        """)

    def test_a_restarted_attempt_waits_for_its_own_sender(self):
        log, helper, child = self.antigravity_sender()
        self.restart_review("counter")
        self.trace("--live")
        self.assertIn("Review this", self.mac.sink.text())
        self.assertNotIn("Add 4", self.mac.sink.text())
        self.assertEqual(json.loads(self.trace("--live", "--dry-run"))["awaiting_sender"], 1)
        receipt = {"threadId": "review", "messageId": "follow", "runId": "review1", "delivery": "steered"}
        self.append_helper_send(log, helper, child, receipt)
        self.send("counter", **receipt)
        self.trace("--live")
        calls = [attrs(s) for s in self.mac.sink.spans() if s["name"] == "claude-sonnet-5-5"]
        self.assertEqual([c.get("agent.t3.sender_agent_id") for c in calls], [None, None, child, child])
        self.assertIn("No new turns", self.trace("--live"))

    def test_a_promoted_restart_can_finish_before_both_sender_records_arrive(self):
        self.check_late_restart_author(inputIntent="promoted_queued_to_steer")

    def test_an_agent_restart_without_a_source_waits_for_the_sender(self):
        self.check_late_restart_author(inputIntent="promoted_queued_to_steer", createdBy="agent")

    def test_a_restart_recorded_as_a_turn_start_still_needs_a_sender(self):
        self.check_late_restart_author(inputIntent="turn_start", createdBy="agent")

    def check_late_restart_author(self, **fields):
        self.trace("--live")
        self.restart_review("main")
        self.dev.db.execute(f"""UPDATE {PREFIX}turn_items SET payload_json=json_remove(json_patch(payload_json, ?),
            '$.linkedSender') WHERE node_id='retry'""", (json.dumps(fields),))
        receipt = {"threadId": "review", "messageId": "follow", "runId": "retired", "delivery": "queued"}
        pending = self.yield_helper_command(receipt)
        self.assertEqual(json.loads(self.trace("--live", "--dry-run"))["awaiting_sender"], 1)
        self.assertIn("sender of a restarted attempt", self.trace(success=False))
        self.trace("--live")
        self.assertNotIn("Add 4", self.mac.sink.text())
        self.collect_helper_receipt(*pending, ordinal=2)
        self.send("main", **receipt)
        self.dev.thread("planner", "antigravity", "review")
        self.dev.turn("planner", "antigravity", "planner:turn:1")
        self.dev.launch("review", "planner", "plan")
        self.dev.antigravity_log("planner", [local.request("Plan"), local.response("Independent result")])
        self.assertEqual(json.loads(self.trace("--live", "--dry-run"))["awaiting_sender"], 1)
        self.trace("--live")
        self.assertIn("Independent result", self.mac.sink.text())
        self.assertNotIn("Add 4", self.mac.sink.text())
        self.dev.db.execute(f"""UPDATE {PREFIX}turn_items SET payload_json=json_set(payload_json,'$.linkedSender',json(?))
                             WHERE node_id='retry'""", (json.dumps(self.parent),))
        self.trace("--live")
        calls = [attrs(s) for s in self.mac.sink.spans() if s["name"] == "claude-sonnet-5-5"]
        self.assertEqual([c.get("agent.t3.sender_agent_id") for c in calls], [None, None, "helper", "helper"])
        self.assertIn("No new turns", self.trace("--live"))

    def check_restart_without_sender_thread(self, **author):
        self.restart_review("main")
        correction = dict(messageId="follow", inputIntent="promoted_queued_to_steer", **author)
        self.dev.db.execute(f"UPDATE {PREFIX}turn_items SET payload_json=? WHERE node_id='retry'", (json.dumps(correction),))
        self.assertIn("model calls 5", self.trace("--live"))
        self.assertIn("Add 4", self.mac.sink.text())
        self.assertFalse(any(attrs(s).get("agent.t3.sender_agent_id") for s in self.mac.sink.spans()))
        self.assertIn("No new turns", self.trace())

    def test_a_human_correction_can_restart_a_worker_without_an_agent_sender(self):
        self.check_restart_without_sender_thread(createdBy="user")

    def test_a_scheduled_prompt_can_restart_a_worker_without_a_sender_thread(self):
        self.check_restart_without_sender_thread(createdBy="agent", scheduledTaskId="daily")

    def test_an_external_mcp_client_can_restart_a_worker_without_a_sender_thread(self):
        self.check_restart_without_sender_thread(createdBy="agent", creationSource="mcp")

    def test_late_antigravity_send_names_the_helper_on_the_first_upload(self):
        log, helper, child = self.antigravity_sender()
        self.trace("--live")
        self.resume("counter")
        self.assertIn("No new turns", self.trace("--live"))
        self.assertEqual(json.loads(self.trace("--live", "--dry-run"))["awaiting_sender"], 1)
        receipt = {"threadId": "review", "messageId": "follow", "runId": "review2", "delivery": "started"}
        self.append_helper_send(log, helper, child, receipt)
        self.assertIn("model calls 4", self.trace("--live"))
        self.send("counter", delivery="started")
        self.mac.db.execute(f"""UPDATE {PREFIX}turn_items SET payload_json=json_set(payload_json,
             '$.nativeItemRef',json_object('nativeId','strong-send-id','strength','strong'))
             WHERE thread_id='counter' AND type='dynamic_tool'""")
        self.trace("--live")
        calls = [attrs(s) for s in self.mac.sink.spans() if s["name"] == "claude-sonnet-5-5"]
        self.assertEqual([c.get("agent.t3.sender_agent_id") for c in calls], [None, None, child, child])
        self.check_late_delivery()

    def test_open_weak_codex_turn_keeps_the_verified_session_without_blocking_a_worker(self):
        self.mac.codex_follow_up()
        self.set_run(self.mac, "main2", "running")
        self.mac.db.execute(f"UPDATE {PREFIX}provider_turns SET completed_at=NULL, status='running', "
                            "payload_json=json_set(payload_json,'$.nativeTurnRef.strength','weak') "
                            "WHERE provider_turn_id='main2'")
        self.assertIn("model calls 3", self.trace("--live"))
        self.set_run(self.mac, "main2", "completed")
        self.mac.db.execute(f"UPDATE {PREFIX}provider_turns SET completed_at=?, status='completed' "
                            "WHERE provider_turn_id='main2'", (END,))
        self.assertIn("native binding", self.trace("--live", success=False))
        self.mac.db.execute(f"UPDATE {PREFIX}provider_turns SET payload_json=json_set(payload_json,'$.nativeTurnRef.strength','strong') "
                            "WHERE provider_turn_id='main2'")
        self.assertIn("model calls 1", self.trace("--live"))

    def test_an_open_weak_turn_can_resume_a_helper_while_a_remote_worker_finishes(self):
        self.mac.codex_follow_up()
        log, rows = self.mac.codex_child("helper", "main", "main", "main1", ["t1", "t2"])
        local.write_log(log, rows[:-1])
        self.set_run(self.mac, "main2", "running")
        self.mac.db.execute(f"UPDATE {PREFIX}provider_turns SET completed_at=NULL, status='running', "
                            "payload_json=json_set(payload_json,'$.nativeTurnRef.strength','weak') "
                            "WHERE provider_turn_id='main2'")
        # The rollout can advance before T3 moves the task.
        self.assertIn("model calls 4", self.trace("--live"))
        self.assertIn("helpert1", self.mac.sink.text())
        self.assertNotIn("helpert2", self.mac.sink.text())
        self.assertIn("Review this", self.mac.sink.text())
        self.mac.db.execute(f"UPDATE {PREFIX}subagents SET run_id='main2',completed_at=NULL,status='running' WHERE subagent_id='helper'")
        self.mac.db.execute(f"UPDATE {PREFIX}turn_items SET run_id='main2',provider_turn_id='main2' WHERE node_id='helper'")
        self.assertIn("No new turns", self.trace("--live"))
        self.mac.add("run_attempts", "main", "main2", "retry", 2, '{"nativeThreadId":"main"}', "running")
        self.mac.add("provider_turns", "main", "main", "retry", "retry-turn", 3, "running", iso(START + 5000), None,
                     '{"nativeTurnRef":{"nativeId":"pending","driver":"codex","strength":"weak"}}')
        self.assertIn("No new turns", self.trace("--live"))

    def test_a_native_launch_without_a_turn_does_not_belong_to_a_queued_run(self):
        self.mac.codex_child("helper", "main", "main", "main1", ["t1"])
        self.mac.add("runs", "main", "queued", 2, None, "queued", "{}")
        self.mac.db.execute(f"UPDATE {PREFIX}turn_items SET provider_turn_id=NULL WHERE node_id='launch'")
        self.mac.db.execute(f"""UPDATE {PREFIX}turn_items SET thread_id='helper-thread',run_id=NULL,
            provider_turn_id='helpert1' WHERE type='dynamic_tool'""")
        with self.assertRaisesRegex(store.Pending, "native launch"):
            store.tree(self.mac.db, "p", "main", live=True)

    def test_a_helper_status_query_cannot_claim_a_launch_without_proof(self):
        self.wrapped_helper({"taskId": "launch", "status": "completed"})
        self.mac.db.execute(f"UPDATE {PREFIX}turn_items SET payload_json=json_set(payload_json,'$.nativeItemRef.nativeId','inner') "
                            "WHERE type='dynamic_tool'")
        self.assertIn("native helper", self.trace(success=False))
        self.assertIn("model calls 2", self.trace("--live"))
        self.assertNotIn("Review this", self.mac.sink.text())
        self.mac.db.execute(f"UPDATE {PREFIX}turn_items SET status='cancelled' WHERE type='dynamic_tool'")
        self.assertEqual(json.loads(self.trace("--live", "--dry-run"))["awaiting_sender"], 1)

    def test_a_later_helper_retry_does_not_take_the_original_launch(self):
        log, helper = self.native_helper_launch()
        result = json.dumps({"taskId": "launch", "remoteChild": self.child})
        helper[4]["payload"]["output"] = result
        for i, row in enumerate(helper):
            row["timestamp"] = iso(START + 4500 + i)
        local.write_log(log, helper)
        main = [json.loads(line) for line in self.mac.codex.read_text().splitlines()]
        main[3:4] = [dict(row, timestamp=iso(START + 30 + i), payload=dict(row["payload"], call_id="original"))
                     for i, row in enumerate(helper[3:5])]
        local.write_log(self.mac.codex, main)
        self.mac.db.execute(f"UPDATE {PREFIX}turn_items SET payload_json=json_set(payload_json,'$.nativeItemRef.strength','weak') "
                            "WHERE type='dynamic_tool'")
        self.trace("--live")
        source, = [attrs(s) for s in self.mac.sink.spans() if attrs(s).get("judgment.link.target_span_id")]
        self.assertEqual(source["gen_ai.tool.call.id"], "original")

    def test_an_unverified_native_launch_cannot_name_the_parent_in_place_of_a_helper(self):
        self.native_helper_launch()
        self.mac.db.execute(f"UPDATE {PREFIX}turn_items SET payload_json=json_set(payload_json,'$.nativeItemRef.strength','weak') "
                            "WHERE type='dynamic_tool'")
        self.assertIn("model calls 2", self.trace("--live"))
        self.assertNotIn("Review this", self.mac.sink.text())
        report = json.loads(self.trace("--live", "--dry-run"))
        self.assertEqual(report["awaiting_sender"], 1)
        held, = report["held_turns"]
        self.assertEqual(held["thread"], report["conversations"]["review"]["thread"])
        self.mac.db.execute(f"UPDATE {PREFIX}turn_items SET payload_json=json_set(payload_json,'$.nativeItemRef.strength','strong') "
                            "WHERE type='dynamic_tool'")
        self.assertIn("model calls 2", self.trace("--live"))
        calls = [attrs(s) for s in self.mac.sink.spans() if s["name"] == "claude-sonnet-5-5"]
        self.assertEqual([c["judgment.parent_agent_id"] for c in calls], ["helper", "helper"])

    def test_a_stronger_tool_id_preserves_an_accepted_host_link(self):
        self.mac.db.execute(f"UPDATE {PREFIX}turn_items SET payload_json=json_set(payload_json,'$.nativeItemRef.strength','weak') "
                            "WHERE type='dynamic_tool'")
        self.trace("--live")
        self.assertTrue(any(s["name"] == "T3 delegation" for s in self.mac.sink.spans()))
        self.mac.db.execute(f"UPDATE {PREFIX}turn_items SET payload_json=json_set(payload_json,'$.nativeItemRef.strength','strong') "
                            "WHERE type='dynamic_tool'")
        self.assertIn("No new turns", self.trace("--live"))
        report = json.loads(self.trace("--live", "--dry-run"))
        self.assertEqual(report["links"], 1)
        self.assertEqual(report["spans"], len(self.mac.sink.spans()))

    def test_live_still_checks_an_active_session_opt_out(self):
        self.set_run(self.dev, "review1", "running")
        (self.dev.box.state / "sessions").mkdir(parents=True)
        (self.dev.box.state / "sessions/review").write_text("off")
        self.assertIn("off", self.trace("--live", success=False))
        self.assertFalse(self.mac.sink.requests)

    def test_live_restart_checks_original_launch_sender_before_peer_steering(self):
        self.set_run(self.dev, "review1", "running")
        self.dev.db.execute(f"""UPDATE {PREFIX}runs SET payload_json=json_object('userMessageId','steer')
                                WHERE run_id='review1'""")
        self.dev.db.execute(f"""UPDATE {PREFIX}run_attempts SET payload_json=json_set(payload_json,'$.rootNodeId','start'),
                                status='superseded' WHERE run_id='review1'""")
        self.dev.db.execute(f"UPDATE {PREFIX}turn_items SET node_id='start' WHERE run_id='review1'")
        self.dev.add("run_attempts", "review", "review1", "retry", 2,
                     '{"nativeThreadId":"review","rootNodeId":"retry","reason":"steering_restart"}', "running")
        self.dev.add("provider_turns", "review", "review", "retry", "new-turn", 2, "running", iso(START + 3000),
                     None, '{"nativeTurnRef":{"nativeId":"new","driver":"claudeAgent","strength":"weak"}}')
        self.dev.add("turn_items", "review", "review1", None, "user_message", "retry", "completed",
                     '{"messageId":"steer","senderThreadId":"peer","inputIntent":"turn_start"}')
        self.assertIn("model calls 1", self.trace("--live"))
        self.dev.db.execute(f"""UPDATE {PREFIX}turn_items SET payload_json=json_set(payload_json,
                                '$.linkedSender.threadId','foreign') WHERE node_id='start'""")
        self.assertIn("launch sender", self.trace("--live", "--dry-run", success=False))

    def test_live_restart_sends_only_new_model_payloads_and_keeps_their_history(self):
        self.trace("--live")
        self.assertIn("No new turns", self.trace("--live"))
        self.assertNotIn("Review this", self.reply.read_text())
        self.assertNotIn("judgment.output", self.reply.read_text())
        report = json.loads(self.trace("--live", "--dry-run"))
        self.assertEqual(report["conversations"]["review"]["accepted"], 2)
        self.assertNotIn("Review this", self.reply.read_text())
        self.assertNotIn("Check the number", self.mac.box.state_text())
        self.peer_send()
        self.trace("--live")
        reply = json.loads(self.reply.read_text())["review"]["turns"]
        earlier, latest = [spans for _, spans in reply]
        prior = [s for s in earlier if attrs(s)["judgment.span_kind"] == "llm"]
        self.assertTrue(prior)
        self.assertTrue(all("judgment.input" not in attrs(s) for s in prior))
        self.assertIn("Review this", json.dumps(latest))
        self.assertNotIn("summaryOnly", self.mac.sink.text())
        calls = [s for s in self.mac.sink.spans() if attrs(s)["judgment.span_kind"] == "llm"]
        self.assertEqual(len(calls), 6)
        self.assertTrue(all("judgment.input" in attrs(s) for s in calls))

    def test_live_ssh_reuses_the_prompt_and_restores_it_before_redaction(self):
        text = "Review this 🟢 " + "long prompt " * 1000
        marker = "coordinatorOnly1486"
        self.mac.box.env["WAREHOUSE_API_KEY"] = marker
        path = self.dev.claude
        path.write_text(path.read_text().replace("Review this", text + marker))
        self.trace("--live")
        self.assertIn("inputSuffix", self.reply.read_text())
        self.assertNotIn("inputSuffix", self.mac.sink.text())
        self.assertNotIn(marker, self.mac.sink.text())
        calls = [attrs(s) for s in self.mac.sink.spans() if attrs(s)["judgment.span_kind"] == "llm"
                 and attrs(s)["gen_ai.conversation.id"] == "review"]
        first, second = [json.loads(c["judgment.input"]) for c in calls]
        self.assertEqual(first, second[:len(first)])
        self.assertEqual(first[0]["parts"][0]["content"], text + "[REDACTED:env:WAREHOUSE_API_KEY]")
        self.assertGreater(len(second), len(first))

    def test_live_checkpoint_cannot_replace_a_missing_receipt(self):
        self.trace("--live")
        folder = self.mac.box.state / "t3"
        for path in folder.iterdir():
            if path.is_file() and len(path.name) == 32:
                path.unlink()
        count = len(self.mac.sink.requests)
        self.assertIn("receipt", self.trace("--live", success=False))
        self.assertEqual(len(self.mac.sink.requests), count)

    def test_live_ignores_an_unfinished_turn_when_a_peer_sends_a_follow_up(self):
        self.peer_send()
        self.set_run(self.dev, "review2", "running")
        self.trace("--live")
        self.assertNotIn("Add 4", self.mac.sink.text())
        self.assertNotIn("Add 4", self.reply.read_text())
        self.assertEqual(len(agents(self.mac.sink.spans())), 3)
        self.set_run(self.dev, "review2", "completed")
        self.trace("--live")
        spans = self.mac.sink.spans()
        delivered = [attrs(s) for s in spans if attrs(s)["judgment.span_kind"] == "llm"
                     and attrs(s).get("agent.t3.sender_agent_id")]
        self.assertEqual(len(delivered), 2)
        self.assertTrue(all(a["agent.t3.sender_agent_id"] == "counter" for a in delivered))
        self.assertTrue(all(a["agent.t3.parent_conversation_id"] == "main" for a in delivered))
        self.assertEqual(sum(s["name"] == "T3 send" for s in spans), 1)

    def test_no_implicit_ssh_or_partial_upload(self):
        self.assertIn("--remote", self.mac.trace(success=False))
        self.assertFalse(self.request.exists())
        self.assertFalse(self.mac.sink.requests)

    def test_credentials_stay_local_and_redaction_precedes_transport(self):
        secret = SECRETS["github_token"]["core"]
        path = self.dev.claude
        path.write_text(path.read_text().replace("Review this", secret))
        self.trace()
        request = self.request.read_text()
        self.assertNotIn(self.mac.box.env["JUDGMENT_API_KEY"], request)
        self.assertNotIn(self.mac.box.env["JUDGMENT_API_URL"], request)
        self.assertNotIn(secret, self.reply.read_text())
        self.assertNotIn(str(path), self.reply.read_text())
        self.assertNotIn(secret, self.mac.sink.text())

    def test_missing_remote_does_not_commit_the_parent(self):
        ssh = self.mac.box.dir / "ssh"
        working = ssh.read_text()
        ssh.write_text("#!/bin/sh\nexit 255\n")
        self.assertIn("SSH", self.trace(success=False))
        self.assertFalse(self.mac.sink.requests)
        self.assertFalse(self.mac.box.state.exists())
        ssh.write_text(working)
        self.trace()
        self.assertEqual(len(agents(self.mac.sink.spans())), 2)

    def test_mismatched_environment_stops_before_render(self):
        (self.dev.data / "environment-id").write_text("other")
        self.assertIn("environment", self.trace(success=False))
        self.assertNotIn("Review this", self.reply.read_text())
        self.assertFalse(self.mac.sink.requests)

    def test_bad_remote_record_reports_a_data_error_without_sending_its_contents(self):
        self.dev.db.execute(f"UPDATE {PREFIX}runs SET payload_json='broken-record' WHERE thread_id='review'")
        message = self.trace(success=False)
        self.assertIn("Cannot read T3 data", message)
        self.assertNotIn("SSH", message)
        self.assertNotIn("broken-record", self.reply.read_text())
        self.assertFalse(self.mac.sink.requests)

    def test_different_remote_settings_block_the_whole_trace(self):
        self.dev.box.set_tracing({"enabled": True, "capture": "full"})
        self.assertIn("settings", self.trace(success=False))
        self.assertFalse(self.mac.sink.requests)

    def test_session_opt_out_on_the_remote_machine(self):
        (self.dev.box.state / "sessions").mkdir(parents=True)
        (self.dev.box.state / "sessions/review").write_text("off")
        self.assertIn("off", self.trace(success=False))
        self.assertNotIn("Review this", self.reply.read_text())
        self.assertFalse(self.mac.sink.requests)

    def test_foreign_parent_cannot_read_a_remote_thread(self):
        self.dev.db.execute(f"""UPDATE {PREFIX}threads SET payload_json=json_set(payload_json, '$.delegatedFrom.threadId',
                                'other') WHERE thread_id='review'""")
        self.assertIn("parent", self.trace(success=False))
        self.assertNotIn("Review this", self.reply.read_text())
        self.assertFalse(self.mac.sink.requests)

    def test_remote_run_must_match_the_launch(self):
        self.remote_task("launch", dict(self.child, runId="wrong"))
        self.mac.db.execute(f"""UPDATE {PREFIX}turn_items SET payload_json=json_remove(payload_json,
                                '$.output.remoteChild.runId') WHERE type='dynamic_tool'""")
        self.assertIn("launch run", self.trace(success=False))
        self.assertFalse(self.mac.sink.requests)

    def test_compact_remote_launch_uses_the_verified_task(self):
        self.mac.encode_receipts("main", lambda result: {"taskId": result["taskId"], "status": "completed",
                                                         "childThreadId": None, "remoteChild": None})
        self.assertIn("Preview", self.trace("--dry-run"))
        self.mac.encode_receipts("main", lambda result: {"taskId": result["taskId"]})
        self.trace()
        spans = self.mac.sink.spans()
        _, child = agents(spans)
        launch, = [s for s in spans if s["name"] == "delegate_task"]
        self.assertEqual(attrs(launch)["judgment.link.target_span_id"], child["spanId"])
        self.assertEqual(attrs(child)["judgment.link.source_span_id"], launch["spanId"])

    def test_compact_remote_launch_still_requires_the_original_run(self):
        self.mac.encode_receipts("main", lambda result: {"taskId": result["taskId"]})
        self.remote_task("launch", dict(self.child, runId="wrong"))
        self.assertIn("launch run", self.trace(success=False))
        self.assertFalse(self.mac.sink.requests)

    def test_remote_task_can_omit_the_run_id_when_the_first_run_matches(self):
        self.remote_task("launch", {"threadId": "review", "environmentId": "box"})
        self.mac.db.execute(f"""UPDATE {PREFIX}turn_items SET payload_json=json_remove(payload_json,
                                '$.output.remoteChild.runId') WHERE type='dynamic_tool'""")
        self.trace()
        _, child = agents(self.mac.sink.spans())
        self.assertIn("judgment.link.source_span_id", attrs(child))

    def test_remote_cancellation_before_start_has_no_conversation(self):
        self.mac.db.execute(f"UPDATE {PREFIX}subagents SET status='cancelled'")
        self.dev.db.execute(f"DELETE FROM {PREFIX}provider_turns WHERE thread_id='review'")
        self.dev.db.execute(f"UPDATE {PREFIX}runs SET status='interrupted' WHERE thread_id='review'")
        self.trace()
        spans = self.mac.sink.spans()
        self.assertEqual(len(agents(spans)), 1)
        launch, = [attrs(s) for s in spans if s["name"] == "delegate_task"]
        self.assertEqual(launch["agent.t3.task_status"], "cancelled")
        self.assertNotIn("judgment.link.target_span_id", launch)
        self.use_policy_receipts()
        self.trace("--live")
        latest = {s["spanId"]: s for s in self.mac.sink.spans()}
        self.assertEqual(json.loads(self.trace("--live", "--dry-run"))["spans"], len(latest))
        self.assertEqual(sum(attrs(s).get("agent.t3.task_status") == "cancelled" for s in latest.values()), 1)

    def send(self, sender, **receipt):
        self.mac.add("turn_items", sender, sender + "1", sender + "1", "dynamic_tool", None, "completed", json.dumps({
            "toolName": "t3-code.t3_thread_send", "input": {"environmentId": "box"},
            "startedAt": iso(START + 1000), "completedAt": iso(START + 2000),
            "output": {"threadId": "review", "messageId": "follow", "runId": "review2", **receipt},
        }))

    def follow_up(self):
        self.mac.add("subagents", "main", "main1", "resume", None, None, "app_owned", "completed",
                     "acknowledged", iso(START + 4000), END, "{}")
        self.mac.add("turn_items", "main", "main1", "main1", "subagent", "resume", "completed", "{}")
        self.remote_task("resume", dict(self.child, runId="review2"))
        self.send("main", taskId="resume", delivery="started")

    def peer_send(self):
        self.mac.thread("counter", "antigravity", "main")
        self.mac.launch("main", "counter", "count")
        self.mac.turn("counter", "antigravity", "counter:turn:1")
        self.mac.antigravity_log("counter", [local.request("Count"), local.response("17")])
        self.send("counter", delivery="started")
        self.resume("counter")

    def resume(self, sender):
        self.dev.turn("review", "claudeAgent", "next", ordinal=2)
        self.dev.db.execute(f"""UPDATE {PREFIX}runs SET payload_json=json_object('userMessageId','follow')
                                WHERE run_id='review2'""")
        self.incoming("review", "review2", "follow", dict(self.parent, threadId=sender))
        local.claude_transcript(self.dev.claude, "review", "again", "Add 4", START + 4000, "plus", "add", "ok", "21")
        rows = [json.loads(line) for line in self.dev.claude.read_text().splitlines()]
        rows[4].update(cwd=str(self.dev.box.project), parentUuid="final")
        rows[-1].update(uuid="next", parentUuid=rows[4]["uuid"])
        local.write_log(self.dev.claude, rows)

    def test_cross_machine_peer_preserves_launch_parent_and_history(self):
        self.trace()
        self.peer_send()
        self.trace()
        spans = self.mac.sink.spans()
        self.assertEqual(len({s["traceId"] for s in spans}), 1)
        calls = [attrs(s) for s in spans if attrs(s)["judgment.span_kind"] == "llm"
                 and attrs(s)["gen_ai.conversation.id"] == "review"]
        self.assertEqual(len(calls), 4)
        self.assertTrue(all(c["agent.t3.parent_conversation_id"] == "main" for c in calls))
        self.assertNotIn("agent.t3.sender_agent_id", calls[0])
        self.assertEqual(calls[-1]["agent.t3.sender_agent_id"], "counter")
        self.assertNotIn("agent.t3.task_id", calls[-1])
        self.assertIn("Review this", calls[-1]["judgment.input"])
        follow, = [s for s in spans if s["name"] == "T3 send"]
        self.assertEqual(attrs(follow)["agent.t3.message_id"], calls[-1]["agent.t3.message_id"])

    def test_sender_must_match_both_thread_and_environment(self):
        self.peer_send()
        self.dev.db.execute(f"""UPDATE {PREFIX}turn_items SET payload_json=json_set(payload_json,
                                '$.linkedSender.environmentId', 'other') WHERE run_id='review2'""")
        self.assertIn("recipient", self.trace(success=False))
        self.assertFalse(self.mac.sink.requests)

    def test_one_ssh_request_covers_remote_codex_and_claude(self):
        self.mac.launch("main", "worker", "second")
        target = dict(self.child, threadId="worker", runId="worker1")
        self.remote_task("second", target)
        self.mac.db.execute(f"""UPDATE {PREFIX}turn_items SET payload_json=json_set(payload_json,'$.output',json(?))
                                WHERE json_extract(payload_json,'$.output.taskId')='second'""",
                            (json.dumps({"taskId": "second", "remoteChild": target}),))
        self.dev.thread("worker", "codex")
        self.dev.turn("worker", "codex", "w1")
        self.dev.db.execute(f"UPDATE {PREFIX}threads SET payload_json=? WHERE thread_id='worker'",
                            (json.dumps({"delegatedFrom": self.parent}),))
        self.dev.db.execute(f"UPDATE {PREFIX}runs SET payload_json=? WHERE thread_id='worker'",
                            (json.dumps({"userMessageId": "worker"}),))
        self.incoming("worker", "worker1", "worker", self.parent)
        events = [
            ("session_meta", {"id": "worker", "cwd": str(self.dev.box.project)}),
            ("turn_context", {"turn_id": "w1", "model": "gpt-5"}),
            ("response_item", {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "Count"}]}),
            ("response_item", {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "31"}]}),
            ("token_usage_record", {"usage": {"input_tokens": 6, "output_tokens": 2}}),
            ("event_msg", {"type": "task_complete", "turn_id": "w1"}),
        ]
        local.write_log(self.dev.codex.with_name("rollout-date-worker.jsonl"), [
            {"timestamp": iso(START + index * 10), "type": kind, "payload": data}
            for index, (kind, data) in enumerate(events)
        ])
        self.trace()
        self.assertEqual(set(json.loads(self.request.read_text())["sources"]), {"worker", "review"})
        children = {attrs(s)["judgment.agent_id"]: attrs(s) for s in agents(self.mac.sink.spans())}
        self.assertEqual(set(children), {"main", "review", "worker"})
        self.assertEqual(children["worker"]["agent.t3.environment_id"], children["review"]["agent.t3.environment_id"])
        self.assertEqual(children["worker"]["agent.t3.parent_conversation_id"], "main")

    def delegate_back_to_mac(self):
        self.dev.launch("review", "return", "send")
        target = {"environmentId": "env", "threadId": "return", "runId": "return1"}
        self.dev.db.execute(f"""UPDATE {PREFIX}subagents SET child_thread_id=NULL, payload_json=?
                                WHERE subagent_id='send'""", (json.dumps({"remoteChild": target}),))
        self.dev.db.execute(f"""UPDATE {PREFIX}turn_items SET payload_json=json_set(payload_json,'$.output',json(?))
                                WHERE thread_id='review' AND type='dynamic_tool'""",
                            (json.dumps({"taskId": "send", "remoteChild": target}),))
        self.mac.thread("return", "antigravity")
        self.mac.turn("return", "antigravity", "return:turn:1")
        self.mac.antigravity_log("return", [local.request("Count"), local.response("17")])
        caller = {"environmentId": "box", "threadId": "review"}
        self.mac.db.execute(f"UPDATE {PREFIX}threads SET payload_json=? WHERE thread_id='return'",
                            (json.dumps({"delegatedFrom": caller}),))
        self.mac.db.execute(f"UPDATE {PREFIX}runs SET payload_json=? WHERE thread_id='return'",
                            (json.dumps({"userMessageId": "return"}),))
        self.mac.add("turn_items", "return", "return1", None, "user_message", None, "completed",
                     json.dumps({"messageId": "return", "linkedSender": caller, "inputIntent": "turn_start"}))

    def test_nested_delegation_back_to_the_parent_machine(self):
        self.delegate_back_to_mac()
        self.trace()
        self.assertIn("No new turns", self.trace())
        spans = self.mac.sink.spans()
        parent, child, nested = [attrs(s) for s in agents(spans)]
        self.assertEqual(nested["agent.t3.parent_conversation_id"], child["gen_ai.conversation.id"])
        self.assertEqual(parent["agent.t3.environment_id"], nested["agent.t3.environment_id"])
        self.assertNotEqual(child["agent.t3.environment_id"], nested["agent.t3.environment_id"])

    def test_conflicting_task_receipt_blocks_collection_before_ssh(self):
        self.remote_task("launch", dict(self.child, threadId="foreign"))
        self.assertIn("remote child", self.trace(success=False))
        self.assertFalse(self.request.exists())
        self.assertFalse(self.mac.sink.requests)

    def test_remote_project_cannot_redirect_an_existing_export(self):
        (self.dev.box.home / ".config/judgment/credentials").write_text("JUDGMENT_PROJECT_ID=other\n")
        self.assertIn("another Judgment project", self.trace(success=False))
        self.assertNotIn("Review this", self.reply.read_text())
        self.assertFalse(self.mac.sink.requests)

    def test_stopped_wait_keeps_the_verified_remote_launch(self):
        self.mac.db.execute(f"UPDATE {PREFIX}turn_items SET status='cancelled' WHERE type='dynamic_tool'")
        self.trace()
        spans = self.mac.sink.spans()
        parent, child = agents(spans)
        launch, = [s for s in spans if s["name"] == "T3 delegation"]
        self.assertEqual(launch["parentSpanId"], parent["spanId"])
        self.assertEqual(attrs(launch)["judgment.link.target_span_id"], child["spanId"])

    def test_stopped_send_keeps_the_received_message_without_a_false_link(self):
        self.follow_up()
        self.resume("main")
        self.mac.db.execute(f"""UPDATE {PREFIX}turn_items SET status='interrupted' WHERE type='dynamic_tool'
                                AND json_extract(payload_json, '$.output.messageId')='follow'""")
        self.trace()
        _, _, resumed = [attrs(s) for s in agents(self.mac.sink.spans())]
        self.assertEqual(resumed["agent.t3.sender_agent_id"], "main")
        self.assertIn("agent.t3.message_id", resumed)
        self.assertNotIn("judgment.link.source_span_id", resumed)

    def test_cancelled_peer_queue_has_no_task_or_message(self):
        self.send("main", delivery="queued")
        self.mac.db.execute(f"""UPDATE {PREFIX}turn_items SET provider_turn_id=NULL
                                WHERE json_extract(payload_json,'$.output.messageId')='follow'""")
        self.dev.add("runs", "review", "review2", 2, END, "cancelled", json.dumps({"userMessageId": "follow"}))
        self.trace()
        spans = self.mac.sink.spans()
        self.assertEqual(len(agents(spans)), 2)
        self.assertFalse(any("agent.t3.message_id" in attrs(s) for s in spans))

    def test_multiple_canceled_queue_entries_do_not_claim_a_delivery(self):
        self.send("main", delivery="queued")
        for ordinal in (2, 3):
            run = f"review{ordinal}"
            self.dev.add("runs", "review", run, ordinal, END, "cancelled", '{"userMessageId":"follow"}')
            self.dev.add("turn_items", "review", run, None, "user_message", None, "pending",
                         json.dumps({"messageId": "follow", "linkedSender": self.parent, "inputIntent": "queued_turn"}))
        self.trace()
        self.assertFalse(any("agent.t3.message_id" in attrs(s) for s in self.mac.sink.spans()))

    def test_a_canceled_message_can_move_to_another_run_before_the_sender_binds(self):
        self.send("main", delivery="steered", runId="review1")
        self.mac.db.execute(f"""UPDATE {PREFIX}turn_items SET provider_turn_id=NULL
                                WHERE json_extract(payload_json,'$.output.messageId')='follow'""")
        self.dev.add("runs", "review", "review2", 2, END, "cancelled", '{"userMessageId":"follow"}')
        self.assertIn("model calls 3", self.trace("--live"))
        self.mac.db.execute(f"""UPDATE {PREFIX}turn_items SET provider_turn_id='main1'
                                WHERE json_extract(payload_json,'$.output.messageId')='follow'""")
        self.assertIn("No new turns", self.trace("--live"))
        self.assertFalse(any("agent.t3.message_id" in attrs(s) for s in self.mac.sink.spans()))

    def test_a_canceled_run_cannot_hide_a_different_message(self):
        self.send("main", delivery="queued")
        self.dev.add("runs", "review", "review2", 2, END, "cancelled", '{"userMessageId":"another"}')
        self.assertIn("recipient", self.trace("--live", success=False))
        self.assertFalse(self.mac.sink.requests)

    def test_a_canceled_queue_entry_cannot_hide_the_run_that_received_the_message(self):
        self.send("main", delivery="queued")
        self.resume("main")
        self.dev.add("runs", "review", "retired", 3, END, "cancelled", '{"userMessageId":"follow"}')
        self.dev.db.execute(f"DELETE FROM {PREFIX}turn_items WHERE run_id='review2' AND type='user_message'")
        self.assertIn("recipient", self.trace("--live", success=False))
        self.dev.add("turn_items", "review", "retired", None, "user_message", None, "pending",
                     json.dumps({"messageId": "follow", "linkedSender": self.parent, "inputIntent": "queued_turn"}))
        self.assertIn("recipient", self.trace("--live", success=False))
        self.assertFalse(self.mac.sink.requests)
        self.incoming("review", "review2", "follow", self.parent)
        self.trace("--live")
        calls = [attrs(s) for s in self.mac.sink.spans() if s["name"] == "claude-sonnet-5-5"]
        self.assertEqual([call.get("agent.t3.sender_agent_id") for call in calls], [None, None, "main", "main"])
        self.assertIn("No new turns", self.trace("--live"))

    def test_a_promoted_steer_can_leave_an_item_in_the_canceled_queue(self):
        self.mac.codex_follow_up()
        self.set_run(self.mac, "main2", "running")
        self.send("main", delivery="queued", runId="retired")
        self.dev.add("runs", "review", "retired", 2, END, "cancelled", '{"userMessageId":"follow"}')
        self.dev.add("turn_items", "review", "retired", None, "user_message", None, "pending",
                     json.dumps({"messageId": "follow", "linkedSender": self.parent, "inputIntent": "queued_turn"}))
        self.dev.add("turn_items", "review", "review1", "review1", "user_message", None, "completed", json.dumps({
            "messageId": "follow", "linkedSender": self.parent, "inputIntent": "promoted_queued_to_steer",
            "startedAt": iso(START + 3000),
        }))
        self.assertIn("model calls 3", self.trace("--live"))
        message, = [s for s in self.mac.sink.spans() if s["name"] == "T3 message"]
        self.assertEqual(attrs(message)["agent.t3.sender_agent_id"], "main")
        self.assertIn("No new turns", self.trace("--live"))

    def test_a_promoted_steer_waits_for_its_sender_after_the_queue_is_canceled(self):
        self.send("main", delivery="queued", runId="retired")
        self.dev.add("runs", "review", "retired", 2, END, "cancelled", '{"userMessageId":"follow"}')
        self.dev.add("turn_items", "review", "review1", "review1", "user_message", None, "completed", json.dumps({
            "messageId": "follow", "inputIntent": "promoted_queued_to_steer", "startedAt": iso(START + 3000),
        }))
        self.assertEqual(json.loads(self.trace("--live", "--dry-run"))["awaiting_link"], 1)
        self.assertIn("model calls 3", self.trace("--live"))
        self.assertFalse(any(s["name"] == "T3 message" for s in self.mac.sink.spans()))
        self.dev.db.execute(f"""UPDATE {PREFIX}turn_items SET payload_json=json_set(payload_json,'$.linkedSender',json(?))
                             WHERE json_extract(payload_json,'$.messageId')='follow'""", (json.dumps(self.parent),))
        self.trace("--live")
        message, = [s for s in self.mac.sink.spans() if s["name"] == "T3 message"]
        self.assertEqual(attrs(message)["agent.t3.sender_agent_id"], "main")
        self.assertIn("No new turns", self.trace("--live"))

    def test_a_queued_run_without_an_item_allows_export_before_delivery(self):
        self.send("main", delivery="queued")
        self.set_run(self.dev, "review1", "running")
        self.dev.add("runs", "review", "review2", 2, None, "queued", '{"userMessageId":"follow"}')
        self.dev.add("run_attempts", "review", "review2", "review2", 1, '{"providerThreadId":"review"}', "pending")
        self.assertIn("model calls 1", self.trace("--live"))
        self.set_run(self.dev, "review1", "completed")
        self.assertIn("model calls 2", self.trace("--live"))
        self.assertNotIn("agent.t3.message_id", self.mac.sink.text())
        self.dev.db.execute(f"DELETE FROM {PREFIX}run_attempts WHERE run_id='review2'")
        self.dev.db.execute(f"DELETE FROM {PREFIX}runs WHERE run_id='review2'")
        self.resume("main")
        self.assertIn("model calls 2", self.trace("--live"))
        self.check_late_delivery("queued")

    def test_remote_follow_up_identifies_its_own_task(self):
        self.follow_up()
        self.resume("main")
        self.trace()
        _, original, resumed = [attrs(s) for s in agents(self.mac.sink.spans())]
        self.assertNotEqual(original["agent.t3.task_id"], resumed["agent.t3.task_id"])
        self.assertEqual(resumed["agent.t3.sender_agent_id"], "main")

    def test_remote_attachment_uses_the_task_of_the_verified_start_run(self):
        self.follow_up()
        self.resume("main")
        self.mac.db.execute(f"""UPDATE {PREFIX}turn_items SET payload_json=json_set(payload_json,
                             '$.toolName','t3-code.t3_thread_send_attachments',
                             '$.output',json_object('threadId','review','messageId','follow'))
                             WHERE json_extract(payload_json,'$.output.messageId')='follow'""")
        self.dev.db.execute(f"""UPDATE {PREFIX}runs SET payload_json=json_set(payload_json,
                             '$.delegatedTaskId','resume') WHERE run_id='review2'""")
        self.trace("--live")
        spans = self.mac.sink.spans()
        send, = [attrs(s) for s in spans if s["name"] == "T3 send"]
        target = next(s for s in agents(spans) if s["spanId"] == send["judgment.link.target_span_id"])
        self.assertEqual(send["agent.t3.task_id"], attrs(target)["agent.t3.task_id"])
        self.assertEqual(send["agent.t3.completion_delivery"], "acknowledged")

    def remote_peer_task(self, target):
        self.dev.add("subagents", "review", "review1", "peer", None, None, "app_owned", "completed",
                     "acknowledged", iso(START), END, json.dumps({"remoteChild": target}))
        self.dev.add("turn_items", "review", "review1", "review1", "subagent", "peer", "completed", "{}")

    def test_unfinished_remote_peer_send_is_not_a_new_launch(self):
        self.mac.thread("counter", "antigravity", "main")
        self.mac.launch("main", "counter", "count")
        self.mac.turn("counter", "antigravity", "counter:turn:1")
        self.mac.antigravity_log("counter", [local.request("Count"), local.response("17")])
        self.remote_peer_task({"environmentId": "env", "threadId": "counter", "runId": "counter2"})
        self.dev.add("turn_items", "review", "review1", "review1", "dynamic_tool", None, "running", json.dumps({
            "toolName": "t3-code.t3_thread_send", "input": {"environmentId": "env", "threadId": "counter"},
        }))
        self.dev.db.execute(f"UPDATE {PREFIX}subagents SET status='running',completed_at=NULL WHERE subagent_id='peer'")
        self.set_run(self.dev, "review1", "running")
        self.assertIn("model calls 2", self.trace("--live"))
        self.set_run(self.dev, "review1", "completed")
        self.dev.db.execute(f"UPDATE {PREFIX}subagents SET status='interrupted',completed_at=? WHERE subagent_id='peer'", (END,))
        self.dev.db.execute(f"UPDATE {PREFIX}turn_items SET status='interrupted' WHERE type='dynamic_tool'")
        self.assertIn("model calls 2", self.trace())
        self.assertFalse(any(s["name"] == "T3 send" for s in self.mac.sink.spans()))

    def test_remote_attachment_steer_does_not_claim_the_launch_task(self):
        self.mac.add("turn_items", "main", "main1", "main1", "dynamic_tool", None, "completed", json.dumps({
            "toolName": "t3-code.t3_thread_send_attachments", "input": {"environmentId": "box"},
            "startedAt": iso(START), "completedAt": END, "output": {"threadId": "review", "messageId": "steer"},
        }))
        self.dev.add("turn_items", "review", "review1", "review1", "user_message", None, "completed", json.dumps({
            "messageId": "steer", "linkedSender": self.parent, "inputIntent": "steer", "startedAt": iso(START + 3000),
        }))
        self.dev.db.execute(f"UPDATE {PREFIX}runs SET payload_json=json_set(payload_json,'$.delegatedTaskId','launch') "
                            "WHERE run_id='review1'")
        self.trace("--live")
        send, message = [attrs(s) for s in self.mac.sink.spans() if s["name"] in ("T3 send", "T3 message")]
        self.assertNotIn("agent.t3.task_id", send)
        self.assertNotIn("agent.t3.task_id", message)

    def remote_peer_attachment(self, target):
        self.mac.thread("counter", "antigravity", "main")
        self.mac.launch("main", "counter", "count")
        self.mac.turn("counter", "antigravity", "counter:turn:1")
        self.mac.turn("counter", "antigravity", "counter:turn:2", ordinal=2)
        self.mac.antigravity_log("counter", [local.request("Count"), local.response("17"),
                                           local.request("Here"), local.response("21")])
        self.mac.db.execute(f"""UPDATE {PREFIX}runs SET payload_json=json_object('userMessageId','follow')
                                WHERE run_id='counter2'""")
        self.mac.add("turn_items", "counter", "counter2", None, "user_message", None, "completed", json.dumps({
            "messageId": "follow", "linkedSender": {"environmentId": "box", "threadId": "review"},
            "inputIntent": "queued_turn", "text": "Here",
        }))
        self.remote_peer_task(target)
        self.dev.add("turn_items", "review", "review1", "review1", "dynamic_tool", None, "completed", json.dumps({
            "toolName": "t3-code.t3_thread_send_attachments", "input": {"environmentId": "env"},
            "startedAt": iso(START), "completedAt": END, "output": {"threadId": "counter", "messageId": "follow"},
        }))

    def test_remote_peer_attachment_without_a_run_id_matches_the_recipient_task(self):
        self.remote_peer_attachment({"environmentId": "env", "threadId": "counter"})
        self.assertIn("attachment task", self.trace(success=False))
        self.assertFalse(self.mac.sink.requests)
        self.assertIn("model calls 4", self.trace("--live"))
        self.assertEqual(json.loads(self.trace("--live", "--dry-run"))["awaiting_sender"], 1)
        self.assertNotIn("Here", self.mac.sink.text())
        self.mac.db.execute(f"""UPDATE {PREFIX}runs SET payload_json=json_set(payload_json,'$.delegatedTaskId','peer')
                                WHERE run_id='counter2'""")
        self.assertIn("model calls 1", self.trace("--live"))
        send, = [attrs(s) for s in self.mac.sink.spans() if s["name"] == "T3 send"]
        self.assertEqual(send["agent.t3.completion_delivery"], "acknowledged")
        call, = [attrs(s) for s in self.mac.sink.spans() if attrs(s)["judgment.span_kind"] == "llm"
                 and "Here" in attrs(s)["judgment.input"]]
        self.assertEqual(send["agent.t3.task_id"], call["agent.t3.task_id"])

    def test_remote_attachment_can_arrive_before_the_task_record(self):
        target = {"environmentId": "env", "threadId": "counter"}
        self.remote_peer_attachment(target)
        self.dev.db.execute(f"DELETE FROM {PREFIX}subagents WHERE subagent_id='peer'")
        self.dev.db.execute(f"DELETE FROM {PREFIX}turn_items WHERE node_id='peer'")
        self.assertIn("model calls 4", self.trace("--live"))
        self.remote_peer_task(target)
        self.mac.db.execute(f"""UPDATE {PREFIX}runs SET payload_json=json_set(payload_json,'$.delegatedTaskId','peer')
                                WHERE run_id='counter2'""")
        self.assertIn("model calls 1", self.trace("--live"))
        self.assertIn("No new turns", self.trace("--live"))

    def test_late_attachment_acknowledgment_updates_a_settled_send(self):
        target = {"environmentId": "env", "threadId": "counter"}
        self.remote_peer_attachment(target)
        self.dev.db.execute(f"DELETE FROM {PREFIX}subagents WHERE subagent_id='peer'")
        self.dev.db.execute(f"DELETE FROM {PREFIX}turn_items WHERE node_id='peer'")
        self.mac.db.execute(f"""UPDATE {PREFIX}runs SET payload_json=json_set(payload_json,'$.delegatedTaskId','peer')
                                WHERE run_id='counter2'""")
        self.assertIn("model calls 5", self.trace("--live"))
        self.remote_peer_task(target)
        self.assertIn("model calls 0", self.trace("--live"))
        send = [attrs(s) for s in self.mac.sink.spans() if s["name"] == "T3 send"][-1]
        self.assertEqual(send["agent.t3.task_status"], "completed")
        self.assertEqual(send["agent.t3.completion_delivery"], "acknowledged")
        self.assertIn("No new turns", self.trace("--live"))

    def test_remote_peer_attachment_is_a_follow_up_on_the_verified_queued_run(self):
        self.remote_peer_attachment({"environmentId": "env", "threadId": "counter", "runId": "counter2"})
        self.trace("--live")
        spans = self.mac.sink.spans()
        send, = [attrs(s) for s in spans if s["name"] == "T3 send"]
        recipient = next(attrs(s) for s in agents(spans) if s["spanId"] == send["judgment.link.target_span_id"])
        self.assertEqual(send["agent.t3.task_id"], recipient["agent.t3.task_id"])
        self.assertEqual(send["agent.t3.task_status"], "completed")
        self.assertEqual(send["agent.t3.delivery"], "queued")
        self.assertEqual(recipient["agent.t3.sender_agent_id"], "review")
        self.assertEqual(recipient["judgment.parent_agent_id"], "main")
        self.mac.db.execute(f"""UPDATE {PREFIX}runs SET payload_json=json_set(payload_json,'$.delegatedTaskId','peer')
                                WHERE run_id='counter2'""")
        self.assertIn("No new turns", self.trace("--live"))

    def test_secret_values_cannot_change_the_telemetry_protocol(self):
        self.mac.box.env.update(DB_PASSWORD="judgment", CHAT_API_KEY="assistant", TOOL_API_KEY="tool_call",
                                INPUT_API_KEY="arguments", OUTPUT_API_KEY="response")
        path = self.dev.claude
        path.write_text(path.read_text().replace("Review this", "Review judgment by the assistant"))
        self.assertIn("model calls 3 · conversations in trace 2", self.trace())
        seen = []
        for span in self.mac.sink.spans():
            data = attrs(span)
            if data["judgment.span_kind"] == "llm":
                messages = json.loads(data["judgment.input"]) + json.loads(data["judgment.output"])
                self.assertTrue(all(m["role"] in ("user", "assistant", "tool") for m in messages))
                for message in messages:
                    for part in message["parts"]:
                        seen.append(part["type"])
                        if part["type"] == "tool_call":
                            self.assertIn("arguments", part)
                        if part["type"] == "tool_call_response":
                            self.assertIn("response", part)
        self.assertIn("tool_call", seen)
        self.assertIn("tool_call_response", seen)
        self.assertNotIn("Review judgment", self.mac.sink.text())
        self.assertIn("[REDACTED:env:CHAT_API_KEY]", self.mac.sink.text())
        self.assertIn("No new turns", self.trace())

    def test_nested_tool_text_does_not_block_an_unrelated_secret(self):
        value = "opaque-parent-test-value"
        self.mac.box.env["WAREHOUSE_API_KEY"] = value
        path = self.dev.claude
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        rows[0]["message"]["content"] = value
        nested = 'a quoted "item"'
        for _ in range(4):
            nested = json.dumps({"nested": nested})
        rows[-1]["message"]["content"][0]["text"] = nested
        local.write_log(path, rows)
        self.trace()
        self.assertNotIn(value, self.mac.sink.text())
        self.assertEqual(attrs(agents(self.mac.sink.spans())[-1])["judgment.output"], nested)

    def test_tool_definition_keeps_its_type_and_field_names(self):
        self.mac.box.env.update(DB_PASSWORD="function", NOTES_API_KEY="description")
        rows = [json.loads(line) for line in self.mac.codex.read_text().splitlines()]
        tool = {"type": "function", "name": "delegate_task", "description": "A function"}
        rows.insert(2, dict(rows[2], payload={"type": "additional_tools", "tools": [tool]}))
        local.write_log(self.mac.codex, rows)
        self.trace()
        definition, = [json.loads(attrs(s)["gen_ai.tool.definitions"])[0] for s in self.mac.sink.spans()
                       if "gen_ai.tool.definitions" in attrs(s)]
        self.assertEqual(definition["type"], "function")
        self.assertEqual(definition["description"], "A [REDACTED:env:DB_PASSWORD]")

    def test_cancel_before_the_opening_message_keeps_a_later_follow_up(self):
        self.mac.db.execute(f"UPDATE {PREFIX}subagents SET status='cancelled'")
        self.dev.db.execute(f"DELETE FROM {PREFIX}provider_turns WHERE thread_id='review'")
        self.dev.db.execute(f"DELETE FROM {PREFIX}turn_items WHERE thread_id='review'")
        self.dev.db.execute(f"UPDATE {PREFIX}runs SET status='interrupted' WHERE thread_id='review'")
        self.follow_up()
        self.dev.turn("review", "claudeAgent", "final", ordinal=2)
        self.dev.db.execute(f"""UPDATE {PREFIX}runs SET payload_json=json_object('userMessageId','follow')
                                WHERE run_id='review2'""")
        self.incoming("review", "review2", "follow", self.parent)
        self.trace()
        spans = self.mac.sink.spans()
        launch, = [attrs(s) for s in spans if s["name"] == "delegate_task"]
        self.assertNotIn("judgment.link.target_span_id", launch)
        _, child = agents(spans)
        self.assertEqual(attrs(child)["agent.t3.parent_conversation_id"], "main")
        self.assertEqual(attrs(child)["agent.t3.sender_agent_id"], "main")

    def test_live_remote_launch_requires_an_opening_sender(self):
        self.dev.db.execute(f"DELETE FROM {PREFIX}turn_items WHERE thread_id='review'")
        self.assertIn("launch sender", self.trace(success=False))
        self.assertFalse(self.mac.sink.requests)

    def test_coordinator_environment_secrets_are_redacted_in_remote_history(self):
        secret = 'opaque-"valüe"-with' + chr(92) + 'slashes'
        self.mac.box.env["WAREHOUSE_API_KEY"] = secret
        path = self.dev.claude
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        rows[0]["message"]["content"] = "Use " + secret
        inner = json.dumps({"value": secret}, ensure_ascii=False)
        rows[-1]["message"]["content"][0]["text"] = json.dumps({"value": secret, "nested": inner})
        local.write_log(path, rows)
        self.trace()
        self.assertNotIn("WAREHOUSE_API_KEY", self.request.read_text())
        self.assertNotIn("opaque-", self.request.read_text())
        self.assertNotIn("opaque-", self.mac.sink.text())
        self.assertIn("[REDACTED:env:WAREHOUSE_API_KEY]", self.mac.sink.text())
        _, child = agents(self.mac.sink.spans())
        self.assertTrue(attrs(child)["judgment.redacted"])
        for span in self.mac.sink.spans():
            if attrs(span)["judgment.span_kind"] == "llm":
                json.loads(attrs(span)["judgment.input"])
                json.loads(attrs(span)["judgment.output"])

    def test_overlapping_secret_drops_only_the_affected_text(self):
        self.mac.box.env["DEV_SECRET_KEY"] = "00000000"
        path = self.dev.claude
        path.write_text(path.read_text().replace("Review this", "Check " + "0" * 40))
        self.assertIn("model calls 3 · conversations in trace 2", self.trace())
        _, child = agents(self.mac.sink.spans())
        self.assertTrue(attrs(child)["judgment.redaction_error"])
        self.assertNotIn("0" * 40, self.mac.sink.text())
        self.assertEqual(attrs(child)["judgment.output"], "17")

    def test_remote_attachment_type_cannot_echo_a_parent_secret(self):
        marker = "sampleMediaMarker1847"
        self.mac.box.env["WAREHOUSE_API_KEY"] = marker
        rows = [json.loads(line) for line in self.dev.claude.read_text().splitlines()]
        rows[0]["message"]["content"] = [
            {"type": "text", "text": "Review this"},
            {"type": "image", "source": {"type": "base64", "media_type": "image/x-" + marker, "data": "QUJDRA=="}},
        ]
        local.write_log(self.dev.claude, rows)
        self.set_run(self.mac, "main1", "running")
        self.trace("--live")
        self.set_run(self.mac, "main1", "completed")
        self.trace("--live")
        first, updated = [attrs(s) for s in agents(self.mac.sink.spans()) if attrs(s)["judgment.agent_id"] == "review"]
        self.assertTrue(first["judgment.redacted"])
        self.assertEqual(updated["judgment.redaction_count"], first["judgment.redaction_count"])
        self.assertEqual(updated["judgment.redactions"], first["judgment.redactions"])
        self.assertNotIn("WAREHOUSE_API_KEY", self.request.read_text())
        self.assertNotIn(marker, self.request.read_text())
        self.assertNotIn(marker, self.mac.sink.text())
        inputs = [json.loads(attrs(s)["judgment.input"]) for s in self.mac.sink.spans()
                  if attrs(s)["judgment.span_kind"] == "llm"]
        images = [p for messages in inputs for m in messages for p in m["parts"] if p["type"] == "blob"]
        self.assertTrue(images)
        self.assertEqual(images[0]["mime_type"], "image/x-[REDACTED:env:WAREHOUSE_API_KEY]")
        self.assertEqual(images[0]["content"], "QUJDRA==")

    def test_remote_numeric_argument_cannot_echo_a_parent_secret(self):
        self.mac.box.env["WAREHOUSE_API_KEY"] = "987654321"
        path = self.dev.claude
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        rows[1]["message"]["content"][1]["input"].update(code=987654321, count=12)
        local.write_log(path, rows)
        self.trace()
        self.assertNotIn("987654321", self.mac.sink.text())
        tool, = [s for s in self.mac.sink.spans() if s["name"] == "Bash"]
        value = json.loads(attrs(tool)["judgment.input"])
        self.assertEqual(value["code"], "[REDACTED:env:WAREHOUSE_API_KEY]")
        self.assertEqual(value["count"], 12)

    def test_deep_tool_result_keeps_the_swarm_and_hides_the_secret(self):
        secret = "deep-fixture-secret"
        self.mac.box.env["DEV_SECRET_KEY"] = secret
        path = self.dev.claude
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        rows[2]["message"]["content"][0]["content"] = "[" * 1500 + json.dumps(secret) + "]" * 1500
        local.write_log(path, rows)
        self.assertIn("model calls 3 · conversations in trace 2", self.trace())
        self.assertNotIn(secret, self.mac.sink.text())
        self.assertEqual(attrs(agents(self.mac.sink.spans())[-1])["judgment.output"], "17")

    def test_busy_grandchild_delays_remote_reads_but_no_other_swarm(self):
        self.delegate_back_to_mac()
        self.mac.db.execute(f"UPDATE {PREFIX}runs SET completed_at=NULL WHERE thread_id='return'")
        self.mac.db.commit()
        self.dev.db.commit()
        args = ["judgment-trace t3", "--follow", "--remote", self.remote]
        seen = []
        collect = cli.collect

        def collect_root(db, home, cwd, project, root, *args):
            seen.append(root)
            if root == "main":
                return collect(db, home, cwd, project, root, *args)

        with ExitStack() as stack:
            stack.enter_context(mock.patch.dict(os.environ, self.mac.box.env, clear=True))
            stack.enter_context(mock.patch.object(Path, "cwd", return_value=self.mac.box.project))
            stack.enter_context(mock.patch("sys.argv", args))
            stack.enter_context(mock.patch.object(store, "roots", return_value=["main", "other"]))
            stack.enter_context(mock.patch.object(cli, "collect", side_effect=collect_root))
            requests = stack.enter_context(mock.patch.object(remote, "request", wraps=remote.request))
            clock = stack.enter_context(mock.patch.object(cli, "time"))
            clock.monotonic.side_effect = lambda: clock.sleep.call_count * (remote.RECHECK_SECONDS // 2)
            clock.sleep.side_effect = [None, None, KeyboardInterrupt]
            with self.assertRaises(KeyboardInterrupt):
                cli.main()
        self.assertEqual(seen, ["main", "other", "other", "main", "other"])
        self.assertEqual(requests.call_count, 2)
        self.assertFalse(self.mac.sink.requests)


class HostSelectionTest(unittest.TestCase):
    def test_live_snapshot_change_retries_without_a_host_delay(self):
        host = remote.Host("dev", "/work")
        response = subprocess.CompletedProcess("ssh", 0, stdout=b'{"error":"changed","changed":true}')
        with mock.patch.object(subprocess, "run", return_value=response):
            with self.assertRaises(store.SnapshotChanged):
                remote.request(host, {"live": True})
        self.assertEqual(host.retry_at, 0)

    def test_failed_exporter_does_not_block_another_swarm_on_the_same_host(self):
        for failure in (subprocess.TimeoutExpired("ssh", 90), subprocess.CalledProcessError(1, "ssh"),
                        subprocess.CompletedProcess("ssh", 0, stdout=b"invalid")):
            with self.subTest(failure=failure):
                host = remote.Host("dev", "/work")
                success = subprocess.CompletedProcess("ssh", 0, stdout=b"{}")
                with mock.patch.object(subprocess, "run", side_effect=[failure, success]):
                    with self.assertRaises(store.Unavailable):
                        remote.request(host, {"session": "first"})
                    self.assertEqual(remote.request(host, {"session": "second"}), {})

    def test_only_explicit_host_aliases_and_absolute_paths(self):
        for values in (["box=-proxy:/work"], ["box=user shell:/work"], ["box=dev:relative"],
                       ["box=dev:/work", "box=other:/project"]):
            with self.subTest(values=values), self.assertRaises(store.Unavailable):
                remote.hosts(values)

    def test_unavailable_machine_retries_after_a_delay(self):
        host = remote.Host("dev", "/work")
        request = {"session": "first"}
        with mock.patch.object(remote.subprocess, "run", side_effect=OSError) as run:
            with mock.patch.object(remote.time, "monotonic", return_value=10):
                with self.assertRaisesRegex(store.Unavailable, "SSH"):
                    remote.request(host, request)
                with self.assertRaisesRegex(store.Unavailable, "retry SSH"):
                    remote.request(host, request)
                self.assertEqual(run.call_count, 1)
            with mock.patch.object(remote.time, "monotonic", return_value=10 + remote.RECHECK_SECONDS):
                with self.assertRaisesRegex(store.Unavailable, "SSH"):
                    remote.request(host, request)
                self.assertEqual(run.call_count, 2)
