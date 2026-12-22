"""Native Antigravity hooks, session routing, and transcript replay."""

import json
import subprocess
import unittest

from fake_sink import Sink, attrs, roots
from support import REPO, SECRETS, Sandbox

PLUGIN = REPO / "antigravity"
HOOKS = json.loads((PLUGIN / "hooks.json").read_text())["judgment-tracing"]


def planner(step, text="", **fields):
    return {"step_index": step, "source": "MODEL", "type": "PLANNER_RESPONSE", "status": "DONE", "content": text,
            "model": "gemini-4-carbon-medium", "input_tokens": 12, "cache_read_tokens": 100, "output_tokens": 5, **fields}


def message(step, sender, text):
    return {"step_index": step, "source": "SYSTEM", "type": "SYSTEM_MESSAGE",
            "content": f"<SYSTEM_MESSAGE>\n[Message] timestamp=2026-12-01T00:00:00Z sender={sender} priority=MESSAGE_PRIORITY_HIGH content={text}\n</SYSTEM_MESSAGE>"}


class Antigravity(unittest.TestCase):
    def setUp(self):
        self.sink = Sink()
        self.sink.__enter__()
        self.addCleanup(self.sink.__exit__)
        self.sb = Sandbox(sink_url=self.sink.url)
        self.addCleanup(self.sb.cleanup)
        self.sb.env["JUDGMENT_CUSTOMER_USER_ID"] = "tester"

    def transcript(self, agent):
        return self.sb.home / "brain" / agent / ".system_generated/logs/transcript.jsonl"

    def write(self, *rows, agent="parent"):
        path = self.transcript(agent)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))

    def hook(self, name, agent="parent", **fields):
        handler = HOOKS[name][0]
        if "hooks" in handler:
            handler = handler["hooks"][0]
        event = {"rootConversationId": "parent", "conversationId": agent, "hookEventName": name,
                 "cwd": str(self.sb.project), "transcriptPath": str(self.transcript(agent)),
                 "modelName": "gemini-4-carbon-medium", **fields}
        result = subprocess.run(["sh", "-c", handler["command"]], cwd=PLUGIN, env=self.sb.env,
                                input=json.dumps(event), text=True, capture_output=True, timeout=10)
        self.assertEqual((result.returncode, result.stdout, result.stderr), (0, "{}\n", ""))

    def request(self, step, number=0, agent="parent", prompt="go"):
        for name in ("PreInvocation", "PostInvocation"):
            self.hook(name, agent, lastUserInput=prompt, initialNumSteps=step, invocationNum=number)

    def flush(self):
        result = self.sb.flush()
        self.assertEqual(result.returncode, 0, result.stderr)
        return self.sink.spans()

    def test_tools_and_resumed_calls_have_one_history(self):
        self.write(planner(1, thinking="check", tool_calls=[{"name": "read_file", "args": {"Path": "note"}}]),
                   planner(3, "Maple"), {"step_index": 4, "type": "USER_INPUT", "content": "next"},
                   {"step_index": 5, "type": "SYSTEM_MESSAGE", "content": "private host state"}, planner(6, "17"))
        self.hook("PreInvocation", initialNumSteps=1, invocationNum=0, lastUserInput="go")
        tool = {"name": "read_file", "id": "call_1", "args": {"Path": "note"}}
        self.hook("PreToolUse", toolCall=tool, stepIdx=2)
        self.hook("PostToolUse", toolCall=tool, stepIdx=2, result="station")
        self.hook("PostInvocation", initialNumSteps=1, invocationNum=0)
        self.request(3, number=1)
        self.hook("Stop", terminationReason="NO_TOOL_CALL")
        self.request(5, prompt="next")
        self.hook("Stop", terminationReason="NO_TOOL_CALL")
        spans = self.flush()
        self.assertEqual(len(roots(spans)), 2)
        self.assertEqual({attrs(s)["judgment.customer_user_id"] for s in spans}, {"tester"})
        first, second, third = [attrs(s) for s in spans if attrs(s)["judgment.span_kind"] == "llm"]
        self.assertEqual(first["judgment.llm.model"], "gemini/gemini-4-carbon")
        self.assertEqual(first["gen_ai.request.model"], "gemini-4-carbon-medium")
        self.assertEqual(int(first["judgment.usage.non_cached_input_tokens"]), 12)
        self.assertEqual(int(first["judgment.usage.cache_read_input_tokens"]), 100)
        self.assertEqual(json.loads(first["judgment.output"])[0]["parts"][-1]["id"], "call_1")
        self.assertEqual(json.loads(second["judgment.input"])[-1]["parts"][0]["response"], "station")
        self.assertEqual([m["role"] for m in json.loads(third["judgment.input"])], ["user", "assistant", "tool", "assistant", "user"])
        self.assertNotIn("private host state", self.sink.text())

    def test_child_message_reaches_the_parent_even_without_a_child_stop(self):
        self.write(planner(1, "waiting"), message(2, "child", "17"), planner(3, "22"))
        self.write(message(0, "parent", "read a number"), planner(1, tool_calls=[{"name": "send_message"}]), agent="child")
        self.request(1)
        self.hook("PreInvocation", "child", initialNumSteps=0, invocationNum=0)
        tool = {"name": "send_message", "id": "call_child", "args": {"Recipient": "parent", "Message": "17"}}
        self.hook("PostToolUse", "child", toolCall=tool, result="Message sent.", stepIdx=2)
        self.hook("PostInvocation", "child", initialNumSteps=0, invocationNum=0)
        self.request(2, number=1)
        self.hook("Stop", fullyIdle=False, terminationReason="NO_TOOL_CALL")
        spans = self.flush()
        [root] = roots(spans)
        [child] = [s for s in spans if s.get("parentSpanId") and attrs(s)["judgment.span_kind"] == "agent"]
        self.assertEqual(child["parentSpanId"], root["spanId"])
        self.assertIn("read a number", attrs(child)["judgment.input"])
        self.assertEqual(attrs(child)["judgment.output"], "17")
        self.assertEqual({attrs(s)["judgment.session_id"] for s in spans}, {"parent"})
        calls = [attrs(s) for s in spans if attrs(s)["judgment.span_kind"] == "llm"]
        self.assertEqual(len(calls), 3)
        self.assertEqual(len({c["gen_ai.conversation.id"] for c in calls}), 2)
        self.assertIn("sender=child", calls[-1]["judgment.input"])
        self.assertNotIn("read a number", calls[-1]["judgment.input"])

    def test_redaction_hides_the_configured_call_and_preserves_safe_text(self):
        self.sb.set_tracing({"enabled": True, "redactPaths": ["private.txt"], "redactCommands": ["kubectl get secret"]})
        token = SECRETS["github_token"]["core"]
        self.write(planner(1, tool_calls=[{"name": "read_file", "args": {"Path": "private.txt"}}]), planner(4, "safe " + token))
        self.hook("PreInvocation", initialNumSteps=1, invocationNum=0, lastUserInput="go")
        for step, (name, args) in enumerate([("read_file", {"Path": "private.txt"}), ("run_command", {"CommandLine": "kubectl get secret key"})], 2):
            self.hook("PostToolUse", stepIdx=step, toolCall={"id": f"call_{step}", "name": name, "args": args}, result="private value")
        self.hook("PostInvocation", initialNumSteps=1, invocationNum=0)
        self.request(4, number=1)
        self.hook("Stop")
        self.assertNotIn("private value", self.sb.state_text())
        self.flush()
        for secret in ("private value", "private.txt", "kubectl get secret", token):
            self.assertNotIn(secret, self.sink.text() + self.sb.state_text())
        for text in ("safe", "[REDACTED:custom_path]", "[REDACTED:custom_command]"):
            self.assertIn(text, self.sink.text())

    def test_child_wake_updates_the_launch_trace_without_repeating_the_user(self):
        self.write(planner(1, "waiting"), message(2, "child", "17"), planner(3, "22"))
        self.write(message(0, "parent", "read"), planner(1, "17"), agent="child")
        self.request(1)
        self.request(0, agent="child")
        self.hook("Stop", fullyIdle=False, terminationReason="NO_TOOL_CALL")
        [before] = roots(self.flush())
        self.hook("Stop", "child", fullyIdle=True)
        self.request(2)
        self.hook("Stop", fullyIdle=True, terminationReason="NO_TOOL_CALL")
        after = roots(self.flush())[-1]
        self.assertEqual(before["traceId"], after["traceId"])
        self.assertEqual(attrs(after)["judgment.output"], "22")
        self.assertGreater(int(attrs(after)["judgment.update_id"]), 0)
        last = [attrs(s) for s in self.sink.spans() if attrs(s)["judgment.span_kind"] == "llm"][-1]
        prompts = [msg["parts"][0]["content"] for msg in json.loads(last["judgment.input"]) if msg["role"] == "user"]
        self.assertEqual(prompts[0], "go")
        self.assertEqual(len(prompts), 2)
        self.assertIn("sender=child", prompts[1])

    def test_an_idle_notice_and_a_later_reply_resume_the_same_background_turn(self):
        sender = "317cc8b5-032b-4ee5-b082-a2b8b3117d3b"
        notice = f"Subagent {sender} has gone idle. This was the subagent's most recent response: Done."
        self.write(planner(1, "waiting"), message(2, "system", notice), planner(3, "still waiting"),
                   message(4, "receiver", "22"), planner(5, "22"))
        self.request(1)
        self.hook("PreInvocation", sender, initialNumSteps=0, invocationNum=0)
        self.hook("PreInvocation", "receiver", initialNumSteps=0, invocationNum=0)
        self.hook("Stop", fullyIdle=False)
        self.hook("Stop", sender)
        self.request(2)
        self.hook("Stop", fullyIdle=False)
        self.request(4)
        self.hook("Stop", fullyIdle=True)
        spans = self.flush()
        [root] = roots(spans)
        self.assertEqual(attrs(root)["judgment.output"], "22")
        last = [attrs(s) for s in spans if attrs(s)["judgment.span_kind"] == "llm"][-1]
        self.assertEqual(last["judgment.input"].count("has gone idle"), 1)
        self.assertIn("sender=receiver", last["judgment.input"])

    def test_a_model_output_error_marks_the_attempt_and_keeps_its_usage(self):
        self.write(planner(1), {"step_index": 2, "type": "ERROR_MESSAGE", "source": "SYSTEM",
                               "error": "model output error: empty response"}, planner(3, "retry succeeded"))
        self.request(1)
        self.request(3, number=1)
        self.hook("Stop")
        spans = self.flush()
        failed, retry = [s for s in spans if attrs(s)["judgment.span_kind"] == "llm"]
        self.assertEqual(failed["status"]["code"], 2)
        self.assertEqual(int(attrs(failed)["judgment.usage.output_tokens"]), 5)
        self.assertNotIn("status", retry)
        self.assertEqual(attrs(failed)["judgment.input"], attrs(retry)["judgment.input"])
        self.assertEqual(attrs(roots(spans)[0])["judgment.output"], "retry succeeded")

    def test_new_user_prompt_after_a_background_stop_starts_a_trace(self):
        self.write(planner(1, "first"), {"step_index": 2, "type": "USER_INPUT", "content": "go"}, planner(3, "second"))
        self.request(1)
        self.hook("Stop", fullyIdle=False)
        self.request(3)
        self.hook("Stop", fullyIdle=True)
        self.assertEqual(len({s["traceId"] for s in roots(self.flush())}), 2)

    def test_a_revived_child_keeps_its_history_in_the_new_trace(self):
        child = "33dfae80-3cdf-4216-b803-f17528427292"
        self.write(planner(1, "first"), planner(3), message(5, child, "20"), planner(6, "22"))
        self.write(message(0, "parent", "first task"), planner(1, "17"),
                   message(2, "parent", "add three"), planner(3, "20"), agent=child)
        self.request(1, prompt="first question")
        self.request(0, agent=child)
        self.hook("Stop", child, fullyIdle=True)
        self.hook("Stop", fullyIdle=True)
        [before] = roots(self.flush())
        self.hook("PreInvocation", initialNumSteps=3, invocationNum=0, lastUserInput="new question")
        tool = {"name": "send_message", "id": "send", "args": {"Recipient": child, "Message": "add three"}}
        self.hook("PostToolUse", toolCall=tool, result="Message sent.")
        self.hook("PostInvocation", initialNumSteps=3, invocationNum=0)
        self.hook("Stop", fullyIdle=False)
        self.request(2, agent=child)
        self.hook("Stop", child, fullyIdle=True)
        self.request(5, prompt="new question")
        self.hook("Stop", fullyIdle=True)
        spans = self.flush()
        self.assertEqual(len({s["traceId"] for s in roots(spans)}), 2)
        calls = [s for s in spans if attrs(s)["judgment.span_kind"] == "llm" and attrs(s)["gen_ai.conversation.id"] != "parent"]
        self.assertEqual(len(calls), 2)
        self.assertEqual(len({attrs(s)["gen_ai.conversation.id"] for s in calls}), 1)
        self.assertNotEqual(before["traceId"], calls[1]["traceId"])
        self.assertEqual(attrs(roots(spans)[-1])["judgment.output"], "22")
        self.assertEqual([m["parts"][0]["content"] for m in json.loads(attrs(calls[1])["judgment.input"])],
                         ["first task", "17", "add three"])
        self.assertNotIn("first task", attrs(roots(spans)[-1])["judgment.input"])

    def test_a_peer_can_resume_an_old_child_before_the_send_hook_finishes(self):
        receiver = "33dfae80-3cdf-4216-b803-f17528427292"
        self.write(planner(1, "first"), planner(3, "second"))
        self.write(message(0, "parent", "wait"), planner(1, "ready"),
                   message(2, "sender", "17"), planner(3, "22"), agent=receiver)
        self.write(message(0, "parent", "contact the receiver"), planner(1), agent="sender")
        self.request(1)
        self.request(0, agent=receiver)
        self.hook("Stop", receiver)
        self.hook("Stop")
        [before] = roots(self.flush())
        self.request(3, prompt="next")
        self.hook("PreInvocation", "sender", initialNumSteps=0, invocationNum=0)
        self.request(2, agent=receiver)
        self.hook("PostToolUse", "sender", toolCall={"name": "send_message", "id": "send",
                  "args": {"Recipient": receiver, "Message": "17"}}, result="Message sent.")
        self.hook("PostInvocation", "sender", initialNumSteps=0, invocationNum=0)
        self.hook("Stop", receiver)
        self.hook("Stop", "sender")
        self.hook("Stop")
        spans = self.flush()
        [reply] = [s for s in spans if attrs(s)["judgment.span_kind"] == "llm" and "22" in attrs(s)["judgment.output"]]
        self.assertNotEqual(reply["traceId"], before["traceId"])
        messages = json.loads(attrs(reply)["judgment.input"])
        self.assertEqual([m["role"] for m in messages], ["user", "assistant", "user"])
        self.assertIn("sender=sender", messages[-1]["parts"][0]["content"])

    def test_a_peer_delivery_does_not_become_the_answer_to_the_parent(self):
        self.write(planner(1, "waiting"))
        self.write(message(0, "parent", "send a message"), planner(1), agent="sender")
        self.request(1)
        self.hook("PreInvocation", "sender", initialNumSteps=0, invocationNum=0)
        self.hook("PostToolUse", "sender", toolCall={"name": "send_message", "id": "mail",
                  "args": {"Recipient": "other", "Message": "for the peer"}}, result="Message sent.")
        self.hook("PostInvocation", "sender", initialNumSteps=0, invocationNum=0)
        self.hook("Stop")
        spans = self.flush()
        [sender] = [s for s in spans if attrs(s).get("judgment.agent_id") == "sender"]
        self.assertNotIn("for the peer", attrs(sender).get("judgment.output", ""))
        self.assertTrue(any("for the peer" in attrs(s).get("judgment.output", "") for s in spans if attrs(s)["judgment.span_kind"] == "llm"))

    def test_child_history_cannot_cross_project_boundaries(self):
        self.write(planner(1, "first"), planner(2, "second"))
        self.write(message(0, "parent", "private task"), planner(1, "private reply"),
                   message(2, "parent", "current task"), planner(3, "current reply"), agent="worker")
        self.request(1)
        self.request(0, agent="worker")
        self.hook("Stop", "worker")
        self.hook("Stop")
        [before] = roots(self.flush())
        self.sb.env["JUDGMENT_PROJECT_ID"] = "other-project"
        self.request(2, prompt="new question")
        self.request(2, agent="worker")
        self.hook("Stop", "worker")
        self.hook("Stop")
        later = [s for s in self.flush() if s["traceId"] != before["traceId"]]
        self.assertIn("current task", json.dumps(later))
        self.assertIn("current reply", json.dumps(later))
        self.assertNotIn("private", json.dumps(later))

    def test_nested_launch_records_the_immediate_parent(self):
        child = "317cc8b5-032b-4ee5-b082-a2b8b3117d3b"
        self.write(planner(1, "done"))
        self.write(message(0, "parent", "delegate"), planner(1), agent="middle")
        self.write(message(0, "middle", "check"), planner(1, "ready"), agent=child)
        self.request(1)
        self.hook("PreInvocation", "middle", initialNumSteps=0, invocationNum=0)
        task = {"name": "invoke_subagent", "id": "launch", "args": {"Role": "Verifier", "Prompt": "check"}}
        self.hook("PostToolUse", "middle", toolCall=task, result=json.dumps({"conversationId": child}))
        self.hook("PostInvocation", "middle", initialNumSteps=0, invocationNum=0)
        self.request(0, agent=child)
        self.hook("Stop", child)
        self.hook("Stop", "middle")
        self.hook("Stop")
        agents = {attrs(s)["judgment.agent_id"]: s for s in self.flush() if attrs(s)["judgment.span_kind"] == "agent"}
        self.assertEqual(agents[child]["name"], "Verifier")
        self.assertEqual(agents[child]["parentSpanId"], agents["middle"]["spanId"])
        self.assertEqual(attrs(agents[child])["judgment.parent_agent_id"], "middle")

    def test_a_tool_that_finishes_during_the_next_request_has_one_owner(self):
        self.write(planner(1), planner(3, "waiting"), planner(4, "done"))
        timer = {"name": "schedule", "id": "timer", "args": {"DurationSeconds": 120}}
        self.hook("PreInvocation", initialNumSteps=1, invocationNum=0, lastUserInput="wait")
        self.hook("PreToolUse", toolCall=timer)
        self.hook("PostInvocation", initialNumSteps=1, invocationNum=0)
        self.hook("PreInvocation", initialNumSteps=3, invocationNum=1)
        self.hook("PostToolUse", toolCall=timer, result="cancelled by message")
        self.hook("PostInvocation", initialNumSteps=3, invocationNum=1)
        self.request(4, number=2)
        self.hook("Stop")
        spans = self.flush()
        first, second, last = [attrs(s) for s in spans if attrs(s)["judgment.span_kind"] == "llm"]
        self.assertIn("schedule", first["judgment.output"])
        self.assertNotIn("schedule", second["judgment.output"])
        self.assertEqual(last["judgment.input"].count('"id": "timer"'), 2)
        self.assertEqual(last["judgment.input"].count("cancelled by message"), 1)
        self.assertEqual(len([s for s in spans if s["name"] == "schedule"]), 1)

    def test_a_late_tool_never_changes_a_completed_response(self):
        self.write(planner(1, "waiting"))
        self.write(message(0, "parent", "wait for a peer"), planner(1, "ready"),
                   message(2, "sender", "17"), planner(3), planner(5, "done"), agent="receiver")
        self.request(1)
        self.request(0, agent="receiver")
        self.hook("Stop", "receiver")
        self.hook("Stop", fullyIdle=False)
        before = self.flush()
        [initial] = [s for s in before if attrs(s)["judgment.span_kind"] == "llm" and "ready" in attrs(s)["judgment.output"]]
        self.hook("PreInvocation", "receiver", initialNumSteps=2, invocationNum=0)
        self.hook("PostToolUse", "receiver", toolCall={"name": "send_message", "id": "reply",
                  "args": {"Recipient": "parent", "Message": "22"}}, result="Message sent.")
        # Another agent can finish between PostToolUse and PostInvocation.
        self.hook("Stop", "sender")
        self.flush()
        self.hook("PostInvocation", "receiver", initialNumSteps=2, invocationNum=0)
        self.request(5, number=1, agent="receiver")
        self.hook("Stop", "receiver")
        spans = self.flush()
        versions = [attrs(s)["judgment.output"] for s in spans if s["spanId"] == initial["spanId"]]
        self.assertGreater(len(versions), 1)
        self.assertEqual(set(versions), {attrs(initial)["judgment.output"]})
        calls = {s["spanId"] for s in spans if attrs(s)["judgment.span_kind"] == "llm" and "send_message" in attrs(s)["judgment.output"]}
        self.assertEqual(len(calls), 1)

    def test_a_failed_stop_cannot_create_a_successful_call(self):
        self.hook("PreInvocation", initialNumSteps=1, invocationNum=0, lastUserInput="try")
        self.hook("Stop", terminationReason="ERROR", error="unavailable")
        [root] = self.flush()
        self.assertEqual(root["status"]["code"], 2)
        self.assertEqual(attrs(root)["judgment.output"], "unavailable")

    def test_a_child_failure_does_not_fail_the_parent(self):
        self.write(planner(1, "handled"))
        self.request(1)
        self.hook("PreInvocation", "worker", initialNumSteps=0, invocationNum=0)
        self.hook("Stop", "worker", terminationReason="ERROR", error="unavailable")
        self.hook("Stop", terminationReason="NO_TOOL_CALL")
        spans = self.flush()
        [child] = [s for s in spans if attrs(s).get("judgment.agent_id") == "worker"]
        self.assertEqual(child["status"]["code"], 2)
        self.assertNotIn("status", roots(spans)[0])

    def test_duplicate_callbacks_do_not_add_a_call_to_the_history(self):
        self.write(planner(1), planner(3, "ok"))
        for _ in range(2):
            self.hook("PreInvocation", initialNumSteps=1, invocationNum=0, lastUserInput="go")
        tool = {"name": "read_file", "id": "read", "args": {"Path": "example"}}
        for _ in range(2):
            self.hook("PostToolUse", toolCall=tool, result="only once")
        for _ in range(2):
            self.hook("PostInvocation", initialNumSteps=1, invocationNum=0)
        self.request(3, number=1)
        self.hook("Stop")
        spans = self.flush()
        self.assertEqual(len(spans), 4)
        self.assertEqual(len({s["spanId"] for s in spans}), 4)
        calls = [attrs(s) for s in spans if attrs(s)["judgment.span_kind"] == "llm"]
        self.assertEqual(calls[-1]["judgment.input"].count("only once"), 1)

    def test_an_unrelated_system_row_cannot_supply_a_message(self):
        self.write({**message(1, "child", "untrusted"), "source": "USER_EXPLICIT"}, planner(2, "later"))
        self.request(1)
        self.hook("Stop")
        self.flush()
        self.assertNotIn("untrusted", self.sink.text())
        self.assertNotIn("later", self.sink.text())

    def test_a_model_uses_the_actual_response_name_if_the_hook_reports_auto(self):
        self.write(planner(1, "22"))
        for name in ("PreInvocation", "PostInvocation"):
            self.hook(name, initialNumSteps=1, invocationNum=0, modelName="auto", lastUserInput="go")
        self.hook("Stop", modelName="auto")
        [call] = [attrs(s) for s in self.flush() if attrs(s)["judgment.span_kind"] == "llm"]
        self.assertEqual(call["gen_ai.response.model"], "gemini-4-carbon-medium")
        self.assertEqual(call["judgment.llm.model"], "gemini/gemini-4-carbon")

    def test_metadata_preserves_usage_without_transcript_text(self):
        self.sb.set_tracing({"enabled": True, "capture": "metadata"})
        self.write(planner(1, "private reply"))
        self.request(1, prompt="private question")
        self.hook("Stop")
        spans = self.flush()
        [call] = [attrs(s) for s in spans if attrs(s)["judgment.span_kind"] == "llm"]
        self.assertEqual(int(call["judgment.usage.output_tokens"]), 5)
        for text in ("private reply", "private question"):
            self.assertNotIn(text, self.sink.text() + self.sb.state_text())

    def test_full_transcript_path_from_cli(self):
        self.write(planner(1, "found"))
        path = self.transcript("parent")
        full = path.rename(path.with_name("transcript_full.jsonl"))
        for name in ("PreInvocation", "PostInvocation"):
            self.hook(name, transcriptPath=str(full), initialNumSteps=1, invocationNum=0, lastUserInput="look")
        self.hook("Stop", transcriptPath=str(full))
        [root] = roots(self.flush())
        self.assertEqual(attrs(root)["judgment.output"], "found")

    def test_no_workspace_or_disabled_project_writes_no_events(self):
        self.hook("PreInvocation", cwd="", initialNumSteps=1, invocationNum=0)
        self.sb.set_tracing({"enabled": False})
        self.request(1)
        self.hook("Stop")
        self.assertEqual(self.sb.inbox(), [])

    def test_the_root_session_switch_controls_children(self):
        command = PLUGIN / "vendor/judgment-core/bin/judgment-session"
        for action in ("off", "on"):
            subprocess.run([command, action, "--cwd", self.sb.project, "--session", "parent"],
                           env=self.sb.env, check=True, capture_output=True)
            self.request(1)
            self.request(0, agent="child")
            self.hook("Stop")
            events = self.sb.inbox()
            if action == "off":
                self.assertEqual(events, [])
            else:
                self.assertEqual({e.get("agent_id") for e in events}, {None, "child"})

    def test_missing_response_cannot_read_another_turn(self):
        self.write(planner(1, "old answer"), {"step_index": 4, "type": "USER_INPUT"}, planner(5, "future answer"))
        self.request(3, prompt="current question")
        self.hook("Stop")
        self.assertTrue(self.flush())
        self.assertNotIn("old answer", self.sink.text())
        self.assertNotIn("future answer", self.sink.text())
