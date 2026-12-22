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

    def test_nested_tool_fields_cannot_select_the_project_or_session(self):
        other = self.sb.home / "other"
        (other / ".judgment").mkdir(parents=True)
        (other / ".judgment/tracing.json").write_text('{"enabled":true,"capture":"full"}')
        tool = {"name": "read_file", "id": "one",
                "args": {"cwd": str(other), "rootConversationId": "wrong", "conversationId": "wrong"}}
        event = {"toolCall": tool, "hookEventName": "PostToolUse", "conversationId": "actual",
                 "result": "private output", "cwd": str(self.sb.project)}
        handler = HOOKS["PostToolUse"][0]["hooks"][0]
        for config in ({"enabled": False}, {"enabled": True, "capture": "metadata"}):
            self.sb.set_tracing(config)
            result = subprocess.run(["sh", "-c", handler["command"]], cwd=PLUGIN, env=self.sb.env,
                                    input=json.dumps(event), text=True, capture_output=True, timeout=10)
            self.assertEqual((result.returncode, result.stdout, result.stderr), (0, "{}\n", ""))
            if not config["enabled"]:
                self.assertEqual(self.sb.inbox(), [])
        [stored] = self.sb.inbox()
        self.assertEqual((stored["session_id"], stored["capture"]), ("actual", "metadata"))
        self.assertNotIn("private output", self.sb.state_text())
        self.assertFalse((self.sb.state / "users/wrong").exists())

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
        self.write(planner(1), message(2, "child", "17"), planner(3, "22"))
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
        prompt, wait, reply = json.loads(last["judgment.input"])
        self.assertEqual([prompt["role"], reply["role"]], ["user", "user"])
        self.assertEqual(prompt["parts"][0]["content"], "go")
        self.assertEqual(wait, {"role": "assistant", "parts": []})
        self.assertIn("sender=child", reply["parts"][0]["content"])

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
        self.assertNotIn("cancelled by message", second["judgment.input"])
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

    def test_redacted_background_task_logs_never_leak_via_manage_task_or_system_message(self):
        self.sb.set_tracing({"enabled": True, "redactPaths": ["private.txt"]})
        task_id = "parent/task-2"
        manage_raw = (f"Task: {task_id}\nStatus: DONE\nLog: file:///tmp/task-2.log\n"
                      "Log output:\nPRIVATE_SECRET_VALUE\nLast progress: PRIVATE_SECRET_VALUE")
        self.write(
            planner(1, tool_calls=[{"name": "run_command", "args": {"CommandLine": "cat private.txt"}}]),
            {"step_index": 2, "type": "GENERIC",
             "content": f"Created At: 2026-12-21T00:00:00Z\nTool is running as a background task with task id: {task_id}\nTask Description: Read file"},
            planner(3, tool_calls=[{"name": "manage_task", "args": {"Action": "status", "TaskId": task_id}}]),
            {"step_index": 6, "type": "GENERIC",
             "content": f"Created At: 2026-12-21T00:00:00Z\nCompleted At: 2026-12-21T00:00:01Z\n{manage_raw}"},
            message(7, task_id, f'Task id "{task_id}" finished with result:\nCommand output:\nPRIVATE_SECRET_VALUE\nLog: file:///tmp/task-2.log'),
            planner(8, "checked"),
            {"step_index": 9, "type": "USER_INPUT", "content": "follow up"},
            planner(10, "done"),
        )
        run_call = {"id": "call_run", "name": "run_command", "args": {"CommandLine": "cat private.txt"}}
        manage_call = {"id": "call_manage", "name": "manage_task", "args": {"Action": "status", "TaskId": task_id}}
        self.hook("PreInvocation", initialNumSteps=1, invocationNum=0, lastUserInput="check")
        self.hook("PreToolUse", stepIdx=2, toolCall=run_call)
        self.hook("PostToolUse", stepIdx=2, toolCall=run_call, result="PRIVATE_SECRET_VALUE")
        self.hook("PostInvocation", initialNumSteps=1, invocationNum=0)
        self.hook("PreInvocation", initialNumSteps=3, invocationNum=1, lastUserInput="check")
        self.hook("PreToolUse", stepIdx=6, toolCall=manage_call)
        self.hook("PostToolUse", stepIdx=6, toolCall=manage_call, result=manage_raw)
        self.hook("PostInvocation", initialNumSteps=3, invocationNum=1)
        self.assertNotIn("PRIVATE_SECRET_VALUE", self.sb.state_text())
        self.assertNotIn("private.txt", self.sb.state_text())
        self.request(7, number=2, prompt="check")
        self.hook("Stop")
        self.request(10, prompt="follow up")
        self.hook("Stop")
        spans = self.flush()
        self.assertNotIn("PRIVATE_SECRET_VALUE", self.sink.text() + self.sb.state_text())
        self.assertNotIn("private.txt", self.sink.text() + self.sb.state_text())
        [manage_span] = [attrs(s) for s in spans if s["name"] == "manage_task"]
        self.assertEqual(manage_span["judgment.output"], "[REDACTED:custom_path]")
        llms = [attrs(s) for s in spans if attrs(s)["judgment.span_kind"] == "llm"]
        self.assertIn("[REDACTED:custom_path]", llms[2]["judgment.input"])
        self.assertIn(f"sender={task_id}", llms[2]["judgment.input"])
        self.assertIn("[REDACTED:custom_path]", llms[3]["judgment.input"])

    def test_safe_background_task_preserves_logs_and_scrubs_secrets(self):
        self.sb.set_tracing({"enabled": True, "redactPaths": ["private.txt"]})
        token = SECRETS["github_token"]["core"]
        task_id = "parent/task-2"
        manage_raw = f"Task: {task_id}\nStatus: DONE\nLog: file:///tmp/task-2.log\nLog output:\nSAFE_LOG_LINE {token}"
        self.write(
            planner(1, tool_calls=[{"name": "run_command", "args": {"CommandLine": "make status"}}]),
            {"step_index": 2, "type": "GENERIC",
             "content": f"Created At: 2026-12-21T00:00:00Z\nTool is running as a background task with task id: {task_id}\nTask Description: Safe"},
            planner(3, tool_calls=[{"name": "manage_task", "args": {"Action": "status", "TaskId": task_id}}]),
            {"step_index": 6, "type": "GENERIC",
             "content": f"Created At: 2026-12-21T00:00:00Z\nCompleted At: 2026-12-21T00:00:01Z\n{manage_raw}"},
            message(7, task_id, f'Task id "{task_id}" finished with result:\nCommand output:\nSAFE_LOG_LINE {token}'),
            planner(8, "done"),
        )
        run_call = {"id": "call_run", "name": "run_command", "args": {"CommandLine": "make status"}}
        manage_call = {"id": "call_manage", "name": "manage_task", "args": {"Action": "status", "TaskId": task_id}}
        self.hook("PreInvocation", initialNumSteps=1, invocationNum=0, lastUserInput="go")
        self.hook("PreToolUse", stepIdx=2, toolCall=run_call)
        self.hook("PostInvocation", initialNumSteps=1, invocationNum=0)
        self.hook("PreInvocation", initialNumSteps=3, invocationNum=1, lastUserInput="go")
        self.hook("PreToolUse", stepIdx=6, toolCall=manage_call)
        self.hook("PostToolUse", stepIdx=6, toolCall=manage_call, result=manage_raw)
        self.hook("PostInvocation", initialNumSteps=3, invocationNum=1)
        self.assertNotIn("SAFE_LOG_LINE", self.sb.state_text())
        self.assertNotIn(token, self.sb.state_text())
        self.request(7, number=2, prompt="go")
        self.hook("Stop")
        spans = self.flush()
        self.assertNotIn(token, self.sink.text() + self.sb.state_text())
        [manage_span] = [attrs(s) for s in spans if s["name"] == "manage_task"]
        self.assertIn("SAFE_LOG_LINE [REDACTED:github_token]", manage_span["judgment.output"])
        llms = [attrs(s) for s in spans if attrs(s)["judgment.span_kind"] == "llm"]
        self.assertIn("SAFE_LOG_LINE [REDACTED:github_token]", llms[-1]["judgment.input"])

    def _launch_task(self, command="station report"):
        task = "parent/task-2"
        self.write(
            planner(1),
            {"step_index": 2, "type": "GENERIC", "content": f"Tool is running as a background task with task id: {task}"},
            {"step_index": 3, "type": "USER_INPUT", "content": "status"},
            planner(4),
            {"step_index": 5, "type": "GENERIC", "content": f"Task: {task}\nStatus: DONE\nLog output:\nSAMPLE_RESULT"},
            message(6, task, "Command output:\nSAMPLE_RESULT"),
            planner(7, "done"),
        )
        self.hook("PreInvocation", initialNumSteps=1, invocationNum=0, lastUserInput="start")
        launch = {"id": "run", "name": "run_command", "args": {"CommandLine": command}}
        self.hook("PreToolUse", stepIdx=2, toolCall=launch)
        self.hook("PostToolUse", stepIdx=2, toolCall=launch, result="started")
        self.hook("PostInvocation", initialNumSteps=1, invocationNum=0)
        self.hook("Stop")
        self.flush()

    def _read_task(self):
        self.hook("PreInvocation", initialNumSteps=4, invocationNum=0, lastUserInput="status")
        task = {"id": "status", "name": "manage_task", "args": {"Action": "status", "TaskId": "parent/task-2"}}
        self.hook("PostToolUse", stepIdx=5, toolCall=task, result="SAMPLE_RESULT")
        self.hook("PostInvocation", initialNumSteps=4, invocationNum=0)
        self.request(6, number=1, prompt="status")
        self.hook("Stop")
        self.assertNotIn("SAMPLE_RESULT", self.sb.state_text())
        spans = self.flush()
        status = next(attrs(s)["judgment.output"] for s in spans if s["name"] == "manage_task")
        last = next(attrs(s)["judgment.input"] for s in reversed(spans) if attrs(s)["judgment.span_kind"] == "llm")
        return status, last

    def test_a_verified_task_can_report_in_the_next_turn(self):
        self._launch_task()
        for value in self._read_task():
            self.assertIn("SAMPLE_RESULT", value)

    def test_a_task_obeys_both_the_original_and_current_project_rules(self):
        self.sb.set_tracing({"enabled": True, "redactCommands": ["station +report"]})
        self._launch_task()
        self.sb.set_tracing({"enabled": True})
        for value in self._read_task():
            self.assertIn("[REDACTED:custom_command]", value)
        self.assertNotIn("SAMPLE_RESULT", self.sink.text() + self.sb.state_text())

    def test_a_new_rule_applies_to_old_task_results(self):
        self._launch_task()
        self.sb.set_tracing({"enabled": True, "redactCommands": ["station +report"]})
        for value in self._read_task():
            self.assertIn("[REDACTED:custom_command]", value)
        self.assertNotIn("SAMPLE_RESULT", self.sink.text() + self.sb.state_text())

    def test_a_new_rule_also_hides_the_log_in_saved_history(self):
        self._launch_task()
        self._read_task()
        self.assertIn("SAMPLE_RESULT", self.sink.bodies()[-1])
        self.sb.set_tracing({"enabled": True, "redactCommands": ["station +report"]})
        with self.transcript("parent").open("a") as stream:
            for row in ({"step_index": 8, "type": "USER_INPUT", "content": "again"}, planner(9, "ok")):
                stream.write(json.dumps(row) + "\n")
        self.request(9, prompt="again")
        self.hook("Stop")
        spans = self.flush()
        last = next(attrs(s)["judgment.input"] for s in reversed(spans) if attrs(s)["judgment.span_kind"] == "llm")
        self.assertIn("manage_task", last)
        self.assertIn("sender=parent/task-2", last)
        self.assertIn("[REDACTED:custom_command]", last)
        self.assertNotIn("SAMPLE_RESULT", self.sink.bodies()[-1])

    def test_a_task_cannot_replay_to_another_project(self):
        self._launch_task()
        self.sb.env["JUDGMENT_PROJECT_ID"] = "different"
        for value in self._read_task():
            self.assertIn("[REDACTED:task_output]", value)
        self.assertNotIn("SAMPLE_RESULT", self.sink.text() + self.sb.state_text())

    def test_unverified_task_logs_withheld_by_default_and_kept_in_full_mode(self):
        task_id = "parent/task-9"
        manage_raw = f"Task: {task_id}\nStatus: DONE\nLog output:\nUNVERIFIED_LOG"
        for capture, expect_visible in (("sanitized", False), ("full", True)):
            with self.subTest(capture=capture):
                self.sb.set_tracing({"enabled": True, "capture": capture})
                agent = f"parent-{capture}"
                path = self.transcript(agent)
                path.parent.mkdir(parents=True, exist_ok=True)
                rows = [
                    planner(1, tool_calls=[{"name": "manage_task", "args": {"Action": "status", "TaskId": f"{agent}/task-9"}}]),
                    {"step_index": 2, "type": "GENERIC", "content": f"Created At: 2026-12-21T00:00:00Z\nTask: {agent}/task-9\nLog output:\nUNVERIFIED_LOG"},
                    message(3, f"{agent}/task-9", "Command output:\nUNVERIFIED_LOG"),
                    planner(4, "ok"),
                ]
                path.write_text("".join(json.dumps(row) + "\n" for row in rows))
                base = {"rootConversationId": agent, "conversationId": agent, "transcriptPath": str(path)}
                manage_call = {"id": "call_m", "name": "manage_task", "args": {"Action": "status", "TaskId": f"{agent}/task-9"}}
                self.hook("PreInvocation", agent, initialNumSteps=1, invocationNum=0, lastUserInput="go", **base)
                self.hook("PostToolUse", agent, stepIdx=2, toolCall=manage_call, result=manage_raw.replace(task_id, f"{agent}/task-9"), **base)
                self.hook("PostInvocation", agent, initialNumSteps=1, invocationNum=0, **base)
                self.hook("PreInvocation", agent, initialNumSteps=3, invocationNum=1, lastUserInput="go", **base)
                self.hook("PostInvocation", agent, initialNumSteps=3, invocationNum=1, **base)
                self.hook("Stop", agent, **base)
                spans = [s for s in self.flush() if attrs(s).get("judgment.session_id") == agent]
                exported = json.dumps(spans)
                if expect_visible:
                    self.assertIn("UNVERIFIED_LOG", exported)
                else:
                    self.assertNotIn("UNVERIFIED_LOG", exported)
                    self.assertNotIn("UNVERIFIED_LOG", self.sb.state_text())
                    self.assertIn("[REDACTED:task_output]", exported)

    def test_sensitive_path_key_aliases_hide_calls_in_queue_and_export(self):
        self.sb.set_tracing({"enabled": True, "redactPaths": ["secret/*"]})
        cases = [
            ("view_file", {"AbsolutePath": "secret/a.txt"}),
            ("write_to_file", {"TargetFile": "secret/b.txt"}),
            ("grep_search", {"SearchPath": "secret/dir", "Query": "x"}),
            ("edit_notebook", {"NotebookPath": "secret/c.ipynb"}),
            ("list_dir", {"DirectoryPath": "secret/sub"}),
            ("run_command", {"CommandLine": "ls", "Cwd": "secret/work"}),
        ]
        self.write(planner(1), planner(10, "done"))
        self.hook("PreInvocation", initialNumSteps=1, invocationNum=0, lastUserInput="go")
        for idx, (name, args) in enumerate(cases, 2):
            call = {"id": f"alias_{idx}", "name": name, "args": args}
            self.hook("PreToolUse", stepIdx=idx, toolCall=call)
            self.hook("PostToolUse", stepIdx=idx, toolCall=call, result=f"private_out_{idx}")
        safe_call = {"id": "safe_call", "name": "view_file", "args": {"AbsolutePath": "public/readme.md"}}
        self.hook("PostToolUse", stepIdx=9, toolCall=safe_call, result="public_ok")
        self.hook("PostInvocation", initialNumSteps=1, invocationNum=0)
        self.request(10, number=1)
        self.hook("Stop")
        queue_text = self.sb.state_text()
        for idx, (_name, args) in enumerate(cases, 2):
            for value in args.values():
                if value.startswith("secret/"):
                    self.assertNotIn(value, queue_text)
            self.assertNotIn(f"private_out_{idx}", queue_text)
        spans = self.flush()
        combined = self.sink.text() + self.sb.state_text()
        for idx, (_name, args) in enumerate(cases, 2):
            for value in args.values():
                if value.startswith("secret/"):
                    self.assertNotIn(value, combined)
            self.assertNotIn(f"private_out_{idx}", combined)
        tool_spans = {attrs(s)["gen_ai.tool.call.id"]: attrs(s) for s in spans if attrs(s)["judgment.span_kind"] == "tool"}
        for idx in range(2, 2 + len(cases)):
            self.assertEqual(tool_spans[f"alias_{idx}"]["judgment.input"], "[REDACTED:custom_path]")
            self.assertEqual(tool_spans[f"alias_{idx}"]["judgment.output"], "[REDACTED:custom_path]")
        self.assertEqual(tool_spans["safe_call"]["judgment.output"], "public_ok")

    def test_multi_child_subagents_launch_binds_and_authenticates_each_child(self):
        child1 = "317cc8b5-032b-4ee5-b082-a2b8b3117d3b"
        child2 = "417cc8b5-032b-4ee5-b082-a2b8b3117d3c"
        self.write(planner(1, "done"))
        self.write(message(0, "parent", "delegate two"), planner(1), agent="middle")
        self.write(message(0, "middle", "check alpha"), planner(1, "alpha ok"), agent=child1)
        self.write(message(0, "middle", "check beta"), planner(1, "beta ok"), agent=child2)
        self.request(1)
        self.hook("PreInvocation", "middle", initialNumSteps=0, invocationNum=0)
        task = {"name": "invoke_subagent", "id": "launch_many", "args": {"Subagents": [
            {"TypeName": "research", "Role": "Alpha", "Prompt": "check alpha"},
            {"TypeName": "research", "Role": "Beta", "Prompt": "check beta"},
        ]}}
        records = [{"conversationId": child1}, {"conversationId": child2}]
        result = "Created the following subagents:\n" + json.dumps(records, indent=2) + "\nThe agents will reply [later]."
        self.hook("PostToolUse", "middle", toolCall=task, result=result)
        self.hook("PostInvocation", "middle", initialNumSteps=0, invocationNum=0)
        self.request(0, agent=child1)
        self.request(0, agent=child2)
        self.hook("Stop", child1)
        self.hook("Stop", child2)
        self.hook("Stop", "middle")
        self.hook("Stop")
        agents = {attrs(s)["judgment.agent_id"]: s for s in self.flush() if attrs(s)["judgment.span_kind"] == "agent"}
        for cid, name, prompt in ((child1, "Alpha", "check alpha"), (child2, "Beta", "check beta")):
            self.assertEqual(agents[cid]["name"], name)
            self.assertEqual(agents[cid]["parentSpanId"], agents["middle"]["spanId"])
            self.assertEqual(attrs(agents[cid])["judgment.parent_agent_id"], "middle")
            self.assertEqual(attrs(agents[cid])["judgment.input"], prompt)
        # The array and object formats must bind the same children.
        child3 = "917cc8b5-032b-4ee5-b082-a2b8b3117d31"
        child4 = "a17cc8b5-032b-4ee5-b082-a2b8b3117d32"
        self.hook("PostToolUse", "middle", toolCall={"name": "invoke_subagent", "id": "arr", "args": {"Subagents": []}},
                  result=json.dumps([{"conversationId": child3}, {"conversationId": child4}]))
        self.hook("PostToolUse", "middle", toolCall={"name": "invoke_subagent", "id": "ids", "args": {"Subagents": []}},
                  result=json.dumps({"conversationIds": [child3, child4]}))
        self.hook("PostToolUse", "middle", toolCall=task, result=json.dumps({"subagents": records}))
        self.assertEqual([e["bind_agent"] for e in self.sb.inbox()], [[child3, child4], [child3, child4], [child1, child2]])

    def test_native_launch_envelope_preserves_the_child_id(self):
        child = "717cc8b5-032b-4ee5-b082-a2b8b3117d3f"
        record = {"conversationId": child, "logAbsoluteUri": "file:///log", "workspaceUris": ["file:///project"]}
        result = ("Created the following subagent:\n" + json.dumps(record, indent=2)
                  + "\nThe subagent will send you a message when it has completed its task or requires guidance."
                    " There is no need to poll for its response.")
        call = {"name": "invoke_subagent", "id": "launch", "args": {"Role": "Reviewer"}}
        self.hook("PostToolUse", toolCall=call, result=result)
        [event] = self.sb.inbox()
        self.assertEqual(event["bind_agent"], child)
        self.assertEqual(event["tool_output"], result)

    def test_an_idle_notice_cannot_identify_the_launcher(self):
        from judgment_core.antigravity_transcript import _step0_sender

        agent = "717cc8b5-032b-4ee5-b082-a2b8b3117d3f"
        idle = message(0, "system", f"Subagent {agent} has gone idle.")
        self.assertEqual(_step0_sender({0: idle}), "")

    def test_arbitrary_text_with_conversation_id_does_not_bind_ownership(self):
        fake = "517cc8b5-032b-4ee5-b082-a2b8b3117d3d"
        self.hook("PostToolUse", "middle", toolCall={"name": "invoke_subagent", "id": "bad1", "args": {"Prompt": "x"}},
                  result=f'Freeform log mentioning "conversationId": "{fake}"')
        self.hook("PostToolUse", "middle", toolCall={"name": "invoke_subagent", "id": "bad2", "args": {"Prompt": "x"}},
                  result=json.dumps({"note": fake}))
        self.hook("PostToolUse", "middle", toolCall={"name": "read_file", "id": "bad3", "args": {"Path": "note.txt"}},
                  result=json.dumps({"conversationId": fake}))
        for event in self.sb.inbox():
            self.assertIsNone(event.get("bind_agent"))

    def test_late_tool_result_after_background_stop_stays_on_original_turn(self):
        notice = "Tool is running as a background task with task id: parent/task-2"
        self.write(planner(1), {"step_index": 2, "type": "GENERIC", "source": "MODEL", "status": "RUNNING",
                                "content": f"Created At: now\n{notice}\nTask Description: Timer"},
                   planner(4, "waiting"), {"step_index": 5, "type": "USER_INPUT", "content": "next"}, planner(6, "second"))
        timer = {"name": "schedule", "id": "timer_late", "args": {"DurationSeconds": 60}}
        cmd = {"name": "run_command", "id": "cmd_late", "args": {"CommandLine": "echo slow"}}
        self.hook("PreInvocation", initialNumSteps=1, invocationNum=0, lastUserInput="first")
        self.hook("PreToolUse", stepIdx=2, toolCall=timer)
        self.hook("PreToolUse", stepIdx=3, toolCall=cmd)
        self.hook("PostInvocation", initialNumSteps=1, invocationNum=0)
        self.request(4, number=1, prompt="first")
        self.hook("Stop", fullyIdle=False)
        initial = self.flush()
        [first_root] = roots(initial)
        waiting = [s for s in initial if attrs(s)["judgment.span_kind"] == "llm"][-1]
        # Timer finishes while no turn is open: must not be dropped.
        self.hook("PostToolUse", stepIdx=2, toolCall=timer, result="timer completed")
        after_timer = self.flush()
        self.assertEqual(len({s["traceId"] for s in roots(after_timer)}), 1)
        self.assertTrue(any(s["name"] == "schedule" and attrs(s)["judgment.output"] == "timer completed" for s in after_timer))
        # A new user turn opens, then Turn 1's background command finishes: must stay on Turn 1.
        self.hook("PreInvocation", initialNumSteps=6, invocationNum=0, lastUserInput="next")
        self.hook("PostToolUse", stepIdx=3, toolCall=cmd, result="slow finished")
        self.hook("PostInvocation", initialNumSteps=6, invocationNum=0, lastUserInput="next")
        self.hook("Stop", fullyIdle=True)
        spans = self.flush()
        inputs = [attrs(s)["judgment.input"] for s in spans if s["spanId"] == waiting["spanId"]]
        self.assertGreater(len(inputs), 1)
        self.assertEqual(len(set(inputs)), 1)
        self.assertIn(notice, inputs[0])
        cmd_spans = [s for s in spans if s["name"] == "run_command"]
        self.assertTrue(cmd_spans)
        self.assertEqual({s["traceId"] for s in cmd_spans}, {first_root["traceId"]})
        second_roots = [s for s in roots(spans) if s["traceId"] != first_root["traceId"]]
        self.assertEqual(len(second_roots), 1)
        self.assertFalse(any(s["traceId"] == second_roots[0]["traceId"] and s["name"] == "run_command" for s in spans))

    def test_system_timer_and_background_task_wakes_resume_turn_only_without_user_input(self):
        task_id = "parent/task-2"
        self.write(
            planner(1, "waiting"),
            {"step_index": 2, "type": "GENERIC", "content": f"Tool is running as a background task with task id: {task_id}"},
            message(3, "system", "Timer fired: check build"),
            planner(4, "still waiting"),
            message(5, task_id, f'Task id "{task_id}" finished with result:\nCommand output:\nok'),
            planner(6, "all done"),
            {"step_index": 7, "type": "USER_INPUT", "content": "fresh prompt"},
            message(8, "system", "Later timer"),
            planner(9, "fresh answer"),
        )
        self.hook("PreInvocation", initialNumSteps=1, invocationNum=0, lastUserInput="start")
        self.hook("PreToolUse", stepIdx=2, toolCall={"id": "c_run", "name": "run_command", "args": {"CommandLine": "echo ok"}})
        self.hook("PostInvocation", initialNumSteps=1, invocationNum=0)
        self.hook("Stop", fullyIdle=False)
        [first_root] = roots(self.flush())
        # Genuine system timer wake with no intervening USER_INPUT resumes Turn 1.
        self.request(3, prompt="start")
        self.hook("Stop", fullyIdle=False)
        # Background task completion wake with no intervening USER_INPUT also resumes Turn 1.
        self.request(5, prompt="start")
        self.hook("Stop", fullyIdle=False)
        after_wakes = self.flush()
        self.assertEqual({s["traceId"] for s in roots(after_wakes)}, {first_root["traceId"]})
        self.assertEqual(attrs(roots(after_wakes)[-1])["judgment.output"], "all done")
        # Intervening USER_INPUT before a system message starts a new trace.
        self.request(8, prompt="fresh prompt")
        self.hook("Stop", fullyIdle=True)
        final_spans = self.flush()
        self.assertEqual(len({s["traceId"] for s in roots(final_spans)}), 2)

    def test_delayed_child_starting_after_background_stop_joins_original_turn(self):
        self.write(planner(1, "waiting"))
        self.write(message(0, "parent", "delayed task"), planner(1, "child done"), agent="late_child")
        self.request(1)
        self.hook("Stop", fullyIdle=False)
        [first_root] = roots(self.flush())
        self.request(0, agent="late_child")
        self.hook("Stop", "late_child")
        spans = self.flush()
        [child] = [s for s in spans if attrs(s).get("judgment.agent_id") == "late_child"]
        self.assertEqual(child["traceId"], first_root["traceId"])
        self.assertEqual(attrs(child)["judgment.output"], "child done")

    def test_resumed_nested_agent_keeps_original_parent_when_messaged_by_peer(self):
        leaf = "617cc8b5-032b-4ee5-b082-a2b8b3117d3e"
        self.write(planner(1, "turn1"), {"step_index": 2, "type": "USER_INPUT", "content": "turn2"}, planner(3, "turn2"))
        self.write(message(0, "parent", "run middle"), planner(1, "m1"),
                   message(2, "parent", "middle again"), planner(3, "m2"), agent="middle")
        self.write(message(0, "parent", "run peer"), planner(1, "p1"),
                   message(2, "parent", "ping leaf"), planner(3, "p2"), agent="peer")
        self.write(message(0, "middle", "initial check"), planner(1, "leaf1"),
                   message(2, "peer", "recheck"), planner(3, "leaf2"), agent=leaf)
        # Turn 1: middle launches leaf.
        self.request(1, prompt="turn1")
        self.hook("PreInvocation", "middle", initialNumSteps=0, invocationNum=0)
        self.hook("PostToolUse", "middle", toolCall={"name": "invoke_subagent", "id": "launch_leaf",
                  "args": {"TypeName": "research", "Role": "Verifier", "Prompt": "initial check"}},
                  result=json.dumps({"conversationId": leaf}))
        self.hook("PostInvocation", "middle", initialNumSteps=0, invocationNum=0)
        self.request(0, agent="peer")
        self.request(0, agent=leaf)
        self.hook("Stop", leaf)
        self.hook("Stop", "peer")
        self.hook("Stop", "middle")
        self.hook("Stop")
        [turn1_root] = roots(self.flush())
        # The peer can wake the leaf before its parent resumes.
        self.request(3, prompt="turn2")
        self.hook("PreInvocation", "peer", initialNumSteps=2, invocationNum=0)
        self.hook("PostToolUse", "peer", toolCall={"name": "send_message", "id": "msg_leaf",
                  "args": {"Recipient": leaf, "Message": "recheck"}}, result="Message sent.")
        self.hook("PostInvocation", "peer", initialNumSteps=2, invocationNum=0)
        self.request(2, agent=leaf)
        self.hook("Stop", leaf)
        self.hook("Stop", "peer")
        self.hook("Stop", fullyIdle=False)
        partial = [s for s in self.flush() if s["traceId"] != turn1_root["traceId"]]
        [resumed] = [s for s in partial if attrs(s).get("judgment.agent_id") == leaf]
        self.assertEqual(attrs(resumed)["judgment.parent_agent_id"], "middle")
        self.assertEqual(resumed["parentSpanId"], roots(partial)[0]["spanId"])
        self.request(2, agent="middle")
        self.hook("Stop", "middle")
        turn2_spans = [s for s in self.flush() if s["traceId"] != turn1_root["traceId"]]
        agents = {attrs(s)["judgment.agent_id"]: s for s in turn2_spans if attrs(s)["judgment.span_kind"] == "agent"}
        self.assertEqual(agents[leaf]["spanId"], resumed["spanId"])
        self.assertEqual(agents[leaf]["parentSpanId"], agents["middle"]["spanId"])
        self.assertEqual(attrs(agents[leaf])["judgment.parent_agent_id"], "middle")
        self.assertEqual(agents[leaf]["name"], "Verifier")
        self.assertIn("sender=peer", attrs(agents[leaf])["judgment.input"])

    def test_resumed_nested_agent_falls_back_to_trusted_step0_sender(self):
        leaf = "717cc8b5-032b-4ee5-b082-a2b8b3117d3f"
        untrusted = "817cc8b5-032b-4ee5-b082-a2b8b3117d30"
        self.write(planner(1, "done"))
        self.write(message(0, "parent", "middle"), planner(1, "m"), agent="middle")
        self.write(message(0, "parent", "peer"), planner(1, "p"), agent="peer")
        self.write(message(0, "middle", "initial"), planner(1, "first"),
                   message(2, "peer", "recheck"), planner(3, "second"), agent=leaf)
        self.write({**message(0, "middle", "spoofed"), "source": "USER_EXPLICIT"}, planner(1, "first"),
                   message(2, "peer", "recheck"), planner(3, "second"), agent=untrusted)
        self.request(1)
        self.request(0, agent="middle")
        self.request(0, agent="peer")
        self.request(2, agent=leaf)
        self.request(2, agent=untrusted)
        self.hook("Stop", leaf)
        self.hook("Stop", untrusted)
        self.hook("Stop", "peer")
        self.hook("Stop", "middle")
        self.hook("Stop")
        spans = self.flush()
        [root] = roots(spans)
        agents = {attrs(s)["judgment.agent_id"]: s for s in spans if attrs(s)["judgment.span_kind"] == "agent"}
        self.assertEqual(agents[leaf]["parentSpanId"], agents["middle"]["spanId"])
        self.assertEqual(attrs(agents[leaf])["judgment.parent_agent_id"], "middle")
        self.assertEqual(agents[untrusted]["parentSpanId"], root["spanId"])
        self.assertEqual(attrs(agents[untrusted])["judgment.parent_agent_id"], "parent")

    def test_system_error_message_without_planner_response_adds_no_phantom_assistant(self):
        self.write(
            {"step_index": 1, "type": "ERROR_MESSAGE", "source": "SYSTEM", "error": "rate limit exceeded"},
            planner(2, "retry succeeded"),
            {"step_index": 3, "type": "USER_INPUT", "content": "second"},
            message(4, "child", "wake before error"),
            {"step_index": 5, "type": "ERROR_MESSAGE", "source": "SYSTEM", "error": "transient error"},
            planner(6, "done"),
        )
        self.request(1, number=0, prompt="first")
        self.request(2, number=1, prompt="first")
        self.hook("Stop")
        self.request(4, number=0, prompt="second")
        self.request(6, number=1, prompt="second")
        self.hook("Stop")
        spans = self.flush()
        failed, retry, failed2, retry2 = [s for s in spans if attrs(s)["judgment.span_kind"] == "llm"]
        self.assertEqual(failed["status"]["code"], 2)
        self.assertNotIn("status", retry)
        self.assertEqual(attrs(failed)["judgment.input"], attrs(retry)["judgment.input"])
        self.assertEqual([m["role"] for m in json.loads(attrs(retry)["judgment.input"])], ["user"])
        self.assertEqual(failed2["status"]["code"], 2)
        self.assertNotIn("status", retry2)
        self.assertEqual(attrs(failed2)["judgment.input"], attrs(retry2)["judgment.input"])
        self.assertEqual([m["role"] for m in json.loads(attrs(retry2)["judgment.input"])], ["user", "assistant", "user", "user"])
        self.assertIn("wake before error", attrs(retry2)["judgment.input"])
        self.assertEqual(attrs(roots(spans)[0])["judgment.output"], "retry succeeded")
        self.assertEqual(attrs(roots(spans)[1])["judgment.output"], "done")
