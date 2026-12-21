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

    def test_new_user_prompt_after_a_background_stop_starts_a_trace(self):
        self.write(planner(1, "first"), {"step_index": 2, "type": "USER_INPUT", "content": "go"}, planner(3, "second"))
        self.request(1)
        self.hook("Stop", fullyIdle=False)
        self.request(3)
        self.hook("Stop", fullyIdle=True)
        self.assertEqual(len({s["traceId"] for s in roots(self.flush())}), 2)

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

    def test_missing_response_cannot_read_another_turn(self):
        self.write(planner(1, "old answer"), {"step_index": 4, "type": "USER_INPUT"}, planner(5, "future answer"))
        self.request(3, prompt="current question")
        self.hook("Stop")
        self.assertTrue(self.flush())
        self.assertNotIn("old answer", self.sink.text())
        self.assertNotIn("future answer", self.sink.text())
