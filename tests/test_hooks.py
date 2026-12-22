"""The real hook, with each agent's map, on realistic payloads. Nothing secret may reach the state dir."""

from __future__ import annotations

import os
import shutil
import tempfile
import time
import unittest
from pathlib import Path

from payloads import adapter_turns, pi_turn
from support import HOOK, SECRETS, Sandbox, jq_sanitize, leaks, whole_leaks


def run(sb: Sandbox, adapter: str, steps, env: dict | None = None):
    results = []
    for event, payload in steps:
        result = sb.hook(adapter, event, payload, env=env)
        results.append(result)
    return results


class HookTests(unittest.TestCase):
    def setUp(self):
        self.sb = Sandbox()

    def tearDown(self):
        self.sb.cleanup()

    def test_tool_arguments_cannot_select_the_project_or_session(self):
        other = self.sb.home / "other"
        (other / ".judgment").mkdir(parents=True)
        (other / ".judgment/tracing.json").write_text('{"enabled":true,"capture":"full"}')
        payload = {"tool_input": {"cwd": str(other), "session_id": "wrong"}, "tool_name": "Read",
                   "tool_response": "private output", "tool_use_id": "call", "session_id": "real",
                   "cwd": str(self.sb.project), "turn_id": "t"}
        self.sb.set_tracing({"enabled": False})
        self.sb.hook("codex", "PostToolUse", payload)
        self.assertEqual(self.sb.inbox(), [])

        self.sb.set_tracing({"enabled": True, "capture": "metadata"})
        self.sb.hook("codex", "PostToolUse", payload)
        [event] = self.sb.inbox()
        self.assertEqual((event["capture"], event["session_id"]), ("metadata", "real"))
        self.assertNotIn("private output", self.sb.state_text())
        self.assertFalse((self.sb.state / "users/wrong").exists())

    def test_tool_workspace_does_not_drop_a_project_event(self):
        payload = {"tool_input": {"cwd": str(self.sb.home), "kind": "command", "name": "off"},
                   "tool_name": "Read", "tool_response": {"content": "ok"}, "tool_use_id": "call",
                   "session_id": "real", "cwd": str(self.sb.project), "prompt_id": "p"}
        self.sb.hook("claude", "PostToolUse", payload)
        [event] = self.sb.inbox()
        self.assertEqual((event["event"], event["session_id"]), ("tool", "real"))
        self.assertFalse((self.sb.state / "sessions/real").exists())

    def test_tool_fields_cannot_suppress_the_destination_or_user(self):
        for adapter, metadata in (("codex", {"export_fp": "nested"}), ("claude", {"redaction_error": True})):
            with self.subTest(adapter=adapter):
                payload = {"tool_input": metadata, "tool_name": "Read", "tool_response": "ok", "tool_use_id": "call",
                           "session_id": adapter, "turn_id": "t", "prompt_id": "p", "cwd": str(self.sb.project)}
                self.sb.hook(adapter, "PostToolUse", payload, env={"JUDGMENT_CUSTOMER_USER_ID": "tester"})
                [event] = [row for row in self.sb.inbox() if row["session_id"] == adapter]
                self.assertEqual(event["export_project"], "proj-test-1")
                self.assertEqual(event["customer_user_id"], "tester")

    def test_contained_assignment_finds_fit_the_hook_budget(self):
        text = "\n".join(f"SERVICE_{i}_API_KEY={SECRETS['stripe_key']['core']}{i}" for i in range(100))
        payload = {"v": 1, "harness": "pi", "event": "tool", "session_id": "dense-assignments", "turn_id": "t",
                   "cwd": str(self.sb.project), "tool_name": "bash", "tool_call_id": "c",
                   "tool_input": {"command": "make"}, "tool_output": text}
        result = self.sb.hook("pi", "", payload)
        self.assertEqual(result.returncode, 0, result.stderr)
        [event] = self.sb.inbox()
        self.assertNotIn("redaction_error", event)
        self.assertEqual(event["tool_output"], "\n".join(f"SERVICE_{i}_API_KEY=[REDACTED:secret_assignment]" for i in range(100)))
        self.assertEqual(event["redactions"], [{"rule": "secret_assignment", "field": "tool_output", "count": 100}])

    def test_hook_matches_single_pass_redaction(self):
        cfg = {"enabled": True, "redactPatterns": ["(?<=ab)aba"]}
        self.sb.set_tracing(cfg)
        for value in ("ordinary build output", "", SECRETS["github_token"]["core"], "ababa",
                      {"password": SECRETS["github_token"]["core"], "pending": [True, "ordinary"]}):
            with self.subTest(value=value):
                payload = {"v": 1, "harness": "pi", "event": "tool", "session_id": "prepare-parity", "turn_id": "t",
                           "cwd": str(self.sb.project), "tool_name": "bash", "tool_call_id": "c", "ts": 12345,
                           "tool_input": {"command": "make"}, "tool_output": value}
                expected = jq_sanitize([payload], cfg)[0]
                before = len(self.sb.inbox())
                result = self.sb.hook("pi", "", payload)
                self.assertEqual(result.returncode, 0, result.stderr)
                [stored] = self.sb.inbox()[before:]
                self.assertEqual(stored["capture"], "sanitized")
                for field in ("tool_output", "redactions", "redaction_error", "ts"):
                    self.assertEqual({field: stored[field]} if field in stored else {},
                                     {field: expected[field]} if field in expected else {})

    def test_non_string_secret_members_are_masked_by_every_hook(self):
        marker = "[REDACTED:secret_field]"
        for adapter, event in (("claude", "PostToolUse"), ("codex", "PostToolUse"), ("cursor", "postToolUse"), ("pi", "")):
            with self.subTest(adapter=adapter):
                payload = {"v": 1, "harness": "pi", "event": "tool", "session_id": "typed", "conversation_id": "typed",
                           "turn_id": "t", "cwd": str(self.sb.project), "tool_name": "custom", "tool_use_id": "c", "tool_call_id": "c",
                           "tool_input": {"password": 12345678, "token": [SECRETS["github_token"]["core"]], "secret": {"value": "private"}},
                           "tool_response": "ok", "tool_output": "ok"}
                if adapter == "claude":
                    payload.pop("conversation_id")
                before = len(self.sb.inbox())
                result = self.sb.hook(adapter, event, payload)
                self.assertEqual(result.returncode, 0, result.stderr)
                [stored] = self.sb.inbox()[before:]
                self.assertNotIn("redaction_error", stored)
                self.assertEqual(stored["tool_input"], {"password": marker, "token": marker, "secret": marker})
                self.assertEqual(stored["redactions"], [{"rule": "secret_field", "field": "tool_input", "count": 3}])

    def test_non_string_member_budget_failure_drops_text(self):
        for value, error in (({"password": [], "token": {}}, False),
                             ({"items": [{"password": n} for n in range(129)]}, True)):
            with self.subTest(error=error):
                payload = {"v": 1, "harness": "pi", "event": "tool", "session_id": "typed-budget", "turn_id": "t",
                           "cwd": str(self.sb.project), "tool_name": "custom", "tool_input": value, "tool_output": "private output"}
                before = len(self.sb.inbox())
                result = self.sb.hook("pi", "", payload)
                self.assertEqual(result.returncode, 0, result.stderr)
                [stored] = self.sb.inbox()[before:]
                self.assertEqual(bool(stored.get("redaction_error")), error)
                if error:
                    self.assertNotIn("tool_input", stored)
                    self.assertNotIn("tool_output", stored)
                else:
                    self.assertEqual(stored["tool_input"], {"password": "[REDACTED:secret_field]", "token": "[REDACTED:secret_field]"})

    def test_every_adapter_spools_no_secret(self):
        for adapter, steps in adapter_turns(str(self.sb.project)).items():
            with self.subTest(adapter=adapter):
                for result in run(self.sb, adapter, steps):
                    self.assertEqual(result.returncode, 0, result.stderr)
                    self.assertEqual(result.stderr, "")
        events = self.sb.inbox()
        self.assertEqual({event["harness"] for event in events}, {"claude-code", "codex", "cursor", "pi"})
        text = self.sb.state_text()
        self.assertEqual(whole_leaks(text), [])
        self.assertEqual(leaks(text, window=12, hashes=False), [])
        self.assertIn("[REDACTED:", text)
        for event in events:
            self.assertEqual(event["capture"], "sanitized")
            self.assertEqual(event["export_fp"] and len(event["export_fp"]), 32)
        # The hook leaves the audit to the sender, which counts the placeholders.
        from judgment_core import redact

        rules = {item["rule"] for event in events for item in redact.census(event)}
        for rule in ("openai_key", "github_token", "aws_access_key_id", "private_key", "jwt", "url_password", "secret_assignment", "env:JUDGMENT_API_KEY", "env:MY_CUSTOM_SERVICE_TOKEN"):
            self.assertIn(rule, rules)

    def test_ids_tokens_and_times_survive(self):
        steps = adapter_turns(str(self.sb.project))["pi"]
        run(self.sb, "pi", steps)
        events = self.sb.inbox()
        self.assertEqual([event["event"] for event in events], [payload["event"] for _, payload in steps])
        for (_, payload), event in zip(steps, events):
            for field in ("session_id", "turn_id", "ts", "start_ts", "end_ts", "usage", "tool_call_id", "model"):
                self.assertEqual(event.get(field), payload.get(field), field)

    def test_claude_child_prompt_cannot_change_session_tracing(self):
        payload = {"session_id": "s", "prompt_id": "p", "cwd": str(self.sb.project), "agent_id": "child", "prompt": "/judgment off"}
        self.sb.hook("claude", "UserPromptSubmit", payload)
        self.sb.hook("claude", "PostToolUse", {**payload, "tool_name": "Read", "tool_use_id": "r", "tool_response": "ok"})
        events = self.sb.inbox()
        self.assertEqual([(event["event"], event["agent_id"]) for event in events], [("subagent_prompt", "child"), ("tool", "child")])

    def test_claude_stop_failure_marks_the_turn_without_a_synthetic_model(self):
        from judgment_core.spans import build_request

        payload = {"session_id": "s", "prompt_id": "p", "cwd": str(self.sb.project)}
        self.sb.hook("claude", "UserPromptSubmit", {**payload, "prompt": "go"})
        self.sb.hook("claude", "StopFailure", {**payload, "error": "rate_limit"})
        events = [{**event, "model": "claude-sonnet-4-5"} for event in self.sb.inbox()]
        [root] = build_request(events).payload["resourceSpans"][0]["scopeSpans"][0]["spans"]
        self.assertEqual(root["status"]["code"], 2)

    def test_claude_failed_delivery_and_retry_have_separate_status(self):
        from judgment_core.spans import build_request

        payload = {"session_id": "s", "prompt_id": "p", "cwd": str(self.sb.project),
                   "agent_id": "sender", "tool_name": "SendMessage"}
        for target, success in (("name", False), ("id", True)):
            self.sb.hook("claude", "PostToolUse", {**payload, "tool_use_id": target,
                         "tool_input": {"to": target, "message": "17"}, "tool_response": {"success": success}})
        events = self.sb.inbox()
        self.assertEqual([(e["tool_call_id"], e["is_error"]) for e in events], [("name", True), ("id", False)])
        spans = build_request(events).payload["resourceSpans"][0]["scopeSpans"][0]["spans"]
        self.assertEqual([s.get("status") for s in spans if s["name"] == "SendMessage"], [{"code": 2}, None])
        self.assertNotIn("status", spans[-1])

    def test_claude_background_launch_does_not_close_the_child(self):
        from judgment_core.assemble import Fold

        payload = {"session_id": "session", "prompt_id": "p", "cwd": str(self.sb.project), "agent_id": "parent",
                   "tool_name": "Agent", "tool_use_id": "launch", "tool_input": {"prompt": "check", "subagent_type": "reviewer"},
                   "tool_response": {"agentId": "child", "status": "async_launched", "isAsync": True, "outputFile": "local-only"}}
        self.sb.hook("claude", "PostToolUse", payload)
        events = self.sb.inbox()
        self.assertEqual({e["event"] for e in events}, {"tool", "subagent_prompt"})
        launch = next(e for e in events if e["event"] == "tool")
        self.assertEqual((launch["agent_id"], launch["tool_call_id"], launch["tool_output"], launch.get("bind_agent")),
                         ("parent", "launch", "async_launched", "child"))
        task = next(e for e in events if e["event"] == "subagent_prompt")
        self.assertEqual((task["agent_id"], task["parent_agent_id"], task["prompt"]), ("child", "parent", "check"))
        self.assertNotIn("local-only", self.sb.state_text())

        # Task with async_launched status also binds the child and holds the turn when Stop precedes SubagentStart.
        self.sb.hook("claude", "UserPromptSubmit", {"session_id": "s2", "prompt_id": "p1", "cwd": str(self.sb.project), "prompt": "run task"})
        self.sb.hook("claude", "PostToolUse", {
            "session_id": "s2", "prompt_id": "p1", "cwd": str(self.sb.project),
            "tool_name": "Task", "tool_use_id": "task_call", "tool_input": {"prompt": "audit", "subagent_type": "worker"},
            "tool_response": {"agentId": "task_child", "status": "async_launched"},
        })
        self.sb.hook("claude", "Stop", {"session_id": "s2", "prompt_id": "p1", "cwd": str(self.sb.project), "last_assistant_message": "started"})
        fold = Fold()
        for item in [e for e in self.sb.inbox() if e["session_id"] == "s2"]:
            fold.step(item)
        self.assertTrue(fold.running("claude-code\ts2\tp1"))

    def test_claude_background_launch_without_child_id_does_not_bind_tool_use_id(self):
        from judgment_core.assemble import Fold

        for tool_name, response in (("Agent", {"isAsync": True}), ("Task", {"status": "async_launched", "isAsync": True})):
            with self.subTest(tool_name=tool_name):
                session = f"no-id-{tool_name}"
                self.sb.hook("claude", "UserPromptSubmit", {"session_id": session, "prompt_id": "p1", "cwd": str(self.sb.project), "prompt": "go"})
                self.sb.hook("claude", "PostToolUse", {
                    "session_id": session, "prompt_id": "p1", "cwd": str(self.sb.project),
                    "tool_name": tool_name, "tool_use_id": "call_only", "tool_input": {"prompt": "check"},
                    "tool_response": response,
                })
                self.sb.hook("claude", "Stop", {"session_id": session, "prompt_id": "p1", "cwd": str(self.sb.project), "last_assistant_message": "done"})
                events = [e for e in self.sb.inbox() if e["session_id"] == session]
                self.assertFalse(any(e.get("bind_agent") for e in events))
                self.assertFalse(any(e.get("agent_id") == "call_only" for e in events))
                fold = Fold()
                for item in events:
                    fold.step(item)
                self.assertFalse(fold.running(f"claude-code\t{session}\tp1"))

    def test_claude_summary_without_usage_is_not_a_model_call(self):
        payload = {"session_id": "session", "prompt_id": "p", "cwd": str(self.sb.project),
                   "tool_name": "Agent", "tool_use_id": "launch", "tool_input": {"prompt": "check"},
                   "tool_response": {"agentId": "child", "content": [{"type": "text", "text": "done"}]}}
        self.sb.hook("claude", "PostToolUse", payload)
        self.assertEqual({e["event"] for e in self.sb.inbox()}, {"tool", "subagent_end"})

    def test_codex_does_not_record_compaction_as_a_sampling_request(self):
        payload = {"session_id": "codex", "turn_id": "t", "cwd": str(self.sb.project), "kind": "compaction"}
        for event in ("PreModelRequest", "PostModelRequest"):
            self.sb.hook("codex", event, payload)
        self.assertEqual(self.sb.inbox(), [])

    def test_codex_reports_an_unsuccessful_attempt_and_its_response_id(self):
        payload = {"session_id": "codex", "turn_id": "t", "cwd": str(self.sb.project), "status": "failed",
                   "kind": "sampling", "response_id": "resp_1", "error": "request failed"}
        self.sb.hook("codex", "PostModelRequest", payload)
        [event] = self.sb.inbox()
        self.assertTrue(event["is_error"])
        self.assertEqual(event["response_id"], "resp_1")
        self.assertEqual(event["output"], "request failed")

    def test_cursor_permission_answer_is_unchanged(self):
        steps = dict(adapter_turns(str(self.sb.project))["cursor"])
        for tracing in ({"enabled": True}, {"enabled": True, "redactPatterns": ["(bad"]}, None):
            with self.subTest(tracing=tracing):
                if tracing is None:
                    (self.sb.project / ".judgment" / "tracing.json").write_text("{not json")
                else:
                    self.sb.set_tracing(tracing)
                result = self.sb.hook("cursor", "preToolUse", steps["preToolUse"])
                self.assertEqual((result.returncode, result.stdout), (0, '{"permission":"allow"}\n'))

    def test_invalid_user_regex_drops_text_not_the_event(self):
        self.sb.set_tracing({"enabled": True, "redactPatterns": ["(unclosed"]})
        for adapter, steps in adapter_turns(str(self.sb.project)).items():
            for result in run(self.sb, adapter, steps):
                    self.assertEqual(result.returncode, 0)
        events = self.sb.inbox()
        self.assertTrue(events)
        self.assertTrue(all(event.get("redaction_error") for event in events))
        self.assertEqual(whole_leaks(self.sb.state_text()), [])

    def test_invalid_custom_rules_fail_closed_without_a_command(self):
        for field in ("redactPatterns", "redactNames"):
            for prompt in ("private prompt marker", ""):
                with self.subTest(field=field, prompt=prompt):
                    self.sb.set_tracing({"enabled": True, field: ["("]})
                    before = len(self.sb.inbox())
                    result = self.sb.hook("codex", "UserPromptSubmit", {
                        "session_id": "invalid-custom", "turn_id": "t", "cwd": str(self.sb.project), "prompt": prompt})
                    self.assertEqual(result.returncode, 0, result.stderr)
                    [stored] = self.sb.inbox()[before:]
                    self.assertTrue(stored.get("redaction_error"))
                    self.assertNotIn("prompt", stored)

    def test_pi_raw_full_capture_keeps_raw_text(self):
        self.sb.set_tracing({"enabled": True, "capture": "full"})
        steps = pi_turn(str(self.sb.project), "pi-raw", "pi-raw:1", int(time.time() * 1000))
        run(self.sb, "pi", steps)
        events = self.sb.inbox()
        self.assertTrue(all(event["capture"] == "full" for event in events))
        self.assertIn(SECRETS["aws_access_key_id"]["core"], events[0]["prompt"])

    def test_pi_raw_without_jq_records_no_text(self):
        tools = Path(tempfile.mkdtemp(prefix="jt-nojq-"))
        try:
            for name in ("sh", "cat", "tr", "mkdir", "sha256sum", "python3", "setsid", "rm"):
                found = shutil.which(name)
                if found:
                    os.symlink(found, tools / name)
            workspace = self.sb.home / 'quoted "workspace"'
            workspace.mkdir()
            (workspace / ".judgment").mkdir()
            (workspace / ".judgment/tracing.json").write_text('{"enabled":true}')
            steps = pi_turn(str(workspace), "pi-nojq", "pi-nojq:1", 1794000000000)
            for _, payload in steps:
                result = self.sb.hook("pi", "", payload, env={"PATH": str(tools)})
                self.assertEqual(result.returncode, 0, result.stderr)
        finally:
            shutil.rmtree(tools)
        events = self.sb.inbox()
        self.assertEqual([event["event"] for event in events], [payload["event"] for _, payload in steps])
        for (_, payload), event in zip(steps, events):
            self.assertTrue(event["redaction_error"])
            self.assertEqual((event["session_id"], event["turn_id"], event["ts"]), (payload["session_id"], payload["turn_id"], payload["ts"]))
            for field in ("prompt", "output", "tool_input", "tool_output", "tool_calls"):
                self.assertNotIn(field, event)
        self.assertEqual(whole_leaks(self.sb.state_text()), [])

    def test_hook_never_sees_the_key_on_argv(self):
        text = Path(__file__).resolve().parent.parent.joinpath("core", "bin", "judgment-hook").read_text()
        self.assertNotIn("--arg key", text)
        self.assertNotIn('--arg api', text)


class NoJqFieldTests(unittest.TestCase):
    def test_pi_without_jq_writes_only_fields_never_redacted(self):
        """The hook's no-jq list of fields copied from a Pi payload: ids only, never a label the rules would redact."""
        import re

        from judgment_core import redact

        text = HOOK.read_text()
        fields = re.search(r"for field in ([a-z_ ]+); do\n    judgment_field \"\$payload\"", text).group(1).split()
        self.assertIn("tool_call_id", fields)
        for field in fields:
            cls = redact.field_class(field)
            self.assertTrue(cls["strip"] and not cls["redact"], field)


if __name__ == "__main__":
    unittest.main()
