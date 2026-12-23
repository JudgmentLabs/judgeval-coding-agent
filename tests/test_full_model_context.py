"""Each llm span carries exactly what the model saw: the whole history, nothing truncated."""

from __future__ import annotations

import hashlib
import json
import shutil
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "core"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

# First: it sets the flusher's grace period before the flusher is imported.
from test_customer_user_id import Collector, HookCase  # noqa: E402
from fake_sink import attrs  # noqa: E402
from judgment_core import claude_transcript, codex_transcript, flush, redact  # noqa: E402
from judgment_core.claude_transcript import enrich_claude_events  # noqa: E402
from judgment_core.codex_transcript import COMPACTION_PLACEHOLDER, enrich_codex_events, read_thread  # noqa: E402
from judgment_core.rows import records  # noqa: E402
from judgment_core.spans import build_request  # noqa: E402
from support import SECRETS  # noqa: E402

BIG = "x" * 200_000
GH = SECRETS["github_token"]["core"]
# 2026-01-01T00:00:00Z, when the transcripts below start.
T0 = 1_767_225_600_000
ENV = "API_KEY=hunter2"


def llm_spans(payload: dict) -> list[dict]:
    found = []
    for span in payload["resourceSpans"][0]["scopeSpans"][0]["spans"]:
        attrs = {item["key"]: next(iter(item["value"].values())) for item in span["attributes"]}
        if attrs.get("judgment.span_kind") == "llm":
            found.append(attrs)
    return found


def io(span: dict) -> tuple[list[dict], dict]:
    return json.loads(span["judgment.input"]), json.loads(span["judgment.output"])[0]


class Shared(unittest.TestCase):
    def tmpdir(self) -> Path:
        path = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, path, ignore_errors=True)
        return path

    def assert_appends(self, spans: list[dict]) -> None:
        """Each request's input is the previous input, its output, and what came after."""
        for before, after in zip(spans, spans[1:]):
            inputs, output = io(before)
            output = {key: value for key, value in output.items() if key != "finish_reason"}
            self.assertEqual(json.loads(after["judgment.input"])[: len(inputs) + 1], [*inputs, output])

    def assert_no_secrets(self, payload: dict) -> None:
        text = json.dumps(payload)
        for secret in ("gAAAA", "encrypted_content", "SIGNATURE", "signature", "[truncated]", "omitted]"):
            self.assertNotIn(secret, text)


class FallbackHistoryTest(HookCase, Shared):
    """Pi has no transcript. Earlier turns' messages are kept beside the turn and replayed whole."""

    def pi(self, session: str, turn: str, start: int, prompt: str) -> None:
        base = {"v": 1, "harness": "pi", "session_id": session, "turn_id": turn, "cwd": str(self.project)}
        records = [
            {"event": "turn_start", "prompt": prompt},
            {"event": "model", "model": "claude-sonnet-4-5", "output": "reading", "tool_calls": [{"id": f"{turn}-c", "name": "read", "arguments": {"path": "a"}}]},
            {"event": "tool", "tool_name": "read", "tool_call_id": f"{turn}-c", "tool_input": {"path": "a"}, "tool_output": BIG},
            {"event": "model", "model": "claude-sonnet-4-5", "output": f"done {turn}"},
            {"event": "turn_end", "output": f"done {turn}"},
        ]
        for offset, record in enumerate(records):
            ts = start + offset * 10
            self.hook({**base, **record, "start_ts": ts, "end_ts": ts + 5, "ts": ts + 5})

    def sent_llm(self) -> list[dict]:
        found = []
        for body in Collector.bodies:
            found.extend(llm_spans(body))
        return sorted(found, key=lambda span: len(span["judgment.input"]))

    def names(self) -> list[list[str]]:
        """The names of the spans in each request the server took."""
        return [[span["name"] for span in body["resourceSpans"][0]["scopeSpans"][0]["spans"]] for body in Collector.bodies]

    def test_earlier_turns_replay_whole(self) -> None:
        self.pi("s1", "t1", 1_000, "first")
        self.assertEqual(self.export(), 1)
        self.pi("s1", "t2", 2_000, "second")
        self.assertEqual(self.export(), 1)
        spans = self.sent_llm()
        self.assertEqual(len(spans), 4)
        self.assert_appends(spans)
        inputs, _ = io(spans[-1])
        results = [part["response"] for message in inputs for part in message["parts"] if part["type"] == "tool_call_response"]
        self.assertEqual(results, [BIG, BIG])
        self.assertEqual(inputs[0]["parts"][0]["content"], "first")
        for body in Collector.bodies:
            self.assert_no_secrets(body)

    def test_metadata_capture_keeps_no_messages(self) -> None:
        self.optin({"enabled": True, "capture": "metadata"})
        self.pi("s1", "t1", 1_000, "first")
        self.assertEqual(self.export(), 1)
        self.assertEqual(list((self.tmp / "state").rglob("*.messages.json")), [])
        self.assertNotIn("first", json.dumps(Collector.bodies))

    def test_a_request_the_server_refuses_as_too_large_does_not_hold_back_the_rest(self) -> None:
        huge = "y" * (flush.REQUEST_BYTES + 1)
        base = {"v": 1, "harness": "pi", "session_id": "s1", "turn_id": "t1", "cwd": str(self.project)}
        for offset, record in enumerate(
            [
                {"event": "turn_start", "prompt": "go"},
                {"event": "tool", "tool_name": "read", "tool_call_id": "c", "tool_input": {}, "tool_output": huge},
                {"event": "model", "model": "claude-sonnet-4-5", "output": "ok"},
                {"event": "turn_end", "output": "ok"},
            ]
        ):
            self.hook({**base, **record, "ts": 1_000 + offset})
        Collector.statuses = [413]
        self.assertEqual(self.export(), 1)
        self.assertIn("pi turn", [name for names in self.names() for name in names])

    def test_a_request_refused_as_too_large_is_split_and_every_span_still_sent(self) -> None:
        self.pi("s1", "t1", 1_000, "first")
        Collector.statuses = [413]  # the turn fits one request: the server refuses it once
        self.assertEqual(self.export(), 1)
        sent = self.names()
        self.assertEqual(len(sent), 2)
        self.assertEqual(sent[-1][-1], "pi turn")  # the root still goes last
        self.assertEqual(len(llm_spans(Collector.bodies[0])) + len(llm_spans(Collector.bodies[1])), 2)

    def test_a_turn_the_server_refuses_span_by_span_is_dropped_not_retried(self) -> None:
        self.pi("s1", "t1", 1_000, "first")
        Collector.statuses = [413] * 50
        self.assertEqual(self.export(), 0)
        self.assertEqual(Collector.bodies, [])
        self.assertIn("drop a turn: post status 413 for every span", (self.tmp / "state" / "flush.log").read_text())
        Collector.statuses = []
        self.assertEqual(self.export(), 0)
        self.assertEqual(Collector.bodies, [])

    def test_a_long_history_keeps_the_newest_turns_that_fit(self) -> None:
        with mock.patch.object(flush, "HISTORY_BYTES", 3 * len(BIG) // 2):  # one earlier turn (BIG once) fits, two do not
            for number, prompt in enumerate(("first", "second", "third"), 1):
                self.pi("s1", f"t{number}", number * 1_000, prompt)
                self.assertEqual(self.export(), 1)
        inputs, _ = io(self.sent_llm()[-1])
        self.assertEqual(inputs[0], {"role": "system", "parts": [{"type": "text", "content": "[1 earlier turns omitted]"}]})
        self.assertEqual(inputs[1]["parts"][0]["content"], "second")
        self.assertNotIn("first", [part.get("content") for message in inputs for part in message["parts"]])

    def test_a_turn_without_a_model_call_keeps_its_tools_and_answer(self) -> None:
        base = {"v": 1, "harness": "pi", "session_id": "s1", "turn_id": "t1", "cwd": str(self.project)}
        for offset, record in enumerate([
            {"event": "turn_start", "prompt": "first"},
            {"event": "tool", "tool_name": "read", "tool_call_id": "c", "tool_input": {"path": "a"}, "tool_output": "contents"},
            {"event": "turn_end", "output": "the answer"},
        ]):
            self.hook({**base, **record, "ts": 1_000 + offset * 10})
        self.assertEqual(self.export(), 1)
        self.pi("s1", "t2", 2_000, "second")
        self.assertEqual(self.export(), 1)
        inputs, _ = io(self.sent_llm()[0])
        self.assertEqual([message["role"] for message in inputs], ["user", "assistant", "tool", "assistant", "user"])
        self.assertEqual(inputs[2]["parts"][0]["response"], "contents")
        self.assertEqual(inputs[3], {"role": "assistant", "parts": [{"type": "text", "content": "the answer"}]})


def _at(second: int) -> str:
    return f"2026-01-01T00:00:{second:02d}.000Z"


def _jsonl(path: Path, rows: list[dict], *, spaced: bool = False) -> Path:
    """The harnesses write compact JSON. Spaced JSON reads the same."""
    separators = (", ", ": ") if spaced else (",", ":")
    path.write_text("".join(json.dumps(row, separators=separators) + "\n" for row in rows))
    return path


def _row(kind: str, payload: dict, second: int) -> dict:
    return {"timestamp": _at(second), "type": kind, "payload": payload}


def _item(payload: dict, second: int) -> dict:
    return _row("response_item", payload, second)


def _text(role: str, text: str) -> dict:
    kind = "output_text" if role == "assistant" else "input_text"
    return {"type": "message", "role": role, "content": [{"type": kind, "text": text}]}


def _usage(total: int) -> dict:
    last = {"input_tokens": 10, "cached_input_tokens": 0, "output_tokens": 5, "total_tokens": 15}
    return {"type": "token_count", "info": {"total_token_usage": {"total_tokens": total}, "last_token_usage": last}}


RECORD = {"usage": {"input_tokens": 10, "output_tokens": 5}}
META = {"timestamp": _at(0), "type": "session_meta", "payload": {"id": "s1", "base_instructions": {"text": "You are Codex."}}}


def _opens(turn: str, second: int) -> list[dict]:
    return [_row("event_msg", {"type": "task_started", "turn_id": turn}, second), _row("turn_context", {"turn_id": turn, "model": "gpt-5"}, second)]


def _call(call_id: str, cmd: str, second: int) -> dict:
    return _item({"type": "function_call", "name": "shell", "arguments": json.dumps({"cmd": cmd}), "call_id": call_id}, second)


def _call_output(call_id: str, output: str, second: int) -> dict:
    return _item({"type": "function_call_output", "call_id": call_id, "output": output}, second)


def _closes(turn: str, second: int) -> dict:
    return _row("event_msg", {"type": "task_complete", "turn_id": turn}, second)


def _prompt(uuid: str, prompt_id: str, text: str, second: int) -> dict:
    return {"type": "user", "uuid": uuid, "promptId": prompt_id, "timestamp": _at(second), "message": {"role": "user", "content": text}}


def _result(uuid: str, prompt_id: str, call_id: str, content: str, second: int) -> dict:
    message = {"role": "user", "content": [{"type": "tool_result", "tool_use_id": call_id, "content": content}]}
    return {"type": "user", "uuid": uuid, "promptId": prompt_id, "timestamp": _at(second), "message": message, "toolUseResult": {}}


def _assistant(uuid: str, request: str, block: dict, stop: str, second: int) -> dict:
    return {
        "type": "assistant",
        "uuid": uuid,
        "requestId": request,
        "requestRef": request,
        "timestamp": _at(second),
        "message": {"id": f"msg_{request}", "role": "assistant", "model": "claude-sonnet-4-5", "content": [block], "stop_reason": stop, "usage": {"input_tokens": 10, "output_tokens": 5}},
    }


class CodexTest(Shared):
    def rollout(self) -> Path:
        tools = {
            "type": "additional_tools",
            "role": "developer",
            "tools": [
                {
                    "type": "namespace",
                    "name": "functions",
                    "tools": [
                        {"type": "function", "name": "shell", "description": "Run a command", "strict": False, "parameters": {"type": "object"}},
                        {"type": "custom", "name": "apply_patch", "description": "Patch files", "format": {"type": "grammar"}},
                    ],
                }
            ],
        }
        record = {"usage": {"input_tokens": 10, "output_tokens": 5}}
        # Codex puts the encrypted summary first and keeps the user messages after it.
        compacted = {
            "message": "",
            "replacement_history": [
                {"type": "compaction", "encrypted_content": "gAAAAsummary"},
                _text("user", "first"),
                _text("user", "second"),
            ],
        }
        rows = [
            {"timestamp": "2026-01-01T00:00:00.000Z", "type": "session_meta", "payload": {"id": "s1", "base_instructions": {"text": "You are Codex."}}},
            _row("event_msg", {"type": "task_started", "turn_id": "t1"}, 1),
            _row("turn_context", {"turn_id": "t1", "model": "gpt-5"}, 1),
            _item(tools, 1),
            _item(_text("developer", "Follow the skills."), 1),
            _item(_text("user", "<environment_context>cwd</environment_context>"), 1),
            _item(_text("user", "first"), 1),
            _item({"type": "reasoning", "summary": [{"type": "summary_text", "text": "Look at the file."}], "encrypted_content": "gAAAAsecret"}, 2),
            _item({"type": "reasoning", "summary": [], "encrypted_content": "gAAAAsecret"}, 2),
            _item({"type": "function_call", "name": "shell", "arguments": json.dumps({"cmd": "cat a"}), "call_id": "c1"}, 2),
            _row("token_usage_record", record, 3),
            _item({"type": "function_call_output", "call_id": "c1", "output": BIG}, 3),
            _row("event_msg", _usage(15), 3),
            _item(_text("assistant", "done first"), 4),
            _row("token_usage_record", record, 4),
            _row("event_msg", _usage(30), 4),
            _row("event_msg", {"type": "task_complete", "turn_id": "t1"}, 4),
            _row("event_msg", {"type": "task_started", "turn_id": "t2"}, 5),
            _row("turn_context", {"turn_id": "t2", "model": "gpt-5"}, 5),
            _item(_text("user", "second"), 5),
            _item({"type": "function_call", "name": "shell", "arguments": json.dumps({"cmd": "ls"}), "call_id": "c2"}, 6),
            _row("token_usage_record", record, 6),
            _item({"type": "function_call_output", "call_id": "c2", "output": "a"}, 6),
            _row("event_msg", _usage(45), 6),
            # The context filled up mid-turn. The model's history restarts from the compacted copy.
            _row("token_usage_record", record, 7),
            _row("compacted", compacted, 7),
            _row("event_msg", _usage(45), 7),  # repeats the total: no request behind it
            _item(_text("assistant", "still second"), 8),
            _row("token_usage_record", record, 8),
            _row("event_msg", _usage(60), 8),
            _row("token_usage_record", record, 9),
            _row("compacted", compacted, 9),
            _row("event_msg", _usage(60), 9),
            _item(_text("assistant", "done second"), 10),
            _row("token_usage_record", record, 10),
            _row("event_msg", _usage(75), 10),
            _row("event_msg", {"type": "task_complete", "turn_id": "t2"}, 10),
        ]
        return _jsonl(self.tmpdir() / "rollout.jsonl", rows)

    def turn(self, path: Path, turn: str, prompt: str) -> dict:
        events = [
            {"v": 1, "harness": "codex", "event": "turn_start", "session_id": "s1", "turn_id": turn, "prompt": prompt, "transcript_path": str(path), "ts": 1},
            {"v": 1, "harness": "codex", "event": "turn_end", "session_id": "s1", "turn_id": turn, "ts": 2},
        ]
        result = build_request(enrich_codex_events(events, attempts=1))
        assert result is not None
        self.assertIsNone(result.messages)  # read from the rollout, not kept beside the turn
        return result.payload

    def test_inputs_are_the_rollout_history(self) -> None:
        path = self.rollout()
        first = llm_spans(self.turn(path, "t1", "first"))
        self.assertEqual(len(first), 2)
        self.assert_appends(first)
        inputs, output = io(first[0])
        self.assertEqual([message["role"] for message in inputs], ["system", "user", "user"])
        self.assertEqual(output["parts"][0], {"type": "reasoning", "content": "Look at the file."})
        self.assertEqual(len(output["parts"]), 2)  # the empty summary adds nothing
        self.assertNotIn("finish_reason", output)
        self.assertEqual(json.loads(first[0]["gen_ai.system_instructions"]), [{"type": "text", "content": "You are Codex."}])
        self.assertEqual(
            json.loads(first[0]["gen_ai.tool.definitions"]),
            [
                {"type": "function", "name": "shell", "description": "Run a command", "inputSchema": {"type": "object"}, "strict": False},
                {"type": "provider", "id": "openai.custom", "name": "apply_patch", "args": {"description": "Patch files", "format": {"type": "grammar"}}},
            ],
        )
        self.assertEqual(io(first[1])[0][-1]["parts"][0]["response"], BIG)

        second = llm_spans(self.turn(path, "t2", "second"))
        self.assertEqual(len(second), 3)  # the repeated totals after the compactions are not requests
        before, _ = io(second[0])
        self.assertEqual(before[: len(io(first[1])[0]) + 1], [*io(first[1])[0], io(first[1])[1]])
        # Each compaction restarts the history with one placeholder where the encrypted summary was.
        for span in second[1:]:
            after, _ = io(span)
            self.assertEqual(after, [{"role": "user", "parts": [{"type": "text", "content": text}]} for text in (COMPACTION_PLACEHOLDER, "first", "second")])
        self.assert_no_secrets({"spans": first + second})

    def test_each_response_keeps_its_model_without_a_final_token_count(self) -> None:
        rows = [
            META, *_opens("t1", 1), _item(_text("user", "go"), 1), _call("c", "pwd", 2),
            _row("token_usage_record", {**RECORD, "response_id": "resp_1", "model": "first"}, 2),
            _call_output("c", "here", 3), _row("event_msg", _usage(15), 3),
            _item(_text("assistant", "done"), 4),
            _row("token_usage_record", {**RECORD, "response_id": "resp_2", "model": "second"}, 4),
            _closes("t1", 4),
        ]
        spans = llm_spans(self.turn(_jsonl(self.tmpdir() / "rollout.jsonl", rows), "t1", "go"))
        self.assertEqual([(s["gen_ai.response.id"], s["gen_ai.response.model"]) for s in spans],
                         [("resp_1", "first"), ("resp_2", "second")])
        self.assert_appends(spans)
        self.assertEqual(io(spans[1])[0][-1]["parts"][0]["response"], "here")

    def test_unknown_turn_never_reads_the_last_turn(self) -> None:
        self.assertEqual(read_thread(self.rollout(), turn_id="missing", prompt="second")["steps"], [])

    def test_partial_rollout_keeps_a_failed_attempt_and_an_unlogged_response(self) -> None:
        rows = [META, *_opens("t1", 1), _item(_text("user", "go"), 1), _call("c", "pwd", 2),
                _row("token_usage_record", {**RECORD, "response_id": "resp_1"}, 2), _call_output("c", "here", 3)]
        path = _jsonl(self.tmpdir() / "rollout.jsonl", rows)
        base = {"harness": "codex", "session_id": "s1", "turn_id": "t1", "transcript_path": str(path), "model": "gpt-5"}
        events = enrich_codex_events([
            {**base, "event": "turn_start", "prompt": "go", "ts": T0 + 1000},
            {**base, "event": "model", "response_id": "resp_1", "ts": T0 + 2000},
            {**base, "event": "model", "is_error": True, "output": "retry later", "ts": T0 + 4000},
            {**base, "event": "model", "response_id": "resp_2", "usage": RECORD["usage"], "ts": T0 + 5000},
            {**base, "event": "turn_end", "output": "done", "ts": T0 + 6000},
        ], attempts=1)
        models = [event for event in events if event["event"] == "model"]
        self.assertEqual([event.get("response_id") for event in models], ["resp_1", None, "resp_2"])
        spans = llm_spans(build_request(events).payload)
        self.assertIn("retry later", spans[1]["judgment.output"])
        self.assertIn("here", spans[1]["judgment.input"])
        self.assertIn("here", spans[2]["judgment.input"])
        self.assertNotIn("retry later", spans[2]["judgment.input"])
        self.assertIn("done", spans[2]["judgment.output"])

    def test_a_late_rollout_updates_the_same_response(self) -> None:
        path = _jsonl(self.tmpdir() / "rollout.jsonl", [META])
        base = {"harness": "codex", "session_id": "s1", "turn_id": "t1", "transcript_path": str(path), "model": "gpt-5"}
        events = [
            {**base, "event": "turn_start", "prompt": "go", "ts": T0 + 1000},
            {**base, "event": "model", "response_id": "resp_ok", "usage": RECORD["usage"], "ts": T0 + 2070},
            {**base, "event": "turn_end", "output": "done", "ts": T0 + 2120},
        ]
        def span():
            turn = build_request(enrich_codex_events(events, attempts=1))
            return turn.payload["resourceSpans"][0]["scopeSpans"][0]["spans"][0]

        before = span()
        _jsonl(path, [META, *_opens("t1", 1), _item(_text("user", "go"), 1), _item(_text("assistant", "done"), 2),
                      _row("token_usage_record", {**RECORD, "response_id": "resp_ok"}, 2), _closes("t1", 2)])
        self.assertEqual(before["spanId"], span()["spanId"])

    def test_a_failed_hook_with_a_matching_rollout_is_one_request(self) -> None:
        path = _jsonl(self.tmpdir() / "rollout.jsonl", [
            META, *_opens("t1", 1), _item(_text("user", "go"), 1), _item(_text("assistant", "partial"), 2),
            _row("token_usage_record", {**RECORD, "response_id": "resp_failed"}, 2), _closes("t1", 2)])
        base = {"harness": "codex", "session_id": "s1", "turn_id": "t1", "transcript_path": str(path), "model": "gpt-5"}
        events = enrich_codex_events([
            {**base, "event": "turn_start", "prompt": "go", "ts": T0 + 1000},
            {**base, "event": "model", "response_id": "resp_failed", "is_error": True, "ts": T0 + 2100},
        ], attempts=1)
        [only] = [e for e in events if e["event"] == "model"]
        self.assertTrue(only["is_error"])
        self.assertEqual(only["output"], "partial")

    def test_child_tool_id_cannot_suppress_the_parent_execution(self) -> None:
        rows = [META, *_opens("t1", 1), _item(_text("user", "go"), 1), _call("same", "pwd", 2),
                _row("token_usage_record", RECORD, 2), _call_output("same", "here", 3), _closes("t1", 4)]
        path = _jsonl(self.tmpdir() / "rollout.jsonl", rows)
        base = {"harness": "codex", "session_id": "s1", "turn_id": "t1", "transcript_path": str(path)}
        events = enrich_codex_events([
            {**base, "event": "turn_start", "prompt": "go", "ts": T0 + 1000},
            {**base, "event": "tool", "agent_id": "worker", "tool_call_id": "same", "tool_output": "there"},
        ], attempts=1)
        self.assertEqual({e.get("agent_id", ""): e["tool_output"] for e in events if e["event"] == "tool"},
                         {"": "here", "worker": "there"})

    def test_resumed_child_uses_the_root_turn_for_replay(self) -> None:
        rows = [META]
        for task, root, second in (("first", "p1", 1), ("again", "p2", 5)):
            rows.extend([
                _row("event_msg", {"type": "task_started", "turn_id": task, "root_turn_id": root}, second),
                _row("turn_context", {"turn_id": task, "model": "gpt-5"}, second),
                _item({"type": "agent_message", "content": "NEW_TASK " + task}, second),
                _item(_text("assistant", task + " reply"), second + 1),
                _row("token_usage_record", RECORD, second + 1), _closes(task, second + 2),
            ])
        thread = read_thread(_jsonl(self.tmpdir() / "child.jsonl", rows), root_turn_id="p2")
        self.assertEqual(thread["replay_turns"], ["p1"])
        self.assertIn("first reply", json.dumps(thread["steps"][0]["input"]))

    def test_a_failed_turn_without_a_rollout_reply_keeps_its_input_and_hook_times(self) -> None:
        rows = [META, *_opens("t1", 1), _item(_text("user", "prior"), 1),
                _item(_text("assistant", "prior reply"), 2), _row("token_usage_record", RECORD, 2), _closes("t1", 2),
                *_opens("t2", 3), _item(_text("user", "next"), 3), _closes("t2", 6)]
        path = _jsonl(self.tmpdir() / "rollout.jsonl", rows)
        base = {"harness": "codex", "session_id": "s", "turn_id": "t2", "transcript_path": str(path)}
        events = enrich_codex_events([
            {**base, "event": "turn_start", "prompt": "next", "ts": T0 + 3000},
            {**base, "event": "model_start", "ts": T0 + 4000},
            {**base, "event": "model", "is_error": True, "output": "failure", "ts": T0 + 5000},
        ], attempts=1)
        self.assertEqual([e["event"] for e in events], ["turn_start", "model_start", "model"])
        self.assertEqual(events[1]["ts"], T0 + 4000)
        failed = events[2]
        self.assertEqual(failed["ts"], T0 + 5000)
        self.assertEqual(failed["replay_turns"], ["t1"])
        self.assertEqual(failed["system_instructions"], "You are Codex.")
        self.assertIn("prior reply", json.dumps(failed["input_messages"]))
        blocked = flush._replayable({}, "codex\ts\tt2", "project", [failed])
        self.assertNotIn("prior reply", json.dumps(blocked))

    def test_a_retry_keeps_prior_history_and_skips_a_compaction_hook(self) -> None:
        rows = [META, *_opens("t1", 1), _item(_text("user", "prior"), 1),
                _item(_text("assistant", "earlier reply"), 2), _row("token_usage_record", RECORD, 2), _closes("t1", 2),
                *_opens("t2", 3), _item(_text("user", "next"), 3), _call("c", "pwd", 4),
                _row("token_usage_record", {**RECORD, "response_id": "tool"}, 4), _call_output("c", "here", 5),
                _row("token_usage_record", {**RECORD, "response_id": "compact"}, 6),
                _row("compacted", {"replacement_history": [_text("user", "prior"), _text("assistant", "earlier reply"),
                                                            _text("user", "next")]}, 6),
                _item(_text("assistant", "done"), 8), _row("token_usage_record", {**RECORD, "response_id": "ok"}, 8)]
        path = _jsonl(self.tmpdir() / "rollout.jsonl", rows)
        base = {"harness": "codex", "session_id": "s", "turn_id": "t2", "transcript_path": str(path)}
        events = enrich_codex_events([
            {**base, "event": "turn_start", "prompt": "next", "ts": T0 + 3000},
            {**base, "event": "model", "response_id": "compact", "ts": T0 + 6000},
            {**base, "event": "model", "is_error": True, "output": "retry", "ts": T0 + 7000},
        ], attempts=1)
        calls = [e for e in events if e["event"] == "model"]
        self.assertEqual([e.get("response_id") for e in calls], ["tool", None, "ok"])
        self.assertEqual(calls[1]["input_messages"], calls[2]["input_messages"])
        self.assertEqual(calls[1]["replay_turns"], ["t1"])
        self.assertIn("earlier reply", json.dumps(calls[1]["input_messages"]))
        blocked = flush._replayable({}, "codex\ts\tt2", "project", calls)
        self.assertNotIn("earlier reply", json.dumps(blocked))

    def test_only_the_identified_child_rollout_can_supply_history(self) -> None:
        from judgment_core.codex_transcript import _child_path

        directory = self.tmpdir()
        parent = _jsonl(directory / "rollout-main.jsonl", [META])
        foreign = _jsonl(directory / "rollout-other-child.jsonl", [META])
        for agent in ("*", "../*", "child", "[a-z]*", "main"):
            self.assertIsNone(_child_path([{"session_id": "s1", "agent_id": agent}], agent, parent))
        mismatch = {"session_id": "s1", "agent_id": "child", "agent_transcript_path": str(foreign)}
        self.assertIsNone(_child_path([mismatch], "child", parent))
        own = _row("session_meta", {"id": "child", "session_id": "s1"}, 0)
        path = _jsonl(directory / "rollout-today-child.jsonl", [own])
        hook = {"session_id": "s1", "agent_id": "child"}
        self.assertEqual(_child_path([hook], "child", parent), path)
        self.assertIsNone(_child_path([{**hook, "session_id": "unrelated"}], "child", parent))
        _jsonl(directory / "rollout-duplicate-child.jsonl", [own])
        self.assertIsNone(_child_path([hook], "child", parent))
        self.assertEqual(_child_path([{**hook, "transcript_path": str(path)}], "child", parent), path)

    def test_an_unrelated_child_turn_never_falls_back_to_another_root(self) -> None:
        rows = [META, _row("event_msg", {"type": "task_started", "turn_id": "child", "root_turn_id": "other"}, 1),
                _item(_text("user", "private task"), 1), _item(_text("assistant", "private reply"), 2),
                _row("token_usage_record", RECORD, 2)]
        path = _jsonl(self.tmpdir() / "child.jsonl", rows)
        self.assertEqual(read_thread(path, root_turn_id="expected")["steps"], [])

    def test_unmarked_history_cannot_supply_an_identified_turn(self) -> None:
        rows = [META, _item(_text("user", "private task"), 1), _item(_text("assistant", "private reply"), 2),
                _row("token_usage_record", RECORD, 2)]
        path = _jsonl(self.tmpdir() / "rollout.jsonl", rows)
        self.assertEqual(read_thread(path, turn_id="new")["steps"], [])
        self.assertEqual(read_thread(path, root_turn_id="new")["steps"], [])
        self.assertEqual(read_thread(path, prompt="other")["steps"], [])
        self.assertEqual(len(read_thread(path, prompt="private task")["steps"]), 1)
        _jsonl(path, rows + [*_opens("new", 3), _item(_text("user", "go"), 3),
                             _item(_text("assistant", "ok"), 4), _row("token_usage_record", RECORD, 4)])
        self.assertEqual(read_thread(path, turn_id="new")["replay_turns"], ["?"])

    def test_child_replays_the_aborted_launch_only_in_its_input(self) -> None:
        spawn = {"parent_thread_id": "root", "agent_path": "/root/second"}
        meta = _row("session_meta", {"id": "second", "source": {"subagent": {"thread_spawn": spawn}}}, 0)
        launch = {"type": "function_call", "name": "spawn_agent", "arguments": "{}"}
        rows = [
            meta, *_opens("root-turn", 1),
            _item({**launch, "call_id": "first"}, 1), _call_output("first", "started", 1),
            _item({**launch, "call_id": "second"}, 2),
            _row("event_msg", {"type": "turn_aborted", "turn_id": "root-turn", "reason": "interrupted"}, 2),
            _item(_text("developer", "You are the second child."), 2),
            _row("event_msg", {"type": "task_started", "turn_id": "child", "root_turn_id": "root-turn"}, 3),
            _item({"type": "agent_message", "content": "NEW_TASK check"}, 3),
            _item(_text("assistant", "done"), 4), _row("token_usage_record", RECORD, 4),
        ]
        path = _jsonl(self.tmpdir() / "child.jsonl", rows)
        [request] = read_thread(path, root_turn_id="root-turn")["steps"]
        self.assertEqual([m["role"] for m in request["input"]], ["assistant", "tool", "assistant", "tool", "system", "user"])
        self.assertEqual([(m["parts"][0]["id"], m["parts"][0]["response"]) for m in request["input"] if m["role"] == "tool"],
                         [("first", "started"), ("second", "aborted")])
        self.assertEqual(request["tool_calls"], [])
        self.assertEqual(request["tool_results"], [])

    def test_a_grandchild_inherits_launch_history_without_executing_the_launch(self) -> None:
        spawn = {"parent_thread_id": "middle", "agent_path": "/root/middle/leaf"}
        meta = {"id": "leaf", "source": {"subagent": {"thread_spawn": spawn}}, "subagent_history_start_ordinal": 30}
        rows = [
            _row("session_meta", meta, 0),
            _row("event_msg", {"type": "task_started", "turn_id": "middle-turn", "root_turn_id": "root"}, 1),
            _item({"type": "agent_message", "content": "NEW_TASK delegate"}, 1),
            _item({"type": "function_call", "name": "spawn_agent", "arguments": "{}", "call_id": "launch"}, 2),
            _row("event_msg", {"type": "turn_aborted", "turn_id": "middle-turn"}, 2),
            _row("event_msg", {"type": "task_started", "turn_id": "leaf-turn", "root_turn_id": "root"}, 3),
            _item({"type": "agent_message", "content": "NEW_TASK calculate"}, 3),
            _item(_text("assistant", "24"), 4),
            _row("token_usage_record", {**RECORD, "response_id": "leaf-answer"}, 4),
        ]
        for ordinal, row in enumerate(rows, 25):
            row["ordinal"] = ordinal
        path = _jsonl(self.tmpdir() / "leaf.jsonl", rows)
        leaf = read_thread(path, root_turn_id="root")
        self.assertEqual(leaf["task"], "NEW_TASK calculate")
        [request] = leaf["steps"]
        self.assertEqual(request["tool_calls"], [])
        self.assertEqual([m["parts"][0]["id"] for m in request["input"] if m["role"] == "tool"], ["launch"])
        self.assertIn("NEW_TASK calculate", json.dumps(request["input"]))

    def test_follow_up_keeps_the_childs_mail_without_counting_parent_work(self) -> None:
        spawn = {"parent_thread_id": "middle", "agent_path": "/root/middle/leaf"}
        meta = _row("session_meta", {"id": "leaf", "source": {"subagent": {"thread_spawn": spawn}}}, 0)
        rows = [meta, *_opens("t1", 1), _item(_text("user", "parent task"), 1),
                _item(_text("assistant", "parent response"), 2), _row("token_usage_record", RECORD, 2)]
        for i, task in enumerate(("first", "second"), 1):
            rows += [
                _row("event_msg", {"type": "task_started", "turn_id": task, "root_turn_id": "t1"}, 3 * i),
                _item({"type": "agent_message", "content": [{"type": "input_text", "text": "NEW_TASK " + task},
                                                           {"type": "encrypted_content", "encrypted_content": "gAAAAprivate"}]}, 3 * i),
                _item(_text("assistant", "reply " + task), 3 * i + 1),
                _row("token_usage_record", {**RECORD, "response_id": "resp_" + task}, 3 * i + 1),
                _closes(task, 3 * i + 1),
            ]
        child = _jsonl(self.tmpdir() / "child.jsonl", rows)
        base = {"harness": "codex", "session_id": "root", "turn_id": "t1", "ts": T0}
        enriched = enrich_codex_events([
            {**base, "event": "turn_start", "prompt": "parent task"},
            {**base, "event": "subagent_start", "agent_id": "middle", "prompt": "delegate"},
            {**base, "event": "subagent_start", "agent_id": "leaf", "agent_transcript_path": str(child)},
        ], attempts=1)
        payload = build_request(enriched).payload
        spans = llm_spans(payload)
        self.assertEqual(len(spans), 2)
        self.assertIn("NEW_TASK second[encrypted]", spans[1]["judgment.input"])
        self.assertNotIn("gAAAAprivate", json.dumps(payload))
        self.assert_appends(spans)
        agents = [attrs(s) for s in payload["resourceSpans"][0]["scopeSpans"][0]["spans"]]
        self.assertEqual(next(a for a in agents if a.get("judgment.agent_id") == "leaf")["judgment.parent_agent_id"], "middle")

    def test_without_usage_records_a_request_keeps_its_reasoning(self) -> None:
        """Only token_count rows: the tool output ends the request's output before its usage arrives."""
        rows = [
            META,
            *_opens("t1", 1),
            _item(_text("user", "go"), 1),
            _item({"type": "reasoning", "summary": [{"type": "summary_text", "text": "Look at the file."}], "encrypted_content": "gAAAAsecret"}, 2),
            _call("c1", "cat a", 2),
            _call_output("c1", "a", 3),
            _row("event_msg", _usage(15), 3),
            _item(_text("assistant", "done"), 4),
            _row("event_msg", _usage(30), 4),
            _closes("t1", 4),
        ]
        spans = llm_spans(self.turn(_jsonl(self.tmpdir() / "rollout.jsonl", rows), "t1", "go"))
        self.assertEqual(len(spans), 2)
        self.assert_appends(spans)
        _, output = io(spans[0])
        self.assertEqual(output["parts"][0], {"type": "reasoning", "content": "Look at the file."})
        self.assertEqual(output["parts"][1]["type"], "tool_call")
        self.assert_no_secrets({"spans": spans})

    def test_a_compaction_request_is_no_span(self) -> None:
        """Only token_usage_record rows: the compaction's request has one too, and adds nothing to the history."""
        compacted = {"message": "", "replacement_history": [{"type": "compaction", "encrypted_content": "gAAAAsummary"}, _text("user", "go")]}
        rows = [
            META,
            *_opens("t1", 1),
            _item(_text("user", "go"), 1),
            _call("c1", "cat a", 2),
            _row("token_usage_record", RECORD, 2),
            _call_output("c1", "a", 3),
            _row("token_usage_record", RECORD, 4),
            _row("compacted", compacted, 4),
            _item(_text("assistant", "done"), 5),
            _row("token_usage_record", RECORD, 5),
            _closes("t1", 5),
        ]
        spans = llm_spans(self.turn(_jsonl(self.tmpdir() / "rollout.jsonl", rows), "t1", "go"))
        self.assertEqual(len(spans), 2)
        self.assertEqual(io(spans[1])[0], [{"role": "user", "parts": [{"type": "text", "content": text}]} for text in (COMPACTION_PLACEHOLDER, "go")])
        self.assertEqual(io(spans[1])[1]["parts"], [{"type": "text", "content": "done"}])


def _sha(message: dict) -> str:
    return hashlib.sha256(json.dumps(message, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


class ClaudeTest(Shared):
    def transcript(self, *, logged: bool, answered: bool = True, lost: bool = False) -> Path:
        """One turn: a Read, then the answer. Without ``answered``, the answer's text row is not written yet."""
        prompt = {"role": "user", "content": "add a test"}
        sent_prompt = {"role": "user", "content": [{"type": "text", "text": "<system-reminder>env</system-reminder>"}, {"type": "text", "text": "add a test"}]}
        call = {"type": "tool_use", "id": "toolu_1", "name": "Read", "input": {"file": "a"}}
        reply = {"role": "assistant", "content": [{"type": "thinking", "thinking": "Read it first.", "signature": "SIGNATURE"}, call]}
        result = {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "toolu_1", "content": BIG}]}
        rows = [
            {"type": "user", "uuid": "u1", "promptId": "p1", "timestamp": _at(1), "message": prompt},
            _assistant("a1", "r1", {"type": "thinking", "thinking": "Read it first.", "signature": "SIGNATURE"}, "tool_use", 2),
            # The transcript adds the call's default arguments. The request replays what the model wrote.
            _assistant("a2", "r1", {**call, "input": {"file": "a", "limit": None}}, "tool_use", 2),
            {"type": "user", "uuid": "u2", "promptId": "p1", "timestamp": _at(3), "message": result, "toolUseResult": {}},
            _assistant("a3", "r2", {"type": "thinking", "thinking": "", "signature": "SIGNATURE"}, "end_turn", 4),
        ]
        if answered:
            rows.append(_assistant("a4", "r2", {"type": "text", "text": "added"}, "end_turn", 4))
        if logged:
            # The system prompt as one string: Claude Code sends it as a string or as text blocks.
            shape = {"system": "You are Claude Code.", "tools": [{"name": "Read", "description": "Read a file", "input_schema": {"type": "object"}}]}
            rows[:0] = [
                {"type": "api-request-shape", "shapeHash": "h", "shape": shape},
                {"type": "api-request-blob", "hash": _sha(sent_prompt), "message": sent_prompt},
                {"type": "api-request", "id": "r1", "shapeHash": "h", "keep": 0, "tail": [_sha(sent_prompt)]},
                {"type": "api-request-blob", "hash": _sha(reply), "message": reply},
                # The tool result is a transcript row, so Claude Code logs no blob for it: the request names the row's hash.
                # With ``lost``, the request names a message nothing holds.
                {"type": "api-request", "id": "r2", "shapeHash": "h", "base": "r1", "keep": 1, "tail": [_sha(reply), "gone" if lost else _sha(result)]},
            ]
        return _jsonl(self.tmpdir() / "session.jsonl", rows)

    def events(self, path: Path) -> list[dict]:
        base = {"v": 1, "harness": "claude-code", "session_id": "s1", "turn_id": "p1", "transcript_path": str(path)}
        return enrich_claude_events([{**base, "event": "turn_start", "prompt": "add a test", "ts": T0 + 1_000}, {**base, "event": "turn_end", "output": "added", "ts": T0 + 4_000}], attempts=1)

    def spans(self, path: Path, events: list[dict] | None = None) -> list[dict]:
        result = build_request(events or self.events(path))
        assert result is not None
        self.assert_no_secrets(result.payload)
        return llm_spans(result.payload)

    def test_logged_requests_are_replayed_exactly(self) -> None:
        spans = self.spans(self.transcript(logged=True))
        self.assertEqual(len(spans), 2)
        self.assert_appends(spans)
        inputs, output = io(spans[0])
        self.assertEqual(inputs[0]["parts"][0]["content"], "<system-reminder>env</system-reminder>")
        self.assertEqual(output["finish_reason"], "tool_use")
        self.assertEqual(spans[0]["gen_ai.response.id"], "msg_r1")
        self.assertEqual(output["parts"][0], {"type": "reasoning", "content": "Read it first."})
        self.assertEqual(output["parts"][1]["arguments"], {"file": "a"})
        self.assertEqual(json.loads(spans[0]["gen_ai.system_instructions"]), [{"type": "text", "content": "You are Claude Code."}])
        self.assertEqual(json.loads(spans[0]["gen_ai.tool.definitions"]), [{"type": "function", "name": "Read", "description": "Read a file", "inputSchema": {"type": "object"}}])
        inputs, output = io(spans[1])
        self.assertEqual(inputs[-1]["parts"][0]["response"], BIG)
        self.assertEqual(output, {"role": "assistant", "parts": [{"type": "text", "content": "added"}], "finish_reason": "end_turn"})

    def test_without_logged_requests_the_transcript_is_replayed(self) -> None:
        spans = self.spans(self.transcript(logged=False))
        self.assertEqual(len(spans), 2)
        self.assert_appends(spans)
        self.assertNotIn("gen_ai.system_instructions", spans[0])
        self.assertEqual(io(spans[1])[0][-1]["parts"][0]["response"], BIG)

    def test_claude_replay_keeps_separate_histories_before_and_after_compaction(self) -> None:
        prompt = _prompt("u", "p1", "Read it", 1)
        child = dict(_prompt("c", "p1", "Check it", 2), agentId="child", isSidechain=True)
        first = _assistant("a", "r1", {"type": "text", "text": "First"}, "end_turn", 3)
        side = dict(_assistant("b", "r2", {"type": "text", "text": "OK"}, "end_turn", 4), agentId="child", isSidechain=True)
        next_call = _assistant("d", "r3", {"type": "text", "text": "Next"}, "end_turn", 5)
        final = _assistant("e", "r4", {"type": "text", "text": "Done"}, "end_turn", 7)
        rows = [prompt, child, first, side, next_call, {"type": "system", "subtype": "compact_boundary"},
                _prompt("s", "p1", "Summary", 6), final]
        groups = [{"rows": [row]} for row in (first, side, next_call, final)]
        claude_transcript._add_context(rows, groups, "p1", main=True)
        text = [[m["parts"][0]["content"] for m in group["input_messages"]] for group in groups]
        self.assertEqual(text, [["Read it"], ["Check it"], ["Read it", "First"], ["Summary"]])

    def test_an_unknown_prompt_id_does_not_reuse_an_earlier_answer(self) -> None:
        path = self.transcript(logged=True)
        base = {"harness": "claude-code", "session_id": "session", "turn_id": "missing", "transcript_path": str(path)}
        events = enrich_claude_events([{**base, "event": "turn_start", "prompt": "add a test"}], attempts=1)
        self.assertFalse(any(e["event"] == "model" for e in events))

    def test_legacy_prompt_must_match_the_whole_user_message(self) -> None:
        rows = [_prompt("a", "", "old request", 1),
                _assistant("b", "r", {"type": "text", "text": "other answer"}, "end_turn", 2)]
        for prompt in ("request", "new"):
            self.assertEqual(claude_transcript._assistant_after(rows, prompt), [])
        self.assertEqual(len(claude_transcript._assistant_after(rows, "old request")), 1)
        self.assertEqual(claude_transcript._assistant_after(rows, "old request", anchor_ms=T0 + 60_000), [])

    def test_thinking_is_a_subset_of_the_response_total(self) -> None:
        reply = _assistant("a", "r", {"type": "text", "text": "added"}, "end_turn", 2)
        reply["message"]["usage"]["output_tokens_details"] = {"thinking_tokens": 3}
        path = _jsonl(self.tmpdir() / "session.jsonl", [_prompt("u", "p1", "add a test", 1), reply])
        [span] = self.spans(path)
        self.assertEqual(span["judgment.usage.output_tokens"], "2")
        self.assertEqual(span["judgment.usage.reasoning_tokens"], "3")
        self.assertEqual(span["gen_ai.usage.output_tokens"], "5")

    def test_a_reused_call_id_cannot_copy_a_later_turn_result(self) -> None:
        call = {"type": "tool_use", "id": "same", "name": "Read", "input": {"file_path": "example"}}
        other = {**call, "input": {"file_path": "other file"}}
        path = _jsonl(self.tmpdir() / "session.jsonl", [
            _prompt("a", "p1", "read", 1), _assistant("b", "r1", call, "tool_use", 2),
            _result("c", "p1", "same", "first", 3),
            _prompt("d", "p2", "again", 4), _assistant("e", "r2", other, "tool_use", 5),
            _result("f", "p2", "same", "other task", 6),
            {"type": "api-request-blob", "hash": "b", "message": {"role": "assistant", "content": [other]}},
            {"type": "api-request", "id": "r3", "tail": ["b"]},
        ])
        base = {"harness": "claude-code", "session_id": "s", "turn_id": "p1", "transcript_path": str(path)}
        events = enrich_claude_events([{**base, "event": "turn_start", "prompt": "read"},
                                      {**base, "event": "tool", "tool_call_id": "same", "tool_name": "Read"}], attempts=1)
        self.assertEqual(next(e["tool_output"] for e in events if e["event"] == "tool"), "first")
        self.assertNotIn("other task", json.dumps(events))
        self.assertNotIn("other file", json.dumps(events))

    def test_a_child_transcript_cannot_supply_the_parent_request(self) -> None:
        path = self.transcript(logged=True)
        base = {"harness": "claude-code", "session_id": "s", "turn_id": "p1"}
        events = enrich_claude_events([{**base, "event": "turn_start", "prompt": "add a test"},
                                      {**base, "event": "tool", "agent_id": "child", "transcript_path": str(path)}], attempts=1)
        self.assertFalse(any(e["event"] == "model" and not e.get("agent_id") for e in events))

    def test_interrupted_prompt_does_not_take_the_next_answer(self) -> None:
        rows = [_prompt("a", "p1", "stop", 1), _prompt("b", "p2", "next", 2),
                _assistant("c", "r", {"type": "text", "text": "other answer"}, "end_turn", 3)]
        self.assertEqual(claude_transcript._assistant_after(rows, "stop", turn_id="p1"), [])

    def test_task_notification_requires_transcript_evidence(self) -> None:
        prompt = "<task-notification>done</task-notification>"
        for origin in ("task_notification", "sdk"):
            with self.subTest(origin=origin):
                path = _jsonl(self.tmpdir() / "session.jsonl", [
                    {**_prompt("a", "p1", prompt, 1), "turnOrigin": origin},
                    _assistant("b", "r", {"type": "text", "text": "received"}, "end_turn", 2),
                ])
                start = {"harness": "claude-code", "session_id": "s", "turn_id": "p1", "event": "turn_start",
                         "transcript_path": str(path), "prompt": prompt, "ts": T0 + 1000}
                events = enrich_claude_events([start], attempts=1)
                root = build_request(events).payload["resourceSpans"][0]["scopeSpans"][0]["spans"][-1]
                fields = {a["key"]: a["value"]["stringValue"] for a in root["attributes"] if "stringValue" in a["value"]}
                self.assertEqual(fields.get("agent.turn_origin"), origin if origin == "task_notification" else None)

    def _launch(self) -> list[dict]:
        call = {"type": "tool_use", "id": "start", "name": "Agent", "input": {}}
        return [_prompt("a", "p1", "launch peers", 1), _assistant("launch", "req", call, "tool_use", 2),
                {**_result("result", "p1", "start", "started", 2), "toolUseResult": {"agentId": "sender"}}]

    def _notice(self, task: str = "sender") -> dict:
        text = f"<task-notification>\n<task-id>{task}</task-id>\nsender resumed</task-notification>"
        return {**_prompt("q", "queue-id", text, 3), "queueTranscriptOnly": True, "promptSource": "system",
                "origin": {"kind": "task-notification"}, "rowSource": "recorded"}

    def test_queued_task_notice_is_input_without_a_separate_turn(self) -> None:
        path = _jsonl(self.tmpdir() / "session.jsonl", [
            *self._launch(), _assistant("b", "r1", {"type": "text", "text": "waiting"}, "end_turn", 2),
            self._notice(),
            {**_prompt("c", "p2", "receiver sent 31", 4), "turnOrigin": "task_notification", "turnPromptId": "p2"},
            {**_prompt("d", "p3", "sender done", 5), "turnOrigin": "task_notification", "turnPromptId": "p3"},
            _assistant("e", "r2", {"type": "text", "text": "31"}, "end_turn", 6),
        ])
        start = {"harness": "claude-code", "session_id": "s", "turn_id": "p3", "event": "turn_start",
                 "transcript_path": str(path), "prompt": "sender done"}
        events = enrich_claude_events([start], attempts=1)
        model = next(e for e in events if e["event"] == "model")
        self.assertEqual(model["replay_turns"], ["p1", "p2"])
        sent = {"replay": "transcript", "dest": "project"}
        index = {"claude-code\ts\tp1": sent, "claude-code\ts\tp2": sent}
        kept = flush._replayable(index, "claude-code\ts\tp3", "project", [model])[0]
        inputs = json.dumps(kept["input_messages"])
        for text in ("launch peers", "waiting", "sender resumed", "receiver sent 31", "sender done"):
            self.assertIn(text, inputs)
        for key in index:
            partial = {key: sent}
            self.assertNotIn("input_messages", flush._replayable(partial, "claude-code\ts\tp3", "project", [model])[0])

    def _queued_peer_models(self, recipient: str, sender: str, **fields) -> list[dict]:
        folder = self.tmpdir()
        main = _jsonl(folder / "main.jsonl", [
            *self._launch(), _assistant("a1", "r1", {"type": "text", "text": "waiting"}, "end_turn", 2),
            {**self._notice(), "sessionId": "s"},
            {**_prompt("c", "p2", "next", 4), "turnPromptId": "p2", "turnOrigin": "task_notification"},
        ])
        peer = {**_prompt("mail", "queue-id", "number 26", 3), "isMeta": True,
                "origin": {"kind": "peer", "senderTaskId": sender}, **fields}
        call = {"type": "tool_use", "id": "send", "name": "SendMessage", "input": {"to": sender, "message": "35"}}
        rows = [_prompt("u", "p1", "wait for a number", 1),
                _assistant("a", "old", {"type": "text", "text": "waiting"}, "end_turn", 2),
                peer, _assistant("b", "send", call, "tool_use", 5), _result("v", "p2", "send", "delivered", 6),
                _assistant("d", "reply", {"type": "text", "text": "35"}, "end_turn", 7)]
        side = {"agentId": recipient, "sessionId": "s", "isSidechain": True}
        sub = _jsonl(folder / "child.jsonl", [{**side, **row} for row in rows])
        start = {"harness": "claude-code", "session_id": "s", "turn_id": "p2", "event": "turn_start",
                 "transcript_path": str(main), "prompt": "next"}
        stop = {**start, "event": "subagent_end", "agent_id": recipient, "agent_type": "worker",
                "agent_transcript_path": str(sub), "output": "35"}
        events = enrich_claude_events([start, stop], attempts=1)
        return [e for e in events if e["event"] == "model" and e.get("agent_id") == recipient]

    def test_either_peer_can_have_the_queued_notice_id_as_its_prompt_id(self) -> None:
        for recipient, sender in (("sender", "receiver"), ("receiver", "sender")):
            with self.subTest(recipient=recipient):
                models = self._queued_peer_models(recipient, sender)
                self.assertEqual([e["response_id"] for e in models], ["msg_send", "msg_reply"])
                self.assertEqual([e["replay_turns"] for e in models], [["p1"], ["p1"]])
                self.assertIn("number 26", json.dumps(models[0]["input_messages"]))
                self.assertIn("delivered", json.dumps(models[1]["input_messages"]))

    def test_a_queued_notice_cannot_bind_an_unrelated_message(self) -> None:
        self.assertEqual(self._queued_peer_models("receiver", "other"), [])
        for change in ({"sessionId": "other"}, {"origin": {"kind": "user"}}, {"promptId": "unknown"}, {"isMeta": False}):
            with self.subTest(change=change):
                self.assertEqual(self._queued_peer_models("sender", "receiver", **change), [])

    def test_queue_flag_alone_cannot_authorize_a_prompt(self) -> None:
        for change in ({"promptSource": "sdk"}, {"origin": None}, {"rowSource": "local"}, {"queueTranscriptOnly": False},
                       {"turnPromptId": "queue-id"}, {"turnOrigin": "task_notification"}, self._notice("other")):
            with self.subTest(change=change):
                rows = [*self._launch(), {**self._notice(), **change}, {**_prompt("a", "now", "next", 4), "turnPromptId": "now"}]
                claude_transcript._bind_queued_notices(rows, lambda turn: T0 + 5000)
                self.assertIn("queue-id", claude_transcript._earlier_turns(rows, len(rows), "now", main=True))

    def test_a_notice_before_the_first_known_launch_is_not_replayable(self) -> None:
        rows = [self._notice(), {**_prompt("a", "now", "next", 4), "turnPromptId": "now"}]
        claude_transcript._bind_queued_notices(rows, lambda turn: T0 + 5000)
        self.assertEqual(claude_transcript._earlier_turns(rows, 2, "now", main=True), ["queue-id"])

    def test_an_unattached_notification_cannot_supply_a_reply_or_history(self) -> None:
        path = _jsonl(self.tmpdir() / "session.jsonl", [
            *self._launch(), _assistant("b", "r1", {"type": "text", "text": "waiting"}, "end_turn", 2),
            self._notice(), _assistant("c", "off", {"type": "text", "text": "private reply"}, "end_turn", 4),
            _prompt("d", "p2", "next", 5),
            _assistant("e", "r2", {"type": "text", "text": "done"}, "end_turn", 6),
        ])
        start = {"harness": "claude-code", "session_id": "s", "event": "turn_start", "transcript_path": str(path)}
        first = enrich_claude_events([{**start, "turn_id": "p1", "prompt": "launch peers"}], attempts=1)
        self.assertNotIn("private reply", json.dumps(first))
        second = enrich_claude_events([{**start, "turn_id": "p2", "prompt": "next"}], attempts=1)
        self.assertEqual(next(e["replay_turns"] for e in second if e["event"] == "model"), ["p1", "queue-id"])

    def test_a_queued_notice_cannot_extend_an_interrupted_or_closed_request(self) -> None:
        path = _jsonl(self.tmpdir() / "session.jsonl", [
            *self._launch(), self._notice(),
            _assistant("c", "off", {"type": "text", "text": "untraced reply"}, "end_turn", 4),
            _prompt("d", "p2", "next", 6),
            _assistant("e", "r2", {"type": "text", "text": "done"}, "end_turn", 7),
        ])
        start = {"harness": "claude-code", "session_id": "s", "turn_id": "p1", "event": "turn_start",
                 "prompt": "launch peers", "transcript_path": str(path)}
        for stop in ({"interrupted": True, "ts": T0 + 5000}, {"ts": T0 + 3500}):
            with self.subTest(stop=stop):
                events = enrich_claude_events([start, {**start, **stop, "event": "turn_end"}], attempts=1)
                self.assertNotIn("untraced reply", json.dumps(events))
        next_turn = {**start, "prompt": "next", "turn_id": "p2"}
        later = enrich_claude_events([next_turn], attempts=1)
        self.assertIn("queue-id", next(e["replay_turns"] for e in later if e["event"] == "model"))

    def test_queued_notice_after_a_tool_result_does_not_end_the_request(self) -> None:
        path = _jsonl(self.tmpdir() / "session.jsonl", [
            *self._launch(), self._notice(),
            _assistant("d", "r2", {"type": "text", "text": "done"}, "end_turn", 5),
        ])
        start = {"harness": "claude-code", "session_id": "s", "turn_id": "p1", "event": "turn_start",
                 "prompt": "launch peers", "transcript_path": str(path)}
        end = {**start, "event": "turn_end", "ts": T0 + 6000}
        events = enrich_claude_events([start, end], attempts=1)
        first, last = [e for e in events if e["event"] == "model"]
        self.assertEqual([first["output"], last["output"]], ["", "done"])
        self.assertIn("sender resumed", json.dumps(last["input_messages"]))
        self.assertEqual(last["replay_turns"], [])

        rows = [*self._launch(), self._notice(),
                _assistant("d", "r2", {"type": "text", "text": "done"}, "end_turn", 5),
                _prompt("e", "p2", "again", 7),
                _assistant("f", "r3", {"type": "text", "text": "next"}, "end_turn", 8)]
        _jsonl(path, rows)
        index = {"claude-code\ts\tp1": {"claude_stop": end["ts"]}}
        later = flush._enrich([{**start, "prompt": "again", "turn_id": "p2"}], index, "claude-code\ts\tp2")
        self.assertEqual(next(e["replay_turns"] for e in later if e["event"] == "model"), ["p1"])

    def test_an_earlier_identical_answer_cannot_complete_a_late_transcript(self) -> None:
        path = self.tmpdir() / "session.jsonl"
        path.touch()
        answer = {"type": "text", "text": "done"}
        call = {"type": "tool_use", "id": "read", "name": "Read", "input": {}}
        partial = [_prompt("a", "p1", "first", 1), _assistant("b", "r1", answer, "end_turn", 2),
                   _prompt("c", "p2", "next", 3), _assistant("d", "r2", call, "tool_use", 4)]
        complete = [*partial, _result("e", "p2", "read", "data", 5), _assistant("f", "r3", answer, "end_turn", 6)]
        base = {"harness": "claude-code", "session_id": "s", "turn_id": "p2", "transcript_path": str(path)}
        with mock.patch.object(claude_transcript, "_records", side_effect=[partial, complete]):
            events = enrich_claude_events([{**base, "event": "turn_start", "prompt": "next"},
                                           {**base, "event": "turn_end", "output": "done"}], attempts=2, pause=0)
        self.assertEqual([e["response_id"] for e in events if e["event"] == "model"], ["msg_r2", "msg_r3"])

    def test_an_agent_reply_matches_its_launch_even_when_the_prompts_match(self) -> None:
        calls = [{"id": name, "name": "Agent", "arguments": {"prompt": "check"}} for name in ("a", "b")]
        events = [{"event": "subagent_end", "prompt": "check", "tool_call_id": name, "output": name} for name in ("b", "a")]
        events.append({"event": "subagent_end", "tool_call_id": "a", "parent_agent_id": "nested", "output": "nested answer"})
        self.assertEqual(claude_transcript._agent_answers([{"tool_calls": calls}], events), {"a": "a", "b": "b"})

    def test_a_peer_message_stays_with_its_sender_and_recipient(self) -> None:
        directory = self.tmpdir()
        base = {"harness": "claude-code", "session_id": "s", "turn_id": "p"}
        events = [{**base, "event": "turn_start", "prompt": "compare"}]
        for agent in ("sender", "receiver", "other"):
            rows = [_prompt("u", "p", agent + " task", 1)]
            if agent == "sender":
                args = {"to": "receiver", "message": "station 17"}
                call = {"type": "tool_use", "id": "mail", "name": "SendMessage", "input": args}
                rows += [_assistant("a", "a", call, "tool_use", 2), _result("res", "p", "mail", "delivered", 3)]
            if agent == "receiver":
                rows.append({**_prompt("notice", "p", "from sender: station 17", 3), "isMeta": True})
            rows.append(_assistant("b", "b", {"type": "text", "text": "done"}, "end_turn", 4))
            path = _jsonl(directory / f"{agent}.jsonl", [{**r, "agentId": agent, "isSidechain": True} for r in rows])
            events.append({**base, "event": "subagent_start", "agent_id": agent, "agent_transcript_path": str(path)})
        models = [e for e in enrich_claude_events(events, attempts=1) if e["event"] == "model"]
        self.assertEqual([e["agent_id"] for e in models if e.get("tool_calls")], ["sender"])
        self.assertEqual([e["agent_id"] for e in models if "station 17" in json.dumps(e["input_messages"])], ["sender", "receiver"])
        self.assertEqual(len(llm_spans(build_request(models).payload)), 4)

    def test_logged_system_messages_keep_their_role_after_the_user(self) -> None:
        user = {"role": "user", "content": "<system-reminder>user text</system-reminder>"}
        system = {"role": "system", "content": [{"type": "text", "text": "Environment"}]}
        budget = {"role": "system", "content": "Budget"}
        messages = [user, system, budget]
        path = _jsonl(self.tmpdir() / "session.jsonl", [
            _prompt("u", "p1", "add a test", 1),
            {"type": "api-request-shape", "shapeHash": "h", "shape": {}},
            *({"type": "api-request-blob", "hash": _sha(m), "message": m} for m in messages),
            {"type": "api-request", "id": "r", "shapeHash": "h", "keep": 0, "tail": [_sha(m) for m in messages]},
            _assistant("a", "r", {"type": "text", "text": "added"}, "end_turn", 4),
        ])
        [span] = llm_spans(build_request(self.events(path)).payload)
        inputs, _ = io(span)
        self.assertEqual([m["role"] for m in inputs], ["user", "system", "system"])
        self.assertEqual([m["parts"][0]["content"] for m in inputs], [user["content"], "Environment", "Budget"])

    def test_a_logged_request_missing_a_message_keeps_its_system_prompt_and_tools(self) -> None:
        spans = self.spans(self.transcript(logged=True, lost=True))
        # Its messages are rebuilt from the transcript rows, which hold the prompt as typed, not as sent.
        self.assertEqual(io(spans[1])[0][0]["parts"][0]["content"], "add a test")
        self.assertEqual(io(spans[1])[0][-1]["parts"][0]["response"], BIG)
        self.assertIn("You are Claude Code.", spans[1]["gen_ai.system_instructions"])
        self.assertIn("gen_ai.tool.definitions", spans[1])

    def test_the_answer_the_turn_reported_completes_a_request_the_transcript_cut_short(self) -> None:
        spans = self.spans(self.transcript(logged=True, answered=False))
        self.assertEqual(io(spans[1])[1], {"role": "assistant", "parts": [{"type": "text", "content": "added"}], "finish_reason": "end_turn"})

    def test_a_request_that_lost_its_input_is_rebuilt_alone(self) -> None:
        """Say the first request's input hit a redaction limit: only it is rebuilt from the hook's events."""
        path = self.transcript(logged=True)
        events = self.events(path)
        first = next(index for index, event in enumerate(events) if event.get("event") == "model")
        events[first] = {key: value for key, value in events[first].items() if key != "input_messages"}
        spans = self.spans(path, events)
        self.assertEqual(io(spans[0])[0], [{"role": "user", "parts": [{"type": "text", "content": "add a test"}]}])
        inputs, _ = io(spans[1])
        self.assertEqual(inputs[0]["parts"][0]["content"], "<system-reminder>env</system-reminder>")
        self.assertEqual(inputs[-1]["parts"][0]["response"], BIG)

    def test_a_long_chain_of_logged_requests_is_rebuilt(self) -> None:
        """Each logged request keeps messages of the one before it. A long session chains more than the recursion limit."""
        count = 1_200
        rows = [{"type": "api-request-shape", "shapeHash": "h", "shape": {"system": [{"type": "text", "text": "You are Claude Code."}]}}]
        rows += [{"type": "api-request-blob", "hash": f"b{n}", "message": {"role": "user", "content": f"m{n}"}} for n in range(count)]
        # Newest first, so the first lookup walks the whole chain.
        rows += [{"type": "api-request", "id": f"r{n}", "shapeHash": "h", "keep": n, "tail": [f"b{n}"], **({"base": f"r{n - 1}"} if n else {})} for n in reversed(range(count))]
        rows += [
            {"type": "api-request", "id": "negative", "shapeHash": "h", "base": "r1", "keep": -1, "tail": []},
            {"type": "api-request", "id": "x", "shapeHash": "h", "base": "y", "keep": 0, "tail": ["b0"]},
            {"type": "api-request", "id": "y", "shapeHash": "h", "base": "x", "keep": 0, "tail": ["b0"]},
        ]
        found, _ = claude_transcript._exact_requests(rows)
        self.assertEqual([message["content"] for message in found[f"r{count - 1}"]["messages"]], [f"m{n}" for n in range(count)])
        self.assertEqual(found["r0"]["system"], "You are Claude Code.")
        for broken in ("negative", "x", "y"):  # a negative keep, a cycle
            self.assertIsNone(found[broken]["messages"])

    def test_reused_call_ids_do_not_copy_child_results_to_the_parent(self) -> None:
        directory = self.tmpdir()
        paths = {}
        for agent in ("main", "child"):
            side = {"isSidechain": True, "agentId": agent} if agent == "child" else {}
            rows = [
                _prompt("u", "p", "read", 1),
                _assistant("a", "r", {"type": "tool_use", "id": "same", "name": "Read", "input": {"path": agent}}, "tool_use", 2),
                _result("v", "p", "same", agent + " result", 3),
                _assistant("b", "s", {"type": "text", "text": "done"}, "end_turn", 4),
            ]
            paths[agent] = str(_jsonl(directory / f"{agent}.jsonl", [{**row, **side} for row in rows]))
        base = {"harness": "claude-code", "session_id": "session", "turn_id": "p", "transcript_path": paths["main"]}
        tool = {**base, "event": "tool", "tool_call_id": "same", "tool_name": "Read"}
        events = enrich_claude_events([
            {**base, "event": "turn_start", "prompt": "read", "ts": T0 + 1000},
            tool, {**tool, "agent_id": "child", "agent_transcript_path": paths["child"]},
        ], attempts=1)
        self.assertEqual([e["tool_output"] for e in events if e["event"] == "tool"], ["main result", "child result"])

    def test_fork_inherits_only_eligible_history_up_to_its_launch(self) -> None:
        folder = self.tmpdir()
        call = {"type": "tool_use", "name": "Agent", "id": "fork", "input": {"subagent_type": "fork"}}
        launch = {**_assistant("launch", "r2", call, "tool_use", 4), "parentUuid": "u2", "sessionId": "s"}
        path = _jsonl(folder / "parent.jsonl", [
            _prompt("u1", "p1", "earlier request", 1),
            _assistant("a1", "r1", {"type": "text", "text": "earlier answer"}, "end_turn", 2),
            _prompt("u2", "p2", "delegate", 3), launch, _result("u3", "p2", "fork", "parent result", 6),
        ])
        ref = {"type": "fork-context-ref", "agentId": "child", "parentSessionId": "s", "parentLastUuid": "u2"}
        local = _result("f", "p2", "fork", "child result", 4)
        local["message"]["content"].append({"type": "text", "text": "child task"})
        child = [{**launch, "parentUuid": None}, local, _assistant("a3", "r3", {"type": "text", "text": "31"}, "end_turn", 5)]
        start = {"event": "turn_start", "harness": "claude-code", "session_id": "s", "turn_id": "p2",
                 "prompt": "delegate", "transcript_path": str(path)}
        for reference, allowed in ((ref, True), ({**ref, "parentLastUuid": "wrong"}, False),
                                   ({**ref, "parentSessionId": "other"}, False)):
            with self.subTest(reference=reference):
                side = [{**row, "isSidechain": True, "agentId": "child"} for row in child]
                sub = _jsonl(folder / "agent-child.jsonl", [reference, *side])
                events = enrich_claude_events([start, {**start, "event": "subagent_start", "agent_id": "child",
                                                        "agent_transcript_path": str(sub)}], attempts=1)
                [model] = [e for e in events if e["event"] == "model" and e.get("agent_id") == "child"]
                self.assertEqual(model["response_id"], "msg_r3")
                if allowed:
                    [parent] = [e for e in events if e["event"] == "model" and not e.get("agent_id")]
                    prefix = parent["input_messages"]
                    self.assertEqual(model["input_messages"][:len(prefix)], prefix)
                self.assertNotIn("parent result", json.dumps(model))
                for earlier in (None, {"dest": "other", "replay": "transcript"}, {"dest": "p", "replay": "none"},
                                {"dest": "p", "replay": "transcript"}):
                    index = {"claude-code\ts\tp1": earlier} if earlier else {}
                    [kept] = flush._replayable(index, "claude-code\ts\tp2", "p", [model])
                    eligible = allowed and earlier == {"dest": "p", "replay": "transcript"}
                    self.assertEqual("earlier answer" in json.dumps(kept), eligible)
                    if eligible:
                        self.assertIn("child result", json.dumps(kept["input_messages"]))

    def test_a_subagent_replays_no_earlier_turn_of_the_main_thread(self) -> None:
        """Requests name the earlier turns they replay. A subagent's file holds only the task this turn gave it."""
        directory = self.tmpdir()
        path = _jsonl(directory / "session.jsonl", [
            _prompt("u1", "p1", "turn one plan", 1),
            _assistant("a1", "r1", {"type": "text", "text": "done first"}, "end_turn", 2),
            _prompt("u2", "p2", "turn two ask", 3),
            _assistant("a2", "r2", {"type": "tool_use", "id": "toolu_1", "name": "Agent", "input": {"prompt": "look"}}, "tool_use", 4),
            _result("u3", "p2", "toolu_1", "found", 6),
            _assistant("a3", "r3", {"type": "text", "text": "done second"}, "end_turn", 7),
        ])
        side = {"isSidechain": True, "agentId": "ag1"}
        sub = _jsonl(directory / "agent-ag1.jsonl", [
            {**_prompt("s1", "p2", "look", 4), **side},
            {**_assistant("s2", "q1", {"type": "text", "text": "found"}, "end_turn", 5), **side},
        ])
        base = {"v": 1, "harness": "claude-code", "session_id": "s1", "turn_id": "p2", "transcript_path": str(path)}
        events = enrich_claude_events([
            {**base, "event": "turn_start", "prompt": "turn two ask", "ts": T0 + 3_000},
            {**base, "event": "subagent_start", "agent_id": "ag1", "agent_transcript_path": str(sub), "ts": T0 + 4_000},
            {**base, "event": "subagent_end", "agent_id": "ag1", "agent_transcript_path": str(sub), "output": "found", "ts": T0 + 6_000},
            {**base, "event": "turn_end", "output": "done second", "ts": T0 + 7_000},
        ], attempts=1)
        models = [event for event in events if event.get("event") == "model"]
        self.assertEqual([(event.get("agent_id", ""), event["replay_turns"]) for event in models], [("", ["p1"]), ("", ["p1"]), ("ag1", [])])
        # Only a turn sent with its text to this project may be replayed. Otherwise the main thread's requests are
        # rebuilt, and the subagent's keep their transcript input.
        dest = "https://api.example.com org project"
        sent = {"replay": "transcript", "dest": dest}
        for earlier, replayed in (
            (None, False),  # never traced
            (sent, True),
            ({**sent, "dest": "https://api.example.com org other"}, False),
            ({**sent, "replay": "none"}, False),  # not sent yet, metadata, or failed rules
        ):
            with self.subTest(earlier=earlier):
                index = {} if earlier is None else {"claude-code\ts1\tp1": earlier}
                kept = flush._replayable(index, "claude-code\ts1\tp2", dest, models)
                self.assertEqual(["input_messages" in event for event in kept], [replayed, replayed, True])
                self.assertFalse(any("replay_turns" in event for event in kept))


class ReplayTest(HookCase):
    """A transcript replays every earlier turn of the session. A request keeps that input only when each of those turns
    went to this project with its text. Otherwise it is rebuilt from the turn's own events."""

    def claude(self, *, reads_env: bool) -> Path:
        rows = [_prompt("u1", "p1", "turn one plan", 1)]
        if reads_env:
            rows += [
                _assistant("a1", "r1", {"type": "tool_use", "id": "toolu_1", "name": "Read", "input": {"file_path": ".env"}}, "tool_use", 2),
                _result("u2", "p1", "toolu_1", ENV, 3),
            ]
        rows += [
            _assistant("a2", "r2", {"type": "text", "text": "done first"}, "end_turn", 4),
            _prompt("u3", "p2", "turn two ask", 5),
            _assistant("a3", "r3", {"type": "text", "text": "done second"}, "end_turn", 6),
        ]
        return _jsonl(self.tmp / "session.jsonl", rows)

    def codex(self, *, reads_env: bool) -> Path:
        rows = [META, *_opens("t1", 1), _item(_text("user", "turn one plan"), 1)]
        if reads_env:
            rows += [_call("c1", "cat .env", 2), _row("token_usage_record", RECORD, 2), _call_output("c1", ENV, 3), _row("event_msg", _usage(15), 3)]
        rows += [
            _item(_text("assistant", "done first"), 4),
            _row("token_usage_record", RECORD, 4),
            _row("event_msg", _usage(30), 4),
            _closes("t1", 4),
            *_opens("t2", 5),
            _item(_text("user", "turn two ask"), 5),
            _item(_text("assistant", "done second"), 6),
            _row("token_usage_record", RECORD, 6),
            _row("event_msg", _usage(45), 6),
            _closes("t2", 6),
        ]
        return _jsonl(self.tmp / "rollout.jsonl", rows)

    def turn(self, harness: str, path: Path, turn: str, prompt: str, output: str, start: int, *, reads_env: bool = False) -> None:
        base = {"v": 1, "harness": harness, "session_id": "s1", "turn_id": turn, "cwd": str(self.project), "transcript_path": str(path)}
        self.hook({**base, "event": "turn_start", "prompt": prompt, "ts": start})
        if reads_env:
            self.hook({**base, "event": "tool", "tool_name": "Read", "tool_call_id": "toolu_1", "tool_input": {"file_path": ".env"}, "tool_output": ENV, "ts": start + 1_000})
        self.hook({**base, "event": "turn_end", "output": output, "ts": start + 3_000})

    def second_turn(self, harness: str, before: str, **settings) -> dict:
        """Turn one, which reads .env, traced ``before`` (off, metadata, sanitized), then turn two sanitized: its llm span."""
        path = self.claude(reads_env=True) if harness == "claude-code" else self.codex(reads_env=True)
        first, second = ("p1", "p2") if harness == "claude-code" else ("t1", "t2")
        self.optin({"enabled": before != "off", "capture": "metadata" if before == "metadata" else "sanitized", **settings})
        self.turn(harness, path, first, "turn one plan", "done first", T0 + 1_000, reads_env=True)
        self.assertEqual(self.export(), int(before != "off"))
        Collector.bodies = []
        self.optin({"enabled": True, "capture": "sanitized", **settings})
        self.turn(harness, path, second, "turn two ask", "done second", T0 + 5_000)
        self.assertEqual(self.export(), 1)
        spans = [span for body in Collector.bodies for span in llm_spans(body)]
        self.assertEqual(len(spans), 1)
        return spans[0]

    def test_late_child_cannot_make_the_next_turn_lose_its_history(self) -> None:
        path = self.claude(reads_env=False)
        start = int(time.time() * 1000) - 10_000
        base = {"v": 1, "harness": "claude-code", "session_id": "s1", "turn_id": "p1",
                "cwd": str(self.project), "transcript_path": str(path)}
        child = {**base, "agent_id": "worker", "agent_type": "review"}
        self.hook({**base, "event": "turn_start", "prompt": "turn one plan", "ts": start})
        self.hook({**child, "event": "subagent_start", "ts": start + 1_000})
        self.hook({**base, "event": "turn_end", "output": "done first", "ts": start + 3_000})
        self.turn("claude-code", path, "p2", "turn two ask", "done second", start + 4_000)
        self.hook({"v": 1, "harness": "claude-code", "session_id": "s2", "turn_id": "other",
                   "cwd": str(self.project), "event": "turn_end", "output": "independent", "ts": start + 5_000})
        self.assertEqual(self.export(), 1)
        self.assertEqual(set(self.spans()), {"s2"})
        self.hook({**child, "event": "subagent_end", "ts": start + 8_000})
        self.assertEqual(self.export(), 2)
        first, second = [span for body in Collector.bodies for span in llm_spans(body)]
        self.assertIn("turn one plan", first["judgment.input"])
        self.assertIn("done first", second["judgment.input"])

    def test_a_turn_not_sent_with_its_text_is_not_replayed(self) -> None:
        for harness in ("claude-code", "codex"):
            for before in ("off", "metadata"):
                with self.subTest(harness=harness, before=before):
                    self.setUp()  # a fresh state directory and project
                    span = self.second_turn(harness, before)
                    self.assertEqual(io(span)[0], [{"role": "user", "parts": [{"type": "text", "content": "turn two ask"}]}])
                    sent = json.dumps(Collector.bodies)
                    for text in ("hunter2", "turn one plan", "file_path"):
                        self.assertNotIn(text, sent)

    def test_a_turn_sent_with_its_text_is_replayed(self) -> None:
        for harness in ("claude-code", "codex"):
            with self.subTest(harness=harness):
                self.setUp()  # a fresh state directory and project
                inputs, _ = io(self.second_turn(harness, "sanitized"))
                texts = [part.get("content") for message in inputs for part in message["parts"]]
                self.assertEqual([texts[0], *texts[-2:]], ["turn one plan", "done first", "turn two ask"])
                # Replayed text is redacted like the turn's own.
                sent = json.dumps(Collector.bodies)
                self.assertNotIn("hunter2", sent)
                self.assertIn("[REDACTED:secret_assignment]", sent)

    def test_a_call_the_project_hides_stays_hidden_where_a_later_turn_replays_it(self) -> None:
        for harness in ("claude-code", "codex"):
            with self.subTest(harness=harness):
                self.setUp()  # a fresh state directory and project
                inputs, _ = io(self.second_turn(harness, "sanitized", redactPaths=[".env"]))
                parts = [part for message in inputs for part in message["parts"]]
                self.assertEqual([part.get("arguments", part.get("response")) for part in parts if part["type"].startswith("tool_call")],
                                 ["[REDACTED:custom_path]"] * 2)
                # The rest of turn one is replayed: only the call is hidden.
                self.assertEqual([parts[0]["content"], parts[-1]["content"]], ["turn one plan", "turn two ask"])
                self.assertNotIn("API_KEY", json.dumps(Collector.bodies))

    def test_codex_hides_the_enclosing_exec_and_its_replay(self) -> None:
        # Only the nested shell hook sees the command that this script constructs.
        script = "text(await tools.exec_command({cmd: buildCommand()}))"
        rows = [
            META, *_opens("t1", 1), _item(_text("user", "go"), 1),
            _item({"type": "custom_tool_call", "name": "exec", "call_id": "outer", "input": script}, 2),
            _row("token_usage_record", RECORD, 2),
            _item({"type": "custom_tool_call_output", "call_id": "outer", "output": "restricted result"}, 3),
            _call("other", "pwd", 4), _row("token_usage_record", RECORD, 4), _call_output("other", "public result", 5),
            _item(_text("assistant", "done"), 6), _row("token_usage_record", RECORD, 6), _closes("t1", 6),
            *_opens("t2", 7), _item(_text("user", "next"), 7),
            _item(_text("assistant", "ok"), 8), _row("token_usage_record", RECORD, 8), _closes("t2", 8),
        ]
        path = _jsonl(self.tmp / "rollout.jsonl", rows)
        self.optin({"enabled": True, "capture": "sanitized", "redactCommands": ["vaultctl dump"]})
        base = {"v": 1, "harness": "codex", "session_id": "s1", "turn_id": "t1", "cwd": str(self.project), "transcript_path": str(path)}
        self.hook({**base, "event": "turn_start", "prompt": "go", "ts": T0 + 1000})
        self.hook({**base, "event": "tool", "tool_name": "Bash", "tool_call_id": "inner",
                   "tool_input": {"command": "vaultctl dump"}, "tool_output": "shell result", "ts": T0 + 2080})
        self.hook({**base, "event": "turn_end", "output": "done", "ts": T0 + 6000})
        self.assertEqual(self.export(), 1)
        self.optin({"enabled": True, "capture": "sanitized"})
        self.turn("codex", path, "t2", "next", "ok", T0 + 7000)
        self.assertEqual(self.export(), 1)
        self.assertEqual(len(Collector.bodies), 2)
        for body in Collector.bodies:
            sent = json.dumps(body)
            for hidden in ("vaultctl", "buildCommand", "restricted result", "shell result"):
                self.assertNotIn(hidden, sent)
            self.assertIn("public result", sent)
            inputs, _ = io(llm_spans(body)[-1])
            parts = [part for msg in inputs for part in msg["parts"] if part.get("id") == "outer"]
            self.assertEqual([part.get("arguments", part.get("response")) for part in parts], ["[REDACTED:custom_command]"] * 2)

    def test_codex_yielded_exec_keeps_its_results_hidden(self) -> None:
        running = "Script running with cell ID 12\nWall time 0.1 seconds\nOutput:\n"
        wait = {"type": "function_call", "name": "wait", "arguments": json.dumps({"cell_id": "12"})}
        rows = [META, *_opens("t1", 1), _item(_text("user", "run"), 1),
                _item({"type": "custom_tool_call", "name": "exec", "call_id": "script", "input": "dynamic()"}, 2),
                _row("token_usage_record", RECORD, 2), _call_output("script", running, 3),
                _item({**wait, "call_id": "part"}, 5), _row("token_usage_record", RECORD, 5),
                _call_output("part", running + "private part", 7),
                _item({**wait, "call_id": "end"}, 8), _row("token_usage_record", RECORD, 8),
                _call_output("end", "private end", 9), _item(_text("assistant", "done"), 10),
                _row("token_usage_record", RECORD, 10), _closes("t1", 10)]
        path = _jsonl(self.tmp / "rollout.jsonl", rows)
        base = {"harness": "codex", "session_id": "s", "turn_id": "t1", "transcript_path": str(path)}
        for second in (2, 4, 6):
            with self.subTest(command_start=second):
                events = enrich_codex_events([
                    {**base, "event": "turn_start", "prompt": "run"},
                    {**base, "event": "tool", "tool_name": "Bash", "tool_call_id": "inner",
                     "tool_input": "[REDACTED:custom_command]", "ts": T0 + 1000 * second},
                ], attempts=1)
                clean = redact.redact_events(events, redact.ruleset({"redactPatterns": ["script"]}), [])
                self.assertEqual({e["exec_call_id"] for e in clean if "exec_call_id" in e}, {"script"})
                self.assertNotIn("private part", json.dumps(clean))
                self.assertNotIn("private end", json.dumps(clean))
                self.assertNotIn("dynamic()", json.dumps(clean))
                self.assertEqual(set(redact.hidden_calls(clean)[""]), {"script", "part", "end"})

    def test_codex_hides_each_script_that_can_receive_a_command_result(self) -> None:
        script = {"type": "custom_tool_call", "name": "exec"}
        rows = [META, *_opens("t1", 1), _item(_text("user", "run"), 1),
                _item({**script, "call_id": "first", "input": "dynamic()"}, 2), _row("token_usage_record", RECORD, 2),
                _call_output("first", "session 42", 3),
                _item({**script, "call_id": "second", "input": "tools.write_stdin({session_id:42})"}, 5),
                _row("token_usage_record", RECORD, 5), _call_output("second", "protected output", 7),
                _item({**script, "call_id": "other", "input": "text(2)"}, 8), _row("token_usage_record", RECORD, 8),
                _call_output("other", "public result", 9)]
        base = {"harness": "codex", "session_id": "s", "turn_id": "t1", "transcript_path": str(self.tmp / "run.jsonl")}
        shell = {**base, "tool_name": "Bash", "tool_call_id": "inner", "tool_input": "[REDACTED:custom_path]"}
        for overlap in (False, True):
            with self.subTest(overlap=overlap):
                if overlap:
                    rows[6] = _call_output("first", "Script running with cell ID 5", 3)
                _jsonl(self.tmp / "run.jsonl", rows)
                events = enrich_codex_events([
                    {**base, "event": "turn_start", "prompt": "run"},
                    {**shell, "event": "tool_start", "ts": T0 + (5500 if overlap else 2200)},
                    {**shell, "event": "tool", "ts": T0 + 6000, "tool_output": "[REDACTED:custom_path]"},
                ], attempts=1)
                clean = redact.redact_events(events, redact.ruleset({"redactPatterns": ["first|second"]}), [])
                self.assertNotIn("protected output", json.dumps(clean))
                self.assertNotIn("dynamic()", json.dumps(clean))
                self.assertIn("public result", json.dumps(clean))
                self.assertEqual(set(redact.hidden_calls(clean)[""]), {"first", "second"})

    def test_codex_wait_in_a_later_turn_obeys_the_original_command_rule(self) -> None:
        rows = [META, *_opens("first", 1), _item(_text("user", "run"), 1),
                _item({"type": "custom_tool_call", "name": "exec", "call_id": "script", "input": "dynamic()"}, 2),
                _row("token_usage_record", RECORD, 2), _call_output("script", "Script running with cell ID 7\n", 3),
                _closes("first", 3), *_opens("next", 4), _item(_text("user", "check"), 4),
                _item({"type": "function_call", "name": "wait", "arguments": '{"cell_id":"7"}', "call_id": "finish"}, 5),
                _row("token_usage_record", RECORD, 5), _call_output("finish", "private end", 6),
                _item(_text("assistant", "done"), 7), _row("token_usage_record", RECORD, 7)]
        path = _jsonl(self.tmp / "rollout.jsonl", rows)
        events = enrich_codex_events([{"event": "turn_start", "harness": "codex", "session_id": "s", "turn_id": "next",
                                       "transcript_path": str(path), "prompt": "check"}], attempts=1)
        earlier = {"dest": "p", "replay": "transcript", "hidden_calls": {"": {"script": "custom_command"}}}
        clean = flush._replayable({"codex\ts\tfirst": earlier}, "codex\ts\tnext", "p", events)
        self.assertNotIn("private end", json.dumps(clean))
        self.assertIn("[REDACTED:custom_command]", json.dumps(clean))

    def test_codex_exec_with_a_literal_path_needs_no_shell_hook(self) -> None:
        rs = redact.ruleset({"redactPaths": ["private.txt"]})
        args = {"input": 'text(await tools.exec_command({cmd:"cat private.txt"}))'}
        self.assertEqual(redact.call_rule("exec", args, rs), "custom_path")
        self.assertIsNone(redact.call_rule("apply_patch", args, rs))

    def test_a_fork_keeps_a_parent_exec_hidden_without_hiding_a_new_child_call(self) -> None:
        base = {"harness": "codex", "session_id": "s1", "turn_id": "t2"}
        copy = [{"role": "assistant", "parts": [{"type": "tool_call", "id": "outer", "name": "exec", "arguments": "dynamic()"}]},
                {"role": "tool", "parts": [{"type": "tool_call_response", "id": "outer", "response": "private answer"}]}]
        child = {**base, "event": "model", "agent_id": "child", "parent_agent_id": "s1", "input_messages": copy}
        hook = {**base, "event": "tool", "tool_name": "Bash", "tool_input": "[REDACTED:custom_command]",
                "tool_call_id": "inner", "parent_call_id": "outer"}
        own = {**child, "agent_id": "sibling", "input_messages": [{"role": "tool", "parts": [
            {"type": "tool_call_response", "id": "outer", "response": "own result"}]}]}
        tool = {**base, "event": "tool", "agent_id": "sibling", "tool_name": "Read", "tool_call_id": "outer", "tool_input": {"path": "safe"}}
        leaf = {**child, "agent_id": "leaf", "parent_agent_id": "child"}
        events = redact.redact_events([hook, leaf, child, own, tool], redact.ruleset(), [])
        self.assertNotIn("private answer", json.dumps(events))
        self.assertNotIn("dynamic()", json.dumps(events))
        self.assertIn("own result", json.dumps(events))
        earlier = {"dest": "project", "replay": "transcript", "hidden_calls": redact.hidden_calls([hook])}
        replay = flush._replayable({"codex\ts1\tt1": earlier}, "codex\ts1\tt2", "project", [{**child, "replay_turns": ["t1"]}])
        self.assertNotIn("private answer", json.dumps(replay))
        self.assertIn("[REDACTED:custom_command]", json.dumps(replay))
        # The leaf can resume in a turn without its parent.
        earlier["hidden_calls"] = redact.hidden_calls(events)
        resumed = flush._replayable({"codex\ts1\tt1": earlier}, "codex\ts1\tt2", "project", [{**leaf, "replay_turns": ["t1"]}])
        self.assertNotIn("private answer", json.dumps(resumed))


class TailReadTest(Shared):
    """A large transcript is read from its end: back to the last compaction before the turn, and the older rows a reader
    still needs."""

    def setUp(self) -> None:
        for name, value in (("TAIL_MIN_BYTES", 1), ("_CHUNK", 97)):
            patcher = mock.patch(f"judgment_core.rows.{name}", value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def test_claude(self) -> None:
        shape = {"system": "You are Claude Code.", "tools": []}
        old = {"role": "user", "content": "old ask"}
        new = {"role": "user", "content": "new ask"}
        for stamped in (True, False):
            compaction = {"type": "system", "subtype": "compact_boundary", **({"timestamp": _at(9)} if stamped else {})}
            rows = [
                {"type": "summary", "summary": "first line"},
                {"type": "api-request-shape", "shapeHash": "h", "shape": shape},
                {"type": "api-request-shape", "shapeHash": "unused", "shape": shape},
                {"type": "api-request-blob", "hash": "b0", "message": old},
                {"type": "api-request-blob", "hash": "unused", "message": old},
                {"type": "api-request", "id": "r0", "shapeHash": "h", "keep": 0, "tail": ["b0"]},
                {"type": "user", "uuid": "u0", "promptId": "p0", "timestamp": _at(1), "message": old},
                # A prompt no hook saw (no promptId): kept, so the request is known to replay a turn nothing vouches for.
                {"type": "user", "uuid": "ux", "timestamp": _at(1), "message": old},
                _result("u1", "p0", "toolu_0", "old result", 2),
                _assistant("a0", "r0", {"type": "text", "text": "old answer"}, "end_turn", 3),
                # A minute before the turn, inside the margin a turn's rows may start early by: the read stops here.
                compaction,
                {"type": "user", "uuid": "u2", "isCompactSummary": True, "timestamp": _at(9), "message": {"role": "user", "content": "summary"}},
                {"type": "user", "uuid": "u3", "promptId": "p1", "timestamp": _at(10), "message": new},
                {"type": "api-request-blob", "hash": "b1", "message": new},
                {"type": "api-request", "id": "r1", "shapeHash": "h", "base": "r0", "keep": 0, "tail": ["b1"]},
                _assistant("a1", "r1", {"type": "text", "text": "new answer"}, "end_turn", 11),
                # During the turn: its requests before this one saw what came before it.
                {"type": "system", "subtype": "compact_boundary", "timestamp": _at(12)},
                _assistant("a2", "r2", {"type": "text", "text": "after"}, "end_turn", 13),
            ]
            path = _jsonl(self.tmpdir() / "session.jsonl", rows, spaced=True)
            found = records(path, T0 + 10_000, claude_transcript._is_compaction, claude_transcript._pins)
            # Before the compaction: the shape, blob, and base request r1 needs, and the earlier prompt (in the summary).
            skipped = (2, 4, 8, 9)
            with self.subTest(stamped=stamped):
                self.assertEqual(found, [row for index, row in enumerate(rows) if index not in skipped])
                self.assertEqual(claude_transcript._earlier_turns(found, len(found), "p1", main=True), ["?", "p0"])
                self.assertEqual(claude_transcript._exact_requests(found)[0]["r1"]["system"], "You are Claude Code.")

    def test_codex(self) -> None:
        tools = {"type": "additional_tools", "role": "developer", "tools": [{"type": "function", "name": "shell", "parameters": {"type": "object"}}]}
        rows = [
            {**META, "payload": {"id": "s1"}},
            *_opens("t0", 1),
            _item({**tools, "tools": []}, 1),
            _item(tools, 1),
            _item(_text("user", "old ask"), 2),
            _item(_text("assistant", "old answer"), 3),
            _row("compacted", {"message": "", "replacement_history": [_text("user", "old ask")]}, 9),
            *_opens("t1", 10),
            _item(_text("user", "new ask"), 10),
            _item(_text("assistant", "new answer"), 11),
            _row("token_usage_record", RECORD, 11),
            _row("event_msg", _usage(15), 11),
            _closes("t1", 11),
        ]
        path = _jsonl(self.tmpdir() / "rollout.jsonl", rows, spaced=True)
        found = records(path, T0 + 10_000, codex_transcript._is_compaction, codex_transcript._pins)
        # Before the compaction: the turn it carries forward, and the latest tool list.
        self.assertEqual(found, [row for index, row in enumerate(rows) if index not in (3, 5, 6)])
        thread = read_thread(path, turn_id="t1", since_ms=T0 + 10_000)
        self.assertEqual(thread["replay_turns"], ["t0"])
        self.assertEqual([tool["name"] for tool in thread["steps"][0]["tools"]], ["shell"])


class RedactionTest(HookCase):
    """The system prompt, the tool definitions, and the whole history are redacted like any other text."""

    def test_a_turn_redacted_at_once_reads_as_each_event_redacted_alone(self) -> None:
        rs = redact.ruleset()
        shared = [{"role": "user", "parts": [{"type": "text", "content": f"token {GH}"}]}]
        again = {"role": "assistant", "parts": [{"type": "text", "content": f"again {GH}"}]}
        events = [
            {"event": "model", "input_messages": shared, "output": f"saw {GH}"},
            {"event": "model", "input_messages": [*shared, again, *shared], "output": "ok"},
            {"event": "tool", "tool_name": "read", "tool_output": GH},
        ]
        pooled = redact.redact_events(events, rs, [])
        self.assertEqual(pooled, [redact.redact_event(event, rs, []) for event in events])
        self.assertNotIn(GH, json.dumps(pooled))
        self.assertEqual([item["count"] for item in pooled[1]["redactions"] if item["field"] == "input_messages"], [3])

    def rollout(self) -> Path:
        tools = {"type": "additional_tools", "role": "developer",
                 "tools": [{"type": "function", "name": "shell", "description": "Run a command. Token " + GH, "parameters": {"type": "object"}}]}
        rows = [
            {"timestamp": "2026-01-01T00:00:00.000Z", "type": "session_meta", "payload": {"id": "s1", "base_instructions": {"text": "You are Codex. " + GH}}},
            _row("event_msg", {"type": "task_started", "turn_id": "t1"}, 1),
            _row("turn_context", {"turn_id": "t1", "model": "gpt-5"}, 1),
            _item(tools, 1),
            _item(_text("user", "first " + GH), 1),
            _item({"type": "function_call", "name": "shell", "arguments": json.dumps({"cmd": "cat a"}), "call_id": "c1"}, 2),
            _row("token_usage_record", {"usage": {"input_tokens": 10, "output_tokens": 5}}, 3),
            _item({"type": "function_call_output", "call_id": "c1", "output": "token " + GH}, 3),
            _row("event_msg", _usage(15), 3),
            _item(_text("assistant", "done"), 4),
            _row("token_usage_record", {"usage": {"input_tokens": 10, "output_tokens": 5}}, 4),
            _row("event_msg", _usage(30), 4),
            _row("event_msg", {"type": "task_complete", "turn_id": "t1"}, 4),
        ]
        path = self.tmp / "rollout.jsonl"
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))
        return path

    def codex(self, path: Path) -> None:
        base = {"v": 1, "harness": "codex", "session_id": "s1", "turn_id": "t1", "cwd": str(self.project), "transcript_path": str(path)}
        self.hook({**base, "event": "turn_start", "prompt": "first", "ts": 1_000})
        self.hook({**base, "event": "turn_end", "ts": 5_000})

    def llm(self) -> list[dict]:
        return [span for body in Collector.bodies for span in llm_spans(body)]

    def test_sanitized_redacts_the_new_content(self) -> None:
        self.codex(self.rollout())
        self.assertEqual(self.export(), 1)
        self.assertNotIn(GH, json.dumps(Collector.bodies))
        spans = self.llm()
        self.assertTrue(spans)
        for key in ("gen_ai.system_instructions", "gen_ai.tool.definitions", "judgment.input"):
            self.assertIn("[REDACTED:github_token]", spans[-1][key], key)

    def test_metadata_sends_none_of_it(self) -> None:
        self.optin({"enabled": True, "capture": "metadata"})
        self.codex(self.rollout())
        self.assertEqual(self.export(), 1)
        sent = json.dumps(Collector.bodies)
        for text in (GH, "You are Codex", "Run a command", "first"):
            self.assertNotIn(text, sent)
        for span in self.llm():
            for key in ("gen_ai.system_instructions", "gen_ai.tool.definitions"):
                self.assertNotIn(key, span)

    def test_history_kept_beside_a_turn_is_redacted_before_it_is_stored_and_replayed(self) -> None:
        base = {"v": 1, "harness": "pi", "session_id": "s1", "cwd": str(self.project)}
        for turn, start, capture in (("t1", 1_000, "full"), ("t2", 2_000, "sanitized"), ("t3", 3_000, "sanitized")):
            self.optin({"enabled": True, "capture": capture})
            for offset, record in enumerate([
                {"event": "turn_start", "prompt": f"{turn} {GH}"},
                {"event": "model", "model": "claude-sonnet-4-5", "output": f"{turn} done"},
                {"event": "turn_end", "output": f"{turn} done"},
            ]):
                self.hook({**base, **record, "turn_id": turn, "ts": start + offset * 10})
            self.assertEqual(self.export(), 1)
            if turn == "t2":
                sidecars = list((self.tmp / "state").rglob("*.messages.json"))
                self.assertEqual(len(sidecars), 2)
                stored = [path.read_text() for path in sidecars]
                self.assertEqual(sum(GH in text for text in stored), 1)  # t1's, captured in full; t2's was redacted
        last = json.dumps(Collector.bodies[-1])
        self.assertNotIn(GH, last)  # t1 was captured in full; replayed in a sanitized turn, it is redacted
        self.assertIn('\\"field\\":\\"history\\"', last)


if __name__ == "__main__":
    unittest.main()
