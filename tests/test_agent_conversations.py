"""One session can contain several independent model histories."""

import unittest

from fake_sink import attrs
from support import SECRETS
from judgment_core import redact
from judgment_core.spans import build_request


def spans_for(events, session="session", turn="first", update=None):
    common = {"harness": "codex", "session_id": session, "turn_id": turn, "customer_user_id": "tester"}
    rows = [{**common, "ts": 100 + i, **event} for i, event in enumerate(events)]
    request = build_request(rows, update_id=update)
    return request.payload["resourceSpans"][0]["scopeSpans"][0]["spans"]


def model(agent=""):
    return {"event": "model", "agent_id": agent, "model": "gpt-5.4", "output": f"answer {agent}"}


def tool(agent="", **fields):
    return {"event": "tool", "agent_id": agent, "tool_name": "read", "tool_call_id": "call",
            "tool_input": {"path": "data"}, "tool_output": "result", **fields}


class AgentConversations(unittest.TestCase):
    def test_judgment_counts_each_token_once_and_otel_keeps_totals(self):
        for harness, usage in (
            ("codex", {"input_tokens": 30, "input_includes_cache": True, "cached_input_tokens": 20, "reasoning_output_tokens": 3}),
            ("claude-code", {"input_tokens": 10, "cache_read_input_tokens": 15, "cache_creation_input_tokens": 5,
                             "output_tokens_details": {"thinking_tokens": 3}}),
            ("antigravity", {"input_tokens": 10, "cache_read_input_tokens": 20, "reasoning_tokens": 3}),
        ):
            with self.subTest(harness=harness):
                event = {**model(), "harness": harness, "usage": {**usage, "output_tokens": 7}}
                fields = attrs(spans_for([event])[0])
                self.assertEqual(int(fields["judgment.usage.non_cached_input_tokens"]), 10)
                self.assertEqual(int(fields["gen_ai.usage.input_tokens"]), 30)
                self.assertEqual(int(fields["judgment.usage.reasoning_tokens"]), 3)
                self.assertEqual(int(fields["judgment.usage.output_tokens"]), 4)
                self.assertEqual(int(fields["gen_ai.usage.output_tokens"]), 7)

    def test_invalid_reasoning_details_cannot_make_output_negative(self):
        usage = {"output_tokens": 5, "reasoning_output_tokens": 9}
        fields = attrs(spans_for([{**model(), "usage": usage}])[0])
        self.assertEqual(int(fields["judgment.usage.output_tokens"]), 5)
        self.assertNotIn("judgment.usage.reasoning_tokens", fields)

    def test_each_child_has_one_history_in_the_parent_session(self):
        spans = spans_for([
            {"event": "turn_start", "prompt": "Compare reports"}, model(),
            {"event": "subagent_start", "agent_id": "a", "prompt": "Read A"},
            model("a"), tool("a"), {"event": "thought", "agent_id": "a", "output": "Check A"},
            model("b"), tool("b"), model(), {"event": "turn_end", "output": "done"},
        ])
        root = spans[-1]
        by_parent = {s["spanId"]: attrs(s)["gen_ai.conversation.id"] for s in spans if attrs(s)["judgment.span_kind"] == "agent"}
        self.assertEqual(len(set(by_parent.values())), 3)
        self.assertEqual(by_parent[root["spanId"]], "session")
        for span in spans:
            fields = attrs(span)
            self.assertEqual(fields["judgment.session_id"], "session")
            self.assertEqual(fields["judgment.customer_user_id"], "tester")
            if fields["judgment.span_kind"] != "agent":
                self.assertEqual(fields["gen_ai.conversation.id"], by_parent[span["parentSpanId"]])
            if fields["judgment.span_kind"] == "llm" and span["parentSpanId"] == root["spanId"]:
                self.assertNotIn("Read A", fields["judgment.input"])

    def test_child_id_survives_updates_and_resumes_but_not_a_new_session(self):
        def child(**kwargs):
            return attrs(spans_for([model("helper")], **kwargs)[0])["gen_ai.conversation.id"]

        self.assertNotEqual(child(), "session")
        self.assertEqual(child(), child(update=2))
        self.assertEqual(child(), child(turn="next"))
        self.assertNotEqual(child(), child(session="other"))

    def test_nested_agent_uses_its_immediate_parent(self):
        spans = spans_for([model("parent"), {"event": "subagent_start", "agent_id": "child", "parent_agent_id": "parent"}, model("child")])
        agents = {attrs(s)["judgment.agent_id"]: s for s in spans if attrs(s)["judgment.span_kind"] == "agent"}
        self.assertEqual(agents["child"]["parentSpanId"], agents["parent"]["spanId"])
        self.assertEqual(attrs(agents["child"])["judgment.parent_agent_id"], "parent")

    def test_a_failed_child_does_not_mark_its_parent_as_failed(self):
        for harness in ("claude-code", "hermes"):
            with self.subTest(harness=harness):
                rows = [model(), model("child"), {"event": "subagent_end", "agent_id": "child", "is_error": True}]
                spans = spans_for([{**row, "harness": harness} for row in rows])
                [child] = [s for s in spans if attrs(s).get("judgment.agent_id") == "child"]
                self.assertEqual(child["status"]["code"], 2)
                self.assertNotIn("status", spans[-1])

    def test_missing_or_cyclic_parent_cannot_disconnect_an_agent(self):
        spans = spans_for([{"event": "subagent_start", "agent_id": a, "parent_agent_id": b}
                           for a, b in (("a", "b"), ("b", "a"), ("c", "missing"), ("d", "d"))])
        by_id = {s["spanId"]: s for s in spans}
        for span in spans[:-1]:
            seen = set()
            while "parentSpanId" in span:
                self.assertNotIn(span["spanId"], seen)
                seen.add(span["spanId"])
                span = by_id[span["parentSpanId"]]
            self.assertIs(span, spans[-1])

    def test_link_execution_to_the_model_call_without_inventing_ids(self):
        spans = spans_for([tool(), tool(tool_call_id="nested", parent_call_id="outer"), tool(tool_call_id="")])
        self.assertEqual([attrs(s).get("gen_ai.tool.call.id") for s in spans[:-1]], ["call", "outer", None])

    def test_response_id_is_redacted_before_export(self):
        events = [{**model(), "response_id": SECRETS["github_token"]["core"]}, {**model(), "response_id": "resp_2"}]
        spans = spans_for(redact.redact_events(events, redact.ruleset(), []))
        self.assertEqual([attrs(s)["gen_ai.response.id"] for s in spans[:-1]], ["[REDACTED:github_token]", "resp_2"])

    def test_missing_child_prompt_does_not_inherit_the_parent_prompt(self):
        spans = spans_for([{"event": "turn_start", "prompt": "parent task"}, model("child")])
        self.assertNotIn("parent task", attrs(spans[0])["judgment.input"])

    def test_missing_parent_prompt_does_not_inherit_the_child_prompt(self):
        spans = spans_for([{"event": "subagent_start", "agent_id": "child", "prompt": "child task"}, model("child")])
        self.assertEqual(attrs(spans[-1])["judgment.input"], "")

    def test_reused_tool_ids_have_independent_start_times(self):
        start = {"event": "tool_start", "tool_call_id": "call"}
        spans = spans_for([start, {**start, "agent_id": "child"}, tool(), tool("child")])
        times = {s["parentSpanId"]: int(s["startTimeUnixNano"]) for s in spans if s["name"] == "read"}
        self.assertEqual(times[spans[-1]["spanId"]], 100_000_000)
        self.assertEqual(sorted(times.values()), [100_000_000, 101_000_000])

    def test_a_hidden_call_does_not_erase_another_agents_result(self):
        events = [tool("a", tool_input={"path": "private.txt"}, tool_output="private data"), tool("b")]
        results = redact.redact_events(events, redact.ruleset({"redactPaths": ["private.txt"]}), [])
        self.assertEqual(results[0]["tool_output"], "[REDACTED:custom_path]")
        self.assertEqual(results[1]["tool_output"], "result")

    def test_same_time_thoughts_keep_distinct_span_ids(self):
        spans = spans_for([{"event": "thought", "agent_id": a, "ts": 100, "output": "checking"} for a in ("a", "b")])
        self.assertEqual(len({s["spanId"] for s in spans}), len(spans))
