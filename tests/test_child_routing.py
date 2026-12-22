"""Focused subagent routing tests for nested spawns, late transcripts, async launches, and resumed children."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "core"))

from judgment_core.assemble import Fold  # noqa: E402


def hook(harness: str, kind: str, turn_id: str, **fields) -> dict:
    return {"harness": harness, "event": kind, "session_id": "s", "turn_id": turn_id, **fields}


class ChildRoutingTests(unittest.TestCase):
    def test_nested_explicit_spawn_binds_leaf_to_root_turn_and_holds_after_middle_stops(self):
        fold = Fold()
        fold.step(hook("codex", "turn_start", "t1", prompt="root"))
        fold.step(hook("codex", "tool", "t1", tool_name="spawn_agent", bind_agent="middle"))
        routed_spawn, _, _ = fold.step(hook("codex", "tool", "m_turn",
            agent_id="middle", tool_name="spawn_agent", bind_agent="leaf"))
        self.assertEqual(routed_spawn["turn_id"], "t1")
        self.assertEqual(fold.s["binds"].get("s\tleaf"), "t1")
        self.assertEqual(fold.s["pending"].get("s\tleaf"), "t1")

        fold.step(hook("codex", "turn_end", "t1", output="root done"))
        fold.step(hook("codex", "subagent_end", "m_turn", agent_id="middle"))
        self.assertTrue(fold.running("codex\ts\tt1"))

        fold.step(hook("codex", "turn_start", "t2", prompt="next"))
        for kind in ("subagent_start", "model", "tool"):
            routed, _, _ = fold.step(hook("codex", kind, "l_turn", agent_id="leaf"))
            self.assertEqual(routed["turn_id"], "t1")
        routed_end, ready, _ = fold.step(hook("codex", "subagent_end", "l_turn", agent_id="leaf"))
        self.assertEqual(routed_end["turn_id"], "t1")
        self.assertFalse(fold.running("codex\ts\tt1"))
        self.assertIn("codex\ts\tt1", ready)

    def test_nested_task_path_spawn_binds_leaf_to_root_turn_and_holds_after_middle_stops(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            middle_file = folder / "middle.jsonl"
            leaf_file = folder / "leaf.jsonl"
            middle_file.write_text(json.dumps({"agent_path": "/root/middle"}) + "\n", encoding="utf-8")
            leaf_file.write_text(json.dumps({"agent_path": "/root/middle/leaf"}) + "\n", encoding="utf-8")

            fold = Fold()
            fold.step(hook("codex", "turn_start", "t1", prompt="root"))
            fold.step(hook("codex", "tool", "t1", tool_name="spawn_agent", bind_task="/root/middle"))
            fold.step(hook("codex", "subagent_start", "m_turn",
                agent_id="middle", agent_transcript_path=str(middle_file)))
            fold.step(hook("codex", "tool", "m_turn",
                agent_id="middle", tool_name="spawn_agent", bind_task="/root/middle/leaf"))
            self.assertEqual(list(fold.s["spawn"].values()), ["t1"])

            fold.step(hook("codex", "turn_end", "t1", output="root done"))
            fold.step(hook("codex", "turn_start", "t2", prompt="next"))
            routed_start, _, _ = fold.step(hook("codex", "subagent_start", "l_turn",
                agent_id="leaf", transcript_path=str(middle_file), agent_transcript_path=str(leaf_file)))
            self.assertEqual(routed_start["turn_id"], "t1")

            fold.step(hook("codex", "subagent_end", "m_turn", agent_id="middle"))
            self.assertTrue(fold.running("codex\ts\tt1"))

            routed_end, ready, _ = fold.step(hook("codex", "subagent_end", "l_turn", agent_id="leaf"))
            self.assertEqual(routed_end["turn_id"], "t1")
            self.assertFalse(fold.running("codex\ts\tt1"))
            self.assertIn("codex\ts\tt1", ready)

    def test_late_codex_start_reads_agent_transcript_path_and_keeps_legacy_fallback(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            parent_file = folder / "parent.jsonl"
            child_file = folder / "child.jsonl"
            empty_child = folder / "empty.jsonl"
            legacy_file = folder / "legacy.jsonl"
            unrelated_file = folder / "rollout-unrelated-worker.jsonl"

            parent_file.write_text(json.dumps({"type": "session_meta", "payload": {"id": "s", "agent_path": "/root/parent-wrong"}}) + "\n", encoding="utf-8")
            child_file.write_text(json.dumps({"agent_path": "/root/child-one"}) + "\n", encoding="utf-8")
            empty_child.write_text(json.dumps({"type": "session_meta", "payload": {"id": "c2"}}) + "\n", encoding="utf-8")
            legacy_file.write_text(json.dumps({"agent_path": "/root/legacy-child"}) + "\n", encoding="utf-8")
            unrelated_file.write_text(json.dumps({"agent_path": "/root/unrelated-task"}) + "\n", encoding="utf-8")

            fold = Fold()
            fold.step(hook("codex", "turn_start", "t0", prompt="zero"))
            fold.step(hook("codex", "tool", "t0", bind_task="/root/parent-wrong"))
            fold.step(hook("codex", "turn_end", "t0"))

            fold.step(hook("codex", "turn_start", "t1", prompt="first"))
            for task in ("/root/child-one", "/root/legacy-child", "/root/unrelated-task"):
                fold.step(hook("codex", "tool", "t1", bind_task=task))
            fold.step(hook("codex", "turn_end", "t1"))
            fold.step(hook("codex", "turn_start", "t2", prompt="second"))

            # Prefer the explicit child transcript.
            routed_child, _, _ = fold.step(hook("codex", "subagent_start", "c1_turn",
                agent_id="c1", transcript_path=str(parent_file), agent_transcript_path=str(child_file)))
            self.assertEqual(routed_child["turn_id"], "t1")

            # When agent_transcript_path is present without agent_path, do not read parent transcript_path.
            routed_empty, _, _ = fold.step(hook("codex", "subagent_start", "c2_turn",
                agent_id="c2", transcript_path=str(parent_file), agent_transcript_path=str(empty_child)))
            self.assertEqual(routed_empty["turn_id"], "t2")

            # Legacy fallback reads transcript_path when agent_transcript_path is absent.
            routed_legacy, _, _ = fold.step(hook("codex", "subagent_start", "c3_turn",
                agent_id="c3", transcript_path=str(legacy_file)))
            self.assertEqual(routed_legacy["turn_id"], "t1")

            # Arbitrary agent IDs or glob characters must never select unrelated files.
            for bad_id, bad_path in (("*", ""), ("[a-z]*", ""), ("worker", ""), ("../rollout-unrelated-worker", ""), ("c4", str(folder / "*.jsonl"))):
                routed_bad, _, _ = fold.step(hook("codex", "subagent_start", "bad_turn",
                    agent_id=bad_id, transcript_path=str(parent_file), agent_transcript_path=bad_path))
                self.assertEqual(routed_bad["turn_id"], "t2")

    def test_codex_followup_without_a_start_uses_the_recorded_root_turn(self):
        for delayed in (False, True):
            with self.subTest(delayed=delayed), tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "rollout-child.jsonl"
                meta = {"type": "session_meta", "payload": {"id": "child", "session_id": "s"}}
                path.write_text(json.dumps(meta) + "\n")
                child = {"agent_id": "child", "transcript_path": str(path)}
                fold = Fold()
                fold.step(hook("codex", "turn_start", "first"))
                fold.step(hook("codex", "subagent_start", "local-1", **child))
                fold.step(hook("codex", "subagent_end", "local-1", **child))
                fold.step(hook("codex", "turn_end", "first"))
                fold.step(hook("codex", "turn_start", "next"))
                # The follow-up has no SubagentStart. Its first hook can precede the rollout.
                if delayed:
                    fold.step(hook("codex", "model_start", "local-2", **child))
                with path.open("a") as log:
                    for turn, root in (("local-1", "first"), ("local-2", "next")):
                        start = {"type": "task_started", "turn_id": turn, "turn_attribution": {"root_turn_id": root}}
                        print(json.dumps({"type": "event_msg", "payload": start}), file=log)
                        print(json.dumps({"type": "turn_context", "payload": {"turn_id": turn}}), file=log)
                if not delayed:
                    request, _, _ = fold.step(hook("codex", "model_start", "local-2", **child))
                    self.assertEqual(request["turn_id"], "next")
                reply, _, _ = fold.step(hook("codex", "model", "local-2", **child))
                self.assertEqual(reply["turn_id"], "next")
                self.assertTrue(fold.running("codex\ts\tnext"))
                late, _, _ = fold.step(hook("codex", "subagent_end", "local-1", **child))
                self.assertEqual(late["turn_id"], "first")
                self.assertTrue(fold.running("codex\ts\tnext"))
                end, _, _ = fold.step(hook("codex", "subagent_end", "local-2", **child))
                self.assertEqual(end["turn_id"], "next")
                self.assertFalse(fold.running("codex\ts\tnext"))

    def test_only_child_metadata_can_supply_a_task_path(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "child.jsonl"
            for head in (
                {"type": "session_meta", "payload": {"id": "another", "agent_path": "target"}},
                {"type": "session_meta", "payload": {"id": "child", "other": {"agent_path": "target"}}},
                {"type": "response_item", "payload": {"agent_path": "target"}},
            ):
                with self.subTest(head=head):
                    source.write_text(json.dumps(head) + "\n")
                    fold = Fold()
                    fold.step(hook("codex", "tool", "old", bind_task="target"))
                    fold.step(hook("codex", "turn_start", "new"))
                    child, _, _ = fold.step(hook("codex", "subagent_start", "local",
                                                 agent_id="child", agent_transcript_path=str(source)))
                    self.assertEqual(child["turn_id"], "new")

    def test_a_nested_child_stays_with_its_parent_when_a_tool_opens_the_next_turn(self):
        fold = Fold()
        fold.step(hook("claude-code", "turn_start", "first"))
        fold.step(hook("claude-code", "subagent_start", "first", agent_id="middle"))
        fold.step(hook("claude-code", "turn_end", "first"))
        fold.step(hook("claude-code", "tool", "next"))
        sibling, _, _ = fold.step(hook("claude-code", "subagent_start", "local", agent_id="sibling"))
        leaf, _, _ = fold.step(hook("claude-code", "subagent_start", "local",
                                    agent_id="leaf", parent_agent_id="middle"))
        self.assertEqual(sibling["turn_id"], "next")
        self.assertEqual(leaf["turn_id"], "first")

    def test_claude_async_launch_holds_turn_before_start_and_ignores_missing_id_or_duplicate_late_events(self):
        fold = Fold()
        fold.step(hook("claude-code", "turn_start", "p1", prompt="go"))
        # A tool call ID cannot identify the child.
        fold.step(hook("claude-code", "tool", "p1", tool_name="Agent", tool_call_id="tu_missing"))
        fold.step(hook("claude-code", "subagent_prompt", "p1",
            agent_id="tu_missing", tool_call_id="tu_missing", prompt="no id"))
        self.assertFalse(fold.running("claude-code\ts\tp1"))

        # The launch can identify a child before SubagentStart.
        fold.step(hook("claude-code", "subagent_prompt", "p1",
            agent_id="child1", tool_call_id="tu_real", prompt="background check"))
        fold.step(hook("claude-code", "turn_end", "p1", output="launched"))
        self.assertTrue(fold.running("claude-code\ts\tp1"))

        # A late start still belongs to the first turn.
        fold.step(hook("claude-code", "turn_start", "p2", prompt="next"))
        routed_start, _, _ = fold.step(hook("claude-code", "subagent_start", "p2", agent_id="child1"))
        self.assertEqual(routed_start["turn_id"], "p1")
        routed_end, ready, _ = fold.step(hook("claude-code", "subagent_end", "p2", agent_id="child1"))
        self.assertEqual(routed_end["turn_id"], "p1")
        self.assertFalse(fold.running("claude-code\ts\tp1"))
        self.assertIn("claude-code\ts\tp1", ready)

        # A duplicate event must not reopen a completed child.
        for duplicate in (
            hook("claude-code", "tool", "p1", tool_name="Agent", bind_agent="child1"),
            hook("claude-code", "subagent_prompt", "p1", agent_id="child1", tool_call_id="tu_real"),
            hook("claude-code", "subagent_start", "p1", agent_id="child1"),
        ):
            routed_dup, _, _ = fold.step(duplicate)
            self.assertEqual(routed_dup["turn_id"], "p1")
            self.assertFalse(fold.running("claude-code\ts\tp1"))
            self.assertFalse(fold.running("claude-code\ts\tp2"))

    def test_duplicate_late_start_on_same_open_turn_does_not_reopen_finished_child(self):
        fold = Fold()
        fold.step(hook("claude-code", "turn_start", "p1", prompt="go"))
        fold.step(hook("claude-code", "subagent_start", "p1", agent_id="c"))
        fold.step(hook("claude-code", "subagent_end", "p1", agent_id="c"))
        self.assertFalse(fold.running("claude-code\ts\tp1"))

        fold.step(hook("claude-code", "subagent_start", "p1", agent_id="c"))
        self.assertFalse(fold.running("claude-code\ts\tp1"))

    def test_resumed_child_rebinds_on_positive_evidence_while_preserving_late_and_pending_work(self):
        fold = Fold()
        fold.step(hook("claude-code", "turn_start", "p1", prompt="first"))
        fold.step(hook("claude-code", "subagent_start", "p1", agent_id="resumed"))
        fold.step(hook("claude-code", "subagent_end", "p1", agent_id="resumed", output="done 1"))
        fold.step(hook("claude-code", "subagent_start", "p1", agent_id="late_done"))
        fold.step(hook("claude-code", "subagent_end", "p1", agent_id="late_done", output="done late"))
        fold.step(hook("claude-code", "subagent_start", "p1", agent_id="still_running"))
        fold.step(hook("claude-code", "turn_end", "p1", output="turn 1"))

        fold.step(hook("claude-code", "turn_start", "p2", prompt="second"))

        # This child resumes on p2 without another SubagentStart.
        for kind in ("subagent_prompt", "model", "tool", "subagent_end"):
            routed_resumed, _, _ = fold.step(hook("claude-code", kind, "p2", agent_id="resumed"))
            self.assertEqual(routed_resumed["turn_id"], "p2", kind)
            if kind == "subagent_prompt":
                self.assertTrue(fold.running("claude-code\ts\tp2"))
        self.assertFalse(fold.running("claude-code\ts\tp2"))

        # A late result alone cannot move this child to p2.
        for late_turn in ("p1", "s", "child_own_turn", ""):
            routed_late, _, _ = fold.step(hook("claude-code", "tool", late_turn, agent_id="late_done"))
            self.assertEqual(routed_late["turn_id"], "p1")

        # An active child stays on p1 even if its event carries p2.
        routed_pending, _, _ = fold.step(hook("claude-code", "tool", "p2", agent_id="still_running"))
        self.assertEqual(routed_pending["turn_id"], "p1")
        routed_pending_end, _, _ = fold.step(hook("claude-code", "subagent_end", "p2", agent_id="still_running"))
        self.assertEqual(routed_pending_end["turn_id"], "p1")

    def test_saved_fold_state_preserves_finished_guard_and_resumed_rebind(self):
        fold = Fold()
        fold.step(hook("claude-code", "turn_start", "p1", prompt="first", ts=1000))
        fold.step(hook("claude-code", "tool", "p1", tool_name="Agent", bind_agent="c1", ts=1010))
        fold.step(hook("claude-code", "subagent_end", "p1", agent_id="c1", ts=1020))
        fold.step(hook("claude-code", "turn_end", "p1", ts=1030))
        saved = json.loads(json.dumps(fold.state(1050, {"claude-code\ts\tp1"})))

        reloaded = Fold(saved)
        reloaded.step(hook("claude-code", "subagent_start", "p1", agent_id="c1", ts=1060))
        self.assertFalse(reloaded.running("claude-code\ts\tp1"))

        reloaded.step(hook("claude-code", "turn_start", "p2", prompt="second", ts=2000))
        routed_model, _, _ = reloaded.step(hook("claude-code", "model", "p2", agent_id="c1", ts=2010))
        routed_end, _, _ = reloaded.step(hook("claude-code", "subagent_end", "p2", agent_id="c1", ts=2020))
        self.assertEqual(routed_model["turn_id"], "p2")
        self.assertEqual(routed_end["turn_id"], "p2")

    def test_cursor_background_and_child_routing_stay_intact(self):
        fold = Fold()
        fold.step(hook("cursor", "turn_start", "g1", session_id="conv", prompt="run bg"))
        fold.step(hook("cursor", "tool_start", "g1",
            session_id="conv", tool_name="Task", tool_call_id="tc1", task_pending=True))
        child_tool, _, _ = fold.step(hook("cursor", "tool", "cg1",
            session_id="child_conv", transcript_path="/tmp/conv/subagents/child_conv.jsonl", tool_name="Shell"))
        self.assertEqual((child_tool["session_id"], child_tool["turn_id"], child_tool["agent_id"]), ("conv", "g1", "child_conv"))
        fold.step(hook("cursor", "tool", "g1",
            session_id="conv", tool_name="Task", bind_agent="child_conv", background=True))
        fold.step(hook("cursor", "subagent_end", "g1", session_id="conv", agent_id="child_conv", background=True))
        fold.step(hook("cursor", "turn_end", "g1", session_id="conv", output="launched"))
        self.assertTrue(fold.running("cursor\tconv\tg1"))

        wake_model, _, _ = fold.step(hook("cursor", "model", "g2", session_id="conv", output="bg summary"))
        self.assertEqual(wake_model["turn_id"], "g1")
        wake_end, ready, _ = fold.step(hook("cursor", "turn_end", "g2", session_id="conv", output="bg done"))
        self.assertEqual(wake_end["turn_id"], "g1")
        self.assertFalse(fold.running("cursor\tconv\tg1"))
        self.assertIn("cursor\tconv\tg1", ready)


if __name__ == "__main__":
    unittest.main()
