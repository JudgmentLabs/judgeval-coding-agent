"""Focused subagent routing tests for nested spawns, late transcripts, async launches, and resumed children."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from judgment_core.assemble import Fold


class ChildRoutingTests(unittest.TestCase):
    def test_nested_explicit_spawn_binds_leaf_to_root_turn_and_holds_after_middle_stops(self):
        fold = Fold()
        fold.step({"harness": "codex", "event": "turn_start", "session_id": "s", "turn_id": "t1", "prompt": "root"})
        fold.step({"harness": "codex", "event": "tool", "session_id": "s", "turn_id": "t1", "tool_name": "spawn_agent", "bind_agent": "middle"})
        routed_spawn, _, _ = fold.step({
            "harness": "codex",
            "event": "tool",
            "session_id": "s",
            "turn_id": "m_turn",
            "agent_id": "middle",
            "tool_name": "spawn_agent",
            "bind_agent": "leaf",
        })
        self.assertEqual(routed_spawn["turn_id"], "t1")
        self.assertEqual(fold.s["binds"].get("s\tleaf"), "t1")
        self.assertEqual(fold.s["pending"].get("s\tleaf"), "t1")

        fold.step({"harness": "codex", "event": "turn_end", "session_id": "s", "turn_id": "t1", "output": "root done"})
        fold.step({"harness": "codex", "event": "subagent_end", "session_id": "s", "turn_id": "m_turn", "agent_id": "middle"})
        self.assertTrue(fold.running("codex\ts\tt1"))

        fold.step({"harness": "codex", "event": "turn_start", "session_id": "s", "turn_id": "t2", "prompt": "next"})
        for kind in ("subagent_start", "model", "tool"):
            routed, _, _ = fold.step({"harness": "codex", "event": kind, "session_id": "s", "turn_id": "l_turn", "agent_id": "leaf"})
            self.assertEqual(routed["turn_id"], "t1")
        routed_end, ready, _ = fold.step({"harness": "codex", "event": "subagent_end", "session_id": "s", "turn_id": "l_turn", "agent_id": "leaf"})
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
            fold.step({"harness": "codex", "event": "turn_start", "session_id": "s", "turn_id": "t1", "prompt": "root"})
            fold.step({"harness": "codex", "event": "tool", "session_id": "s", "turn_id": "t1", "tool_name": "spawn_agent", "bind_task": "/root/middle"})
            fold.step({
                "harness": "codex",
                "event": "subagent_start",
                "session_id": "s",
                "turn_id": "m_turn",
                "agent_id": "middle",
                "agent_transcript_path": str(middle_file),
            })
            fold.step({
                "harness": "codex",
                "event": "tool",
                "session_id": "s",
                "turn_id": "m_turn",
                "agent_id": "middle",
                "tool_name": "spawn_agent",
                "bind_task": "/root/middle/leaf",
            })
            self.assertEqual(list(fold.s["spawn"].values()), ["t1"])

            fold.step({"harness": "codex", "event": "turn_end", "session_id": "s", "turn_id": "t1", "output": "root done"})
            fold.step({"harness": "codex", "event": "turn_start", "session_id": "s", "turn_id": "t2", "prompt": "next"})
            routed_start, _, _ = fold.step({
                "harness": "codex",
                "event": "subagent_start",
                "session_id": "s",
                "turn_id": "l_turn",
                "agent_id": "leaf",
                "transcript_path": str(middle_file),
                "agent_transcript_path": str(leaf_file),
            })
            self.assertEqual(routed_start["turn_id"], "t1")

            fold.step({"harness": "codex", "event": "subagent_end", "session_id": "s", "turn_id": "m_turn", "agent_id": "middle"})
            self.assertTrue(fold.running("codex\ts\tt1"))

            routed_end, ready, _ = fold.step({"harness": "codex", "event": "subagent_end", "session_id": "s", "turn_id": "l_turn", "agent_id": "leaf"})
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
            fold.step({"harness": "codex", "event": "turn_start", "session_id": "s", "turn_id": "t0", "prompt": "zero"})
            fold.step({"harness": "codex", "event": "tool", "session_id": "s", "turn_id": "t0", "bind_task": "/root/parent-wrong"})
            fold.step({"harness": "codex", "event": "turn_end", "session_id": "s", "turn_id": "t0"})

            fold.step({"harness": "codex", "event": "turn_start", "session_id": "s", "turn_id": "t1", "prompt": "first"})
            for task in ("/root/child-one", "/root/legacy-child", "/root/unrelated-task"):
                fold.step({"harness": "codex", "event": "tool", "session_id": "s", "turn_id": "t1", "bind_task": task})
            fold.step({"harness": "codex", "event": "turn_end", "session_id": "s", "turn_id": "t1"})
            fold.step({"harness": "codex", "event": "turn_start", "session_id": "s", "turn_id": "t2", "prompt": "second"})

            # Explicit agent_transcript_path reads the child file, not transcript_path.
            routed_child, _, _ = fold.step({
                "harness": "codex",
                "event": "subagent_start",
                "session_id": "s",
                "turn_id": "c1_turn",
                "agent_id": "c1",
                "transcript_path": str(parent_file),
                "agent_transcript_path": str(child_file),
            })
            self.assertEqual(routed_child["turn_id"], "t1")

            # When agent_transcript_path is present without agent_path, do not read parent transcript_path.
            routed_empty, _, _ = fold.step({
                "harness": "codex",
                "event": "subagent_start",
                "session_id": "s",
                "turn_id": "c2_turn",
                "agent_id": "c2",
                "transcript_path": str(parent_file),
                "agent_transcript_path": str(empty_child),
            })
            self.assertEqual(routed_empty["turn_id"], "t2")

            # Legacy fallback reads transcript_path when agent_transcript_path is absent.
            routed_legacy, _, _ = fold.step({
                "harness": "codex",
                "event": "subagent_start",
                "session_id": "s",
                "turn_id": "c3_turn",
                "agent_id": "c3",
                "transcript_path": str(legacy_file),
            })
            self.assertEqual(routed_legacy["turn_id"], "t1")

            # Arbitrary agent IDs or glob characters must never select unrelated files.
            for bad_id, bad_path in (("*", ""), ("[a-z]*", ""), ("worker", ""), ("../rollout-unrelated-worker", ""), ("c4", str(folder / "*.jsonl"))):
                routed_bad, _, _ = fold.step({
                    "harness": "codex",
                    "event": "subagent_start",
                    "session_id": "s",
                    "turn_id": "bad_turn",
                    "agent_id": bad_id,
                    "transcript_path": str(parent_file),
                    "agent_transcript_path": bad_path,
                })
                self.assertEqual(routed_bad["turn_id"], "t2")

    def test_codex_followup_without_a_start_uses_the_recorded_root_turn(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "rollout-child.jsonl"
            rows = [{"type": "session_meta", "payload": {"id": "child", "session_id": "s", "agent_path": "/root/station"}}]
            for child, root in (("local-1", "first"), ("local-2", "next")):
                rows.append({"type": "event_msg", "payload": {"type": "task_started", "turn_id": child,
                                                             "turn_attribution": {"root_turn_id": root}}})
                rows.append({"type": "turn_context", "payload": {"turn_id": child}})
            path.write_text("".join(json.dumps(row) + "\n" for row in rows))

            base = {"harness": "codex", "session_id": "s"}
            child = {**base, "agent_id": "child", "turn_id": "local-1", "transcript_path": str(path)}
            fold = Fold()
            fold.step({**base, "event": "turn_start", "turn_id": "first"})
            fold.step({**child, "event": "subagent_start"})
            fold.step({**child, "event": "subagent_end"})
            fold.step({**base, "event": "turn_end", "turn_id": "first"})
            fold.step({**base, "event": "turn_start", "turn_id": "next"})
            # The native client emits no second SubagentStart for a follow-up.
            resumed = {**child, "turn_id": "local-2"}
            for kind in ("model_start", "model"):
                event, _, _ = fold.step({**resumed, "event": kind})
                self.assertEqual(event["turn_id"], "next")
            self.assertTrue(fold.running("codex\ts\tnext"))
            late, _, _ = fold.step({**child, "event": "subagent_end"})
            self.assertEqual(late["turn_id"], "first")
            self.assertTrue(fold.running("codex\ts\tnext"))
            end, _, _ = fold.step({**resumed, "event": "subagent_end", "agent_transcript_path": str(path)})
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
                    base = {"harness": "codex", "session_id": "s"}
                    fold.step({**base, "event": "tool", "turn_id": "old", "bind_task": "target"})
                    fold.step({**base, "event": "turn_start", "turn_id": "new"})
                    child, _, _ = fold.step({**base, "event": "subagent_start", "turn_id": "local",
                                             "agent_id": "child", "agent_transcript_path": str(source)})
                    self.assertEqual(child["turn_id"], "new")

    def test_claude_async_launch_holds_turn_before_start_and_ignores_missing_id_or_duplicate_late_events(self):
        fold = Fold()
        fold.step({"harness": "claude-code", "event": "turn_start", "session_id": "s", "turn_id": "p1", "prompt": "go"})
        # Missing child ID must not manufacture a pending child from tool_call_id.
        fold.step({"harness": "claude-code", "event": "tool", "session_id": "s", "turn_id": "p1", "tool_name": "Agent", "tool_call_id": "tu_missing"})
        fold.step({
            "harness": "claude-code",
            "event": "subagent_prompt",
            "session_id": "s",
            "turn_id": "p1",
            "agent_id": "tu_missing",
            "tool_call_id": "tu_missing",
            "prompt": "no id",
        })
        self.assertFalse(fold.running("claude-code\ts\tp1"))

        # Async launch with actual child ID binds child as pending before SubagentStart.
        fold.step({
            "harness": "claude-code",
            "event": "subagent_prompt",
            "session_id": "s",
            "turn_id": "p1",
            "agent_id": "child1",
            "tool_call_id": "tu_real",
            "prompt": "background check",
        })
        fold.step({"harness": "claude-code", "event": "turn_end", "session_id": "s", "turn_id": "p1", "output": "launched"})
        self.assertTrue(fold.running("claude-code\ts\tp1"))

        # Stop preceded SubagentStart, and p2 opened; child1 stays on p1.
        fold.step({"harness": "claude-code", "event": "turn_start", "session_id": "s", "turn_id": "p2", "prompt": "next"})
        routed_start, _, _ = fold.step({"harness": "claude-code", "event": "subagent_start", "session_id": "s", "turn_id": "p2", "agent_id": "child1"})
        self.assertEqual(routed_start["turn_id"], "p1")
        routed_end, ready, _ = fold.step({"harness": "claude-code", "event": "subagent_end", "session_id": "s", "turn_id": "p2", "agent_id": "child1"})
        self.assertEqual(routed_end["turn_id"], "p1")
        self.assertFalse(fold.running("claude-code\ts\tp1"))
        self.assertIn("claude-code\ts\tp1", ready)

        # Duplicate late events on p1 must not reopen finished child1.
        for duplicate in (
            {"harness": "claude-code", "event": "tool", "session_id": "s", "turn_id": "p1", "tool_name": "Agent", "bind_agent": "child1"},
            {"harness": "claude-code", "event": "subagent_prompt", "session_id": "s", "turn_id": "p1", "agent_id": "child1", "tool_call_id": "tu_real"},
            {"harness": "claude-code", "event": "subagent_start", "session_id": "s", "turn_id": "p1", "agent_id": "child1"},
        ):
            routed_dup, _, _ = fold.step(duplicate)
            self.assertEqual(routed_dup["turn_id"], "p1")
            self.assertFalse(fold.running("claude-code\ts\tp1"))
            self.assertFalse(fold.running("claude-code\ts\tp2"))

    def test_duplicate_late_start_on_same_open_turn_does_not_reopen_finished_child(self):
        fold = Fold()
        fold.step({"harness": "claude-code", "event": "turn_start", "session_id": "s", "turn_id": "p1", "prompt": "go"})
        fold.step({"harness": "claude-code", "event": "subagent_start", "session_id": "s", "turn_id": "p1", "agent_id": "c"})
        fold.step({"harness": "claude-code", "event": "subagent_end", "session_id": "s", "turn_id": "p1", "agent_id": "c"})
        self.assertFalse(fold.running("claude-code\ts\tp1"))

        fold.step({"harness": "claude-code", "event": "subagent_start", "session_id": "s", "turn_id": "p1", "agent_id": "c"})
        self.assertFalse(fold.running("claude-code\ts\tp1"))

    def test_resumed_child_rebinds_on_positive_evidence_while_preserving_late_and_pending_work(self):
        fold = Fold()
        fold.step({"harness": "claude-code", "event": "turn_start", "session_id": "s", "turn_id": "p1", "prompt": "first"})
        fold.step({"harness": "claude-code", "event": "subagent_start", "session_id": "s", "turn_id": "p1", "agent_id": "resumed"})
        fold.step({"harness": "claude-code", "event": "subagent_end", "session_id": "s", "turn_id": "p1", "agent_id": "resumed", "output": "done 1"})
        fold.step({"harness": "claude-code", "event": "subagent_start", "session_id": "s", "turn_id": "p1", "agent_id": "late_done"})
        fold.step({"harness": "claude-code", "event": "subagent_end", "session_id": "s", "turn_id": "p1", "agent_id": "late_done", "output": "done late"})
        fold.step({"harness": "claude-code", "event": "subagent_start", "session_id": "s", "turn_id": "p1", "agent_id": "still_running"})
        fold.step({"harness": "claude-code", "event": "turn_end", "session_id": "s", "turn_id": "p1", "output": "turn 1"})

        fold.step({"harness": "claude-code", "event": "turn_start", "session_id": "s", "turn_id": "p2", "prompt": "second"})

        # Stopped child resumed on p2 without SubagentStart rebinds all events to p2.
        for kind in ("subagent_prompt", "model", "tool", "subagent_end"):
            routed_resumed, _, _ = fold.step({"harness": "claude-code", "event": kind, "session_id": "s", "turn_id": "p2", "agent_id": "resumed"})
            self.assertEqual(routed_resumed["turn_id"], "p2", kind)
            if kind == "subagent_prompt":
                self.assertTrue(fold.running("claude-code\ts\tp2"))
        self.assertFalse(fold.running("claude-code\ts\tp2"))

        # Genuinely late results for late_done without positive p2 evidence stay on p1.
        for late_turn in ("p1", "s", "child_own_turn", ""):
            routed_late, _, _ = fold.step({"harness": "claude-code", "event": "tool", "session_id": "s", "turn_id": late_turn, "agent_id": "late_done"})
            self.assertEqual(routed_late["turn_id"], "p1")

        # Pending agent still_running stays on p1 even if its event carries p2.
        routed_pending, _, _ = fold.step({"harness": "claude-code", "event": "tool", "session_id": "s", "turn_id": "p2", "agent_id": "still_running"})
        self.assertEqual(routed_pending["turn_id"], "p1")
        routed_pending_end, _, _ = fold.step({"harness": "claude-code", "event": "subagent_end", "session_id": "s", "turn_id": "p2", "agent_id": "still_running"})
        self.assertEqual(routed_pending_end["turn_id"], "p1")

    def test_saved_fold_state_preserves_finished_guard_and_resumed_rebind(self):
        fold = Fold()
        fold.step({"harness": "claude-code", "event": "turn_start", "session_id": "s", "turn_id": "p1", "prompt": "first", "ts": 1000})
        fold.step({"harness": "claude-code", "event": "tool", "session_id": "s", "turn_id": "p1", "tool_name": "Agent", "bind_agent": "c1", "ts": 1010})
        fold.step({"harness": "claude-code", "event": "subagent_end", "session_id": "s", "turn_id": "p1", "agent_id": "c1", "ts": 1020})
        fold.step({"harness": "claude-code", "event": "turn_end", "session_id": "s", "turn_id": "p1", "ts": 1030})
        saved = json.loads(json.dumps(fold.state(1050, {"claude-code\ts\tp1"})))

        reloaded = Fold(saved)
        reloaded.step({"harness": "claude-code", "event": "subagent_start", "session_id": "s", "turn_id": "p1", "agent_id": "c1", "ts": 1060})
        self.assertFalse(reloaded.running("claude-code\ts\tp1"))

        reloaded.step({"harness": "claude-code", "event": "turn_start", "session_id": "s", "turn_id": "p2", "prompt": "second", "ts": 2000})
        routed_model, _, _ = reloaded.step({"harness": "claude-code", "event": "model", "session_id": "s", "turn_id": "p2", "agent_id": "c1", "ts": 2010})
        routed_end, _, _ = reloaded.step({"harness": "claude-code", "event": "subagent_end", "session_id": "s", "turn_id": "p2", "agent_id": "c1", "ts": 2020})
        self.assertEqual(routed_model["turn_id"], "p2")
        self.assertEqual(routed_end["turn_id"], "p2")

    def test_cursor_background_and_child_routing_stay_intact(self):
        fold = Fold()
        fold.step({"harness": "cursor", "event": "turn_start", "session_id": "conv", "turn_id": "g1", "prompt": "run bg"})
        fold.step({"harness": "cursor", "event": "tool_start", "session_id": "conv", "turn_id": "g1", "tool_name": "Task", "tool_call_id": "tc1", "task_pending": True})
        child_tool, _, _ = fold.step({
            "harness": "cursor",
            "event": "tool",
            "session_id": "child_conv",
            "turn_id": "cg1",
            "transcript_path": "/tmp/conv/subagents/child_conv.jsonl",
            "tool_name": "Shell",
        })
        self.assertEqual((child_tool["session_id"], child_tool["turn_id"], child_tool["agent_id"]), ("conv", "g1", "child_conv"))
        fold.step({
            "harness": "cursor",
            "event": "tool",
            "session_id": "conv",
            "turn_id": "g1",
            "tool_name": "Task",
            "bind_agent": "child_conv",
            "background": True,
        })
        fold.step({
            "harness": "cursor",
            "event": "subagent_end",
            "session_id": "conv",
            "turn_id": "g1",
            "agent_id": "child_conv",
            "background": True,
        })
        fold.step({"harness": "cursor", "event": "turn_end", "session_id": "conv", "turn_id": "g1", "output": "launched"})
        self.assertTrue(fold.running("cursor\tconv\tg1"))

        wake_model, _, _ = fold.step({"harness": "cursor", "event": "model", "session_id": "conv", "turn_id": "g2", "output": "bg summary"})
        self.assertEqual(wake_model["turn_id"], "g1")
        wake_end, ready, _ = fold.step({"harness": "cursor", "event": "turn_end", "session_id": "conv", "turn_id": "g2", "output": "bg done"})
        self.assertEqual(wake_end["turn_id"], "g1")
        self.assertFalse(fold.running("cursor\tconv\tg1"))
        self.assertIn("cursor\tconv\tg1", ready)


if __name__ == "__main__":
    unittest.main()
