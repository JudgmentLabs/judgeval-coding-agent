# Codex

This plugin sends a Codex session to Judgment when the project opts in. Install it, then follow the project setup in the repository README.

## Install

Add this repository as a plugin marketplace, then install the plugin:

```bash
codex plugin marketplace add https://github.com/JudgmentLabs/judgeval-coding-agent.git
codex plugin add judgment-tracing@judgment-tracing
```

Codex runs a plugin's hooks only after you trust them. Start Codex and trust the Judgment hooks when it asks, or review them with `/hooks`. Codex saves that trust, so later sessions, `codex exec` included, run the hooks without asking. The plugin also adds the `$judgment` skill, so Codex suggests the session command as you type.

If you installed an earlier version by writing its hooks into `~/.codex/hooks.json`, or into a project's `.codex/hooks.json`, remove those entries and keep your other hooks. With both in place, every event is recorded twice.

Codex 0.179 runs the `PreModelRequest` and `PostModelRequest` hooks. These hooks report model activity without the message history. The sender reads that history from the local rollout file.

Hook reference: [Hooks](https://developers.openai.com/codex/hooks).

## Update

Codex checks the marketplace when a session starts and installs a new release on its own. To update right away, run:

```bash
codex plugin marketplace upgrade judgment-tracing
```

Open `/hooks` after an update. Codex can request approval again when the plugin content changes. Until you approve the hooks, a headless session can finish without a trace.

## Turn a session on or off

Codex rejects `/judgment off` before the tracing hook runs. Skills are invoked with `$`. This plugin ships a `judgment` skill. Type one of these:

```text
$judgment off
$judgment on
$judgment status
```

The hook blocks that prompt, so Codex does not run the skill as a task. The reply is the tracing state for this conversation only. The skill does not run on its own. See [Build skills](https://developers.openai.com/codex/skills).

## What this plugin can see

| Field | Where it comes from |
| --- | --- |
| Prompt | `UserPromptSubmit` `prompt` |
| Final answer | `Stop` `last_assistant_message` |
| Tool arguments and result | `PostToolUse` `tool_input` and `tool_response` |
| Model requests, text, and tokens | The rollout at `transcript_path` |
| Subagent task and answer | The child rollout and `SubagentStop` `last_assistant_message` |

The sender uses `token_usage_record` for each model response. It uses `token_count` if the rollout lacks that record. A second usage event for the same response does not add a span. The sender keeps the response ID, model, and token counts for each request. It subtracts cached input tokens from the input total. A failed attempt can have a separate error span.

If a project rule hides a shell call, the sender also hides the enclosing `exec` script and its result. The same rule covers later `wait` calls for that cell and a script that collects the result with `write_stdin`. If several scripts overlap, the sender hides each possible match. It keeps the call ID and rule name in the local index. Later requests and child histories keep the placeholders. The rule does not remove the rest of the turn. A project rule must also cover sensitive text that appears in prompts or answers.

A failed attempt can have a hook record without a rollout response. The sender uses the last eligible input before that attempt. An identified compaction does not count as a model reply.

Each model input includes the available history since compaction. The rollout can omit tool definitions or instructions that Codex sent to the provider. If the turn ID does not match, the sender uses only the available hook data and eligible history.

A shell command is one tool span, built from `PreToolUse` and `PostToolUse`. In code mode the model calls `exec` with a script, and each command the script runs has its own hooks. That `exec` call stays in the llm output, and the command becomes the tool span. An `exec` call that runs no hooked command becomes its own tool span, from the rollout. Hosted tools such as web search do not run these hooks, so they do not become tool spans.

`transcript_path` is not a stable format. See [Hooks](https://developers.openai.com/codex/hooks). A resumed session reads only the current turn, matched by turn id or by the prompt.

A subagent has a separate conversation in the same session. Its model calls and tools appear under its agent span. The child rollout identifies its parent and can contain a copy of the parent's history. The sender counts only the child's own calls. Follow-up tasks for the same child stay in its conversation. Messages from another agent stay in the order that the recipient received them.

A nested child can inherit calls from several ancestors. When Codex provides `subagent_history_start_ordinal`, the sender uses that boundary to separate inherited history from the child’s work.

The child can inherit a pending `spawn_agent` call. Codex sends `aborted` as its result in the child's input. The parent keeps the actual launch result. This marker does not indicate a failed launch.

With `multi_agent_v2`, the child can receive encrypted content in a `NEW_TASK` message. The sender substitutes `[encrypted]` for that content. The parent can still record the task text in its tool arguments. Use project redaction rules for sensitive text.

A background child can finish after the parent turn ends. When the child is already running at `Stop`, the turn waits and is sent once, with the child, after the child stops. When the child starts after `Stop`, the turn is sent at `Stop` and sent again as the child reports, on the same trace with a higher `judgment.update_id`.

Either way the child stays in the parent trace. It is not a second `codex turn`. `spawn_agent` and `wait_agent` are tool spans on the parent.

The trace root is `codex turn`. Follow-up prompts are new traces with the same `judgment.session_id`. Anything else in the rollout is ignored. The rollout is read when the trace is sent, not on the hook path.

## Try it from the CLI

Install the plugin first, as above. Then use a temporary git repo.

```bash
mkdir /tmp/judgment-codex && cd /tmp/judgment-codex
git init
mkdir -p .judgment && printf '{"enabled": true}\n' > .judgment/tracing.json
codex exec "Read README.md if it exists, then run ls"
```

Open the project in Judgment. You should see one trace whose root is `codex turn`, with a model span for each request and a tool span for the shell call. A run in a directory with no `.judgment/tracing.json`, or with `JUDGMENT_TRACING=0`, should add no trace.
