# Trace format

This page lists the spans and attributes the plugins send to Judgment, and how a turn is queued and sent. Use it to write a judge against these traces, or to check what leaves your machine.

## Traces and sessions

Each standalone plugin creates one trace for a user request and its answer. A follow-up request starts a new trace.

The root span is named `<harness> turn`, for example `claude-code turn`. Its kind is `agent`. Its `judgment.input` and `judgment.output` are the prompt and the final answer as plain text. Model, tool, and subagent spans sit under the root.

Every span in a trace has the same `judgment.session_id`. Judgment uses this ID to group the traces in a session.

Conversation View uses `gen_ai.conversation.id` to group model calls that share one history. In a standalone plugin, the main agent uses the session ID. Each subagent has a separate ID derived from the harness, session ID, and agent ID. The ID stays the same when the agent resumes or the sender retries a turn.

The subagent span and its model, tool, and thought spans share that conversation ID. The trace tree links the subagent to its immediate parent when both have spans in the turn. A missing or invalid link puts the span under the root. Antigravity keeps the original `judgment.parent_agent_id` even when the parent is idle. A subagent task and summary alone do not create a model call.

The [T3 Code adapter](../t3/README.md) puts the selected thread and its children in one trace. Conversation View lists the histories that have model calls in that trace. Each provider keeps its native conversation ID. A native subagent has a separate conversation.

The `T3 Code` root spans the thread. It has no model call or conversation of its own. Each provider turn has an agent span under that root. A launch can finish before its child. Links connect the actual launch and child spans in both directions. Each model call identifies its agent, parent, T3 thread, and run. A peer can start another turn without a change to the parent.

The T3 adapter keeps the redaction audit on each provider turn. The host span copies the first prompt and the last answer from the coordinator after the capture rules apply.

A tool span uses `gen_ai.tool.call.id` to identify the call that requested the work. Several commands in a single model call can share that ID. Use the conversation ID and the call ID together. A model span can also carry `gen_ai.response.id` when the provider reports it.

The sender adds `judgment.customer_user_id` to each span when it can identify the person who ran the session. It checks these sources in order.

1. The `JUDGMENT_CUSTOMER_USER_ID` environment variable.
2. The same variable in the credentials file.
3. The result of `git config --global user.email`.

Antigravity, Claude Code, Codex, Cursor, and Pi keep the first recorded ID for the session. An ID change applies to the next session. Hermes reads the project settings again every few seconds. It uses the new ID for the next turn. It reads the Git email once per process.

All capture modes keep this label. The hook applies label redaction before it writes the ID to disk. The built-in rules allow email addresses. A project can use `redactPatterns` to hide them. An event with a redaction error has no user ID.

The root also carries `agent.workspace_name`, the name of the folder the agent runs in. It's the last part of the path only. It's left out when that folder is your home folder, and when `capture` is `metadata`.

## Redaction

With `capture` set to `sanitized`, the default, the root span records what was redacted. The attributes never hold a secret, or a hash, prefix, or length of one.

| Attribute | Type | Value |
| --- | --- | --- |
| `judgment.redacted` | bool | `true` when anything in the turn was redacted. |
| `judgment.redaction_count` | int | How many redactions the turn's text holds. |
| `judgment.redactions` | string | JSON list of `{"rule", "field", "count"}`, such as `{"rule":"github_token","field":"tool_output","count":2}`. `rule` is a format rule's id (such as `github_token` or `bearer_token`), `secret_assignment` for a value after a secret name in text, `key_assignment` for a value after an uppercase `KEY` name and `=` (`ENCRYPTION_KEY=...`), `secret_field` for a string under a secret name in structured input or output, `env:<NAME>` for an environment variable's value, `custom` for a `redactPatterns` rule, or `custom_path` or `custom_command` for a tool call hidden by `redactPaths` or `redactCommands` (one count for each input or result replaced). `field` is the event field the text was in: `prompt`, `output`, `tool_input`, `tool_output`, `tool_results`, `tool_calls`, and so on, `input_messages` for the messages a request replays from a transcript, or `history` for kept earlier-turn messages redacted again while this request was built. Each layer records what it replaces as it replaces it; nothing is read back from placeholders. Left out when the count is 0. |
| `judgment.redaction_error` | bool | A rule failed, such as an invalid `redactPatterns` regex, an event needed more redaction than the limits allow, or the sender could not check the environment the hook redacted with (it lacks one of the variables, or holds a different value), so the affected events were sent without text. A failed rule or an unchecked environment also drops the earlier turns' text that would ride along as context. |

A child span whose input or output holds placeholders carries its own `judgment.redaction_count`, the number of `[REDACTED:` placeholders in that span's text.

With `capture` set to `full` the root has none of these attributes. With `metadata` it has `judgment.redacted` and `judgment.redaction_count`.

What each rule catches, the `.judgment/tracing.json` fields that add or turn off rules, and the known limits are in the README, under [Secrets are redacted by default](../README.md#secrets-are-redacted-by-default) and [Known limits](../README.md#known-limits). A rule id in these attributes is the `id` in `core/bin/redact-rules.json`.

## Spans

| Span | `judgment.span_kind` | `judgment.input` | `judgment.output` |
| --- | --- | --- | --- |
| Root | `agent` | The prompt, as plain text. | The final answer, as plain text. |
| Model call | `llm` | A messages array. See [Model input](#model-input). | The assistant message, including reasoning and tool calls. |
| Tool call | `tool` | The tool's arguments. | The tool's result. |
| Subagent | `agent` | Its task. | Its answer. |

A subagent span holds its task and answer as plain text when it has model spans, and as a one-message array each when it has none.

A tool span ends when the tool finished.

A model call that failed, when the agent reports one (Hermes Agent does), is its own model span with error status. Its output is the error message. The next model call's input leaves that message out, because the model never saw it.

## Model input

A model span contains an ordered array of messages. The available history depends on the agent, local records, and capture policy.

- **Claude Code and Codex** read it from the agent's transcript: every earlier message since the session started or was last compacted, including earlier turns' answers, reasoning, tool calls, and results. After a compaction the input restarts from the compacted history. Codex encrypts its compaction summary, so the start of that history holds the user message `[Earlier conversation compacted by Codex; summary is encrypted by OpenAI]` in its place.
- **Claude Code** requests logged in the transcript are replayed exactly, with the system prompt in `gen_ai.system_instructions` and the tool list in `gen_ai.tool.definitions`. **Codex** sets `gen_ai.system_instructions` from the session's base instructions, and `gen_ai.tool.definitions` when the rollout lists its tools.
- **Cursor, Pi, Hermes Agent**, and any turn without a usable transcript: every message the session's earlier turns added, then the user prompt, then each tool call and result that came before the request. Those messages are kept next to the turn's file (`<turn>.messages.json`) after it is sent, already redacted under `sanitized`, and are never kept under `metadata`. A turn with no model request keeps its prompt, its tool calls and results, and its final answer. Past 1 MiB of earlier turns' messages, the oldest whole turns are left out and a system message, `[N earlier turns omitted]`, stands in their place.

The sender uses the tool result from the model input when available. Otherwise it uses the hook result. The output contains the assistant message, readable reasoning, and tool calls. Claude Code also reports the stop reason as `finish_reason`. The sender omits encrypted reasoning, redacted thinking, and signatures.

The system prompt, the tool definitions, and the earlier messages are redacted like any other text under `sanitized`, and dropped under `metadata`.

A transcript holds every earlier turn of the session, including turns that were never traced (tracing was off for them), were sent under `metadata`, went to another project, or have not been sent yet. Each request read from a transcript names the earlier turns its input holds, a compacted summary's included. It keeps that input only when every one of them was sent to the same project with its text. Otherwise its input is built as for an agent without a transcript: the messages kept for earlier turns, then its own turn's prompt, tool calls, and results. The sender checks each request separately. The same policy applies when a child inherits its parent's history. A request whose input hits a redaction limit is rebuilt the same way, and the turn's other requests keep theirs.

A request the server refuses as too large is split in two and each half sent again. A span the server refuses on its own is dropped alone, and the rest of the turn is still sent.

## Agent differences

The [Antigravity CLI plugin](../antigravity/README.md) matches model responses to invocation steps. It uses tool hooks and delivered messages to reconstruct the available history. A resumed child keeps a separate history in the same session. Its next request belongs to the trace of the prompt that resumed it. A message to a peer does not count as an answer to the parent.

Judgment counts non-cached input, cache reads, cache writes, output, and reasoning separately. Codex and Claude Code can include reasoning in the output total. The sender subtracts the reported reasoning count from that total for `judgment.usage.output_tokens`. The OpenTelemetry input and output fields keep the inclusive totals. The sender does not estimate an absent reasoning count.

Cursor reports tokens once per stop, not per model request. Its model span covers the whole stop. The tools that ran and their results are in the input, and the final text is the output.

Each agent's setup page lists the token fields that agent exposes.

A background subagent that finishes after the turn is sent again with the same span ids, a later end time, and `judgment.update_id`. The root is included, so its start and end cover every child.

## How a turn is queued and sent

Each hook writes its event to a queue in `~/.local/state/judgment` and returns. The queue and the sender's files are readable only by your user.

Each turn records the project ID, the API URL, and a fingerprint of the API key that were set when the hook ran. It doesn't record the key itself. A turn is sent only when all of the following hold:

- Every event in it carries the same fingerprint.
- That fingerprint matches the sender's own key.
- It goes to the project it recorded.

A turn recorded under a different key stays queued until a sender with that key runs. One sender runs at a time. While it runs, one more sender per key waits for it, so a busy sender for one key never strands another key's turn.

In Claude Code and Codex, a late child can extend the wait before the sender first exports a turn. Later turns in that session wait for the earlier turn so they can retain its history. Other sessions can proceed.

A turn waits for its subagents to finish, for up to 10 minutes. A turn that never ends, because the agent was killed mid-turn, is sent as it stands after a day with no new events.

Secrets are redacted twice: by the hook, before an event reaches the queue, and by the sender, after it reads transcript text. Both use the rules in `core/bin/redact-rules.json`, joined with the project's own from `.judgment/tracing.json` the same way.

The sender must leave the process group before the agent stops its hooks. Job control puts the sender in a separate group. On Linux, the hook checks `/proc` for up to 40 ms. If the check times out, the hook tries a second sender with Bash job control. Without job control or `/proc`, a Python process starts the sender in a new session before the hook returns.

A turn being sent stays on disk until the send succeeds, so a crash or a failed send retries the whole turn on the next run. A large turn goes out in several compressed requests, with the root last. A turn the server rejects as invalid is skipped, and a request it rejects as too large is split until only the spans it refuses on their own are dropped. Both are noted in `flush.log` and never hold back later turns.
