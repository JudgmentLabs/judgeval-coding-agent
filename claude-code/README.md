# Claude Code

This plugin sends a Claude Code session to Judgment when the project opts in. Install it, then follow the project setup in the repository README.

## Install

Add this repository as a plugin marketplace, then install the plugin:

```bash
claude plugin marketplace add JudgmentLabs/judgeval-coding-agent
claude plugin install judgment-tracing@judgment-tracing
```

The marketplace file is `.claude-plugin/marketplace.json`. You can also install from `/plugin` inside Claude Code. See [Marketplace reference](https://code.claude.com/docs/en/plugins/marketplace-reference).

Start a new Claude Code session after installing. Hooks from a plugin load with that session. To try the plugin for one session without installing it, run `claude --plugin-dir <clone>/claude-code` from a clone of this repository.

## Update

```bash
claude plugin marketplace update judgment-tracing && claude plugin update judgment-tracing@judgment-tracing
```

The first command fetches the latest release, and the second installs it. The update takes effect in the next session.

## Turn a session on or off

Claude Code treats a line that starts with `/` as a slash command. `/judgment off` is not a command, so it never reaches the tracing hook. The plugin registers three skills. Type one of these:

```text
/judgment:off
/judgment:on
/judgment:status
```

The hook blocks the skill, so Claude Code does not run it as a prompt. The reply is the tracing state for this conversation only. A leading space before `/judgment off` also reaches the hook, because Claude Code does not treat that line as a command. The skill form is the one to use.

Skill names in a plugin keep the plugin prefix. See [Slash commands](https://code.claude.com/docs/en/slash-commands).

## What this plugin can see

| Field | Where it comes from |
| --- | --- |
| Prompt | `UserPromptSubmit` `prompt` |
| Final answer | `Stop` `last_assistant_message` |
| Tool arguments and result | `PostToolUse` `tool_input` and `tool_response` |
| Failed tool | `PostToolUseFailure` `error` |
| Model name | `SessionStart` `model`, then `PostModelSwitch` `to_model` |
| Subagent text | `SubagentStop` `last_assistant_message` |
| Subagent tokens | `PostToolUse` on `Agent`, `tool_response.usage` |

The sender reads the transcript after the hook returns. Each request has one model span. The sender combines rows with the same message ID or request ID. It sets `gen_ai.response.id` from the assistant message ID when available. A missing prompt ID match cannot select another identified turn.

The sender separates thinking tokens from output tokens when Claude Code reports both. A `StopFailure` marks the trace root as an error. The sender does not infer a model call from that failure.

An `Agent` or `Task` call has a tool span in the caller's conversation. The child has its own conversation and its own spans in the same trace. The sender matches replies by tool call ID. It uses task text only for unambiguous older records.

The sender reads the child transcript from `agent_transcript_path` or the session's `subagents` directory. Without a transcript, the hook can report usage for the last child request. A summary without usage does not create a model span.

An asynchronous launch keeps the child open until `SubagentStop`. A late result updates the same trace. When Claude Code starts a new turn for a task notification, its root has `agent.turn_origin=task_notification`. The sender ignores internal stops with no agent type, start, or associated launch.

Claude Code can include a queued task notification in the next request without a separate prompt hook. The sender checks the task ID against a prior launch. It keeps the notice with the adjacent tool result or prompt. Each earlier turn must still qualify for replay in the same project.

A fork can refer to the parent history. The sender checks the session, agent, and message IDs against the parent transcript. It checks the parent row ID too. If a check fails, it omits the inherited input. The copied launch counts only once, in the parent conversation.

A `SendMessage` call stays with its sender. A result with `success: false` marks that attempt as an error. A successful retry has its own tool span. If Claude Code resumes a child, the next request uses that child's conversation ID. A child prompt cannot change the session's tracing setting.

Hook reference: [Claude Code hooks](https://code.claude.com/docs/en/hooks).

## Try it from the CLI

This runs the plugin from a clone of this repository at `~/judgment-tracing`, without installing it:

```bash
git clone https://github.com/JudgmentLabs/judgeval-coding-agent.git ~/judgment-tracing
```

Use a temporary git repo, not a repo you care about.

```bash
mkdir /tmp/judgment-claude && cd /tmp/judgment-claude
git init
export JUDGMENT_API_KEY=<your-api-key>
export JUDGMENT_PROJECT_ID=<your-project-id>
mkdir -p .judgment && printf '{"enabled": true}\n' > .judgment/tracing.json
claude --plugin-dir $HOME/judgment-tracing/claude-code -p "Read README.md if it exists, then run ls"
```

Open the project in Judgment. You should see one trace whose root is `claude-code turn`, with a model span and a tool span for the shell call. A second prompt in the same conversation is a new trace with the same session id. A second run in a directory without `.judgment/tracing.json` should add no trace. `JUDGMENT_TRACING=0` in an opted-in repo should add no trace either.

`/judgment off` needs an interactive session. `claude -p` submits one prompt and exits, so use a normal `claude` session to try the command.
