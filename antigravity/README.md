# Antigravity

The Judgment Tracing plugin records Antigravity CLI sessions in projects that opt in. It uses native [Antigravity hooks](https://antigravity.google/docs/hooks/?tab=cli). The hooks return an empty JSON object. They do not grant tool permissions or change the model response.

## Install

Use a CLI that supports `agy plugin`, `PreInvocation`, and `PostInvocation`. The integration tests used Antigravity CLI 1.6.1 on macOS. Install `jq` and Python 3.9 or later on the hook's `PATH`.

1. Set the [Judgment credentials](../README.md#credentials). Keep them outside the repository.
2. Clone this repository. Install the plugin from its directory.

   ```bash
   git clone https://github.com/JudgmentLabs/judgeval-coding-agent.git ~/judgment-tracing
   agy plugin validate --strict --json ~/judgment-tracing/antigravity
   agy plugin install ~/judgment-tracing/antigravity
   agy plugin list --json
   ```

3. Check that the list shows `judgment-tracing` as enabled. Remove any duplicate Judgment hooks from your workspace.
4. [Enable tracing in the project](../README.md#turn-tracing-on-for-a-project). Set [redaction rules](../README.md#list-what-to-hide) before you start a session.
5. Start a new session in the project. Use a workspace that you trust.

The plugin reads the workspace from the hook payload. A session without a workspace does not record events. Set `JUDGMENT_TRACING=0` to stop capture across projects.

## Update or remove the plugin

Update the clone and reinstall the plugin. Start a new session after an update.

```bash
git -C ~/judgment-tracing pull --ff-only
agy plugin install ~/judgment-tracing/antigravity
```

Use `agy plugin disable judgment-tracing` to disable the plugin. Use `agy plugin enable judgment-tracing` to enable it again. Use `agy plugin uninstall judgment-tracing` to remove it.

## Try it from the CLI

Use a test directory with no private files. Select a test project in your Judgment credentials.

```bash
mkdir -p /tmp/judgment-antigravity/.judgment
cd /tmp/judgment-antigravity
printf '%s\n' '{"enabled":true,"capture":"sanitized","environment":"test"}' > .judgment/tracing.json
printf '%s\n' 'The station number is 17.' > note.txt
agy
```

1. Ask the agent to read `note.txt` and report the number.
2. Ask it to add five to its previous answer.
3. Open **Traces** in Judgment. Check for two `antigravity turn` roots with the same session ID.
4. Open **Conversations**. Check the tool result, the first answer, and the follow-up answer of 22.
5. Ask the agent to delegate a task. Check the child conversation and the message in the recipient's input.

## Capture and limits

| Record | Source |
| --- | --- |
| Session and turn | `rootConversationId` and the first invocation's `initialNumSteps` |
| Model request | `PreInvocation` and `PostInvocation` for one step |
| Response and usage | The matching model response in `transcriptPath` |
| Tool input and result | `PreToolUse` and `PostToolUse`, with the native call ID |
| Child and recipient | The launch result, the child's `conversationId`, and the delivery record |
| Final state | `Stop`, including its termination reason and idle state |

The sender reads the transcript after the hooks return. It reads only the response for the recorded step and any preceding delivery records. A missing or incompatible transcript can leave text or usage unavailable. The sender does not select a response from a later turn.

Antigravity does not expose the complete provider request, system prompt, tool catalog, or provider response ID through these hooks. The sender reconstructs each input from available messages and tool results. It keeps the newest eligible turns within the [history limit](../docs/trace-format.md#model-input) for each agent. The CLI can report aggregate thinking tokens without a per-request count. In that case, output includes thinking.

The original model ID stays on the model span. For Gemini effort variants, Judgment uses the base model for its cost estimate.

Each child has its own conversation in the root session. A peer message stays on the sender's tool call and in the recipient's input. For a launch with a `Subagents` array, the plugin links each returned `conversationId` to the agent that launched it.

A peer can wake a child while its parent is idle. The child keeps the original `judgment.parent_agent_id`. Its span attaches to the trace root until the parent has a span in that turn.

A background reply, system timer, or task completion updates the original trace until the next user prompt. Late tool results stay on the turn that started them. A new user prompt starts a new trace, even when it resumes a child.

For a background task, the model history keeps the verified launch notice. The tool span records the final result. If the CLI omits the notice, the sender includes the result only in requests that start after the tool finishes.

An idle notice can resume a background turn. The sender checks the child ID in the notice against that turn. If the model waits for a child without a visible reply, the history keeps the successful response with an empty `parts` list.

The CLI can reject an empty response or record a system error without a planner response. The trace keeps the failed attempt and its token counts. The retry and later requests omit the failed response.

In sanitized mode, the hook keeps task logs out of the queue. The sender checks the launch step for each task ID. It can use an earlier turn from the same agent and destination if that turn permits replay.

The original rule and the current project rules both apply. If either rule hides a call, its log and completion notice use the same placeholder. If the sender cannot verify the launch, it uses `[REDACTED:task_output]`. This also applies when a status result has no single task ID.

If the CLI stops before the final hook, the queue can hold a partial turn. A tool result that says a message was sent cannot confirm that the recipient ran. Check the recipient's next model input. For a test across turns, use [streamed prompts](https://antigravity.google/docs/cli/headless/) to keep one CLI process open.

The plugin uses the project default for new sessions. It has no in-chat toggle. Use the shared command from the project directory for a specific root conversation ID.

```bash
~/judgment-tracing/antigravity/vendor/judgment-core/bin/judgment-session status --cwd "$PWD" --session "<root-conversation-id>"
```

Replace `status` with `off` or `on` to change capture for that session. These settings also apply to its children.
