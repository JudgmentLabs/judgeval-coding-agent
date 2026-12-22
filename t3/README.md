# Trace T3 Code in Judgment

One T3 thread and its delegated children share a Judgment session. Each provider turn has a trace. Each independent model history has a conversation.

The command supports local Codex, Claude Code, and Antigravity sessions. It reads T3 Code and native transcripts on the same machine. It does not require changes to T3 Code.

## Start the watcher

1. Clone this repository. Add its `bin` directory to your `PATH`.
2. Set the [Judgment credentials](../README.md#credentials). Set `JUDGMENT_CUSTOMER_USER_ID` to a stable user ID.
3. Open a terminal in the project root that you registered with T3 Code.
4. Run `judgment-trace status`. If the project has no settings, run `judgment-trace enable`.
5. Review the [capture and redaction rules](../README.md#turn-tracing-on-for-a-project).
6. Run `judgment-trace t3 --follow`. Leave this terminal open.
7. Start a new T3 thread. Ask one agent to delegate a task to another provider.
8. Open **Sessions** in Judgment. Select the session ID that the command prints.

The watcher checks for new top-level threads in this project every three seconds. It waits for all active runs and tasks in a tree. Press Ctrl+C to stop it.

Use one exporter per provider session. If a native plugin also exports from T3, set `JUDGMENT_TRACING=0` in that provider process. Keep the variable unset in the terminal that runs the watcher. The watcher rejects sessions that it finds in the native plugin index.

## Select an existing thread

Use a local T3 thread ID or a `t3-thread://` link. In a T3 shell, `T3CODE_THREAD_ID` can supply the ID.

| Command | Scope |
| --- | --- |
| `judgment-trace t3 --thread "$id" --dry-run` | Check the entire selected tree without uploads or receipts. |
| `judgment-trace t3 --thread "$id"` | Send eligible turns in that tree once. |
| `judgment-trace t3 --thread "$id" --follow` | Include the existing tree and watch it for new turns. |

An explicit selection includes recorded history under the current project rules. Use a preview before you import an older session. The preview prints IDs and counts. It omits message text.

## Read the links

Suppose Codex delegates to Claude and Antigravity. Claude then sends Antigravity a follow-up.

- Open the Codex trace. Each launch links to the first trace of its child.
- Open the Claude send. Its link points to the new Antigravity turn. A message during an active turn links to a delivery span inside that turn.
- Open the Antigravity conversation. Both turns use the same history. Codex remains the parent. Claude is the sender.
- A failed send has no delivery link. A host acknowledgment alone cannot show that the recipient used a message.

The adapter matches calls by ID. It checks the sender, message, recipient, and run before it links a delivery. It uses a separate T3 span when the provider omits a tool ID. Provider-native subagents have their own agent spans and conversations within the provider trace.

## Data and limits

- T3 Code Beta 0.1.16 supplies the local SQLite projections. The adapter opens `$T3CODE_HOME/userdata/statev2.sqlite` in read-only mode. The default home is `~/.t3`.
- The adapter reads Codex rollouts, Claude project logs, and T3 Antigravity ACP logs. A provider can omit context, output, or precise tool times.
- The command uses Python 3.9 or later and SQLite with JSON support. T3 can change its local schema.
- The adapter uses the existing capture modes. Sanitized capture can include prompts, instructions, definitions, and tool results. Environment rules can only see variables available to the exporter. Use metadata mode to omit text.
- Every provider session must permit capture. Each separate worktree needs its own matching `.judgment/tracing.json`. A missing transcript, uncertain link, or conflicting token total blocks the tree.
- The adapter compares request totals when T3 reports complete usage for the main agent. A billed Codex attempt without a response keeps its usage and has no assistant reply.
- The watcher retries deferred exports. After a restart, select an older thread explicitly to resume it. The default receipt directory is `~/.local/state/judgment/t3/`.
- Receipts contain hashes. The first sanitized user label stays with the session. A change to the destination or capture policy blocks reuse of a previous turn.
