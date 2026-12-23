<div align="center">

<a href="https://judgmentlabs.ai/">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/logo_darkmode.svg">
    <img src="assets/logo_lightmode.svg" alt="Judgment Logo" width="400" />
  </picture>
</a>

<br>

## Trace your coding agents in Judgment

Trace Antigravity, Claude Code, Codex, Cursor, Pi, and Hermes Agent sessions. Each turn has one trace.

[![Docs](https://img.shields.io/badge/Documentation-orange)](https://docs.judgmentlabs.ai/documentation)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue)](LICENSE.md)

[![X](https://img.shields.io/badge/-X/Twitter-000?logo=x&logoColor=white)](https://x.com/JudgmentLabs)
[![LinkedIn](https://custom-icon-badges.demolab.com/badge/LinkedIn%20-0A66C2?logo=linkedin-white&logoColor=fff)](https://www.linkedin.com/company/judgmentlabs)

</div>

## Overview

These plugins send coding agent sessions to [Judgment](https://judgmentlabs.ai/). Each turn has a trace with the prompt, model calls, and tool calls. A session can include several conversations when subagents have separate model histories.

Tracing stays off until a project opts in. A hook writes each event to a local queue and returns, so the agent never waits on the network. A background process sends the turn after it ends. If a send fails, the agent keeps running and the send is retried later.

[Trace a T3 Code thread](t3/README.md) to see Codex, Claude Code, and Antigravity in one trace. Open **Conversations** to select each agent's history.
For a [swarm on multiple machines](t3/README.md#trace-a-swarm-on-multiple-machines), run one watcher on the machine that owns the parent thread.
Add [`--live`](t3/README.md#review-a-swarm-while-it-runs) to review completed turns while other agents still work.

## Install

The plugins run on macOS and Linux. The hooks need `jq` and `python3` (3.9 or later) on `PATH`. Without either one, the hooks still return and nothing is traced. Pi without `jq` records each event's ids and timing, and none of its text. The Hermes plugin runs in Hermes's own Python and doesn't need `jq`.

The Pi plugin requires Pi >= 0.80.5, installed with `npm install -g @earendil-works/pi-coding-agent`. Older Pi versions, including the deprecated `@mariozechner/pi-coding-agent` package (which ends at 0.73.1), do not emit `agent_settled`, so nothing is traced.

1. Save your credentials in `~/.config/judgment/credentials`, then run `chmod 600` on that file. See [Credentials](#credentials) for every field.

   ```text
   JUDGMENT_API_KEY=<your-api-key>
   JUDGMENT_PROJECT_ID=<your-project-id>
   ```

2. Install the plugin for each agent you run. Each agent installs and updates it through its own plugin system. The setup pages have the details.

   | Agent | Install | Update | Setup page |
   | --- | --- | --- | --- |
   | Antigravity CLI | Clone this repository. Run `agy plugin install ./antigravity` from the clone. | Update the clone and repeat the install command. | [antigravity/README.md](antigravity/README.md) |
   | Claude Code | `claude plugin marketplace add JudgmentLabs/judgeval-coding-agent`, then `claude plugin install judgment-tracing@judgment-tracing` | `claude plugin marketplace update judgment-tracing && claude plugin update judgment-tracing@judgment-tracing` | [claude-code/README.md](claude-code/README.md) |
   | Codex | `codex plugin marketplace add https://github.com/JudgmentLabs/judgeval-coding-agent.git`, then `codex plugin add judgment-tracing@judgment-tracing`, then trust the hooks when Codex starts | Automatic when a session starts | [codex/README.md](codex/README.md) |
   | Cursor | One copy command into `~/.cursor/plugins/local` | Run the copy command again | [cursor/README.md](cursor/README.md) |
   | Pi | `pi install git:github.com/JudgmentLabs/judgeval-coding-agent` | `pi update --extensions` | [pi/README.md](pi/README.md) |
   | Hermes Agent | Copy `hermes/` to `~/.hermes/plugins/judgment-tracing`, then `hermes plugins enable judgment-tracing --no-allow-tool-override` | `git pull` in the clone, then replace the plugin folder as [hermes/README.md](hermes/README.md#update) shows | [hermes/README.md](hermes/README.md) |

3. Turn tracing on in a project, from its root:

   ```bash
   mkdir -p .judgment && printf '{"enabled": true}\n' > .judgment/tracing.json
   ```

   Before the first traced session, add the project's secret files and commands to that file. [List what to hide](#list-what-to-hide) has the steps, for you or for the coding agent that sets tracing up. [Turn tracing on for a project](#turn-tracing-on-for-a-project) lists the other settings.

4. Start a new agent session in that project. Send a prompt that requires a tool. Send a follow-up question.
5. Check **Traces** for two traces with the same session ID. Check **Conversations** for the model calls and the tool result. Each subagent with its own model history has a separate conversation. See the [trace format](docs/trace-format.md#traces-and-sessions).

## Turn tracing on for a project

Tracing is on in a directory when `.judgment/tracing.json` is in it or in a parent of it. The file looks like this:

```json
{
  "enabled": true,
  "capture": "sanitized",
  "sessionDefault": "on"
}
```

| Field | Values | What it does |
| --- | --- | --- |
| `enabled` | `true`, `false` | `false` turns the file off without deleting it. |
| `environment` | string | The label in Judgment. The default is `production`. This label does not change the API URL or the project. |
| `capture` | `sanitized`, `full`, `metadata` | `sanitized`, the default, sends prompt, response, and tool text with secrets redacted. `full` sends the text raw. `metadata` sends only names, models, token counts, cost, timing, and ids. [What gets sent](#what-gets-sent) has the details. |
| `sessionDefault` | `on`, `off` | `off` leaves each new session untraced until you turn that session on. |
| `redactPatterns` | regexes | More text to redact. A match becomes `[REDACTED:custom]`. When the regex starts with a group named `p`, as in `(?<p>ticket=)[0-9]+`, the text `p` matched stays before the placeholder. |
| `redactPaths` | globs | Files whose tool calls are hidden, such as `".env*"` or `"secrets/*"`. A call that names one keeps its tool name and loses its input and its result, each replaced by `[REDACTED:custom_path]`. `*` matches any characters, `/` included. A glob after `!`, such as `"!.env.example"`, excepts the files it matches. |
| `redactCommands` | regexes | Commands whose tool calls are hidden the same way, as `[REDACTED:custom_command]`, such as `"aws[^\\S\\n]+configure[^\\S\\n]+get"`. A regex matches where a command starts. |
| `redactNames` | names | More secret names, such as `"pin"`. A value after one is redacted as a value after `password` is. Write lowercase parts joined by `_`: `vault_pin` also matches `VAULT_PIN`, `vault-pin`, and `vaultPin`. A built-in name after `!`, such as `"!token"`, is no longer a secret name. |
| `redactAllow` | strings | Text that is never redacted, such as `"changeme"`. A find whose redacted part is exactly one of these stays. |
| `redactDisable` | rule ids | Built-in rules to turn off, such as `"secret_assignment"` or `"github_token"`. |

Each `redact*` field is a list of strings. A setting that cannot work makes every event in the project lose its text: a `redactPatterns`, `redactPaths`, `redactCommands`, or `redactNames` value that is not a list of strings, a regex that does not compile, a name that is not letters and digits joined by `_`, a `!name` or an id that no built-in rule has. In `redactAllow` and `redactDisable`, anything that is not a string is ignored. A turn already recorded also loses its text when the sender can no longer read the file, because it was deleted or cut off: the project's rules are then unknown. `judgment-trace status` says when a setting cannot work.

A regex runs in both Oniguruma (the hook's jq) and Python's `re` (the sender), so write one both accept: a named group is `(?<p>...)`, not `(?P<p>...)`, and a POSIX class such as `[[:alpha:]]` is refused. A regex runs over all of an event's text joined into one, each string on its own line, so `^` and `$` match only at the start and end of that whole text, not of a field or a line. Leave them out. This file hides every call that touches a `.env` file, adds one name, keeps one placeholder, and turns off one rule:

```json
{
  "enabled": true,
  "redactPaths": [".env*", "!.env.example"],
  "redactNames": ["pin"],
  "redactAllow": ["changeme"],
  "redactDisable": ["jwt"]
}
```

### List what to hide

The defaults catch secrets that look like secrets. They don't know which of a project's files or commands hold one, so check this table against the project before the first traced session:

| What holds the secret | Redacted without setup | What to add |
| --- | --- | --- |
| A known token format, such as an OpenAI, Anthropic, GitHub, AWS, Slack, or Stripe key, a JWT, a private key block, or a URL password | Yes | Nothing |
| A value after a secret name, such as `password`, `token`, `secret`, `api_key`, or `ENCRYPTION_KEY=` | Yes | Nothing |
| A secret-named environment variable's value, wherever it appears | Yes | Nothing |
| A value under another name, such as `SESSION_COOKIE=...` or `SIGNING_SALT=...` | No | The name, in `redactNames` |
| A token format of your own, such as an internal service key or a customer id | No | A regex, in `redactPatterns` |
| A file whose contents are secret whatever they look like, such as `.env`, `.netrc`, or a kube config | No | A glob, in `redactPaths` |
| A command that prints a secret bare, such as `aws configure get aws_secret_access_key` or `kubectl get secret` | No | A regex, in `redactCommands` |
| A file attached to a prompt with `@`, or text the agent puts in every request, such as `CLAUDE.md` | No | Nothing covers it. Keep secrets out of both. |

[Secrets are redacted by default](#secrets-are-redacted-by-default) has the exact rules, and [Known limits](#known-limits) lists what they miss.

List those places when you create `.judgment/tracing.json`. A coding agent that sets tracing up does these steps too, and shows the person the list before it writes the file:

1. Find the files that hold secrets: `.env` files, key and certificate files, credential files, and local config with passwords in it. The project's `.gitignore` names most of them. Add a glob for each to `redactPaths`.
2. Find the commands the project runs that print a secret, such as a secrets manager CLI or a cloud CLI that prints credentials. Add a regex for each to `redactCommands`.
3. Find the names the project gives its secrets that the built-in names miss, such as `session_cookie`. Add them to `redactNames`.
4. Run `judgment-trace status`. It says when a setting cannot work.

This file hides every call that reads a `.env` file, a `.pem` file, or anything under `secrets/`, and every call that prints a credential with the AWS or 1Password CLI:

```json
{
  "enabled": true,
  "redactPaths": [".env*", "!.env.example", "*.pem", "secrets/*"],
  "redactCommands": ["aws[^\\S\\n]+configure[^\\S\\n]+get", "op[^\\S\\n]+read"],
  "redactNames": ["session_cookie"]
}
```

A hidden call keeps its tool name in the trace. Its input and its result become `[REDACTED:custom_path]` or `[REDACTED:custom_command]`, and the rest of the turn is sent.

`sessionDefault` set to `off` is how a long traced session and a side chat share one project. The side chat stays quiet until you turn it on.

Add `.judgment/` to `.gitignore`. The file stays on this machine. It holds no API key.

The `judgment-trace` command manages this file and checks your setup. It runs from a clone of this repository:

```bash
git clone https://github.com/JudgmentLabs/judgeval-coding-agent.git ~/judgment-tracing
export PATH="$HOME/judgment-tracing/bin:$PATH"
```

| Command | What it does |
| --- | --- |
| `judgment-trace enable` | Writes the file above, and adds `.judgment/` to `.git/info/exclude`. |
| `judgment-trace disable` | Removes the file. |
| `judgment-trace status` | Prints the mode Judgment uses from this directory. |
| `judgment-trace t3 --follow` | Watches new T3 Code threads in this project. See the [T3 setup](t3/README.md). |
| `judgment-trace doctor` | Reports a missing tool, a missing credential, and whether tracing is on here. |

## Credentials

Judgment reads the API key from the environment, or from `~/.config/judgment/credentials` when a variable is unset. The environment wins. Use one `KEY=value` per line in that file, and run `chmod 600` on it.

| Variable | Required | Purpose |
| --- | --- | --- |
| `JUDGMENT_API_KEY` | Yes | Ingest API key. Create one under **Settings** > **Ingest API Keys**. |
| `JUDGMENT_PROJECT_ID` | Yes | Project ID. A project name is not accepted. |
| `JUDGMENT_ORG_ID` | Personal keys | Organization ID. An ingest key does not need it. |
| `JUDGMENT_API_URL` | No | API base URL. The default is `https://api.judgmentlabs.ai`. |
| `JUDGMENT_CUSTOMER_USER_ID` | No | The person running the agent, sent as `judgment.customer_user_id`. The default is `git config --global user.email`. Use one value on every agent. If you set `user.email` per repository or with `includeIf "gitdir:..."`, set this variable, because the default reads only the global value. |
| `JUDGMENT_TRACING` | No | Set to `0` to turn tracing off in every project. |

Copy the project ID from the project URL in Judgment, or press Ctrl-K and search for the project ID. See [Send OTLP directly](https://docs.judgmentlabs.ai/documentation/connect/integrations/send-otlp-directly).

## Session command

Inside an opted-in project, turn tracing on or off for the current conversation only.

| Agent | Command |
| --- | --- |
| Antigravity CLI | Use [the session command](antigravity/README.md#capture-and-limits) in a terminal with the root conversation ID. |
| Claude Code | `/judgment:on`, `/judgment:off`, `/judgment:status` |
| Codex | `$judgment on`, `$judgment off`, `$judgment status` |
| Cursor | `/judgment on`, `/judgment off`, `/judgment status` |
| Pi | `/judgment on`, `/judgment off`, `/judgment status` |
| Hermes Agent | `/judgment on`, `/judgment off`, `/judgment status` |

Other conversations in the project keep the project default.

## What gets sent

The available fields depend on the agent and the capture mode.

- Traces can include agent and model names, version, token counts, cost, time, tool names, and session and turn IDs.
- The workspace attribute uses the folder name. The sender omits this name for the home folder and in metadata mode.
- The `sanitized` and `full` modes can include prompts, answers, reasoning, messages, tool arguments, results, and child tasks. Some agents also record system instructions and tool definitions.
- File paths and account names can appear in messages and tool data. Add project rules for private text. See [List what to hide](#list-what-to-hide).

### Secrets are redacted by default

With `capture` set to `sanitized`, the default, secrets are removed from the text twice: by the hook, before an event is written to the local queue, and again by the sender, after it reads text from the agent's transcript. Everything else is sent as it is.

- **Known formats** become `[REDACTED:<rule>]`: OpenAI and Anthropic `sk-` keys, AWS access key ids, GitHub tokens, Slack tokens and webhooks, Google API keys, Stripe keys, JWTs, `Bearer` and `Authorization` header values, private key blocks, and passwords in URLs. A URL password that is a whole placeholder, such as `${DB_PASS}`, `****`, or `password`, stays.
- **A value after a secret name** becomes `[REDACTED:secret_assignment]` in text. The names are `password`, `passwd`, `pwd`, `passphrase`, `secret`, `secret_key`, `client_secret`, `token`, `api_key`, `access_key`, `private_key`, `credential`, and `credentials`, each part lowercase, UPPERCASE, or Capitalized, with `_`, `-`, `.`, or nothing between the parts (`API_KEY`, `apiKey`). A name also counts as the end of a longer one (`db_password`, `smtpPassword`). The name is followed by an optional closing quote, backtick, or Markdown `**`, then `:` or `=`, then the value, which may be quoted with `"`, `'`, or a backtick. So `**Password:** hunter2` loses its value too. Only the value goes: `password: "hunter2"` becomes `password: "[REDACTED:secret_assignment]"`. A quoted value runs to its closing quote, a bare one to the next blank. A value that is a type or a constant, such as `str`, `Optional[str`, `None`, `null`, or `true`, stays: `password: str` and `token = None` are not changed. In a tool's structured input or output, a value under a key that ends in one of these names becomes `[REDACTED:secret_field]`, as in `{"DB Password": ...}` or `{"spring:datasource:password": ...}`. A number, list, or object under such a key is replaced whole. `key`, `auth`, and `authorization` are not names: a value after them goes only when it has a known format. One exception: `KEY` as an uppercase name or the last part of one, followed by `=` with no blank, as in a `.env` file or a shell (`ENCRYPTION_KEY=...`, `export JWT_SIGNING_KEY=...`), loses its value as `[REDACTED:key_assignment]`.
- **A tool call the project hides** keeps its tool name and loses its input and its result: a call that names a file in `redactPaths`, or runs a command in `redactCommands` ([Turn tracing on for a project](#turn-tracing-on-for-a-project)). The rest of the turn is sent, and the call stays hidden where a later request replays it. Nothing is hidden this way unless the project lists it.
- **Your environment's secrets**: the value of every environment variable whose name holds `KEY`, `TOKEN`, `SECRET`, `PASSWORD`, `PASSWD`, `CREDENTIAL`, `PRIVATE`, or `AUTH`, and your Judgment API key, becomes `[REDACTED:env:<NAME>]` wherever it appears: the whole value, and each line of a value that spans lines, whatever its shape. Names that end in a location or setting suffix such as `_PATH`, `_FILE`, `_DIR`, `_SOCK`, `_URL`, `_HOST`, or `_ID` are left out. Values are replaced in text and keys, never inside a JSON number. The hook redacts with the environment of the agent it runs in, and the sender may have been started by another agent. So where the hook replaced an environment value, the sender keeps the hook's text over the transcript's. The hook also records the names of the variables it could have replaced, and one fingerprint of their values. When the sender lacks one of them, or holds a different value, it sends the turn without its text, as when a rule fails.

Each redaction is recorded on the turn's root span: which rule, in which field, and how many times. The secret itself, and any hash of it, is never recorded. [Trace format](docs/trace-format.md#redaction) lists the attributes. Add, trim, or turn off rules in `.judgment/tracing.json` ([Turn tracing on for a project](#turn-tracing-on-for-a-project)). If a rule fails, or an event needs more redaction than the limits allow, the event's text, labels, and tool names are dropped instead of sent. The limits are more than 128 different secrets in one event at the hook, more than 4,096 in the text the sender reads, a find longer than 8 KB (one can fail from 8 KB up, depending on where it starts), and JSON nested in a string more than four levels deep.

### Known limits

Redaction finds secrets by format and by a short list of names. It does not read code or shell syntax, or which file or command a text came from, so it misses some secrets and removes some text that is not secret. A case below is a documented limit, not a defect. The id after each one tags the matching rows in `tests/regressions.json`.

Not caught:

- A quoted value is redacted up to its closing quote, a newline, a comma, or a backslash. A bare value is redacted up to a blank, a quote, a comma, `;`, `)`, `]`, `}`, or a backslash. The rest of a value that holds one of these stays: the second line of a multiline password, or the part after a backslash. A value that starts with one of these characters, or a bare value that starts with `=`, `[`, `{`, `(`, or `:`, is not redacted at all. A default after a type annotation is not read either: in `password: str = "hunter2"` the value is the type `str`, which stays, and so does the default. (`value-stops`)
- A value given without `:` or `=`, such as `--password hunter2`, is not redacted. (`space-separated`)
- A secret with neither a known format nor a secret name before it is sent: what `aws configure get aws_secret_access_key` or `security find-generic-password -w` prints, or `SESSION_COOKIE=...` in a `.env` file. No file or command is treated as secret unless the project names it: add the file to `redactPaths`, the command to `redactCommands`, or the name to `redactNames`. An environment variable's value is still redacted when its name looks secret ([Your environment's secrets](#secrets-are-redacted-by-default)). (`unnamed-value`)
- `redactPaths` and `redactCommands` read a tool call's input, not the shell. A command that only mentions a listed file, such as `echo .env`, hides its call too, and a command behind a wrapper the command prefix does not read, such as `timeout 5 aws configure get x`, is not seen. A file attached to a prompt with `@` is not a tool call, so its contents are redacted by format and name only.
- A value after `key`, `auth`, or `authorization`, in text or as a structured member, goes only when it has a known format, or for `KEY`, when it is written as in a `.env` file (`key_assignment`). `key = ...`, `"key": ...`, `--key=...`, and `AUTH=...` stay. `"Authorization": "Basic ..."` in structured input stays, as does an `Authorization: Basic` or `Bearer` value with no digit, `+`, `=`, or `/` in it, and the password in `curl -u user:pass`. (`key-auth-unformatted`)
- A secret shorter than 8 characters in an environment variable is not replaced, because replacing every `2024` in all text would destroy ordinary text. Keep short secrets out of the environment, or add a `redactPatterns` rule.
- The control characters U+001C to U+001F count as blanks in the sender (Python) and not in the hook (jq). A value that holds one ends there in text the sender reads from a transcript.
- A `redactPatterns`, `redactCommands`, or `redactPaths` entry runs as written, so one with catastrophic backtracking, such as `(a+)+$`, can stall the sender on matching text and hold back the turns after it. The built-in rules do linear work (`tests/test_latency.py`).

Removed although not secret:

- A reference, placeholder, constant, or expression after a secret name is redacted like a value: `api_key = config.api_key`, `password: ${DB_PASSWORD}`, `token: ${{ secrets.GITHUB_TOKEN }}`, a type annotation other than the built-in ones (`token: TokenType`), or a call (`token = tokenizer.encode(x)`). (`reference-value`)
- A format placeholder or `$reference` right after a secret name inside a string is taken for the value: `logger.info("secret: %s", s)` becomes `logger.info("secret: [REDACTED:secret_assignment]", s)`. (`code-after-name`)

> [!WARNING]
> `"capture": "full"`, or `"redact": false` without a `capture`, turns redaction off. Prompts, tool output, and file contents are then sent exactly as the agent saw them, secrets included. Use it only in a project with no secrets.

> [!IMPORTANT]
> **Upgrading?** `judgment-trace enable` in earlier versions wrote `"capture": "full"` into `.judgment/tracing.json`. Such a project stays raw after you upgrade: nothing is redacted. To redact, set `"capture": "sanitized"`, delete the `capture` key, or run `judgment-trace enable` again (it preserves custom settings, including `redact*` fields).

With `capture` set to `metadata`, the plugin keeps names, models, token counts, cost, timing, and ids. It drops the text from the local queue, the spans, and the saved session history. That includes text read back from the agent's transcript. The folder name is not sent either. The project's path stays in the local queue and the saved session history, because the sender reads the project's own redaction rules from `.judgment/tracing.json` there. It never leaves your machine.

Your API key is never sent anywhere but Judgment, and never saved with a turn. Each turn records a fingerprint of the key, so it goes only to the project it was recorded for. The local queue lives in `~/.local/state/judgment` (`$XDG_STATE_HOME/judgment` when that is set), readable only by your user. It holds the text as redacted.

[Trace format](docs/trace-format.md) lists every span and attribute, and how turns are queued and sent.

## If traces do not appear

1. Run `judgment-trace doctor` if you have it.
2. Confirm `.judgment/tracing.json` is in the directory where the agent started, or in a parent of it.
3. Confirm `JUDGMENT_TRACING` is unset, and that the session command is not off.
4. Confirm the plugin is installed for the agent you run, and start a new session after installing it.
5. Read `flush.log` in `~/.local/state/judgment`. It records failed sends and skipped turns, never prompt text.

A turn recorded with no credentials, or under two different API keys, has no single project to go to. It is never sent, and it's deleted a day after its last event. `flush.log` notes the deletion.

## Move from an earlier install

If you installed tracing before this repository was public, from a local clone or an earlier marketplace, remove that install before you add this one. With both in place, every event is recorded twice. An earlier marketplace with the same name also blocks the new one from being added.

| Agent | Remove the earlier install |
| --- | --- |
| Claude Code | `claude plugin uninstall judgment-tracing@judgment`, then `claude plugin marketplace remove judgment`. |
| Codex | If you added an earlier marketplace, run `codex plugin remove judgment-tracing@judgment-tracing`, then `codex plugin marketplace remove judgment-tracing`. Delete any Judgment entries from `~/.codex/hooks.json`, and from `.codex/hooks.json` in projects where you added them. Keep your other hooks. |
| Cursor | Uninstall any Judgment tracing copy installed from a marketplace, under Customize. Delete Judgment entries from `.cursor/hooks.json` in projects that used project hooks. The install command replaces the local plugin folder. |
| Pi | Remove the earlier source with `pi remove`, using the path or `git:` source you installed from. Add `-l` for project installs. |

## Contributing

Bug reports, feature requests, and pull requests are welcome. [CONTRIBUTING.md](CONTRIBUTING.md) covers making a change and releasing a version.

## License

Apache 2.0. See [LICENSE.md](LICENSE.md).
