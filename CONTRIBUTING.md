# Contribute to judgeval-coding-agent

You can contribute in these ways:

- File [bug reports](https://github.com/JudgmentLabs/judgeval-coding-agent/issues/new?template=bug_report.md) and [feature requests](https://github.com/JudgmentLabs/judgeval-coding-agent/issues/new?template=feature_request.md).
- Open a [pull request](https://github.com/JudgmentLabs/judgeval-coding-agent/pulls) with a fix or an improvement to the docs.
- Tell people about Judgment.

## Make a change

The shared code lives in `core/`. Each plugin carries a copy of it under `<agent>/vendor/judgment-core`, because an agent installs only that plugin's folder.

1. Edit `core/` or the agent's folder (`antigravity/`, `claude-code/`, `codex/`, `cursor/`, `pi/`, `hermes/`).
2. Copy `core/` into every plugin:

   ```bash
   sh scripts/sync-core.sh
   ```

3. Run the tests. They need `jq`, `python3`, and `node`, and use only the standard library:

   ```bash
   python3 -m unittest discover -s tests
   ```

   `python3 tests/e2e_hermes.py` runs a real Hermes Agent against a local mock model and fake sink. It's skipped without Hermes installed, and CI doesn't run it.

   A change to `core/bin/` runs on every hook. Compare the hook's latency with `main` using `python3 tests/bench_hook.py <checkout>` on both checkouts.

4. Try the change in the agent you touched, against a Judgment project of your own. Each agent's README has a "Try it from the CLI" section.
5. Open a pull request against `main`. CI runs the tests, and checks that every vendored copy matches `core/` and that every manifest has the same version.

If you change a hook definition or plugin files, check hook trust in Codex. A new content hash can require approval even if `hooks.json` stays the same. Note this in the pull request.

## Release

Maintainers release by setting one version in every manifest, then merging to `main`:

```bash
sh scripts/version.sh <version>
```

Claude Code offers an update only when the version changes. Codex and Pi follow `main`. CI fails when the manifests disagree. It warns when a Codex or Claude Code hook definition changes, because Codex users must trust a changed hook again.

[![Contributors](https://contributors-img.web.app/image?repo=JudgmentLabs/judgeval-coding-agent)](https://github.com/JudgmentLabs/judgeval-coding-agent/graphs/contributors)
