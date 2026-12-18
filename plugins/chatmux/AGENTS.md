# Notes for AI coding agents and contributors

`chatmux` drives AI chat websites (ChatGPT, Gemini, Perplexity, Claude.ai, ...) in a real Chrome/Edge browser that
the user logs into. It reads answer streams off the network through CDP and exposes them as a CLI (`chatmux`),
a Python library (`ChatMux`), an OpenAI-compatible HTTP API (`chatmux serve`), an MCP server (`chatmux mcp`), and
a Claude Code plugin.

Before changing code, read [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the code map, ask lifecycle,
design rationale, and invariants. To repair a broken site adapter from a diagnostics bundle, read
[docs/FIXING.md](docs/FIXING.md).

## Commands

```bash
uv pip install -e ".[dev]"                # or: pip install -e ".[dev]"
uv run --extra dev pytest -q              # offline: never starts a browser or contacts a site
uv run python scripts/eval_bench.py       # offline parser, redaction, and fast-path benchmarks
chatmux --help
```

## Rules

- **Don't run live tests casually.** `chatmux ask`, `login`, `open`, `capture`, `doctor --network`, and
  `doctor --live` use real consumer accounts and can trigger rate limits or blocks. Ask first, set
  `CHATMUX_HOME` to a scratch folder for experiments, and keep live requests small and few.
- **Never print to stdout in code reachable from `chatmux mcp`.** stdout is the MCP protocol channel. Log with
  `diagnostics.logger()`.
- **Keep the three front ends in sync.** Features added to `cli.py` also belong in `mcp_server.py`, `server.py`,
  `skills/chatmux/SKILL.md`, and `README.md`.
- **Error message wording is matched by `diagnostics.classify`.** When rewording an error, update `classify` and
  `tests/test_diagnostics.py`.
- **Parser changes need a fixture** in `tests/fixtures/`. Replays re-split streams into tiny chunks, so parsers must
  not depend on chunk boundaries.
- **New settings** go in `DEFAULT_SETTINGS` (`src/chatmux/config.py`) and the README's settings table.
- **Menu labels are hints, not truth.** Option selection goes through `Provider.wants` / `choose_from_menu` /
  `click_toggle_button` (`catalog.py` + `providers/options.py`). Warnings wording is matched by
  `verify._NOT_APPLIED` and `diagnostics.drift_warnings`.
- Adapters with `status = "experimental"` require live verification (`chatmux verify <p> --record`) before being
  marked `"verified"`.
