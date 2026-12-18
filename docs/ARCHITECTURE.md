# Architecture and contributor guide

This guide is for anyone changing `chatmux`'s code, whether a person or an AI coding editor. It covers how
the pieces fit, why they are built this way, and which invariants are easy to break. For using
the tool, see the [README](../README.md). For repairing a failure from a diagnostics report, see
[FIXING.md](FIXING.md).

## The idea in one paragraph

`chatmux` drives the chat websites (ChatGPT, Gemini, Perplexity, Claude.ai, ...) in a real Chrome/Edge window that
the user logs into, just as a person would. It types the prompt into the site's own input box, and the
site's own JavaScript builds and signs the API request. `chatmux` then reads the **answer stream off the
network** through the Chrome DevTools Protocol (CDP) and decodes it. Nothing re-implements the sites'
tokens or proof-of-work. The cost is a slower start, but there is nothing to update when a site changes
its anti-abuse checks. Reading the rendered page is only a fallback.

## Code map

| module | responsibility | key names |
|---|---|---|
| `client.py` | public async client facade (`ChatMux`, `ask_sync`) | `ChatMux`, `ask_sync` |
| `routing.py` | target routing, failover classification, and account failure health tracking | `candidates`, `failure_kind`, `record_failure`, `providers_info`, `accounts_info` |
| `slots.py` | worker tab slots, per-account locking, prewarming, and SPA navigation | `Slot`, `acquire`, `ensure_slot`, `free_page`, `prewarm`, `goto` |
| `runner.py` | single-ask execution pipeline, login guard, stream/DOM reading, retries, and media | `stream`, `attempt`, `run`, `run_inner`, `read`, `wait_started`, `get_conversation_id` |
| `session_ops.py` | login, check_login, logout, visible open windows, options scan, recover, and capture | `login`, `check_login`, `logout`, `open_window`, `list_options`, `recover`, `capture` |
| `browser.py` | starts or attaches to the shared, detached Chrome; contexts per account; exponential probe | `BrowserManager` (`llm.browser`), `find_browser`, `cdp_version` |
| `watchdog.py` | detached helper that closes Chrome after `idle_timeout` | `python -m chatmux.watchdog <pid>` |
| `tap.py` | CDP network capture: bounded-part accumulation, streaming chunks, and request diagnostics log | `NetworkTap`, `StreamCapture` (`single`/`multi`/`ws`) |
| `streams.py` | decoders shared by parsers: SSE, JSON-patch deltas (`PatchDoc`), WebChannel, protobuf | `SSEReader`, `PatchDoc`, `WebChannelReader`, `pb_parse` |
| `providers/base.py` | adapter contract (`Provider`, `StreamParser`, maturity `status`, `verified_scopes`) | `Provider`, `StreamParser`, `ProviderStatus`, `apply_options` |
| `providers/dom.py` | shared DOM selectors, composer/paste/upload helpers, and browser-side JS snippets | `wait_ready`, `submit`, `attach`, `is_generating` |
| `providers/options.py` | menu discovery, option matching, dynamic Radix filtering, `ObservationContext` | `choose_from_menu`, `choose_model`, `choose_mode`, `list_options` |
| `catalog.py` | dynamic options: fuzzy matching, thinking tiers, overrides (`options.json`), catalog & stale ID filter | `best_match`, `pick_thinking`, `set_override`, `observe`, `preview` |
| `providers/<site>.py` | one adapter per site: URLs, selectors, `stream_pattern`, parser | `ChatGPT`, `Gemini`, `Perplexity`, `Claude`, `DeepSeek`, `Qwen` |
| `providers/generic.py` | table-style adapters for experimental sites with one tolerant parser | `GenericParser`, `Grok`, `Mistral`, `Kimi`, `ZAI`, `Copilot`, `DuckAI` |
| `health.py` | account cooldowns, `needs_login`, usage-limit text, routing order (no browser) | `order_accounts`, `LIMIT_RE` |
| `files.py` | attachments: inline text vs upload vs bundle, secret filename guard | `prepare` |
| `history.py` | local conversation transcripts (threads) and provider/account handoff planning | `plans`, `Plan`, `begin`/`finish`, `render` |
| `jobs.py` | background jobs as detached worker processes with JSON status files | `start_job`, `load_job`, `wait_job`, `cancel_job` |
| `tasks.py` | council (panel, debate, judge) and the review/decide/plan/diagnose templates | `council`, `run_task`, `TASKS` |
| `diagnostics.py` | redaction (`redact_body`, `sanitize_html`), failure bundles, classification, report zip | `Timeline`, `save_bundle`, `classify`, `make_zip` |
| `doctor.py` | `chatmux doctor`: environment, browser, accounts, site reachability, live ping | `run`, `format_report` |
| `verify.py` | `chatmux verify`: live check matrix per provider; `chatmux locate`: find answer request | `CHECKS`, `run`, `locate`, `record_fixture` |
| `config.py` | `~/.chatmux` layout, settings, accounts, conversation ownership, browser state | `DEFAULT_SETTINGS`, `home()` |
| `types.py`, `errors.py` | `AskOptions`, `ChatResult`, `StreamEvent`, `Media`; exception hierarchy (`ChatMuxError`) | |
| `cli.py`, `mcp_server.py`, `server.py` | three front ends (CLI, MCP stdio, OpenAI-compatible HTTP `/v1/...` + thread offload) | |

The Claude Code plugin consists of `.claude-plugin/plugin.json`, `.mcp.json` (which starts `chatmux mcp` through `uv`),
and `skills/chatmux/SKILL.md` (which guides agent usage).

## Life of an ask

`ChatMux.stream()` is the single path. `ask`, `fanout`, `batch`, councils, jobs and every front end call it.

1. **Prepare files.** `files.prepare` turns paths into inline prompt text and/or files to upload (filtering secret filenames on globs/directories).
2. **Build the chain and plan each target.** The chain is the target plus the `fallback` targets (only the target
   when continuing the account's last chat without an id). For a follow-up, `history.plans` decides per target:
   continue the site chat (`native`), reopen an earlier chat of the conversation on that target and send it the
   turns it missed (`delta`, with `full` as its fallback), or start a new chat seeded with the transcript (`full`).
   `_attempt` runs one plan: `routing.candidates` lists usable accounts in routing order (`health.order_accounts`),
   or the account that owns the conversation.
3. **Acquire an account.** `slots.acquire` takes the first free account and holds an asyncio lock plus a
   cross-process file lock, so no two processes drive the same tab.
4. **`runner.run`** wraps the attempt in a `diagnostics.Timeline`. On failure, on adapter drift, or with
   `diagnostics=always`, it saves a bundle and sets `exc.diagnostics`.
5. **`runner.run_inner`**, one attempt on one account:
   - get the account's `Slot` (its tab and `NetworkTap`). For a new chat, swap in the prewarmed spare tab if ready;
   - navigate if needed (new chat, another conversation, or a `dirty` tab). For a follow-up, run the **reopen check**;
   - `wait_ready` (skipping repeat settle delays on prewarmed tabs). If `mode == "login"` on a site that also supports anonymous access (`supports_anonymous`), run `safe_check_login` pre-submit so expired cookies fail fast with `NotLoggedIn` instead of quietly falling back to logged-out mode;
   - `apply_options` (model, thinking, mode, tools; reuses the verified composer instead of polling twice; dynamic `#radix-*` ids are never cached) → `attach` (uploads);
   - **arm the capture before sending** (`tap.expect(stream_pattern, ...)`), so the request cannot be missed;
   - `submit` → `wait_started`: waits for the answer request, resending or retyping if the site ignored the send;
   - `read`: feed chunks to the parser and turn snapshots into text and reasoning deltas. Emit a `conversation`
     event as soon as the id is known. End on the parser's `done`, on settling plus a short quiet period, or on
     `quiet_seconds` of silence (with immediate DOM read instead of fixed fallback waits);
   - resolve `get_conversation_id` immediately when `conversation_url_regex` is empty, otherwise poll briefly;
   - check for usage limits, collect media and sources, and build the `ChatResult` (`source="dom"` on fallback).
6. **Bookkeeping.** Record success (health, uses today, conversation owner), start the prewarm of the next
   new-chat tab, and add notes (fallback used, handoff, options not found) to `warnings`. Record the turn in
   `history.begin` / `history.finish` (skipped for `temporary` asks or `history=false`).
7. **On failure,** `routing.failure_kind` sorts whether to retry another account, fail over to the next provider,
   or re-raise immediately (`ResponseError` after prompt sent).

## Design decisions and why

**A real, detached Chrome.** Chrome is launched as an ordinary process, not by Playwright, with its own profile
and a CDP port. Logins survive restarts and pass browser checks more reliably. Every process (CLI, MCP server, HTTP
server, job workers) attaches to the same instance through `~/.chatmux/browser.json`.

**Network first, DOM second.** Parsers decode the site's own stream (`PatchDoc`, SSE, NDJSON, WebChannel+protobuf),
which gives reasoning, sources, conversation ids, and media URLs without layout fragility. Inline DIL JSX tags in
logged-in ChatGPT (`<Entity>`, `<Link>`, `<Cite>`) and Gemini follow-up `<ElicitationsGroup>` blocks are stripped
outside code fences. Reading the page DOM (`source="dom"`) triggers a drift diagnostic bundle so adapters stay updated.

**One tab per account, plus a spare.** An account's `Slot` keeps its working tab and active conversation open,
prewarming a spare tab while answers stream because logged-out ChatGPT and Gemini cannot reopen older URLs.
One-shot CLI asks keep prewarm off since the CLI exits immediately.

**Failover & Handoff.** `failure_kind` separates account-level failures (`UsageLimit`, `NotLoggedIn`, `SendFailed`,
HTTP 401/403/429) from provider-level ones (`BrowserError`, `AttachmentError`). Failover never occurs after output
begins; follow-ups fail over via `history.py` full/delta transcript handoffs.

**Dynamic menu matching (`catalog.py`).** Labels are resolved live from menus, overrides (`options.json`),
synonyms (`MODE_WORDS`), and thinking tiers (`thinking_tier`) without crossing model generations. Transient
`#radix-*` DOM ids are filtered out when reading or saving learned openers.

**Fast secret redaction (`diagnostics.py`).** `redact_body` parses valid JSON recursively (scanning strings only
when `=` or `:`+`"` appear) and uses an unrolled string pattern for non-JSON fallback, while `sanitize_html` strips
hidden inputs, token meta tags, and sensitive `data-*` attributes.

**Background jobs (`jobs.py`).** Long tasks (`research`, `video`, councils) spawn detached workers writing to
`~/.chatmux/jobs/<id>.json`. On Windows, workers break away from the parent job object so host exits don't kill them.

**Three front ends, one feature set.** `cli.py`, `mcp_server.py`, and `server.py` share `ChatMux`, `jobs.py`,
and `tasks.py`, offloading blocking disk/bundle I/O onto worker threads so async servers stay responsive.

## Invariants

- **Nothing prints to stdout inside `chatmux mcp`.** stdout is the MCP channel; use `diagnostics.logger()` (`~/.chatmux/logs/chatmux.log`).
- **MCP file paths must be absolute.**
- **HTTP `/v1/*` `files` and paths only accept direct loopback clients** (`X-Forwarded-For` / `Forwarded` headers deny local-file reads).
- **Arm `tap.expect` before `submit`.**
- **Parsers must remain chunk-boundary independent** (tested at 7- and 333-char re-splits).
- **Keep `diagnostics.classify` substring matches aligned** with error wordings in `runner.py` / `providers/`.
- **`ChatResult.warnings` is part of the user contract** (never bury warnings only in logs).
- **Secrets/cookies never leave `~/.chatmux` in diagnostics, bundles, or Git commits.**

## State on disk

Everything lives under `~/.chatmux` (override with `CHATMUX_HOME`): `chrome-profile/`, `settings.json`,
`accounts.json`, `accounts/`, `conversations.json`, `history/`, `options.json`, `catalog/`, `media/`,
`jobs/`, `tmp/`, `diagnostics/`, `logs/`, `browser.json`, and `locks/`.

## Common changes

- **Adding a provider:** Subclass `Provider` in `providers/<name>.py` (or add a table entry in `generic.py`),
  register in `providers/__init__.py` with `status="experimental"`, capture traffic with `chatmux capture <name>`,
  add a fixture in `tests/fixtures/`, and verify live via `chatmux verify <name> --record` before changing `status="verified"`.
- **Fixing a broken adapter:** Run `chatmux report` and follow [FIXING.md](FIXING.md).
- **Adding options/settings:** Update `AskOptions` / `DEFAULT_SETTINGS` alongside `cli.py`, `mcp_server.py`,
  `server.py`, `skills/chatmux/SKILL.md`, and `README.md`.

## Testing & benchmarks

```bash
uv run --extra dev pytest -q          # offline unit + fixture suite (no browser/network)
uv run python scripts/eval_bench.py   # parser throughput, redaction, and engine fast-path benchmarks
```

Use a scratch `CHATMUX_HOME` and keep live asks minimal when verifying against real consumer accounts.

## Platform notes

- **Windows:** Detached jobs use `CREATE_BREAKAWAY_FROM_JOB`, atomic file replacement retries brief `PermissionError`
  locks, and the CLI forces UTF-8 stdio.
- **Linux:** `background` / `visible` browser modes need a display (`mode=headless` or `xvfb-run` on headless servers).
- **Proxies:** Chrome uses system proxy settings; `chatmux doctor` checks both OS and `HTTP(S)_PROXY`.
