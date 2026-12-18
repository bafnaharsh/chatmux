# Fixing a failure from a diagnostics report

Web chat apps change their pages and APIs without notice, and other machines bring other networks,
browsers and locales. Instead of asking for a reproduction, `chatmux` records what it saw at the moment of failure,
in a **diagnostics bundle**. This page explains how to read a bundle and which code to change.

## Getting the report

On the machine where it failed:

```bash
chatmux doctor --network           # checks the machine; opens each site without sending a prompt
chatmux doctor --live perplexity   # optional: sends one tiny prompt ("pong") to the targets named
chatmux report                     # lists the bundles, newest first
chatmux report --zip               # packages bundles + doctor report + failed jobs + log -> chatmux-report-<time>.zip
```

The zip contains prompts, answers and page screenshots, but no cookies, passwords or auth headers.
To record a bundle for every ask, including successful ones, run `chatmux config diagnostics=always`
and reproduce the problem.

## Zip layout

```text
environment.json           chatmux/Python/Playwright versions, OS, browser path+version, locale, proxy env (redacted), accounts
doctor/doctor-<time>.json  the last `chatmux doctor` result
jobs/<id>.json, <id>.log   failed or interrupted background jobs, with the worker's stdout/stderr (tracebacks)
chatmux.log                recent activity: every ask's start/end/failure
bundles/<time>-<provider>-<category>/
    SUMMARY.md             start here: diagnosis, what to check, timeline, context
    report.json            the same, structured: error + traceback, timeline, adapter config, capture, parser state
    screenshot.png         the tab when it failed
    page.html              DOM snapshot (scripts/styles stripped, hidden inputs/tokens redacted)
    page.txt               visible text of the page
    selectors.json         for each adapter selector group: how many elements match, whether visible, their text
    network.jsonl          the tab's recent XHR/fetch/WebSocket requests with redacted bodies and WebSocket frames
    console.jsonl          page console errors
    stream.txt             the raw answer stream the adapter captured (if any)
    fixture.json           stream.txt in tests/fixtures format
```

## Where the code lives

| file | what it does |
|---|---|
| `src/chatmux/providers/<name>.py` | one adapter per site: selectors, stream URL pattern, stream parser (`chatgpt`, `gemini`, `perplexity`, `claude`, `deepseek`, `qwen`) |
| `src/chatmux/providers/generic.py` | table-style adapters for `grok`, `mistral`, `kimi`, `zai`, `copilot`, `duckai`, sharing `GenericParser` |
| `src/chatmux/providers/base.py` | adapter contract (`Provider`, `StreamParser`, `status`, `verified_scopes`), routing hooks |
| `src/chatmux/providers/dom.py` | shared DOM selectors, `wait_ready`, composer/paste/upload helpers, `detect_limit`, `probe_selectors` |
| `src/chatmux/providers/options.py` | menu discovery, option matching (`apply_options`, `list_options`), Radix selector filtering |
| `src/chatmux/runner.py` | ask pipeline: pre-submit login guard, tap expect, send/retry (`wait_started`), stream/DOM reading |
| `src/chatmux/session_ops.py` | login windows, `check_login`, `logout`, `recover`, `capture` |
| `src/chatmux/tap.py` | CDP network capture (`NetworkTap`, `StreamCapture`) and bounded-chunk request log |
| `src/chatmux/streams.py` | stream decoders shared by parsers (SSE, NDJSON, WebChannel, protobuf, `PatchDoc`) |
| `src/chatmux/health.py` | usage-limit detection (`LIMIT_RE`), cooldowns, routing |
| `src/chatmux/diagnostics.py` | redaction (`redact_body`, `sanitize_html`), bundles, and classification (`classify`) |

Each adapter declares the following, and a site change usually breaks one of them:

- `composer_selectors`, `send_selectors`, `stop_selectors`, `assistant_selectors`, `popup_selectors`,
  `login_gate_selectors`: the CSS selectors that find things on the page.
- `stream_pattern` (a regex on the URL), `stream_method` and `stream_kind` (`single`: one HTTP response;
  `multi`: several requests or long-polls; `ws`: a WebSocket): which request carries the answer.
- `make_parser()`: the parser that turns the raw stream into text, `done`, `conversation_id`, `sources` and `media`.
- `conversation_url_template` / `conversation_url_regex`: how to reopen a chat.
- `model_menu_openers`, `tools_menu_openers`, `mode_items`, `thinking_items`: model, mode and tool pickers.

## By category (the folder name's last part)

| category | meaning | where to look, what to change |
|---|---|---|
| `composer_not_found` | the chat box was not found | `selectors.json` → `composer`: none visible? Check `screenshot.png` for a redesign, a banner or a login wall. Update `composer_selectors`, or add the banner's close button to `popup_selectors`. |
| `send_failed` | prompt typed, no answer request seen | If `screenshot.png` shows the message was sent, the API moved: in `SUMMARY.md` "stream-like requests" / `network.jsonl`, find the request whose response holds the answer and update `stream_pattern` / `stream_method` / `stream_kind`. If the text is still in the box: `send_selectors`, or Enter no longer sends. |
| `format_changed` | answer request captured, parser got no text | `stream.txt` is the new format. Update the parser in the adapter (or `GenericParser`), then add a regression fixture (below). |
| `adapter_drift` | ask worked, but with warnings: answer read from the page (`source=dom`), or a model/mode not found | Same as `send_failed`/`format_changed` for `source=dom`. For options, compare the menu entries in `page.html`/`selectors.json` with `mode_items`/`thinking_items`. The fixture's `text` is already filled with the answer the page showed. |
| `timeout` | no end of answer in time | Did the site finish (`screenshot.png`)? If so, the end detection is wrong: the parser's `done` flag, `quiet_seconds`, `stop_selectors`. `chatmux recover` reads finished answers. |
| `http_error` | the answer request returned an error | `stream.txt` / `network.jsonl` hold the error body. 401/403 means the session is invalid; 5xx is the site's own problem. |
| `login` | the site wants a login | `chatmux login <target>`. If the account *is* logged in, `check_login` / `login_gate_selectors` are wrong (`selectors.json` → `login_gate`). |
| `usage_limit` | account out of messages | Not a bug unless `page.txt` has **no** limit notice: then `LIMIT_RE` (`health.py`) or `detect_limit` (`dom.py`) has a false positive. |
| `attachment` | upload refused | `selectors.json` → `file_inputs` (the page's `<input type=file>`), `attach_menu_items`. Some sites need a login to upload. |
| `conversation_reopen` | follow-up to a chat the site could not reopen | Expected for logged-out sessions. If logged in: `conversation_url_template`/`regex` vs the URL in `report.json`. |
| `network` | site unreachable / firewall block page | Not a code issue: proxy/firewall on that machine (`environment.json` → `proxy_env`). |
| `bot_check` | Cloudflare-style check | `chatmux open <target>`, pass it by hand. |
| `browser_launch` / `browser` | Chrome could not start or be reached | `environment.json` → `browser.found`; `browser_path`, `chatmux stop`, `mode=headless` on servers. Code in `browser.py`. |
| `unexpected` | a bug in chatmux | `report.json` → `error.traceback`; the timeline shows the last step reached. |

The timeline in `SUMMARY.md` shows each step with seconds since the start (navigate, composer ready, options
applied, attached, submitted, send retries, send result, stream read, done), so it shows where an ask stopped.

## Turning a bundle into a regression test

1. Copy `fixture.json` to `tests/fixtures/<provider>_<what>.json`.
2. Set `text` to the answer the page showed (`page.txt` / `screenshot.png`), unless it was already filled in.
   Keep `conversation_id` if the parser should report it.
3. Fix the parser until `uv run --extra dev pytest tests/test_parsers.py -k <provider>` passes. Each fixture is
   replayed as recorded and re-split into 7- and 333-character chunks, which catches parsers that depend on chunk boundaries.
4. Run the whole suite: `uv run --extra dev pytest -q`.

For selector or flow problems (no stream involved), test by hand after the fix with
`chatmux doctor --network <provider>`, which checks the composer without sending, and then
`chatmux doctor --live <provider>`, which sends one tiny prompt.

## Tools that do the legwork

- `chatmux verify <provider> [--record] [--only checks] [--slow]` runs a scripted live check matrix and writes a
  report with a bundle per problem; `--record` saves passing answers as fixtures (already replay-checked).
- `chatmux locate <bundle> "words of the answer"` finds the request in `network.jsonl` that carried the answer and
  prints the `stream_pattern` / `stream_method` / `stream_kind` to set, saving the raw body and a fixture skeleton.

## When a bundle is not enough

`chatmux capture <provider>` opens a visible window and records the site's API traffic while you chat by hand.
That shows the request a fresh adapter needs. `chatmux open <target>` shows the page as `chatmux` sees it.
