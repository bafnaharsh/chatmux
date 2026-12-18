<p align="center">
  <img src="assets/chatmux-logo.png" alt="chatmux logo" width="180" />
</p>

# chatmux

Multiplex consumer AI web chats (ChatGPT, Gemini, Perplexity, Claude.ai, DeepSeek, Qwen, Grok, Mistral, Kimi, Z.ai, Copilot, duck.ai) from scripts, terminals, and coding agents.

`chatmux` drives real local Chromium/Edge sessions you sign into yourself, captures responses from the sites' own network streams via Chrome DevTools Protocol (CDP), and exposes one unified interface—no per-token API keys required.

Ships as:

- a **CLI** (`chatmux`),
- a **Python library** (`ChatMux`, `ask_sync`),
- an **OpenAI-compatible HTTP API** (`chatmux serve`),
- an **MCP server** (`chatmux mcp`),
- a **Claude Code plugin** (MCP server + `chatmux` skill).

> **Use at your own risk.** Automating consumer web apps runs on your own accounts and sessions. Keep volumes reasonable and human-like.

---

## How it works

```text
your script / agent / CLI
   │  ask("gemini:work", "...", mode="image")
   ▼
ChatMux client ── shared local Chrome/Edge ── one tab per account
   │   1. types into the site's composer (the site's own JS signs requests)
   │   2. intercepts the streaming API response via CDP (Network.streamResourceContent)
   │   3. decodes SSE / NDJSON / PatchDoc JSON deltas / WebChannel+protobuf / WebSockets
   ▼
text, reasoning, conversation_id, sources, media, warnings
```

- **Shared background browser:** Started once on demand and reused across CLI, HTTP, MCP, and background jobs via `~/.chatmux/browser.json`, with an idle auto-shutdown watchdog (`idle_timeout`).
- **Network-first, DOM fallback:** Reads structured network responses directly for reasoning traces, web citations, conversation IDs, and media URLs; falls back to DOM extraction (`source="dom"`) and saves a diagnostic drift bundle when a site changes format.
- **No anti-bot bypass:** Drives a normal Chrome/Edge profile; run `chatmux open <provider>` if a site asks for manual verification or login.

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for module boundaries, pipeline lifecycle, and invariants.

---

## Install & setup (for cloners)

Requires **Python 3.10+**, [uv](https://docs.astral.sh/uv/) (recommended), and an installed Chromium browser (**Chrome, Edge, Brave, or Chromium**—no separate `playwright install` needed).

```bash
git clone https://github.com/bafnaharsh/chatmux.git
cd chatmux/plugins/chatmux

uv venv
uv pip install -e ".[dev]"   # or: pip install -e ".[dev]"

chatmux doctor               # check Python, browser binary, and workspace health
chatmux doctor --network     # probe provider websites without sending any prompts
```

### Connecting your provider accounts (local only)

Browser cookies, sessions, history, and diagnostics live strictly outside Git in `~/.chatmux/` (override with `CHATMUX_HOME`) and must never be committed.

```bash
chatmux login chatgpt                  # opens a browser window for your default account
chatmux login chatgpt:work             # isolated named account (separate cookies/session)
chatmux login perplexity --anonymous   # logged-out mode (where supported)
chatmux accounts                       # view setup, daily usage, cooldowns, status
chatmux check chatgpt                  # verify login session state
chatmux logout chatgpt:work            # clear cookies / delete isolated session
```

> Login-configured accounts (`mode="login"`) fail fast with `NotLoggedIn` if cookies expire on sites that also allow anonymous access, preventing silent fallback to logged-out tiers.

---

## Quick start

```bash
chatmux providers                                    # status, anonymous support, accounts
chatmux ask chatgpt "Explain CRDTs in 3 bullets"
chatmux ask chatgpt "Latest Playwright release?" --mode search
chatmux ask gemini "A watercolor fox" --mode image   # saved to ~/.chatmux/media/
chatmux ask chatgpt,gemini,perplexity "Compare X vs Y"   # parallel fan-out
echo "long prompt" | chatmux ask perplexity -        # read prompt from stdin
chatmux ask gemini "..." --json                      # structured JSON output

# Follow-ups & cross-provider handoffs
chatmux ask perplexity "Find 3 recent CRDT papers"
chatmux ask chatgpt --conversation <id> "Compare them in a table"
chatmux ask chatgpt --conversation last "Summarize the thread"

# Attachments, fallbacks & background jobs
chatmux ask chatgpt "Review this code" -a src/ -a architecture.png
chatmux ask chatgpt "..." --fallback gemini,perplexity
chatmux ask gemini "Deep research on X" --mode research --background
chatmux wait <job-id>

# Multi-model panel & structured decisions
chatmux council "Shard by tenant or region?" -t chatgpt,gemini,perplexity --judge chatgpt --rounds 1
chatmux review -a src/ "focus on error handling" -t chatgpt,gemini
chatmux decide "Kafka vs SQS?" --option Kafka --option SQS -t chatgpt,gemini
```

---

## Multi-provider accounts, handoffs & options

- **Routing (`routing` setting):** `round-robin` (default), `fill-first`, or `least-used`. Bare targets (`chatgpt`) automatically balance across usable accounts and fail over cleanly across `--fallback` targets before output starts.
- **Provider handoffs:** Switching providers or accounts mid-conversation sends a transcript summary (`full` or `delta` when returning to an earlier site) via `~/.chatmux/history/`. Inspect with `chatmux history [<id>]`.
- **Attachments (`-a` / `files`):** Small text sets up to `inline_files_max_chars` (60k) go inline; binaries, images, PDFs, or larger bundles upload through the site picker. Globs and folders skip dotfiles and likely secret filenames (`.env`, `*.pem`, `*.key`, etc.).
- **Dynamic models, modes & tools:** Sites rename menus frequently. `chatmux` inspects live menus, filters transient `#radix-*` CSS selectors, matches model generations safely, and accepts user overrides:

```bash
chatmux options gemini                                        # inspect live models, modes, tools
chatmux options chatgpt --cached                                # last recorded catalog offline
chatmux options chatgpt --set mode:research="Deep research"     # override without code edits
chatmux options claude --set opener:models='[data-testid="model-selector"]'
```

---

## Python library

```python
import asyncio
from chatmux import ChatMux, ask_sync, jobs
from chatmux.tasks import council, run_task

async def main():
    async with ChatMux() as mux:
        r = await mux.ask("gemini", "Summarize RFC 9110 in 5 bullets")
        print(r.text, r.conversation_id, r.sources)

        r2 = await mux.ask("chatgpt", "Critique that summary", conversation_id=r.conversation_id)
        async for ev in mux.stream("chatgpt:user", "Write a haiku", thinking="high"):
            if ev.type == "text":
                print(ev.delta, end="", flush=True)

        results = await mux.fanout(["chatgpt", "gemini", "perplexity"], "Is P=NP?")
        batch_out = await mux.batch(["q1", "q2", "q3"], ["chatgpt", "gemini"])
        c = await council(mux, "Tabs or spaces?", ["chatgpt", "gemini"], judge="chatgpt", rounds=1)
        rv = await run_task(mux, "review", "", ["chatgpt", "gemini"], files=["src/"])

asyncio.run(main())
# Or synchronously:
print(ask_sync("perplexity", "hi").text)
```

---

## OpenAI-compatible HTTP API

```bash
chatmux serve    # default: http://127.0.0.1:8765/v1  (--api-key KEY required off loopback)
```

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8765/v1", api_key="unused")
resp = client.chat.completions.create(
    model="chatgpt:user",
    messages=[{"role": "user", "content": "Hello"}],
)
```

Endpoints & features:

- `POST /v1/chat/completions` — streaming & non-streaming (`reasoning_content`, `conversation_id`, extra `chatmux` metadata with `media`, `sources`, `warnings`, `handoff`, `options`).
- `POST /v1/fanout`, `POST /v1/batch`, `POST /v1/council`
- `POST /v1/jobs`, `GET /v1/jobs`, `GET /v1/jobs/{id}?wait=60`, `DELETE /v1/jobs/{id}`, `POST /v1/recover`
- `GET /v1/providers`, `GET /v1/accounts`, `GET /v1/history`, `GET /v1/history/{conversation_id}`
- `GET /v1/options/{target}`, `PUT /v1/options/{provider}/overrides`
- Direct loopback-only enforcement for `files` paths (blocks `X-Forwarded-For` / `Forwarded` reverse-proxy spoofing).

---

## MCP server & Claude Code plugin

```json
{"mcpServers": {"chatmux": {"command": "chatmux", "args": ["mcp"]}}}
```

In Claude Code (with `uv` on `PATH`):

```text
/plugin marketplace add <path-to-repo>/plugins
/plugin install chatmux@prsnl-plugins
```

Exposed MCP tools:
- **Chat:** `list_providers`, `ask`, `fanout`, `batch`, `conversation_history`
- **Jobs & recovery:** `start_job`, `get_job`, `list_jobs`, `cancel_job`, `recover`
- **Tasks:** `council`, `review`, `decide`, `plan`, `diagnose`
- **Setup & menus:** `login`, `use_anonymous`, `list_options`, `set_option_override`, `check_login`

*(Pass absolute file paths to MCP `files`, since the MCP server working directory differs from the caller's.)*

---

## Providers & maturity

- **Verified:** Live-tested end-to-end with maintained parser/fixture coverage.
- **Experimental:** Included adapter that needs live verification on your session before relying on it in production.

| provider | status | anonymous | verified / tested notes |
|---|---|---|---|
| `chatgpt` | `verified` | yes | Logged-out NDJSON chat/search/follow-ups; logged-in SSE streaming, search citations & inline `<Entity>`/`<Link>`/`<Cite>` verified live |
| `gemini` | `verified` | yes | Logged-out WebChannel chat, follow-ups, mode picker verified live (with `<ElicitationsGroup>` cleanup) |
| `perplexity` | `verified` | yes | Logged-out search/citations & logged-in chat/follow-ups/search verified live |
| `claude`, `deepseek`, `qwen`, `grok`, `mistral`, `kimi`, `zai`, `copilot`, `duckai` | `experimental` | varies | Site reachability checked via `doctor --network` (`qwen`, `grok`, `mistral`, `kimi`, `zai`, `duckai` show chatboxes; `claude`, `deepseek`, `copilot` require login). Run `chatmux verify <p> --record` to graduate |

---

## Settings

`chatmux config` prints active settings stored in `~/.chatmux/settings.json`; `chatmux config key=value` updates them.

| key | default | meaning |
|---|---|---|
| `mode` | `background` | `background` (off-screen real window), `headless`, or `visible` |
| `browser_path` | auto | Path to Chrome/Edge/Brave/Chromium |
| `idle_timeout` | `600` | Seconds before idle browser closes |
| `response_timeout` | `600` | Max seconds per answer (`×6` for `research`/`video`) |
| `stall_timeout` | `180` | Max silence seconds mid-stream after stop button clears |
| `send_timeout` | `30` | Seconds waiting for stream start |
| `block_resources` | `true` | Block heavy assets (`images`/`fonts`) except during `image`/`video` asks |
| `prewarm` | `true` | Keep one spare fresh tab ready per account |
| `routing` | `round-robin` | `round-robin`, `fill-first`, or `least-used` |
| `inline_files_max_chars` | `60000` | Inline text threshold before bundling into an upload |
| `diagnostics` | `on` | Save bundles on error/drift (`on`), always (`always`), or `off` |
| `history` | `true` | Store local transcripts in `~/.chatmux/history/` for handoffs |
| `handoff_max_chars` | `60000` | Transcript budget on cross-provider handoff |

---

## Troubleshooting & diagnostics

```bash
chatmux doctor --network           # verify browser + site composers without sending prompts
chatmux doctor --live perplexity   # send one small test prompt
chatmux report                     # list failure/drift bundles
chatmux report --zip               # package redacted bundles -> chatmux-report-<time>.zip
chatmux verify <provider> --record # scripted verification + parser fixture recording
chatmux capture <provider>         # record live network traffic while chatting manually
```

Diagnostics bundles and zip reports automatically redact secret headers, cookies, CSRF/API keys, bearer tokens, hidden inputs, and home paths. See [docs/FIXING.md](docs/FIXING.md) for bundle failure categories and repair recipes.

---

## Development

```bash
cd plugins/chatmux
uv run --extra dev pytest -q          # offline suite (mocked browsers + recorded fixtures)
uv run python scripts/eval_bench.py   # parser throughput, redaction speed, and fast-path benchmarks
```

For contributor invariants, architecture details, and adding providers, see [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) and [AGENTS.md](AGENTS.md).
