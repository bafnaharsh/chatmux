<p align="center">
  <img src="plugins/chatmux/assets/chatmux-logo.png" alt="chatmux logo" width="180" />
</p>

# chatmux

Browser-backed interface and Claude Code plugin for consumer AI web chats (ChatGPT, Gemini, Perplexity, and experimental providers).

`chatmux` drives a real Chrome/Edge browser session you log into yourself, reads responses from the site's own network stream via CDP, and exposes one unified **CLI**, **Python library**, **OpenAI-compatible HTTP API**, and **MCP server** with no per-token API keys.

> **Security & privacy:** Browser cookies, sessions, history, and diagnostics live strictly outside the repo under `~/.chatmux/` (`CHATMUX_HOME`). Nothing personal is ever checked into Git.

## Quick start

```bash
cd plugins/chatmux
uv venv && uv pip install -e .        # or: pip install -e .

chatmux doctor --network               # verify Chrome/Edge and site reachability
chatmux providers                      # see verified vs experimental providers
chatmux login chatgpt                  # log in with your own browser session
chatmux login gemini --anonymous       # or use logged-out where supported
chatmux ask chatgpt "Summarize RFC 9110 in 3 bullets"
```

## Documentation

- [plugins/chatmux/README.md](plugins/chatmux/README.md) — full user guide, installation, multi-account routing, HTTP/MCP/Python usage, and cloning instructions
- [plugins/chatmux/docs/ARCHITECTURE.md](plugins/chatmux/docs/ARCHITECTURE.md) — internals, invariants, ask pipeline, and platform notes
- [plugins/chatmux/docs/FIXING.md](plugins/chatmux/docs/FIXING.md) — repairing adapters from diagnostics bundles
- [plugins/chatmux/skills/chatmux/SKILL.md](plugins/chatmux/skills/chatmux/SKILL.md) — agent MCP skill instructions

## Claude Code plugin

```text
/plugin marketplace add ./plugins
/plugin install chatmux@prsnl-plugins
```
