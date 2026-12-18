---
name: chatmux
description: Ask web chat apps through the user's local browser sessions for second opinions, parallel fan-out, councils, live search, deep research, and image/video tasks.
---

# ChatMux

Use `chatmux` MCP tools to access web chat apps without API keys. A target is `provider` or
`provider:account`, such as `gemini` or `chatgpt:work`.

## Provider status

Verified: `chatgpt`, `gemini`, `perplexity`. Prefer these for reliable work.

Experimental / in-development: `claude`, `deepseek`, `qwen`, `grok`, `mistral`, `kimi`,
`zai`, `copilot`, `duckai`. Verify behavior before relying on them.

Call `list_providers` first. It reports status, setup, health, cooldowns, modes, and accounts.
The status terms mean:

- `verified`: live-maintained verification has passed.
- `experimental`: included adapter, not yet in the verified live scope.
- `partial`: some supported behavior is verified or maintained.

Never assume a provider is verified from registration or anonymous support.

## Setup

Account setup is the user's decision. Browser cookies and sessions stay local under
`~/.chatmux/` or `CHATMUX_HOME`; never ask for credentials and never expose them in output.

- `login(target)` opens a browser for the user when `supports_login` is true.
- `use_anonymous(target)` is allowed only when `supports_anonymous` is true.
- If setup is missing, report the next step and ask the user to choose.
- Accountless providers must not receive a login prompt.

## Core tools

- `ask(target, prompt, ...)`: answer, conversation ID, sources, media, warnings, and options.
- `fanout(targets, prompt)`: one prompt to several targets.
- `batch(prompts, targets)`: independent prompts across usable accounts.
- `conversation_history(id)`: recorded conversation and provider handoffs.
- `list_options(target)`: live models, tools, modes, thinking levels, and changes.
- `set_option_override(...)`: teach a renamed menu label.

Pass `conversation_id` back for follow-ups. With another target, `chatmux` hands off the local
conversation transcript. Pass absolute paths for `files`; remote image URLs are not uploaded.

Useful options: `mode` (`chat`, `search`, `research`, `image`, `video`, `canvas`),
`thinking` (`off` through `max`), `model`, `tools`, `fallback`, and `temporary`.

## Slow and grouped work

Use `start_job` for research, video, councils, and tasks that may take several minutes.
Call `get_job(job_id, wait_seconds=300)` while working. `recover(job_id)` or
`recover(target, conversation_id)` reads an interrupted answer without sending it again.

- `council`: independent answers, optional debate rounds, final synthesis.
- `review`: APPROVE | REQUEST_CHANGES | NEEDS_DISCUSSION.
- `decide`: chosen option.
- `plan`: ordered plan with risks and open questions.
- `diagnose`: likely root cause.

Use `jobs` and `cancel_job` to manage background work.

## Reliability

Read every warning. Use another account or verified fallback when a provider reports setup,
usage, login, or reachability failures. Do not retry rapidly or send secrets.

For adapter failures, report the diagnostics path and suggest `chatmux doctor --network`.
For live provider graduation, use `chatmux verify <provider> --record` and keep only replayable
fixtures. Do not mark providers verified without live evidence.
