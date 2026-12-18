"""MCP server (stdio) exposing web LLM chats as tools for agents.

    chatmux mcp

stdout belongs to the MCP protocol: nothing in this process may print to it. A stray print corrupts the
JSON-RPC stream. Log with diagnostics.logger() (~/.chatmux/logs/chatmux.log); run() sends other loggers'
warnings to stderr.

The 20 tools mirror the CLI (cli.py) and the HTTP API (server.py) over the same client.ChatMux, jobs.py and
tasks.py functions. Tool docstrings and INSTRUCTIONS are what the agent sees, so keep them short and exact.

Conventions:
- Expected failures are returned as a dict with "error" (built by _error()), not raised,
  so the agent gets the next step (ask the user to set up, report the diagnostics bundle, call recover).
- files must be ABSOLUTE paths (_check_files): this server's working directory is not the agent's.
- Setting up an account is the human's decision: _setup_hint tells the agent to ask the user whether to
  log in or use the site anonymously; the agent must not pick on its own.
- Waits are capped: get_job at 600 s to fit tool-call timeouts, recover at 1800 s. Slow work goes through
  jobs (start_job, or background=True for councils and tasks), collected with get_job.

Layout: INSTRUCTIONS; shared ChatMux client; result/error helpers; ask tools; background jobs;
council and tasks; setup tools; run().
"""

from __future__ import annotations

import asyncio
import logging
import os
import sys
from typing import Any

try:  # mcp >= 2
    from mcp.server.mcpserver import MCPServer as _Server
except ImportError:  # mcp 1.x
    from mcp.server.fastmcp import FastMCP as _Server  # type: ignore[no-redef]

from . import catalog, history as historymod, jobs as jobsmod
from .client import ChatMux
from .errors import ProviderNotSetUp, ChatMuxError
from .providers import get_provider
from .tasks import CouncilResult, council as run_council, run_task
from .types import ChatResult

# Sent to the client at initialisation as the server's usage notes for the agent.
INSTRUCTIONS = """\
Use web chat apps through the user's own browser sessions, without API keys. A target is
"provider" or "provider:account".
- Verified providers: chatgpt, gemini, perplexity. Experimental/in-development providers:
  claude, deepseek, qwen, grok, mistral, kimi, zai, copilot, duckai. Prefer verified providers
  for reliable work; treat experimental results and setup as less mature.
- Call list_providers first: status, set-up accounts and health (cooldowns).
- Setup is the human's choice. call login where supports_login is true; use_anonymous only
  where supports_anonymous is true. Never guess credentials.
- ask returns text plus conversation_id; pass conversation_id back to continue that chat. Passing it
  with a different target hands the conversation over: that provider gets the conversation so far and
  continues it (switching back later sends only what it missed). conversation_id "last" = the newest one.
  files attaches local files (ABSOLUTE paths; folders and globs work). fallback lists other targets
  to use if the first one's accounts are out of messages or logged out.
- Slow work (mode research or video, big reviews): call start_job, keep working, then get_job with
  wait_seconds to collect the answer. A job that timed out can still be read with recover.
- fanout: same prompt to several targets. council: several models answer, optionally debate, and a
  judge writes one synthesis. review / decide / plan / diagnose: task templates (one target, or a
  council when several are given) with a parsed verdict.
- mode: search | research | image | video | canvas; thinking: off..max. Sites rename and add models and
  tools often: list_options shows what the page offers now (and what changed); model and tools take those
  labels (or part of one), and set_option_override teaches a new label without a code change.
Each answer comes from a real consumer account: keep prompts free of secrets the user would not
paste into that website, and respect the sites' usage limits."""

# One ChatMux for the life of the server, created on first use, so tool calls share the browser
# connection and per-account tabs and locks. Unlike the one-shot CLI it leaves the prewarm setting on:
# this process lives on, so the fresh chat tab loaded after each answer can serve the next ask.
_llm: ChatMux | None = None
_llm_lock = asyncio.Lock()


async def _client() -> ChatMux:
    """The shared client (the lock stops concurrent first calls from creating two)."""
    global _llm
    async with _llm_lock:
        if _llm is None:
            _llm = ChatMux()
        return _llm


def _result(r: ChatResult, include_reasoning: bool) -> dict[str, Any]:
    """ChatResult for the agent: without adapter-internal meta (but with "handoff" when the conversation
    moved to another provider, and "options": what each requested model / mode / tool matched in the
    site's menus), and with reasoning only on request."""
    d = r.to_dict()
    if not include_reasoning:
        d.pop("reasoning", None)
    meta = d.pop("meta", None) or {}
    if meta.get("handoff"):  # the conversation moved to this target (history.py)
        d["handoff"] = meta["handoff"]
    if meta.get("options"):  # base.Provider picks, filed by client._file_observations
        d["options"] = meta["options"]
    return d


def _setup_hint(exc: ProviderNotSetUp) -> dict[str, Any]:
    """Error for a target that was never set up. next_step makes the agent ask the user first: logging in
    uses the human's own account and anonymous use is their choice, so the agent must not pick either."""
    prov = get_provider(exc.provider)
    supports_login = getattr(prov, "supports_login", prov.name != "duckai")
    steps = []
    if supports_login:
        steps.append(f"Ask the user whether to log in (call login with target='{exc.target}')")
    if getattr(prov, "supports_anonymous", False):
        steps.append(f"use it without an account (call use_anonymous with target='{exc.target}')")
    next_step = "; ".join(steps) if steps else f"Use chatmux doctor --network to verify provider '{exc.provider}'"
    return {
        "error": str(exc),
        "not_set_up": exc.target,
        "supports_login": supports_login,
        "next_step": next_step,
    }


def _error(exc: Exception) -> dict[str, Any]:
    """Structured tool error: message and exception type, plus what the agent can do next.

    diagnostics: a bundle was saved (client sets exc.diagnostics), so the user can report it.
    conversation_id: the prompt already reached the site (ResponseError after sending), so the answer
    may still arrive; recover reads it later instead of re-asking (which would spend another message)."""
    if isinstance(exc, ProviderNotSetUp):
        return _setup_hint(exc)
    out: dict[str, Any] = {"error": str(exc), "type": type(exc).__name__}
    if getattr(exc, "diagnostics", None):
        out["diagnostics"] = exc.diagnostics  # type: ignore[attr-defined]
        out["diagnostics_hint"] = ("A diagnostics bundle (screenshot, DOM, network log, SUMMARY.md with the likely fix) "
                                   "was saved there; tell the user, `chatmux report --zip` packages it.")
    cid = getattr(exc, "conversation_id", None)
    if cid:
        out["conversation_id"] = cid
        out["next_step"] = "The prompt was sent; call recover with this conversation_id later to read the answer."
    return out


def _check_files(files: list[str] | None) -> list[str] | None:
    """This server's working directory is not the agent's, so relative paths would be wrong.

    Raises ValueError (callers turn it into an _error result). '~' counts as absolute: the path is
    passed on unchanged and files.prepare expands it."""
    if not files:
        return None
    rel = [f for f in files if not os.path.isabs(os.path.expanduser(f))]
    if rel:
        raise ValueError(f"files must be absolute paths (got {', '.join(rel[:3])}).")
    return list(files)


def _council_payload(r: CouncilResult, include_panel: bool) -> dict[str, Any]:
    """Synthesis, verdict and votes; each panelist's full text only with include_panel."""
    return {
        "text": r.text,
        "verdict": r.verdict,
        "votes": r.votes,
        "judge": r.judge,
        "panel": [
            {"label": a.label, "target": a.target, "verdict": a.verdict, "error": a.error,
             "chars": len(a.text), **({"text": a.text} if include_panel else {})}
            for a in r.answers
        ],
        "warnings": r.warnings,
    }


def _job_payload(job: dict[str, Any], include_partial: bool = True) -> dict[str, Any]:
    """A job (jobs.load_job dict) for the agent: result when done, error when failed, otherwise the last
    2000 chars of the partial answer, and a next_step while it is not finished."""
    prog = job.get("progress") or {}
    out: dict[str, Any] = {
        "job_id": job["id"],
        "kind": job.get("kind"),
        "status": job.get("status"),
        "note": prog.get("note"),
        "conversation_id": prog.get("conversation_id"),
    }
    res = job.get("result")
    if res is not None:
        if job.get("kind") == "ask":
            out["result"] = {k: v for k, v in res.items() if k not in ("reasoning", "meta")}
        else:
            out["result"] = _council_payload(CouncilResult.from_dict(res), include_panel=False)
    elif job.get("error"):
        out["error"] = job["error"]
    elif include_partial and prog.get("partial"):
        out["partial_text"] = prog["partial"][-2000:]
        out["chars_so_far"] = prog.get("chars")
    if job.get("status") not in jobsmod.TERMINAL:
        out["next_step"] = "Still working: call get_job again with wait_seconds (e.g. 300)."
    return out


server = _Server(name="chatmux", instructions=INSTRUCTIONS)

# ------------------------------------------------------------------ tools
# Each tool's signature becomes its input schema and its docstring its description.


@server.tool()
async def list_providers() -> dict[str, Any]:
    """List providers and status: chatgpt, gemini, perplexity are verified; claude, deepseek,
    qwen, grok, mistral, kimi, zai, copilot, duckai are experimental. Includes set-up accounts,
    health and supported modes. Targets look like 'chatgpt' or 'chatgpt:work'."""
    llm = await _client()
    verified = {"chatgpt", "gemini", "perplexity"}
    providers = []
    for info in llm.providers():
        row = dict(info)
        if "status" not in row:
            row["status"] = "verified" if row.get("name") in verified else "experimental"
        providers.append(row)
    return {"providers": providers, "accounts": llm.accounts()}


@server.tool()
async def ask(
    target: str,
    prompt: str,
    conversation_id: str | None = None,
    files: list[str] | None = None,
    fallback: list[str] | None = None,
    model: str | None = None,
    thinking: str | None = None,
    mode: str | None = None,
    tools: list[str] | None = None,
    temporary: bool = False,
    include_reasoning: bool = False,
) -> dict[str, Any]:
    """Send a prompt to a web LLM chat and return its full answer.

    target: 'provider' (a usable account is picked) or 'provider:account', e.g. 'gemini', 'chatgpt:work'.
    conversation_id: continue an earlier conversation (from a previous result), or "last". With a target on
      another provider/account than the conversation's, it is handed off: a new chat there gets the
      conversation so far plus this prompt (or, switching back, the old chat gets what it missed); the
      result's warnings and "handoff" say so, and its conversation_id is the one to use next.
    files: ABSOLUTE paths, folders or globs to attach. Text files go inline when they fit; images,
      PDFs and big text sets are uploaded (uploads may need a login on some sites).
    fallback: other targets to try, in order, if every account of target fails before answering
      (usage limit, logged out, blocked). For a follow-up, a fallback takes the conversation over by handoff.
    model: a model name as shown in the site's picker, or part of one (see list_options).
    thinking: off | low | medium | high | max.
    mode: chat | search | research | image | video | canvas. For research/video use start_job.
    tools: more tools to switch on, by their label in the site's UI (list_options shows them), e.g.
      ['Study and learn']. Works for tools the site added recently. result.meta.options says what matched.
    temporary: don't save to the site's history where supported.
    include_reasoning: also return the model's thinking text (reasoning), where the site shows it.
    Returns text, conversation_id, url, media (local file paths for images/videos), sources, warnings."""
    # ChatMux.ask; CLI `chatmux ask`, HTTP POST /v1/chat/completions
    llm = await _client()
    try:
        r = await llm.ask(
            target, prompt, conversation_id=conversation_id, files=_check_files(files), fallback=fallback,
            model=model, thinking=thinking, mode=mode, tools=tools, temporary=temporary,
        )
    except (ChatMuxError, ValueError) as exc:
        return _error(exc)
    return _result(r, include_reasoning)


@server.tool()
async def fanout(
    targets: list[str],
    prompt: str,
    files: list[str] | None = None,
    model: str | None = None,
    thinking: str | None = None,
    mode: str | None = None,
    tools: list[str] | None = None,
    temporary: bool = False,
) -> dict[str, Any]:
    """Send the same prompt to several targets in parallel (e.g. ['chatgpt', 'gemini', 'claude']).
    files: ABSOLUTE paths to attach to every prompt. Returns one result (or error) per target, in order.
    For a single synthesised answer use council instead."""
    # ChatMux.fanout returns each target's exception in place of its result, so one failure doesn't
    # hide the other answers. No fallback/conversation_id: same as POST /v1/fanout.
    llm = await _client()
    try:
        files = _check_files(files)
    except ValueError as exc:
        return _error(exc)
    results = await llm.fanout(targets, prompt, files=files, model=model, thinking=thinking, mode=mode, tools=tools,
                               temporary=temporary)
    out = []
    for t, r in zip(targets, results):
        out.append(_result(r, False) if isinstance(r, ChatResult) else {"target": t, **_error(r)})
    return {"results": out}


@server.tool()
async def batch(
    prompts: list[str],
    targets: list[str],
    mode: str | None = None,
    thinking: str | None = None,
) -> dict[str, Any]:
    """Answer many independent prompts, spread across every usable account of the given targets
    (one prompt at a time per account; an account that runs out of messages hands its prompt to
    the others). Results are in the same order as prompts."""
    llm = await _client()
    try:
        results = await llm.batch(prompts, targets, mode=mode, thinking=thinking)
    except ChatMuxError as exc:  # only before sending (bad target, not set up, no usable account); then per prompt
        return _error(exc)
    return {"results": [
        _result(r, False) if isinstance(r, ChatResult) else {"index": i, **_error(r)}
        for i, r in enumerate(results)
    ]}


# ------------------------------------------------------------------ background jobs
# jobs.py runs each job in a detached worker process and stores it as ~/.chatmux/jobs/<id>.json,
# so a job survives this server and is visible to `chatmux jobs` and GET /v1/jobs too.

@server.tool()
async def start_job(
    target: str,
    prompt: str,
    conversation_id: str | None = None,
    files: list[str] | None = None,
    fallback: list[str] | None = None,
    model: str | None = None,
    thinking: str | None = None,
    mode: str | None = None,
    tools: list[str] | None = None,
) -> dict[str, Any]:
    """Start an ask in the background and return a job_id immediately. Use it for slow work: deep
    research (mode='research'), video, long reviews. The job keeps running even if this server
    restarts. Collect the answer with get_job(job_id, wait_seconds=...). Same arguments as ask, except
    temporary and include_reasoning."""
    try:
        # None values dropped: the worker passes these options to ChatMux.stream, whose defaults then apply
        opts = {k: v for k, v in dict(
            conversation_id=conversation_id, files=_check_files(files), fallback=fallback,
            model=model, thinking=thinking, mode=mode, tools=tools or None,
        ).items() if v is not None}
        job = await asyncio.to_thread(
            jobsmod.start_job, "ask", target=target, prompt=prompt, options=opts
        )
    except (ChatMuxError, ValueError, OSError) as exc:  # OSError: writing the job file or spawning the worker
        return _error(exc)
    return {"job_id": job["id"], "status": job["status"],
            "next_step": "Call get_job with this job_id and wait_seconds (e.g. 300) to collect the answer."}


@server.tool()
async def get_job(job_id: str, wait_seconds: int = 0) -> dict[str, Any]:
    """Status of a background job, waiting up to wait_seconds (max 600) for it to finish.
    Returns status (queued | running | done | error | cancelled | interrupted), a progress note,
    the partial text so far while running, and the result when done."""
    try:
        # capped at 600 s to fit tool-call timeouts; the payload's next_step tells the agent to call again
        job = await jobsmod.wait_job(job_id, timeout=max(0, min(int(wait_seconds), 600)))
    except ChatMuxError as exc:  # JobNotFound
        return _error(exc)
    return _job_payload(job)


@server.tool()
async def list_jobs(status: str | None = None, limit: int = 20) -> dict[str, Any]:
    """Recent background jobs (newest first), optionally only one status."""
    jobs = await asyncio.to_thread(jobsmod.list_jobs, limit=limit, status=status)
    return {"jobs": jobs}


@server.tool()
async def conversation_history(conversation_id: str | None = None, limit: int = 20) -> dict[str, Any]:
    """Without conversation_id: recorded conversations, newest first (id to continue, where it lives,
    message count, provider switches, first prompt). With one: its transcript, every message with the
    target that answered it, and where it moved between providers. Read locally; nothing is sent."""
    if not conversation_id:
        conversations = await asyncio.to_thread(
            historymod.list_threads, limit=max(1, min(int(limit), 200))
        )
        return {"conversations": conversations}
    thread = await asyncio.to_thread(historymod.thread_of, conversation_id)
    if thread is None:
        return {"error": f"No transcript of conversation {conversation_id} (temporary, or history setting off)."}
    thread.pop("pending", None)
    return thread


@server.tool()
async def cancel_job(job_id: str) -> dict[str, Any]:
    """Stop a background job."""
    try:
        # cancel_job blocks (sleeps while the worker gets a grace period to stop): keep it off the event loop
        job = await asyncio.to_thread(jobsmod.cancel_job, job_id)
    except ChatMuxError as exc:
        return _error(exc)
    return {"job_id": job_id, "status": job.get("status")}


@server.tool()
async def recover(target_or_job_id: str, conversation_id: str | None = None, wait_seconds: int = 600) -> dict[str, Any]:
    """Read the latest answer of a conversation straight from the site, without sending anything.
    Use it after an ask or job timed out or was interrupted: the site usually finished the answer.
    Pass a job_id, or a target plus the conversation_id from the error."""
    # ChatMux.recover; CLI `chatmux recover`, HTTP POST /v1/recover
    llm = await _client()
    try:
        if conversation_id:
            target, cid = target_or_job_id, conversation_id
        else:
            # the job records which account ran it and the conversation id (JobNotFound if it has none)
            job = await asyncio.to_thread(jobsmod.load_job, target_or_job_id)
            target, cid = await asyncio.to_thread(jobsmod.recover_target, job)
        r = await llm.recover(target, cid, wait=max(0, min(int(wait_seconds), 1800)))
    except ChatMuxError as exc:
        return _error(exc)
    return _result(r, False)


# ------------------------------------------------------------------ council and tasks

async def _council_or_job(
    kind: str, spec: dict[str, Any], background: bool, include_panel: bool
) -> dict[str, Any]:
    """Shared by council and the task tools. spec is a jobs.start_job spec for kind "council" or "task";
    background starts that job, otherwise tasks.council / tasks.run_task runs here and the call waits."""
    try:
        # None options dropped so the ask defaults apply
        spec["options"] = {k: v for k, v in (spec.get("options") or {}).items() if v is not None}
        if spec["options"].get("files"):
            spec["options"]["files"] = _check_files(spec["options"]["files"])
        if background:
            job = await asyncio.to_thread(jobsmod.start_job, kind, **spec)
            return {"job_id": job["id"], "status": job["status"],
                    "next_step": "Call get_job with this job_id and wait_seconds to collect the result."}
        llm = await _client()
        opts = spec.pop("options")
        if kind == "council":
            r = await run_council(llm, spec["prompt"], spec["targets"], judge=spec.get("judge"),
                                  rounds=spec.get("rounds") or 0, **opts)
        else:
            r = await run_task(llm, spec["task"], spec.get("text") or "", spec["targets"], judge=spec.get("judge"),
                               rounds=spec.get("rounds") or 0, options=spec.get("task_options"), **opts)
    except (ChatMuxError, ValueError) as exc:
        return _error(exc)
    return _council_payload(r, include_panel)


@server.tool()
async def council(
    prompt: str,
    targets: list[str],
    judge: str | None = None,
    rounds: int = 0,
    files: list[str] | None = None,
    thinking: str | None = None,
    include_panel: bool = False,
    background: bool = False,
    temporary: bool = False,
) -> dict[str, Any]:
    """Ask several models the same question independently, optionally run debate rounds (each sees
    the others' anonymised answers and revises), then have a judge write one synthesis that keeps
    what they got right and settles disagreements.
    targets: 2+ targets, e.g. ['chatgpt', 'gemini', 'perplexity']. judge: default the first target.
    rounds: 0-2 debate rounds (each costs one more message per panelist).
    include_panel: also return every panelist's full answer. background: return a job_id instead.
    temporary: don't save the chats to the sites' history where supported."""
    return await _council_or_job(
        "council",
        {"prompt": prompt, "targets": targets, "judge": judge, "rounds": rounds,
         "options": {"files": files, "thinking": thinking, "temporary": temporary}},
        background, include_panel,
    )


async def _task(task: str, text: str, targets: list[str], judge: str | None, rounds: int,
                files: list[str] | None, options: list[str] | None, include_panel: bool, background: bool,
                temporary: bool) -> dict[str, Any]:
    """A tasks.TASKS template (review/decide/plan/diagnose). options = decide's choices (task_options)."""
    return await _council_or_job(
        "task",
        {"task": task, "text": text, "targets": targets, "judge": judge, "rounds": rounds,
         "task_options": options, "options": {"files": files, "temporary": temporary}},
        background, include_panel,
    )


@server.tool()
async def review(
    targets: list[str],
    files: list[str] | None = None,
    focus: str = "",
    judge: str | None = None,
    rounds: int = 0,
    include_panel: bool = False,
    background: bool = False,
    temporary: bool = False,
) -> dict[str, Any]:
    """Review code, a design or a document. files: ABSOLUTE paths/folders/globs of the material (or
    put the material itself in focus). With one target it is a single review; with several, a
    council merges the findings. Returns the review text and verdict: APPROVE | REQUEST_CHANGES |
    NEEDS_DISCUSSION, plus each panelist's vote."""
    return await _task("review", focus, targets, judge, rounds, files, None, include_panel, background,
                       temporary)


@server.tool()
async def decide(
    question: str,
    choices: list[str],
    targets: list[str],
    files: list[str] | None = None,
    judge: str | None = None,
    rounds: int = 0,
    include_panel: bool = False,
    background: bool = False,
    temporary: bool = False,
) -> dict[str, Any]:
    """Pick between choices (with goals/constraints in the question). Returns the reasoning and
    verdict = the chosen option, plus each panelist's vote when several targets are given."""
    return await _task("decide", question, targets, judge, rounds, files, choices, include_panel, background,
                       temporary)


@server.tool()
async def plan(
    goal: str,
    targets: list[str],
    files: list[str] | None = None,
    judge: str | None = None,
    rounds: int = 0,
    include_panel: bool = False,
    background: bool = False,
    temporary: bool = False,
) -> dict[str, Any]:
    """Write a concrete, ordered plan for a goal (steps with verification, risks, open questions).
    Several targets: the judge merges their plans into one."""
    return await _task("plan", goal, targets, judge, rounds, files, None, include_panel, background,
                       temporary)


@server.tool()
async def diagnose(
    problem: str,
    targets: list[str],
    files: list[str] | None = None,
    judge: str | None = None,
    rounds: int = 0,
    include_panel: bool = False,
    background: bool = False,
    temporary: bool = False,
) -> dict[str, Any]:
    """Find the root cause of a bug or failure. Describe symptoms and errors in problem; attach logs
    and code as ABSOLUTE paths in files. Returns ranked causes with checks, and verdict = the most
    likely root cause."""
    return await _task("diagnose", problem, targets, judge, rounds, files, None, include_panel, background,
                       temporary)


# ------------------------------------------------------------------ setup
# login and use_anonymous act on the user's accounts: _setup_hint tells the agent to ask the user first.

@server.tool()
async def login(target: str, timeout_seconds: int = 300) -> dict[str, Any]:
    """Open a visible browser window on the provider's login page so the HUMAN user can log in to
    this account (e.g. 'claude' or 'chatgpt:work'). Tell the user to complete the login in that
    window; this returns once login is detected, or after timeout_seconds."""
    llm = await _client()
    try:
        # no "press Enter" future as in the CLI: returns on detected login, a closed window, or the timeout
        ok = await llm.login(target, timeout=timeout_seconds)
    except ChatMuxError as exc:  # unknown provider, bad account name, the browser failed to start
        return _error(exc)
    return {"target": target, "logged_in": ok,
            "message": "Logged in." if ok else "Login not detected; the user can retry or close the window."}


@server.tool()
async def use_anonymous(target: str) -> dict[str, Any]:
    """Use a provider account without logging in (only where the site allows it), e.g. 'chatgpt:anon'."""
    llm = await _client()
    try:
        label = llm.use_anonymous(target)
    except ChatMuxError as exc:
        return _error(exc)
    return {"target": label, "mode": "anonymous"}


@server.tool()
async def list_options(target: str, cached: bool = False) -> dict[str, Any]:
    """List the models, tools and composer toggles the provider's web UI offers right now for this account
    (opens the site). Entries marked '(unavailable)' need a login or a paid plan. Also returns which entry
    each thinking level and mode would pick (thinking_map, mode_map), what was added or removed since the
    last scan (changes) and the user's overrides. cached=true: the last scan, without opening the site."""
    llm = await _client()
    try:
        return await llm.list_options(target, cached=cached)
    except ChatMuxError as exc:
        return _error(exc)


@server.tool()
async def set_option_override(provider: str, key: str, labels: list[str] | None = None) -> dict[str, Any]:
    """Teach chatmux a renamed or new menu label without a code change (saved in ~/.chatmux/options.json,
    tried before the built-in labels). key: 'mode:research', 'thinking:max', 'model:<alias>', 'tool:<alias>'
    or 'opener:models' / 'opener:tools' (CSS selectors of the menu buttons). labels: the site's labels, in
    order of preference; empty or omitted removes the override. Use list_options to see the live labels."""
    try:
        name = ChatMux.resolve(provider)[0].name
        return {"provider": name, "overrides": catalog.set_override(name, key, labels or None)}
    except (ChatMuxError, ValueError) as exc:
        return _error(exc)


@server.tool()
async def check_login(target: str) -> dict[str, Any]:
    """Check whether an account's web session is still logged in (true/false/null = unknown)."""
    llm = await _client()
    try:
        return {"target": target, "logged_in": await llm.check_login(target)}
    except ChatMuxError as exc:
        return _error(exc)


def run() -> None:
    """`chatmux mcp`: serve over stdin/stdout until the client disconnects (the SDK runs its own event loop)."""
    logging.basicConfig(stream=sys.stderr, level=logging.WARNING)  # explicit stderr: stdout is the protocol
    server.run("stdio")


if __name__ == "__main__":
    run()
