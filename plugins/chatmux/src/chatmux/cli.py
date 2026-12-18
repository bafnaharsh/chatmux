"""chatmux command line.

Targets are "provider" or "provider:account" (e.g. chatgpt, chatgpt:work, chatgpt:anon).

  chatmux providers                         providers, what they're good for, your accounts
  chatmux login chatgpt                     open a window, log in (default account)
  chatmux login chatgpt:work                a second, isolated ChatGPT account
  chatmux login chatgpt:anon --anonymous    use without an account (where the site allows it)
  chatmux ask chatgpt "question"            stream an answer to stdout
  chatmux ask gemini "a red fox" --mode image
  chatmux ask chatgpt,gemini,claude "q"     same prompt to several providers in parallel
  chatmux ask chatgpt "review" -a src/ -a diagram.png   attach files (text inline, images uploaded)
  chatmux ask chatgpt "q" --fallback gemini,perplexity  try other sites if ChatGPT is out of messages
  chatmux ask gemini "deep dive on X" --mode research --background   run as a background job
  chatmux ask claude --conversation <id> "go on"   continue a ChatGPT/any conversation on Claude (handoff)
  chatmux ask claude --conversation last "go on"   ...the newest conversation, wherever it is
  chatmux history [<id>]                    conversations recorded locally / one transcript
  chatmux jobs / job <id> / wait <id> / cancel <id> / recover <id>
  chatmux council "question" -t chatgpt,gemini,perplexity --judge chatgpt [--rounds 1]
  chatmux review -a src/ -t chatgpt,gemini   (also: decide, plan, diagnose)
  chatmux batch chatgpt,gemini -f prompts.txt   spread many prompts over all accounts (JSONL out)
  chatmux options gemini                    models / tools the site offers right now (and what changed)
  chatmux options chatgpt --set mode:research="Deep research|Run deep research"   relabel without a code change
  chatmux ask chatgpt "q" --tool "Study and learn"   switch on any tool by its label in the site's UI
  chatmux doctor [--network] [--live]       check this machine; failures save diagnostics bundles
  chatmux report [--zip]                    list diagnostics bundles / package them for a fix
  chatmux verify claude [--record] [--slow] live check matrix for one provider (docs/HANDOFF.md)
  chatmux locate <bundle> "answer words"    which request carried the answer -> suggested stream_pattern
  chatmux serve                             OpenAI-compatible API on http://127.0.0.1:8765/v1
  chatmux mcp                               MCP server (stdio) for agents

Output: answers and machine-readable output (JSON, JSONL, job ids) go to stdout; status, progress,
warnings, footers and errors go to stderr (_err), so `chatmux ask ... > answer.md` and pipes stay clean.

Exit codes: 0 ok; 1 failure (ChatMuxError or an unexpected error, every fanout target or batch prompt
failed, login not detected, doctor found failures, a waited-for job ended error/cancelled/interrupted);
2 usage or setup problem (target not set up, unknown setting, no question or targets, unknown bundle,
nothing to recover, a batch -o that is a folder or in a missing folder; argparse errors too);
3 `wait` timed out with the job still queued/running; 130 Ctrl+C.

The CLI, the MCP server (mcp_server.py) and the HTTP API (server.py) expose the same features on top of
client.ChatMux, jobs.py and tasks.py; a new option usually belongs on all three surfaces.

Layout: output and interactive-login helpers; ask/batch/account commands (client.ChatMux); background
jobs (jobs.py); council and task templates (tasks.py); config; doctor/report (diagnostics, see
docs/FIXING.md); build_parser() (one subparser per command, setting func and is_async); main()
(dispatch, UTF-8 output, error-to-exit-code mapping).
"""

from __future__ import annotations

import argparse
import asyncio
import datetime as _dt
import json
import sys
import threading
import time
from pathlib import Path
from typing import Any

from . import catalog, config, diagnostics, history as historymod, jobs as jobsmod
from .browser import cdp_version
from .client import ChatMux
from .errors import JobNotFound, ProviderNotSetUp, ChatMuxError
from .providers import PROVIDERS, get_provider
from .tasks import TASKS, CouncilResult, council, run_task
from .types import MODES, ChatResult


def _err(msg: str) -> None:
    """Status/progress/error line. Always stderr: stdout carries only answers and JSON."""
    print(msg, file=sys.stderr, flush=True)


def _diag_note(exc: BaseException) -> None:
    """Point at the diagnostics bundle saved for this failure, if any (the client sets exc.diagnostics)."""
    path = getattr(exc, "diagnostics", None)
    if path:
        _err(f"[diagnostics saved: {path}  (`chatmux report --zip` packages them for a fix)]")


def _enter_future(loop: asyncio.AbstractEventLoop, prompt: str) -> asyncio.Future:
    """Future that resolves when the user presses Enter (daemon thread: never blocks exit).

    A blocking stdin read cannot be cancelled, so it runs in a thread the process may abandon. The
    future also resolves on EOF or a read error, so a closed stdin counts as "done"."""
    fut: asyncio.Future = loop.create_future()

    def worker() -> None:
        try:
            _err(prompt)
            sys.stdin.readline()
        except Exception:
            pass
        try:
            # the caller may have finished (future done) or the loop closed before Enter was pressed
            loop.call_soon_threadsafe(lambda: fut.done() or fut.set_result(True))
        except RuntimeError:
            pass

    threading.Thread(target=worker, daemon=True).start()
    return fut


def _target_label(target: str) -> str:
    """'chatgpt' -> 'chatgpt:default'. Validates the provider and account name (raises ChatMuxError)."""
    prov, account = ChatMux.resolve(target)
    return f"{prov.name}:{account or config.DEFAULT_ACCOUNT}"


async def _do_login(llm: ChatMux, target: str, timeout: float) -> bool:
    """Visible login window; returns once login is detected, the user presses Enter or closes it, or on timeout."""
    label = _target_label(target)
    prov = get_provider(label.split(":")[0])
    done = _enter_future(asyncio.get_running_loop(), "Press Enter here once you are logged in (or just close the window).")
    ok = await llm.login(label, timeout=timeout, user_done=done, notify=_err)
    _err(f"Logged in to {prov.title} as '{label}'." if ok else f"Login to {prov.title} ({label}) was not detected.")
    return ok


async def _interactive_setup(llm: ChatMux, exc: ProviderNotSetUp) -> bool:
    """Offer to log in / go anonymous for a target that was never set up. True = set up, retry the ask.

    Only on a terminal: from scripts or pipes it just prints the error (which names the login command)."""
    prov = get_provider(exc.provider)
    if not sys.stdin.isatty():
        _err(str(exc))
        return False
    prov_supports_login = getattr(prov, "supports_login", prov.name != "duckai")
    options = "[l]og in now" if prov_supports_login else ""
    if prov.supports_anonymous:
        options += (" / " if options else "") + "[a]nonymous (no account)"
    options += (" / " if options else "") + "[c]ancel"
    _err(f"'{exc.target}' is not set up yet. {options} ?")
    choice = (await asyncio.to_thread(sys.stdin.readline)).strip().lower()[:1]
    if choice == "l" and prov_supports_login:
        return await _do_login(llm, exc.target, 600)
    if choice == "a" and prov.supports_anonymous:
        label = llm.use_anonymous(exc.target)
        _err(f"Using {prov.title} anonymously as '{label}'.")
        return True
    return False


def _split(value: str | None) -> list[str]:
    return [t.strip() for t in (value or "").split(",") if t.strip()]


def _write_lines(path: Path, lines: list[str]) -> None:
    with path.open("w", encoding="utf-8") as out:
        out.writelines(lines)


def _ask_kwargs(args: argparse.Namespace) -> dict[str, Any]:
    """Ask options (ChatMux.stream keyword arguments) from the flags added by _add_ask_options.

    getattr() because the council/task and batch parsers have no conversation flags (council/task no
    --fallback either). None values are dropped so the client's defaults apply; the dict is also stored
    as a background job's options."""
    kw: dict[str, Any] = dict(
        conversation_id=getattr(args, "conversation", None),
        new_conversation=not getattr(args, "cont", False),
        model=args.model,
        thinking=args.thinking,
        mode=args.mode,
        temporary=args.temporary,
        save_media=not args.no_save_media,
        files=args.attach or None,
        attach_mode=args.attach_mode,
        fallback=_split(getattr(args, "fallback", None)) or None,
        tools=getattr(args, "tool", None) or None,
    )
    return {k: v for k, v in kw.items() if v is not None}


def _fmt_time(ts: float | None) -> str:
    return _dt.datetime.fromtimestamp(ts).strftime("%m-%d %H:%M") if ts else "-"


def _print_footer(result: ChatResult) -> None:
    """Media paths, sources, warnings and the conversation id, to stderr (after the answer on stdout)."""
    for m in result.media:
        _err(f"[{m.kind}] {m.path or m.url}")
    if result.sources:
        _err("sources:")
        for s in result.sources[:20]:
            _err(f"  - {s.get('title') or ''} {s['url']}".rstrip())
    for w in result.warnings:
        _err(f"[warning] {w}")
    if result.conversation_id:
        _err(f"[{result.target} conversation: {result.conversation_id}]")


async def _ask_one(llm: ChatMux, target: str, prompt: str, args: argparse.Namespace) -> int:
    """Stream one answer to stdout (or print the final result as JSON with --json).

    A target that is not set up gets one interactive setup and one retry (exit 2 if it stays
    unset). Other ChatMuxErrors propagate to main() (exit 1)."""
    for attempt in range(2):
        try:
            result = None
            in_reasoning = False
            async for ev in llm.stream(target, prompt, **_ask_kwargs(args)):
                if args.json:
                    # --json prints only the final result, so stdout holds one JSON document
                    if ev.type == "done":
                        result = ev.result
                    continue
                if ev.type == "reasoning" and args.reasoning:
                    if not in_reasoning:
                        sys.stderr.write("\x1b[2m[thinking] ")  # dim until the answer text starts
                        in_reasoning = True
                    sys.stderr.write(ev.delta)
                    sys.stderr.flush()
                elif ev.type == "status":
                    _err(ev.delta.strip() and f"[{ev.delta.strip()}]" or "")
                elif ev.type == "text":
                    if in_reasoning:
                        sys.stderr.write("\x1b[0m\n")
                        in_reasoning = False
                    sys.stdout.write(ev.delta)
                    sys.stdout.flush()
                elif ev.type == "done":
                    result = ev.result
            if in_reasoning:
                sys.stderr.write("\x1b[0m\n")
            assert result is not None
            if args.json:
                print(json.dumps(result.to_dict(), ensure_ascii=False, indent=2))
            else:
                sys.stdout.write("\n")
                sys.stdout.flush()
                _print_footer(result)
            return 0
        except ProviderNotSetUp as exc:
            if attempt == 0 and await _interactive_setup(llm, exc):
                continue
            return 2
    return 1


async def cmd_ask(args: argparse.Namespace) -> int:
    """`chatmux ask`: one target streams (ChatMux.stream); several are a fanout (ChatMux.fanout);
    --background starts one jobs.start_job("ask") per target instead (the job runs in its own process)."""
    prompt = " ".join(args.prompt) if args.prompt else "-"
    if prompt == "-":
        prompt = sys.stdin.read()
    targets = _split(args.target)
    if args.background:
        # job ids alone on stdout so scripts can capture them; the hint goes to stderr
        for t in targets:
            job = jobsmod.start_job("ask", target=t, prompt=prompt, options=_ask_kwargs(args))
            print(job["id"])
            _err(f"[{t}] started job {job['id']}: `chatmux wait {job['id']}` for the answer, `chatmux job {job['id']}` for progress.")
        return 0
    async with ChatMux() as llm:
        llm.settings["prewarm"] = False  # one-shot process: a spare tab would only cost time
        if len(targets) == 1:
            return await _ask_one(llm, targets[0], prompt, args)
        # fanout returns exceptions in place of results; no interactive setup here, errors are per target
        results = await llm.fanout(targets, prompt, **_ask_kwargs(args))
        if args.json:
            out = [r.to_dict() if isinstance(r, ChatResult) else {"target": t, "error": str(r)} for t, r in zip(targets, results)]
            print(json.dumps(out, ensure_ascii=False, indent=2))
        else:
            for t, r in zip(targets, results):
                print(f"\n===== {r.target if isinstance(r, ChatResult) else t} =====")
                if isinstance(r, ChatResult):
                    print(r.text)
                    _print_footer(r)
                else:
                    print(f"error: {r}")
                    _diag_note(r)
        return 0 if any(isinstance(r, ChatResult) for r in results) else 1


async def cmd_batch(args: argparse.Namespace) -> int:
    """`chatmux batch` (ChatMux.batch): one JSONL record per prompt, in input order, with its index.
    Exit 0 if at least one prompt was answered; 2 if -o is a folder or in a missing folder (checked first)."""
    raw = (
        await asyncio.to_thread(Path(args.file).read_text, encoding="utf-8")
        if args.file != "-"
        else sys.stdin.read()
    )
    prompts: list[str] = []
    for line in raw.splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith("{"):
            # a JSONL record with a "prompt" key; anything else that starts with "{" is a literal prompt
            try:
                prompts.append(json.loads(line)["prompt"])
                continue
            except (json.JSONDecodeError, KeyError, TypeError):
                pass
        prompts.append(line)
    targets = [t.strip() for t in args.targets.split(",") if t.strip()]
    # -o is opened only once the results are in, so a failed run leaves an existing file untouched.
    # A path that cannot be a file is refused now, before the batch spends any messages.
    out_path = Path(args.output) if args.output else None
    if out_path is not None and (out_path.is_dir() or not out_path.parent.is_dir()):
        _err(f"Cannot write {out_path}: give a file path in an existing folder.")
        return 2
    async with ChatMux() as llm:
        _err(f"{len(prompts)} prompts over {', '.join(targets)} ...")
        results = await llm.batch(prompts, targets, **_ask_kwargs(args))
    ok = 0
    lines = []
    for i, (p, r) in enumerate(zip(prompts, results)):
        if isinstance(r, ChatResult):
            ok += 1
            rec = {"index": i, "prompt": p, **r.to_dict()}
        else:
            rec = {"index": i, "prompt": p, "error": str(r)}
            if getattr(r, "diagnostics", None):
                rec["diagnostics"] = r.diagnostics  # type: ignore[union-attr]
        lines.append(json.dumps(rec, ensure_ascii=False) + "\n")
    if out_path is not None:
        await asyncio.to_thread(_write_lines, out_path, lines)
    else:
        sys.stdout.writelines(lines)
    _err(f"{ok}/{len(prompts)} answered.")
    return 0 if ok else 1


async def cmd_login(args: argparse.Namespace) -> int:
    """Log in through a visible window (exit 1 if not detected), or with --anonymous just record the
    account as anonymous (no window; AnonymousNotSupported where the site requires a login)."""
    async with ChatMux() as llm:
        if args.anonymous:
            label = llm.use_anonymous(args.target)
            _err(f"'{label}' will be used without an account.")
            return 0
        return 0 if await _do_login(llm, args.target, args.timeout) else 1


async def cmd_logout(args: argparse.Namespace) -> int:
    async with ChatMux() as llm:
        await llm.logout(args.target)
    _err(f"Removed '{_target_label(args.target)}' and cleared its session data.")
    return 0


async def cmd_open(args: argparse.Namespace) -> int:
    label = _target_label(args.target)
    async with ChatMux() as llm:
        done = _enter_future(asyncio.get_running_loop(), f"'{label}' is open. Press Enter here when done.")
        await llm.open(label, done)
    return 0


async def cmd_check(args: argparse.Namespace) -> int:
    """Table of login status per account (ChatMux.check_login: True/False/None). Informational: always exit 0."""
    async with ChatMux() as llm:
        if args.target:
            targets = [_target_label(args.target)]
        else:
            targets = [a["target"] for a in llm.accounts()]
        if not targets:
            _err("No accounts set up yet. Try `chatmux login <provider>`.")
        for t in targets:
            try:
                status = await llm.check_login(t)
                label = {True: "logged in", False: "not logged in", None: "unknown"}[status]
            except ChatMuxError as exc:
                label = f"error: {exc}"
            mode = (config.account_state(*t.split(":", 1)) or {}).get("mode", "-")
            print(f"{t:22} {mode:10} {label}")
    return 0


async def cmd_options(args: argparse.Namespace) -> int:
    """What a provider's UI offers (live scan, or --cached from ~/.chatmux/catalog without a browser), or
    with --set/--unset edit the user's label overrides in ~/.chatmux/options.json (no browser either)."""
    if args.set or args.unset:
        name = ChatMux.resolve(args.target)[0].name
        try:
            for key in args.unset or []:
                catalog.set_override(name, key, None)
            for item in args.set or []:
                key, sep, value = item.partition("=")
                labels = [v.strip() for v in value.split("|") if v.strip()]
                if not sep or not labels:
                    _err(f"--set wants key=label (several labels: key=\"label one|label two\"); got {item!r}.")
                    return 2
                catalog.set_override(name, key, labels)
        except ValueError as exc:
            _err(str(exc))
            return 2
        ov = catalog.overrides(name)
        if args.json:
            print(json.dumps({"provider": name, "overrides": ov}, ensure_ascii=False, indent=2))
        else:
            print("\n".join(f"{k} = {' | '.join(v)}" for k, v in ov.items()) or f"(no overrides for {name})")
            _err(f"Saved in {config.home() / 'options.json'}; asks use these labels first.")
        return 0
    async with ChatMux() as llm:
        found = await llm.list_options(args.target, cached=args.cached)
    if args.cached and not found.get("details"):
        _err(f"Nothing cached for {found['target']} yet: run `chatmux options {args.target}` once (opens the site).")
    if args.json:
        print(json.dumps(found, ensure_ascii=False, indent=2))
    else:
        print(catalog.format_options(found))
    return 0


async def cmd_capture(args: argparse.Namespace) -> int:
    """Developer tool: record a site's API traffic (JSONL) while the user chats, to update a provider adapter."""
    label = _target_label(args.target)
    out = Path(args.output or config.home() / f"capture-{label.replace(':', '-')}.jsonl")
    async with ChatMux() as llm:
        done = _enter_future(
            asyncio.get_running_loop(),
            f"Recording '{label}' API traffic to {out}. Chat in the window, then press Enter here.",
        )
        n = await llm.capture(label, out, done, notify=_err)
    _err(f"Saved {n} requests to {out} (contains your prompts/answers; keep it private).")
    return 0


async def cmd_start(args: argparse.Namespace) -> int:
    """Launch (or attach to) the shared background browser, then detach: close() leaves it running
    until the idle watchdog stops it. touch_browser_state() restarts its idle clock."""
    llm = ChatMux()
    await llm.browser.context()
    config.touch_browser_state()
    await llm.close()
    cmd_status(args)
    return 0


async def cmd_stop(_args: argparse.Namespace) -> int:
    """Close the background browser itself (ChatMux.close() would only detach from it)."""
    llm = ChatMux()
    await llm.shutdown_browser()
    await llm.close()
    _err("Browser stopped.")
    return 0


def cmd_providers(args: argparse.Namespace) -> int:
    allacc = config.all_accounts()
    if args.json:
        print(json.dumps(ChatMux().providers(), indent=2))
        return 0
    print(f"{'provider':11} {'anon':5} {'status':12} {'accounts':28} good for")
    for p in PROVIDERS.values():
        accts = ", ".join(
            f"{a}({'anon' if s['mode'] == 'anonymous' else s['mode']})"
            for a, s in allacc.get(p.name, {}).items()
        ) or "-"
        status = getattr(p, "status", "verified" if p.tested else "experimental")
        print(f"{p.name:11} {('yes' if p.supports_anonymous else 'no'):5} {status:12} "
              f"{accts:28} {p.good_for}")
    print("\nmodes: " + ", ".join(MODES) + "   thinking: off, low, medium, high, max")
    return 0


def cmd_accounts(args: argparse.Namespace) -> int:
    llm = ChatMux()
    if args.reset:
        llm.reset_health(args.reset)
        _err(f"Cleared cooldowns and login-expired marks for '{args.reset}'.")
    rows = llm.accounts()
    if args.json:
        print(json.dumps(rows, indent=2))
        return 0
    if not rows:
        _err("No accounts set up yet. Try `chatmux login <provider>` or `chatmux login <provider> --anonymous`.")
        return 0
    print(f"{'account':24} {'mode':10} {'today':>5}  {'last used':11}  status")
    for r in rows:
        if r["available"]:
            status = "ok"
        elif r["cooldown_until"]:
            status = f"cooling down until {_fmt_time(r['cooldown_until'])}: {r['unavailable_reason']}"
        else:
            status = f"{r['unavailable_reason']}: run `chatmux login {r['target']}`"
        print(f"{r['target']:24} {r['mode']:10} {r['uses_today']:>5}  {_fmt_time(r['last_used']):11}  {status[:110]}")
    if any(not r["available"] for r in rows):
        _err("\n`chatmux accounts --reset <target>` clears a cooldown early.")
    return 0


# ------------------------------------------------------------------ jobs
# Background jobs live in jobs.py: each runs in a detached worker process and is stored as
# ~/.chatmux/jobs/<id>.json, so these commands work from any process, after the starter exited.

def _print_job(job: dict[str, Any], full: bool = True) -> None:
    """Job status line (stderr), then its answer/council result (stdout), its error, or with
    full=True the partial answer streamed so far."""
    prog = job.get("progress") or {}
    _err(f"job {job['id']} ({job.get('kind')}, {job.get('target') or ','.join(job.get('targets') or [])}): "
         f"{job.get('status')}" + (f" - {prog['note']}" if prog.get("note") else ""))
    res = job.get("result")
    if res:
        if job.get("kind") == "ask":
            print(res.get("text", ""))
            # the stored result is ChatResult.to_dict(): rebuild it for the footer, minus "target" (a property)
            # and "media" (plain dicts in JSON, not Media objects), which is printed separately below
            _print_footer(ChatResult(**{k: v for k, v in res.items() if k in ChatResult.__dataclass_fields__ and k != "media"}))
            for m in res.get("media") or []:
                _err(f"[{m.get('kind')}] {m.get('path') or m.get('url')}")
        else:
            _print_council(CouncilResult.from_dict(res))
    elif job.get("error"):
        _err(f"error: {job['error'].get('message')}")
        if job["error"].get("diagnostics"):
            _err(f"[diagnostics saved: {job['error']['diagnostics']}  (`chatmux report --zip` packages them for a fix)]")
    elif full and prog.get("partial"):
        _err(f"--- partial answer so far ({prog.get('chars', 0)} chars) ---")
        print(prog["partial"])


def cmd_jobs(args: argparse.Namespace) -> int:
    rows = jobsmod.list_jobs(limit=args.limit, status=args.status)
    if args.json:
        print(json.dumps(rows, indent=2))
        return 0
    if not rows:
        _err("No jobs yet. Start one with `chatmux ask <target> \"...\" --background`.")
    for r in rows:
        extra = r["error"] or r["note"] or ""
        print(f"{r['id']:24} {r['status']:11} {r['kind']:7} {r['target'][:22]:22} {_fmt_time(r['created_at'])}  "
              f"{r['chars']:>6} chars  {r['prompt'][:40]!r} {extra[:60]}")
    return 0


def cmd_history(args: argparse.Namespace) -> int:
    """history.list_threads / thread_of: the local transcripts that handoff carries between providers.
    Exit 2 for an unknown conversation id."""
    if args.conversation:
        thread = historymod.thread_of(args.conversation)
        if thread is None:
            _err(f"No transcript of conversation {args.conversation} (temporary ask, history setting off, or "
                 "not asked through chatmux). `chatmux history` lists them.")
            return 2
        thread.pop("pending", None)
        if args.json:
            print(json.dumps(thread, ensure_ascii=False, indent=2))
        else:
            print(historymod.format_thread(thread, width=0 if args.full else 600))
        return 0
    rows = historymod.list_threads(limit=args.limit)
    if args.json:
        print(json.dumps(rows, ensure_ascii=False, indent=2))
        return 0
    if not rows:
        _err("No conversations recorded yet.")
    for r in rows:
        moves = f"{r['switches']} switch{'es' if r['switches'] != 1 else ''}" if r["switches"] else ""
        print(f"{r['conversation_id'][:40]:40} {(r['target'] or '?')[:22]:22} {_fmt_time(r['updated_at'])} "
              f"{r['messages']:>3} msgs {moves:11} {r['first'][:60]!r}")
    if rows:
        _err("\n`chatmux history <id>` shows one; `chatmux ask <other-target> --conversation <id> \"...\"` hands it over.")
    return 0


def cmd_job(args: argparse.Namespace) -> int:
    job = jobsmod.load_job(args.id)
    if args.json:
        print(json.dumps(job, ensure_ascii=False, indent=2))
    else:
        _print_job(job)
    return 0


async def cmd_wait(args: argparse.Namespace) -> int:
    """jobs.wait_job. Exit 0 done, 1 error/cancelled/interrupted, 3 still queued/running after --timeout
    (scripts can loop on 3). An interrupted job may still be readable with `chatmux recover <id>`."""
    job = await jobsmod.wait_job(args.id, timeout=args.timeout)
    if args.json:
        print(json.dumps(job, ensure_ascii=False, indent=2))
    else:
        _print_job(job, full=False)
        if job.get("status") not in jobsmod.TERMINAL:
            _err(f"still {job.get('status')} after {args.timeout:.0f}s; run `chatmux wait {args.id}` again.")
    return {"done": 0, "error": 1, "cancelled": 1, "interrupted": 1}.get(job.get("status", ""), 3)


def cmd_cancel(args: argparse.Namespace) -> int:
    """jobs.cancel_job: asks the worker to stop, kills it after a grace period. Blocks for up to that grace."""
    job = jobsmod.cancel_job(args.id)
    _err(f"job {args.id}: {job.get('status')}")
    return 0


async def cmd_recover(args: argparse.Namespace) -> int:
    """ChatMux.recover: read a conversation's latest answer from the site without sending a prompt.

    `recover <job-id>` (jobs.recover_target finds the account and conversation id) or
    `recover <target> <conversation-id>`. Exit 2 when the job is unknown or never got a conversation id."""
    if args.conversation:
        target, cid = args.what, args.conversation
    else:
        try:
            target, cid = jobsmod.recover_target(jobsmod.load_job(args.what))
        except JobNotFound as exc:
            _err(f"{exc}\nUsage: chatmux recover <job-id>  or  chatmux recover <target> <conversation-id>")
            return 2
    async with ChatMux() as llm:
        llm.settings["prewarm"] = False  # one-shot process, as in cmd_ask
        r = await llm.recover(target, cid, wait=args.wait)
    if args.json:
        print(json.dumps(r.to_dict(), ensure_ascii=False, indent=2))
    else:
        print(r.text)
        _print_footer(r)
    return 0


# ------------------------------------------------------------------ council / tasks
# council and the review/decide/plan/diagnose subcommands (generated from tasks.TASKS) share
# _run_council_cmd: tasks.council for a council, tasks.run_task for a task template.

def _default_targets() -> list[str]:
    """One target per set-up provider (up to 3), in catalog order.
    Provider names, not provider:account, so the client picks a usable account of each."""
    allacc = config.all_accounts()
    return [p for p in PROVIDERS if allacc.get(p)][:3]


def _print_council(r: CouncilResult) -> None:
    """Panel summary, judge, warnings and verdict to stderr; the synthesis (or single answer) to stdout."""
    for a in r.answers:
        state = f"error: {a.error}" if a.error else f"{len(a.text)} chars" + (f", {a.verdict}" if a.verdict else "")
        _err(f"Panelist {a.label} = {a.target}: {state}")
    if r.judge:
        _err(f"judge: {r.judge}")
    print(r.text)
    for w in r.warnings:
        _err(f"[warning] {w}")
    if r.verdict or r.votes:
        _err(f"verdict: {r.verdict}" + (f"   panel votes: {r.votes}" if r.votes else ""))


def _show_panel(r: CouncilResult) -> None:
    for a in r.answers:
        print(f"\n===== Panelist {a.label} ({a.target}) =====\n{a.error or a.text}")


async def _run_council_cmd(args: argparse.Namespace, task: str | None, text: str) -> int:
    """Run a council (task=None) or a task template, in this process or as a background job."""
    targets = _split(args.targets) or _default_targets()
    if not targets:
        _err("No targets: pass -t chatgpt,gemini (and set them up with `chatmux login`).")
        return 2
    opts = _ask_kwargs(args)
    # these parsers have no conversation flags: drop the defaults _ask_kwargs fills in, so panelists
    # (and a background job's stored options) use the client's own defaults
    opts.pop("conversation_id", None)
    opts.pop("new_conversation", None)
    if args.background:
        if task:
            job = jobsmod.start_job("task", task=task, text=text, targets=targets, judge=args.judge,
                                    rounds=args.rounds, task_options=getattr(args, "option", None), options=opts)
        else:
            job = jobsmod.start_job("council", prompt=text, targets=targets, judge=args.judge, rounds=args.rounds, options=opts)
        print(job["id"])
        _err(f"started job {job['id']}: `chatmux wait {job['id']}` for the result.")
        return 0
    async with ChatMux() as llm:
        if task:
            r = await run_task(llm, task, text, targets, judge=args.judge, rounds=args.rounds,
                               options=getattr(args, "option", None), notify=lambda m: _err(f"[{m}]"), **opts)
        else:
            r = await council(llm, text, targets, judge=args.judge, rounds=args.rounds, notify=lambda m: _err(f"[{m}]"), **opts)
    if args.json:
        print(json.dumps(r.to_dict(), ensure_ascii=False, indent=2))
        return 0
    if args.show_panel:
        _show_panel(r)
        print("\n===== synthesis =====" if r.synthesis else "")
    _print_council(r)
    return 0


def _read_text_arg(parts: list[str] | None) -> str:
    """Positional words joined, or stdin when the only word is '-'."""
    text = " ".join(parts or [])
    return sys.stdin.read() if text == "-" else text


async def cmd_council(args: argparse.Namespace) -> int:
    text = _read_text_arg(args.prompt)
    if not text.strip():
        _err("council needs a question")
        return 2
    return await _run_council_cmd(args, None, text)


async def cmd_task(args: argparse.Namespace) -> int:
    """review/decide/plan/diagnose (build_parser sets task_name). Unlike council, empty text is not
    rejected here: review can work from -a files alone, and tasks.run_task raises if it has neither."""
    return await _run_council_cmd(args, args.task_name, _read_text_arg(args.text))


def cmd_status(_args: argparse.Namespace) -> int:
    """Whether the background browser recorded in browser.json still answers on its CDP port."""
    state = config.browser_state()
    alive = bool(state and cdp_version(state["port"]))
    if not alive:
        print("browser: not running")
    else:
        idle = time.time() - state.get("last_used", state["started_at"])
        print(f"browser: running (pid {state['pid']}, port {state['port']}, mode {state['mode']}, idle {idle:.0f}s)")
        print(f"         {state.get('exe')}")
    print(f"home:    {config.home()}")
    return 0


def _parse_value(raw: str) -> Any:
    """Setting value: JSON when it parses (300, true, null, [..]), otherwise the raw string (headless)."""
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return raw


def cmd_config(args: argparse.Namespace) -> int:
    """Show settings, or set key=value pairs first. Only keys of config.DEFAULT_SETTINGS (exit 2 otherwise);
    nothing is saved unless every pair is valid."""
    if args.pairs:
        updates = {}
        for pair in args.pairs:
            key, sep, value = pair.partition("=")
            if not sep or key not in config.DEFAULT_SETTINGS:
                _err(f"Unknown setting '{key}'. Known: {', '.join(config.DEFAULT_SETTINGS)}")
                return 2
            updates[key] = _parse_value(value)
        config.save_settings(updates)
    print(json.dumps(config.load_settings(), indent=2))
    return 0


def _add_ask_options(p: argparse.ArgumentParser, conversation: bool = True, fallback: bool = True) -> None:
    """Flags read by _ask_kwargs. conversation=False leaves out -c and --conversation (batch: every worker
    would continue the same chat; council/tasks); fallback=False leaves out --fallback (council/tasks)."""
    p.add_argument("--model", help="model name as shown in the site's model menu (or a ChatGPT slug)")
    p.add_argument("--thinking", choices=["off", "low", "medium", "high", "max"], help="thinking / reasoning effort")
    p.add_argument("--mode", choices=list(MODES), help="chat (default), search, research, image, video, canvas")
    p.add_argument("--tool", action="append", metavar="LABEL",
                   help="switch on a tool by its label in the site's UI, e.g. \"Study and learn\" (repeatable; "
                        "`chatmux options <provider>` lists them)")
    p.add_argument("--temporary", action="store_true", help="temporary chat, not saved to history (where supported)")
    p.add_argument("--no-save-media", action="store_true", help="don't download generated images/videos")
    p.add_argument("-a", "--attach", action="append", metavar="PATH",
                   help="attach a file, folder or glob (repeatable); text goes inline when it fits, images/PDFs are uploaded")
    p.add_argument("--attach-mode", choices=["auto", "inline", "upload"], default="auto",
                   help="auto (default): inline text up to inline_files_max_chars; inline; upload everything")
    if fallback:
        p.add_argument("--fallback", help="comma-separated targets to try if every account of the target fails")
    if conversation:
        p.add_argument("-c", "--continue", dest="cont", action="store_true", help="continue the account's last chat")
        p.add_argument("--conversation", help="continue this conversation id (\"last\" = the newest one); on another "
                       "provider/account than its own, the conversation is handed off there")


def _add_council_options(p: argparse.ArgumentParser) -> None:
    p.add_argument("-t", "--targets", help="comma-separated panel (default: one account of each set-up provider, max 3)")
    p.add_argument("--judge", help="target that writes the synthesis (default: the first panelist)")
    p.add_argument("--rounds", type=int, default=0, help="debate rounds: panelists see the others' answers and revise")
    p.add_argument("--show-panel", action="store_true", help="also print every panelist's answer")
    p.add_argument("--background", action="store_true", help="run as a background job; prints the job id")
    p.add_argument("--json", action="store_true", help="print the full result as JSON")
    _add_ask_options(p, conversation=False, fallback=False)


async def cmd_doctor(args: argparse.Namespace) -> int:
    """doctor.run: environment, browser and account checks; --network opens sites, --live sends a tiny prompt.
    Exit 1 if any check failed. Failures save diagnostics bundles (see docs/FIXING.md)."""
    from . import doctor

    # None = flag absent (skip the check); [] = flag given without a list (doctor.run then checks all)
    network = None if args.network is None else _split(args.network)
    live = None if args.live is None else _split(args.live)
    if args.diagnostics_always:
        config.save_settings({"diagnostics": "always"})
    async with ChatMux() as llm:
        llm.settings["prewarm"] = False
        report = await doctor.run(llm, network=network, live=live, notify=lambda m: _err(f"[{m}]"))
    if args.json:
        print(json.dumps(report, indent=2, default=str))
    else:
        print(doctor.format_report(report))
    return 1 if report["failed"] else 0


async def cmd_verify(args: argparse.Namespace) -> int:
    """verify.run: the live check matrix for one target (docs/HANDOFF.md §4). Prints a PASS/FAIL/DRIFT/SKIP
    table (stdout) and writes verify-<provider>-<time>.md/.json to the diagnostics folder. Exit 1 if any check
    failed or drifted. Every check sends a real prompt: meant to be run once per provider, not in a loop."""
    from . import verify

    only = _split(args.only) if args.only else None
    async with ChatMux() as llm:
        report = await verify.run(llm, args.target, only=only, slow=args.slow, record=args.record, force=args.force,
                                  notify=lambda m: _err(f"[{m}]"))
    if args.json:
        print(json.dumps(report, indent=2, default=str))
    else:
        print(verify.format_table(report))
    s = report["summary"]
    return 1 if s["FAIL"] or s["DRIFT"] else 0


def cmd_locate(args: argparse.Namespace) -> int:
    """verify.locate: find the request in a bundle's network log that carried the answer; suggest the adapter's
    stream_pattern / stream_method / stream_kind and save the raw body + a fixture skeleton (docs/HANDOFF.md §5)."""
    from . import verify

    try:
        res = verify.locate(args.bundle, " ".join(args.words), save=not args.no_save)
    except ValueError as exc:
        _err(f"error: {exc}")
        return 2
    print(json.dumps(res, indent=2) if args.json else verify.format_locate(res))
    return 0 if res["matches"] else 1


def cmd_report(args: argparse.Namespace) -> int:
    """Diagnostics bundles: --clear deletes all, --zip packages them (path on stdout), ids print each
    SUMMARY.md, otherwise list the newest. The zip holds prompts, answers and screenshots: private."""
    if args.clear:
        import shutil

        n = 0
        for b in diagnostics.list_bundles(limit=100_000):
            shutil.rmtree(b["path"], ignore_errors=True)
            n += 1
        _err(f"Deleted {n} diagnostics bundles.")
        return 0
    if args.zip:
        dest = Path(args.output) if args.output else None
        path = diagnostics.make_zip(dest, count=args.count, ids=args.ids or None)
        print(path)
        _err(f"Packaged the latest diagnostics into {path}. It holds prompts, answers and page screenshots "
             "(no cookies or passwords); share it for a fix.")
        return 0
    if args.ids:
        for bid in args.ids:
            f = diagnostics.bundles_dir() / bid / "SUMMARY.md"
            if not f.exists():
                _err(f"No bundle {bid!r}; see `chatmux report`.")
                return 2
            print(f.read_text(encoding="utf-8"))
        return 0
    rows = diagnostics.list_bundles(limit=args.count)
    if args.json:
        print(json.dumps(rows, indent=2))
        return 0
    if not rows:
        _err(f"No diagnostics bundles in {diagnostics.bundles_dir()}.")
    for r in rows:
        print(f"{r['id']:52} {r['category'] or '?':20} {(r['message'] or '')[:90]}")
    if rows:
        _err("\n`chatmux report <id>` shows one; `chatmux report --zip` packages the latest for a fix.")
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Every subparser sets func (the cmd_* to run) and is_async (run it under asyncio.run).
    serve and mcp set func=None and cmd_name instead: main() hands them to their own run()."""
    ap = argparse.ArgumentParser(prog="chatmux", description="Use web LLM chats from scripts and agents.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    tgt = "provider[:account] (" + ", ".join(PROVIDERS) + ")"

    p = sub.add_parser("ask", help="send a prompt and stream the answer")
    p.add_argument("target", help=tgt + "; comma-separate several to ask them in parallel")
    p.add_argument("prompt", nargs="*", help="prompt text, or - to read stdin")
    _add_ask_options(p)
    p.add_argument("--json", action="store_true", help="print the full result as JSON")
    p.add_argument("--reasoning", action="store_true", help="also print reasoning/thinking to stderr")
    p.add_argument("--background", action="store_true",
                   help="run as a background job (for research/video); prints the job id")
    p.set_defaults(func=cmd_ask, is_async=True)

    p = sub.add_parser("council", help="several models answer, optionally debate, then a judge synthesises")
    p.add_argument("prompt", nargs="*", help="the question, or - to read stdin")
    _add_council_options(p)
    p.set_defaults(func=cmd_council, is_async=True)

    # one subcommand per task template; a new entry in tasks.TASKS also needs its help text here
    for name, task in TASKS.items():
        p = sub.add_parser(name, help=task.summary + " One model, or a council with -t a,b")
        p.add_argument("text", nargs="*", help={
            "review": "what to focus on (attach the material with -a), or the material itself; - reads stdin",
            "decide": "the question; list the choices with --option",
            "plan": "the goal",
            "diagnose": "the problem: symptoms, errors (attach logs/code with -a)",
        }[name])
        if name == "decide":
            p.add_argument("--option", action="append", help="a choice (repeatable)")
        _add_council_options(p)
        p.set_defaults(func=cmd_task, is_async=True, task_name=name)

    p = sub.add_parser("jobs", help="list background jobs")
    p.add_argument("--status", choices=["queued", "running", *jobsmod.TERMINAL])
    p.add_argument("--limit", type=int, default=30)
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_jobs, is_async=False)

    p = sub.add_parser("history", help="conversations recorded locally (what a provider handoff carries)")
    p.add_argument("conversation", nargs="?", help="show this conversation's transcript")
    p.add_argument("--limit", type=int, default=20)
    p.add_argument("--full", action="store_true", help="don't shorten long messages")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_history, is_async=False)

    p = sub.add_parser("job", help="show a job: status, progress, partial or final answer")
    p.add_argument("id")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_job, is_async=False)

    p = sub.add_parser("wait", help="wait for a job and print its answer (exit 3 if still running)")
    p.add_argument("id")
    p.add_argument("--timeout", type=float, default=600)
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_wait, is_async=True)

    p = sub.add_parser("cancel", help="stop a background job")
    p.add_argument("id")
    p.set_defaults(func=cmd_cancel, is_async=False)

    p = sub.add_parser("recover", help="read an answer from the site after a timeout/crash (no new prompt)")
    p.add_argument("what", help="a job id, or a target")
    p.add_argument("conversation", nargs="?", help="conversation id (when the first argument is a target)")
    p.add_argument("--wait", type=float, default=900, help="seconds to wait if the site is still generating")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_recover, is_async=True)

    p = sub.add_parser("batch", help="answer many prompts, spread over all accounts of the targets (JSONL out)")
    p.add_argument("targets", help="comma-separated targets, e.g. chatgpt,gemini or chatgpt:work,chatgpt:anon")
    p.add_argument("-f", "--file", default="-", help="prompts file: one per line, or JSONL with a 'prompt' key")
    p.add_argument("-o", "--output", help="write JSONL here (default stdout)")
    _add_ask_options(p, conversation=False)  # each prompt is a new chat; --fallback still applies
    p.set_defaults(func=cmd_batch, is_async=True)

    p = sub.add_parser("login", help="log in to a provider account in a browser window")
    p.add_argument("target", help=tgt)
    p.add_argument("--anonymous", action="store_true", help="use without an account instead")
    p.add_argument("--timeout", type=float, default=600)
    p.set_defaults(func=cmd_login, is_async=True)

    p = sub.add_parser("logout", help="forget an account and its session")
    p.add_argument("target", help=tgt)
    p.set_defaults(func=cmd_logout, is_async=True)

    p = sub.add_parser("check", help="check whether accounts are logged in")
    p.add_argument("target", nargs="?", help=tgt)
    p.set_defaults(func=cmd_check, is_async=True)

    p = sub.add_parser("options", help="list the models/tools a provider offers right now; set label overrides",
                       description="Scans the site's model and tools menus and composer toggles (live), files them "
                       "in ~/.chatmux/catalog/ and shows what changed since the last scan and which entry each "
                       "thinking level and mode would pick. --set/--unset edit ~/.chatmux/options.json, whose "
                       "labels are tried before the built-in ones (keys: model:<alias>, mode:<mode>, "
                       "thinking:<level>, tool:<alias>, opener:models|tools as CSS selectors).")
    p.add_argument("target", help=tgt)
    p.add_argument("--json", action="store_true", help="print the full result as JSON")
    p.add_argument("--cached", action="store_true", help="show the last scan without opening the browser")
    p.add_argument("--set", action="append", metavar="KEY=LABEL[|LABEL]",
                   help='override labels, e.g. mode:research="Deep research" or thinking:max="Pro|Heavy" (repeatable)')
    p.add_argument("--unset", action="append", metavar="KEY", help="remove an override, e.g. mode:research (repeatable)")
    p.set_defaults(func=cmd_options, is_async=True)

    p = sub.add_parser("open", help="show an account in a visible window (settings, captcha, ...)")
    p.add_argument("target", help=tgt)
    p.set_defaults(func=cmd_open, is_async=True)

    p = sub.add_parser("capture", help="record a provider's API traffic to update an adapter")
    p.add_argument("target", help=tgt)
    p.add_argument("-o", "--output")
    p.set_defaults(func=cmd_capture, is_async=True)

    p = sub.add_parser("providers", help="list providers and your accounts")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_providers, is_async=False)
    p = sub.add_parser("accounts", help="list set-up accounts with their health (cooldowns, uses today)")
    p.add_argument("--reset", metavar="TARGET", help="clear cooldowns / login-expired marks of a provider or account")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_accounts, is_async=False)
    sub.add_parser("status", help="browser status").set_defaults(func=cmd_status, is_async=False)
    sub.add_parser("start", help="start (warm up) the background browser").set_defaults(func=cmd_start, is_async=True)
    sub.add_parser("stop", help="close the background browser").set_defaults(func=cmd_stop, is_async=True)

    p = sub.add_parser("doctor", help="check this machine (env, browser, accounts; --network sites; --live asks)")
    p.add_argument("--network", nargs="?", const="", default=None, metavar="TARGETS",
                   help="also open each provider's site and look for the chat box (comma list; default all). Sends nothing.")
    p.add_argument("--live", nargs="?", const="", default=None, metavar="TARGETS",
                   help="also send a tiny test prompt to each target (default: every usable account)")
    p.add_argument("--diagnostics-always", action="store_true",
                   help="from now on save a bundle for every ask, not only failures (setting diagnostics=always)")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_doctor, is_async=True)

    p = sub.add_parser("report", help="list diagnostics bundles, show one, or --zip them for a fix")
    p.add_argument("ids", nargs="*", help="bundle ids to show (or to zip with --zip)")
    p.add_argument("--zip", action="store_true", help="package bundles + doctor report + log into a zip")
    p.add_argument("-n", "--count", type=int, default=10, help="how many recent bundles (default 10)")
    p.add_argument("-o", "--output", help="zip path (default ./chatmux-report-<time>.zip)")
    p.add_argument("--clear", action="store_true", help="delete all bundles")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_report, is_async=False)

    p = sub.add_parser("verify", help="live check matrix for one provider: chat, follow-up, search, uploads, ...")
    p.add_argument("target", help="provider or provider:account")
    p.add_argument("--only", metavar="CHECKS", help="comma list of checks: options, chat, followup, search, "
                   "thinking, inline_text, upload_text, upload_image, image, research, video")
    p.add_argument("--slow", action="store_true", help="also image / research / video generation (minutes each)")
    p.add_argument("--record", action="store_true",
                   help="save passing network answers as tests/fixtures/<provider>_<check>.json (replay-checked)")
    p.add_argument("--force", action="store_true", help="with --record: replace existing fixtures")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_verify, is_async=True)

    p = sub.add_parser("locate", help="find which request in a diagnostics bundle carried the answer")
    p.add_argument("bundle", help="bundle id (see `chatmux report`) or folder path")
    p.add_argument("words", nargs="+", help="a few distinctive words of the answer as the page showed it")
    p.add_argument("--no-save", action="store_true", help="don't write located-stream.txt / located-fixture.json")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_locate, is_async=False)

    p = sub.add_parser("config", help="show or change settings: chatmux config mode=headless idle_timeout=300")
    p.add_argument("pairs", nargs="*")
    p.set_defaults(func=cmd_config, is_async=False)

    p = sub.add_parser("serve", help="OpenAI-compatible HTTP API")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--api-key", help="require this bearer token")
    p.set_defaults(func=None, is_async=False, cmd_name="serve")

    sub.add_parser("mcp", help="MCP server over stdio").set_defaults(func=None, is_async=False, cmd_name="mcp")
    return ap


def main(argv: list[str] | None = None) -> None:
    """Entry point (`chatmux` console script). Exits with the command's code; see the module docstring."""
    # answers contain any Unicode; a Windows console's default code page would raise UnicodeEncodeError
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
        except Exception:
            pass  # replaced streams (e.g. under a test harness) may not support reconfigure
    args = build_parser().parse_args(argv)
    # serve and mcp start their own event loop (uvicorn / the MCP SDK), so they are not run under asyncio.run
    if getattr(args, "cmd_name", None) == "serve":
        from .server import run

        run(args.host, args.port, args.api_key)
        return
    if getattr(args, "cmd_name", None) == "mcp":
        from .mcp_server import run as run_mcp

        run_mcp()
        return
    try:
        code = asyncio.run(args.func(args)) if args.is_async else args.func(args)
    except KeyboardInterrupt:
        code = 130  # shell convention for SIGINT (128 + 2)
    except ChatMuxError as exc:
        # expected failures (setup, login, usage limit, site errors): their message is the explanation
        _err(f"error: {exc}")
        _diag_note(exc)
        code = 1
    except Exception as exc:  # noqa: BLE001 - unexpected: keep the traceback in the log, point at the bundle
        import traceback

        diagnostics.logger().error("unhandled %s in `chatmux %s`:\n%s", type(exc).__name__, args.cmd,
                                   traceback.format_exc())
        _err(f"error: {type(exc).__name__}: {exc}")
        _diag_note(exc)
        _err(f"[traceback written to {config.home() / 'logs' / 'chatmux.log'}]")
        code = 1
    sys.exit(code)


if __name__ == "__main__":
    main()
