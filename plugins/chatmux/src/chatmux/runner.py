"""Ask execution pipeline: stream, failover attempts, send confirmation, stream/DOM reading, and media."""

from __future__ import annotations

import asyncio
import base64
import mimetypes
import time
from dataclasses import dataclass, field
from typing import Any, AsyncIterator, Sequence

from playwright.async_api import Page

from . import catalog, config, diagnostics, files as filesmod, health, history as historymod
from .errors import (
    AllAttemptsFailed,
    AttachmentError,
    HandoffUnavailable,
    NotLoggedIn,
    ProviderNotSetUp,
    ResponseError,
    UsageLimit,
)
from .providers import Provider, StreamParser
from .routing import as_epoch, failure_kind
from .slots import DEFAULT, accepts_conversation_id
from .tap import CaptureEnded, StreamCapture
from .types import AskOptions, ChatResult, Media, StreamEvent


def delta(new: str, sent: str) -> tuple[str, str]:
    """What to print next, given the latest snapshot and what was printed so far."""
    if new.startswith(sent):
        return new[len(sent) :], new
    # The site re-rendered earlier text (markdown fix-ups, casing). Printed text can't be
    # retracted, so carry on from the same position; ChatResult.text is authoritative.
    if len(new) > len(sent):
        return new[len(sent) :], new
    return "", sent


@dataclass
class Failed:
    """Internal marker from attempt() to stream(): this plan failed before answering, try the next one."""

    error: BaseException


@dataclass
class Reading:
    """What one ask has read so far, shared by every phase of a multi-step flow.

    ``text``/``reasoning`` are the latest full snapshots (the result); ``sent_text``/``sent_reason`` are
    what was already emitted as deltas (reset per phase, since each phase gets a new parser). ``source``
    becomes "dom" when the answer came from the page. ``conversation`` is set once the id is known, so
    the "conversation" event is emitted only once.
    """

    text: str = ""
    reasoning: str = ""
    sent_text: str = ""
    sent_reason: str = ""
    source: str = "network"
    conversation: str | None = None
    parsers: list[StreamParser] = field(default_factory=list)


async def safe_check_login(prov: Provider, page: Page) -> bool | None:
    """prov.check_login, with any error treated as "can't tell" (None)."""
    try:
        return await prov.check_login(page)
    except Exception:
        return None


async def attach_diagnostics(
    settings: dict[str, Any],
    prov: Provider,
    account: str,
    exc: BaseException,
    tl: diagnostics.Timeline,
    **bundle_kw: Any,
) -> None:
    """Save a diagnostics bundle when ``diagnostics.wanted`` says so and attach its path to ``exc``."""
    if not diagnostics.wanted(settings, exc):
        return
    path = await diagnostics.save_bundle(settings, prov, account, exc, tl, **bundle_kw)
    if path:
        try:
            exc.diagnostics = str(path)  # type: ignore[attr-defined]
        except Exception:
            pass


def verify_reopened(
    prov: Provider,
    page: Page,
    conversation_id: str,
    state: dict[str, Any],
    *,
    for_recover: bool = False,
) -> None:
    """Raise ResponseError when navigating to ``conversation_id`` redirected to another page."""
    if conversation_id in page.url:
        return
    if for_recover:
        hint = (
            " Logged-out sessions can only reach the conversation still open in their tab."
            if state.get("mode") != "login" else ""
        )
        raise ResponseError(
            f"{prov.title} could not reopen conversation {conversation_id} (it opened {page.url} "
            f"instead), so its answer could not be read.{hint}"
        )
    hint = (
        " Logged-out sessions can only continue the conversation still open in their tab."
        if state.get("mode") != "login" else ""
    )
    raise ResponseError(
        f"{prov.title} could not reopen conversation {conversation_id} (it opened {page.url} instead), so "
        f"the follow-up was not sent.{hint} Start a new conversation and include the context."
    )


async def batch(
    llm: Any, prompts: Sequence[str], targets: Sequence[str] | str, **kwargs: Any
) -> list[ChatResult | Exception]:
    """Spread many prompts over every usable account behind ``targets`` (one worker per account)."""
    if isinstance(targets, str):
        targets = [targets]
    workers: list[str] = []
    for t in targets:
        prov, account = llm.resolve(t)
        if account:
            workers.append(f"{prov.name}:{account}")
        else:
            accts = config.accounts_for(prov.name)
            if not accts:
                raise ProviderNotSetUp(prov.name, prov.supports_anonymous)
            usable, _ = health.order_accounts(accts, llm.settings.get("routing", "round-robin"))
            workers += [f"{prov.name}:{a}" for a in usable]
    workers = list(dict.fromkeys(workers))
    if not workers:
        raise UsageLimit(",".join(targets), "no account is available right now")
    queue: asyncio.Queue[tuple[int, str, int]] = asyncio.Queue()  # (prompt index, prompt, accounts tried)
    for i, p in enumerate(prompts):
        queue.put_nowait((i, p, 0))
    results: list[ChatResult | Exception | None] = [None] * len(prompts)
    alive = len(workers)  # workers still running: a requeued prompt needs someone left to take it

    async def worker(t: str) -> None:
        nonlocal alive
        try:
            while True:
                try:
                    i, p, tries = queue.get_nowait()
                except asyncio.QueueEmpty:
                    return
                try:
                    results[i] = await llm.ask(t, p, **kwargs)
                except Exception as exc:  # noqa: BLE001
                    results[i] = exc  # kept if no other account retries it
                    if failure_kind(exc) == "account":
                        if alive > 1 and tries + 1 < len(workers):
                            queue.put_nowait((i, p, tries + 1))  # another account takes it
                        return  # this account is out (limit / login): stop using it
        finally:
            alive -= 1

    await asyncio.gather(*(worker(t) for t in workers))
    return results  # type: ignore[return-value]


async def stream(
    llm: Any,
    target: str,
    prompt: str,
    *,
    conversation_id: str | None = None,
    new_conversation: bool = True,
    model: str | None = None,
    thinking: str | None = None,
    mode: str | None = None,
    temporary: bool = False,
    save_media: bool = True,
    files: Sequence[str] | None = None,
    attach_mode: str = "auto",
    fallback: Sequence[str] | None = None,
    options: AskOptions | None = None,
    history: Sequence[dict[str, Any]] | None = None,
    tools: Sequence[str] | None = None,
) -> AsyncIterator[StreamEvent]:
    """Send ``prompt`` and stream the answer (failover + handoff loop)."""
    opts = options or AskOptions(
        model=model, thinking=thinking, mode=mode, temporary=temporary,
        save_media=save_media, tools=tuple(tools or ()),
    )
    if not prompt or not prompt.strip():
        raise ValueError("prompt is empty")
    if conversation_id == "last":
        conversation_id = historymod.last_conversation()
        if not conversation_id:
            raise ValueError("No conversation recorded yet: `last` needs an earlier answered ask (history setting on).")
    prompt, uploads, notes = filesmod.prepare(
        prompt, files, attach_mode, int(llm.settings.get("inline_files_max_chars", 60000))
    )
    keep = historymod.enabled(llm.settings) and not opts.temporary
    max_chars = int(llm.settings.get("handoff_max_chars", historymod.DEFAULT_MAX_CHARS))
    seed = historymod.from_messages(history) if history else None
    chain = [target] if (not conversation_id and not new_conversation) else \
        list(dict.fromkeys([target] + [t for t in (fallback or []) if t]))
    failures: list[str] = []
    last_exc: BaseException | None = None
    for tgt in chain:
        prov, account = llm.resolve(tgt)
        try:
            if conversation_id:
                plans = historymod.plans(conversation_id, prov.name, account, seed=seed)
            else:
                plans = [historymod.Plan("new" if new_conversation else "last", account=account)]
        except HandoffUnavailable as exc:
            if len(chain) == 1:
                raise
            failures.append(f"{tgt}: {exc}")
            last_exc = exc
            continue
        for plan in plans:  # a delta handoff falls back to a full one on the same provider
            failed: BaseException | None = None
            async for ev in llm._attempt(prov, plan, prompt, uploads, notes, opts, keep, max_chars, failures):
                if isinstance(ev, Failed):
                    failed = ev.error
                else:
                    yield ev
            if failed is None:
                return
            last_exc = failed
    if len(failures) == 1 and last_exc is not None:
        raise last_exc
    raise AllAttemptsFailed(failures)


async def attempt(
    llm: Any,
    prov: Provider,
    plan: historymod.Plan,
    prompt: str,
    uploads: list[str],
    notes: list[str],
    opts: AskOptions,
    keep: bool,
    max_chars: int,
    failures: list[str],
) -> AsyncIterator[Any]:
    """One plan (history.Plan) on one provider, over its candidate accounts."""
    message = plan.message(prompt, max_chars, uploads)
    conv = plan.conversation_id
    try:
        candidates, explicit = llm._candidates(prov, plan.account, conv)
    except (ProviderNotSetUp, UsageLimit, NotLoggedIn) as exc:
        failures.append(f"{prov.name}{':' + plan.account if plan.account else ''}: {exc}")
        yield Failed(exc)
        return
    tried: list[str] = []
    last_exc: BaseException | None = None
    while True:
        remaining = [a for a in candidates if a not in tried]
        if not remaining:
            break
        acct, lock, flock = await llm._acquire(prov, remaining)
        tried.append(acct)
        emitted = False
        state = config.account_state(prov.name, acct) or {}
        who = f"{prov.name}:{acct}"
        begun: set[str] = set()
        try:
            async for ev in llm._run(prov, acct, state, message, conv, plan.action != "last", opts,
                                     uploads + plan.carried):
                if ev.type in ("text", "reasoning"):
                    emitted = True
                elif ev.type == "conversation" and ev.delta:
                    config.remember_conversation(ev.delta, prov.name, acct)
                    if keep:
                        llm._history("begin", ev.delta, who, prompt, uploads, plan)
                        begun.add(ev.delta)
                if ev.type == "done" and ev.result is not None:
                    r = ev.result
                    r.warnings[:0] = notes + plan.notes() + [f"failed over from {f}" for f in failures]
                    if plan.is_handoff:
                        r.meta["handoff"] = plan.meta()
                    config.record_success(prov.name, acct, r.conversation_id)
                    if keep and r.conversation_id:
                        if r.conversation_id not in begun:
                            llm._history("begin", r.conversation_id, who, prompt, uploads, plan)
                        llm._history("finish", r.conversation_id, who, r.text, [m.path for m in r.media if m.path])
                yield ev
            return
        except Exception as exc:
            if isinstance(exc, AttachmentError) and plan.carried and not emitted:
                notes = notes + [
                    f"{who} did not take the conversation's earlier files ({exc}); handed off without them."
                ]
                plan.carry_files = False
                message = plan.message(prompt, max_chars, uploads)
                tried.remove(acct)
                continue
            if keep and isinstance(exc, ResponseError) and exc.conversation_id and exc.conversation_id not in begun:
                llm._history("begin", exc.conversation_id, who, prompt, uploads, plan)
                begun.add(exc.conversation_id)
            llm._record_failure(prov, acct, state, exc, plan.continuing)
            if failure_kind(exc) is None or emitted:
                raise
            failures.append(f"{who}: {exc}")
            last_exc = exc
            if failure_kind(exc) == "provider" or explicit:
                break
        finally:
            flock.release()
            lock.release()
            config.touch_browser_state()
    if last_exc is not None:
        yield Failed(last_exc)


async def run(
    llm: Any,
    prov: Provider,
    account: str,
    state: dict[str, Any],
    prompt: str,
    conversation_id: str | None,
    new_conversation: bool,
    opts: AskOptions,
    uploads: Sequence[str] = (),
) -> AsyncIterator[StreamEvent]:
    """One attempt on one account, with a step timeline and diagnostics bundle on failure/drift."""
    tl = diagnostics.Timeline("ask")
    log = diagnostics.logger()
    target = f"{prov.name}:{account}"
    log.info(
        "ask %s mode=%s model=%s conv=%s prompt=%d chars uploads=%d",
        target, opts.mode, opts.model, conversation_id, len(prompt), len(uploads),
    )
    try:
        async for ev in llm._run_inner(prov, account, state, prompt, conversation_id, new_conversation, opts, uploads, tl):
            if ev.type == "done" and ev.result is not None:
                r = ev.result
                tl.add("done", chars=len(r.text), source=r.source, conversation=r.conversation_id)
                log.info(
                    "done %s in %.1fs: %d chars, source=%s, warnings=%d",
                    target, time.time() - tl.t0, len(r.text), r.source, len(r.warnings),
                )
                drift = diagnostics.drift_warnings(r)
                if diagnostics.wanted(llm.settings, None, drift=bool(drift)):
                    path = await diagnostics.save_bundle(
                        llm.settings, prov, account, None, tl, prompt=prompt, opts=opts, uploads=uploads, result=r,
                        note="adapter drift" if drift else "diagnostics=always",
                    )
                    if path:
                        r.meta["diagnostics"] = str(path)
                        if drift:
                            r.warnings.append(f"Diagnostics saved to {path} (`chatmux report` packages them).")
            yield ev
    except Exception as exc:
        tl.add("error", type=type(exc).__name__, message=str(exc))
        log.warning("failed %s after %.1fs: %s: %s", target, time.time() - tl.t0, type(exc).__name__, str(exc)[:300])
        await attach_diagnostics(
            llm.settings, prov, account, exc, tl, prompt=prompt, opts=opts, uploads=uploads
        )
        raise


def file_observations(prov: Provider, account: str, page: Page) -> list[dict[str, Any]]:
    """File menu entries seen during apply_options in the catalog and return its picks."""
    try:
        obs = prov.pop_observations(page)
    except Exception:  # noqa: BLE001
        return []
    if obs.get("groups") or obs.get("current_model"):
        try:
            catalog.observe(prov.name, account, obs)
        except Exception as exc:  # noqa: BLE001
            diagnostics.logger().warning("could not update the options catalog: %s", exc)
    return list(obs.get("picks") or [])


async def run_inner(
    llm: Any,
    prov: Provider,
    account: str,
    state: dict[str, Any],
    prompt: str,
    conversation_id: str | None,
    new_conversation: bool,
    opts: AskOptions,
    uploads: Sequence[str],
    tl: diagnostics.Timeline,
) -> AsyncIterator[StreamEvent]:
    """Drive the tab to the target chat, submit, read stream/DOM, run follow-up phases, and yield ChatResult."""
    tl.add("start", target=f"{prov.name}:{account}", mode=state.get("mode"), conversation=conversation_id)
    if accepts_conversation_id(llm._slot):
        slot = await llm._slot(prov, account, conversation_id=conversation_id)
    else:
        slot = await llm._slot(prov, account)
    tl.page, tl.tap = slot.page, slot.tap
    tl.add("tab ready", url=slot.page.url)
    using_prewarmed_tab = False
    if new_conversation and not conversation_id:
        before = slot.page
        await llm._use_spare(slot, prov.new_chat_url(opts))
        if slot.page is not before:
            using_prewarmed_tab = True
            tl.add("using prewarmed tab", url=slot.page.url)
    page, tap = slot.page, slot.tap
    tl.page, tl.tap = page, tap
    config.touch_browser_state()
    warnings: list[str] = []
    target = f"{prov.name}:{account}"

    target_url = None
    reopen: str | None = None
    if conversation_id:
        in_place = slot.conversation == conversation_id and page.url == slot.conversation_url
        if conversation_id not in page.url and not in_place:
            target_url, reopen = prov.conversation_url(conversation_id), conversation_id
    elif not new_conversation:
        last = state.get("last_conversation")
        if slot.conversation_url and page.url == slot.conversation_url:
            pass
        elif last and last not in page.url:
            target_url, reopen = prov.conversation_url(last), last
        elif not prov.owns_url(page.url):
            target_url = prov.new_chat_url(opts)
    else:
        fresh = prov.new_chat_url(opts)
        if not await llm._is_fresh(slot, fresh):
            target_url = fresh
    if target_url:
        tl.add("navigate", url=target_url)
        await llm._goto(page, target_url)
        tl.add("navigated", url=page.url)
        slot.dirty = bool(reopen)
    composer = await prov.wait_ready(page, settle=False) if using_prewarmed_tab else await prov.wait_ready(page)
    tl.add("composer ready", url=page.url)
    if state.get("mode") == "login" and prov.supports_anonymous:
        if await safe_check_login(prov, page) is False:
            raise NotLoggedIn(target, "session expired")
    if reopen:
        verify_reopened(prov, page, reopen, state, for_recover=False)

    chosen_model = None
    picks: list[dict[str, Any]] = []
    if not opts.is_default():
        slot.dirty = True
        try:
            chosen_model = await prov.apply_options(page, opts, warnings)
        finally:
            picks = file_observations(prov, account, page)
        tl.add("options applied", model=chosen_model, warnings=len(warnings), picks=picks)
        # An option click can trigger a sign-in redirect (e.g. Create image logged out) or re-render.
        if prov.hosts and not prov.owns_url(page.url):
            raise NotLoggedIn(target, f"{prov.title} requires a login for this option")
        if hasattr(composer, "is_visible"):
            try:
                visible = await composer.is_visible()
            except Exception:
                visible = False
            if not visible:
                composer = await prov.wait_ready(page, timeout=15, settle=False)
    if uploads:
        slot.dirty = True
        tl.add("attaching", files=len(uploads))
        await prov.attach(page, uploads, composer)
        tl.add("attached")

    mode = (opts.mode or "chat").lower()
    wants_media = mode in ("image", "video")
    unblocked = False
    if wants_media and llm.settings.get("block_resources"):
        await tap.set_blocking(False)
        unblocked = True
    long_task = mode in ("research", "video")
    total_timeout = float(llm.settings["response_timeout"]) * (6 if long_task else 1)

    fresh_chat = not conversation_id and (bool(target_url) or new_conversation)
    before_dom = "" if fresh_chat else await prov.last_assistant_text(page)
    reading = Reading()
    cap = tap.expect(prov.stream_pattern, prov.stream_method, prov.stream_kind)
    tl.cap = cap
    try:
        slot.dirty = True
        await prov.submit(page, prompt, composer)
        tl.add("submitted")
        started = await llm._wait_started(prov, page, cap, composer, prompt, before_dom, tl)
        tl.add("send result", started=started, capture_url=cap.url, status=cap.status)
        if started is False:
            limit = await prov.detect_limit(page)
            if limit:
                raise UsageLimit(target, limit[0], limit[1])
            logged = await safe_check_login(prov, page)
            if state.get("mode") == "login" and logged is False:
                raise NotLoggedIn(target, "session expired")
            raise prov.send_failed(page)
        if llm.settings.get("prewarm", True) and prov.prewarm and (slot.pending is None or slot.pending.done()):
            slot.pending = asyncio.ensure_future(llm._prewarm(slot))
        parser = prov.make_parser()
        tl.parser = parser
        reading.parsers.append(parser)
        try:
            if started is True:
                async for ev in read(llm.settings, prov, page, cap, parser, total_timeout, reading):
                    yield ev
            else:
                warnings.append(f"{prov.title}: answer read from the page (network format not recognised).")
                async for ev in read_dom(prov, page, before_dom, total_timeout, reading):
                    yield ev

            phase = 1
            while True:
                nxt = tap.expect(prov.stream_pattern, prov.stream_method, prov.stream_kind)
                note = await prov.continue_flow(page, opts, phase)
                if not note:
                    tap.cancel(nxt)
                    break
                tap.cancel(cap)
                cap = nxt
                phase += 1
                tl.cap = cap
                tl.add("next phase", phase=phase, note=note)
                yield StreamEvent("status", note)
                try:
                    await asyncio.wait_for(cap.started.wait(), 120)
                except asyncio.TimeoutError:
                    warnings.append(f"{prov.title}: the follow-up step did not start.")
                    break
                parser = prov.make_parser()
                tl.parser = parser
                reading.parsers.append(parser)
                reading.sent_text = reading.sent_reason = ""
                yield StreamEvent("status", "\n\n---\n\n")
                async for ev in read(llm.settings, prov, page, cap, parser, float(llm.settings["response_timeout"]) * 6, reading):
                    yield ev
        except ResponseError as exc:
            if isinstance(exc, UsageLimit) or exc.conversation_id:
                raise
            cid = reading.conversation or prov.conversation_id_from_url(page.url)
            if not cid:
                raise
            config.remember_conversation(cid, prov.name, account)
            raise ResponseError(
                f"{exc} The prompt was sent; the site may still finish the answer: fetch it later "
                f"with `chatmux recover {target} {cid}`.",
                exc.status,
                cid,
            ) from exc

        parser_error = next((p.error for p in reversed(reading.parsers) if p.error), None)
        tl.add("stream read", chars=len(reading.text), done=parser.done, bytes=cap.bytes_received,
               parser_error=parser_error)
        limit_meta = next(
            (p.meta.get("message_limit") for p in reversed(reading.parsers)
             if isinstance(p.meta.get("message_limit"), dict)),
            None,
        )
        if isinstance(limit_meta, dict) and limit_meta.get("type") == "exceeded_limit" and not reading.text.strip():
            raise UsageLimit(target, "message limit exceeded", as_epoch(limit_meta.get("resetsAt")))
        if (cap.status or 0) >= 400 or (parser_error and not reading.text.strip()):
            await raise_http_error(prov, page, cap, parser_error, state, account)

        text, reasoning = reading.text, reading.reasoning
        if not text.strip():
            text = await prov.last_assistant_text(page)
            # Network completion can precede the final DOM paint. Allow one short grace period
            # only when stream data existed; an empty capture should fail/return immediately.
            if not text and cap.bytes_received:
                await asyncio.sleep(0.25)
                text = await prov.last_assistant_text(page)
            if text and text != before_dom:
                reading.source = "dom"
                yield StreamEvent("text", text)
            elif not wants_media:
                limit = await prov.detect_limit(page)
                if limit:
                    raise UsageLimit(target, limit[0], limit[1])
                snippet = cap.body_text[:300].replace("\n", " ")
                raise ResponseError(
                    f"{prov.title} returned an answer this adapter could not decode "
                    f"(HTTP {cap.status}, {cap.bytes_received} chars): {snippet!r}. "
                    f"Run `chatmux capture {prov.name}` to inspect the current format."
                )

        media = [m for p in reading.parsers for m in p.media]
        if wants_media or media:
            media = await collect_media(prov, page, media, mode)
            if wants_media and not media:
                warnings.append(f"{prov.title}: no generated {mode} found in the answer.")
            if opts.save_media and media:
                await download_media(page, media, prefix=f"{prov.name}-{int(time.time())}")

        conv = await get_conversation_id(prov, page, parser.conversation_id or reading.conversation)
        if conv:
            config.remember_conversation(conv, prov.name, account)
        slot.conversation, slot.conversation_url = conv, page.url
        if account != DEFAULT:
            await llm.browser.save_account(prov.name, account)
        sources = [s for p in reading.parsers for s in p.sources]
        meta: dict[str, Any] = {}
        stream_model = None
        for p in reading.parsers:
            meta.update({k: v for k, v in p.meta.items() if k != "model" and v is not None})
            if p.meta.get("model"):
                stream_model = p.meta["model"]
        if picks:
            meta["options"] = picks
        result = ChatResult(
            provider=prov.name,
            account=account,
            text=text,
            reasoning=reasoning,
            conversation_id=conv,
            url=page.url if conv and conv in page.url else (prov.conversation_url(conv) if conv else page.url),
            model=chosen_model or stream_model,
            media=media,
            sources=list({s["url"]: s for s in sources}.values()),
            source=reading.source,  # type: ignore[arg-type]
            warnings=warnings,
            meta=meta,
        )
        yield StreamEvent("done", result=result)
    finally:
        tap.cancel(cap)
        if unblocked:
            try:
                await tap.set_blocking(True)
            except Exception:
                pass


async def read(
    settings: dict[str, Any],
    prov: Provider,
    page: Page,
    cap: StreamCapture,
    parser: StreamParser,
    total_timeout: float,
    rd: Reading,
) -> AsyncIterator[StreamEvent]:
    """Feed captured chunks to the parser and emit deltas until the answer is complete."""
    loop = asyncio.get_running_loop()
    deadline = loop.time() + total_timeout
    stall = float(settings["stall_timeout"])
    quiet = prov.quiet_seconds if prov.stream_kind != "single" else max(prov.quiet_seconds * 3, 15)
    silent, last_touch = 0.0, time.time()
    while not parser.done:
        if loop.time() > deadline:
            raise ResponseError(f"Timed out after {total_timeout:.0f}s waiting for the full answer.")
        if not rd.conversation:
            cid = parser.conversation_id or prov.conversation_id_from_url(page.url)
            if cid:
                rd.conversation = cid
                yield StreamEvent("conversation", cid)
        poll, need = (0.25, 0.75) if parser.settling else (1.0, quiet)
        try:
            chunk = await cap.get(poll)
        except CaptureEnded:
            break
        if chunk is None:
            silent += poll
            text, _ = parser.snapshot()
            need_done = bool(text.strip()) and silent >= need
            need_stall = silent >= stall
            if (need_done or need_stall) and not await prov.is_generating(page):
                if need_done or text.strip():
                    break
                raise ResponseError(f"The answer stream stalled (no data for {stall:.0f}s).")
            continue
        silent = 0.0
        parser.feed(chunk)
        if time.time() - last_touch > 20:
            config.touch_browser_state()
            last_touch = time.time()
        for ev in emit(parser, rd):
            yield ev
    parser.finish()
    for ev in emit(parser, rd, final=True):
        yield ev


def emit(parser: StreamParser, rd: Reading, final: bool = False) -> list[StreamEvent]:
    """Turn the parser's current snapshot into "reasoning"/"text" delta events and update ``rd``."""
    text, reasoning = parser.snapshot()
    events = []
    d, rd.sent_reason = delta(reasoning, rd.sent_reason)
    if d:
        events.append(StreamEvent("reasoning", d))
    d, rd.sent_text = delta(text if final else text.rstrip("*_`~"), rd.sent_text)
    if d:
        events.append(StreamEvent("text", d))
    if text:
        rd.text = text
    if reasoning:
        rd.reasoning = reasoning
    return events


async def read_dom(
    prov: Provider, page: Page, before: str, total_timeout: float, rd: Reading
) -> AsyncIterator[StreamEvent]:
    """Fallback when the prompt went out but no request matched the adapter's stream_pattern."""
    loop = asyncio.get_running_loop()
    deadline = loop.time() + total_timeout
    last, stable = "", 0
    rd.source = "dom"
    while loop.time() < deadline:
        await asyncio.sleep(1)
        cur = await prov.last_assistant_text(page)
        if not cur or cur == before:
            continue
        if cur != last:
            d, rd.sent_text = delta(cur, rd.sent_text)
            if d:
                yield StreamEvent("text", d)
            last, stable = cur, 0
        else:
            stable += 1
            if stable >= max(3, prov.quiet_seconds) and not await prov.is_generating(page):
                break
    rd.text = last


async def _safe_composer_text(prov: Provider, composer: Any) -> str:
    try:
        return (await prov.composer_text(composer)).strip()
    except Exception:
        return ""


async def wait_started(
    settings: dict[str, Any],
    prov: Provider,
    page: Page,
    cap: StreamCapture,
    composer: Any,
    prompt: str,
    before_dom: str,
    tl: diagnostics.Timeline | None = None,
) -> bool | str:
    """True = stream captured; "dom" = prompt sent but no matching traffic; False = not sent."""
    loop = asyncio.get_running_loop()
    t0 = loop.time()
    deadline = t0 + float(settings["send_timeout"])
    url0 = page.url
    resends, retyped, next_check = 0, False, t0 + 1.5
    verified_early_start = False
    while loop.time() < deadline:
        if not cap.started.is_set():
            try:
                await asyncio.wait_for(cap.started.wait(), 0.25)
            except asyncio.TimeoutError:
                pass
        else:
            await asyncio.sleep(0.25)
        if cap.started.is_set():
            if not await _safe_composer_text(prov, composer):
                return True
            if not verified_early_start:
                # A long-poll (e.g. ChatGPT conversation/updates) can fire before the prompt leaves the box.
                # Give the page ~1.5s to clear the composer; if text stays, treat it as not sent and retry.
                clear_by = min(deadline, loop.time() + 1.5)
                while await _safe_composer_text(prov, composer) and loop.time() < clear_by:
                    await asyncio.sleep(0.25)
                if not await _safe_composer_text(prov, composer):
                    return True
                verified_early_start = True
                if tl:
                    tl.add("send check: capture started while composer still holds text", capture_url=cap.url)
        if loop.time() < next_check:
            continue
        next_check = loop.time() + 2.0
        try:
            if await _safe_composer_text(prov, composer):
                if resends < 4:
                    resends += 1
                    if tl:
                        tl.add("send retry: text still in the composer", attempt=resends)
                    if not await prov.click_send(page):
                        await composer.focus()
                        await page.keyboard.press("Enter")
            elif (
                not retyped
                and loop.time() - t0 >= 2.5
                and page.url == url0
                and not await prov.is_generating(page)
                and await prov.last_assistant_text(page) in ("", before_dom)
            ):
                retyped = True
                if tl:
                    tl.add("send retry: composer empty, no reaction; typing again")
                await prov.submit(page, prompt, composer)
        except Exception:
            pass
    if not await _safe_composer_text(prov, composer):
        if await prov.is_generating(page) or (await prov.last_assistant_text(page)) not in ("", before_dom):
            return "dom"
    return False


async def raise_http_error(
    prov: Provider, page: Page, cap: StreamCapture, parser_error: str | None, state: dict[str, Any], account: str
) -> None:
    """Turn an HTTP error or a parser-reported error on the answer stream into the right exception."""
    status = cap.status or 0
    snippet = (parser_error or cap.body_text[:400]).strip().replace("\n", " ")
    if status in (401, 403):
        logged = await safe_check_login(prov, page)
        if logged is False:
            if state.get("mode") == "login":
                raise NotLoggedIn(f"{prov.name}:{account}", snippet[:200])
            raise ResponseError(
                f"{prov.title} refused an anonymous request ({status}); try `chatmux login {prov.name}`. {snippet}",
                status,
            )
    limit = await prov.detect_limit(page)
    if status == 429 or limit or health.limit_snippet(snippet):
        detail = limit[0] if limit else snippet
        reset = (limit[1] if limit else None) or health.parse_reset_time(snippet)
        raise UsageLimit(f"{prov.name}:{account}", detail, reset)
    raise ResponseError(f"{prov.title} error (HTTP {status or '?'}): {snippet}", status or None)


async def get_conversation_id(prov: Provider, page: Page, fallback: str | None) -> str | None:
    """Read a conversation id from the URL when supported; briefly allow SPA URL updates."""
    if not prov.conversation_url_regex:
        return fallback
    for _ in range(10):
        cid = prov.conversation_id_from_url(page.url)
        if cid:
            return cid
        await asyncio.sleep(0.1)
    return fallback


async def collect_media(prov: Provider, page: Page, found: list[Media], mode: str) -> list[Media]:
    """Wait (bounded) for generated images/videos to appear in the answer."""
    loop = asyncio.get_running_loop()
    deadline = loop.time() + (900 if mode == "video" else 240 if mode == "image" else 5)
    grace = 20.0
    idle_since: float | None = None
    media = list(found)
    seen_urls = {x.url for x in media}
    want_kind = "video" if mode == "video" else "image" if mode == "image" else None
    while True:
        for m in await prov.collect_media(page):
            if m.url not in seen_urls:
                seen_urls.add(m.url)
                media.append(m)
        have = [m for m in media if want_kind is None or m.kind == want_kind]
        generating = await prov.is_generating(page)
        if generating:
            idle_since = None
        elif idle_since is None:
            idle_since = loop.time()
        if (have and not generating) or loop.time() > deadline:
            return media
        if idle_since is not None and loop.time() - idle_since > grace:
            return media
        await asyncio.sleep(3)


async def download_media(page: Page, media: list[Media], prefix: str) -> None:
    """Save each item under config.media_dir() and set ``m.path``; failures leave path None."""
    for i, m in enumerate(media):
        data, ctype = None, ""
        try:
            b64, ctype = await page.evaluate(
                """async (u) => {
                    const r = await fetch(u, {credentials: 'include'});
                    if (!r.ok) throw new Error('HTTP ' + r.status);
                    const b = new Uint8Array(await r.arrayBuffer());
                    let s = '';
                    for (let i = 0; i < b.length; i += 0x8000) s += String.fromCharCode.apply(null, b.subarray(i, i + 0x8000));
                    return [btoa(s), r.headers.get('content-type') || ''];
                }""",
                m.url,
            )
            data = base64.b64decode(b64)
        except Exception:
            try:
                resp = await page.context.request.get(m.url, timeout=120000)
                if resp.ok:
                    data, ctype = await resp.body(), resp.headers.get("content-type", "")
            except Exception:
                pass
        if not data:
            continue
        ext = mimetypes.guess_extension((ctype or "").split(";")[0].strip()) or (".mp4" if m.kind == "video" else ".png")
        path = config.media_dir() / f"{prefix}-{i + 1}{ext}"
        path.write_bytes(data)
        m.path = str(path)
