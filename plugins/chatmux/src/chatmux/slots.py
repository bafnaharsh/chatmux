"""Worker tab slots, per-account locking, prewarming, and SPA navigation."""

from __future__ import annotations

import asyncio
import inspect
import re
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlparse

from filelock import FileLock, Timeout
from playwright.async_api import Error as PlaywrightError
from playwright.async_api import Page
from playwright.async_api import TimeoutError as PlaywrightTimeout

from . import config, diagnostics
from .browser import BrowserManager
from .errors import BrowserError, ChatMuxError
from .providers import Provider
from .tap import NetworkTap
from .types import AskOptions

DEFAULT = config.DEFAULT_ACCOUNT


def norm_url(url: str) -> str:
    """Comparison key for "is this tab at that URL": drops the #fragment and a trailing slash. The query is
    kept, since it can carry new-chat options (e.g. ChatGPT's ?model= / ?temporary-chat=)."""
    return url.split("#", 1)[0].rstrip("/")


def accepts_conversation_id(fn: Any) -> bool:
    """Whether ``fn`` accepts a ``conversation_id`` argument (keeps 2-arg test monkeypatches working)."""
    try:
        params = inspect.signature(fn).parameters
    except (ValueError, TypeError):
        return False
    return "conversation_id" in params or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())


@dataclass
class Slot:
    """One account's worker tab.

    One slot per "provider:account" per ChatMux instance, created by ensure_slot(). Asks, recover and
    list_options drive it while holding the account's locks (acquire). ``page`` and ``tap`` always
    belong together: use_spare swaps both pairs at once. A slot whose ``generation`` differs from
    BrowserManager.generation (the browser was reconnected or restarted) holds dead handles and is
    rebuilt by ensure_slot().
    """

    provider: Provider
    account: str
    page: Page
    tap: NetworkTap  # CDP network tap of ``page``: the answer stream is read from it
    generation: int
    conversation: str | None = None  # conversation the tab is showing, and its URL at that time
    conversation_url: str | None = None
    # the tab was changed (prompt typed, options set) since it loaded a fresh chat, or must be reloaded (ensure_slot)
    dirty: bool = False
    # Prewarm: a second tab that already shows a fresh chat. A new-chat ask swaps to it, so the
    # conversation tab is left alone (logged-out follow-ups keep working) and no page load is waited on.
    # After a swap the old working tab becomes the spare, and the next prewarm navigates it to a fresh chat,
    # so only the latest conversation stays open.
    spare: Page | None = None
    spare_tap: NetworkTap | None = None
    spare_fresh: bool = False  # set by prewarm once the spare shows a ready new chat; cleared on swap
    pending: asyncio.Task | None = None  # the spare tab's background load


def file_lock(flocks: dict[str, FileLock], prov: Provider, account: str) -> FileLock:
    """The account's cross-process lock file (``locks/<provider>.<account>.lock``), one instance per file
    in this client. FileLock nests per instance (released when every acquire was released), while a
    second instance on the same file would not get it even in this process, so acquire and prewarm
    must share this one."""
    path = str(config.locks_dir() / f"{prov.name}.{account}.lock")
    flock = flocks.get(path)
    if flock is None:
        flock = flocks[path] = FileLock(path, thread_local=False)
    return flock


async def acquire(
    settings: dict[str, Any],
    locks: dict[str, asyncio.Lock],
    flocks: dict[str, FileLock],
    prov: Provider,
    candidates: list[str],
) -> tuple[str, asyncio.Lock, FileLock]:
    """Lock the first free account among ``candidates``, in order (in this process and across processes).

    Returns (account, asyncio lock, file lock); the caller must release both, in a finally. Several
    processes (CLI, MCP server, HTTP server, jobs) share one Chrome, and the file lock keeps them
    from driving the same account's tab at once. Polls every 0.4s while all candidates are busy.
    """
    loop = asyncio.get_running_loop()
    # long enough to outlast another holder's longest ask (research/video get 6x response_timeout)
    deadline = loop.time() + float(settings["response_timeout"]) * 6 + 120
    while True:
        for account in candidates:
            key = f"{prov.name}:{account}"
            lock = locks.setdefault(key, asyncio.Lock())
            if lock.locked():
                continue
            await lock.acquire()
            flock = file_lock(flocks, prov, account)
            try:
                # Non-blocking: never stall the event loop on another process. Succeeds (nested) while
                # only this process's prewarm holds it: an ask never waits for its own prewarm.
                flock.acquire(timeout=0)
                return account, lock, flock
            except Timeout:
                lock.release()
        if loop.time() > deadline:
            raise ChatMuxError(f"All {prov.name} accounts stayed busy; giving up.")
        await asyncio.sleep(0.4)


async def drop_slot(slot: Slot) -> None:
    """Stop using a slot: cancel its prewarm and detach both taps. Its tabs stay open (a later slot or
    process may adopt them, see free_page); the caller removes it from ``_slots``."""
    if slot.pending is not None and not slot.pending.done():
        slot.pending.cancel()
        # let it unwind first: it releases the account's file lock in a finally (see prewarm)
        await asyncio.wait([slot.pending], timeout=5)
    for t in (slot.tap, slot.spare_tap):
        if t is not None:
            await t.detach()


async def ensure_slot(
    llm: Any,
    prov: Provider,
    account: str,
    conversation_id: str | None = None,
    *,
    tap_cls: type[NetworkTap] = NetworkTap,
) -> Slot:
    """The account's working tab, created on first use. Connects to (or starts) the shared browser
    through BrowserManager as needed. A slot is rebuilt when its tab was closed or the browser was
    reconnected/restarted since (generation mismatch); its prewarm is then cancelled and taps detached."""
    key = f"{prov.name}:{account}"
    slot = llm._slots.get(key)
    if slot and slot.generation == llm.browser.generation and not slot.page.is_closed():
        return slot
    if slot:
        await llm._drop_slot(slot)
        llm._slots.pop(key, None)
    if accepts_conversation_id(llm._free_page):
        page = await llm._free_page(prov, account, conversation_id=conversation_id)
    else:
        page = await llm._free_page(prov, account)
    tap = tap_cls(page)
    await tap.attach(block_resources=bool(llm.settings.get("block_resources")))
    slot = Slot(prov, account, page, tap, llm.browser.generation)
    if prov.stream_kind == "ws" and prov.owns_url(page.url):
        # An adopted tab already has its WebSockets open, and the tap only knows sockets created after it
        # attached, so a ws capture could never match them. dirty makes the next new-chat ask navigate,
        # which reopens them under the tap. (A follow-up already shown in the tab is not reloaded: a
        # logged-out session could lose the conversation. Its answer may then be read from the page.)
        slot.dirty = True
    llm._slots[key] = slot
    return slot


async def free_page(
    browser: BrowserManager,
    slots: dict[str, Slot],
    prov: Provider,
    account: str,
    conversation_id: str | None = None,
) -> Page:
    """A tab of this account's context on the provider's site that no slot uses (one matching
    ``conversation_id`` first when given, else a fresh chat preferred), or a new window.

    Chrome outlives each process, so tabs left by earlier processes are still open and get reused here.
    ``taken`` only knows this process's slots; tabs another live process uses are not excluded (see
    the cross-process account lock in acquire, which another process's prewarm also holds while it
    navigates its spare tab).
    """
    ctx = await (browser.context() if account == DEFAULT else browser.account_context(prov.name, account))
    taken = {id(s.page) for s in slots.values()} | {id(s.spare) for s in slots.values() if s.spare}
    free = [p for p in ctx.pages if prov.owns_url(p.url) and id(p) not in taken and not p.is_closed()]
    free.sort(
        key=lambda p: (
            0 if (conversation_id and conversation_id in p.url) else 1,
            prov.conversation_id_from_url(p.url) is not None,
        )
    )
    if free:
        return free[0]
    return await browser.new_window(
        "about:blank", visible=browser.mode == "visible", provider=prov.name, account=account
    )


def prewarm_url(prov: Provider) -> str:
    """The URL a prewarmed spare tab loads: the new chat with default options."""
    return prov.new_chat_url(AskOptions())


async def use_spare(slot: Slot, url: str) -> None:
    """Swap to the prewarmed tab if it shows a fresh chat at ``url``.

    Only for new-chat asks. A spare tab, instead of re-navigating the working tab, keeps the tab that
    holds the latest conversation intact: logged-out ChatGPT/Gemini cannot reopen a conversation by
    URL, so a follow-up needs that tab. Measured on ChatGPT: a new chat took 3.2-3.4s with prewarm vs
    4.3-6.7s without. Does nothing (the caller then navigates the working tab) unless the spare is
    ready, still open, at ``url`` and not showing a conversation. A ``url`` other than the one the
    prewarm loads (e.g. ChatGPT's ?model= / ?temporary-chat=) returns at once, without waiting for it.
    """
    if slot.spare is None:
        return
    if norm_url(url) != norm_url(prewarm_url(slot.provider)):
        return  # the spare can never show this URL: don't wait for its prewarm
    if slot.pending is not None and not slot.pending.done():
        # still loading: finishing it is still quicker than a new load. shield: on timeout the prewarm
        # keeps going (only the wait is cancelled).
        try:
            await asyncio.wait_for(asyncio.shield(slot.pending), 20)
        except Exception:
            return
    spare = slot.spare
    if (
        not slot.spare_fresh
        or spare.is_closed()
        or norm_url(spare.url) != norm_url(url)  # e.g. the site redirected the spare elsewhere
        or slot.provider.conversation_id_from_url(spare.url)
    ):
        return
    # The old working tab (with the latest conversation) becomes the spare; the next prewarm reuses it.
    slot.page, slot.spare = spare, slot.page
    slot.tap, slot.spare_tap = slot.spare_tap, slot.tap  # type: ignore[assignment]
    slot.spare_fresh, slot.dirty = False, False
    slot.conversation = slot.conversation_url = None


async def prewarm(llm: Any, slot: Slot, *, tap_cls: type[NetworkTap] = NetworkTap) -> None:
    """Load a fresh chat in the account's spare tab (created on first use) in the background.

    Started by run_inner as a task (slot.pending) once the prompt has gone out; errors are logged at
    debug level and a failure just leaves ``spare_fresh`` False. It always loads ``prewarm_url`` (the
    default-options new chat), so a new-chat ask whose options change that URL won't use the spare
    (see use_spare).

    It may outlive the ask, so it holds the account's file lock while it navigates: otherwise another
    process could take the account and adopt this very tab (free_page) mid-navigation. The lock is the
    ask's own instance (file_lock), so taking it while this process's ask holds it just nests; if
    another process holds it, the prewarm is skipped (never waited for).
    """
    prov = slot.provider
    slot.spare_fresh = False
    flock = llm._file_lock(prov, slot.account)
    try:
        flock.acquire(timeout=0)  # non-blocking, like acquire
    except Timeout:
        return  # another process is using the account
    try:
        if slot.spare is None or slot.spare.is_closed():
            if slot.spare_tap is not None:
                await slot.spare_tap.detach()  # the closed spare's tap
            slot.spare = slot.spare_tap = None
            page = await llm._free_page(prov, slot.account)
            tap = tap_cls(page)
            await tap.attach(block_resources=bool(llm.settings.get("block_resources")))
            slot.spare, slot.spare_tap = page, tap
        await slot.spare.goto(prewarm_url(prov), wait_until="domcontentloaded", timeout=30000)
        await prov.wait_ready(slot.spare, timeout=30)
        slot.spare_fresh = True
    except Exception as exc:
        slot.spare_fresh = False
        diagnostics.logger().debug("prewarm failed for %s:%s: %r", prov.name, slot.account, exc)
    finally:
        flock.release()


async def is_fresh(slot: Slot, url: str) -> bool:
    """The tab already shows an untouched new chat at ``url`` (e.g. after a prewarm)."""
    page, prov = slot.page, slot.provider
    if slot.dirty or norm_url(page.url) != norm_url(url) or prov.conversation_id_from_url(page.url):
        return False
    try:
        return not await prov.last_assistant_text(page)
    except Exception:
        return False


async def goto(page: Page, url: str) -> None:
    """Navigate, tolerating what SPAs do. A load timeout is ignored (the caller's wait_ready decides
    whether the page is usable). A net::ERR_* abort is ignored unless the tab ends on an error page,
    which raises BrowserError "... is unreachable ..." (wording matched by record_failure, to cool
    down every account of the provider, and by diagnostics.classify)."""
    try:
        await page.goto(url, wait_until="domcontentloaded", timeout=60000)
    except PlaywrightTimeout:
        pass  # SPA may keep loading; wait_ready decides
    except PlaywrightError as exc:
        first = str(exc).splitlines()[0]
        m = re.search(r"net::(ERR_[A-Z_]+)", first)
        if not m:
            raise
        await asyncio.sleep(1.5)  # an SPA redirect can abort the first navigation yet load fine
        if page.url.startswith(("about:", "chrome-error:")) or "chrome-error" in page.url:
            raise BrowserError(f"{urlparse(url).netloc} is unreachable from this network ({m.group(1)}).") from None
