"""Account setup, login/logout, options discovery, recovery, and traffic capture operations."""

from __future__ import annotations

import asyncio
import json
import re
import time
from pathlib import Path
from typing import Any, Awaitable, Callable

from playwright.async_api import Page

from . import catalog, config, diagnostics, history as historymod
from .errors import ProviderNotSetUp, ResponseError
from .providers import Provider
from .runner import attach_diagnostics, download_media, safe_check_login, verify_reopened
from .slots import DEFAULT, accepts_conversation_id
from .types import ChatResult

Notify = Callable[[str], None]


async def wait_window(
    page: Page,
    timeout: float,
    user_done: asyncio.Future | None = None,
    *,
    poll: float = 0.5,
    on_tick: Callable[[], Awaitable[bool]] | None = None,
) -> bool:
    """Wait until ``timeout``, window close, ``user_done``, or ``on_tick()`` returns True.

    Returns whether the human confirmed completion (closed the window or resolved ``user_done``).
    """
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    while loop.time() < deadline:
        if page.is_closed():
            return True
        if on_tick is not None and await on_tick():
            return False
        if user_done is not None and user_done.done():
            return True
        await asyncio.sleep(poll)
    return False


async def login(
    llm: Any,
    target: str,
    timeout: float = 600,
    user_done: asyncio.Future | None = None,
    notify: Notify | None = None,
) -> bool:
    """Open a visible window on the provider's login page and wait until logged in."""
    prov, account = llm.resolve(target)
    account = account or DEFAULT
    notify = notify or (lambda _m: None)
    page = await llm.browser.new_window(prov.login_url, visible=True, provider=prov.name, account=account)
    notify(f"A browser window is open at {prov.login_url}. Log in to {prov.title} ({prov.name}:{account}) there.")
    logged: bool | None = None

    async def check_tick() -> bool:
        nonlocal logged
        logged = await safe_check_login(prov, page)
        return bool(logged)

    confirmed = False
    try:
        confirmed = await wait_window(page, timeout, user_done, poll=2.0, on_tick=check_tick)
        if not logged and not page.is_closed():
            try:
                if not prov.owns_url(page.url):
                    await page.goto(prov.home_url, wait_until="domcontentloaded")
                    await asyncio.sleep(2)
                logged = await safe_check_login(prov, page)
            except Exception:
                pass
    finally:
        if not page.is_closed():
            await page.close()
    if not logged and confirmed and logged is not False:
        logged = await llm.check_login(f"{prov.name}:{account}", require_setup=False)
        if logged is None:
            logged = True
    if logged:
        config.set_account_state(prov.name, account, "login")
        _, lock, flock = await llm._acquire(prov, [account])
        try:
            await llm.browser.save_account(prov.name, account)
            slot = llm._slots.get(f"{prov.name}:{account}")
            if slot and not slot.page.is_closed():
                try:
                    await slot.page.reload(wait_until="domcontentloaded")
                except Exception:
                    pass
        finally:
            flock.release()
            lock.release()
    return bool(logged)


async def check_login(llm: Any, target: str, require_setup: bool = True) -> bool | None:
    """Whether the account's working tab is logged in: True/False, or None when it can't be told."""
    prov, account = llm.resolve(target)
    account = account or DEFAULT
    if require_setup and not config.account_state(prov.name, account):
        raise ProviderNotSetUp(f"{prov.name}:{account}", prov.supports_anonymous)
    account, lock, flock = await llm._acquire(prov, [account])
    try:
        slot = await llm._slot(prov, account)
        if not prov.owns_url(slot.page.url):
            await llm._goto(slot.page, prov.home_url)
        try:
            await prov.wait_ready(slot.page, timeout=15)
        except Exception:
            pass
        return await safe_check_login(prov, slot.page)
    finally:
        flock.release()
        lock.release()


async def logout(llm: Any, target: str) -> None:
    """Forget an account: clears its cookies/storage (default account) or deletes its isolated session."""
    prov, account = llm.resolve(target)
    account = account or DEFAULT
    key = f"{prov.name}:{account}"
    _, lock, flock = await llm._acquire(prov, [account])
    try:
        slot = llm._slots.pop(key, None)
        if slot:
            await llm._drop_slot(slot)
        if account == DEFAULT:
            ctx = await llm.browser.context()
            await ctx.clear_cookies(domain=re.compile(prov.cookie_domain_regex))
            temp = None
            if slot and not slot.page.is_closed():
                page = slot.page
            else:
                page = temp = await ctx.new_page()
            try:
                cdp = await ctx.new_cdp_session(page)
                try:
                    for origin in prov.origins:
                        await cdp.send("Storage.clearDataForOrigin", {"origin": origin, "storageTypes": "all"})
                finally:
                    try:
                        await cdp.detach()
                    except Exception:
                        pass
                if temp is None:
                    try:
                        await page.goto("about:blank")
                    except Exception:
                        pass
            finally:
                if temp is not None:
                    try:
                        await temp.close()
                    except Exception:
                        pass
        else:
            await llm.browser.drop_account(prov.name, account)
        config.set_account_state(prov.name, account, None)
    finally:
        flock.release()
        lock.release()


async def open_window(llm: Any, target: str, user_done: asyncio.Future, timeout: float = 3600) -> None:
    """Show the provider in a visible window (change model/settings, pass a captcha, ...)."""
    prov, account = llm.resolve(target)
    account = account or DEFAULT
    page = await llm.browser.new_window(prov.home_url, visible=True, provider=prov.name, account=account)
    try:
        await wait_window(page, timeout, user_done, poll=0.5)
    finally:
        if not page.is_closed():
            await page.close()
        await llm.browser.save_account(prov.name, account)


def options_view(
    prov: Provider,
    account: str,
    groups: dict[str, list[dict[str, Any]]],
    current: str | None,
    changes: dict[str, list[str]],
    scanned_at: float | None,
    cached: bool = False,
) -> dict[str, Any]:
    def labels(group: str) -> list[str]:
        return [i["label"] + ("" if i.get("available", True) else " (unavailable)") for i in groups.get(group) or []]

    return {
        "target": f"{prov.name}:{account}",
        "modes": list(prov.modes),
        "thinking_levels": list(catalog.THINKING_LEVELS) if (
            prov.thinking_items or prov.thinking_toggle or groups.get("models")
        ) else None,
        "models": labels("models"),
        "tools": labels("tools"),
        "toggles": labels("toggles"),
        "current_model": current,
        "details": groups,
        **catalog.preview(prov, groups),
        "changes": changes,
        "overrides": catalog.overrides(prov.name),
        "scanned_at": scanned_at,
        "cached": cached,
    }


async def list_options(llm: Any, target: str, cached: bool = False) -> dict[str, Any]:
    """What the provider's UI offers this account (live scan or cached catalog view)."""
    if cached:
        prov, account = llm.resolve(target)
        if not account:
            scanned = catalog.load(prov.name).get("accounts") or {}
            account = next((a for a in [DEFAULT, *config.accounts_for(prov.name), *scanned] if a in scanned), DEFAULT)
        view = catalog.account_view(prov.name, account)
        groups = {g: v.get("items") or [] for g, v in (view.get("groups") or {}).items()}
        stamps = [v.get("scanned_at") or v.get("seen_at") for v in (view.get("groups") or {}).values()]
        return options_view(
            prov, account, groups, view.get("current_model"), {"added": [], "removed": []},
            max([s for s in stamps if s], default=None), cached=True,
        )
    prov, account = await llm._pick_setup(target)
    account, lock, flock = await llm._acquire(prov, [account])
    try:
        slot = await llm._slot(prov, account)
        slot.dirty = True
        await llm._goto(slot.page, prov.home_url)
        await prov.wait_ready(slot.page)
        found = await prov.list_options(slot.page)
        prov.pop_observations(slot.page)
    except Exception as exc:
        await llm._diagnose_failure("list_options", prov, account, exc)
        raise
    finally:
        flock.release()
        lock.release()
    try:
        changes = catalog.observe(prov.name, account, found, complete=True)
    except Exception as exc:  # noqa: BLE001
        diagnostics.logger().warning("could not update the options catalog: %s", exc)
        changes = {"added": [], "removed": []}
    return options_view(prov, account, found.get("groups") or {}, found.get("current_model"), changes, time.time())


async def recover(
    llm: Any, target: str, conversation_id: str, wait: float = 900, save_media: bool = True
) -> ChatResult:
    """Read the latest answer of a conversation from the page, without sending anything."""
    prov, account = llm.resolve(target)
    if account is None:
        owner = config.conversation_owner(conversation_id)
        account = owner["account"] if owner and owner.get("provider") == prov.name else DEFAULT
    state = config.account_state(prov.name, account)
    if not state:
        raise ProviderNotSetUp(f"{prov.name}:{account}", prov.supports_anonymous)
    account, lock, flock = await llm._acquire(prov, [account])
    try:
        if accepts_conversation_id(llm._slot):
            slot = await llm._slot(prov, account, conversation_id=conversation_id)
        else:
            slot = await llm._slot(prov, account)
        page = slot.page
        reopen = conversation_id not in page.url
        if reopen:
            await llm._goto(page, prov.conversation_url(conversation_id))
        slot.dirty = True
        await prov.wait_ready(page)
        if reopen:
            verify_reopened(prov, page, conversation_id, state, for_recover=True)
        loop = asyncio.get_running_loop()
        deadline = loop.time() + wait
        while await prov.is_generating(page) and loop.time() < deadline:
            await asyncio.sleep(3)
            config.touch_browser_state()
        text = ""
        media = []
        for _ in range(10):
            text = await prov.last_assistant_text(page)
            media = await prov.collect_media(page)
            if text or media:
                break
            await asyncio.sleep(1)
        if not text and not media:
            raise ResponseError(f"No answer found in {prov.title} conversation {conversation_id}.")
        if save_media and media:
            await download_media(page, media, prefix=f"{prov.name}-{int(time.time())}")
        slot.conversation, slot.conversation_url = conversation_id, page.url
        if historymod.enabled(llm.settings):
            llm._history("finish", conversation_id, f"{prov.name}:{account}", text, [m.path for m in media if m.path])
        return ChatResult(
            provider=prov.name, account=account, text=text, conversation_id=conversation_id, url=page.url,
            media=media, source="dom",
            warnings=["Recovered from the page: formatting may differ slightly from the streamed answer."],
        )
    except Exception as exc:
        await llm._diagnose_failure("recover", prov, account, exc, note=f"conversation {conversation_id}")
        raise
    finally:
        flock.release()
        lock.release()
        config.touch_browser_state()


async def diagnose_failure(
    llm: Any, op: str, prov: Provider, account: str, exc: BaseException, note: str = ""
) -> None:
    """Save a diagnostics bundle for a failure outside ask (tab state as it is now)."""
    diagnostics.logger().warning("%s failed on %s:%s: %s: %s", op, prov.name, account, type(exc).__name__, str(exc)[:300])
    tl = diagnostics.Timeline(op)
    slot = llm._slots.get(f"{prov.name}:{account}")
    if slot is not None:
        tl.page, tl.tap = slot.page, slot.tap
    tl.add("error", type=type(exc).__name__, message=str(exc))
    await attach_diagnostics(llm.settings, prov, account, exc, tl, note=note)


async def capture(
    llm: Any, target: str, out_path: Path, user_done: asyncio.Future, notify: Notify | None = None
) -> int:
    """Record the provider's API traffic (non-GET XHR/fetch + WebSocket frames) to JSONL while you chat."""
    prov, account = llm.resolve(target)
    account = account or DEFAULT
    page = await llm.browser.new_window(prov.home_url, visible=True, provider=prov.name, account=account)
    cdp = None
    out = None
    tasks: set[asyncio.Task[None]] = set()
    count = 0
    try:
        cdp = await page.context.new_cdp_session(page)
        records: dict[str, dict[str, Any]] = {}
        ws_urls: dict[str, str] = {}
        out = out_path.open("a", encoding="utf-8")

        def write(rec: dict[str, Any]) -> None:
            nonlocal count
            out.write(json.dumps(rec) + "\n")
            out.flush()
            count += 1
            if notify:
                notify(f"  {rec.get('method', 'WS')} {rec.get('status', '')} {str(rec.get('url'))[:110]}")

        def on_request(p: dict[str, Any]) -> None:
            req = p.get("request", {})
            if p.get("type") not in ("XHR", "Fetch", "EventSource", "Other", "Ping"):
                return
            if req.get("method") == "GET" and p.get("type") != "EventSource":
                return
            records[p["requestId"]] = {
                "time": time.time(), "type": p.get("type"), "method": req.get("method"),
                "url": req.get("url"), "request_body": (req.get("postData") or "")[:8000],
            }

        def on_response(p: dict[str, Any]) -> None:
            rec = records.get(p.get("requestId", ""))
            if rec:
                rec["status"] = p["response"].get("status")
                rec["mime"] = p["response"].get("mimeType")

        async def finish(rid: str) -> None:
            rec = records.pop(rid, None)
            if not rec or cdp is None:
                return
            try:
                body = await cdp.send("Network.getResponseBody", {"requestId": rid})
                rec["response_body"] = body.get("body", "")[:30000]
            except Exception as exc:  # noqa: BLE001
                rec["response_body"] = f"<unavailable: {exc}>"
            write(rec)

        def on_finished(p: dict[str, Any]) -> None:
            t = asyncio.ensure_future(finish(p["requestId"]))
            tasks.add(t)
            t.add_done_callback(tasks.discard)

        cdp.on("Network.requestWillBeSent", on_request)
        cdp.on("Network.responseReceived", on_response)
        cdp.on("Network.loadingFinished", on_finished)
        cdp.on("Network.webSocketCreated", lambda p: ws_urls.__setitem__(p["requestId"], p.get("url", "")))
        cdp.on("Network.webSocketFrameReceived", lambda p: write(
            {"time": time.time(), "type": "WebSocket", "url": ws_urls.get(p["requestId"], ""),
             "frame": (p.get("response") or {}).get("payloadData", "")[:8000]}))
        await cdp.send("Network.enable", {"maxTotalBufferSize": 64 * 1024 * 1024})
        while not page.is_closed() and not user_done.done():
            await asyncio.sleep(0.5)
        await asyncio.sleep(1)
    finally:
        for t in list(tasks):
            if not t.done():
                t.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        if out is not None:
            out.close()
        if cdp is not None:
            try:
                await cdp.detach()
            except Exception:
                pass
        if not page.is_closed():
            try:
                await page.close()
            except Exception:
                pass
    return count
