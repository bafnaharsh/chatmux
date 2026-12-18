"""Menu discovery, option matching, and per-page observation context for provider adapters."""

from __future__ import annotations

import re
import time
import weakref
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Sequence

from playwright.async_api import Locator, Page

from .. import catalog
from ..diagnostics import logger as diag_logger
from ..types import AskOptions
from . import dom

if TYPE_CHECKING:
    from .base import Provider

THINKING_LEVELS = ("off", "low", "medium", "high", "max")


def _asyncio():
    from . import base as _base

    return _base.asyncio


@dataclass
class ObservationContext:
    """Per-page notes of what menus/toggles showed and what was picked during one ask."""

    groups: dict[str, list[dict[str, Any]]] = field(default_factory=dict)
    picks: list[dict[str, Any]] = field(default_factory=list)
    miss: dict[str, Any] | None = None
    last_match: catalog.Match | None = None
    current_model: str | None = None
    dead: set[str] = field(default_factory=set)

    def pop_report(self) -> dict[str, Any]:
        out = {
            "groups": dict(self.groups),
            "picks": list(self.picks),
            "current_model": self.current_model,
        }
        self.groups.clear()
        self.picks.clear()
        self.miss = None
        self.last_match = None
        self.dead.clear()
        return out


class ObservationStore:
    """Holds an ``ObservationContext`` per page without storing state on singleton adapters."""

    def __init__(self) -> None:
        self._weak: weakref.WeakKeyDictionary[Any, ObservationContext] = weakref.WeakKeyDictionary()
        self._plain: dict[int, ObservationContext] = {}

    def get(self, page: Any) -> ObservationContext:
        try:
            ctx = self._weak.get(page)
            if ctx is None:
                ctx = ObservationContext()
                self._weak[page] = ctx
            return ctx
        except TypeError:  # test doubles that are not weakly referenceable
            return self._plain.setdefault(id(page), ObservationContext())


def observed(provider: Provider, page: Page) -> ObservationContext:
    store = provider.__dict__.get("_obs_store")
    if store is None:
        store = ObservationStore()
        provider.__dict__["_obs_store"] = store
    return store.get(page)


def pop_observations(provider: Provider, page: Page) -> dict[str, Any]:
    return observed(provider, page).pop_report()


def wants(provider: Provider, kind: str, name: str) -> list[str]:
    key = name.lower()
    out = list(catalog.overrides(provider.name).get(f"{kind}:{key}", []))
    if kind == "mode":
        out += [*provider.mode_items.get(key, ()), *catalog.MODE_WORDS.get(key, ())]
    elif kind == "thinking":
        out += list(provider.thinking_items.get(key, ()))
    else:
        out.append(name)
    return list(dict.fromkeys(w for w in out if w))


def toggle_wants(provider: Provider, level: str) -> list[str]:
    return list(dict.fromkeys([
        *catalog.overrides(provider.name).get(f"thinking:{level.lower()}", []),
        *provider.thinking_toggle,
    ]))


def group_of(provider: Provider, openers: Sequence[str]) -> str | None:
    if tuple(openers) == tuple(provider.model_menu_openers):
        return "models"
    if tuple(openers) == tuple(provider.tools_menu_openers):
        return "tools"
    return None


def resolve_openers(provider: Provider, group: str | None, openers: Sequence[str]) -> list[str]:
    if group is None:
        return list(openers)
    return list(dict.fromkeys([
        *[s for s in catalog.overrides(provider.name).get(f"opener:{group}", []) if not catalog._stale_opener(s)],
        *catalog.learned_openers(provider.name, group),
        *openers,
    ]))


async def wait_menu(provider: Provider, page: Page, timeout: float = 4.0) -> bool:
    aio = _asyncio()
    items = page.locator(provider.menu_item_selectors)
    try:
        await items.first.wait_for(timeout=timeout * 1000)
    except Exception:
        return False
    last, stable = -1, 0
    for _ in range(15):
        n = await items.count()
        stable = stable + 1 if n == last else 0
        if stable >= 2:
            break
        last = n
        # The menu locator is already attached and its count is stable enough for matching.
    return True


async def open_menu(
    provider: Provider, page: Page, openers: Sequence[str], timeout: float = 8.0, group: str | None = None
) -> bool:
    aio = _asyncio()
    group = group or provider._group_of(openers)
    sels = provider._openers(group, openers)
    ctx = observed(provider, page)
    if not sels or (group and group in ctx.dead):
        return False
    loop = aio.get_running_loop()
    deadline = loop.time() + timeout
    while True:
        for sel in sels:
            loc = page.locator(sel).first
            try:
                if not (await loc.count() and await loc.is_visible()):
                    continue
                await loc.click(timeout=4000)
                if await provider._wait_menu(page):
                    return True
            except Exception:
                continue
        if loop.time() > deadline:
            break
        await aio.sleep(0.15)
    if group and openers and await provider._discover_menu(page, group):
        return True
    if group:
        ctx.dead.add(group)
    return False


async def discover_menu(provider: Provider, page: Page, group: str) -> bool:
    try:
        hint = catalog.known_labels(provider.name, None, "models") if group == "models" else []
        cands = await page.evaluate(dom._DISCOVER_OPENERS, {"group": group, "hint": hint})
    except Exception:
        return False
    for c in cands or []:
        try:
            loc = page.locator(c["sel"]).first
            if not (await loc.count() and await loc.is_visible()):
                continue
            await loc.click(timeout=3000)
            if await provider._wait_menu(page, timeout=2.5):
                catalog.learn_opener(provider.name, group, c["sel"])
                diag_logger().warning(
                    "%s: %s menu found by scanning the page: %s (adapter selectors no longer match)",
                    provider.name, group, c["sel"],
                )
                return True
            await page.keyboard.press("Escape")
        except Exception:
            continue
    return False


async def menu_items(provider: Provider, page: Page, include_disabled: bool = True) -> list[catalog.Entry]:
    items = page.locator(provider.menu_item_selectors)
    try:
        infos = await items.evaluate_all(dom._MENU_INFO)
    except Exception:
        return []
    out = []
    for i, info in enumerate(infos):
        raw = info.get("text") or ""
        label = catalog.label_of(raw)
        if not label:
            continue
        available = not info.get("disabled")
        if not available and not include_disabled:
            continue
        submenu = bool(info.get("submenu")) or (bool(catalog.SUBMENU_RE.match(label)) and not info.get("checked"))
        out.append(catalog.Entry(
            label=label, text=re.sub(r"\s+", " ", raw).strip(), available=available,
            checked=bool(info.get("checked")), submenu=submenu, ref=items.nth(i),
        ))
    return out


async def expand_submenus(
    provider: Provider, page: Page, entries: list[catalog.Entry], limit: int = 3
) -> list[catalog.Entry]:
    aio = _asyncio()
    seen = {e.label for e in entries}
    out = list(entries)
    for sub in [e for e in entries if e.submenu][:limit]:
        try:
            await sub.ref.click(timeout=3000)
        except Exception:
            continue
        for e in await provider._menu_items(page):
            if e.label not in seen:
                e.via = sub.label
                seen.add(e.label)
                out.append(e)
    return out


def remember(provider: Provider, page: Page, group: str | None, entries: Sequence[catalog.Entry]) -> None:
    if group and entries:
        observed(provider, page).groups[group] = [e.as_dict() for e in entries if not e.submenu]


def note_pick(provider: Provider, page: Page, kind: str, requested: str, m: catalog.Match | None) -> None:
    observed(provider, page).picks.append({
        "kind": kind,
        "requested": requested,
        "picked": m.entry.label if m else None,
        **({"match": m.how} if m else {}),
        **({"also": m.others} if m and m.others else {}),
    })


async def choose_from_menu(
    provider: Provider,
    page: Page,
    openers: Sequence[str],
    wants_list: Sequence[str],
    *,
    substring: bool = True,
    kind: str = "",
    requested: str = "",
    picker: Any = None,
) -> str | None:
    aio = _asyncio()
    ctx = observed(provider, page)
    ctx.last_match = None
    if not await provider._open_menu(page, openers):
        ctx.miss = {"offered": [], "unavailable": None, "no_menu": True}
        return None
    group = provider._group_of(openers)

    def pick(entries: list[catalog.Entry]) -> catalog.Match | None:
        return picker(entries) if picker else catalog.best_match(wants_list, entries, substring)

    entries = await provider._menu_items(page)
    m = pick(entries)
    if (m is None or not m.entry.available) and any(e.submenu for e in entries):
        entries = await provider._expand_submenus(page, entries)
        m2 = pick(entries)
        m = m2 if m2 and (m is None or m2.entry.available) else m
    provider._remember(page, group, entries)
    if kind:
        provider._note_pick(page, kind, requested or (wants_list[0] if wants_list else ""), m if m and m.entry.available else None)
    if m is None or not m.entry.available:
        ctx.miss = {
            "offered": [e.label for e in entries if e.available and not e.submenu],
            "unavailable": m.entry.label if m else None,
        }
        await page.keyboard.press("Escape")
        return None
    try:
        if not m.entry.checked:
            await m.entry.ref.click(timeout=4000)
        else:
            await page.keyboard.press("Escape")
    except Exception:
        await page.keyboard.press("Escape")
        return None
    await provider.dismiss_popups(page)
    ctx.last_match = m
    return m.entry.label


async def set_toggle(
    provider: Provider, page: Page, openers: Sequence[str], wants_list: Sequence[str], on: bool
) -> bool | None:
    aio = _asyncio()
    if not await provider._open_menu(page, openers):
        return None
    entries = await provider._menu_items(page)
    provider._remember(page, provider._group_of(openers), entries)
    m = catalog.best_match(wants_list, entries, substring=False, only_available=True)
    if m is None:
        await page.keyboard.press("Escape")
        return None
    if m.entry.checked != on:
        try:
            await m.entry.ref.click(timeout=4000)
        except Exception:
            await page.keyboard.press("Escape")
            return None
    await page.keyboard.press("Escape")
    return True


async def composer_buttons(page: Page) -> list[catalog.Entry]:
    loc = page.locator("button:visible, [role='button']:visible")
    try:
        infos = await loc.evaluate_all(dom._COMPOSER_BUTTONS)
    except Exception:
        return []
    out = []
    for i, info in enumerate(infos):
        if info.get("near") and info.get("label"):
            out.append(catalog.Entry(
                label=info["label"], text=info["label"], checked=bool(info.get("pressed")), ref=loc.nth(i),
            ))
    return out


async def has_state(loc: Locator) -> bool:
    try:
        return await loc.evaluate(dom._TOGGLE_STATE) is not None
    except Exception:
        return False


def _text_button_locator(page: Page, text: str) -> Locator:
    base_loc = page.locator("button:visible, [role='button']:visible")
    if hasattr(base_loc, "filter"):
        return base_loc.filter(has_text=text).first
    escaped = text.replace("\\", "\\\\").replace('"', '\\"')
    return page.locator(f'button:has-text("{escaped}"):visible, [role="button"]:has-text("{escaped}"):visible').first


async def click_toggle_button(provider: Provider, page: Page, texts: Sequence[str], on: bool = True) -> bool | None:
    aio = _asyncio()
    ctx = observed(provider, page)
    ctx.last_match = None
    buttons = await provider._composer_buttons(page)
    provider._remember(page, "toggles", buttons)
    m = catalog.best_match(texts, buttons, substring=False) if buttons else None
    if m is not None:
        try:
            if m.entry.checked != on or not await provider._has_state(m.entry.ref):
                await m.entry.ref.click(timeout=3000)
            ctx.last_match = m
            return True
        except Exception:
            pass
    for text in texts:
        loc = _text_button_locator(page, text)
        try:
            if not await loc.count():
                continue
            state = await loc.evaluate(dom._TOGGLE_STATE)
            if state is None or (state == "true") != on:
                await loc.click(timeout=3000)
            return True
        except Exception:
            continue
    return None


def miss_warning(provider: Provider, page: Page, what: str, fallback: str) -> str:
    miss = observed(provider, page).miss or {}
    if miss.get("unavailable"):
        return f"{provider.title}: {what} matches {miss['unavailable']!r}, which needs a login or a paid plan here; {fallback}"
    offered = miss.get("offered") or []
    text = f"{provider.title}: {what} not found"
    if offered:
        shown = ", ".join(offered[:12]) + (" ..." if len(offered) > 12 else "")
        text += f" (the menu offers: {shown})"
    elif miss.get("no_menu"):
        text += " (its menu did not open: logged out, or the page changed)"
    return f"{text}; {fallback}"


async def choose_model(provider: Provider, page: Page, model: str, warnings: list[str]) -> str | None:
    label = await provider.choose_from_menu(
        page, provider.model_menu_openers, provider.wants("model", model), kind="model", requested=model
    )
    m = observed(provider, page).last_match
    if label is None:
        gone = catalog.removed_since(provider.name, model)
        when = f" It was removed from the menu on {time.strftime('%Y-%m-%d', time.localtime(gone))}." if gone else ""
        warnings.append(provider._miss(page, f"model {model!r}", f"using the site's default.{when}"))
    elif m is not None and m.is_close:
        warnings.append(
            f"{provider.title}: model {model!r} -> picked {label!r} (closest match"
            + (f"; also close: {', '.join(m.others)}" if m.others else "") + ")."
        )
    return label


async def choose_thinking(provider: Provider, page: Page, level: str, warnings: list[str]) -> str | None:
    hints = provider.wants("thinking", level)
    label = await provider.choose_from_menu(
        page, provider.model_menu_openers, hints, kind="thinking", requested=level,
        picker=lambda entries: catalog.pick_thinking(level, entries, hints),
    )
    ctx = observed(provider, page)
    m = ctx.last_match
    if label is None and await provider.click_toggle_button(page, hints, on=(level != "off")):
        m = ctx.last_match
        label = m.entry.label if m else level
        provider._note_pick(page, "thinking", level, m)
    if label is None:
        warnings.append(provider._miss(page, f"thinking={level!r}", "ignored (unsupported here, or needs a login / plan)."))
    elif m is not None and m.how == "tier":
        warnings.append(f"{provider.title}: no {level!r} thinking entry; picked the closest, {label!r}.")
    return label


async def choose_mode(provider: Provider, page: Page, mode: str, warnings: list[str]) -> str | None:
    wants_list = provider.wants("mode", mode)
    label = await provider.choose_from_menu(
        page, provider.tools_menu_openers, wants_list, substring=False, kind="mode", requested=mode
    )
    if label is None and await provider.click_toggle_button(page, wants_list, True):
        m = observed(provider, page).last_match
        label = m.entry.label if m else mode
        provider._note_pick(page, "mode", mode, m)
    if label is None:
        warnings.append(provider._miss(page, f"mode {mode!r}", "sent as a normal chat (logged out, or not offered)."))
    return label


async def apply_tools(provider: Provider, page: Page, opts: AskOptions, warnings: list[str]) -> None:
    for tool in opts.tools or ():
        wants_list = provider.wants("tool", tool)
        label = None
        on_composer = catalog.best_match(wants_list, await provider._composer_buttons(page), substring=False)
        if on_composer is None and (provider.tools_menu_openers or provider._openers("tools", ())):
            label = await provider.choose_from_menu(
                page, provider.tools_menu_openers, wants_list, substring=False, kind="tool", requested=tool
            )
        if label is None and await provider.click_toggle_button(page, wants_list, True):
            m = observed(provider, page).last_match
            label = m.entry.label if m else tool
            provider._note_pick(page, "tool", tool, m)
        if label is None:
            buttons = [b.label for b in await provider._composer_buttons(page)]
            ctx = observed(provider, page)
            miss = ctx.miss or {}
            offered = list(dict.fromkeys([*(miss.get("offered") or []), *buttons]))
            ctx.miss = {**miss, "offered": offered}
            warnings.append(provider._miss(page, f"tool {tool!r}", "not switched on."))


async def list_options(provider: Provider, page: Page) -> dict[str, Any]:
    aio = _asyncio()
    groups: dict[str, list[dict[str, Any]]] = {}
    current = await provider._current_model(page)
    for group, openers in (("models", provider.model_menu_openers), ("tools", provider.tools_menu_openers)):
        if not provider._openers(group, openers):
            continue
        if await provider._open_menu(page, openers, group=group):
            entries = await provider._expand_submenus(page, await provider._menu_items(page))
            groups[group] = [e.as_dict() for e in entries if not e.submenu]
            for _ in range(2):
                await page.keyboard.press("Escape")
            await aio.sleep(0.3)
    toggles = [b.as_dict() for b in await provider._composer_buttons(page)]
    if toggles:
        groups["toggles"] = toggles
    return {"groups": groups, "current_model": current}


async def current_model(provider: Provider, page: Page) -> str | None:
    for sel in provider._openers("models", provider.model_menu_openers):
        loc = page.locator(sel).first
        try:
            if await loc.count() and await loc.is_visible():
                text = catalog.label_of(await loc.inner_text(timeout=2000))
                return text or None
        except Exception:
            continue
    return None


async def apply_options(provider: Provider, page: Page, opts: AskOptions, warnings: list[str]) -> str | None:
    chosen = None
    if opts.model:
        chosen = await provider.choose_model(page, opts.model, warnings)
    if opts.thinking and not opts.model:
        chosen = await provider.choose_thinking(page, opts.thinking, warnings) or chosen
    mode = (opts.mode or "chat").lower()
    if mode != "chat":
        await provider.choose_mode(page, mode, warnings)
    await provider.apply_tools(page, opts, warnings)
    return chosen
