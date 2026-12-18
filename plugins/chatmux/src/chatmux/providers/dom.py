"""Shared DOM interaction helpers, selectors, and browser-side JS snippets for provider adapters."""

from __future__ import annotations

import mimetypes
import re
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any, Sequence

from playwright.async_api import Locator, Page

from ..errors import AttachmentError, BrowserError, NotLoggedIn

if TYPE_CHECKING:
    from .base import Provider

# Tried after a provider's own selectors, so a redesign doesn't immediately break sending.
GENERIC_COMPOSER_SELECTORS = (
    "textarea:visible",
    "[contenteditable='true'][role='textbox']:visible",
    "div[contenteditable='true']:visible",
)
# Checked after a provider's stop_selectors by is_generating (any visible match = still answering).
GENERIC_STOP_SELECTORS = (
    "button[aria-label*='Stop' i]:visible",
    "[data-testid*='stop-button' i]:visible",
    "button[data-test-id*='stop' i]:visible",
)
# Entries of an open menu / listbox (ARIA roles); adapters extend it for menus built from plain buttons.
MENU_ITEMS = (
    "[role='menuitem']:visible, [role='menuitemradio']:visible, [role='menuitemcheckbox']:visible, "
    "[role='option']:visible"
)


def _asyncio():
    # Look up via base.asyncio so test monkeypatches on base.asyncio apply to DOM waits too.
    from . import base as _base

    return _base.asyncio


def _same_text(a: str, b: str) -> bool:
    """Whether the composer holds the pasted prompt: editors re-flow whitespace and may trim, so compare
    without whitespace, on the first 40 characters and at least 90% of the length."""
    norm = lambda x: re.sub(r"\s+", "", x)  # noqa: E731
    na, nb = norm(a), norm(b)
    return bool(nb) and len(na) >= 0.9 * len(nb) and na[:40] == nb[:40]


# Shared JS snippet that locates the composer's enclosing form or ancestor wrapper (up to 6 levels,
# covering multi-wrapper composers such as Gemini's rich-textarea inside div.text-input-field).
_COMPOSER_REGION = (
    "const comp = document.querySelector('textarea, [contenteditable=true]');"
    "let region = comp ? (comp.closest('form') || comp) : null;"
    "for (let i = 0; region && i < 6 && !region.matches('form') && region.parentElement; i++) region = region.parentElement;"
)

# A synthetic paste: rich-text editors handle it like a real one, in one step for any length.
# Returns true even if the editor ignored it; fill_composer checks the result.
_PASTE = """(e, text) => {
    e.focus();
    const dt = new DataTransfer();
    dt.setData('text/plain', text);
    const ev = new ClipboardEvent('paste', {clipboardData: dt, bubbles: true, cancelable: true});
    e.dispatchEvent(ev);
    return true;
}"""

# Text length of the composer's form (or its 3rd ancestor): grows when a long paste becomes a
# "Pasted text" attachment chip next to the box instead of text inside it.
_CONTAINER_TEXT_LEN = """e => {
    const box = e.closest('form') || (e.parentElement && e.parentElement.parentElement && e.parentElement.parentElement.parentElement) || e;
    return (box.innerText || '').length;
}"""

# Per menu entry: text, checked state (aria-checked or aria-pressed), and whether it is unusable
# (disabled, or labelled "log in / sign in / upgrade to use").
_MENU_INFO = """els => els.map(e => ({
    text: e.innerText || e.getAttribute('aria-label') || '',
    checked: (e.getAttribute('aria-checked') ?? e.getAttribute('aria-pressed')) === 'true'
        || e.getAttribute('data-state') === 'checked',
    disabled: e.getAttribute('aria-disabled') === 'true' || e.disabled === true || e.hasAttribute('data-disabled')
        || /(log ?in|sign ?in|upgrade) to use/i.test(e.getAttribute('aria-label') || ''),
    submenu: ['menu', 'true', 'listbox', 'dialog'].includes(e.getAttribute('aria-haspopup') || ''),
}))"""

# Likely menu buttons when an adapter's opener selectors match nothing (a redesign): visible buttons that
# announce a popup, scored by their words and by sitting near the composer. Tools discovery requires the
# button to live inside the composer region so sidebar "More" buttons are never mistaken for tools menus.
# Selector building prefers data-testid or aria-label and never emits ephemeral #radix-... IDs.
_DISCOVER_OPENERS = (
    r"({group, hint}) => {"
    r"const vis = e => { const r = e.getBoundingClientRect(); return r.width > 0 && r.height > 0; };"
    + _COMPOSER_REGION
    + r"const words = group === 'models' ? /\b(model|mode|version)s?\b/i : /\b(tools?|add|attach|upload|plus|more)\b|\+/i;"
    r"const names = (hint || []).map(h => h.toLowerCase());"
    r"const out = [];"
    r"for (const e of document.querySelectorAll('button, [role=button], [role=combobox]')) {"
    r"if (!vis(e) || !(e.hasAttribute('aria-haspopup') || e.hasAttribute('aria-expanded'))) continue;"
    r"if (group === 'tools' && !(region && region.contains(e))) continue;"
    r"const al = e.getAttribute('aria-label') || '', tid = e.getAttribute('data-testid') || '';"
    r"const text = (e.innerText || '').trim();"
    r"let score = 0;"
    r"if (words.test(al + ' ' + tid + ' ' + text)) score += 2;"
    r"if (group === 'models' && names.includes(text.split('\n')[0].trim().toLowerCase())) score += 3;"
    r"if (score === 0) continue;"
    r"if (region && region.contains(e)) score += 1;"
    r"""const sel = tid ? `[data-testid="${CSS.escape(tid)}"]`"""
    r""" : al ? `${e.tagName.toLowerCase()}[aria-label="${al.replace(/"/g, '\\"')}"]`"""
    r""" : (e.id && !/^radix-/.test(e.id)) ? `#${CSS.escape(e.id)}` : null;"""
    r"if (sel) out.push({sel, score, text: text.slice(0, 60)});"
    r"}"
    r"return out.sort((a, b) => b.score - a.score).slice(0, 4);"
    r"}"
)

_ACTIVE_CLASS_RE = r"(?:^|[\s_-])(active|selected|checked)(?:$|[\s_-])"

# Buttons around the composer with a short label (tool toggles): label, pressed state, and whether the button
# sits in the composer's region. Send/stop/voice/attach/close/remove buttons are left out.
_COMPOSER_BUTTONS = (
    r"els => {"
    + _COMPOSER_REGION
    + r"const skip = /\b(send|stop|voice|dictat\w*|microphone|attach|upload|add files|close|remove)\b/i;"
    r"return els.map(e => {"
    r"const label = ((e.innerText || '').trim().split('\n')[0] || e.getAttribute('aria-label') || '').trim();"
    r"const st = e.getAttribute('aria-pressed') ?? e.getAttribute('aria-checked');"
    r"return {"
    r"label: label.length <= 40 && !skip.test(label + ' ' + (e.getAttribute('aria-label') || '')) ? label : '',"
    rf"pressed: st === 'true' || /{_ACTIVE_CLASS_RE}/i.test(e.className || ''),"
    r"near: !!(region && region.contains(e)),"
    r"};"
    r"});"
    r"}"
)

_TOGGLE_STATE = (
    "e => e.getAttribute('aria-pressed') ?? e.getAttribute('aria-checked') ?? "
    f"(/{_ACTIVE_CLASS_RE}/i.test(e.className || '') ? 'true' : null)"
)

# State of the composer's surroundings while files upload: previews, file names, busy spinners.
_ATTACH_STATE = r"""(e, names) => {
    let box = e.closest('form, fieldset, [data-node-type="input-area"], input-area-v2');
    if (!box) { box = e; for (let i = 0; i < 6 && box.parentElement; i++) box = box.parentElement; }
    const visible = el => el.offsetWidth || el.offsetHeight;
    const previews = [...box.querySelectorAll(
        'img, [data-testid*="attachment" i], [class*="attachment" i], [class*="file-preview" i], ' +
        '[class*="chip" i], [aria-label*="close" i], [aria-label*="remove" i], [aria-label*="delete" i]'
    )].filter(visible).length;
    const busy = [...box.querySelectorAll(
        '[role=progressbar], [aria-busy=true], .animate-spin, [class*="spinner" i], [class*="loading" i], mat-progress-spinner'
    )].filter(visible).length;
    const rawText = box.innerText || '';
    const buttonLabels = [...box.querySelectorAll('button, [role=button]')].map(b => b.getAttribute('aria-label') || '').join(' ');
    const text = rawText + ' ' + buttonLabels;
    return {
        previews,
        busy: busy > 0,
        names: names.filter(n => text.includes(n) || text.includes(n.replace(/\.[^.]+$/, ''))).length,
        text: rawText.length,
    };
}"""


async def check_login_gate(provider: Provider, page: Page) -> None:
    """Raise NotLoggedIn when one of ``provider.login_gate_selectors`` is visible."""
    if not provider.login_gate_selectors:
        return
    gate = page.locator(", ".join(provider.login_gate_selectors)).first
    try:
        visible = await gate.is_visible()
    except Exception:
        return
    if visible:
        raise NotLoggedIn(provider.name, provider.login_gate_message)


async def wait_ready(provider: Provider, page: Page, timeout: float = 45, *, settle: bool = True) -> Locator:
    """Wait for the chat composer (and for the app to hydrate); return it."""
    aio = _asyncio()
    loop = aio.get_running_loop()
    start = loop.time()
    deadline = start + timeout
    next_title_check = start + 3
    while loop.time() < deadline:
        await provider.dismiss_popups(page)
        await check_login_gate(provider, page)
        allow_generic = not provider.composer_selectors or (loop.time() - start >= 8.0)
        composer = await provider._visible_composer(page, include_generic=allow_generic)
        if composer is None and loop.time() >= next_title_check:
            # a firewall block page never grows a composer: fail fast instead of at the deadline
            next_title_check = loop.time() + 2
            try:
                title = (await page.title()).lower()
            except Exception:
                title = ""
            if "website block" in title or "access denied" in title or title.startswith("blocked"):
                break
        if composer is not None:
            try:
                if await page.evaluate("document.readyState") == "loading":
                    await page.wait_for_load_state("domcontentloaded", timeout=5000)
            except Exception:
                pass
            if settle:
                await aio.sleep(provider.settle_seconds)
            await check_login_gate(provider, page)
            return await provider._visible_composer(page, include_generic=allow_generic) or composer
        await aio.sleep(0.25)
    title = ""
    try:
        title = await page.title()
    except Exception:
        pass
    low = title.lower()
    if "just a moment" in low or "attention required" in low:
        raise BrowserError(
            f"{provider.title} is showing a browser check. Run `chatmux open {provider.name}` once, "
            "complete it in the window, then retry."
        )
    if "block" in low or "access denied" in low:
        raise BrowserError(f"{provider.title} is blocked on this network ({title!r}).")
    raise BrowserError(
        f"Could not find the {provider.title} message box at {page.url}. You may need to log in "
        f"(`chatmux login {provider.name}`) or the site layout changed (check with `chatmux open {provider.name}`)."
    )


async def visible_composer(provider: Provider, page: Page, *, include_generic: bool = True) -> Locator | None:
    sels = (*provider.composer_selectors, *GENERIC_COMPOSER_SELECTORS) if include_generic else provider.composer_selectors
    for sel in sels:
        loc = page.locator(sel).first
        try:
            if await loc.is_visible() and await loc.is_editable():
                return loc
        except Exception:
            continue
    return None


async def dismiss_popups(provider: Provider, page: Page) -> None:
    if not provider.popup_selectors:
        return
    loc = page.locator(", ".join(provider.popup_selectors))
    try:
        n = await loc.count()
    except Exception:
        return
    for i in range(min(n, 3)):
        try:
            item = loc.nth(i)
            if await item.is_visible():
                await item.click(timeout=1500)
        except Exception:
            continue


async def fill_composer(provider: Provider, page: Page, prompt: str, composer: Locator) -> None:
    aio = _asyncio()
    tag = (await composer.evaluate("e => e.tagName")).lower()
    if tag in ("textarea", "input"):
        await composer.fill(prompt)
        return
    await composer.click()
    select_all = "Meta+A" if sys.platform == "darwin" else "Control+A"
    await page.keyboard.press(select_all)
    await page.keyboard.press("Backspace")
    before = await composer.evaluate(_CONTAINER_TEXT_LEN)
    pasted = await composer.evaluate(_PASTE, prompt)
    if pasted:
        if _same_text(await provider.composer_text(composer), prompt):
            return
        if await composer.evaluate(_CONTAINER_TEXT_LEN) > before + 10 and not await provider.composer_text(composer):
            return
        await page.keyboard.press(select_all)
        await page.keyboard.press("Backspace")
    lines = prompt.split("\n")
    for i, line in enumerate(lines):
        if line:
            await page.keyboard.insert_text(line)
        if i < len(lines) - 1:
            await page.keyboard.press("Shift+Enter")


async def submit(provider: Provider, page: Page, prompt: str, composer: Locator) -> None:
    await provider.fill_composer(page, prompt, composer)
    await composer.focus()
    await page.keyboard.press("Enter")


async def composer_text(composer: Locator) -> str:
    try:
        return (await composer.evaluate("e => (e.value ?? e.innerText ?? '')")).strip()
    except Exception:
        return ""


async def click_send(provider: Provider, page: Page) -> bool:
    for sel in provider.send_selectors:
        loc = page.locator(sel).first
        try:
            if await loc.count() and await loc.is_visible() and await loc.is_enabled():
                await loc.click(timeout=3000)
                return True
        except Exception:
            continue
    return False


async def is_generating(provider: Provider, page: Page) -> bool:
    for sel in (*provider.stop_selectors, *GENERIC_STOP_SELECTORS):
        loc = page.locator(sel)
        try:
            for i in range(min(await loc.count(), 3)):
                if await loc.nth(i).is_visible():
                    return True
        except Exception:
            continue
    return False


async def last_assistant_text(provider: Provider, page: Page) -> str:
    for sel in provider.assistant_selectors:
        loc = page.locator(sel)
        try:
            if await loc.count():
                text = (await loc.last.inner_text(timeout=3000)).strip()
                if text:
                    return text
        except Exception:
            continue
    return ""


async def attach(provider: Provider, page: Page, paths: Sequence[str], composer: Locator) -> None:
    if not paths:
        return
    before = await composer.evaluate(_ATTACH_STATE, [])
    if not await provider._set_files_on_input(page, paths) and not await provider._set_files_via_chooser(page, paths):
        raise AttachmentError(
            f"{provider.title}: no way to upload files was found (uploads may need a login: `chatmux login {provider.name}`)."
        )
    await provider._wait_uploads(composer, [Path(p).name for p in paths], before)


async def set_files_on_input(page: Page, paths: Sequence[str]) -> bool:
    inputs = page.locator("input[type=file]")
    try:
        infos = await inputs.evaluate_all("els => els.map(e => ({accept: e.accept || '', multiple: e.multiple, disabled: e.disabled}))")
    except Exception:
        return False
    kinds = [(mimetypes.guess_type(p)[0] or "application/octet-stream") for p in paths]
    exts = [Path(p).suffix.lower() for p in paths]

    def accepts(accept: str) -> bool:
        if not accept.strip():
            return True
        rules = [r.strip().lower() for r in accept.split(",") if r.strip()]
        for kind, ext in zip(kinds, exts):
            if not any(r == ext or r == kind or (r.endswith("/*") and kind.startswith(r[:-1])) or r == "*/*" for r in rules):
                return False
        return True

    order = sorted(
        (i for i, inf in enumerate(infos) if not inf["disabled"] and accepts(inf["accept"]) and (inf["multiple"] or len(paths) == 1)),
        key=lambda i: (infos[i]["accept"] != "", not infos[i]["multiple"]),
    )
    for i in order:
        try:
            await inputs.nth(i).set_input_files(list(paths), timeout=5000)
            return True
        except Exception:
            continue
    return False


async def set_files_via_chooser(provider: Provider, page: Page, paths: Sequence[str]) -> bool:
    openers = provider._openers("tools", provider.tools_menu_openers)
    if not openers:
        return False
    try:
        if not await provider._open_menu(page, openers, timeout=4, group="tools"):
            return False
        for loc, text, _ in await provider._menu_entries(page):
            if any(w in text.lower() for w in provider.attach_menu_items):
                async with page.expect_file_chooser(timeout=5000) as fc_info:
                    await loc.click(timeout=3000)
                await (await fc_info.value).set_files(list(paths))
                return True
        await page.keyboard.press("Escape")
    except Exception:
        try:
            await page.keyboard.press("Escape")
        except Exception:
            pass
    return False


async def wait_uploads(provider: Provider, composer: Locator, names: list[str], before: dict[str, Any], timeout: float = 120) -> None:
    aio = _asyncio()
    loop = aio.get_running_loop()
    deadline = loop.time() + timeout
    start = loop.time()
    idle = 0
    while loop.time() < deadline:
        await aio.sleep(0.5)
        st = await composer.evaluate(_ATTACH_STATE, names)
        changed = st["previews"] > before["previews"] or st["names"] > 0 or st["text"] > before["text"] + 3
        if changed and not st["busy"]:
            idle += 1
            if idle >= 3:
                return
        else:
            idle = 0
        if not changed and loop.time() - start > 12:
            raise AttachmentError(f"{provider.title} did not accept the attached file(s) (uploads may need a login).")
    raise AttachmentError(f"{provider.title}: uploading the attached file(s) did not finish in {timeout:.0f}s.")


async def collect_media(provider: Provider, page: Page) -> list[Any]:
    from ..types import Media

    found: list[Media] = []
    for sel in provider.assistant_selectors:
        loc = page.locator(sel)
        try:
            if not await loc.count():
                continue
            items = await loc.last.evaluate(
                """el => {
                    const out = [];
                    el.querySelectorAll('img').forEach(i => {
                        const w = i.naturalWidth || i.width, h = i.naturalHeight || i.height;
                        if (i.src && !i.src.startsWith('data:image/svg') && (w >= 160 || h >= 160 || !i.complete))
                            out.push({kind: 'image', url: i.currentSrc || i.src});
                    });
                    el.querySelectorAll('video').forEach(v => {
                        const s = v.currentSrc || v.src || (v.querySelector('source') || {}).src;
                        if (s) out.push({kind: 'video', url: s});
                    });
                    return out;
                }"""
            )
        except Exception:
            continue
        for it in items:
            if it["url"] not in {m.url for m in found}:
                found.append(Media(kind=it["kind"], url=it["url"]))
        if found:
            break
    return found


async def probe_selectors(provider: Provider, page: Page) -> dict[str, Any]:
    aio = _asyncio()
    groups: dict[str, tuple[str, ...]] = {
        "composer": (*provider.composer_selectors, *GENERIC_COMPOSER_SELECTORS),
        "send": provider.send_selectors,
        "stop": (*provider.stop_selectors, *GENERIC_STOP_SELECTORS),
        "assistant": provider.assistant_selectors,
        "popup": provider.popup_selectors,
        "login_gate": provider.login_gate_selectors,
        "model_menu_openers": provider.model_menu_openers,
        "tools_menu_openers": provider.tools_menu_openers,
        "open_menu_items": (provider.menu_item_selectors,),
        "file_inputs": ("input[type='file']",),
    }
    out: dict[str, Any] = {}
    for group, sels in groups.items():
        res = {}
        for sel in sels:
            loc = page.locator(sel)
            try:
                n = await aio.wait_for(loc.count(), 3)
                info: dict[str, Any] = {"count": n}
                if n:
                    first = loc.first
                    info["visible"] = await aio.wait_for(first.is_visible(), 3)
                    if group in ("assistant", "open_menu_items", "popup", "login_gate", "send"):
                        txt = await aio.wait_for(first.inner_text(timeout=2000), 3)
                        info["text"] = re.sub(r"\s+", " ", txt)[:160]
                    if group == "file_inputs":
                        info["accept"] = [await loc.nth(i).get_attribute("accept") for i in range(min(n, 5))]
            except Exception as exc:  # noqa: BLE001
                info = {"error": str(exc).splitlines()[0][:160]}
            res[sel] = info
        out[group] = res
    try:
        out["visible_buttons"] = await page.evaluate(
            """() => [...document.querySelectorAll('button,[role=button]')]
                .filter(b => b.offsetParent !== null)
                .slice(0, 80)
                .map(b => ({label: (b.getAttribute('aria-label') || b.innerText || '').trim().slice(0, 60),
                            testid: b.getAttribute('data-testid') || undefined, id: b.id || undefined}))
                .filter(b => b.label || b.testid || b.id)"""
        )
        out["editables"] = await page.evaluate(
            """() => [...document.querySelectorAll('textarea,input[type=text],[contenteditable=true]')]
                .slice(0, 20)
                .map(e => ({tag: e.tagName.toLowerCase(), id: e.id || undefined, cls: (e.className || '').toString().slice(0, 80),
                            placeholder: e.getAttribute('placeholder') || e.getAttribute('aria-label') || undefined,
                            visible: e.offsetParent !== null}))"""
        )
    except Exception:
        pass
    return out
