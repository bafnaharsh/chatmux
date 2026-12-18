"""Provider adapter base class and the stream-parser interface.

A provider adapter describes:
  * where the chat lives (URLs, hosts) and how to tell if you're logged in,
  * which network traffic carries the streamed answer (``stream_pattern`` + ``stream_kind``),
  * how to decode it (``make_parser``),
  * the composer element, and (optionally) the menus for models / thinking / tools.

The site's own JavaScript builds the real API request (with whatever tokens,
proof-of-work or signatures it needs); we just read the answer from the wire.
The engine (``client.py``) arms a capture for ``stream_pattern`` before submitting, feeds the
captured chunks to a fresh parser and turns its snapshots into deltas. If no request matches,
or the parser decodes no text, the engine reads the answer from the page instead
(``ChatResult.source == "dom"``) and diagnostics record it as adapter drift.

The contract for subclasses is on ``Provider`` (attributes to set, hooks and when they run)
and on ``StreamParser`` (how parsers are fed and what they report).

Adapters are singletons (one instance per site in ``providers.PROVIDERS``) shared by every
account and every concurrent ask: keep per-answer state in the parser, never on ``self``.

Adding a provider
-----------------
1. Subclass ``Provider`` in ``providers/<name>.py`` (for a site whose stream ``GenericParser``
   already understands, add a ``_Generic`` entry in ``generic.py`` instead).
2. Register an instance in ``providers/__init__.py`` (``PROVIDERS``, plus any ``ALIASES``).
3. Record the real traffic with ``chatmux capture <name>`` (chat once in the window) to find the
   answer request (URL, method, single/multi/ws) and its wire format.
4. Write the parser and add a recorded stream as ``tests/fixtures/<name>_<format>.json``
   (``provider``, ``chunks``, ``text``, optionally ``conversation_id`` / ``source_urls``; a
   diagnostics bundle's ``fixture.json`` has this shape). ``tests/test_parsers.py`` replays every
   fixture as recorded and re-split into 7- and 333-char chunks.
5. Leave ``status = "experimental"`` (the default) with a ``status_note`` until live checks pass;
   then promote to ``status = "verified"`` (or ``"partial"``) and list ``verified_scopes``.
"""

from __future__ import annotations

import asyncio
import re
from typing import Any, Literal, Sequence
from urllib.parse import urlparse

from playwright.async_api import Locator, Page

from .. import catalog, health
from ..errors import SendFailed
from ..types import AskOptions, Media
from . import dom, options
from .dom import (
    GENERIC_COMPOSER_SELECTORS,
    GENERIC_STOP_SELECTORS,
    MENU_ITEMS,
    _ATTACH_STATE,
    _COMPOSER_BUTTONS,
    _CONTAINER_TEXT_LEN,
    _DISCOVER_OPENERS,
    _MENU_INFO,
    _PASTE,
    _TOGGLE_STATE,
    _same_text,
)
from .options import THINKING_LEVELS, ObservationContext

ProviderStatus = Literal["verified", "partial", "experimental"]


class StreamParser:
    """Decodes a provider's raw response stream into an answer snapshot.

    One instance per answer (``Provider.make_parser``); a multi-phase flow gets a new one per phase.
    The engine (``client.py`` ``_read``) drives it like this:

    * ``feed(text)`` with every captured chunk, in arrival order. Chunks are already-decoded text but
      split anywhere (mid-line, mid-JSON, mid-frame), so buffer partial lines/frames: the tests replay
      fixtures re-split into 7- and 333-char pieces. WebSocket captures get one frame per line.
    * ``snapshot()`` after every feed. It returns the cumulative ``(answer, reasoning)`` so far, not a
      delta; the engine emits the difference from what it already printed. Printed text cannot be
      retracted, so a snapshot should only grow (keep the longest text if the site resends shorter frames).
    * ``finish()`` once when reading ends normally (``done``, the request ended, or a quiet period);
      not on a timeout or stall, which raise instead.

    Attributes the engine reads:

    * ``done``: the stream itself said the answer is complete; reading stops immediately.
    * ``settling``: the answer is complete but trailing metadata (titles, ids) may follow; the engine
      then stops after ~0.75 s of quiet instead of ``Provider.quiet_seconds``.
    * ``error``: a site-reported error. With no answer text it is raised (``UsageLimit`` if it reads like
      a limit notice, else ``ResponseError``); once some text arrived it does not fail the ask.
    * ``conversation_id``: as soon as the stream reveals it (the engine emits a ``conversation`` event);
      at the end the id in the page URL, if any, wins.
    * ``meta``: extras merged into ``ChatResult.meta``. ``meta["model"]`` becomes ``ChatResult.model``
      (unless the UI choice is known); ``meta["message_limit"] == {"type": "exceeded_limit", "resetsAt": ...}``
      raises ``UsageLimit`` when no text came back.
    * ``sources``: ``[{"title", "url"}]`` citations (deduplicated by URL across parsers).
    * ``media``: generated images / videos found in the stream (merged with what the DOM shows).
    """

    def __init__(self) -> None:
        self.conversation_id: str | None = None
        self.error: str | None = None
        self.done = False  # set when the stream itself says the answer is complete
        self.settling = False  # answer complete, only trailing metadata may follow (short quiet period)
        self.meta: dict[str, Any] = {}
        self.media: list[Media] = []
        self.sources: list[dict[str, str]] = []

    def feed(self, text: str) -> None:  # pragma: no cover - interface
        """Consume the next raw chunk (any size, any split point)."""
        raise NotImplementedError

    def finish(self) -> None:
        """Called once the stream is complete (flush buffered partial events)."""

    def snapshot(self) -> tuple[str, str]:  # pragma: no cover - interface
        """Return ``(answer_text, reasoning_text)`` accumulated so far."""
        raise NotImplementedError


class Provider:
    """One chat site. Subclasses are mostly declarative: set the attributes, override hooks only
    where the site needs it.

    Must set: ``name``, ``title``, ``home_url``, ``login_url``, ``hosts``, ``cookie_domain_regex``,
    ``origins``, ``stream_pattern`` (plus ``stream_method`` / ``stream_kind`` when not a single POST),
    ``composer_selectors`` and ``make_parser()``. Most adapters also set ``send_selectors``,
    ``stop_selectors``, ``assistant_selectors``, ``conversation_url_template`` / ``conversation_url_regex``
    and override ``check_login``; menus (``model_menu_openers`` ...) only if options are supported.
    """

    # identity & maturity lifecycle
    name: str = ""  # registry key and the target prefix ("chatgpt:work")
    title: str = ""  # human-readable name used in messages
    home_url: str = ""  # a fresh chat (default new_chat_url) and where status checks navigate
    login_url: str = ""  # opened in a visible window by `chatmux login`
    hosts: tuple[str, ...] = ()  # owns_url: these hosts and their subdomains
    cookie_domain_regex: str = ""  # `chatmux logout` (default account) clears cookies whose domain matches
    origins: tuple[str, ...] = ()  # ... and the storage of these origins
    supports_anonymous: bool = False  # usable logged out (`chatmux login <name> --anonymous` is allowed)
    supports_login: bool = True  # False for sites with no accounts (e.g. Duck.ai)
    status: ProviderStatus = "experimental"
    verified_scopes: tuple[str, ...] = ()
    status_note: str = ""
    good_for: str = ""  # one-line hint shown in provider listings

    @property
    def tested(self) -> bool:
        """Backward-compatible flag: True when ``status`` is ``verified`` or ``partial``."""
        return self.status in ("verified", "partial")

    # where the answer streams
    stream_pattern: str = ""  # regex searched (not matched) in the request URL
    stream_method: str | None = "POST"  # None = any method (e.g. long-poll GETs)
    stream_kind: str = "single"  # "single" | "multi" | "ws"
    quiet_seconds: float = 4.0  # silence that ends an answer when the stream has no end marker

    # composer / DOM (selector tuples are tried in order)
    composer_selectors: tuple[str, ...] = ()  # GENERIC_COMPOSER_SELECTORS are tried after these
    send_selectors: tuple[str, ...] = ()  # only for resending; the normal send is Enter (see submit)
    stop_selectors: tuple[str, ...] = ()  # "still answering" (GENERIC_STOP_SELECTORS are tried after these)
    assistant_selectors: tuple[str, ...] = ()  # assistant messages; the last match is the latest answer
    popup_selectors: tuple[str, ...] = ()  # cookie banners / nags clicked away while waiting for the composer
    conversation_url_template: str = ""  # "{id}" is replaced by the conversation id
    conversation_url_regex: str = ""  # group 1 = the conversation id in a page URL

    # feature menus (all optional)
    model_menu_openers: tuple[str, ...] = ()
    tools_menu_openers: tuple[str, ...] = ()
    menu_item_selectors: str = MENU_ITEMS  # entries of an open menu/popover
    login_gate_selectors: tuple[str, ...] = ()  # undismissable "sign in to continue" overlays
    settle_seconds: float = 0.35  # pause after the composer appears, for the app to finish hydrating
    prewarm: bool = True
    attach_menu_items: tuple[str, ...] = ("upload files", "add photos", "add files", "upload", "attach")
    login_gate_message = "the site requires signing in to continue"  # NotLoggedIn text when a gate shows
    mode_items: dict[str, tuple[str, ...]] = {}  # mode -> labels of the tools-menu entry (+ catalog.MODE_WORDS)
    thinking_items: dict[str, tuple[str, ...]] = {}  # level -> labels of the model-menu entry (+ word tiers)
    thinking_toggle: tuple[str, ...] = ()  # labels of an on/off thinking toggle (Claude, DeepSeek, Qwen)
    modes: tuple[str, ...] = ("chat",)  # advertised modes (listings, `chatmux options`)
    model_hint: str = ""  # how to pick a model on this site, shown in provider listings

    # -- URLs --------------------------------------------------------------------

    def owns_url(self, url: str) -> bool:
        """Whether ``url`` is on one of this site's ``hosts`` (or a subdomain)."""
        host = (urlparse(url).hostname or "").lower()
        return any(host == h or host.endswith("." + h) for h in self.hosts)

    def new_chat_url(self, opts: AskOptions) -> str:
        """URL of a fresh chat. Override to put options in the URL where the site supports it."""
        return self.home_url

    def conversation_url(self, conversation_id: str) -> str:
        """URL that reopens a conversation for a follow-up (or ``home_url`` if none)."""
        if not self.conversation_url_template:
            return self.home_url
        return self.conversation_url_template.format(id=conversation_id)

    def conversation_id_from_url(self, url: str) -> str | None:
        """The conversation id in a page URL, or None (e.g. a new chat that has not been sent yet)."""
        if not self.conversation_url_regex:
            return None
        m = re.search(self.conversation_url_regex, url)
        return m.group(1) if m else None

    # -- parsing -------------------------------------------------------------------

    def make_parser(self) -> StreamParser:  # pragma: no cover - interface
        """A new parser for one answer (see StreamParser)."""
        raise NotImplementedError

    # -- login ---------------------------------------------------------------------

    async def check_login(self, page: Page) -> bool | None:
        """True/False if we can tell from this page, None if unknown (e.g. page is on the IdP)."""
        return None

    # -- composer ------------------------------------------------------------------

    async def wait_ready(self, page: Page, timeout: float = 45, *, settle: bool = True) -> Locator:
        """Wait for the chat composer (and for the app to hydrate); return it."""
        return await dom.wait_ready(self, page, timeout=timeout, settle=settle)

    async def _visible_composer(self, page: Page, *, include_generic: bool = True) -> Locator | None:
        return await dom.visible_composer(self, page, include_generic=include_generic)

    async def dismiss_popups(self, page: Page) -> None:
        """Click away cookie banners / upsell dialogs. One round-trip when there are none."""
        await dom.dismiss_popups(self, page)

    async def fill_composer(self, page: Page, prompt: str, composer: Locator) -> None:
        """Put ``prompt`` in the composer without sending it."""
        await dom.fill_composer(self, page, prompt, composer)

    async def submit(self, page: Page, prompt: str, composer: Locator) -> None:
        """Put ``prompt`` in the composer and press Enter."""
        await dom.submit(self, page, prompt, composer)

    @staticmethod
    async def composer_text(composer: Locator) -> str:
        """Text still in the composer ("" on error). Non-empty after a send means Enter did not send."""
        return await dom.composer_text(composer)

    async def click_send(self, page: Page) -> bool:
        """Click the first enabled send button; False if none."""
        return await dom.click_send(self, page)

    async def is_generating(self, page: Page) -> bool:
        """Whether the UI still shows a stop button (used when the stream has no end marker)."""
        return await dom.is_generating(self, page)

    async def last_assistant_text(self, page: Page) -> str:
        """Text of the latest assistant message in the DOM ("" if none)."""
        return await dom.last_assistant_text(self, page)

    def send_failed(self, page: Page) -> SendFailed:
        """The error for "prompt typed but no answer started" (after limit and login checks found nothing)."""
        return SendFailed(
            f"{self.title} did not start answering. The page may need attention (captcha, "
            f"limit reached, or a changed layout). Check with `chatmux open {self.name}`."
        )

    # -- features: models, thinking, modes, tools (resolved against the live menus, see catalog.py) ----

    def wants(self, kind: str, name: str) -> list[str]:
        """Labels to look for, in priority order: overrides, adapter hints, synonyms, and the name."""
        return options.wants(self, kind, name)

    def toggle_wants(self, level: str) -> list[str]:
        """Labels of an on/off thinking toggle: overrides for the level, then ``thinking_toggle``."""
        return options.toggle_wants(self, level)

    def _observed(self, page: Page) -> ObservationContext:
        """Per-page observation context of what menus showed and what was picked."""
        return options.observed(self, page)

    def pop_observations(self, page: Page) -> dict[str, Any]:
        return options.pop_observations(self, page)

    def _group_of(self, openers: Sequence[str]) -> str | None:
        return options.group_of(self, openers)

    def _openers(self, group: str | None, openers: Sequence[str]) -> list[str]:
        """The user's override selectors, then learned openers, then the adapter's."""
        return options.resolve_openers(self, group, openers)

    async def _wait_menu(self, page: Page, timeout: float = 4.0) -> bool:
        return await options.wait_menu(self, page, timeout=timeout)

    async def _open_menu(
        self, page: Page, openers: Sequence[str], timeout: float = 8.0, group: str | None = None
    ) -> bool:
        return await options.open_menu(self, page, openers, timeout=timeout, group=group)

    async def _discover_menu(self, page: Page, group: str) -> bool:
        return await options.discover_menu(self, page, group)

    async def _menu_items(self, page: Page, include_disabled: bool = True) -> list[catalog.Entry]:
        return await options.menu_items(self, page, include_disabled=include_disabled)

    async def _menu_entries(self, page: Page, include_disabled: bool = False) -> list[tuple[Locator, str, bool]]:
        return [(e.ref, e.text + ("" if e.available else " (unavailable)"), e.checked)
                for e in await self._menu_items(page, include_disabled)]

    async def _expand_submenus(
        self, page: Page, entries: list[catalog.Entry], limit: int = 3
    ) -> list[catalog.Entry]:
        return await options.expand_submenus(self, page, entries, limit=limit)

    def _remember(self, page: Page, group: str | None, entries: Sequence[catalog.Entry]) -> None:
        options.remember(self, page, group, entries)

    def _note_pick(self, page: Page, kind: str, requested: str, m: catalog.Match | None) -> None:
        options.note_pick(self, page, kind, requested, m)

    async def choose_from_menu(
        self,
        page: Page,
        openers: Sequence[str],
        wants: Sequence[str],
        *,
        substring: bool = True,
        kind: str = "",
        requested: str = "",
        picker: Any = None,
    ) -> str | None:
        return await options.choose_from_menu(
            self, page, openers, wants, substring=substring, kind=kind, requested=requested, picker=picker
        )

    async def set_toggle(self, page: Page, openers: Sequence[str], wants: Sequence[str], on: bool) -> bool | None:
        return await options.set_toggle(self, page, openers, wants, on)

    async def _composer_buttons(self, page: Page) -> list[catalog.Entry]:
        return await options.composer_buttons(page)

    async def click_toggle_button(self, page: Page, texts: Sequence[str], on: bool = True) -> bool | None:
        return await options.click_toggle_button(self, page, texts, on=on)

    @staticmethod
    async def _has_state(loc: Locator) -> bool:
        return await options.has_state(loc)

    def _miss(self, page: Page, what: str, fallback: str) -> str:
        return options.miss_warning(self, page, what, fallback)

    async def choose_model(self, page: Page, model: str, warnings: list[str]) -> str | None:
        return await options.choose_model(self, page, model, warnings)

    async def choose_thinking(self, page: Page, level: str, warnings: list[str]) -> str | None:
        return await options.choose_thinking(self, page, level, warnings)

    async def choose_mode(self, page: Page, mode: str, warnings: list[str]) -> str | None:
        return await options.choose_mode(self, page, mode, warnings)

    async def apply_tools(self, page: Page, opts: AskOptions, warnings: list[str]) -> None:
        await options.apply_tools(self, page, opts, warnings)

    async def list_options(self, page: Page) -> dict[str, Any]:
        return await options.list_options(self, page)

    async def _current_model(self, page: Page) -> str | None:
        return await options.current_model(self, page)

    async def apply_options(self, page: Page, opts: AskOptions, warnings: list[str]) -> str | None:
        return await options.apply_options(self, page, opts, warnings)

    # -- attachments ----------------------------------------------------------------------

    async def attach(self, page: Page, paths: Sequence[str], composer: Locator) -> None:
        await dom.attach(self, page, paths, composer)

    async def _set_files_on_input(self, page: Page, paths: Sequence[str]) -> bool:
        return await dom.set_files_on_input(page, paths)

    async def _set_files_via_chooser(self, page: Page, paths: Sequence[str]) -> bool:
        return await dom.set_files_via_chooser(self, page, paths)

    async def _wait_uploads(
        self, composer: Locator, names: list[str], before: dict[str, Any], timeout: float = 120
    ) -> None:
        await dom.wait_uploads(self, composer, names, before, timeout=timeout)

    # -- usage limits -------------------------------------------------------------------

    async def detect_limit(self, page: Page) -> tuple[str, float | None] | None:
        """(message, reset time) if the page shows an out-of-messages notice. Only call after a failure."""
        try:
            text = await page.evaluate("() => (document.body ? document.body.innerText : '').slice(-20000)")
        except Exception:
            return None
        snippet = health.limit_snippet(text)
        if not snippet:
            return None
        return snippet, health.parse_reset_time(snippet)

    # -- multi-step flows (deep research plans etc.) ------------------------------------

    async def continue_flow(self, page: Page, opts: AskOptions, phase: int) -> str | None:
        """After an answer, return a status note and trigger the next step if the flow has one."""
        return None

    # -- generated media ---------------------------------------------------------------

    async def collect_media(self, page: Page) -> list[Media]:
        """Images / videos inside the last answer (DOM, cheap)."""
        return await dom.collect_media(self, page)

    async def probe_selectors(self, page: Page) -> dict[str, Any]:
        """For diagnostics: selector match counts, visibility, and text samples."""
        return await dom.probe_selectors(self, page)

    def info(self) -> dict[str, Any]:
        """Static description for provider listings (no browser needed)."""
        return {
            "name": self.name,
            "title": self.title,
            "url": self.home_url,
            "supports_anonymous": self.supports_anonymous,
            "supports_login": self.supports_login,
            "status": self.status,
            "verified_scopes": list(self.verified_scopes),
            "status_note": self.status_note,
            "tested": self.tested,
            "modes": list(self.modes),
            "good_for": self.good_for,
            "model_selection": self.model_hint,
        }


__all__ = [
    "GENERIC_COMPOSER_SELECTORS",
    "GENERIC_STOP_SELECTORS",
    "MENU_ITEMS",
    "ObservationContext",
    "Provider",
    "ProviderStatus",
    "StreamParser",
    "THINKING_LEVELS",
    "_ATTACH_STATE",
    "_COMPOSER_BUTTONS",
    "_CONTAINER_TEXT_LEN",
    "_DISCOVER_OPENERS",
    "_MENU_INFO",
    "_PASTE",
    "_TOGGLE_STATE",
    "_same_text",
    "asyncio",
    "catalog",
    "health",
]
