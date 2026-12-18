"""Adapter tests: parser edge cases fed synthetic streams (also re-split into tiny chunks), and page logic
run against small fake Page / Locator classes. Offline: no browser, no website."""

from __future__ import annotations

import asyncio
import json
import re
from pathlib import Path

import pytest

from chatmux import health
from chatmux.errors import NotLoggedIn
from chatmux.providers import dom, get_provider, list_providers
from chatmux.providers import base
from chatmux.providers.base import GENERIC_STOP_SELECTORS, Provider
from chatmux.providers.chatgpt import ChatGPT, ChatGPTParser
from chatmux.providers.claude import Claude
from chatmux.providers.generic import DuckAI
from chatmux.providers.gemini import Gemini, GeminiParser
from chatmux.providers.generic import GenericParser
from chatmux.providers.perplexity import Perplexity, PerplexityParser
from chatmux.types import AskOptions

FIXTURES = Path(__file__).parent / "fixtures"


def _resplit(blob: str, size: int | None) -> list[str]:
    return [blob] if size is None else [blob[i:i + size] for i in range(0, len(blob), size)]


def _run(parser, chunks):
    for c in chunks:
        parser.feed(c)
    parser.finish()
    return parser


# -- fake Playwright page ------------------------------------------------------------------------


class FakeElement:
    def __init__(self, text: str = "", visible: bool = True, checked: bool = False, on_click=None) -> None:
        self.text, self.visible, self.checked, self.on_click = text, visible, checked, on_click


class FakeLocator:
    """The Locator calls the adapters make: count / first / last / nth / is_visible / click / wait_for /
    evaluate_all (which returns the menu-entry info _MENU_INFO would)."""

    def __init__(self, page: "FakePage", selector: str, elements: list[FakeElement]) -> None:
        self.page, self.selector, self.elements = page, selector, elements

    def _sub(self, elements: list[FakeElement]) -> "FakeLocator":
        return FakeLocator(self.page, self.selector, elements)

    @property
    def first(self) -> "FakeLocator":
        return self._sub(self.elements[:1])

    @property
    def last(self) -> "FakeLocator":
        return self._sub(self.elements[-1:])

    def nth(self, i: int) -> "FakeLocator":
        return self._sub(self.elements[i:i + 1])

    async def count(self) -> int:
        if self.selector in self.page.broken:
            raise RuntimeError("Target page, context or browser has been closed")
        return len(self.elements)

    async def is_visible(self) -> bool:
        return bool(self.elements) and self.elements[0].visible

    async def click(self, timeout: float | None = None) -> None:
        if not self.elements or not self.elements[0].visible:
            raise TimeoutError(f"no visible element for {self.selector!r}")
        el = self.elements[0]
        self.page.clicks.append(el.text or self.selector)
        if el.on_click:
            el.on_click()

    async def wait_for(self, timeout: float | None = None) -> None:
        if not self.elements:
            raise TimeoutError(f"nothing matches {self.selector!r}")

    async def evaluate_all(self, _js: str) -> list[dict]:
        return [{"text": e.text, "checked": e.checked, "disabled": False} for e in self.elements]


class FakeKeyboard:
    def __init__(self) -> None:
        self.pressed: list[str] = []

    async def press(self, key: str) -> None:
        self.pressed.append(key)


class FakePage:
    """``elements`` maps a selector string to the elements it matches; anything else matches nothing.
    Selectors in ``broken`` raise on count(), like a page that went away."""

    def __init__(self, url: str = "about:blank", elements: dict[str, list[FakeElement]] | None = None,
                 broken: set[str] | None = None) -> None:
        self.url = url
        self.elements = elements or {}
        self.broken = broken or set()
        self.keyboard = FakeKeyboard()
        self.clicks: list[str] = []

    def locator(self, selector: str) -> FakeLocator:
        return FakeLocator(self, selector, list(self.elements.get(selector, [])))


@pytest.fixture
def fast_sleep(monkeypatch):
    """The menu helpers in base.py pause between clicks; skip those waits (base.py's asyncio only)."""
    real_sleep = asyncio.sleep

    class _Asyncio:
        def __getattr__(self, name):
            return getattr(asyncio, name)

        @staticmethod
        async def sleep(_delay, result=None):
            await real_sleep(0)
            return result

    monkeypatch.setattr(base, "asyncio", _Asyncio())


def _chatgpt_page(url: str, models: list[str]) -> FakePage:
    """A ChatGPT page whose model switcher opens a menu with ``models``; picking one closes it."""
    page = FakePage(url)
    menu = ChatGPT.menu_item_selectors

    def close() -> None:
        page.elements.pop(menu, None)

    def open_menu() -> None:
        page.elements[menu] = [FakeElement(m, on_click=close) for m in models]

    page.elements[ChatGPT.model_menu_openers[0]] = [FakeElement(on_click=open_menu)]
    return page


# -- ChatGPT -------------------------------------------------------------------------------------


async def test_chatgpt_slug_model_goes_in_url_not_menu(fast_sleep):
    prov, opts = ChatGPT(), AskOptions(model="gpt-5")
    assert "model=gpt-5" in prov.new_chat_url(opts)
    page = _chatgpt_page(prov.new_chat_url(opts), ["GPT-5", "GPT-4o"])
    warnings: list[str] = []
    assert await prov.apply_options(page, opts, warnings) == "gpt-5"
    assert warnings == [] and page.clicks == []


async def test_chatgpt_menu_label_model_is_picked_in_menu(fast_sleep):
    prov, opts = ChatGPT(), AskOptions(model="GPT-4o mini")
    url = prov.new_chat_url(opts)
    assert "model=" not in url  # a name with a space cannot be a ?model= slug
    page = _chatgpt_page(url, ["GPT-4o", "GPT-4o mini"])
    warnings: list[str] = []
    assert await prov.apply_options(page, opts, warnings) == "GPT-4o mini"
    assert warnings == []
    assert page.clicks[-1] == "GPT-4o mini"


async def test_chatgpt_menu_label_model_not_found_warns_and_is_not_reported(fast_sleep):
    prov, opts = ChatGPT(), AskOptions(model="legacy/o1 preview")
    assert "model=" not in prov.new_chat_url(opts)
    page = _chatgpt_page(prov.new_chat_url(opts), ["GPT-5", "GPT-4o"])
    warnings: list[str] = []
    assert await prov.apply_options(page, opts, warnings) is None
    assert len(warnings) == 1 and "not found" in warnings[0] and "GPT-5, GPT-4o" in warnings[0]
    assert "Escape" in page.keyboard.pressed  # the menu was closed again


async def test_chatgpt_follow_up_model_is_picked_in_menu(fast_sleep):
    # a follow-up navigates to the conversation URL, which carries no ?model=
    prov, opts = ChatGPT(), AskOptions(model="gpt-4o")
    page = _chatgpt_page("https://chatgpt.com/c/0123abcd-0123-4567-89ab-0123456789ab", ["GPT-5", "GPT-4o"])
    warnings: list[str] = []
    assert await prov.apply_options(page, opts, warnings) == "GPT-4o"
    assert warnings == []


def test_chatgpt_advertises_every_menu_mode():
    assert "video" in ChatGPT.modes
    assert set(ChatGPT.modes) - {"chat"} == set(ChatGPT.mode_items)


@pytest.mark.parametrize("size", [None, 1, 7])
def test_chatgpt_ndjson_error_ends_the_stream(size):
    stream = (
        '{"type":"control","detail":{"kind":"conversation-id",'
        '"conversationId":"0123abcd-0123-4567-89ab-0123456789ab"}}\n'
        '{"type":"error","message":"Something went wrong"}\n'
    )
    p = ChatGPTParser()
    for c in _resplit(stream, size):
        p.feed(c)
    assert p.done  # set by the error line itself, before the request ends (no finish())
    assert p.error == "Something went wrong"
    assert p.conversation_id == "0123abcd-0123-4567-89ab-0123456789ab"


# -- Perplexity ----------------------------------------------------------------------------------


def _pplx_message(obj: dict) -> str:
    return "event: message\r\ndata: " + json.dumps(obj) + "\r\n\r\n"


_PPLX_ANSWER = "Write `event: end_of_stream` last; end_of_stream marks the end."
_PPLX_HEAD = _pplx_message({
    "backend_uuid": "b-1", "thread_url_slug": "end-marker-abc123", "status": "PENDING",
    "blocks": [{"intended_usage": "ask_text", "markdown_block": {"answer": "Write `event: end_of_stream` last"}}],
}) + _pplx_message({
    "status": "PENDING",
    "blocks": [{"intended_usage": "ask_text", "diff_block": {
        "field": "markdown_block", "patches": [{"op": "replace", "path": "/answer", "value": _PPLX_ANSWER}]}}],
})
_PPLX_END = "event: end_of_stream\r\ndata: {}\r\n"  # the closing event, without its dispatching blank line


@pytest.mark.parametrize("size", [None, 1, 7, 333])
def test_perplexity_end_of_stream_only_from_the_event_field(size):
    chunks = [_PPLX_HEAD, _PPLX_END] if size is None else _resplit(_PPLX_HEAD + _PPLX_END, size)
    end_line = len(_PPLX_HEAD) + len("event: end_of_stream\r\n")
    p, fed = PerplexityParser(), 0
    for c in chunks:
        p.feed(c)
        fed += len(c)
        # answer text mentioning end_of_stream must not end it; the complete event line must
        assert p.done == (fed >= end_line), fed
    p.finish()
    assert p.snapshot() == (_PPLX_ANSWER, "")
    assert p.conversation_id == "end-marker-abc123"
    assert p.error is None


async def test_perplexity_modes_without_a_menu():
    prov = Perplexity()
    assert set(prov.modes) == {"chat", "search", "research"}
    research = FakePage("https://www.perplexity.ai/", {"button[aria-label='Research']": [FakeElement("Research")]})
    warnings: list[str] = []
    await prov.apply_options(research, AskOptions(mode="research"), warnings)
    assert research.clicks == ["Research"] and warnings == []
    search = FakePage("https://www.perplexity.ai/")
    await prov.apply_options(search, AskOptions(mode="search"), warnings)  # the default behaviour: no clicks
    assert search.clicks == [] and warnings == []


async def test_chatgpt_slug_model_keeps_thinking(fast_sleep, monkeypatch):
    prov = ChatGPT()
    page = _chatgpt_page("https://chatgpt.com/?model=gpt-5", ["GPT-5"])
    warnings: list[str] = []
    seen: list[tuple[str, str]] = []

    async def choose_thinking(_page, level, _warnings):
        seen.append(("thinking", level))

    monkeypatch.setattr(prov, "choose_thinking", choose_thinking)
    assert await prov.apply_options(
        page, AskOptions(model="gpt-5", thinking="high"), warnings
    ) == "gpt-5"
    assert seen == [("thinking", "high")]
    assert warnings == []


# -- Gemini --------------------------------------------------------------------------------------


def _legacy_frame(text: str, thoughts: str) -> str:
    candidate = ["rc_1", [text]] + [None] * 35 + [[[thoughts]]]  # text at [1][0], thoughts at [37][0][0]
    inner = [None, ["c_abc123", "r_def456"], None, None, [candidate]]
    frame = json.dumps([["wrb.fr", None, json.dumps(inner)]])
    return f"{len(frame)}\n{frame}\n"


_GEMINI_LEGACY = ")]}'\n\n" + _legacy_frame("Hello", "Hm") + _legacy_frame("Hello from StreamGenerate", "Hmm, legacy")


@pytest.mark.parametrize("size", [None, 1, 2, 3, 7])
def test_gemini_legacy_body_in_tiny_chunks(size):
    # a first chunk shorter than ")]}'" must not make the parser settle on WebChannel
    p = _run(GeminiParser(), _resplit(_GEMINI_LEGACY, size))
    assert p.snapshot() == ("Hello from StreamGenerate", "Hmm, legacy")
    assert p.conversation_id == "abc123"


@pytest.mark.parametrize("size", [2, 3])
def test_gemini_webchannel_in_tiny_chunks(size):
    fx = json.loads((FIXTURES / "gemini_webchannel.json").read_text(encoding="utf-8"))
    p = _run(GeminiParser(), _resplit("".join(fx["chunks"]), size))
    assert p.snapshot()[0] == fx["text"]
    assert p.conversation_id == fx["conversation_id"]


def test_gemini_stream_shorter_than_the_prefix():
    p = GeminiParser()
    p.feed("\n")
    p.feed(")]")
    p.finish()  # decided here; nothing to decode, and no error
    assert p.snapshot() == ("", "") and p.error is None and not p.done


def test_provider_lifecycle_metadata_and_catalog_filter():
    verified = {"chatgpt", "gemini", "perplexity"}
    providers = list_providers(include_experimental=True)
    assert len(providers) == 12
    assert {p.name for p in providers if p.status == "verified"} == verified
    for p in providers:
        assert p.status in ("verified", "partial", "experimental")
        assert isinstance(p.verified_scopes, tuple)
        assert isinstance(p.status_note, str)
        assert p.tested is (p.status in ("verified", "partial"))
    assert not DuckAI().supports_login
    assert "search" in Gemini().modes
    assert {p.name for p in list_providers(include_experimental=False)} == verified


class LoginPage:
    def __init__(self, url: str, result: object) -> None:
        self.url = url
        self.result = result

    async def evaluate(self, _js: str) -> object:
        if isinstance(self.result, Exception):
            raise self.result
        return self.result


@pytest.mark.parametrize("provider", [ChatGPT(), Perplexity(), Claude()])
@pytest.mark.parametrize("result", [None, RuntimeError("network down")])
async def test_login_check_returns_none_on_network_or_fetch_error(provider, result):
    page = LoginPage(provider.home_url, result)
    assert await provider.check_login(page) is None


async def test_wait_ready_fast_fails_on_login_gate_without_composer():
    class Gated(Provider):
        name = "gated"
        title = "Gated"
        login_gate_selectors = ("button.sign-in",)

    page = FakePage(elements={"button.sign-in": [FakeElement("Sign in")]})
    with pytest.raises(NotLoggedIn):
        await Gated().wait_ready(page, timeout=1)


def test_dom_structural_regressions():
    js = dom._DISCOVER_OPENERS
    assert "region && region.contains(e)" in js
    assert "radix-" in js
    assert "chip" in dom._ATTACH_STATE
    assert "aria-label" in dom._ATTACH_STATE
    assert "close" in dom._ATTACH_STATE and "remove" in dom._ATTACH_STATE
    assert "delete" in dom._ATTACH_STATE
    assert re.search(dom._ACTIVE_CLASS_RE, "active")
    assert not re.search(dom._ACTIVE_CLASS_RE, "inactive")


def test_limit_regex_requires_context_for_try_again():
    assert health.limit_snippet("The service says try again later.") is None
    assert health.limit_snippet("Rate limit reached. Try again in 30 minutes.") is not None


# -- generic (Grok and the last-resort keys) -------------------------------------------------------


@pytest.mark.parametrize("size", [None, 1, 7])
def test_grok_conversation_id_on_its_own_line(size):
    stream = (
        '{"result": {"conversation": {"conversationId": "grok-conv-1", "title": "New conversation"}}}\n'
        '{"result": {"response": {"token": "Hi", "isThinking": false}}}\n'
        '{"result": {"response": {"token": " there", "isThinking": false}}}\n'
        '{"result": {"response": {"modelResponse": {"message": "Hi there"}}}}\n'
    )
    p = _run(GenericParser(), _resplit(stream, size))
    assert p.conversation_id == "grok-conv-1"
    assert p.snapshot() == ("Hi there", "")
    assert p.done


@pytest.mark.parametrize("size", [None, 1, 7])
def test_generic_last_resort_cumulative_text_is_not_duplicated(size):
    stream = "".join(
        f"data: {json.dumps({'text': t})}\n\n" for t in ("Hel", "Hello", "Hello wor", "Hello world", "Hello world")
    )
    p = _run(GenericParser(), _resplit(stream, size))
    assert p.snapshot() == ("Hello world", "")


@pytest.mark.parametrize("size", [None, 1, 7])
def test_generic_last_resort_deltas_still_append(size):
    stream = "".join(f"data: {json.dumps({'content': t})}\n\n" for t in ("Hel", "lo", " wor", "ld"))
    p = _run(GenericParser(), _resplit(stream, size))
    assert p.snapshot() == ("Hello world", "")


@pytest.mark.parametrize("size", [None, 1, 7])
def test_generic_repeated_short_delta_and_vercel_metadata_lines(size):
    stream = "".join(
        f"data: {json.dumps({'content': t})}\n\n" for t in ("0", "0")
    ) + 'data: 3:"metadata"\n\ndata: 9:["tool-call"]\n\n'
    p = _run(GenericParser(), _resplit(stream, size))
    assert p.snapshot() == ("0", "")


# -- base: is_generating -------------------------------------------------------------------------


class _StopSite(Provider):
    name = "fake"
    title = "Fake"
    stop_selectors = ("button.stop",)


async def test_is_generating_counts_only_visible_stop_buttons():
    prov = _StopSite()
    assert not await prov.is_generating(FakePage())
    assert not await prov.is_generating(FakePage(elements={"button.stop": [FakeElement(visible=False)]}))
    assert await prov.is_generating(FakePage(elements={"button.stop": [FakeElement(visible=True)]}))
    hidden_then_shown = [FakeElement(visible=False), FakeElement(visible=True)]
    assert await prov.is_generating(FakePage(elements={"button.stop": hidden_then_shown}))


async def test_is_generating_survives_selector_errors():
    prov = _StopSite()
    assert not await prov.is_generating(FakePage(broken={"button.stop"}))
    page = FakePage(elements={GENERIC_STOP_SELECTORS[0]: [FakeElement()]}, broken={"button.stop"})
    assert await prov.is_generating(page)  # the next selectors are still checked


async def test_chatgpt_image_mode_uses_url_hint_when_menu_unavailable():
    from chatmux.providers.chatgpt import ChatGPT

    cg = ChatGPT()
    page = FakePage(cg.home_url + "?hints=picture_v2")
    warnings: list[str] = []
    await cg.apply_options(page, AskOptions(mode="image"), warnings)
    assert any("?hints=picture_v2" in w for w in warnings)
    assert "[data-testid='generated-image-gallery']" in cg.assistant_selectors
    assert "[data-response-body]" in cg.assistant_selectors
