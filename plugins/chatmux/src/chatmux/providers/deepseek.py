"""DeepSeek adapter (https://chat.deepseek.com/).

Status: NOT tested (``tested = False``). The site was blocked on the development network; the stream
format comes from public reverse-engineering notes and is covered only by a synthetic test
(tests/test_parsers.py). Selectors are guesses too. Login required (``supports_anonymous = False``).

Answer stream (``stream_pattern``, POST, ``single``): SSE from ``/api/v0/chat/completion`` (also
``regenerate``, ``edit_message``, ``resume_stream``). The page computes whatever proof-of-work or tokens
the request needs; we only read the response.

* ``event: ready`` / ``update_session`` / ``title`` / ``close``: bookkeeping; ``response_message_id`` ->
  ``meta``.
* Data events are ``{"p", "o", "v"}`` patches (``streams.PatchDoc``) over ``{"response": {"fragments":
  [{"type": "THINK" | "RESPONSE", "content": ...}], "status": ...}}``. Ops are APPEND / SET / BATCH; an
  event with a path but no ``o`` appends a string to a ``.../content`` path and sets anything else
  (``_deepseek_default_op``); an event with only ``v`` continues the previous path and op (the very
  first one is the whole document).
* Answer = RESPONSE fragments, reasoning (DeepThink) = THINK fragments. Older streams used
  ``response/content`` + ``response/thinking_content``, or OpenAI-like ``choices[].delta``; both still work.
* Done when ``response.status`` becomes ``FINISHED``. Errors come as ``{"code", "msg"}``.

The parser does not set ``conversation_id``: it comes from the page URL ``/a/chat/s/<uuid>``. Sources and
media are not extracted. Login: a ``userToken`` in localStorage.

If it breaks (expected on the first live run): ``chatmux capture deepseek``, then compare the patch paths
and fragment types with ``_handle`` / ``snapshot``; DeepThink and Search are composer toggle buttons
(``click_toggle_button``), not menus.
"""

from __future__ import annotations

from typing import Any

from playwright.async_api import Page

from ..streams import PatchDoc, SSEReader, iter_sse_json
from ..types import AskOptions
from .base import Provider, StreamParser


def _deepseek_default_op(path: str, value: Any, current: Any) -> str:
    # `{"p": "response/content", "v": "Hi"}` without an op appends text; anything else is a set.
    if isinstance(value, str) and isinstance(current, str) and path.rstrip("/").endswith("content"):
        return "APPEND"
    return "SET"


class DeepSeekParser(StreamParser):
    """Decodes ``/api/v0/chat/completion``.

    Current format: a patch stream over ``{"response": {"fragments": [{"type": "THINK"|"RESPONSE",
    "content": ...}]}}`` with APPEND/SET/BATCH ops. Older formats (``response/content`` +
    ``response/thinking_content`` paths, or OpenAI-like ``choices[].delta``) are handled too.
    """

    def __init__(self) -> None:
        super().__init__()
        self._sse = SSEReader()
        self._doc = PatchDoc(default_op=_deepseek_default_op)
        self._legacy_text = ""  # OpenAI-like choices[].delta streams only
        self._legacy_think = ""

    def feed(self, text: str) -> None:
        for event, obj in iter_sse_json(self._sse, text):
            self._handle(event, obj)

    def finish(self) -> None:
        for event, obj in iter_sse_json(self._sse, None):
            self._handle(event, obj)

    def _handle(self, event: str | None, obj: Any) -> None:
        if not isinstance(obj, dict):
            return
        if event in ("ready", "update_session", "title", "close"):
            if obj.get("response_message_id") is not None:
                self.meta["response_message_id"] = obj["response_message_id"]
            return
        if obj.get("code") and obj.get("msg"):
            self.error = f"{obj.get('code')}: {obj.get('msg')}"
            self.done = True
            return
        if isinstance(obj.get("choices"), list) and obj["choices"]:
            delta = obj["choices"][0].get("delta") or {}
            content = delta.get("content")
            if isinstance(content, str):
                if delta.get("type") == "thinking":
                    self._legacy_think += content
                else:
                    self._legacy_text += content
            return
        if PatchDoc.is_patch_event(obj):
            self._doc.apply_event(obj)
            root = self._doc.root
            status = (root.get("response") or {}).get("status") if isinstance(root, dict) else None
            # FINISHED either lands in the document, or comes as a bare value on a .../status path
            if status == "FINISHED" or (
                obj.get("v") == "FINISHED" and "status" in str(obj.get("p") or self._doc.last_path or "")
            ):
                self.done = True

    def snapshot(self) -> tuple[str, str]:
        resp = self._doc.root.get("response") if isinstance(self._doc.root, dict) else None
        text, think = "", ""
        if isinstance(resp, dict):
            frags = resp.get("fragments")
            if isinstance(frags, list):
                for f in frags:
                    if not isinstance(f, dict) or not isinstance(f.get("content"), str):
                        continue
                    ftype = str(f.get("type", "")).upper()  # fragments of any other type are skipped
                    if ftype in ("THINK", "THINKING"):
                        think += f["content"]
                    elif ftype in ("RESPONSE", "TEXT", "ANSWER", ""):
                        text += f["content"]
            else:  # older format: one content string and one thinking string
                text = resp.get("content") or ""
                think = resp.get("thinking_content") or ""
        return (text or self._legacy_text), (think or self._legacy_think)


class DeepSeek(Provider):
    name = "deepseek"
    title = "DeepSeek"
    home_url = "https://chat.deepseek.com/"
    login_url = "https://chat.deepseek.com/sign_in"
    hosts = ("chat.deepseek.com",)
    cookie_domain_regex = r"(^|\.)deepseek\.com$"
    origins = ("https://chat.deepseek.com",)
    supports_anonymous = False
    status = "experimental"
    status_note = "Unverified experimental adapter written from public format notes; requires login."
    good_for = "strong reasoning (DeepThink), math, coding, web search"
    stream_pattern = r"/api/v0/chat/(?:completion|regenerate|edit_message|resume_stream)(?:\?|$)"
    # no send / stop / menu selectors: Enter sends, GENERIC_STOP_SELECTORS cover the stop button
    composer_selectors = ("textarea#chat-input", "textarea[placeholder]", "textarea")
    assistant_selectors = (".ds-markdown",)
    conversation_url_template = "https://chat.deepseek.com/a/chat/s/{id}"
    conversation_url_regex = r"/a/chat/s/([0-9a-f]{8}-[0-9a-f-]{27,})"
    mode_items = {"search": ("Search",)}  # composer toggle buttons
    thinking_toggle = ("DeepThink", "Deep Think")
    modes = ("chat", "search")
    model_hint = "thinking='high' turns on DeepThink; mode='search' turns on Search"

    def make_parser(self) -> StreamParser:
        return DeepSeekParser()

    async def apply_options(self, page: Page, opts: AskOptions, warnings: list[str]) -> str | None:
        # No model menu: the only "model" choice is DeepThink on (thinking above low) or off.
        if opts.thinking:
            on = opts.thinking.lower() not in ("off", "low")
            if await self.click_toggle_button(page, self.toggle_wants(opts.thinking), on) is None:
                warnings.append("DeepSeek: DeepThink toggle not found.")
        mode = (opts.mode or "chat").lower()
        if mode == "search":
            if await self.click_toggle_button(page, self.wants("mode", "search"), True) is None:
                warnings.append("DeepSeek: Search toggle not found.")
        elif mode != "chat":
            warnings.append(f"DeepSeek: mode {mode!r} not applied (not offered).")
        if opts.model:
            warnings.append("DeepSeek: model choice is DeepThink on/off; use thinking=... instead.")
        await self.apply_tools(page, opts, warnings)
        return None

    async def check_login(self, page: Page) -> bool | None:
        # logged in = a non-empty userToken in localStorage (False if absent, None if storage unreadable)
        if not self.owns_url(page.url):
            return None
        if "/sign_in" in page.url:
            return False
        try:
            res = await page.evaluate(
                """() => {
                    try {
                        const tok = localStorage.getItem('userToken');
                        return !!(tok && tok !== 'null' && tok !== 'undefined');
                    } catch {
                        return null;
                    }
                }"""
            )
            return res if isinstance(res, bool) else None
        except Exception:
            return None
