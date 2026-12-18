"""Qwen Chat adapter (https://chat.qwen.ai/).

Status: NOT tested (``tested = False``). The site was blocked on the development network; the stream
format comes from public reverse-engineering notes and is covered only by a synthetic test
(tests/test_parsers.py). Selectors are guesses too. ``supports_anonymous`` is set, also unverified.

Answer stream (``stream_pattern``, POST, ``single``): SSE from ``/api/v2/chat/completions`` (``v2/``
optional). OpenAI-like ``choices[0].delta`` events with ``content`` and a ``phase``:

* a ``{"response.created": {"chat_id", "response_id"}}`` event: ``chat_id`` is the conversation id
  (the ``/c/<id>`` URL), ``response_id`` goes to ``meta``;
* ``phase`` "think" / "thinking" / "thinking_summary" / "reasoning" -> reasoning; none / "" / "answer" ->
  answer; deltas with any other phase are ignored;
* ``{"success": false, ...}`` or ``{"error": ...}`` -> error.

There is no end marker: the answer ends when the request completes. Sources and media are not extracted
from the stream (generated images are collected from the DOM). Login: a ``token`` in localStorage.

If it breaks (expected on the first live run): ``chatmux capture qwen``, then compare the events with
``QwenParser._handle`` (phase names especially); thinking / search / image / video / research are composer
toggle buttons found by their text (``click_toggle_button``).
"""

from __future__ import annotations

from typing import Any

from playwright.async_api import Page

from ..streams import SSEReader, iter_sse_json
from ..types import AskOptions
from .base import Provider, StreamParser

# delta.phase values that carry reasoning vs the answer; deltas with any other phase are dropped
_THINK_PHASES = {"think", "thinking", "thinking_summary", "reasoning"}
_ANSWER_PHASES = {None, "", "answer"}


class QwenParser(StreamParser):
    """Decodes chat.qwen.ai ``/api/v2/chat/completions`` (OpenAI-like deltas with a ``phase``)."""

    def __init__(self) -> None:
        super().__init__()
        self._sse = SSEReader()
        self._text = ""
        self._think = ""

    def feed(self, text: str) -> None:
        for _event, obj in iter_sse_json(self._sse, text):
            self._handle(obj)

    def finish(self) -> None:
        for _event, obj in iter_sse_json(self._sse, None):
            self._handle(obj)

    def _handle(self, obj: Any) -> None:
        if not isinstance(obj, dict):
            return
        created = obj.get("response.created")
        if isinstance(created, dict):
            self.conversation_id = created.get("chat_id") or self.conversation_id
            self.meta["response_id"] = created.get("response_id")
            return
        if obj.get("success") is False or obj.get("error"):
            err = obj.get("error") or obj.get("data") or obj
            self.error = err.get("message") if isinstance(err, dict) and err.get("message") else str(err)[:300]
            self.done = True
            return
        choices = obj.get("choices")
        if not isinstance(choices, list) or not choices:
            return
        delta = choices[0].get("delta") or choices[0].get("message") or {}  # "message" in non-streamed replies
        content = delta.get("content")
        if not isinstance(content, str) or not content:
            return
        phase = delta.get("phase")
        if phase in _THINK_PHASES:
            self._think += content
        elif phase in _ANSWER_PHASES:
            self._text += content

    def snapshot(self) -> tuple[str, str]:
        return self._text, self._think


class Qwen(Provider):
    name = "qwen"
    title = "Qwen Chat"
    home_url = "https://chat.qwen.ai/"
    login_url = "https://chat.qwen.ai/auth?action=signin"
    hosts = ("chat.qwen.ai",)
    cookie_domain_regex = r"(^|\.)qwen\.ai$"
    origins = ("https://chat.qwen.ai",)
    supports_anonymous = True
    status = "experimental"
    status_note = "Unverified experimental adapter written from public format notes."
    good_for = "free Qwen models, thinking mode, image & video generation, web search"
    stream_pattern = r"/api/(?:v2/)?chat/completions"
    composer_selectors = ("textarea#chat-input", "textarea.message-input-textarea", "textarea")
    send_selectors = ("button#send-message-button", "button.send-button")
    assistant_selectors = (".response-message-content", "#response-content-container")
    conversation_url_template = "https://chat.qwen.ai/c/{id}"
    conversation_url_regex = r"chat\.qwen\.ai/c/([0-9a-f]{8}-[0-9a-f-]{27,})"
    model_menu_openers = ("#model-selector-0-button", "button[aria-label*='model' i]")
    mode_items = {"search": ("Search",), "image": ("Image Generation", "Image"), "video": ("Video Generation", "Video"),
                  "research": ("Deep Research",)}  # composer toggle buttons
    thinking_toggle = ("Thinking",)
    modes = ("chat", "search", "image", "video", "research")
    model_hint = "a name from the model menu, e.g. 'qwen3-max' (see `chatmux options qwen`)"

    def make_parser(self) -> StreamParser:
        return QwenParser()

    async def apply_options(self, page: Page, opts: AskOptions, warnings: list[str]) -> str | None:
        # Model from the model menu; thinking (on above "low") and the modes are composer toggle buttons.
        chosen = await self.choose_model(page, opts.model, warnings) if opts.model else None
        if opts.thinking:
            on = opts.thinking.lower() not in ("off", "low")
            if await self.click_toggle_button(page, self.toggle_wants(opts.thinking), on) is None:
                warnings.append("Qwen: Thinking toggle not found.")
        mode = (opts.mode or "chat").lower()
        if mode != "chat" and await self.click_toggle_button(page, self.wants("mode", mode), True) is None:
            warnings.append(f"Qwen: {mode} toggle not found.")
        await self.apply_tools(page, opts, warnings)
        return chosen

    async def check_login(self, page: Page) -> bool | None:
        # logged in = a non-empty token in localStorage (False if absent, None if storage unreadable)
        if not self.owns_url(page.url):
            return None
        if "/auth" in page.url:
            return False
        try:
            res = await page.evaluate(
                """() => {
                    try {
                        const tok = localStorage.getItem('token');
                        return !!(tok && tok !== 'null' && tok !== 'undefined');
                    } catch {
                        return null;
                    }
                }"""
            )
            return res if isinstance(res, bool) else None
        except Exception:
            return None
