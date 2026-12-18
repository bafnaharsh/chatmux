"""Best-effort decoder + adapters for providers that could not be verified live.

``GenericParser`` understands the stream shapes these apps are publicly documented to use
(OpenAI-style deltas, Grok's NDJSON tokens, Copilot WebSocket events, Z.ai / Open-WebUI
deltas, Kimi blocks, duck.ai SSE, Vercel AI data-stream lines, Anthropic-style events).
If an adapter's network pattern is stale, the engine falls back to reading the answer
from the page (``source == "dom"``), so these still work — just less precisely.
Run ``chatmux capture <provider>`` to record the real traffic and tighten an adapter.

Status: every adapter here is ``tested = False`` (grok, mistral, kimi, zai, copilot, duckai). The sites
were blocked on the development network, so URLs, stream patterns and selectors all come from public
notes and have never been exercised; there are no recorded fixtures for them yet. Expect the first live
run to need fixes (diagnostics bundles are designed for that).

Each adapter is a table of class attributes on ``_Generic``: no site-specific parsing code. One parser
for all of them means a line is matched against every known shape, in a fixed order (see
``GenericParser._obj``); when a site gets a real fixture and its own quirks, give it a dedicated parser.

Endpoints assumed per site (all ``single`` POST unless noted):

* grok: ``/rest/app-chat/conversations/new`` or ``.../<id>/responses``, NDJSON
  ``{"result": {"response": {"token", "isThinking", "modelResponse": {"message"}}}}``; the id comes as
  ``{"result": {"conversation": {"conversationId"}}}``, on its own line or with a response.
* mistral: ``chat.mistral.ai/api/chat`` / ``api/conversation(s)``; the shape is not pinned down, so it
  relies on the generic branches (Vercel AI lines, OpenAI deltas, the last-resort keys).
* kimi: Connect-RPC ``ChatService/Chat`` (JSON inside binary envelopes) or the older
  ``/api/chat/<id>/completion/stream`` SSE (``{"event": "cmpl", "text"}``).
* zai: ``/api/(v<n>/)chat/completions`` Open-WebUI style ``{"data": {"delta_content", "phase"}}``.
* copilot: WebSocket ``/c/api/chat`` (``stream_kind = "ws"``), ``{"event": "appendText", "text"}`` frames.
* duckai: ``/duckchat/v1/chat`` SSE with ``{"role": "assistant", "message"}`` deltas; no accounts.

If it breaks: first check whether the answer came from the page (``source == "dom"``, warning
"network format not recognised"): then ``stream_pattern`` / ``stream_method`` / ``stream_kind`` miss
the real request; otherwise compare the bundle's ``stream.txt`` with ``GenericParser._obj``.
"""

from __future__ import annotations

import json
import re
from typing import Any

from playwright.async_api import Page

from ..streams import LineReader, dig, iter_json_objects
from .base import Provider, StreamParser

# phase / type values that mark a delta as reasoning rather than answer text
_THINK = {"think", "thinking", "reasoning", "thinking_summary", "thought"}
# top-level keys taken as the conversation id, whatever the site (the last one present wins)
_ID_KEYS = ("conversationId", "conversation_id", "chat_id", "chatId", "thread_id")


class GenericParser(StreamParser):
    """Line-oriented decoder that tries every known stream shape on each line.

    Lines may be SSE (``data:`` / ``event:``), NDJSON, Vercel AI data-stream (``0:"text"``), or text with
    JSON embedded in binary framing (Connect-RPC). Every JSON object found goes through ``_obj``, which
    tries the shapes in order and stops at the first that matches, so the order matters when shapes overlap.

    Assumptions and pitfalls (none verified live):

    * Text fields are treated as deltas and appended. The exception is the last-resort keys (``delta``,
      ``text``, ``token``, ``content``, ``completion`` on an otherwise unrecognised object): a value that
      starts with everything the same key produced so far is taken as a cumulative resend and replaces it
      (only the new tail is added), so a delta that happens to repeat the whole text so far is dropped.
      Grok's ``modelResponse.message`` is the complete final answer (it replaces the accumulated tokens).
    * ``error`` is only recorded while no text has arrived.
    * ``done`` comes from SSE ``event: done``-style names, ``[DONE]``, ``finish_reason``, Grok's final
      message, or ``done`` / ``end`` / ``message_stop`` markers in the JSON; otherwise the engine ends the
      answer when the request ends or the stream goes quiet.
    """

    def __init__(self) -> None:
        super().__init__()
        self._lines = LineReader()
        self._text = ""
        self._think = ""
        self._final: str | None = None  # Grok's complete final message, preferred over the token sum
        self._by_key: dict[str, str] = {}  # last-resort key -> the text it has contributed so far
        self._by_key_mode: dict[str, str] = {}  # "delta" | "cumulative"

    def feed(self, text: str) -> None:
        for line in self._lines.feed(text):
            self._line(line)

    def finish(self) -> None:
        for line in self._lines.feed(None):
            self._line(line)

    def _add(self, value: Any, thinking: bool = False) -> None:
        if isinstance(value, str) and value:
            if thinking:
                self._think += value
            else:
                self._text += value

    def _line(self, line: str) -> None:
        s = line.strip()
        if s.startswith(("id:", "retry:", ":")):
            return
        if s.startswith("event:"):
            if s[6:].strip().lower() in ("done", "end", "close", "complete", "end_of_stream", "finish"):
                self.done = True
            return
        if s.startswith("data:"):
            s = s[5:].strip()
        if s in ("[DONE]", "DONE"):
            self.done = True
            return
        m = re.match(r"^([0-9a-z]):(.+)$", s)  # Vercel AI SDK data stream: 0:"text"  g:"reasoning"
        if m:
            tag = m.group(1)
            if tag in ("0", "g"):
                try:
                    self._add(json.loads(m.group(2)), thinking=tag == "g")
                    return
                except json.JSONDecodeError:
                    pass
            elif tag in ("2", "3", "8", "9", "a", "b", "c", "d", "e", "f"):
                try:
                    json.loads(m.group(2))
                    return
                except json.JSONDecodeError:
                    pass
        try:
            objs = [json.loads(s)]
        except json.JSONDecodeError:
            objs = list(iter_json_objects(s))  # e.g. Connect-RPC frames with binary envelopes
        for obj in objs:
            self._obj(obj)

    def _obj(self, o: Any) -> None:
        # Generic checks first (ids, done, error), then the site-specific shapes; each shape returns.
        if isinstance(o, list):
            for x in o:
                if isinstance(x, (dict, list)):
                    self._obj(x)
            return
        if not isinstance(o, dict):
            return
        for k in _ID_KEYS:
            if isinstance(o.get(k), str) and o[k]:
                self.conversation_id = o[k]
        cid = dig(o, "result", "conversation", "conversationId")  # Grok: may come on a line without a response
        if isinstance(cid, str) and cid:
            self.conversation_id = cid
        if o.get("event") in ("done", "end", "complete") or o.get("type") in ("done", "end", "message_stop") or o.get("done") is True:
            self.done = True
        err = o.get("error")
        if err and not self._text:
            self.error = (err.get("message") if isinstance(err, dict) else str(err))[:300]

        choices = o.get("choices")  # OpenAI style (Z.ai, Qwen-likes, many proxies)
        if isinstance(choices, list) and choices and isinstance(choices[0], dict):
            d = choices[0].get("delta") or choices[0].get("message") or {}
            self._add(d.get("reasoning_content") or d.get("reasoning"), thinking=True)
            self._add(d.get("content"), thinking=str(d.get("phase") or d.get("type") or "").lower() in _THINK)
            if choices[0].get("finish_reason"):
                self.done = True
            return
        data = o.get("data")  # Z.ai / Open-WebUI: {"type": "chat:completion", "data": {"delta_content", "phase"}}
        if isinstance(data, dict) and "delta_content" in data:
            phase = str(data.get("phase") or "").lower()
            self._add(data.get("delta_content"), thinking=phase in _THINK)
            if data.get("done") or phase == "done":
                self.done = True
            return
        if o.get("type") == "content_block_delta":  # Anthropic style
            delta = o.get("delta") or {}
            self._add(delta.get("text"))
            self._add(delta.get("thinking"), thinking=True)
            return
        resp = dig(o, "result", "response")  # Grok NDJSON
        if isinstance(resp, dict):
            self._add(resp.get("token"), thinking=bool(resp.get("isThinking")))
            final = dig(resp, "modelResponse", "message")
            if isinstance(final, str):
                self._final = final
                self.done = True
            return
        if o.get("event") == "appendText":  # Copilot WebSocket
            self._add(o.get("text"))
            return
        if o.get("event") == "cmpl":  # Kimi (legacy SSE)
            self._add(o.get("text"))
            return
        block = o.get("block")  # Kimi (Connect-RPC)
        if isinstance(block, dict):
            self._add(dig(block, "text", "content"))
            self._add(dig(block, "think", "content"), thinking=True)
            return
        if o.get("role") == "assistant" and isinstance(o.get("message"), str):  # duck.ai
            self._add(o["message"])
            return
        for key in ("delta", "text", "token", "content", "completion"):  # last resort
            value = o.get(key)
            if isinstance(value, str):
                if not value:
                    return
                seen = self._by_key.get(key, "")
                mode = self._by_key_mode.get(key)
                if not seen:
                    self._add(value)
                    self._by_key[key] = value
                elif value == seen:
                    continue
                elif mode == "cumulative":
                    if value.startswith(seen):
                        self._add(value[len(seen):])
                        self._by_key[key] = value
                    else:
                        self._add(value)
                        self._by_key[key] = seen + value
                elif mode == "delta":
                    if value == seen:
                        return
                    self._add(value)
                    self._by_key[key] = seen + value
                else:
                    if len(value) > len(seen) and value.startswith(seen):
                        self._by_key_mode[key] = "cumulative"
                        self._add(value[len(seen):])
                        self._by_key[key] = value
                    elif value == seen and len(value) > 4:
                        self._by_key_mode[key] = "cumulative"
                    else:
                        self._by_key_mode[key] = "delta"
                        self._add(value)
                        self._by_key[key] = seen + value
                return

    def snapshot(self) -> tuple[str, str]:
        return (self._final if self._final is not None else self._text), self._think


class _Generic(Provider):
    """Base for the table-only adapters below: unverified, decoded by GenericParser."""

    status = "experimental"
    status_note = "Unverified experimental adapter written from public format notes."

    def make_parser(self) -> StreamParser:
        return GenericParser()


class Grok(_Generic):
    name = "grok"
    title = "Grok"
    home_url = "https://grok.com/"
    login_url = "https://accounts.x.ai/sign-in?redirect=grok-com"
    hosts = ("grok.com",)
    cookie_domain_regex = r"(^|\.)(grok\.com|x\.ai)$"
    origins = ("https://grok.com",)
    good_for = "real-time X/web info, DeepSearch, image generation, fewer refusals"
    stream_pattern = r"/rest/app-chat/conversations/(?:new|[\w-]+/responses)"
    composer_selectors = ("textarea[aria-label*='Grok' i]", "div[contenteditable='true']", "textarea")
    assistant_selectors = (".message-bubble", "[class*='response-content']")
    conversation_url_template = "https://grok.com/c/{id}"
    conversation_url_regex = r"grok\.com/c/([\w-]{8,})"
    model_menu_openers = ("button[aria-label='Model select']", "button[aria-label*='model' i]")
    mode_items = {"research": ("deepsearch", "deep search", "research"), "image": ("image",)}
    thinking_items = {"high": ("think", "expert"), "max": ("heavy", "expert"), "off": ("fast",), "low": ("fast",)}
    tools_menu_openers = ("button[aria-label*='tools' i]",)
    modes = ("chat", "research", "image")
    model_hint = "model menu entry, e.g. 'fast', 'expert', 'heavy'"


class Mistral(_Generic):
    name = "mistral"
    title = "Le Chat (Mistral)"
    home_url = "https://chat.mistral.ai/chat"
    login_url = "https://chat.mistral.ai/login"
    hosts = ("chat.mistral.ai",)
    cookie_domain_regex = r"(^|\.)mistral\.ai$"
    origins = ("https://chat.mistral.ai",)
    good_for = "fast answers, Flash Answers, image generation, EU-hosted"
    stream_pattern = r"chat\.mistral\.ai/api/(?:chat|conversations?)\b"
    composer_selectors = ("textarea[name='message.text']", "div[contenteditable='true']", "textarea")
    assistant_selectors = ("[data-message-author-role='assistant']", ".prose")
    conversation_url_template = "https://chat.mistral.ai/chat/{id}"
    conversation_url_regex = r"chat\.mistral\.ai/chat/([\w-]{8,})"
    model_menu_openers = ("button[aria-label*='model' i]", "button[data-testid*='model' i]")
    tools_menu_openers = ("button[aria-label*='tools' i]",)
    mode_items = {"search": ("web search",), "image": ("image generation",), "research": ("research",), "canvas": ("canvas",)}
    thinking_items = {"high": ("think",), "max": ("think",)}
    modes = ("chat", "search", "image", "research", "canvas")


class Kimi(_Generic):
    name = "kimi"
    title = "Kimi"
    home_url = "https://www.kimi.com/"
    login_url = "https://www.kimi.com/"
    hosts = ("kimi.com", "www.kimi.com", "kimi.moonshot.cn")
    cookie_domain_regex = r"(^|\.)(kimi\.com|moonshot\.cn)$"
    origins = ("https://www.kimi.com",)
    good_for = "very long documents, agentic research, strong coding (K2)"
    stream_pattern = r"ChatService/Chat|/api/chat/[\w-]+/completion/stream"  # Connect-RPC | legacy SSE
    composer_selectors = (".chat-input-editor[contenteditable='true']", "div[contenteditable='true']", "textarea")
    assistant_selectors = (".segment-assistant", ".markdown-container")
    conversation_url_template = "https://www.kimi.com/chat/{id}"
    conversation_url_regex = r"kimi\.com/chat/([\w-]{8,})"
    model_menu_openers = ("button[aria-label*='model' i]", "[data-testid*='model' i]")
    tools_menu_openers = ("button[aria-label*='tools' i]", "button[aria-label*='research' i]")
    mode_items = {"research": ("researcher", "research"), "search": ("search",)}
    thinking_items = {"high": ("thinking",), "max": ("thinking",)}
    modes = ("chat", "search", "research")


class ZAI(_Generic):
    name = "zai"
    title = "Z.ai (GLM)"
    home_url = "https://chat.z.ai/"
    login_url = "https://chat.z.ai/auth"
    hosts = ("chat.z.ai",)
    cookie_domain_regex = r"(^|\.)z\.ai$"
    origins = ("https://chat.z.ai",)
    supports_anonymous = True
    good_for = "free GLM models, coding, slides/full-stack generation"
    stream_pattern = r"/api/(?:v\d+/)?chat/completions"
    composer_selectors = ("textarea#chat-input", "textarea")
    assistant_selectors = (".chat-assistant", "#response-content-container")
    conversation_url_template = "https://chat.z.ai/c/{id}"
    conversation_url_regex = r"chat\.z\.ai/c/([\w-]{8,})"
    model_menu_openers = ("button[aria-label*='Select a model' i]", "#model-selector-0-button")
    tools_menu_openers = ("button[aria-label*='tools' i]",)
    mode_items = {"search": ("web search", "search")}
    thinking_items = {"high": ("deep think", "thinking"), "max": ("deep think",)}
    modes = ("chat", "search")


class Copilot(_Generic):
    name = "copilot"
    title = "Microsoft Copilot"
    home_url = "https://copilot.microsoft.com/"
    login_url = "https://copilot.microsoft.com/"
    hosts = ("copilot.microsoft.com", "copilot.com")
    cookie_domain_regex = r"(^|\.)(copilot\.microsoft\.com|copilot\.com|microsoft\.com|live\.com)$"
    origins = ("https://copilot.microsoft.com",)
    supports_anonymous = True
    good_for = "free GPT-class answers, Think Deeper, image generation"
    stream_pattern = r"/c/api/chat"  # matched against the WebSocket URL
    stream_method = None  # WebSocket: no HTTP method to check
    stream_kind = "ws"  # each received frame is fed to the parser as one line
    composer_selectors = ("textarea#userInput", "textarea")
    assistant_selectors = ("[data-content='ai-message']", "[class*='ai-message']")
    conversation_url_regex = r"/chats/([\w-]{8,})"
    conversation_url_template = "https://copilot.microsoft.com/chats/{id}"
    model_menu_openers = ("button[aria-label*='mode' i]",)
    tools_menu_openers = ("button[aria-label*='tools' i]", "button[aria-label*='plus' i]", "button[aria-label*='add' i]")
    thinking_items = {"high": ("think deeper",), "max": ("think deeper", "deep research")}
    mode_items = {"research": ("deep research",), "image": ("create image", "image")}
    modes = ("chat", "research", "image")


class DuckAI(_Generic):
    name = "duckai"
    title = "Duck.ai"
    home_url = "https://duck.ai/"
    login_url = "https://duck.ai/"
    hosts = ("duck.ai", "duckduckgo.com")
    cookie_domain_regex = r"(^|\.)(duck\.ai|duckduckgo\.com)$"
    origins = ("https://duck.ai",)
    supports_anonymous = True
    supports_login = False
    status_note = "Unverified experimental adapter written from public format notes; no login supported."
    good_for = "private, no-account access to several small models (GPT mini, Claude Haiku, Llama, Mistral)"
    stream_pattern = r"/duckchat/v1/chat"
    composer_selectors = ("textarea[name='user-prompt']", "textarea")
    popup_selectors = ("button:has-text('Agree and Continue')", "button:has-text('Get Started')")
    assistant_selectors = ("[class*='assistant']", ".prose")
    model_menu_openers = ("button[aria-label*='model' i]", "button[data-testid*='model' i]")
    modes = ("chat",)
    model_hint = "model menu entry, e.g. 'gpt', 'claude', 'llama', 'mistral'"

    async def check_login(self, page: Page) -> bool | None:
        return False  # duck.ai has no accounts (supports_login=False): never logged in
