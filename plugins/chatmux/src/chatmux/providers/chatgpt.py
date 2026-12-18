"""ChatGPT adapter (https://chatgpt.com/, formerly chat.openai.com).

Status: ``tested``. Verified live Dec 2026 while logged out: chat, web search with sources, follow-ups in
the same tab, and two isolated accounts. The logged-in SSE format was not part of that run; it is covered
by a synthetic test in tests/test_parsers.py.

Answer stream (``stream_pattern``, POST, ``single``); the page builds the request and its tokens itself:

* Logged in: SSE from ``/backend-api/f/conversation`` (or ``/backend-api/conversation``,
  ``/backend-anon/...``). The "delta_encoding v1" format sends the message document as ``{"p": "", "o":
  "add", "v": {"message": ..., "conversation_id": ...}}``, then ``{"p", "o", "v"}`` patch ops that
  ``streams.PatchDoc`` applies (an event without ``p``/``o`` repeats the previous path and op; ``"o": "patch"``
  is a batch). Legacy streams send whole ``{"message": ...}`` snapshots instead. Done on
  ``{"type": "message_stream_complete"}`` or ``data: [DONE]``. Answer = assistant messages with text
  content addressed to everyone; reasoning = ``thoughts`` content; model = ``metadata.model_slug``.
* Logged out: NDJSON from ``/unauth-mweb/conversation/updates`` (``/mweb/`` and ``/backend-api/`` variants
  match too): ``control`` events (``conversation-id``, ``turn-latency`` with the model tag,
  ``terminal-received`` = done), ``content`` events per ``messageId``, and a final ``{"type": "end"}``.
  ``content.markdown`` is usually empty: the text is in ``dil.fallbackMarkdown`` (cumulative, re-escaped;
  see ``_unescape_fallback``). Web-search citations come from ``content.references`` (``url``,
  ``approvedUrls``, ``data.safe_urls``), with ChatGPT's ``?utm_source=chatgpt.com`` stripped.

Both formats are read line by line, so one parser handles either without knowing which request matched.
Conversation ids come from the stream (SSE ``conversation_id`` / NDJSON control events) and the page URL
(``/c/<uuid>`` logged in, ``/uc/<uuid>`` logged out).

Quirks:

* Logged-out sessions sometimes end the stream with a status-only line such as ``{"status": "TIMED_OUT"}``
  while the page shows "Unable to connect". The parser turns that into ``error`` + ``done`` so the ask
  fails fast. Seen for prompts with fenced code blocks shortly before the session got blocked; root
  cause unknown.
* Logged-out ChatGPT cannot reopen an older conversation by URL; only the chat still open in the tab
  continues (the engine's reopen check reports this).
* The logged-out long-poll can match ``stream_pattern`` early and count as "started", which skips the
  engine's send-retry logic (docs/ARCHITECTURE.md, known issues).
* Options mostly go into the new-chat URL (``?model=``, ``?temporary-chat=true``, ``?hints=``); the
  logged-out UI ignores some hints, so ``apply_options`` also switches the mode on in the "+" menu. Model
  names that are not slugs (a space or "/") and models on follow-ups are picked in the model menu instead.

If it breaks: no text but a captured stream -> compare ``stream.txt`` in the diagnostics bundle with
``_line`` / ``_ndjson`` / ``_sse``; "did not start answering" -> ``stream_pattern`` or the composer /
``send_selectors``; options not found -> ``menu_item_selectors`` (the mobile-web "+" menu is a popover of
plain buttons, not ARIA menu items), ``mode_items``, ``thinking_items``.
"""

from __future__ import annotations

import json
import re
from typing import Any
from urllib.parse import urlencode

from playwright.async_api import Page

from .. import catalog
from ..streams import LineReader, PatchDoc, dig
from ..types import AskOptions
from .base import Provider, StreamParser


# Punctuation the fallback markdown backslash-escapes needlessly (``Sort\:``, ``\-``).
_OVER_ESCAPED = re.compile(r"\\([:\-.!#+()=<>|{}])")
# Fenced blocks (an unclosed fence runs to the end, as mid-stream) and inline code: left untouched.
# The capturing group makes re.split put code spans at the odd indexes.
_CODE_SPANS = re.compile(r"(```.*?(?:```|$)|`[^`\n]*`)", re.S)
# JSX citation/entity/link tags emitted in logged-in SSE answer parts.
_CITE_TAG = re.compile(r"[ \t]*<Cite\b[^>]*/>([ \t]*)")
_INLINE_JSX_TAG = re.compile(r"<(?P<tag>Entity|Link)\b(?P<attrs>[^>]*?)\s*/>")
_ATTR_RE = re.compile(r'\b(?P<name>value|title)\s*=\s*"(?P<val>[^"]*)"')


def _clean_url(url: str) -> str:
    """Strip ChatGPT's ``utm_source=chatgpt.com`` tracking query parameter."""
    url = re.sub(r"([?&])utm_source=chatgpt\.com(?:&|$)", r"\1", url)
    return url.rstrip("?&")


def _replace_inline_jsx(m: re.Match[str]) -> str:
    """Turn ``<Entity value="X" .../>`` and ``<Link title="Y" .../>`` into plain text."""
    want = "value" if m.group("tag") == "Entity" else "title"
    for attr in _ATTR_RE.finditer(m.group("attrs")):
        if attr.group("name") == want:
            return attr.group("val")
    return ""


def _strip_cite_tags(text: str) -> str:
    """Clean ``<Cite .../>``, ``<Entity .../>`` and ``<Link .../>`` JSX tags outside code spans."""
    parts = _CODE_SPANS.split(text)
    for i in range(0, len(parts), 2):
        part = _INLINE_JSX_TAG.sub(_replace_inline_jsx, parts[i])
        parts[i] = _CITE_TAG.sub(lambda m: " " if m.group(0)[0] in " \t" and m.group(1) else "", part)
    return "".join(parts)


def _unescape_fallback(md: str) -> str:
    """The anonymous stream's ``fallbackMarkdown`` is re-serialised and over-escapes
    punctuation (``Sort\\:``, ``\\-``). Undo that outside code spans."""
    parts = _CODE_SPANS.split(md)
    out = []
    for i, part in enumerate(parts):
        if not i % 2:
            part = _OVER_ESCAPED.sub(r"\1", part)
            part = re.sub(r"(?<=[.!?])[ \t]+\.(?=\s|$)", "", part)  # " ." left where a citation pill was
        out.append(part)
    return "".join(out)


class ChatGPTParser(StreamParser):
    """Decodes every ChatGPT web stream format seen so far:

    * logged-in ``/backend-api/f/conversation`` SSE with "delta_encoding v1" patches
      (``{"p": "", "o": "add", "v": {"message": ...}}`` then ``{"p": ".../parts/0", "o": "append", "v": "..."}``)
    * the legacy SSE stream of full ``{"message": ...}`` snapshots
    * the anonymous mobile-web ``/unauth-mweb/conversation/updates`` NDJSON stream
      (``{"type": "content", "messageId", "mode": "replace"|"append", "markdown", "dil": {"fallbackMarkdown"}}``,
      ``{"type": "control", "detail": {"kind": "conversation-id" | "terminal-received"}}``, ``{"type": "end"}``)
    """

    def __init__(self) -> None:
        super().__init__()
        # ChatGPT's SSE events are single "data:" lines, so a plain line reader serves SSE and NDJSON alike.
        self._lines = LineReader()
        self._doc = PatchDoc()
        self._messages: dict[str, dict[str, Any]] = {}  # SSE message id -> latest message dict
        self._order: list[str] = []  # first-seen order of _messages
        self._nd: dict[str, dict[str, str]] = {}  # NDJSON messageId -> {"markdown", "fallback"}
        self._nd_order: list[str] = []

    def feed(self, text: str) -> None:
        for line in self._lines.feed(text):
            self._line(line)

    def finish(self) -> None:
        for line in self._lines.feed(None):
            self._line(line)

    def _line(self, line: str) -> None:
        # Routing: "data:" lines are SSE; bare JSON lines are NDJSON when they carry a known "type", a
        # long-poll status when they hold only status/message/detail, else an SSE-style object (e.g. a
        # plain JSON error body). Other typed NDJSON lines (e.g. "reasoning" progress) end up ignored.
        if line.startswith("event:") or line.startswith(":"):
            return
        if line.startswith("data:"):
            payload = line[5:].strip()
            if payload == "[DONE]":
                self.done = True
                return
            try:
                self._sse(json.loads(payload))
            except json.JSONDecodeError:
                pass
            return
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            return
        if isinstance(obj, dict) and obj.get("type") in ("control", "content", "state", "shared", "end", "error"):
            self._ndjson(obj)
        elif (
            isinstance(obj, dict)
            and isinstance(obj.get("status"), str)
            and not isinstance(obj.get("message"), dict)
            and not PatchDoc.is_patch_event(obj)
            and "choices" not in obj
        ):
            # the anonymous long-poll gave up, e.g. {"status": "TIMED_OUT"}; the page shows "Unable to connect"
            if obj["status"].upper() not in ("OK", "SUCCESS", "COMPLETE", "COMPLETED", "FINISHED"):
                self.error = (
                    f"ChatGPT's answer stream ended with status {obj['status']} (the page shows 'Unable to connect'); "
                    "the site may be refusing this session or this prompt"
                )
                self.done = True
        else:
            self._sse(obj)

    # -- anonymous mobile-web NDJSON ---------------------------------------------------

    def _ndjson(self, obj: dict[str, Any]) -> None:
        # "state" and "shared" lines carry page state / HTML templates and are ignored.
        t = obj["type"]
        if t == "end":
            self.done = True
        elif t == "error":  # nothing useful follows: end now instead of waiting for the request to end
            self.error = str(obj.get("message") or obj.get("detail") or obj)[:300]
            self.done = True
        elif t == "control":
            d = obj.get("detail") or {}
            kind = d.get("kind")
            if d.get("conversationId"):  # on "conversation-id", "resume-token" and "terminal-received"
                self.conversation_id = d["conversationId"]
            if kind == "terminal-received":
                self.done = True
                if d.get("terminalKind") not in (None, "complete"):
                    self.meta["terminal"] = d.get("terminalKind")
            elif kind == "turn-latency":
                tags = dig(d, "turnLatency", "tags") or {}
                if tags.get("requested_model_experience"):  # e.g. "instant" for logged-out chats
                    self.meta["model"] = tags["requested_model_experience"]
        elif t == "content":
            mid = obj.get("messageId") or "_"
            if mid not in self._nd:
                self._nd[mid] = {"markdown": "", "fallback": ""}
                self._nd_order.append(mid)
            rec = self._nd[mid]
            md = obj.get("markdown")
            if isinstance(md, str):
                rec["markdown"] = rec["markdown"] + md if obj.get("mode") == "append" else md
            # The answer is sent as a "dil" render program; fallbackMarkdown is its full text so far
            # (cumulative, so it replaces rather than appends). Events without it keep the last one.
            fb = dig(obj, "dil", "fallbackMarkdown")
            if isinstance(fb, str) and fb:
                rec["fallback"] = fb
            for ref in obj.get("references") or []:  # web-search citations
                if not isinstance(ref, dict):
                    continue
                urls = [ref.get("url")] + list(ref.get("approvedUrls") or []) + list(dig(ref, "data", "safe_urls") or [])
                for url in urls:
                    self._add_source(url, str(ref.get("title") or ""))

    def _add_source(self, url: Any, title: str = "") -> None:
        if not isinstance(url, str) or not url.startswith("http"):
            return
        cleaned = _clean_url(url)
        for existing in self.sources:
            if existing["url"] == cleaned:
                if title and not existing["title"]:
                    existing["title"] = title
                return
        self.sources.append({"title": title, "url": cleaned})

    # -- logged-in SSE ------------------------------------------------------------------

    def _register(self, msg: Any) -> None:
        # Keyed by message id so a later snapshot of the same message replaces it in place. With delta
        # encoding this is the same dict PatchDoc keeps mutating.
        if not isinstance(msg, dict):
            return
        mid = msg.get("id") or f"_anon{len(self._order)}"
        if mid not in self._messages:
            self._order.append(mid)
        self._messages[mid] = msg

    def _sse(self, obj: Any) -> None:
        if not isinstance(obj, dict):
            return
        if obj.get("conversation_id"):
            self.conversation_id = obj["conversation_id"]
        if obj.get("error"):
            self.error = str(obj["error"])
        etype = obj.get("type")
        if etype == "message_stream_complete":
            self.done = True
            return
        if etype == "input_message":  # echo of the user's prompt
            return
        if PatchDoc.is_patch_event(obj):
            self._doc.apply_event(obj)
            root = self._doc.root
            if isinstance(root, dict):
                if isinstance(root.get("message"), dict):
                    self._register(root["message"])
                if root.get("conversation_id"):
                    self.conversation_id = root["conversation_id"]
            return
        if isinstance(obj.get("message"), dict):
            self._register(obj["message"])

    def _extract_sse_sources(self, meta: dict[str, Any]) -> None:
        for ref in meta.get("content_references") or []:
            if not isinstance(ref, dict):
                continue
            title = str(ref.get("title") or "")
            for url in [ref.get("url"), *(ref.get("safe_urls") or [])]:
                self._add_source(url, title)
        for grp in meta.get("search_result_groups") or []:
            if not isinstance(grp, dict):
                continue
            for entry in grp.get("entries") or []:
                if isinstance(entry, dict):
                    self._add_source(entry.get("url"), str(entry.get("title") or ""))

    def snapshot(self) -> tuple[str, str]:
        texts: list[str] = []
        thoughts: list[str] = []
        for mid in self._order:
            msg = self._messages[mid]
            meta = msg.get("metadata") or {}
            if isinstance(meta, dict):
                self._extract_sse_sources(meta)
            if (msg.get("author") or {}).get("role") != "assistant":
                continue
            content = msg.get("content") or {}
            ctype = content.get("content_type")
            # recipient != "all" marks a message addressed to a tool (search queries, code), not the user
            if ctype in ("text", "multimodal_text") and msg.get("recipient", "all") == "all":
                parts = [p for p in content.get("parts") or [] if isinstance(p, str)]
                if parts:
                    texts.append(_strip_cite_tags("".join(parts)))
            elif ctype == "thoughts":
                for t in content.get("thoughts") or []:
                    if isinstance(t, dict) and t.get("content"):
                        thoughts.append(str(t["content"]))
            slug = meta.get("model_slug") if isinstance(meta, dict) else None
            if slug:
                self.meta["model"] = slug
        for mid in self._nd_order:
            rec = self._nd[mid]
            text = rec["markdown"] or _unescape_fallback(rec["fallback"])  # real markdown wins when present
            if text:
                texts.append(text)
        return "\n\n".join(t for t in texts if t), "\n\n".join(thoughts)


class ChatGPT(Provider):
    name = "chatgpt"
    title = "ChatGPT"
    home_url = "https://chatgpt.com/"
    login_url = "https://chatgpt.com/auth/login"
    hosts = ("chatgpt.com", "chat.openai.com")
    cookie_domain_regex = r"(^|\.)(chatgpt\.com|openai\.com)$"
    origins = ("https://chatgpt.com", "https://auth.openai.com")
    supports_anonymous = True
    status = "verified"
    verified_scopes = (
        "anonymous:chat",
        "anonymous:search",
        "anonymous:followup",
    )
    status_note = (
        "Logged-out NDJSON chat/search/follow-up verified with fixtures; logged-in SSE and "
        "image/video/deep-research modes need live verification."
    )
    good_for = "general chat, coding, image generation (logged in), deep research (logged in)"
    # 1st alternative: logged-in SSE ("(?:\?|$)" keeps other endpoints under .../conversation/ from matching);
    # 2nd: the logged-out NDJSON long-poll.
    stream_pattern = (
        r"/backend-(?:api|anon)/(?:f/)?conversation(?:\?|$)"
        r"|/(?:unauth-mweb|backend-api|mweb)/conversation/updates"
    )
    composer_selectors = (
        "#prompt-textarea[contenteditable='true']",  # ProseMirror editor (desktop)
        "#prompt-textarea",
        "textarea#mobile-composer-prompt",  # mobile-web composer
        "div.ProseMirror[contenteditable='true']",
    )
    send_selectors = ("button[data-testid='send-button']", "#composer-submit-button")
    stop_selectors = ("button[data-testid='stop-button']",)
    assistant_selectors = (
        "[data-message-author-role='assistant']",
        "[data-turn='assistant']",
        "[data-response-body]",
        "[data-testid='generated-image-gallery']",
        "article",
    )
    popup_selectors = (
        "a:has-text('Stay logged out')",  # the "log in or sign up" nag shown to logged-out visitors
        "button:has-text('Stay logged out')",
        "button:has-text('Reject non-essential')",  # cookie banner
    )
    conversation_url_template = "https://chatgpt.com/c/{id}"
    conversation_url_regex = r"/(?:c|uc)/([0-9a-f]{8}-[0-9a-f-]{27,})"  # /uc/ = logged-out conversations
    model_menu_openers = (
        "button[data-testid='model-switcher-dropdown-button']",
        "button[aria-label*='Model selector' i]",
        "button[aria-label*='Switch model' i]",
    )
    tools_menu_openers = (
        "button[data-testid='composer-plus-btn']",
        "button[aria-label*='Add files and more' i]",
        "button[aria-label*='Add photos' i]",
    )
    # base MENU_ITEMS plus the mobile-web "+" popover, whose entries are plain buttons without menu roles
    menu_item_selectors = (
        "[role='menuitem']:visible, [role='menuitemradio']:visible, [role='menuitemcheckbox']:visible, "
        "[role='option']:visible, #octane-mobile-composer-actions-popover button:visible, "
        "nav[aria-label*='attachment' i] button:visible"
    )
    mode_items = {
        "image": ("create image",),
        "research": ("deep research",),
        "search": ("web search", "search"),
        "canvas": ("canvas",),
        "video": ("create video", "sora"),
    }
    thinking_items = {  # model-menu entries (Instant / Auto / Thinking / Pro) or "Think" toggle
        "off": ("instant", "think"),
        "low": ("instant",),
        "medium": ("auto",),
        "high": ("thinking", "think"),
        "max": ("pro", "thinking", "think"),
    }
    # "video" (the "Create video" / Sora entry in the "+" menu) needs a login and was never verified live
    modes = ("chat", "search", "research", "image", "canvas", "video")
    model_hint = "model slug via chatgpt.com/?model=<slug> (logged in) or a name in the model menu"

    @staticmethod
    def _url_model(model: str | None) -> bool:
        """Whether ``model`` goes into the new-chat URL as ``?model=``: slug-like names only. A name with a
        space or "/" is a model-menu label, which ``apply_options`` picks in the menu instead."""
        return bool(model) and "/" not in model and " " not in model

    def new_chat_url(self, opts: AskOptions) -> str:
        """``https://chatgpt.com/`` plus ``?model=`` (slug-like names only), ``?temporary-chat=true`` and a
        ``?hints=`` tool hint for search / image / research."""
        params: dict[str, str] = {}
        if self._url_model(opts.model):
            params["model"] = opts.model
        if opts.temporary:
            params["temporary-chat"] = "true"
        hint = {"search": "search", "image": "picture_v2", "research": "research"}.get((opts.mode or "").lower())
        if hint:
            params["hints"] = hint
        return self.home_url + ("?" + urlencode(params) if params else "")

    def conversation_url(self, conversation_id: str) -> str:
        return f"https://chatgpt.com/c/{conversation_id}"

    async def _apply_mode(self, page: Page, mode: str, is_new: bool, warnings: list[str]) -> None:
        wants = self.wants("mode", mode)
        buttons = await self._composer_buttons(page)
        on_composer = catalog.best_match(wants, buttons, substring=False) if buttons else None
        if on_composer is not None and await self.click_toggle_button(page, wants, True):
            m = self._observed(page).last_match
            self._note_pick(page, "mode", mode, m)
            return
        if await self.choose_from_menu(
            page, self.tools_menu_openers, wants, substring=False, kind="mode", requested=mode
        ) is not None:
            return
        if await self.click_toggle_button(page, wants, True):
            m = self._observed(page).last_match
            self._note_pick(page, "mode", mode, m)
            return
        hints = {"search": "search", "image": "picture_v2", "research": "research"}
        if mode in hints and is_new:
            hint_q = f"?hints={hints[mode]}"
            picks = self._observed(page).picks
            for p in reversed(picks):
                if p.get("kind") == "mode" and p.get("requested") == mode:
                    p["picked"] = hint_q
                    p["match"] = "url"
                    break
            else:
                picks.append({"kind": "mode", "requested": mode, "picked": hint_q, "match": "url"})
            warnings.append(f"{self.title}: mode {mode!r} used {hint_q} (no separate menu toggle).")
        else:
            warnings.append(self._miss(page, f"mode {mode!r}", "sent as a normal chat (logged out, or not offered)."))

    async def apply_options(self, page: Page, opts: AskOptions, warnings: list[str]) -> str | None:
        # temporary / mode hints and a slug-like model already went into the new-chat URL. A model the URL
        # did not carry (a menu label, or any model on a follow-up, whose conversation URL has no ?model=)
        # is picked in the model menu; thinking is still applied even when the model used ?model=.
        chosen = None
        is_new = not self.conversation_id_from_url(page.url)
        if self._url_model(opts.model) and is_new:
            chosen = opts.model
            if opts.thinking:
                await self.choose_thinking(page, opts.thinking, warnings)
        elif opts.model or opts.thinking:
            chosen = await super().apply_options(page, AskOptions(model=opts.model, thinking=opts.thinking), warnings)
        mode = (opts.mode or "chat").lower()
        if mode != "chat":
            await self._apply_mode(page, mode, is_new, warnings)
        await self.apply_tools(page, opts, warnings)
        return chosen

    def make_parser(self) -> StreamParser:
        return ChatGPTParser()

    async def check_login(self, page: Page) -> bool | None:
        # The page's own session endpoint: a user / accessToken only when logged in.
        # Reserve False for 401/403 or valid JSON without user/accessToken; return None on network/5xx errors.
        if not self.owns_url(page.url):
            return None
        try:
            res = await page.evaluate(
                """async () => {
                    try {
                        const r = await fetch('/api/auth/session', {credentials: 'include'});
                        if (r.status === 401 || r.status === 403) return false;
                        if (!r.ok) return null;
                        const j = await r.json();
                        return !!(j && (j.user || j.accessToken));
                    } catch {
                        return null;
                    }
                }"""
            )
        except Exception:
            return None
        if isinstance(res, dict):
            return bool(res.get("user") or res.get("accessToken"))
        return res if isinstance(res, bool) else None
