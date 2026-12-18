"""Claude.ai adapter (https://claude.ai/new).

Status: NOT tested (``tested = False``). Claude.ai needs a login, which the development setup did not
have, so the stream format follows the public Anthropic Messages-API style SSE and is covered only by a
synthetic test (tests/test_parsers.py). Treat selectors and format as unverified until a live run.

Answer stream (``stream_pattern``, POST, ``single``): SSE from
``/api/organizations/<org>/chat_conversations/<conversation>/completion`` (or ``retry_completion``):

* ``message_start``: ``message.uuid`` -> ``meta["message_uuid"]``, ``message.model`` -> ``meta["model"]``.
* ``content_block_start`` / ``content_block_delta``: blocks by ``index``; ``text_delta`` builds the answer,
  ``thinking_delta`` the reasoning (thinking blocks joined with blank lines, text blocks concatenated).
* ``message_limit``: stored as ``meta["message_limit"]``. When it says ``{"type": "exceeded_limit",
  "resetsAt": ...}`` and no text came back, the engine raises UsageLimit with that reset time, so the
  account cools down exactly until the limit resets.
* ``message_stop`` -> done; ``error`` -> error. The legacy ``{"completion": "..."}`` events are appended
  as plain text.

The parser does not set ``conversation_id``: it comes from the page URL ``/chat/<uuid>``. Sources and media
are not extracted. Login: ``/api/organizations`` returns a non-empty list only when logged in.

If it breaks (expected on the first live run): run ``chatmux capture claude`` and compare event names and
fields with ``ClaudeParser._handle``; check ``stream_pattern`` against the completion URL; composer is a
ProseMirror editor; options use the model menu and the "Search and tools" menu toggles.
"""

from __future__ import annotations

from typing import Any

from playwright.async_api import Page

from ..streams import SSEReader, iter_sse_json
from ..types import AskOptions
from .base import Provider, StreamParser


class ClaudeParser(StreamParser):
    """Decodes claude.ai ``.../completion`` SSE (Messages-API style events, plus legacy ``completion``)."""

    def __init__(self) -> None:
        super().__init__()
        self._sse = SSEReader()
        self._blocks: dict[int, dict[str, Any]] = {}  # content block index -> {"type", "text"}
        self._legacy = ""  # text from the old {"completion": ...} event format

    def feed(self, text: str) -> None:
        for event, obj in iter_sse_json(self._sse, text):
            self._handle(event, obj)

    def finish(self) -> None:
        for event, obj in iter_sse_json(self._sse, None):
            self._handle(event, obj)

    def _handle(self, event: str | None, obj: Any) -> None:
        if not isinstance(obj, dict):
            return
        etype = obj.get("type") or event  # the JSON "type" normally repeats the SSE event name
        if etype == "message_start":
            msg = obj.get("message") or {}
            self.meta["message_uuid"] = msg.get("uuid") or msg.get("id")
            if msg.get("model"):
                self.meta["model"] = msg["model"]
        elif etype == "content_block_start":
            block = obj.get("content_block") or {}
            self._blocks[int(obj.get("index", len(self._blocks)))] = {
                "type": block.get("type", "text"),
                "text": block.get("text") or block.get("thinking") or "",
            }
        elif etype == "content_block_delta":
            delta = obj.get("delta") or {}
            idx = int(obj.get("index", 0))
            dtype = delta.get("type", "text_delta")
            # a delta for a block whose start was missed creates it, typed by the delta
            default_type = "thinking" if dtype == "thinking_delta" else "text"
            block = self._blocks.setdefault(idx, {"type": default_type, "text": ""})
            if dtype == "text_delta" and isinstance(delta.get("text"), str):
                block["text"] += delta["text"]
            elif dtype == "thinking_delta" and isinstance(delta.get("thinking"), str):
                block["text"] += delta["thinking"]
        elif etype == "completion" and isinstance(obj.get("completion"), str):
            self._legacy += obj["completion"]
        elif etype == "error" or (etype is None and obj.get("error")):  # also a plain JSON error body
            err = obj.get("error")
            self.error = err.get("message") if isinstance(err, dict) else str(err)
            self.done = True
        elif etype == "message_limit":
            # client.py raises UsageLimit from this when it is {"type": "exceeded_limit", "resetsAt": ...}
            self.meta["message_limit"] = obj.get("message_limit")
        elif etype == "message_stop":
            self.done = True

    def snapshot(self) -> tuple[str, str]:
        text = "".join(b["text"] for _, b in sorted(self._blocks.items()) if b["type"] == "text")
        thinking = "\n\n".join(b["text"] for _, b in sorted(self._blocks.items()) if b["type"] == "thinking")
        return (text or self._legacy), thinking


class Claude(Provider):
    name = "claude"
    title = "Claude.ai"
    home_url = "https://claude.ai/new"
    login_url = "https://claude.ai/login"
    hosts = ("claude.ai",)
    cookie_domain_regex = r"(^|\.)claude\.ai$"
    origins = ("https://claude.ai",)
    supports_anonymous = False
    status = "experimental"
    status_note = "Unverified experimental adapter written from public format notes; requires login."
    good_for = "writing, analysis, coding, long documents, Research mode, extended thinking"
    # only the completion request streams; "(?:\?|$)" keeps other endpoints under .../completion out
    stream_pattern = r"/api/organizations/[^/]+/chat_conversations/[^/]+/(?:retry_)?completion(?:\?|$)"
    composer_selectors = (
        "div.ProseMirror[contenteditable='true']",
        "[data-testid='chat-input'][contenteditable='true']",
        "fieldset div[contenteditable='true']",
    )
    send_selectors = ("button[aria-label='Send message']", "button[aria-label='Send Message']")
    assistant_selectors = (".font-claude-response", "[data-is-streaming='false']", ".font-claude-message")
    conversation_url_template = "https://claude.ai/chat/{id}"
    conversation_url_regex = r"claude\.ai/chat/([0-9a-f]{8}-[0-9a-f-]{27,})"
    stop_selectors = ("button[aria-label='Stop response']",)
    model_menu_openers = ("button[data-testid='model-selector-dropdown']", "button[aria-label*='model' i]")
    tools_menu_openers = (
        "button[aria-label*='Search and tools' i]",
        "button[data-testid='input-menu-tools']",
        "button[aria-label*='tools' i]",
    )
    mode_items = {"search": ("web search",), "research": ("research",)}  # toggles in the tools menu
    thinking_toggle = ("extended thinking", "thinking")
    modes = ("chat", "search", "research")
    model_hint = "a name from the model menu, e.g. 'opus', 'sonnet', 'haiku' (see `chatmux options claude`)"

    def make_parser(self) -> StreamParser:
        return ClaudeParser()

    async def apply_options(self, page: Page, opts: AskOptions, warnings: list[str]) -> str | None:
        # Thinking is an on/off toggle ("Extended thinking"): off/low = off, any higher level = on. Web
        # search and Research are toggles in the tools menu; Research may also be a composer button.
        chosen = await self.choose_model(page, opts.model, warnings) if opts.model else None
        if opts.thinking:
            on = opts.thinking.lower() not in ("off", "low")
            if await self.set_toggle(page, self.tools_menu_openers, self.toggle_wants(opts.thinking), on) is None:
                warnings.append("Claude: extended thinking toggle not found.")
        mode = (opts.mode or "chat").lower()
        if mode in ("research", "search"):
            wants = self.wants("mode", mode)
            if await self.set_toggle(page, self.tools_menu_openers, wants, True) is None:
                if await self.click_toggle_button(page, wants) is None:
                    warnings.append(f"Claude: {mode} toggle not found (the plan may not include it).")
        elif mode != "chat":
            warnings.append(f"Claude: mode {mode!r} not applied (Claude.ai has no image/video generation).")
        await self.apply_tools(page, opts, warnings)
        return chosen

    async def check_login(self, page: Page) -> bool | None:
        # logged in = the organizations API lists at least one organization; None on network/5xx errors
        if not self.owns_url(page.url):
            return None
        if "/login" in page.url:
            return False
        try:
            res = await page.evaluate(
                """async () => {
                    try {
                        const r = await fetch('/api/organizations', {credentials: 'include'});
                        if (r.status === 401 || r.status === 403) return false;
                        if (!r.ok) return null;
                        const orgs = await r.json();
                        return Array.isArray(orgs) ? orgs.length > 0 : null;
                    } catch {
                        return null;
                    }
                }"""
            )
            return res if isinstance(res, bool) else None
        except Exception:
            return None
