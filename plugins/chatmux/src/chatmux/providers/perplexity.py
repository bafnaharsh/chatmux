"""Perplexity adapter (https://www.perplexity.ai/).

Status: ``verified``. Verified live Dec 2026 logged out (answers with sources, model list, prewarm) and
logged in (chat, follow-up, search, inline_text, upload_text; fixtures recorded in
``tests/fixtures/perplexity_*.json``). Image upload still needs live verification.

Answer stream (``stream_pattern``, POST, ``single``): SSE from ``/rest/sse/perplexity_ask``. Every
``event: message`` repeats the envelope (``backend_uuid``, ``thread_url_slug``, ``display_model``,
``status``, ...) and carries ``blocks``, each keyed by ``intended_usage``. A block is either
sent whole (``{"intended_usage": ..., "<name>_block": {...}}``) or as a ``diff_block``: RFC 6902 patches
against one field of the block, applied with ``streams.PatchDoc`` (``"path": ""`` replaces the field).

* Answer: ``markdown_block`` (``answer``, or joined ``chunks``); short replies come only as a text item
  in the ``workflow_block`` steps.
* Sources: ``web_result_block.web_results`` (``name``, ``url``), rebuilt on every snapshot.
* Conversation id: ``thread_url_slug`` (else ``backend_uuid``), the id in ``/search/<id>`` URLs.
* Model: ``display_model`` / ``user_selected_model`` (e.g. "turbo" when logged out).
* Done: ``status == "COMPLETED"`` with ``final``, or the closing ``event: end_of_stream``.
* Error: ``error_code`` or ``status == "FAILED"``. No reasoning is extracted.

Quirks: logged out, Perplexity answers one question per thread; a follow-up shows a blurred sign-in sheet,
which ``login_gate_selectors`` turns into NotLoggedIn with an explanation. Search is the default
behaviour (no toggle); research is a segmented control next to the input, not a menu entry.

If it breaks: ``stream.txt`` vs ``_handle`` (block names, ``diff_block`` shape) and ``snapshot`` (where the
answer text lives); composer -> ``#ask-input``; follow-ups refused -> ``login_gate_selectors``.
"""

from __future__ import annotations

import copy
from typing import Any

from playwright.async_api import Page

from .. import catalog
from ..streams import LineReader, PatchDoc, SSEReader, iter_sse_json
from .base import Provider, StreamParser


class PerplexityParser(StreamParser):
    """Decodes ``/rest/sse/perplexity_ask``.

    Each ``message`` event carries ``blocks``: either full blocks keyed by ``intended_usage``
    or ``diff_block`` JSON-patches (RFC 6902) against one field of a block. The answer lives in
    ``markdown_block`` (``answer`` or ``chunks``), or for short replies in a workflow text item.
    The stream ends with ``event: end_of_stream`` / ``status: COMPLETED``.
    """

    def __init__(self) -> None:
        super().__init__()
        self._sse = SSEReader()
        self._lines = LineReader()  # the same text as whole lines, only to spot the closing event's name
        self._blocks: dict[str, dict[str, Any]] = {}  # intended_usage -> merged block fields
        self._order: list[str] = []  # first-seen order of _blocks

    def feed(self, text: str) -> None:
        for event, obj in iter_sse_json(self._sse, text):
            self._handle(event, obj)
        # The closing "event: end_of_stream" may arrive without the blank line that would dispatch it, so
        # its field line ends the answer as soon as the line is complete, without waiting for the request
        # to end. Only that field counts: answer text mentioning end_of_stream sits in a "data:" line.
        for line in self._lines.feed(text):
            if line.startswith("event:") and line[6:].strip() == "end_of_stream":
                self.done = True

    def finish(self) -> None:
        for event, obj in iter_sse_json(self._sse, None):
            self._handle(event, obj)

    def _handle(self, event: str | None, obj: Any) -> None:
        if event == "end_of_stream":
            self.done = True
        if not isinstance(obj, dict):
            return
        if obj.get("thread_url_slug") or obj.get("backend_uuid"):
            self.conversation_id = obj.get("thread_url_slug") or obj.get("backend_uuid")
        for key in ("display_model", "user_selected_model"):
            if obj.get(key):
                self.meta["model"] = obj[key]
                break
        if obj.get("status") == "COMPLETED" and obj.get("final"):
            self.done = True
        if obj.get("error_code") or obj.get("status") == "FAILED":
            self.error = str(obj.get("error_message") or obj.get("text") or obj.get("error_code"))
        for block in obj.get("blocks") or []:
            if not isinstance(block, dict):
                continue
            usage = block.get("intended_usage") or f"_{len(self._order)}"
            if usage not in self._blocks:
                self._order.append(usage)
                self._blocks[usage] = {}
            diff = block.get("diff_block")
            if isinstance(diff, dict) and diff.get("field"):
                # {"field": "web_result_block", "patches": [{"op", "path", "value"}]}: patch that one field
                field = diff["field"]
                doc = PatchDoc()
                doc.root = self._blocks[usage].get(field) or {}
                for patch in diff.get("patches") or []:
                    if isinstance(patch, dict):
                        doc.apply(patch.get("path", ""), patch.get("op", "replace"), copy.deepcopy(patch.get("value")))
                self._blocks[usage][field] = doc.root
            else:  # a whole block (e.g. in the first message, and the final one resends them all)
                self._blocks[usage].update({k: v for k, v in block.items() if k != "intended_usage"})

    def snapshot(self) -> tuple[str, str]:
        answer = ""
        for usage in self._order:
            md = self._blocks[usage].get("markdown_block")
            if isinstance(md, dict):
                text = md.get("answer") or "".join(c for c in md.get("chunks") or [] if isinstance(c, str))
                if text and len(text) > len(answer):  # several blocks may carry markdown: take the longest
                    answer = text
        if not answer:  # short replies come back as a workflow text item
            for usage in self._order:
                wf = self._blocks[usage].get("workflow_block")
                for step in (wf or {}).get("steps") or []:
                    for item in step.get("items") or []:
                        t = ((item.get("payload") or {}).get("text_payload") or {}).get("text")
                        if isinstance(t, str) and t:
                            answer = t
        self.sources = []  # rebuilt each time: web results are patched in place while streaming
        for usage in self._order:
            web = self._blocks[usage].get("web_result_block")
            for r in (web or {}).get("web_results") or []:
                if isinstance(r, dict) and r.get("url"):
                    self.sources.append({"title": str(r.get("name") or ""), "url": r["url"]})
        return answer, ""


class Perplexity(Provider):
    name = "perplexity"
    title = "Perplexity"
    home_url = "https://www.perplexity.ai/"
    login_url = "https://www.perplexity.ai/"
    hosts = ("perplexity.ai", "www.perplexity.ai")
    cookie_domain_regex = r"(^|\.)perplexity\.ai$"
    origins = ("https://www.perplexity.ai",)
    supports_anonymous = True
    status = "verified"
    verified_scopes = (
        "anonymous:chat",
        "anonymous:search",
        "anonymous:options",
        "login:chat",
        "login:followup",
        "login:search",
        "login:inline_text",
        "login:upload_text",
    )
    status_note = "Anonymous allows one question per thread; image upload needs live verification."
    good_for = "web search with cited sources, research (Pro), quick factual lookups"
    # the blurred full-screen sign-in sheet logged-out visitors get on a follow-up
    login_gate_selectors = ("[data-gate-presentation='full-sheet-blurred']",)
    login_gate_message = (
        "anonymous Perplexity answers one question per thread; ask without conversation_id "
        "for a new thread, or log in for follow-ups"
    )
    stream_pattern = r"/rest/sse/perplexity_ask"
    composer_selectors = ("#ask-input", "div[contenteditable='true'][role='textbox']", "textarea")
    send_selectors = ("button[aria-label='Submit']", "button[data-testid='submit-button']")
    stop_selectors = ("button[aria-label*='Stop' i]",)
    assistant_selectors = ("div[id^='markdown-content']", ".prose")
    conversation_url_template = "https://www.perplexity.ai/search/{id}"
    conversation_url_regex = r"perplexity\.ai/(?:search|session)/([\w-]{8,})"
    model_menu_openers = ("button[aria-label*='Choose a model' i]", "button[aria-label*='model' i]")
    tools_menu_openers = ()  # none: uploads go through the page's <input type=file> only
    modes = ("chat", "search", "research")  # no mode_items: apply_options handles both without a menu
    model_hint = "model menu entry (Pro accounts); research mode via mode='research'"

    def make_parser(self) -> StreamParser:
        return PerplexityParser()

    async def apply_options(self, page: Page, opts, warnings: list[str]) -> str | None:
        # mode="search" needs nothing (searching is the default); "research" is a segmented control.
        chosen = await self.choose_model(page, opts.model, warnings) if opts.model else None
        mode = (opts.mode or "chat").lower()
        if mode == "research":  # segmented control next to the input, not a menu
            picked = False
            for sel in ("button[aria-label='Research']", "[role='radio'][value='research']"):
                loc = page.locator(sel).first
                try:
                    if await loc.count() and await loc.is_visible():
                        await loc.click(timeout=3000)
                        self._note_pick(page, "mode", "research", catalog.Match(catalog.Entry("Research", "Research"), 1.0, "exact", "research"))
                        picked = True
                        break
                except Exception:
                    continue
            if not picked:  # match composer buttons only (never arbitrary sidebar "Research" text)
                if await self.click_toggle_button(page, self.wants("mode", "research"), True) is not None:
                    m = self._observed(page).last_match
                    self._note_pick(page, "mode", "research", m or catalog.Match(catalog.Entry("Research", "Research"), 1.0, "exact", "research"))
                else:
                    self._note_pick(page, "mode", "research", None)
                    warnings.append("Perplexity: research mode toggle not found (may need login).")
        elif mode == "search":
            self._note_pick(page, "mode", "search", catalog.Match(catalog.Entry("Search", "Search"), 1.0, "exact", "search"))
        elif mode != "chat":  # image / video / canvas: no such mode here
            warnings.append(f"Perplexity: mode {mode!r} not applied (Perplexity has no such mode); asked as a search.")
        if opts.thinking:
            warnings.append("Perplexity: thinking level is not configurable; ignored.")
        await self.apply_tools(page, opts, warnings)
        return chosen

    async def check_login(self, page: Page) -> bool | None:
        # the page's session endpoint has a user only when logged in (None on network/5xx errors)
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
                        return !!(j && j.user);
                    } catch {
                        return null;
                    }
                }"""
            )
        except Exception:
            return None
        if isinstance(res, dict):
            return bool(res.get("user"))
        return res if isinstance(res, bool) else None
