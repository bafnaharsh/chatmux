"""Gemini adapter (https://gemini.google.com/app).

Status: ``tested``. Verified live Dec 2026 while logged out: chat, follow-ups in the same tab, and the
mode picker (thinking levels / model). The tools (image, video, canvas, deep research) need a login.

Answer stream (``stream_method = None``, ``stream_kind = "multi"``): the answer arrives on a Google
WebChannel back-channel, ``.../processSession?...RID=rpc`` long-poll requests to
geminiweb-pa.clients6.google.com (WebChannel marks back-channel requests ``RID=rpc``; forward-channel
requests carry a numeric RID and are not matched). "multi" because the channel may be opened before the
capture is armed and spans several requests, so the request ending does not end the answer. The body is
``<length>\\n<json>`` frames (``streams.WebChannelReader``) of ``[[seq, [payload, ...]], ...]``; each payload
is "noop", "close", or base64 protobuf, walked schema-less with ``streams.pb_walk``:

* ``{1: "c_<id>", 2: "r_<id>"}``: conversation id (without "c_") and response id (``meta["response_id"]``).
* ``{1: "rc_<id>", 2: {1: "<answer so far>"}, 9: {1: status}}``: a candidate. The text is cumulative and
  the parser keeps the longest seen. Status 1 = streaming, 2 = finished -> ``settling`` (title and
  metadata frames still follow, so the engine waits only ~0.75 s of quiet).
* ``lh3.googleusercontent.com/.../gg...`` strings: generated images -> ``media``.
* The payload "IgA=" (bytes ``"\\x00``) closes the response -> ``done`` (once text arrived); "CgA=" opens it.
  Together with ``settling`` this cut the tail wait after an answer to about 1 s.

Legacy transport (still decoded): ``BardFrontendService/StreamGenerate``, a ``)]}'``-prefixed body of
length-prefixed JSON lines (``streams.LineJSONReader``) holding ``["wrb.fr", null, "<json>"]`` entries:
conversation id at ``[1][0]``, candidate at ``[4][0]`` (text ``[1][0]``, thoughts ``[37][0][0]``). No end
marker; it ends when the stream goes quiet (``quiet_seconds``) and no stop button shows.

Reasoning: only the legacy format exposes thoughts; the WebChannel parser returns none. Sources are not
extracted.

Quirks: logged-out Gemini cannot reopen an older conversation by URL; only the chat still open in the tab
continues. Deep research is two phases: the plan, then ``continue_flow`` clicks "Start research".

If it breaks: the request URLs in the bundle's network log vs ``stream_pattern``; ``stream.txt`` vs the
field numbers in ``_protobuf`` (decode a payload with ``pb_parse`` to see the new layout); options not
found -> ``model_menu_openers`` (the mode picker), ``tools_menu_openers``, ``thinking_items``, ``mode_items``.
"""

from __future__ import annotations

import base64
import binascii
import json
import re
from typing import Any

from playwright.async_api import Page

from ..streams import LineJSONReader, WebChannelReader, dig, pb_parse, pb_str, pb_walk
from ..types import AskOptions, Media
from .base import Provider, StreamParser


def _b64(s: str) -> bytes | None:
    """Decode a WebChannel payload: standard or URL-safe base64, padding optional. None if not base64."""
    s = s.strip()
    if len(s) < 2:
        return None
    try:
        return base64.b64decode(s + "=" * (-len(s) % 4), altchars=b"-_" if ("-" in s or "_" in s) else None)
    except (binascii.Error, ValueError):
        return None


# Frames that bracket one response on the WebChannel: b"\n\x00" ("CgA=") opens it,
# b'"\x00' ("IgA=") closes it.
_END_OF_RESPONSE = b'"\x00'
# How a legacy StreamGenerate body starts (Google's anti-JSON-hijacking prefix).
_LEGACY_PREFIX = ")]}'"
# Gemini follow-up prompt chips sometimes emitted inline in WebChannel protobuf strings.
_ELICITATIONS_BLOCK = re.compile(r"\n*<ElicitationsGroup\b(?:[^>]*>[\s\S]*?(?:</ElicitationsGroup>|$)|[\s\S]*$)")
_CODE_SPANS = re.compile(r"(```.*?(?:```|$)|`[^`\n]*`)", re.S)


def _strip_elicitations(text: str) -> str:
    if "<ElicitationsGroup" not in text:
        return text
    parts = _CODE_SPANS.split(text)
    for i in range(0, len(parts), 2):
        parts[i] = _ELICITATIONS_BLOCK.sub("", parts[i])
    return "".join(parts).rstrip()


class GeminiParser(StreamParser):
    """Decodes Gemini's answer stream.

    * Current (2026) transport: a WebChannel session on ``geminiweb-pa.clients6.google.com/v1/processSession``;
      the back-channel carries ``[[seq, ["<base64 protobuf>"]]]`` frames. Inside, a candidate is
      ``{1: "rc_…", 2: {1: "<cumulative answer text>"}}`` and the ids are ``{1: "c_…", 2: "r_…"}``.
    * Legacy transport: ``BardFrontendService/StreamGenerate`` with ``[["wrb.fr", null, "<json>"]]`` lines.
    """

    def __init__(self) -> None:
        super().__init__()
        self._wc = WebChannelReader()
        self._legacy = LineJSONReader()
        self._text = ""
        self._thoughts = ""
        self._mode: str | None = None
        self._head = ""  # text held back until the transport is known

    def feed(self, text: str) -> None:
        # The opening characters decide the transport for the rest of the answer. A chunk can end anywhere,
        # so hold the text back until there are enough of them to tell the legacy ")]}'" prefix apart.
        if self._mode is None:
            self._head += text
            if "wrb.fr" not in self._head and len(self._head.lstrip()) < len(_LEGACY_PREFIX):
                return
            text = self._decide()
        self._frames(text)

    def finish(self) -> None:
        if self._mode is None and self._head.strip():  # the whole stream was shorter than the prefix
            self._frames(self._decide())
        # WebChannel frames are length-prefixed, so an incomplete trailing frame is useless; only the
        # legacy line reader can hold a complete last line.
        if self._mode == "legacy":
            for frame in self._legacy.feed(None):
                self._legacy_frame(frame)

    def _decide(self) -> str:
        """Pick the transport from the held-back text; returns (and clears) that text."""
        text, self._head = self._head, ""
        head = text.lstrip()
        self._mode = "legacy" if "wrb.fr" in head or head.startswith(_LEGACY_PREFIX) else "webchannel"
        return text

    def _frames(self, text: str) -> None:
        if self._mode == "legacy":
            for frame in self._legacy.feed(text):
                self._legacy_frame(frame)
        else:
            for frame in self._wc.feed(text):
                self._wc_frame(frame)

    # -- WebChannel + protobuf ------------------------------------------------------------

    def _wc_frame(self, frame: Any) -> None:
        # frame = [[seq, [payload, ...]], ...]; payloads are "noop" keep-alives, "close", or base64 protobuf
        if not isinstance(frame, list):
            return
        for entry in frame:
            payloads = entry[1] if isinstance(entry, list) and len(entry) > 1 and isinstance(entry[1], list) else []
            for p in payloads:
                if isinstance(p, str) and p not in ("noop", "close"):
                    raw = _b64(p)
                    if raw == _END_OF_RESPONSE:
                        if self._text:  # only counts once answer text has arrived
                            self.done = True
                    elif raw:
                        self._protobuf(raw)
                elif isinstance(p, str) and p == "close":
                    self.done = True

    def _protobuf(self, raw: bytes) -> None:
        # No schema: visit every nested message and recognise the interesting ones by the string prefix
        # of field 1 ("c_" conversation, "rc_" candidate, an image URL). The field numbers match the
        # recorded traffic in tests/fixtures/gemini_webchannel.json.
        for msg in pb_walk(raw):
            fields = {f: v for f, wt, v in msg if wt == 2}  # length-delimited fields only (strings/messages)
            first = pb_str(fields.get(1))
            if not first:
                continue
            second = fields.get(2)
            if first.startswith("c_") and pb_str(second) and pb_str(second).startswith("r_"):
                self.conversation_id = first[2:]  # the URL form: gemini.google.com/app/<id>
                self.meta["response_id"] = pb_str(second)
            elif first.startswith("rc_") and isinstance(second, (bytes, bytearray)):
                # field 9 = {1: varint status}: 1 while streaming, 2 once the candidate is finished
                status = pb_parse(fields[9]) if isinstance(fields.get(9), (bytes, bytearray)) else None
                if status and any(f == 1 and wt == 0 and v == 2 for f, wt, v in status):
                    self.settling = True  # candidate finished; title/metadata frames may still follow
                inner = pb_parse(second)
                if inner:
                    text = next((pb_str(v) for f, wt, v in inner if f == 1 and wt == 2 and pb_str(v) is not None), None)
                    # cumulative text: keep the longest, so a partial or empty re-send cannot shrink the answer
                    if text is not None and len(text) >= len(self._text):
                        self._text = text
            elif first.startswith("https://lh3.googleusercontent.com/") and "/gg" in first:  # generated image
                if first not in {m.url for m in self.media}:
                    self.media.append(Media(kind="image", url=first))

    # -- legacy StreamGenerate ------------------------------------------------------------

    def _legacy_frame(self, frame: Any) -> None:
        # [["wrb.fr", null, "<inner json>"], ...]; the inner JSON is positional arrays (indexes, not keys)
        if not isinstance(frame, list):
            return
        for entry in frame:
            if isinstance(entry, list) and len(entry) >= 3 and entry[0] == "wrb.fr" and isinstance(entry[2], str):
                try:
                    inner = json.loads(entry[2])
                except json.JSONDecodeError:
                    continue
                cid = dig(inner, 1, 0)
                if isinstance(cid, str) and cid:
                    self.conversation_id = cid[2:] if cid.startswith("c_") else cid
                cand = dig(inner, 4, 0)
                text = dig(cand, 1, 0)
                if isinstance(text, str) and len(text) >= len(self._text):
                    self._text = text
                thoughts = dig(cand, 37, 0, 0)
                if isinstance(thoughts, str) and len(thoughts) >= len(self._thoughts):
                    self._thoughts = thoughts

    def snapshot(self) -> tuple[str, str]:
        return _strip_elicitations(self._text), self._thoughts


class Gemini(Provider):
    name = "gemini"
    title = "Gemini"
    home_url = "https://gemini.google.com/app"
    login_url = "https://accounts.google.com/ServiceLogin?continue=https%3A%2F%2Fgemini.google.com%2Fapp"
    hosts = ("gemini.google.com",)
    cookie_domain_regex = r"(^|\.)(gemini\.)?google\.com$"
    origins = ("https://gemini.google.com",)
    supports_anonymous = True
    status = "verified"
    verified_scopes = (
        "anonymous:chat",
        "anonymous:followup",
        "anonymous:options",
    )
    status_note = (
        "Logged-out WebChannel chat and mode picker verified with fixtures; logged-in flows, "
        "uploads, and image/video/canvas/research modes need live verification."
    )
    good_for = "long context, image (Create image) and video (Create video) generation, deep research, canvas"
    stream_pattern = r"processSession\?.*\bRID=rpc|BardFrontendService/StreamGenerate"
    stream_method = None  # back-channel long-polls are not POSTs
    stream_kind = "multi"
    quiet_seconds = 3.0  # fallback end when no "IgA=" / status-2 frame is seen (and for the legacy transport)
    composer_selectors = (
        "rich-textarea div.ql-editor[contenteditable='true']",  # Quill editor inside Gemini's <rich-textarea>
        "div.ql-editor[contenteditable='true']",
        "div[contenteditable='true'][role='textbox']",
    )
    send_selectors = ("button[aria-label='Send message']", "button.send-button")
    stop_selectors = ("button[aria-label*='Stop response' i]",)
    assistant_selectors = ("model-response", "message-content")
    popup_selectors = (
        "button:has-text('Reject all')",  # Google cookie consent
        "model-upsell-sheet-dialog button:has-text('Not now')",
        "model-upsell-sheet-dialog button[aria-label*='Close' i]",
        "div.upsell-sheet button:has-text('Not now')",
        "div.upsell-sheet button:has-text('Dismiss')",
        "div.upsell-sheet button[aria-label*='Close' i]",
    )
    conversation_url_template = "https://gemini.google.com/app/{id}"
    conversation_url_regex = r"gemini\.google\.com/app/([0-9a-f]{8,})"
    # the "mode picker" next to the composer: model / thinking choices (works logged out)
    model_menu_openers = ("[data-test-id='bard-mode-menu-button']", "button[aria-label*='mode picker' i]")
    # "Upload & tools": file uploads and the tool modes below (need a login)
    tools_menu_openers = ("button[aria-label='Upload & tools']", "button[aria-label*='tools' i]")
    mode_items = {
        "image": ("create image",),
        "video": ("create video",),
        "canvas": ("canvas",),
        "research": ("deep research",),
        "search": ("search",),
    }
    thinking_items = {
        "off": ("everyday", "fast", "flash"),
        "low": ("everyday", "fast", "flash"),
        "medium": ("auto",),
        "high": ("deeper", "thinking"),
        "max": ("complex", "deep think", "pro"),
    }
    modes = ("chat", "search", "image", "video", "canvas", "research")
    model_hint = "a name/word from the mode picker, e.g. 'auto', 'everyday', 'deeper', 'complex' (see `chatmux options gemini`)"

    def make_parser(self) -> StreamParser:
        return GeminiParser()

    async def continue_flow(self, page: Page, opts: AskOptions, phase: int) -> str | None:
        # Deep research first answers with a research plan; clicking "Start research" runs it and streams
        # the report as a second phase (read with a fresh parser). Nothing after that.
        if (opts.mode or "").lower() != "research" or phase > 1:
            return None
        btn = page.locator("button:has-text('Start research'):visible").last
        try:
            await btn.wait_for(timeout=8000)
            await btn.click(timeout=5000)
            return "Deep research started (this can take several minutes)."
        except Exception:
            return None

    async def collect_media(self, page: Page) -> list[Media]:
        # Prefer generated media (googleusercontent images, videos) over other large images in the answer;
        # fall back to everything found if there is none.
        found = await super().collect_media(page)
        return [m for m in found if "googleusercontent" in m.url or m.kind == "video"] or found

    async def check_login(self, page: Page) -> bool | None:
        # True when Google's page data (WIZ_global_data) has a non-empty oPEP7c, treated as the signed-in
        # account marker; False when a "Sign in" link/button shows; otherwise unknown (None).
        if not self.owns_url(page.url):
            return None
        return await page.evaluate(
            """() => {
                const w = window.WIZ_global_data || {};
                if (w.oPEP7c) return true;
                const signIn = [...document.querySelectorAll('a, button')].some(e =>
                    /^sign in$/i.test((e.innerText || '').trim()) || /ServiceLogin|signin/i.test(e.getAttribute('href') || ''));
                return signIn ? false : null;
            }"""
        )
