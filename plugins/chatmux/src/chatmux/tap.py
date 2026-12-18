"""Read a provider's streaming API responses straight off the wire via CDP.

We never patch the page's JavaScript: a dedicated CDP session observes the
``Network`` domain and forwards the body of matching requests to Python chunk by
chunk as the browser receives them (``Network.streamResourceContent``).

Three capture styles cover every transport the chat apps use:
  * single  – the first matching request after arming (SSE / NDJSON / fetch stream)
  * multi   – every matching request after arming, incl. ones already open
              (long-poll channels such as Gemini's WebChannel back-channel)
  * ws      – frames received on matching WebSockets

The adapter picks the style (``stream_kind``) and the URL regex (``stream_pattern``). The engine keeps one
NetworkTap per worker tab for the tab's lifetime and arms a capture with ``expect()`` *before* submitting the
prompt; otherwise a fast site's request can start before anyone is listening. A matching request means "the
send went out" to the engine. Known quirk: anonymous ChatGPT's ``conversation/updates`` long-poll can match
the pattern and count as started even when the prompt was not sent.

When streaming cannot be enabled for a request (it already finished, or the browser refuses), its body is
read once at the end with ``Network.getResponseBody``.

The tap also keeps a bounded per-tab request log and console log for diagnostics bundles (``network_log``,
``console_log``). Event handlers are synchronous; anything that needs a CDP round trip is scheduled as a task.
"""

from __future__ import annotations

import asyncio
import base64
import codecs
import re
import time
from collections import deque
from typing import Any

from playwright.async_api import CDPSession, Page

from .errors import ResponseError

# URL patterns for Network.setBlockedURLs when the block_resources setting is on (images, fonts, media). They
# key on the file extension, so resources whose URL has none of these still load. Lifted during image/video asks.
BLOCKED_RESOURCE_PATTERNS = [
    "*.png", "*.jpg", "*.jpeg", "*.gif", "*.webp", "*.avif", "*.ico",
    "*.woff", "*.woff2", "*.ttf", "*.otf",
    "*.mp4", "*.webm", "*.mp3", "*.wav", "*.ogg",
]


# Resource types worth logging for diagnostics (scripts, styles, images etc. are left out).
LOG_TYPES = ("Document", "XHR", "Fetch", "EventSource", "Other", "WebSocket")
LOG_SIZE = 300  # requests kept per tab for diagnostics
# Analytics/telemetry/captcha URLs: still logged, but their request and response bodies are never kept, so they
# don't use up network_log's max_bodies budget.
_NOISE = re.compile(r"analytics|telemetry|sentry|datadog|statsig|rgstr|/ces/|metrics|beacon|collect\b|"
                    r"doubleclick|googletagmanager|recaptcha|/cdn-cgi/", re.I)


class CaptureEnded(Exception):
    """The captured request finished (single captures only).

    Queued as the last item of a single capture; ``StreamCapture.get`` raises it so the reader knows the
    whole body was delivered. Multi and ws captures never end by themselves.
    """


class _Body:
    """Per-request decoding state (one per owner: a request adopted again gets a fresh one).

    ``decoder`` is incremental because a multi-byte UTF-8 character can be split across network chunks.
    ``streaming`` is True once Chrome streams the request's chunks to us (``Network.streamResourceContent``
    succeeded, now or for an earlier owner); then no full body is read at the end. While ``stream_task`` is in
    flight, incoming chunks wait in ``early`` so they are delivered after the data the browser had buffered.
    ``skip_buffered`` is set for long-polls adopted while already open: what they buffered before arming
    belongs to earlier traffic, so it is dropped (and no end-of-request full-body read is done either).
    """

    def __init__(self, skip_buffered: bool = False) -> None:
        self.decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        self.stream_task: asyncio.Task[None] | None = None
        self.streaming = False
        self.early: list[bytes] = []
        self.skip_buffered = skip_buffered


class StreamCapture:
    """One armed expectation (from ``NetworkTap.expect``): the decoded text of matching responses, as a queue.

    ``started`` is set when the first request (ws: the first frame) matches; the engine reads it as "the
    prompt was sent". ``url``/``request_body`` describe that first request. ``status``/``mime`` are those of
    the captured response (multi: of the first response seen). ``bytes_received`` counts
    decoded *characters*, not bytes. ``body_text`` keeps the first ~2M characters for error messages and
    diagnostics bundles.

    Only single captures end by themselves (``CaptureEnded``). For multi and ws the reader decides when the
    answer is complete (parser's end marker or a quiet period); the engine then calls ``NetworkTap.cancel``.
    """

    def __init__(self, pattern: re.Pattern[str], method: str | None, kind: str) -> None:
        self.pattern = pattern
        self.method = method  # None = any method
        self.kind = kind  # "single" | "multi" | "ws"
        self.request_ids: list[str] = []
        self.url: str | None = None
        self.request_body: str | None = None
        self.status: int | None = None
        self.mime: str | None = None
        self.started = asyncio.Event()
        self.bytes_received = 0
        self._body_parts: list[str] = []
        self._body_chars = 0
        self._queue: asyncio.Queue[Any] = asyncio.Queue()
        self._done = False

    def matches(self, url: str, method: str | None) -> bool:
        if self.method and method and method.upper() != self.method.upper():
            return False
        return bool(self.pattern.search(url))

    def _bind(self, request_id: str, url: str, body: str | None) -> None:
        self.request_ids.append(request_id)
        if self.url is None:
            self.url, self.request_body = url, body
        self.started.set()

    def _push_text(self, text: str) -> None:
        if self._done or not text:  # nothing may follow the end marker in the queue
            return
        self.bytes_received += len(text)
        if self._body_chars < 2_000_000:
            kept = text[:2_000_000 - self._body_chars]
            self._body_parts.append(kept)
            self._body_chars += len(kept)
        self._queue.put_nowait(text)

    @property
    def body_text(self) -> str:
        """Bounded captured text for errors/diagnostics; joined only when it is consumed."""
        return "".join(self._body_parts)

    def _finish(self, error: Exception | None = None) -> None:
        # Idempotent: the first end (normal, error or cancel) wins and is queued behind all pending text.
        if not self._done:
            self._done = True
            self._queue.put_nowait(error if error is not None else CaptureEnded())

    async def get(self, timeout: float) -> str | None:
        """Next chunk, or None after ``timeout`` seconds of silence.

        Raises ``CaptureEnded`` when a single capture's request completes, or the
        ``ResponseError`` that broke it. The end is raised once; later calls just return None after
        ``timeout``.
        """
        try:
            item = await asyncio.wait_for(self._queue.get(), timeout)
        except asyncio.TimeoutError:
            return None
        if isinstance(item, BaseException):
            raise item
        return item


class NetworkTap:
    """Observes one tab's network traffic through its own CDP session and feeds armed captures.

    Created per worker tab (and per prewarmed spare tab) by the engine and kept until the tab is dropped;
    ``attach`` must run before the traffic of interest. Each request is owned by at most one capture
    (``_owner``), the first armed one that matches it. A tab can have several captures armed at once (the
    engine arms the next phase's capture before ending the current one).
    """

    def __init__(self, page: Page) -> None:
        self.page = page
        self.cdp: CDPSession | None = None
        self._captures: list[StreamCapture] = []
        self._owner: dict[str, StreamCapture] = {}  # requestId -> capture
        self._bodies: dict[str, _Body] = {}  # requestId -> decoding state; same keys as _owner
        # in-flight requestId -> (url, method): lets a multi capture adopt long-polls opened before it was armed
        self._open: dict[str, tuple[str, str]] = {}
        # in-flight requests that Chrome already streams to this session. Streaming stays on after the owner
        # is cancelled, so a capture that adopts the request again must not call streamResourceContent again.
        self._streaming: set[str] = set()
        # websocket requestId -> url. Only sockets created after attach() are known: frames of an older
        # socket have no URL here and never match a ws capture.
        self._ws: dict[str, str] = {}
        # diagnostics: recent requests and console errors of this tab
        self._log: deque[dict[str, Any]] = deque(maxlen=LOG_SIZE)
        # requestId -> its entry in _log, so later events (response, finished, frames) can update it in place.
        # Must only index entries still in _log: _log_request evicts by hand before the deque drops one.
        self._log_by_id: dict[str, dict[str, Any]] = {}
        self._console: deque[dict[str, Any]] = deque(maxlen=150)
        self._page_listeners: list[tuple[str, Any]] = []

    async def attach(self, block_resources: bool = False) -> None:
        # A dedicated CDP session for this tab (Playwright keeps its own); the page's JavaScript is never touched.
        # Handlers are registered before Network.enable so no early event is missed.
        self.cdp = await self.page.context.new_cdp_session(self.page)
        on = self.cdp.on
        on("Network.requestWillBeSent", self._on_request)
        on("Network.responseReceived", self._on_response)
        on("Network.dataReceived", self._on_data)
        on("Network.loadingFinished", self._on_finished)
        on("Network.loadingFailed", self._on_failed)
        on("Network.webSocketCreated", self._on_ws_created)
        on("Network.webSocketClosed", lambda p: self._ws.pop(p.get("requestId", ""), None))
        on("Network.webSocketFrameReceived", self._on_ws_frame)
        on("Network.webSocketFrameSent", lambda p: self._log_frame(p, "sent"))
        for event, fn in (("console", self._on_console), ("pageerror", self._on_page_error)):
            try:
                self.page.on(event, fn)
                self._page_listeners.append((event, fn))
            except Exception:
                pass
        # The buffer sizes bound how much response data Chrome keeps for this session: getResponseBody (the
        # non-streaming fallback and the diagnostics bodies) only works for bodies still in that buffer.
        await self.cdp.send(
            "Network.enable",
            {"maxTotalBufferSize": 64 * 1024 * 1024, "maxResourceBufferSize": 32 * 1024 * 1024},
        )
        await self.set_blocking(block_resources)

    async def set_blocking(self, block: bool) -> None:
        """Turn blocking of BLOCKED_RESOURCE_PATTERNS on/off for this tab (the engine lifts it for media asks)."""
        if self.cdp:
            await self.cdp.send("Network.setBlockedURLs", {"urls": BLOCKED_RESOURCE_PATTERNS if block else []})

    async def detach(self) -> None:
        for body in list(self._bodies.values()):
            if body.stream_task is not None and not body.stream_task.done():
                body.stream_task.cancel()
        for cap in list(self._captures):
            self.cancel(cap)
        self._captures.clear()
        self._owner.clear()
        self._bodies.clear()
        self._open.clear()
        self._streaming.clear()
        self._ws.clear()
        for event, fn in self._page_listeners:
            try:
                self.page.remove_listener(event, fn)
            except Exception:
                pass
        self._page_listeners.clear()
        if self.cdp:
            try:
                await self.cdp.detach()
            except Exception:
                pass
            self.cdp = None

    def expect(self, pattern: re.Pattern[str] | str, method: str | None = "POST", kind: str = "single") -> StreamCapture:
        """Arm a capture for requests whose URL matches ``pattern`` (``re.search``) and, unless ``method`` is
        None, whose HTTP method matches. Arm it before the action that triggers the request.

        The caller must ``cancel`` every capture it arms (also on error), or it keeps claiming requests.
        """
        if isinstance(pattern, str):
            pattern = re.compile(pattern)
        if kind == "ws":
            method = None
        cap = StreamCapture(pattern, method, kind)
        self._captures.append(cap)
        if kind == "multi":  # long-poll channels opened before we armed also carry the answer
            for rid, (url, meth) in list(self._open.items()):
                if rid not in self._owner and cap.matches(url, meth):
                    self._owner[rid] = cap
                    body = self._bodies[rid] = _Body(skip_buffered=True)
                    cap._bind(rid, url, None)
                    if rid in self._streaming:
                        body.streaming = True  # enabled for an earlier owner: its next chunks come to us as is
                    else:
                        body.stream_task = asyncio.ensure_future(self._enable_streaming(rid))
        return cap

    def cancel(self, cap: StreamCapture) -> None:
        """Disarm ``cap`` and release its requests; idempotent. Data still arriving on them is ignored.

        A long-poll released here stays open in the page (and streaming, if it was enabled); a later multi
        capture adopts it again and receives its chunks from then on.
        """
        if cap in self._captures:
            self._captures.remove(cap)
        for rid in [r for r, c in self._owner.items() if c is cap]:
            self._owner.pop(rid, None)
            self._bodies.pop(rid, None)
        cap._finish(ResponseError("cancelled"))

    # -- diagnostics log --------------------------------------------------------------

    def _log_request(self, params: dict[str, Any]) -> None:
        # One entry per requestWillBeSent. A redirect reuses its requestId, so it adds a second entry and
        # _log_by_id then points at the newest one; evicting the older entry later leaves that index alone.
        req = params.get("request", {})
        rtype = params.get("type") or "Other"
        url = req.get("url", "")
        if rtype not in LOG_TYPES or url.startswith(("data:", "blob:", "chrome-extension:")):
            return
        rid = params.get("requestId", "")
        entry = {"t": round(time.time(), 3), "id": rid, "type": rtype, "method": req.get("method"), "url": url[:2000]}
        if req.get("postData") and not _NOISE.search(url):
            entry["request_body"] = req["postData"][:4000]
        if params.get("redirectResponse"):
            entry["redirected_from_status"] = params["redirectResponse"].get("status")
        if len(self._log) == self._log.maxlen:  # the append below drops _log[0]: unindex it first
            old = self._log[0]
            old_id = old.get("id", "")
            if self._log_by_id.get(old_id) is old:  # not if the id now indexes a newer entry (redirect)
                del self._log_by_id[old_id]
        self._log.append(entry)
        self._log_by_id[rid] = entry

    def _on_console(self, msg: Any) -> None:
        try:
            if msg.type in ("error", "warning"):
                self._console.append({"t": round(time.time(), 3), "type": msg.type, "text": msg.text[:600]})
        except Exception:
            pass

    def _on_page_error(self, err: Any) -> None:
        self._console.append({"t": round(time.time(), 3), "type": "pageerror", "text": str(err)[:1000]})

    def _log_frame(self, params: dict[str, Any], direction: str) -> None:
        # WebSocket frames (sent and received) go into the socket's log entry: the first 40, 1500 chars each.
        entry = self._log_by_id.get(params.get("requestId", ""))
        if entry is None:
            return
        frames = entry.setdefault("frames", [])
        if len(frames) < 40:
            payload = (params.get("response") or {}).get("payloadData", "")
            frames.append({"dir": direction, "data": payload[:1500]})

    def console_log(self) -> list[dict[str, Any]]:
        return list(self._console)

    async def network_log(self, with_bodies: bool = False, max_bodies: int = 25, max_chars: int = 20000) -> list[dict[str, Any]]:
        """The tab's recent requests. ``with_bodies`` adds the head of each XHR/fetch response body
        still held by the browser (newest first, up to ``max_bodies``).

        Used by diagnostics bundles. Returns copies, so adding bodies never grows the live log. A body the
        browser no longer holds (see the buffer sizes in ``attach``) shows up as ``response_body_error``.
        """
        entries = [dict(e) for e in self._log]
        if with_bodies and self.cdp is not None:
            n = 0
            for e in reversed(entries):
                if n >= max_bodies:
                    break
                if e["type"] not in ("XHR", "Fetch", "EventSource", "Document") or not e.get("finished") \
                        or _NOISE.search(e["url"]):
                    continue
                n += 1
                try:
                    res = await asyncio.wait_for(self.cdp.send("Network.getResponseBody", {"requestId": e["id"]}), 5)
                    body = res.get("body", "")
                    if res.get("base64Encoded"):
                        # Decode only what looks like text: JSON, HTML/XML, or Google's ")]}'" anti-XSSI prefix.
                        raw = base64.b64decode(body)
                        body = raw.decode("utf-8", "replace") if raw[:1] in (b"{", b"[", b"<", b")") else f"<{len(raw)} bytes binary>"
                    e["response_body"] = body[:max_chars]
                    e["response_chars"] = len(body)
                except Exception as exc:  # noqa: BLE001
                    e["response_body_error"] = str(exc)[:120]
        return entries

    # -- HTTP ------------------------------------------------------------------

    def _on_request(self, params: dict[str, Any]) -> None:
        self._log_request(params)
        req = params.get("request", {})
        rid, url, method = params.get("requestId", ""), req.get("url", ""), req.get("method", "GET")
        if params.get("redirectResponse"):
            return  # a redirect keeps the original requestId, so its tracking and ownership carry over
        self._open[rid] = (url, method)
        # Captures are tried in arming order; the first match owns the request. A single capture takes
        # only its first request.
        for cap in self._captures:
            if cap.kind == "ws" or (cap.kind == "single" and cap.request_ids):
                continue
            if cap.matches(url, method):
                self._owner[rid] = cap
                self._bodies[rid] = _Body()
                cap._bind(rid, url, req.get("postData"))
                break

    def _on_response(self, params: dict[str, Any]) -> None:
        rid = params.get("requestId", "")
        resp = params.get("response", {})
        entry = self._log_by_id.get(rid)
        if entry is not None:
            entry.update(status=resp.get("status"), mime=resp.get("mimeType"))
            if resp.get("status", 0) >= 400:
                entry["status_text"] = resp.get("statusText")
        cap = self._owner.get(rid)
        body = self._bodies.get(rid)
        if not cap or not body:
            return
        if cap.status is None or cap.kind == "single":
            cap.status, cap.mime = resp.get("status"), resp.get("mimeType")
        # Streaming is enabled once the response headers are in. Requests adopted by expect() already have
        # a stream task, started there, or are streaming already.
        if body.stream_task is None and not body.streaming:
            body.stream_task = asyncio.ensure_future(self._enable_streaming(rid))

    async def _enable_streaming(self, rid: str) -> None:
        """Switch the request to streaming (``Network.streamResourceContent``).

        The reply carries everything the browser buffered so far; after it, every ``Network.dataReceived``
        event carries its chunk (without streaming those events have no data). Order of delivery is:
        buffered data, then chunks parked in ``early`` while this call was in flight, then live chunks.

        A refused call still counts as streaming when Chrome already streams the request to this session (an
        earlier owner enabled it, or chunks with data arrived meanwhile): the parked chunks are delivered
        either way, never stranded in ``early``.
        """
        body = self._bodies.get(rid)
        if not body:
            return
        res: dict[str, Any] | None = None
        if self.cdp is not None:
            try:
                res = await self.cdp.send("Network.streamResourceContent", {"requestId": rid})
            except Exception:
                res = None  # finished already / unsupported / already streaming
        if res is not None and rid in self._open:
            self._streaming.add(rid)  # stays on in Chrome until the request ends, whoever owns it
        if self._bodies.get(rid) is not body:
            return  # released (cancelled) meanwhile; a later owner has its own body and stream state
        # Not streaming: the whole body is read at the end instead (_complete)
        body.streaming = res is not None or rid in self._streaming or bool(body.early)
        if res and res.get("bufferedData") and not body.skip_buffered:
            self._push(rid, base64.b64decode(res["bufferedData"]))
        for data in body.early:
            self._push(rid, data)
        body.early.clear()

    def _push(self, rid: str, data: bytes) -> None:
        cap, body = self._owner.get(rid), self._bodies.get(rid)
        if cap and body:
            cap._push_text(body.decoder.decode(data))

    def _on_data(self, params: dict[str, Any]) -> None:
        rid = params.get("requestId", "")
        body = self._bodies.get(rid)
        if not body or not params.get("data"):
            return
        data = base64.b64decode(params["data"])
        # While a streamResourceContent call is in flight, park the chunk so it follows the buffered data that
        # call returns. Otherwise pass it through: a chunk with data proves Chrome streams the request.
        if body.stream_task is not None and not body.stream_task.done():
            body.early.append(data)
        else:
            body.streaming = True
            self._push(rid, data)

    def _on_finished(self, params: dict[str, Any]) -> None:
        rid = params.get("requestId", "")
        entry = self._log_by_id.get(rid)
        if entry is not None:
            entry.update(finished=True, size=params.get("encodedDataLength"),
                         ms=round((time.time() - entry["t"]) * 1000))
        self._open.pop(rid, None)
        self._streaming.discard(rid)
        if rid in self._owner:
            asyncio.ensure_future(self._complete(rid))  # needs CDP round trips: can't await in a handler

    async def _complete(self, rid: str, error: Exception | None = None) -> None:
        """Deliver the rest of a finished (or failed/aborted) request and release it.

        Waits for the stream task first, so buffered data is never queued after the end. Without streaming,
        the whole body is read now, unless the request is an adopted long-poll (``skip_buffered``), whose
        full body would replay pre-arming traffic. Only single captures end here; multi captures go on with
        their next request.
        """
        cap, body = self._owner.get(rid), self._bodies.get(rid)
        if not cap or not body:
            return
        if body.stream_task is not None:
            try:
                await body.stream_task
            except asyncio.CancelledError:
                pass
            except Exception as exc:
                from . import diagnostics

                diagnostics.logger().warning("NetworkTap stream_task failed for %s: %r", rid, exc)
        if not body.streaming and error is None and self.cdp is not None and not body.skip_buffered:
            try:
                res = await self.cdp.send("Network.getResponseBody", {"requestId": rid})
                raw = res.get("body", "")
                self._push(rid, base64.b64decode(raw) if res.get("base64Encoded") else raw.encode("utf-8"))
            except Exception:
                pass
        tail = body.decoder.decode(b"", final=True)  # a dangling partial UTF-8 sequence becomes U+FFFD
        if tail:
            cap._push_text(tail)
        self._owner.pop(rid, None)
        self._bodies.pop(rid, None)
        if cap.kind == "single":
            cap._finish(error)

    def _on_failed(self, params: dict[str, Any]) -> None:
        rid = params.get("requestId", "")
        entry = self._log_by_id.get(rid)
        if entry is not None:
            entry.update(failed=params.get("errorText"), canceled=params.get("canceled") or None,
                         blocked=params.get("blockedReason"))
        self._open.pop(rid, None)
        self._streaming.discard(rid)
        cap = self._owner.get(rid)
        if not cap:
            return
        body = self._bodies.get(rid)
        # Note: bytes_received is per capture, so for a multi capture data from an earlier request counts too.
        got_data = cap.bytes_received or (body is not None and body.early)
        if params.get("canceled") and got_data:
            asyncio.ensure_future(self._complete(rid))  # page aborted after reading (normal for some apps)
        elif cap.kind == "single":
            asyncio.ensure_future(
                self._complete(rid, ResponseError(f"Request failed: {params.get('errorText', 'unknown error')}"))
            )
        else:
            # Multi: long-polls get torn down and reopened routinely; the capture keeps matching the next one.
            self._owner.pop(rid, None)
            self._bodies.pop(rid, None)

    # -- WebSocket -------------------------------------------------------------

    def _on_ws_created(self, params: dict[str, Any]) -> None:
        rid, url = params.get("requestId", ""), params.get("url", "")
        self._ws[rid] = url
        self._log_request({"requestId": rid, "type": "WebSocket", "request": {"url": url, "method": "WS"}})

    def _on_ws_frame(self, params: dict[str, Any]) -> None:
        # Each received frame goes to the first ws capture whose pattern matches the socket URL, with a "\n"
        # appended so parsers can split frames like lines. Binary frames arrive base64-encoded (CDP's
        # payloadData) and are passed on as that text. The socket is not owned: every matching socket feeds
        # the capture, and ws captures never end by themselves.
        self._log_frame(params, "recv")
        url = self._ws.get(params.get("requestId", ""), "")
        payload = (params.get("response") or {}).get("payloadData", "")
        for cap in self._captures:
            if cap.kind == "ws" and cap.pattern.search(url):
                if not cap.request_ids:
                    cap._bind(params["requestId"], url, None)
                cap._push_text(payload + "\n")
                break
