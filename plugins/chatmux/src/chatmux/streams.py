"""Incremental decoders for the streaming formats web chat apps use.

* ``SSEReader``   – text/event-stream (ChatGPT, Claude, DeepSeek, Qwen)
* ``PatchDoc``    – the JSON-patch style "delta encoding" that ChatGPT and DeepSeek stream:
                    ``{"p": path, "o": op, "v": value}``, where an event without ``p``/``o``
                    re-uses the previous path and op.
* ``LineJSONReader`` – Google's length-prefixed JSON frames (Gemini)
* ``WebChannelReader`` – Google WebChannel back-channel frames (Gemini's current transport)
* ``LineReader``  – plain line splitting (NDJSON; SSE where every event is one line)
* ``iter_json_objects`` – every JSON value embedded in arbitrary text (e.g. Connect-RPC envelopes)
* ``pb_parse`` / ``pb_str`` / ``pb_walk`` – schema-less protobuf decoding (Gemini's WebChannel payloads)

Each provider parser feeds raw text chunks in and asks for a *snapshot* of the
answer so far; the engine diffs snapshots to emit deltas, which makes it robust
to providers that stream cumulative text instead of deltas.

Chunks arrive split at arbitrary points (network reads; fixture replays deliberately re-split streams into
7- and 333-character pieces), so every reader buffers incomplete input and must give the same result
however the text is cut. ``LineReader``, ``LineJSONReader``, ``WebChannelReader`` and ``iter_sse_json``
take ``None`` at EOF to flush any trailing partial line; ``SSEReader.feed`` takes ``str`` and
``SSEReader.flush()`` releases the trailing event. All ``feed`` methods are generators: the text is only
buffered once the result is iterated, so always consume it.
"""

from __future__ import annotations

import json
import re
from typing import Any, Callable, Iterator


class SSEReader:
    """Incremental Server-Sent-Events reader. ``feed`` yields ``(event, data)`` tuples.

    An event is dispatched on its blank line, so the last event of a body without a trailing blank line only
    comes out of ``flush()``. Multi-line ``data:`` fields are joined with "\\n"; ``id:`` and ``retry:`` are
    ignored.
    """

    def __init__(self) -> None:
        self._buf = ""
        self._event: str | None = None
        self._data: list[str] = []

    def feed(self, text: str) -> Iterator[tuple[str | None, str]]:
        self._buf += text
        while True:
            nl = self._buf.find("\n")
            if nl < 0:
                break
            line = self._buf[:nl].rstrip("\r")
            self._buf = self._buf[nl + 1 :]
            ev = self._line(line)
            if ev is not None:
                yield ev

    def flush(self) -> Iterator[tuple[str | None, str]]:
        if self._buf:
            line, self._buf = self._buf.rstrip("\r"), ""
            ev = self._line(line)
            if ev is not None:
                yield ev
        ev = self._dispatch()
        if ev is not None:
            yield ev

    def _line(self, line: str) -> tuple[str | None, str] | None:
        if line == "":
            return self._dispatch()
        if line.startswith(":"):  # SSE comment (keep-alive pings)
            return None
        field, _, value = line.partition(":")
        if value.startswith(" "):
            value = value[1:]
        if field == "data":
            self._data.append(value)
        elif field == "event":
            self._event = value
        elif not self._data and line.lstrip().startswith(("{", "[")):
            # Not SSE at all (plain JSON body, e.g. an error); surface it as data.
            self._data.append(line)
        return None

    def _dispatch(self) -> tuple[str | None, str] | None:
        if not self._data:
            self._event = None
            return None
        ev = (self._event, "\n".join(self._data))
        self._event, self._data = None, []
        return ev


def iter_sse_json(reader: SSEReader, text: str | None) -> Iterator[tuple[str | None, Any]]:
    """Feed ``text`` (or flush when None) and yield ``(event, parsed_json)``; non-JSON data is skipped.

    The OpenAI-style ``[DONE]`` sentinel is dropped too, so parsers never see it.
    """
    events = reader.flush() if text is None else reader.feed(text)
    for event, data in events:
        data = data.strip()
        if not data or data == "[DONE]":
            continue
        try:
            yield event, json.loads(data)
        except json.JSONDecodeError:
            continue


# ---------------------------------------------------------------------------
# JSON patch document
# ---------------------------------------------------------------------------

# Op names are compared lower-cased: ChatGPT sends e.g. "add"/"append"/"replace"/"patch", DeepSeek upper case.
# Any op that is not append/truncate/remove/batch (e.g. "add", "replace", "set") sets the value.
_APPEND_OPS = {"append"}
_BATCH_OPS = {"patch", "batch"}


def _split_path(path: str | None) -> list[str]:
    # JSON-Pointer-like: "/a/b" and "a/b" are the same path; "~1" / "~0" unescape "/" and "~" (RFC 6901).
    if not path:
        return []
    return [seg.replace("~1", "/").replace("~0", "~") for seg in path.strip("/").split("/") if seg != ""]


def _join_path(parent: str | None, child: str | None) -> str:
    # Sub-ops of a batch carry paths relative to the batch's own path.
    parent, child = parent or "", child or ""
    if not parent.strip("/"):
        return child
    if not child.strip("/"):
        return parent
    return parent.rstrip("/") + "/" + child.lstrip("/")


class PatchDoc:
    """A document mutated by ``{"p","o","v"}`` events.

    ``default_op(path, value, current)`` decides the op for an event that names a
    path but no op (provider specific; DeepSeek appends to ``.../content``).
    ``on_root`` is called with the new root whenever the whole document is replaced.

    The encoding is stateful: an event with neither ``p`` nor ``o`` (e.g. ``{"v": " more text"}``) re-uses
    the previous event's path and op, so events must be applied in stream order and one PatchDoc must not
    be shared between streams. Missing containers on a path are created on the fly; paths that cannot be
    resolved are ignored rather than raised (best effort).
    """

    def __init__(
        self,
        default_op: Callable[[str, Any, Any], str] | None = None,
        on_root: Callable[[Any], None] | None = None,
    ) -> None:
        self.root: Any = {}
        self.last_path: str | None = None
        self.last_op: str | None = None
        self._default_op = default_op or (lambda path, value, current: "set")
        self._on_root = on_root

    @staticmethod
    def is_patch_event(obj: Any) -> bool:
        """Heuristic: has ``v``/``o`` but is not a typed control event (``type``) or an OpenAI-style chunk
        (``choices``), which share the stream with patch events."""
        return (
            isinstance(obj, dict)
            and ("v" in obj or "o" in obj)
            and "type" not in obj
            and "choices" not in obj
        )

    def apply_event(self, obj: dict[str, Any]) -> None:
        value = obj.get("v")
        if "p" not in obj and "o" not in obj:
            if (
                isinstance(value, list)
                and value
                and isinstance(value[0], dict)
                and ("p" in value[0] or "o" in value[0])
            ):
                # ChatGPT delta_encoding omits "o": "patch" on follow-up patch arrays.
                path, op = "", "patch"
            elif self.last_path is None and self.last_op is None:
                path, op = "", "set"  # first event: the initial document
            else:
                path, op = self.last_path or "", self.last_op or "append"
        else:
            # Only "o" given: keep the previous path. Only "p" given: the op comes from default_op.
            path = obj.get("p", self.last_path if "p" not in obj else "") or ""
            op = obj.get("o") or self._default_op(path, value, self.get(path))
        op_l = op.lower()
        if op_l in _BATCH_OPS:
            if isinstance(value, list):
                for sub in value:
                    if isinstance(sub, dict):
                        sub_path = _join_path(path, sub.get("p"))
                        sub_op = sub.get("o") or self._default_op(sub_path, sub.get("v"), self.get(sub_path))
                        self.apply(sub_path, sub_op, sub.get("v"))
            return  # batches don't become the inherited op
        self.apply(path, op, value)
        self.last_path, self.last_op = path, op

    # -- primitive operations ------------------------------------------------

    def get(self, path: str) -> Any:
        node = self.root
        for seg in _split_path(path):
            try:
                if isinstance(node, list):
                    node = node[int(seg)]
                elif isinstance(node, dict):
                    node = node[seg]
                else:
                    return None
            except (KeyError, IndexError, ValueError):
                return None
        return node

    def apply(self, path: str, op: str, value: Any) -> None:
        """Apply one op at ``path``. In lists, "-" means append and a negative index counts from the end
        (DeepSeek's ``fragments/-1/content``); an index past the end appends."""
        op = op.lower()
        segs = _split_path(path)
        if not segs:
            if op in _APPEND_OPS and isinstance(self.root, str) and isinstance(value, str):
                self.root += value
            elif op in _APPEND_OPS and isinstance(self.root, list):
                self.root.extend(value if isinstance(value, list) else [value])
            else:
                self.root = value
                if self._on_root:
                    self._on_root(value)
            return
        parent = self.root
        for i, seg in enumerate(segs[:-1]):
            parent = self._child(parent, seg, segs[i + 1])
            if parent is None:
                return
        last = segs[-1]
        if isinstance(parent, list):
            idx = self._list_index(parent, last)
            if idx is None:
                return
            current = parent[idx] if 0 <= idx < len(parent) else None
            new = self._combine(op, current, value)
            if new is _REMOVE:
                if 0 <= idx < len(parent):
                    parent.pop(idx)
            elif 0 <= idx < len(parent):
                parent[idx] = new
            else:
                parent.append(new)
        elif isinstance(parent, dict):
            new = self._combine(op, parent.get(last), value)
            if new is _REMOVE:
                parent.pop(last, None)
            else:
                parent[last] = new

    @staticmethod
    def _list_index(node: list[Any], seg: str) -> int | None:
        if seg == "-":
            return len(node)
        try:
            idx = int(seg)
        except ValueError:
            return None
        if idx < 0:
            idx += len(node)
        return len(node) if idx < 0 else idx

    @staticmethod
    def _child(node: Any, seg: str, next_seg: str) -> Any:
        # Step into node[seg], creating (or replacing a scalar with) a container shaped for the next segment:
        # a list when it is an index or "-", else a dict.
        def _make_container() -> dict[str, Any] | list[Any]:
            is_index = next_seg == "-" or next_seg.isdigit() or (next_seg.startswith("-") and next_seg[1:].isdigit())
            return [] if is_index else {}

        if isinstance(node, dict):
            if not isinstance(node.get(seg), (dict, list)):
                node[seg] = _make_container()
            return node[seg]
        if isinstance(node, list):
            idx = PatchDoc._list_index(node, seg)
            if idx is None:
                return None
            if idx >= len(node):
                node.append(_make_container())
                return node[-1]
            if not isinstance(node[idx], (dict, list)):
                node[idx] = _make_container()
            return node[idx]
        return None

    @staticmethod
    def _combine(op: str, current: Any, value: Any) -> Any:
        # The new value at a path; _REMOVE tells apply() to delete the key/item.
        if op in _APPEND_OPS:
            if isinstance(current, str) and isinstance(value, str):
                return current + value
            if isinstance(current, list):
                return current + (value if isinstance(value, list) else [value])
            return value
        if op == "truncate" and isinstance(current, (str, list)) and isinstance(value, int):
            return current[:value]
        if op == "remove":
            return _REMOVE
        return value  # add / replace / set / unknown


_REMOVE = object()  # sentinel from _combine; defined after the class but only looked up at call time


# ---------------------------------------------------------------------------
# Google length-prefixed JSON frames
# ---------------------------------------------------------------------------


class LineJSONReader:
    """Yields every complete line that parses as a JSON array/object.

    Google's batchexecute/StreamGenerate bodies look like ``)]}'\\n\\n123\\n[[...]]\\n45\\n[[...]]``;
    each JSON frame sits on its own line, so we can ignore the length prefixes.
    """

    def __init__(self) -> None:
        self._lines = LineReader()
        self._decoder = json.JSONDecoder()

    def feed(self, text: str | None) -> Iterator[Any]:
        for line in self._lines.feed(text):
            line = line.strip()
            if line.startswith(("[", "{")):
                try:
                    yield self._decoder.decode(line)
                except json.JSONDecodeError:
                    continue


def dig(obj: Any, *path: Any, default: Any = None) -> Any:
    """Safe nested lookup through dicts and lists."""
    for key in path:
        try:
            obj = obj[key]
        except (KeyError, IndexError, TypeError):
            return default
    return obj


class LineReader:
    """Splits a text stream into complete lines (NDJSON, and SSE where every event is one line)."""

    def __init__(self) -> None:
        self._buf = ""

    def feed(self, text: str | None) -> Iterator[str]:
        if text is None:
            lines, self._buf = [self._buf], ""
        else:
            self._buf += text
            *lines, self._buf = self._buf.split("\n")
        for line in lines:
            line = line.strip("\r")
            if line.strip():
                yield line


# WebChannelReader: a "<length>\n" header; a header still being received; a plausible frame start (a header
# followed by JSON, or JSON at the start of a line); and what to keep of skipped text (the part of a frame start
# that may be cut at the chunk boundary).
_WC_HEADER = re.compile(r"([0-9]+)[ \t\r]*\n")
_WC_PARTIAL_HEADER = re.compile(r"[0-9]+[ \t\r]*\Z")
_WC_RESYNC = re.compile(r"[0-9]+[ \t\r]*\n(?=[\[{])|\n(?=[ \t\r]*[\[{])")
_WC_TAIL = re.compile(r"(?:[0-9]+[ \t\r]*)?(?:\n[ \t\r]*)?\Z")


class WebChannelReader:
    """Google WebChannel/BrowserChannel back-channel: ``<length>\\n<json>`` frames, back to back.

    Unlike LineJSONReader the length prefix is honoured: frames are not newline-terminated (the next length
    follows the JSON directly, e.g. ``14\\n[[6,["noop"]]]5126\\n[[7,...``).
    The length is compared in Python characters (code points); Gemini's frames are ASCII (base64 payloads),
    where that equals any byte or UTF-16 count. An incomplete frame stays buffered until more text arrives.

    Text that is neither a header nor JSON (e.g. a long-poll adopted mid-frame) is skipped up to the next
    plausible frame start (a header followed by JSON, or JSON at the start of a line), so the reader
    resynchronises instead of stalling. While skipping, a "[" inside the skipped text is not taken for unframed
    JSON, whatever the chunk boundaries. A header whose body does not decode is dropped alone, so a bogus header
    cannot swallow the real frames behind it.
    """

    def __init__(self) -> None:
        self._buf = ""
        self._synced = True  # the buffer starts at a frame boundary; False while skipping garbage

    def feed(self, text: str | None) -> Iterator[Any]:
        if text:
            self._buf += text
        while True:
            if not self._synced:
                found = _WC_RESYNC.search(self._buf)
                if found is None:
                    self._buf = self._buf[_WC_TAIL.search(self._buf).start() :]
                    return
                self._buf, self._synced = self._buf[found.start() :], True
            buf = self._buf = self._buf.lstrip()
            header = _WC_HEADER.match(buf)
            if header:
                start, size = header.end(), int(header.group(1))
                if len(buf) - start < size:
                    return  # incomplete frame: wait for more text
                try:
                    obj = json.loads(buf[start : start + size])
                except json.JSONDecodeError:
                    # Not a frame after all: drop just the header and resynchronise on what follows it.
                    self._buf, self._synced = buf[start:], False
                    continue
                self._buf = buf[start + size :]
                yield obj
            elif buf.startswith(("[", "{")):  # unframed JSON line (some proxies)
                try:
                    obj, end = json.JSONDecoder().raw_decode(buf)
                except json.JSONDecodeError:
                    # Incomplete so far, unless a plausible frame start follows: then this was garbage.
                    if _WC_RESYNC.search(buf, 1) is None:
                        return
                    self._buf, self._synced = buf[1:], False
                    continue
                self._buf = buf[end:]
                yield obj
            elif not buf or _WC_PARTIAL_HEADER.match(buf):
                return  # nothing yet, or a header still being received
            else:
                self._synced = False  # neither a header nor JSON: skip to the next frame start


def iter_json_objects(text: str) -> Iterator[Any]:
    """Yield every top-level JSON object/array embedded anywhere in ``text``.

    Scans for "{" / "[" and skips one character whenever decoding fails there, so binary framing (e.g.
    Connect-RPC envelope headers) between values is stepped over. Stateless: give it complete text, since a
    value cut at a chunk boundary is skipped, not buffered.
    """
    decoder = json.JSONDecoder()
    i = 0
    while True:
        starts = [p for p in (text.find("{", i), text.find("[", i)) if p >= 0]
        if not starts:
            return
        i = min(starts)
        try:
            obj, end = decoder.raw_decode(text, i)
        except json.JSONDecodeError:
            i += 1
            continue
        yield obj
        i = end


# ---------------------------------------------------------------------------
# Schema-less protobuf (Gemini's WebChannel payloads)
# ---------------------------------------------------------------------------
#
# There is no .proto for these messages, so they are decoded by wire format alone. A length-delimited field
# (wire type 2) may be a string, raw bytes or a nested message, and the wire format cannot tell which: callers
# try pb_str / pb_parse and recognise the messages they want by shape (e.g. a string field 1 starting "rc_").


def _varint(data: bytes, i: int) -> tuple[int, int]:
    """Decode a base-128 varint at ``data[i]``; returns (value, next index). Raises ValueError if malformed."""
    shift = result = 0
    while True:
        if i >= len(data):
            raise ValueError("truncated varint")
        b = data[i]
        i += 1
        result |= (b & 0x7F) << shift
        if not b & 0x80:
            return result, i
        shift += 7
        if shift > 63:
            raise ValueError("varint too long")


def pb_parse(data: bytes) -> list[tuple[int, int, Any]] | None:
    """Parse protobuf wire format into ``[(field, wire_type, value)]``; None if ``data`` isn't a message.

    Length-delimited values stay raw ``bytes``: use ``pb_parse`` / ``pb_str`` to interpret them.
    Fixed64/fixed32 values stay raw bytes too. Groups (wire types 3/4), field number 0, overruns and trailing
    garbage make the whole result None, which is how plain strings are usually told apart from messages.
    Empty input parses as an empty message ([]).
    """
    out: list[tuple[int, int, Any]] = []
    i = 0
    try:
        while i < len(data):
            key, i = _varint(data, i)
            field, wt = key >> 3, key & 7
            if field == 0:
                return None
            if wt == 0:
                val, i = _varint(data, i)
            elif wt == 1:
                val, i = data[i : i + 8], i + 8
            elif wt == 2:
                ln, i = _varint(data, i)
                if i + ln > len(data):
                    return None
                val, i = data[i : i + ln], i + ln
            elif wt == 5:
                val, i = data[i : i + 4], i + 4
            else:
                return None
            out.append((field, wt, val))
    except ValueError:
        return None
    return out if i == len(data) else None


def pb_str(value: Any) -> str | None:
    """A length-delimited value as text, or None if it is not bytes or not valid UTF-8."""
    if not isinstance(value, (bytes, bytearray)):
        return None
    try:
        return bytes(value).decode("utf-8")
    except UnicodeDecodeError:
        return None


def pb_walk(data: bytes, depth: int = 0) -> Iterator[list[tuple[int, int, Any]]]:
    """Yield every (sub)message reachable from ``data`` (best effort, depth-limited).

    Some strings happen to be valid wire format, so this also yields false "messages" decoded from text:
    callers must check a message's shape before trusting it.
    """
    if depth > 40:
        return
    msg = pb_parse(data)
    if msg is None:
        return
    yield msg
    for _f, wt, val in msg:
        if wt == 2 and len(val) > 1:
            yield from pb_walk(val, depth + 1)
