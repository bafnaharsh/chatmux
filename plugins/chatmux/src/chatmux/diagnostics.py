"""Diagnostics: capture everything needed to fix a failure, at the moment it happens.

When an ask fails (or an adapter quietly falls back to reading the page, which means the site
changed), the client saves a bundle under ``~/.chatmux/diagnostics/<time>-<provider>-<category>/``:

    SUMMARY.md       what failed, the likely cause, which file to change, the step timeline
    report.json      the same, structured: error, traceback, timeline, adapter config, environment
    screenshot.png   the tab when it failed
    page.html        DOM snapshot (scripts and styles stripped, secrets redacted, capped at 3 MB)
    page.txt         the page's visible text (tail)
    selectors.json   how many elements each of the adapter's selectors matches, and if visible
    network.jsonl    the tab's recent API requests: method, url, status, mime, size, timing,
                     request body head, response body head, WebSocket frames (secret keys redacted)
    stream.txt       the raw stream the adapter captured, if any
    fixture.json     stream.txt in the tests/fixtures format, ready for a regression test
    console.jsonl    page console errors and warnings

``chatmux report --zip`` packages recent bundles, the last doctor report and the log into one zip
to hand over for a fix. Bundles hold prompts, answers and a screenshot of the page; never cookies
or auth headers. Setting ``diagnostics``: "on" (failures and adapter drift, default), "always"
(every ask), "off".

Contracts worth knowing before editing:
  * save_bundle never raises and is capped at 60s: diagnostics must never break or hang an ask.
    client.py calls it when ``wanted`` says so and puts the bundle path on the exception
    (``exc.diagnostics``) or, for drift, in ``result.meta["diagnostics"]``; the front ends and jobs
    pass it on. doctor.site_check calls it directly.
  * Logging goes only to ~/.chatmux/logs/chatmux.log, never stdout: stdout is the MCP protocol channel.
  * classify() matches error message wording from providers/base.py, client.py and browser.py
    (tests/test_diagnostics.py covers it): reword an error there and update classify too.
  * The bundle folder is first named after the exception class and renamed to the category once
    classify has run (with -2, -3, ... if a same-second bundle has that name already).
    docs/FIXING.md is the human guide to reading a bundle.
  * Bundles get shared (`chatmux report --zip`), so secrets are redacted as they are written: hidden
    inputs, token <meta> tags and secret data-* attributes in page.html; secret-keyed values in
    network.jsonl bodies and WS frames; proxy credentials (schemeless too); the user's home folder
    and the browser executable's folder in environment. Cookies and request headers are never logged.
"""

from __future__ import annotations

import asyncio
import inspect
import json
import locale
import logging
import os
import platform
import re
import shutil
import sys
import time
import traceback
import zipfile
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import TYPE_CHECKING, Any, Iterable, Sequence

from . import config
from .errors import (
    AnonymousNotSupported,
    AttachmentError,
    BrowserError,
    HandoffUnavailable,
    JobNotFound,
    NotLoggedIn,
    ProviderNotSetUp,
    ResponseError,
    SendFailed,
    UnknownProvider,
    UsageLimit,
)
from .jobs import JobNotRecoverable

if TYPE_CHECKING:
    from .providers import Provider
    from .types import AskOptions, ChatResult

KEEP_BUNDLES = 60  # newest bundle folders kept (caps disk use: each holds a screenshot and DOM)
KEEP_DOCTOR_REPORTS = 20  # newest doctor-<time>.json reports kept
MAX_HTML = 3_000_000  # chars of page.html kept
# errors that are the user's to act on, not bugs: no bundle (ValueError/TypeError: bad arguments)
_NOT_BUGS = (ProviderNotSetUp, AnonymousNotSupported, UnknownProvider, JobNotFound, JobNotRecoverable,
             HandoffUnavailable, ValueError, TypeError)
_REPO_HINT = "src/chatmux/"  # prefix of the repo paths named in hints

_log: logging.Logger | None = None


# ------------------------------------------------------------------ logging

def logger() -> logging.Logger:
    """``chatmux`` logger writing to ~/.chatmux/logs/chatmux.log (never stdout: MCP owns it).

    Set up once per process. Several processes (CLI, MCP server, job workers) append to the same
    file; rotation is not coordinated between them (on Windows a rollover can fail while another
    process has the file open, which logging reports on stderr). If the folder is not writable,
    logging is silently off.
    """
    global _log
    if _log is not None:
        return _log
    log = logging.getLogger("chatmux")
    log.setLevel(logging.INFO)
    log.propagate = False  # keep records away from root handlers, which may print to a console
    try:
        d = config.home() / "logs"
        d.mkdir(parents=True, exist_ok=True)
        h = RotatingFileHandler(d / "chatmux.log", maxBytes=2_000_000, backupCount=3, encoding="utf-8")
        h.setFormatter(logging.Formatter("%(asctime)s %(process)d %(levelname)s %(message)s"))
        log.addHandler(h)
    except OSError:
        log.addHandler(logging.NullHandler())
    _log = log
    return log


def bundles_dir() -> Path:
    """~/.chatmux/diagnostics: one folder per bundle, plus doctor-<time>.json files (doctor.py)."""
    p = config.home() / "diagnostics"
    p.mkdir(parents=True, exist_ok=True)
    return p


# ------------------------------------------------------------------ timeline

def _short(v: Any, n: int = 300) -> Any:
    """``v`` kept JSON-friendly and short: scalars as is, anything else as a truncated string."""
    if isinstance(v, str):
        return v if len(v) <= n else v[:n] + f"... ({len(v)} chars)"
    if isinstance(v, (int, float, bool)) or v is None:
        return v
    return _short(str(v), n)


class Timeline:
    """Steps of one ask with timings, plus references the bundle writer needs.

    The engine (client.py) fills ``page`` / ``tap`` / ``cap`` / ``parser`` as the ask gets that far,
    so a bundle captures whatever existed when it failed; any of them may still be None.
    """

    def __init__(self, op: str = "ask") -> None:
        self.op = op
        self.t0 = time.time()
        self.steps: list[dict[str, Any]] = []
        self.page: Any = None  # the Playwright tab
        self.tap: Any = None  # tap.NetworkTap: network and console log
        self.cap: Any = None  # the StreamCapture of the answer stream
        self.parser: Any = None  # the adapter's stream parser

    def add(self, step: str, **info: Any) -> None:
        self.steps.append({"t": round(time.time() - self.t0, 2), "step": step,
                           **{k: _short(v) for k, v in info.items() if v is not None}})

    def text(self) -> str:
        return "\n".join(
            f"{s['t']:7.2f}s  {s['step']}" + "".join(f"  {k}={v}" for k, v in s.items() if k not in ("t", "step"))
            for s in self.steps
        )


# ------------------------------------------------------------------ policy

def mode(settings: dict[str, Any]) -> str:
    """The ``diagnostics`` setting; an unknown value counts as "on"."""
    m = str(settings.get("diagnostics", "on")).lower()
    return m if m in ("on", "off", "always") else "on"


def wanted(settings: dict[str, Any], exc: BaseException | None, drift: bool = False) -> bool:
    """Whether to save a bundle: for a failure (``exc``), unless it is the user's to fix or a
    cancellation; for a success, on drift or with "always"."""
    m = mode(settings)
    if m == "off":
        return False
    if exc is not None:
        return not isinstance(exc, _NOT_BUGS) and not isinstance(exc, asyncio.CancelledError)
    return drift or m == "always"


def drift_warnings(result: "ChatResult") -> list[str]:
    """Warnings that mean the adapter no longer fits the site (worth a bundle).

    Matches substrings of the warnings the engine and adapters attach to a result, so rewording
    those warnings can change what counts as drift. An answer read from the page (source "dom")
    always counts: the network stream was not recognised.
    """
    keys = ("network format not recognised", "not found", "could not", "did not", "no generated", "unavailable")
    out = [w for w in result.warnings if any(k in w.lower() for k in keys)]
    if result.source == "dom" and not out:
        out.append("answer was read from the page, not the network stream")
    return out


# ------------------------------------------------------------------ classification

def provider_file(prov: "Provider") -> str:
    """Repo path of the adapter's source file, for hints (e.g. src/chatmux/providers/chatgpt.py)."""
    try:
        return _REPO_HINT + "providers/" + Path(inspect.getsourcefile(type(prov)) or "").name
    except Exception:
        return _REPO_HINT + "providers/"


# (phrases, category, diagnosis, hints, with_common): the first row whose phrases occur in the
# lowercased message wins. ``{pf}`` in a hint becomes the adapter's file path; ``with_common`` appends
# the shared adapter/engine hint. The phrases must match the messages raised by providers/base.py
# ("message box", "browser check", "blocked" in wait_ready), client._goto ("unreachable"), browser.py
# ("debugging port") and client.py ("could not decode", "could not reopen", "timed out", "stalled").
_BROWSER_HITS: tuple[tuple[tuple[str, ...], str, str, tuple[str, ...], bool], ...] = (
    (("message box",), "composer_not_found", "The chat input box was not found on the page.",
     ("selectors.json `composer` shows which `composer_selectors` match (count/visible). Look at "
      "screenshot.png: a login wall, cookie banner, captcha or a redesigned page?",
      "Fix: update `composer_selectors` (and `popup_selectors` for banners) in the adapter."), True),
    (("browser check",), "bot_check", "The site showed a browser check (Cloudflare or similar).",
     ("Run `chatmux open <target>`, pass the check by hand, then retry. Not an adapter bug.",), False),
    (("blocked", "unreachable"), "network", "The site could not be reached from this network.",
     ("screenshot.png / page.txt show what loaded (a firewall block page, a DNS error...). "
      "Check proxy settings in report.json `environment`. Not an adapter bug.",), False),
    (("browser", "debugging port", "chromium"), "browser_launch", "The browser could not be started or reached.",
     ("report.json `environment.browser` shows the executable that was found. Set `browser_path` "
      "(`chatmux config browser_path=...`) or install Chrome/Edge; `chatmux stop` clears a stuck instance.",
      f"Launch code: `{_REPO_HINT}browser.py`."), False),
)
_RESPONSE_HITS: tuple[tuple[tuple[str, ...], str, str, tuple[str, ...], bool], ...] = (
    (("could not decode",), "format_changed", "The answer stream was captured but the parser found no text in it.",
     ("stream.txt holds the raw stream. Update the parser class in `{pf}` to read it, then save "
      "fixture.json into tests/fixtures/ (fill in the expected `text`) and run pytest.",), True),
    (("could not reopen",), "conversation_reopen",
     "A follow-up targeted a conversation the site could not reopen.",
     ("Expected for logged-out sessions (only their latest chat continues). If logged in, check "
      "`conversation_url_template` / `conversation_url_regex` in the adapter against the URL in "
      "report.json.",), True),
    (("timed out", "stalled"), "timeout", "The answer did not finish in time.",
     ("If the site finished (screenshot.png), the end-of-answer detection is wrong: the parser's `done` "
      "flag, `quiet_seconds`, `stop_selectors` (selectors.json `stop`). Otherwise raise "
      "`response_timeout` / `stall_timeout`. `chatmux recover` reads the finished answer.",), True),
)


def _hit_from(table: Sequence[tuple[tuple[str, ...], str, str, tuple[str, ...], bool]], low: str, pf: str,
              common: list[str]) -> tuple[str, str, list[str]] | None:
    """The first row of a phrase table matching ``low``, as a classify() result; None if none does."""
    for phrases, category, diagnosis, hints, with_common in table:
        if any(p in low for p in phrases):
            return category, diagnosis, [h.replace("{pf}", pf) for h in hints] + (common if with_common else [])
    return None


def classify(exc: BaseException | None, prov: "Provider", report: dict[str, Any]) -> tuple[str, str, list[str]]:
    """(category, one-line diagnosis, hints on what to check and change).

    ``exc`` None means adapter drift on a successful ask. The category also becomes the bundle
    folder's suffix. Order matters: UsageLimit is a ResponseError subclass, so it is tested first,
    and within BrowserError the phrase tables keep the specific rows before the generic "browser"
    catch-all (see ``_BROWSER_HITS`` / ``_RESPONSE_HITS`` for the phrases themselves).
    """
    pf = provider_file(prov)
    low = str(exc or "").lower()
    cand = report.get("candidate_streams") or []
    cand_line = (
        "Requests that look like the answer stream (see network.jsonl): "
        + "; ".join(f"{c['method']} {c['url'][:120]} [{c.get('mime')}, {c.get('size') or c.get('frames')}]"
                    + (" (matches stream_pattern)" if c.get("matches_pattern") else "") for c in cand[:4])
    ) if cand else "No request in network.jsonl looks like an answer stream."
    common = [f"Adapter: `{pf}` (class `{type(prov).__name__}`); shared logic: `{_REPO_HINT}providers/base.py`, engine: `{_REPO_HINT}client.py`."]

    if exc is None:
        return _hit(common, "adapter_drift", "The ask worked, but the adapter no longer fully fits the site.",
                    "If the answer came from the page: `stream_pattern` / `stream_method` / `stream_kind` no longer match "
                    "the site's API, or the parser decoded nothing. " + cand_line,
                    "If a model/mode/option was not found: compare the menu entries in selectors.json/page.html with "
                    "`model_menu_openers`, `tools_menu_openers`, `mode_items`, `thinking_items`.")
    if isinstance(exc, UsageLimit):
        return _hit(common, "usage_limit", "The site said the account is out of messages.",
                    "Check page.txt / screenshot.png: if there is no real limit notice, the detection is a false positive "
                    f"(`LIMIT_RE` in `{_REPO_HINT}health.py`, `detect_limit` in base.py).",
                    "Otherwise nothing to fix: the account cools down until the reset time (`chatmux accounts`).")
    if isinstance(exc, NotLoggedIn):
        return _hit(common, "login", "The site wants a login (session expired, or a sign-in wall).",
                    "Run `chatmux login <target>`. If the account IS logged in, the login check is wrong: "
                    f"`check_login` / `login_gate_selectors` in `{pf}` (see selectors.json `login_gate`).")
    if isinstance(exc, AttachmentError):
        return _hit(common, "attachment", "The site did not accept the uploaded files.",
                    "selectors.json `file_inputs` shows the page's <input type=file> elements; `attach_menu_items` in "
                    "base.py / the adapter lists the menu entries tried. Some sites only take uploads when logged in.")
    if isinstance(exc, BrowserError):
        return (_hit_from(_BROWSER_HITS, low, pf, common)
                or _hit(common, "browser", "A browser-level error."))
    if isinstance(exc, SendFailed):
        return _hit(common, "send_failed", "The prompt was typed but no answer request was seen.",
                    "timeline shows the send attempts. If the message bubble appears in screenshot.png, the site DID send: "
                    "`stream_pattern` no longer matches its API. " + cand_line,
                    "If the text is still in the composer: the Enter key / `send_selectors` no longer work.")
    if isinstance(exc, ResponseError):
        hit = _hit_from(_RESPONSE_HITS, low, pf, common)
        if hit:
            return hit
        status = getattr(exc, "status", None)
        return _hit(common, "http_error", f"The site answered with an error (HTTP {status or '?'}).",
                    "stream.txt / network.jsonl hold the error body. 401/403 usually means the session is not valid; "
                    "5xx is the site's problem.")
    return _hit(common, "unexpected", f"Unexpected {type(exc).__name__}.",
                "See the traceback in report.json; the timeline shows the last step reached.")


def _hit(common: list[str] | None, category: str, diagnosis: str, *hints: str) -> tuple[str, str, list[str]]:
    """A classify() result: ``hints`` in order, then the shared adapter/engine hint (when given)."""
    return category, diagnosis, [*hints, *(common or [])]


def candidate_streams(entries: Sequence[dict[str, Any]], pattern: str | None) -> list[dict[str, Any]]:
    """Requests in the network log that look like an answer stream.

    A heuristic for whoever fixes the adapter: streaming mime types, large JSON/text POST bodies,
    chatty WebSockets and EventSources, minus analytics noise. ``matches_pattern`` says whether the
    adapter's current ``stream_pattern`` (a regex) still matches the URL. Keeps the last 8.
    """
    rx = re.compile(pattern) if pattern else None
    noise = re.compile(r"analytics|telemetry|sentry|datadog|statsig|rgstr|/ces/|log(?:s|ging)?\b|metrics|beacon|"
                       r"collect|gstatic|recaptcha|turnstile|/cdn-cgi/", re.I)
    out = []
    for e in entries:
        url = e.get("url") or ""
        if noise.search(url):
            continue
        mime = (e.get("mime") or "").lower()
        streamy = any(k in mime for k in ("event-stream", "ndjson", "stream+json", "x-protobuf", "grpc"))
        big_post = e.get("method") == "POST" and (e.get("size") or 0) > 1500 and ("json" in mime or "text" in mime)
        ws = e.get("type") == "WebSocket" and len(e.get("frames") or []) >= 3
        if streamy or big_post or ws or e.get("type") == "EventSource":
            out.append({
                "method": e.get("method"), "url": url, "mime": e.get("mime"), "size": e.get("size"),
                "frames": len(e.get("frames") or []) or None, "status": e.get("status"),
                "matches_pattern": bool(rx and rx.search(url)),
            })
    return out[-8:]


# ------------------------------------------------------------------ environment

def _mask_home(path: str) -> str:
    """``path`` with the user's home folder replaced by ``~``, so a shared report does not carry the
    local user name."""
    try:
        p, h = Path(path), Path.home()
        if p == h:
            return "~"
        return "~/" + p.relative_to(h).as_posix()
    except (OSError, ValueError, RuntimeError):
        return path


def _mask_proxy(value: str) -> str:
    """A proxy URL with its credentials masked: ``http://user:pass@host`` and the schemeless
    ``user:pass@host`` form that proxy variables often use."""
    return re.sub(r"^[^@/]*@", "***@", re.sub(r"//[^@/]+@", "//***@", value))


def environment(settings: dict[str, Any] | None = None) -> dict[str, Any]:
    """Machine facts for report.json, environment.json and doctor. Proxy credentials are masked (with or
    without a scheme), the home folder shortened to ``~`` and the browser executable reduced to its name;
    accounts contribute only their mode and health."""
    from importlib import metadata

    # lazy: chatmux/__init__ imports client (and so this module) before it defines __version__
    from . import __version__
    from .browser import cdp_version, find_browser

    settings = settings or config.load_settings()

    def ver(pkg: str) -> str | None:
        try:
            return metadata.version(pkg)
        except Exception:
            return None

    state = config.browser_state() or {}
    cdp = cdp_version(state["port"]) if state.get("port") else None  # None: no browser running
    proxies = {k: _mask_proxy(v) for k, v in sorted(os.environ.items())
               if k.lower() in ("http_proxy", "https_proxy", "all_proxy", "no_proxy")}
    found = find_browser(settings.get("browser_path", ""))
    accounts = {
        p: {a: {"mode": s.get("mode"), "health": s.get("health")} for a, s in accts.items()}
        for p, accts in config.all_accounts().items()
    }
    return {
        "chatmux": __version__,
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "machine": platform.machine(),
        "packages": {p: ver(p) for p in ("playwright", "mcp", "fastapi", "filelock")},
        "locale": locale.getlocale(),
        "timezone": time.strftime("%z %Z"),
        "home": _mask_home(str(config.home())),
        "settings": settings,
        "browser": {
            # basename only: the full path holds the local user name and reports get shared
            "found": Path(found).name if found else None,
            "running": bool(cdp),
            "version": (cdp or {}).get("Browser"),
            "user_agent": (cdp or {}).get("User-Agent"),
            "mode": state.get("mode"),
        },
        "proxy_env": proxies,
        "accounts": accounts,
    }


# ------------------------------------------------------------------ bundle

# elements dropped from page.html: bulky and not needed to fix selectors
_STRIP = re.compile(r"<(script|style|noscript|svg)\b[^>]*>.*?</\1>", re.I | re.S)

# -- redaction: bundles get shared (`chatmux report --zip`), so secrets are removed as they are written

# an HTML tag's attributes, a quoted string allowed inside values so a '>' inside one does not end the tag
_TAG = r"""(?:[^>"']|"[^"]*"|'[^']*')*"""
_HTML_INPUT = re.compile(r"<input\b" + _TAG + ">", re.I)
_HTML_META = re.compile(r"<meta\b" + _TAG + ">", re.I)
_HTML_ATTR = re.compile(r"""(\s(?P<name>[A-Za-z_:][-A-Za-z0-9_:.]*)\s*=\s*)("[^"]*"|'[^']*'|[^\s>]+)""")
_HTML_INPUT_HIDDEN = re.compile(r"""\btype\s*=\s*["']?hidden(?=["'\s/>])""", re.I)
_HTML_META_NAME = re.compile(r"""\bname\s*=\s*["']?([^"'\s>]+)""", re.I)
_HTML_SECRET_META = re.compile(r"csrf|token|authenticity", re.I)
_HTML_SECRET_ATTR = re.compile(r"token|csrf|xsrf|authenticity|password|passwd|secret|session|cookie|auth|api[-_]?key",
                               re.I)

# request/response body keys whose values are secrets (case-insensitive): tokens, session ids, cookies,
# passwords. Applied to JSON bodies, form bodies and WebSocket frames of network.jsonl.
_SECRET_KEY = re.compile(
    r"token|csrf|xsrf|authenticity|password|passwd|secret|session|cookie|api[-_]?key|private[-_]?key|credential|authorization|bearer",
    re.I,
)
# one "key": value pair in a body that is not a single JSON document (SSE, NDJSON, truncated JSON)
_JSON_PAIR = re.compile(
    r'"(?P<key>[^"\\]{1,100})"(?P<sep>\s*:\s*)'
    r'(?:"[^"\\]*(?:\\.[^"\\]*)*"|\{[^{}]{0,4000}\}|\[[^\[\]]{0,4000}\]|[-+]?\d[\d.eE+-]*|true|false|null)'
)
# one key=value pair in a form-encoded body (or a query string)
_FORM_PAIR = re.compile(r"(?P<key>[A-Za-z0-9_.\[\]-]{1,100})=(?P<val>[^&\s;]{0,4000})")


def _redact_attr(m: re.Match[str]) -> str:
    """An HTML attribute with its value replaced by ``[redacted]``."""
    return f'{m.group(1)}"[redacted]"'


def sanitize_html(html: str) -> str:
    """Page HTML with secrets removed before page.html is written into a bundle that gets shared:

    * every ``value`` of an ``<input type=hidden>`` (CSRF tokens, session ids, ...)
    * ``<meta>`` tags whose ``name`` mentions csrf, token or authenticity
    * secret-looking ``data-*`` attributes (``data-session-id``, ``data-csrf-token``, ...)
    """
    def hidden(m: re.Match[str]) -> str:
        tag = m.group(0)
        if not _HTML_INPUT_HIDDEN.search(tag):
            return tag
        return _HTML_ATTR.sub(lambda a: _redact_attr(a) if a.group("name").lower() == "value" else a.group(0), tag)

    def meta(m: re.Match[str]) -> str:
        tag = m.group(0)
        name = _HTML_META_NAME.search(tag)
        if name and _HTML_SECRET_META.search(name.group(1)):
            return "<!-- meta tag with a token removed -->"
        return tag

    def data(m: re.Match[str]) -> str:
        name = m.group("name").lower()
        return _redact_attr(m) if name.startswith("data-") and _HTML_SECRET_ATTR.search(name) else m.group(0)

    return _HTML_ATTR.sub(data, _HTML_META.sub(meta, _HTML_INPUT.sub(hidden, html)))


def _jpair(m: re.Match[str]) -> str:
    if not _SECRET_KEY.search(m.group("key")):
        return m.group(0)
    return f'"{m.group("key")}"{m.group("sep")}"[redacted]"'


def _fpair(m: re.Match[str]) -> str:
    if not _SECRET_KEY.search(m.group("key")):
        return m.group(0)
    return f"{m.group('key')}=[redacted]"


def _redact_obj(obj: Any) -> Any:
    """Parsed JSON with every secret-keyed value replaced by ``"[redacted]"`` (recursively)."""
    if isinstance(obj, dict):
        return {k: "[redacted]" if _SECRET_KEY.search(str(k)) else _redact_obj(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_redact_obj(v) for v in obj]
    if isinstance(obj, str):
        if '"' in obj and ":" in obj:
            obj = _JSON_PAIR.sub(_jpair, obj)
        if "=" in obj:
            obj = _FORM_PAIR.sub(_fpair, obj)
    return obj


def redact_body(text: str | None) -> str | None:
    """A request/response body or WebSocket frame with secrets replaced.

    Valid JSON is parsed and walked by key, so nested objects and arrays are cleaned. Anything else
    (form-encoded, SSE, NDJSON, a truncated body) falls back to redacting ``"key": value`` and
    ``key=value`` pairs whose key looks like a secret.
    """
    if not text:
        return text
    s = text.strip()
    if s[:1] in ("{", "["):
        try:
            return json.dumps(_redact_obj(json.loads(s)), ensure_ascii=False)
        except ValueError:
            pass
    out = _JSON_PAIR.sub(_jpair, text) if ('"' in text and ":" in text) else text
    return _FORM_PAIR.sub(_fpair, out) if "=" in out else out


def redact_entry(e: dict[str, Any]) -> dict[str, Any]:
    """A network-log entry ready for network.jsonl: request/response bodies and WebSocket frame data
    with secret-keyed values redacted (see redact_body)."""
    out = dict(e)
    for k in ("request_body", "response_body"):
        if out.get(k):
            out[k] = redact_body(out[k]) or ""
    if out.get("frames"):
        out["frames"] = [{**f, "data": redact_body(f["data"]) or ""} if f.get("data") is not None else dict(f)
                         for f in out["frames"] if isinstance(f, dict)]
    return out


async def _page_artifacts(prov: "Provider", page: Any, out: Path, report: dict[str, Any]) -> None:
    """Screenshot, DOM, visible text, selector probe and adapter state checks of the tab.

    Each piece is tried on its own (and the probes are bounded) so one failure doesn't lose the
    rest; errors are noted in ``report["page"]`` instead. page.html is sanitised (sanitize_html) so
    hidden token inputs, token meta tags and secret data-* attributes do not go into a shared bundle.
    """
    if page is None or page.is_closed():
        report["page"] = None
        return
    info: dict[str, Any] = {"url": page.url}
    try:
        info["title"] = await page.title()
    except Exception:
        pass
    try:
        await page.screenshot(path=str(out / "screenshot.png"), timeout=10000)
    except Exception as exc:  # noqa: BLE001
        info["screenshot_error"] = str(exc)[:200]
    try:
        html = _STRIP.sub("", await page.content())
        (out / "page.html").write_text(sanitize_html(html)[:MAX_HTML], encoding="utf-8")
        info["html_chars"] = len(html)
    except Exception as exc:  # noqa: BLE001
        info["html_error"] = str(exc)[:200]
    try:
        text = await page.evaluate("() => document.body ? document.body.innerText : ''")
        (out / "page.txt").write_text(text[-30000:], encoding="utf-8")
    except Exception:
        pass
    try:
        (out / "selectors.json").write_text(json.dumps(await prov.probe_selectors(page), indent=2), encoding="utf-8")
    except Exception as exc:  # noqa: BLE001
        info["selectors_error"] = str(exc)[:200]
    for key, fn in (("is_generating", prov.is_generating), ("last_assistant_text", prov.last_assistant_text),
                    ("check_login", prov.check_login)):
        try:
            v = await asyncio.wait_for(fn(page), 5)
            info[key] = _short(v, 500)
        except Exception as exc:  # noqa: BLE001
            info[key] = f"error: {exc}"[:200]
    report["page"] = info


async def save_bundle(
    settings: dict[str, Any],
    prov: "Provider",
    account: str | None,
    exc: BaseException | None,
    tl: Timeline | None = None,
    *,
    prompt: str = "",
    opts: "AskOptions | None" = None,
    uploads: Sequence[str] = (),
    result: "ChatResult | None" = None,
    note: str = "",
) -> Path | None:
    """Write a diagnostics bundle; never raises. Returns its folder.

    Returns None if writing failed or took over 60s (a slow or hung page must not hang the ask).
    A bundle cut short that way can be left half-written, without report.json; list_bundles copes.
    A cancellation (CancelledError) still propagates: the caller is being cancelled.
    """
    try:
        return await asyncio.wait_for(
            _save(settings, prov, account, exc, tl, prompt, opts, uploads, result, note), 60
        )
    except Exception as err:  # noqa: BLE001
        logger().warning("could not save diagnostics: %s", err)
        return None


async def _save(settings, prov, account, exc, tl, prompt, opts, uploads, result, note) -> Path:  # noqa: ANN001
    """save_bundle's body (may raise). report.json and SUMMARY.md are written last, after
    classify(); files written before them stay if it is cut short."""
    tl = tl or Timeline()
    stamp = time.strftime("%Y%m%d-%H%M%S")
    # named after the exception class until classify() runs (renamed to the category at the end);
    # the stamp prefix makes folder names sort chronologically (_prune, list_bundles rely on it)
    pre_cat = type(exc).__name__ if exc is not None else "drift"
    out = bundles_dir() / f"{stamp}-{prov.name}-{pre_cat}"
    n = 1
    while out.exists():
        n += 1
        out = bundles_dir() / f"{stamp}-{prov.name}-{pre_cat}-{n}"
    out.mkdir(parents=True)

    report: dict[str, Any] = {
        "created_at": time.time(),
        "op": tl.op,
        "target": f"{prov.name}:{account}" if account else prov.name,
        "account_mode": (config.account_state(prov.name, account or "") or {}).get("mode"),
        "note": note,
        "error": None if exc is None else {
            "type": type(exc).__name__,
            "message": str(exc),
            "status": getattr(exc, "status", None),
            "conversation_id": getattr(exc, "conversation_id", None),
            "traceback": "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))[-8000:],
        },
        "request": {
            "prompt_chars": len(prompt),
            "prompt_head": prompt[:400],
            "options": (opts.__dict__ if opts is not None else None),
            "uploads": [Path(u).name for u in uploads],
        },
        "adapter": {
            "class": type(prov).__name__,
            "file": provider_file(prov),
            "tested": getattr(prov, "tested", None),
            "stream_pattern": prov.stream_pattern,
            "stream_method": prov.stream_method,
            "stream_kind": prov.stream_kind,
            "home_url": prov.home_url,
        },
        "timeline": tl.steps,
    }
    if result is not None:
        report["result"] = {"chars": len(result.text), "source": result.source, "warnings": result.warnings,
                            "conversation_id": result.conversation_id, "text_head": result.text[:500]}
        report["drift"] = drift_warnings(result)

    cap = tl.cap
    if cap is not None:  # the answer stream was armed (and maybe received data)
        report["capture"] = {"url": cap.url, "status": cap.status, "mime": cap.mime, "bytes": cap.bytes_received,
                             "request_body_head": (cap.request_body or "")[:3000]}
        if cap.body_text:
            (out / "stream.txt").write_text(cap.body_text, encoding="utf-8")
            # tests/fixtures format (test_parsers.py reads provider, chunks, text, conversation_id):
            # dropped into tests/fixtures/ it becomes a regression test for the parser fix
            fixture = {
                "provider": prov.name, "prompt": prompt[:2000],
                "options": {k: v for k, v in (opts.__dict__ if opts is not None else {}).items() if v},
                "recorded": stamp, "url": cap.url, "chunks": [cap.body_text],
                # the answer the page showed (drift case), else to be filled in from screenshot/page.txt.
                # The test compares exactly: page-read text can differ in formatting from parser output.
                "text": result.text if result is not None else "<fill in the answer text the page showed>",
            }
            cid = (result.conversation_id if result is not None else None) or getattr(tl.parser, "conversation_id", None)
            if cid:
                fixture["conversation_id"] = cid
            (out / "fixture.json").write_text(json.dumps(fixture, indent=2, ensure_ascii=False), encoding="utf-8")
    if tl.parser is not None:
        try:
            t, r = tl.parser.snapshot()
            report["parser"] = {"text_chars": len(t), "reasoning_chars": len(r), "done": tl.parser.done,
                                "settling": getattr(tl.parser, "settling", None), "error": tl.parser.error,
                                "conversation_id": tl.parser.conversation_id}
        except Exception:
            pass

    await _page_artifacts(prov, tl.page, out, report)

    entries: list[dict[str, Any]] = []
    tap = tl.tap
    if tap is not None:
        try:
            # entries carry method/url/status/mime/size/timing and body heads, never request headers
            entries = await tap.network_log(with_bodies=True)
            with open(out / "network.jsonl", "w", encoding="utf-8") as f:
                for e in entries:
                    f.write(json.dumps(redact_entry(e), ensure_ascii=False) + "\n")
            with open(out / "console.jsonl", "w", encoding="utf-8") as f:
                for e in tap.console_log():
                    f.write(json.dumps(e, ensure_ascii=False) + "\n")
        except Exception as err:  # noqa: BLE001
            report["network_error"] = str(err)[:300]
    report["candidate_streams"] = candidate_streams(entries, prov.stream_pattern)

    try:
        report["environment"] = environment(settings)
    except Exception as err:  # noqa: BLE001
        report["environment"] = {"error": str(err)}

    category, diagnosis, hints = classify(exc, prov, report)
    report["category"], report["diagnosis"], report["hints"] = category, diagnosis, hints
    (out / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    (out / "SUMMARY.md").write_text(_summary(report, tl, out), encoding="utf-8")
    out = _rename_free(out, f"{stamp}-{prov.name}-{category}")
    logger().warning("diagnostics saved: %s (%s: %s)", out, category, (str(exc) if exc else diagnosis)[:200])
    _prune()
    return out


def _rename_free(out: Path, base: str) -> Path:
    """Rename the bundle folder ``out`` to ``base``, or ``base-2``, ``base-3``, ... if a same-second
    bundle has that name already; returns the folder's path. If the rename itself fails (a file in
    it is held open, Windows), the folder keeps its old name."""
    for n in range(1, 100):
        final = out.with_name(base if n == 1 else f"{base}-{n}")
        if final == out:
            return out
        if final.exists():
            continue
        try:
            out.rename(final)
            return final
        except OSError:
            if not final.exists():  # not a name clash with another process: renaming won't work
                return out
    return out


def _summary(report: dict[str, Any], tl: Timeline, out: Path) -> str:
    """SUMMARY.md: the diagnosis and hints first, then context, timeline and the bundle's files."""
    err = report.get("error") or {}
    env = report.get("environment") or {}
    page = report.get("page") or {}
    lines = [
        f"# chatmux diagnostics: {report['target']} ({report['category']})",
        "",
        f"**Diagnosis:** {report['diagnosis']}",
        "",
    ]
    if err:
        lines += [f"**Error:** `{err['type']}`: {err['message'][:1500]}", ""]
    if report.get("drift"):
        lines += ["**Warnings:** " + "; ".join(report["drift"]), ""]
    lines += ["## What to check", *[f"- {h}" for h in report["hints"]], ""]
    lines += [
        "## Context",
        f"- operation: {report['op']}, account mode: {report.get('account_mode')}, adapter tested live: "
        f"{report['adapter'].get('tested')}",
        f"- options: {report['request'].get('options')}; prompt: {report['request']['prompt_chars']} chars"
        + (f"; uploads: {report['request']['uploads']}" if report["request"]["uploads"] else ""),
        f"- page: {page.get('url')} \"{page.get('title', '')}\"" if page else "- page: (none)",
        f"- adapter stream: `{report['adapter']['stream_pattern']}` ({report['adapter']['stream_method']}, "
        f"{report['adapter']['stream_kind']})",
    ]
    cap = report.get("capture")
    if cap:
        lines.append(f"- captured: {cap.get('url')} HTTP {cap.get('status')} {cap.get('mime')}, {cap.get('bytes')} chars")
    if report.get("parser"):
        lines.append(f"- parser: {report['parser']}")
    cands = report.get("candidate_streams") or []
    if cands:
        lines.append("- stream-like requests: " + "; ".join(
            f"{c['method']} {c['url'][:100]} ({c.get('mime')})" + (" [matches]" if c["matches_pattern"] else "")
            for c in cands[-5:]))
    b = env.get("browser") or {}
    lines += [
        f"- environment: chatmux {env.get('chatmux')}, Python {env.get('python')}, {env.get('platform')}, "
        f"browser {b.get('version')} ({b.get('found')}), mode {b.get('mode')}, locale {env.get('locale')}",
        "",
        "## Timeline",
        "```",
        tl.text() or "(no steps recorded)",
        "```",
        "",
        "## Files",
    ]
    for f in sorted(out.iterdir()):
        lines.append(f"- `{f.name}` ({f.stat().st_size:,} bytes)")
    # SUMMARY.md itself is written after this listing
    lines += ["- `SUMMARY.md`", "", "How to fix adapters: see docs/FIXING.md in the repository."]
    return "\n".join(lines) + "\n"


_BUNDLE_NAME = re.compile(r"^\d{8}-\d{6}-")  # bundle folders are named <stamp>-<provider>-<category>


def _is_bundle_dir(d: Path) -> bool:
    """A bundle folder: timestamp-named (even if cut short before report.json) or holding a report."""
    return bool(_BUNDLE_NAME.match(d.name)) or (d / "report.json").exists()


def _bundle_dirs() -> list[Path]:
    return [d for d in bundles_dir().iterdir() if d.is_dir() and _is_bundle_dir(d)]


def _prune(keep: int = KEEP_BUNDLES) -> None:
    """Delete all but the newest ``keep`` bundle folders (by name = time), and old doctor reports
    (prune_doctor_reports)."""
    dirs = sorted(_bundle_dirs(), key=lambda d: d.name)
    for d in (dirs[:-keep] if keep > 0 else dirs):
        shutil.rmtree(d, ignore_errors=True)
    prune_doctor_reports()


def prune_doctor_reports(keep: int = KEEP_DOCTOR_REPORTS) -> None:
    """Delete all but the newest ``keep`` doctor-<time>.json reports (by name = time). Called after
    each bundle and by doctor.run after writing a report; never raises."""
    try:
        reports = sorted(bundles_dir().glob("doctor-*.json"), key=lambda f: f.name)
        for f in reports[:-keep] if keep > 0 else reports:
            try:
                f.unlink()
            except OSError:
                pass
    except OSError:
        pass


# ------------------------------------------------------------------ listing / packaging

def list_bundles(limit: int = 30) -> list[dict[str, Any]]:
    """Newest bundles first. A bundle without a readable report.json (cut short) is still listed."""
    out = []
    for d in sorted(_bundle_dirs(), key=lambda d: d.name, reverse=True)[:limit]:
        try:
            rep = json.loads((d / "report.json").read_text(encoding="utf-8"))
        except Exception:
            rep = {}
        err = rep.get("error") or {}
        out.append({
            "id": d.name, "path": str(d), "target": rep.get("target"), "category": rep.get("category"),
            "created_at": rep.get("created_at"), "message": (err.get("message") or rep.get("diagnosis") or "")[:200],
        })
    return out


def make_zip(dest: Path | None = None, count: int = 10, ids: Sequence[str] | None = None) -> Path:
    """Zip recent bundles + the last doctor report + the log tail + the environment.

    ``ids`` picks bundles by folder name, else the newest ``count``. Also adds up to ``count``
    failed/interrupted background jobs (among the 50 most recent) with their worker logs, and the newest
    `chatmux verify` reports (verify/). Holds
    prompts, answers and screenshots, but no cookies or auth headers: nothing here reads them.
    """
    dest = dest or Path.cwd() / f"chatmux-report-{time.strftime('%Y%m%d-%H%M%S')}.zip"
    bundles = [Path(b["path"]) for b in list_bundles(limit=10_000)]
    if ids:
        bundles = [b for b in bundles if b.name in set(ids)]
    else:
        bundles = bundles[:count]
    with zipfile.ZipFile(dest, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("environment.json", json.dumps(environment(), indent=2, default=str))
        for b in bundles:
            for f in b.rglob("*"):
                if f.is_file():
                    z.write(f, f"bundles/{b.name}/{f.relative_to(b).as_posix()}")
        doctor = sorted(bundles_dir().glob("doctor-*.json"))
        if doctor:
            z.write(doctor[-1], f"doctor/{doctor[-1].name}")
        # the newest `chatmux verify` reports (verify.py writes .md + .json next to the bundles)
        for f in sorted(bundles_dir().glob("verify-*.*"), key=lambda f: f.stat().st_mtime, reverse=True)[:6]:
            if f.suffix in (".md", ".json"):
                z.write(f, f"verify/{f.name}")
        # recent failed / interrupted background jobs, with the worker's output
        try:
            jdir = config.jobs_dir()
            failed = []
            for jf in sorted(jdir.glob("*.json"), key=lambda f: f.stat().st_mtime, reverse=True)[:50]:
                try:
                    job = json.loads(jf.read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    continue
                if job.get("status") in ("error", "interrupted"):
                    failed.append(jf)
            for jf in failed[:count]:
                z.write(jf, f"jobs/{jf.name}")
                logf = jf.with_suffix(".log")
                if logf.exists():
                    z.writestr(f"jobs/{logf.name}", logf.read_text(encoding="utf-8", errors="replace")[-200_000:])
        except OSError:
            pass
        logf = config.home() / "logs" / "chatmux.log"  # the current file only, not rotated backups
        if logf.exists():
            z.writestr("chatmux.log", logf.read_text(encoding="utf-8", errors="replace")[-500_000:])
        z.writestr("README.txt", (
            "chatmux diagnostics report.\n"
            "bundles/<id>/SUMMARY.md explains each failure and what to fix; report.json has the details.\n"
            "doctor/ holds the latest `chatmux doctor` result; verify/ the latest `chatmux verify` reports;\n"
            "jobs/ failed background jobs with their\n"
            "worker output; chatmux.log the recent activity.\n"
            "Contains prompts, answers and page screenshots; no cookies or auth headers.\n"
        ))
    return dest
