"""`chatmux verify <target>`: a scripted live check of one provider adapter.

Use it to verify an adapter (`tested = False` ones especially) on a machine that can reach the site:

    chatmux verify claude                 # options, chat, follow-up, search, inline/uploaded text, image upload
    chatmux verify gemini --slow          # also image / research / video generation (minutes each)
    chatmux verify qwen --only chat,followup
    chatmux verify perplexity --record    # also save passing answers as regression fixtures in tests/fixtures/

Every ask runs with diagnostics=always, so each check leaves a diagnostics bundle (screenshot, DOM, network log,
raw stream). For each check the report gives: pass/fail, timing, where the answer came from (``network`` = the
adapter's parser decoded the site's stream; ``dom`` = it fell back to reading the page), whether the parser's
text matches what the page shows ("parity"), warnings, and for failures the bundle's category, diagnosis and fix
hints (the same ones `chatmux report` shows; docs/FIXING.md explains them).

Statuses: PASS; FAIL (error or wrong answer); DRIFT (answered, but from the page, or the network text does not
match the page: the parser or stream_pattern needs work); SKIP (not applicable or stopped early).

With ``--record``, each passing check marked recordable whose answer came from the network is turned into a
fixture (provider, prompt, options, chunks = the raw stream, text, conversation_id, source_urls). The fixture is
replayed through the provider's parser before it is written, so a saved fixture always passes
tests/test_parsers.py. Existing fixtures are not overwritten unless ``--force``.

The report is written to ~/.chatmux/diagnostics/verify-<provider>-<time>.md and .json (included by
`chatmux report --zip`). Each check sends a real prompt from a real account (about 8 prompts; --slow adds up to 3
long ones): run it once per provider, not in a loop. Sites that see heavy automated use block sessions.
"""

from __future__ import annotations

import asyncio
import difflib
import json
import random
import re
import shutil
import struct
import time
import zlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Sequence

from . import config, diagnostics
from .errors import BrowserError, NotLoggedIn, ProviderNotSetUp, UsageLimit
from .providers import get_provider

if TYPE_CHECKING:
    from .types import ChatResult

Notify = Callable[[str], None]
REPO_FIXTURES = Path(__file__).resolve().parents[2] / "tests" / "fixtures"
PAUSE_SECONDS = 3.0  # between asks: keep the traffic human-paced
PARITY_MIN = 0.6  # below this the parser's text and the page's text disagree (DRIFT)
RECORD_PARITY_MIN = 0.9  # a fixture is only recorded when the parser clearly matches the page
PING = "Reply with exactly the word: pong"  # tiny prompt whose expected answer is easy to verify
# warnings the engine/adapters add when a requested model/mode/thinking level/upload did not take effect
_NOT_APPLIED = re.compile(r"not found|could not|did not|unavailable|not applied|not switched on|needs a login or a paid plan", re.I)


@dataclass
class Check:
    """One step of the matrix.

    kind      "ask" (send ``prompt``), "followup" (send ``prompt`` in the conversation of check ``after``),
              or "options" (list the site's models/tools; sends nothing)
    expect    gets the ChatResult and the check's context; returns a failure reason, or None when it passed
    needs     a mode the provider must list in ``Provider.modes`` (else SKIP)
    files     generated inputs to attach: "text" (a file holding a code word) and/or "image" (a red square)
    record    eligible for --record (answers that make good parser regression fixtures)
    """

    name: str
    about: str
    kind: str = "ask"
    prompt: str = ""
    mode: str | None = None
    thinking: str | None = None
    files: tuple[str, ...] = ()
    attach_mode: str = "auto"
    after: str | None = None
    needs: str | None = None
    slow: bool = False
    record: bool = False
    parity: bool = True  # compare the parser's text with the page's (off for media answers)
    expect: Callable[["ChatResult", dict[str, Any]], str | None] | None = None


def _contains(word_key: str) -> Callable[["ChatResult", dict[str, Any]], str | None]:
    def check(r: "ChatResult", ctx: dict[str, Any]) -> str | None:
        word = ctx[word_key]
        return None if word.lower() in r.text.lower() else f"answer does not contain {word!r}: {r.text[:160]!r}"
    return check


def _has_sources(r: "ChatResult", ctx: dict[str, Any]) -> str | None:
    if r.sources:
        return None
    return "no sources returned (search mode not applied, or the parser does not read the site's citations)"


def _has_media(kind: str) -> Callable[["ChatResult", dict[str, Any]], str | None]:
    def check(r: "ChatResult", ctx: dict[str, Any]) -> str | None:
        found = [m for m in r.media if m.kind == kind]
        if not found:
            return f"no {kind} in the result (mode not applied, generation refused, or media not collected)"
        if not any(m.path and Path(m.path).exists() for m in found):
            return f"{kind} found ({found[0].url[:100]}) but not downloaded"
        return None
    return check


def _long_answer(r: "ChatResult", ctx: dict[str, Any]) -> str | None:
    if len(r.text) < 800:
        return f"answer is only {len(r.text)} chars; a research report is expected (mode not applied?)"
    return None


CHECKS: list[Check] = [
    Check("options", "the model/tool menus are found (sends nothing)", kind="options"),
    Check("chat", "a basic answer is sent, streamed and decoded",
          prompt=PING, expect=_contains("pong"), record=True),
    Check("followup", "the conversation continues in place (conversation id, owner routing, reopen)",
          kind="followup", after="chat",
          prompt="Repeat the exact single word you replied with in your previous message. Reply with that word only.",
          expect=_contains("pong")),
    Check("search", "search mode is applied and sources are parsed", mode="search", needs="search",
          prompt="Search the web and answer in one sentence: what is the latest stable version of Python? "
                 "Cite your source.",
          expect=_has_sources, record=True),
    Check("thinking", "the thinking/reasoning picker is applied and reasoning is parsed", thinking="high",
          prompt="What is 17 * 23? Reply with the number only.", expect=_contains("product"), record=True),
    Check("inline_text", "attached text goes inline in the prompt", files=("text",), attach_mode="inline",
          prompt="What is the code word written in the attached file? Reply with the code word only.",
          expect=_contains("inline_word")),
    Check("upload_text", "a text file is uploaded through the site's file input", files=("text",),
          attach_mode="upload",
          prompt="What is the code word written in the attached file? Reply with the code word only.",
          expect=_contains("upload_word")),
    Check("upload_image", "an image is uploaded and seen by the model", files=("image",),
          prompt="What single color fills the attached image? Reply with one word.", expect=_contains("color")),
    Check("image", "image generation mode: the image is found and downloaded", mode="image", needs="image",
          slow=True, parity=False, prompt="Generate an image: a simple red circle on a plain white background.",
          expect=_has_media("image")),
    Check("research", "deep research mode completes (5-30 minutes)", mode="research", needs="research",
          slow=True, prompt="Research briefly and write a short report with sources: the history of the "
                            "Python programming language's release cycle.", expect=_long_answer),
    Check("video", "video generation mode: the video is found and downloaded", mode="video", needs="video",
          slow=True, parity=False, prompt="Generate a 5 second video of a red ball bouncing on a white floor.",
          expect=_has_media("video")),
]


# ------------------------------------------------------------------ generated inputs

def _png(path: Path, size: int = 256, rgb: tuple[int, int, int] = (220, 20, 20)) -> Path:
    """A solid-color PNG written with the standard library only."""
    raw = b"".join(b"\x00" + bytes(rgb) * size for _ in range(size))

    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    ihdr = struct.pack(">IIBBBBB", size, size, 8, 2, 0, 0, 0)
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))
    return path


def _inputs(check: Check, workdir: Path, ctx: dict[str, Any]) -> list[str]:
    out = []
    for kind in check.files:
        if kind == "text":
            key = "inline_word" if check.attach_mode == "inline" else "upload_word"
            path = workdir / f"{check.name}-note.txt"
            path.write_text(f"Notes for the test.\nThe code word is: {ctx[key]}\nEnd of notes.\n", encoding="utf-8")
            out.append(str(path))
        elif kind == "image":
            out.append(str(_png(workdir / "red-square.png")))
    return out


# ------------------------------------------------------------------ evaluation helpers

def _norm(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def parity(network_text: str, page_text: str | None) -> float | None:
    """How closely the parser's text matches the page's last answer (0..1), on the first 400 normalised chars.
    None when the page text is unknown (the adapter's assistant selectors found nothing)."""
    if not page_text or page_text.startswith("error:"):
        return None
    page_text = re.sub(r"\.\.\. \(\d+ chars\)$", "", page_text)
    a, b = _norm(network_text)[:400], _norm(page_text)[:400]
    if not a or not b:
        return None
    n = min(len(a), len(b))
    return round(difflib.SequenceMatcher(None, a[:n], b[:n]).ratio(), 3)


def _bundle_report(path: str | None) -> dict[str, Any]:
    if not path:
        return {}
    try:
        return json.loads((Path(path) / "report.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _find_bundle(provider: str, since: float) -> str | None:
    """Fallback when the result does not carry its bundle path: the newest bundle of this provider since ``since``."""
    for b in diagnostics.list_bundles(limit=20):
        if (b.get("target") or "").split(":")[0] == provider and (b.get("created_at") or 0) >= since - 1:
            return b["path"]
    return None


def record_fixture(prov_name: str, check: Check, result: "ChatResult", bundle: str, out_dir: Path,
                   force: bool = False) -> tuple[Path | None, str]:
    """Turn a passing check's raw stream into a tests/fixtures file. Returns (path or None, note)."""
    stream = Path(bundle) / "stream.txt"
    if not stream.exists():
        return None, "no raw stream in the bundle (answer not captured from the network)"
    chunks = [stream.read_text(encoding="utf-8")]
    parser = get_provider(prov_name).make_parser()
    for c in chunks:
        parser.feed(c)
    parser.finish()
    text, _ = parser.snapshot()
    if parser.error:
        return None, f"not recorded: the parser reports an error on replay ({parser.error})"
    if text != result.text:
        return None, ("not recorded: replaying the stream gives different text than the live answer "
                      "(multi-phase answer or the parser depends on chunking)")
    fixture: dict[str, Any] = {
        "provider": prov_name,
        "prompt": check.prompt,
        "options": {k: v for k, v in (("mode", check.mode), ("thinking", check.thinking)) if v},
        "recorded": time.strftime("%Y-%m-%d"),
        "chunks": chunks,
        "text": text,
    }
    if result.conversation_id:
        fixture["conversation_id"] = result.conversation_id
    urls = [s.get("url") for s in result.sources if s.get("url")]
    if urls:
        fixture["source_urls"] = urls[:5]
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{prov_name}_{check.name}.json"
    if path.exists() and not force:
        return None, f"not recorded: {path.name} exists (use --force to replace it)"
    path.write_text(json.dumps(fixture, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return path, "recorded"


# ------------------------------------------------------------------ the run

def _overrides_options(prov: Any) -> bool:
    """True when the adapter applies options its own way (toggles, URL parameters), e.g. DeepSeek's DeepThink."""
    from .providers.base import Provider

    return type(prov).apply_options is not Provider.apply_options


def _can_think(prov: Any) -> bool:
    """Whether a thinking check can mean anything: built-in hints, a toggle, a user override (options.json
    ``thinking:<level>``), or the adapter's own apply_options. A model menu alone is not enough: on sites
    like duck.ai it lists plain models, and ranking them by name would just switch models."""
    if (getattr(prov, "thinking_items", None) or getattr(prov, "thinking_toggle", None)
            or _overrides_options(prov)):
        return True
    try:
        from . import catalog
        return any(k.startswith("thinking:") for k in catalog.overrides(getattr(prov, "name", "")))
    except Exception:
        return False


def select_checks(prov: Any, only: Sequence[str] | None, slow: bool,
                  checks: Sequence[Check] = CHECKS) -> list[tuple[Check, str | None]]:
    """(check, skip reason or None) in matrix order. Slow checks run only with ``slow`` or when named in ``only``."""
    names = {c.name for c in checks}
    unknown = [n for n in (only or []) if n not in names]
    if unknown:
        raise ValueError(f"unknown check(s): {', '.join(unknown)}; choose from {', '.join(sorted(names))}")
    out = []
    for c in checks:
        if only and c.name not in only:
            continue
        if not only and c.slow and not slow:
            continue
        if c.needs and c.needs not in getattr(prov, "modes", ()):
            out.append((c, f"the adapter does not list mode {c.needs!r}"))
            continue
        if c.thinking and not _can_think(prov):
            out.append((c, "the adapter has no thinking levels (thinking_items, a thinking toggle or an "
                           "options.json thinking override) and no apply_options override"))
            continue
        out.append((c, None))
    return out


def _not_applied(check: Check, warnings: Sequence[str]) -> list[str]:
    """Warnings that the option or attachment this check requested did not take effect.

    Scoped to warnings about that option/attachment so an unrelated warning (e.g. about a handoff or
    diagnostics) does not fail a passing check.
    """
    if not (check.mode or check.thinking or check.files):
        return []
    needles = []
    if check.mode:
        needles.append(re.compile(rf"(?<!\w){re.escape(check.mode)}(?!\w)|(?<!\w)mode(?!\w)", re.I))
    if check.thinking:
        needles.append(re.compile(r"think|reason", re.I))
    if check.files:
        needles.append(re.compile(r"attach|upload|file", re.I))
    return [w for w in warnings if _NOT_APPLIED.search(w) and any(p.search(w) for p in needles)]


async def run(
    llm: Any,
    target: str,
    *,
    only: Sequence[str] | None = None,
    slow: bool = False,
    record: bool = False,
    force: bool = False,
    fixtures_dir: Path | None = None,
    checks: Sequence[Check] = CHECKS,
    notify: Notify | None = None,
    pause: float | None = None,
) -> dict[str, Any]:
    """Run the matrix against ``target`` with ``llm`` (a ChatMux). Returns the report dict (also written to disk).
    ``pause`` = seconds between asks (default PAUSE_SECONDS)."""
    say = notify or (lambda _m: None)
    pause = PAUSE_SECONDS if pause is None else pause
    prov_name = target.split(":")[0].lower()
    prov = get_provider(prov_name)
    had_diag = "diagnostics" in llm.settings
    prev_diag = llm.settings.get("diagnostics")
    llm.settings["diagnostics"] = "always"  # every ask leaves a bundle: parity, fixtures and failure details
    workdir: Path | None = None
    try:
        out_dir = fixtures_dir or (REPO_FIXTURES if REPO_FIXTURES.parent.exists()
                                   else diagnostics.bundles_dir() / "fixtures")
        stamp = time.strftime("%Y%m%d-%H%M%S")
        workdir = config.tmp_dir() / f"verify-{stamp}"
        workdir.mkdir(parents=True, exist_ok=True)
        ctx: dict[str, Any] = {
            "inline_word": f"kiwi{random.randint(1000, 9999)}",
            "upload_word": f"mango{random.randint(1000, 9999)}",
            "product": "391",
            "color": "red",
            "pong": "pong",
            "results": {},
        }
        rows: list[dict[str, Any]] = []
        options: dict[str, Any] | None = None
        stop_reason: str | None = None
        first_ask = True

        for check, skip in select_checks(prov, only, slow, checks):
            row: dict[str, Any] = {"check": check.name, "about": check.about}
            rows.append(row)
            if stop_reason or skip:
                row.update(status="SKIP", reason=stop_reason or skip)
                continue
            if check.kind == "followup" and not getattr(ctx["results"].get(check.after), "conversation_id", None):
                row.update(status="SKIP", reason=f"needs a passing {check.after!r} check with a conversation id")
                continue
            say(f"{check.name}: {check.about}")
            t0 = time.time()
            try:
                if check.kind == "options":
                    options = await llm.list_options(target)
                    listed = {k: v for k, v in options.items() if isinstance(v, list) and v and k != "modes"}
                    row.update(status="PASS" if listed else "FAIL", seconds=round(time.time() - t0, 1),
                               reason=None if listed else "no model or tool menu entries found (menu openers "
                                                          "not found, or the menus need a login)",
                               listed=listed)
                    continue
                if not first_ask and pause:
                    await asyncio.sleep(pause)
                first_ask = False
                kwargs: dict[str, Any] = {}
                if check.mode:
                    kwargs["mode"] = check.mode
                if check.thinking:
                    kwargs["thinking"] = check.thinking
                if check.files:
                    kwargs["files"] = _inputs(check, workdir, ctx)
                    kwargs["attach_mode"] = check.attach_mode
                if check.kind == "followup":
                    kwargs["conversation_id"] = ctx["results"][check.after].conversation_id
                r = await llm.ask(target, check.prompt, **kwargs)
                ctx["results"][check.name] = r
                bundle = r.meta.get("diagnostics") or _find_bundle(prov_name, t0)
                rep = _bundle_report(bundle)
                page_text = ((rep.get("page") or {}).get("last_assistant_text"))
                par = parity(r.text, page_text) if check.parity else None
                reason = check.expect(r, ctx) if check.expect else None
                status = "FAIL" if reason else "PASS"
                not_applied = _not_applied(check, r.warnings)
                if status == "PASS" and not_applied:
                    status, reason = "FAIL", f"requested option or attachment not applied: {not_applied[0]}"
                if status == "PASS" and r.source == "dom":
                    status, reason = "DRIFT", "answered from the page, not the network stream (stream_pattern/parser)"
                elif status == "PASS" and par is not None and par < PARITY_MIN:
                    status, reason = "DRIFT", f"the parser's text differs from the page's (parity {par})"
                row.update(
                    status=status, reason=reason, seconds=round(time.time() - t0, 1), target=r.target,
                    source=r.source, chars=len(r.text), answer_head=r.text[:200], reasoning_chars=len(r.reasoning),
                    sources=len(r.sources), media=[m.path or m.url for m in r.media], model=r.model,
                    conversation_id=r.conversation_id, warnings=r.warnings, parity=par, diagnostics=bundle,
                )
                if status != "PASS" and rep:
                    row.update(category=rep.get("category"), diagnosis=rep.get("diagnosis"), hints=rep.get("hints"))
                if record and check.record and status == "PASS" and r.source == "network" and bundle \
                        and (par is None or par >= RECORD_PARITY_MIN):
                    path, note = record_fixture(prov_name, check, r, bundle, out_dir, force)
                    row["fixture"] = str(path) if path else None
                    row["fixture_note"] = note
            except Exception as exc:  # noqa: BLE001 - every failure becomes a report row
                path = getattr(exc, "diagnostics", None)
                rep = _bundle_report(path)
                row.update(status="FAIL", seconds=round(time.time() - t0, 1), reason=f"{type(exc).__name__}: {exc}",
                           diagnostics=path, category=rep.get("category"), diagnosis=rep.get("diagnosis"),
                           hints=rep.get("hints"))
                if isinstance(exc, (ProviderNotSetUp, NotLoggedIn)):
                    stop_reason = f"stopped: {target} is not usable ({type(exc).__name__}); log in and re-run"
                elif isinstance(exc, UsageLimit):
                    stop_reason = "stopped: the account is out of messages"
                elif isinstance(exc, BrowserError) and re.search(r"blocked|unreachable|browser check", str(exc), re.I):
                    stop_reason = "stopped: the site is not reachable from here"
            say(f"{check.name}: {row['status']}" + (f" ({row.get('reason')})" if row.get("reason") else ""))

        report = {
            "target": target,
            "provider": prov_name,
            "adapter_file": diagnostics.provider_file(prov),
            "adapter_tested_flag": getattr(prov, "tested", None),
            "created_at": time.time(),
            "options": options,
            "checks": rows,
            "summary": {s: sum(1 for r in rows if r["status"] == s) for s in ("PASS", "FAIL", "DRIFT", "SKIP")},
        }
        base = diagnostics.bundles_dir() / f"verify-{prov_name}-{stamp}"
        base.with_suffix(".json").write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
        base.with_suffix(".md").write_text(format_markdown(report), encoding="utf-8")
        report["path"] = str(base.with_suffix(".md"))
        diagnostics.logger().info("verify %s: %s -> %s", target, report["summary"], report["path"])
        return report
    finally:
        if had_diag:
            llm.settings["diagnostics"] = prev_diag
        else:
            llm.settings.pop("diagnostics", None)
        if workdir is not None:
            shutil.rmtree(workdir, ignore_errors=True)


# ------------------------------------------------------------------ locate: which request carries the answer?

_ID_SEGMENT = re.compile(r"[0-9a-fA-F-]{16,}|\d{4,}|[A-Za-z0-9_-]{24,}")


def suggest_pattern(url: str) -> str:
    """A ``stream_pattern`` regex for a request URL: the path, with id-like segments (uuids, long hex/numbers,
    long tokens) generalised to ``[^/]+`` and the query string ignored."""
    from urllib.parse import urlparse

    parts = urlparse(url)
    segs = ["[^/]+" if _ID_SEGMENT.fullmatch(seg) else re.escape(seg).replace("\\-", "-")
            for seg in parts.path.split("/")]
    return "/".join(segs) + r"(?:\?|$)"


def _bundle_path(ref: str) -> Path:
    p = Path(ref)
    return p if p.is_dir() else diagnostics.bundles_dir() / ref


def locate(bundle_ref: str, answer: str, save: bool = True) -> dict[str, Any]:
    """Find the request(s) in a bundle's network.jsonl whose response (or WebSocket frames) contain the answer.

    ``answer`` is a few distinctive words of the answer as the page showed it (page.txt / screenshot.png).
    Each request is scored by the fraction of those words (4+ letters) found in its response body / frames.
    Returns the ranked matches with a suggested ``stream_pattern`` / ``stream_method`` / ``stream_kind``, and
    (with ``save``) writes the best match's raw body to ``located-stream.txt`` and a fixture skeleton to
    ``located-fixture.json`` in the bundle, ready for tests/fixtures/ once ``text`` is filled in."""
    bundle = _bundle_path(bundle_ref)
    log = bundle / "network.jsonl"
    if not log.exists():
        raise ValueError(f"{bundle} has no network.jsonl (was the tab's network captured?)")
    words = [w for w in re.findall(r"[a-z0-9]{4,}", answer.lower())] or [answer.lower().strip()]
    entries = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines() if line.strip()]
    rep = _bundle_report(str(bundle))
    current = ((rep.get("adapter") or {}).get("stream_pattern")) or ""
    matches = []
    for e in entries:
        frames = [f.get("data", "") for f in e.get("frames") or [] if f.get("dir") == "recv"]
        body = e.get("response_body") or "\n".join(frames)
        if not body:
            continue
        low = body.lower()
        found = sum(1 for w in words if w in low)
        if not found:
            continue
        is_ws = e.get("type") == "WebSocket"
        matches.append({
            "score": round(found / len(words), 2), "url": e.get("url"), "method": e.get("method"),
            "type": e.get("type"), "mime": e.get("mime"), "status": e.get("status"),
            "body_chars": len(body), "truncated": bool(e.get("response_chars", 0) > len(body)) or len(frames) >= 40,
            "stream_pattern": suggest_pattern(e.get("url") or ""),
            "stream_method": None if is_ws else e.get("method"),
            "stream_kind": "ws" if is_ws else "single",
            "matches_current_pattern": bool(current and re.search(current, e.get("url") or "")),
            "_body": body,
        })
    matches.sort(key=lambda m: (-m["score"], -m["body_chars"]))
    # several requests with the same pattern each holding part of the answer: a long-poll channel ("multi")
    if matches:
        same = [m for m in matches if m["stream_pattern"] == matches[0]["stream_pattern"] and m["score"] > 0]
        if len(same) > 1 and matches[0]["stream_kind"] != "ws":
            for m in same:
                m["stream_kind"] = "multi"
    out: dict[str, Any] = {"bundle": str(bundle), "provider": (rep.get("target") or "").split(":")[0],
                           "current_pattern": current, "words": words, "matches": matches}
    if save and matches:
        best = matches[0]
        (bundle / "located-stream.txt").write_text(best["_body"], encoding="utf-8")
        skeleton = {
            "provider": out["provider"],
            "prompt": ((rep.get("request") or {}).get("prompt_head")) or "",
            "options": {},
            "chunks": [best["_body"]],
            "text": "<fill in: the complete answer exactly as page.txt shows it>",
        }
        (bundle / "located-fixture.json").write_text(json.dumps(skeleton, indent=2, ensure_ascii=False) + "\n",
                                                     encoding="utf-8")
        out["saved"] = [str(bundle / "located-stream.txt"), str(bundle / "located-fixture.json")]
    for m in matches:
        m.pop("_body", None)
    return out


def format_locate(res: dict[str, Any]) -> str:
    if not res["matches"]:
        return (f"No request in {res['bundle']}/network.jsonl contains {res['words']}. The answer may have come "
                "through a request whose body Chrome no longer held (bodies are kept for the newest ~25 "
                "requests), a WebSocket opened before the tab was attached, or a non-text (binary) body. "
                "Record the traffic with `chatmux capture <provider>` instead.")
    lines = [f"current stream_pattern: {res['current_pattern'] or '(none)'}", ""]
    for m in res["matches"][:6]:
        lines.append(f"{m['score']:4.2f}  {m['method']} {m['url'][:110]}  [{m['type']}, {m['mime']}, "
                     f"{m['body_chars']} chars{', truncated' if m['truncated'] else ''}]"
                     + ("  (matches the current pattern)" if m["matches_current_pattern"] else ""))
    best = res["matches"][0]
    lines += ["", "Suggested adapter settings (best match):",
              f"    stream_pattern = r\"{best['stream_pattern']}\"",
              f"    stream_method = {best['stream_method']!r}",
              f"    stream_kind = {best['stream_kind']!r}"]
    if best["matches_current_pattern"]:
        lines.append("The current pattern already matches this request: the parser is what needs work "
                     "(see located-stream.txt).")
    if res.get("saved"):
        lines += ["", "Saved: " + ", ".join(res["saved"]),
                  "Next: fill in `text` in located-fixture.json, copy it to tests/fixtures/<provider>_<what>.json, "
                  "and make `pytest tests/test_parsers.py -k <provider>` pass (docs/HANDOFF.md, parser recipe)."]
    return "\n".join(lines)


# ------------------------------------------------------------------ output

def format_table(report: dict[str, Any]) -> str:
    lines = []
    for r in report["checks"]:
        extra = r.get("reason") or (f"{r.get('seconds')}s, {r.get('source')}, parity {r.get('parity')}"
                                    if r["status"] == "PASS" and r.get("source") else "")
        lines.append(f"[{r['status']:5}] {r['check']:13} {extra}"[:200])
        if r.get("fixture"):
            lines.append(f"        fixture: {r['fixture']}")
        if r.get("diagnostics") and r["status"] in ("FAIL", "DRIFT"):
            lines.append(f"        bundle: {r['diagnostics']}  ({r.get('category') or '?'})")
    s = report["summary"]
    lines.append(f"\n{s['PASS']} passed, {s['FAIL']} failed, {s['DRIFT']} drift, {s['SKIP']} skipped. "
                 f"Report: {report['path']}")
    return "\n".join(lines)


def format_markdown(report: dict[str, Any]) -> str:
    s = report["summary"]
    lines = [
        f"# chatmux verify: {report['target']}",
        "",
        f"Adapter: `{report['adapter_file']}` (tested flag: {report['adapter_tested_flag']}). "
        f"Result: {s['PASS']} PASS, {s['FAIL']} FAIL, {s['DRIFT']} DRIFT, {s['SKIP']} SKIP.",
        "",
        "| check | status | seconds | source | parity | reason |",
        "|---|---|---|---|---|---|",
    ]
    for r in report["checks"]:
        reason = (r.get("reason") or "").replace("|", "\\|").replace("\n", " ")[:160]
        lines.append(f"| {r['check']} | {r['status']} | {r.get('seconds', '')} | {r.get('source', '')} | "
                     f"{r.get('parity', '')} | {reason} |")
    if report.get("options"):
        lines += ["", "## Options the site listed", "```json", json.dumps(report["options"], indent=2)[:3000], "```"]
    lines += ["", "## Details"]
    for r in report["checks"]:
        if r["status"] == "SKIP":
            continue
        lines += ["", f"### {r['check']}: {r['status']}", f"_{r['about']}_", ""]
        for key in ("reason", "target", "model", "conversation_id", "chars", "reasoning_chars", "sources", "media",
                    "parity", "answer_head", "warnings", "diagnostics", "category", "diagnosis", "fixture",
                    "fixture_note"):
            if r.get(key) not in (None, "", [], {}):
                lines.append(f"- **{key}**: {r[key]}")
        for h in r.get("hints") or []:
            lines.append(f"- hint: {h}")
    lines += ["", "## Next steps", ""]
    bad = [r for r in report["checks"] if r["status"] in ("FAIL", "DRIFT")]
    if not bad and s["PASS"]:
        lines.append(f"- Everything that ran passed. Set `tested = True` in `{report['adapter_file']}`, update the "
                     "provider's row in the README table, and commit any recorded fixtures.")
    for r in bad:
        where = f"bundle `{r['diagnostics']}`" if r.get("diagnostics") else "no bundle"
        lines.append(f"- **{r['check']}** ({r.get('category') or r['status'].lower()}): {r.get('reason')}. "
                     f"Open SUMMARY.md in the {where}; docs/FIXING.md has the steps for this category. Fix, "
                     f"run `pytest`, then `chatmux verify {report['target']} --only {r['check']}`.")
    skipped = [r for r in report["checks"] if r["status"] == "SKIP"]
    if skipped:
        lines.append("- Skipped: " + "; ".join(f"{r['check']} ({r.get('reason')})" for r in skipped))
    return "\n".join(lines) + "\n"


__all__ = ["CHECKS", "Check", "PING", "run", "format_table", "format_markdown", "parity", "record_fixture",
           "select_checks", "locate", "format_locate", "suggest_pattern"]
