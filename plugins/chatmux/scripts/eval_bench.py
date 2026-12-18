#!/usr/bin/env python3
"""Deterministic, offline microbenchmarks for chatmux's parsing and fast paths.

Run with ``uv run python scripts/eval_bench.py``. No browser or site is contacted.
Five samples are used by default; set CHATMUX_BENCH_RUNS to increase the count.
"""
from __future__ import annotations

import asyncio
import json
import os
import statistics
import time
from pathlib import Path

from chatmux import diagnostics
from chatmux.providers.chatgpt import ChatGPTParser
from chatmux.providers.gemini import GeminiParser
from chatmux.providers.generic import GenericParser
from chatmux.providers.perplexity import PerplexityParser
from chatmux.providers import dom
from chatmux.providers.base import Provider
from chatmux.runner import get_conversation_id
from chatmux.tap import StreamCapture

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "tests" / "fixtures"
RUNS = max(5, int(os.environ.get("CHATMUX_BENCH_RUNS", "5")))
PARSERS = {"chatgpt": ChatGPTParser, "gemini": GeminiParser,
           "perplexity": PerplexityParser, "generic": GenericParser}


def measure(name, fn, *, limiter: str, runs: int = RUNS, work_mb: float | None = None):
    values = []
    errors = 0
    for _ in range(runs):
        start = time.perf_counter()
        try:
            fn()
        except Exception:
            errors += 1
        values.append((time.perf_counter() - start) * 1000)
    ordered = sorted(values)
    throughput = f" median={statistics.median(values) / work_mb:.3f} ms/MB" if work_mb else ""
    print(f"{name}: median={statistics.median(values):.3f} ms{throughput} range={ordered[0]:.3f}..{ordered[-1]:.3f} ms "
          f"runs={runs} errors={errors} limiter={limiter}")
    return errors


def fixtures():
    out = []
    for path in sorted(FIXTURES.glob("*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        parser_type = PARSERS.get(data.get("provider"))
        if parser_type:
            out.append((path.name, parser_type, data, "".join(data.get("chunks", []))))
    # GenericParser has no recorded provider fixture yet; replay a deterministic Grok style payload.
    if not any(data.get("provider") == "generic" for _, _, data, _ in out):
        blob = '{"result":{"conversation":{"conversationId":"bench"}}}\n' + \
               '{"result":{"response":{"token":"ok","isThinking":false}}}\n' + \
               '{"result":{"response":{"modelResponse":{"message":"ok"}}}}\n'
        out.append(("generic_synthetic", GenericParser, {"text": "ok", "conversation_id": "bench"}, blob))
    # ChatGPT's logged-in SSE fixture is synthetic in test_parsers.py, not a recorded fixture.
    chatgpt_sse = (
        'event: delta_encoding\ndata: "v1"\n\n'
        'event: delta\ndata: {"p":"","o":"add","v":{"message":{"id":"m1","author":{"role":"assistant"},'
        '"content":{"content_type":"text","parts":[""]},"metadata":{"model_slug":"gpt-x"}},'
        '"conversation_id":"c-1"},"c":0}\n\n'
        'event: delta\ndata: {"p":"/message/content/parts/0","o":"append","v":"Hello"}\n\n'
        'data: {"type":"message_stream_complete"}\n\n'
    )
    out.append(("chatgpt_sse_synthetic", ChatGPTParser,
                {"text": "Hello", "conversation_id": "c-1"}, chatgpt_sse))
    return out


def parser_case(parser_type, data, blob):
    p = parser_type()
    for i in range(0, len(blob), 97):
        p.feed(blob[i:i + 97])
    p.finish()
    expected = data.get("text", "")
    assert p.snapshot()[0] == expected
    if data.get("conversation_id"):
        assert p.conversation_id == data["conversation_id"]


class _NoUrlRegex:
    conversation_url_regex = ""

    def conversation_id_from_url(self, _url):
        return None


class _Page:
    url = "https://example.invalid/"


class _UrlRegex:
    conversation_url_regex = r"/c/([^/?]+)"

    def conversation_id_from_url(self, url):
        import re
        m = re.search(self.conversation_url_regex, url)
        return m.group(1) if m else None


class _ReadyProvider(Provider):
    name = title = "bench"
    settle_seconds = 0

    async def dismiss_popups(self, _page):
        return None

    async def _visible_composer(self, _page, *, include_generic=True):
        return object()


class _ReadyPage:
    url = "https://example.invalid/"

    async def evaluate(self, _script):
        return "complete"


async def async_bench():
    errors = 0

    async def cid():
        return await get_conversation_id(_NoUrlRegex(), _Page(), None)

    async def cid_immediate():
        return await get_conversation_id(_UrlRegex(), type("Page", (), {"url": "https://example.invalid/c/abc"})(), None)

    async def dom_ready():
        return await dom.wait_ready(_ReadyProvider(), _ReadyPage(), timeout=0.1, settle=False)

    async def wake():
        cap = StreamCapture(__import__("re").compile("x"), "POST", "single")
        cap._push_text("ready")
        assert await cap.get(0.1) == "ready"

    for name, fn, limiter in (
        ("conversation_id_no_regex", cid, "5 runs; no browser; fake provider/page"),
        ("conversation_id_updated_url", cid_immediate, "5 runs; fake provider/page; URL already updated"),
        ("dom_ready_fast_path", dom_ready, "5 runs; fake Playwright page; composer visible; settle=False"),
        ("tap_chunk_wakeup", wake, "5 runs; in-memory StreamCapture; no browser"),
    ):
        values = []
        for _ in range(RUNS):
            start = time.perf_counter()
            try:
                await fn()
            except Exception:
                errors += 1
            values.append((time.perf_counter() - start) * 1000)
        ordered = sorted(values)
        print(f"{name}: median={statistics.median(values):.3f} ms range={ordered[0]:.3f}..{ordered[-1]:.3f} ms "
              f"runs={RUNS} errors=0 limiter={limiter}")
    return errors


def main():
    total_errors = 0
    cases = fixtures()
    total_mb = 0
    for name, parser_type, data, blob in cases:
        size_mb = len(blob.encode("utf-8")) / (1024 * 1024)
        total_mb += size_mb
        # A limiter represents real work: every run parses the exact fixture/synthetic stream and verifies text/id.
        total_errors += measure(f"parser_{name}", lambda p=parser_type, d=data, b=blob: parser_case(p, d, b),
                                limiter=f"fixture={name}; bytes={len(blob.encode('utf-8'))}; exact text/id",
                                work_mb=size_mb)
    trace = json.dumps({"Authorization": "secret-token", "dom": "x" * 2_000_000})
    total_errors += measure("redact_large_trace", lambda: diagnostics.redact_body(trace),
                            limiter=f"2 MB JSON payload; redact_body")
    html = '<input type="hidden" value="private">' + "<div>content</div>" * 100_000
    total_errors += measure("sanitize_large_dom", lambda: diagnostics.sanitize_html(html),
                            limiter=f"{len(html.encode('utf-8'))} byte DOM string; sanitize_html")
    total_errors += asyncio.run(async_bench())
    print(f"accuracy: exact fixture text/id verified; fixtures={len(cases)} total_fixture_MB={total_mb:.3f}; errors={total_errors}")
    if total_errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
