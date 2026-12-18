"""Diagnostics: classification, bundles, packaging, the tap's request log, CLI error paths.

All offline: bundles are written without a browser (no page), the tap is fed simulated CDP events.
"""

from __future__ import annotations

import asyncio
import json
import zipfile
from pathlib import Path

import pytest

from chatmux import cli, diagnostics, jobs
from chatmux.errors import (
    AttachmentError,
    BrowserError,
    NotLoggedIn,
    ProviderNotSetUp,
    ResponseError,
    SendFailed,
    UsageLimit,
)
from chatmux.providers import get_provider
from chatmux.tap import NetworkTap
from chatmux.types import AskOptions, ChatResult


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("CHATMUX_HOME", str(tmp_path / "home"))
    return tmp_path / "home"


@pytest.fixture
def prov():
    return get_provider("perplexity")


def _result(**kw) -> ChatResult:
    base = dict(provider="perplexity", account="anon", text="hello", conversation_id="c-1")
    base.update(kw)
    return ChatResult(**base)


# -- policy ----------------------------------------------------------------------------------


def test_timeline_records_steps_in_order():
    tl = diagnostics.Timeline("ask")
    tl.add("start", target="x:y")
    tl.add("navigate", url="https://example.com/" + "a" * 400, skipped=None)
    assert [s["step"] for s in tl.steps] == ["start", "navigate"]
    assert "skipped" not in tl.steps[1]
    assert len(tl.steps[1]["url"]) < 400  # long values are shortened
    assert "navigate" in tl.text() and "target=x:y" in tl.text()


def test_wanted_policy():
    on, off, always = {"diagnostics": "on"}, {"diagnostics": "off"}, {"diagnostics": "always"}
    assert diagnostics.wanted(on, ResponseError("boom"))
    assert not diagnostics.wanted(off, ResponseError("boom"))
    assert not diagnostics.wanted(on, ProviderNotSetUp("claude", False))  # user's to act on, not a bug
    assert not diagnostics.wanted(on, jobs.JobNotRecoverable("no conversation to recover"))
    assert not diagnostics.wanted(on, asyncio.CancelledError())
    assert not diagnostics.wanted(on, None)
    assert diagnostics.wanted(on, None, drift=True)
    assert diagnostics.wanted(always, None)
    assert diagnostics.mode({"diagnostics": "bogus"}) == "on"


def test_drift_warnings():
    assert diagnostics.drift_warnings(_result()) == []
    assert diagnostics.drift_warnings(_result(source="dom"))  # read from the page = adapter drift
    w = diagnostics.drift_warnings(_result(warnings=["Model 'opus' not found in the picker; used the default."]))
    assert len(w) == 1


# -- classification ----------------------------------------------------------------------------


@pytest.mark.parametrize("exc, category", [
    (None, "adapter_drift"),
    (UsageLimit("claude:work", "out of messages"), "usage_limit"),
    (NotLoggedIn("claude"), "login"),
    (AttachmentError("upload refused"), "attachment"),
    (BrowserError("Could not find the Perplexity message box at https://x. You may need to log in"),
     "composer_not_found"),
    (BrowserError("Perplexity shows a browser check (Cloudflare)."), "bot_check"),
    (BrowserError("Qwen is blocked on this network (block page shown)."), "network"),
    (BrowserError("Could not start the browser: no debugging port"), "browser_launch"),
    (SendFailed("no answer request seen"), "send_failed"),
    (ResponseError("Could not decode the answer stream"), "format_changed"),
    (ResponseError("could not reopen conversation abc"), "conversation_reopen"),
    (ResponseError("Timed out waiting for the answer", conversation_id="c"), "timeout"),
    (ResponseError("HTTP 500", status=500), "http_error"),
    (KeyError("x"), "unexpected"),
])
def test_classify(prov, exc, category):
    cat, diagnosis, hints = diagnostics.classify(exc, prov, {"drift": ["x"], "candidate_streams": []})
    assert cat == category
    assert diagnosis and hints


def test_classify_points_at_the_adapter_file(prov):
    _, _, hints = diagnostics.classify(SendFailed("x"), prov, {"candidate_streams": [
        {"method": "POST", "url": "https://www.perplexity.ai/rest/sse/perplexity_ask", "mime": "text/event-stream",
         "size": 9000, "matches_pattern": True},
    ]})
    text = " ".join(hints)
    assert "providers/perplexity.py" in text
    assert "matches stream_pattern" in text


def test_candidate_streams_filters_noise():
    entries = [
        {"method": "POST", "url": "https://site/api/chat", "mime": "text/event-stream", "size": 10},
        {"method": "POST", "url": "https://site/analytics/collect", "mime": "text/event-stream"},
        {"method": "GET", "url": "https://site/static/app.js", "mime": "application/javascript", "size": 99999},
        {"method": "POST", "url": "https://site/api/big", "mime": "application/json", "size": 5000},
        {"type": "WebSocket", "method": "WS", "url": "wss://site/ws", "frames": [{}, {}, {}]},
    ]
    got = diagnostics.candidate_streams(entries, r"/api/chat")
    assert [c["url"] for c in got] == ["https://site/api/chat", "https://site/api/big", "wss://site/ws"]
    assert got[0]["matches_pattern"] and not got[1]["matches_pattern"]


# -- bundles -------------------------------------------------------------------------------------


class _Cap:
    url = "https://www.perplexity.ai/rest/sse/perplexity_ask"
    status = 200
    mime = "text/event-stream"
    bytes_received = 42
    request_body = '{"query_str": "hi"}'
    body_text = 'event: message\r\ndata: {"weird": "new format"}\r\n\r\n'


class _Parser:
    done = False
    settling = False
    error = None
    conversation_id = "conv-9"

    def snapshot(self):
        return "", ""


def _save(prov, exc, **kw):
    tl = diagnostics.Timeline("ask")
    tl.add("start")
    tl.cap, tl.parser = _Cap(), _Parser()
    return asyncio.run(diagnostics.save_bundle(
        {"diagnostics": "on"}, prov, "anon", exc, tl, prompt="hi there", opts=AskOptions(mode="search"), **kw,
    ))


def test_save_bundle_without_a_page(home, prov):
    path = _save(prov, ResponseError("Could not decode the answer stream"))
    assert path is not None and path.exists()
    assert path.name.endswith("-perplexity-format_changed")
    for name in ("SUMMARY.md", "report.json", "stream.txt", "fixture.json"):
        assert (path / name).exists(), name
    rep = json.loads((path / "report.json").read_text(encoding="utf-8"))
    assert rep["category"] == "format_changed"
    assert rep["target"] == "perplexity:anon"
    assert rep["error"]["type"] == "ResponseError"
    assert rep["capture"]["url"].endswith("perplexity_ask")
    assert rep["parser"]["conversation_id"] == "conv-9"
    assert rep["environment"]["python"]
    summary = (path / "SUMMARY.md").read_text(encoding="utf-8")
    assert "format_changed" in summary and "providers/perplexity.py" in summary and "## Timeline" in summary
    # the fixture drops into tests/fixtures (after filling in `text`)
    fx = json.loads((path / "fixture.json").read_text(encoding="utf-8"))
    assert fx["provider"] == "perplexity" and fx["chunks"] == [_Cap.body_text]
    assert fx["prompt"] == "hi there" and fx["options"] == {"mode": "search", "save_media": True}
    assert fx["conversation_id"] == "conv-9"


def test_drift_bundle_prefills_fixture_text(home, prov):
    path = _save(prov, None, result=_result(text="the page answer", source="dom"), note="adapter drift")
    assert path.name.endswith("-adapter_drift")
    fx = json.loads((path / "fixture.json").read_text(encoding="utf-8"))
    assert fx["text"] == "the page answer"


def test_save_bundle_never_raises(home, prov, monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("disk full")

    monkeypatch.setattr(diagnostics, "_summary", boom)
    assert _save(prov, ResponseError("x")) is None


def test_list_zip_and_prune(home, prov, tmp_path, monkeypatch):
    p1 = _save(prov, SendFailed("nothing sent"))
    # a failed background job with its worker output
    jd = jobs.config.jobs_dir()
    (jd / "j1.json").write_text(json.dumps({"id": "j1", "status": "error", "error": {"message": "x"}}), encoding="utf-8")
    (jd / "j1.log").write_text("Traceback ...\nKeyError: 'x'\n", encoding="utf-8")
    (jd / "j2.json").write_text(json.dumps({"id": "j2", "status": "done"}), encoding="utf-8")

    rows = diagnostics.list_bundles()
    assert [r["id"] for r in rows] == [p1.name]
    assert rows[0]["category"] == "send_failed"

    z = diagnostics.make_zip(tmp_path / "r.zip")
    names = zipfile.ZipFile(z).namelist()
    assert "environment.json" in names and "README.txt" in names
    assert f"bundles/{p1.name}/SUMMARY.md" in names
    assert "jobs/j1.json" in names and "jobs/j1.log" in names
    assert "jobs/j2.json" not in names

    monkeypatch.setattr(diagnostics, "KEEP_BUNDLES", 3)
    for i in range(5):
        (diagnostics.bundles_dir() / f"20000101-00000{i}-x-y").mkdir()
    diagnostics._prune(3)
    assert len([d for d in diagnostics.bundles_dir().iterdir() if d.is_dir()]) == 3
    assert (diagnostics.bundles_dir() / p1.name).exists()  # newest kept


# -- tap request log -------------------------------------------------------------------------------


def test_tap_logs_requests_frames_and_failures():
    tap = NetworkTap(page=None)  # events are fed by hand; no CDP session
    tap._on_request({"requestId": "1", "type": "Fetch",
                     "request": {"url": "https://site/api/chat", "method": "POST", "postData": '{"q": "hi"}'}})
    tap._on_response({"requestId": "1", "response": {"status": 429, "statusText": "Too Many", "mimeType": "application/json"}})
    tap._on_finished({"requestId": "1", "encodedDataLength": 321})
    tap._on_request({"requestId": "2", "type": "Image", "request": {"url": "https://site/a.png", "method": "GET"}})
    tap._on_request({"requestId": "3", "type": "XHR", "request": {"url": "https://site/api/x", "method": "GET"}})
    tap._on_failed({"requestId": "3", "errorText": "net::ERR_BLOCKED_BY_CLIENT", "blockedReason": "inspector"})
    tap._on_ws_created({"requestId": "4", "url": "wss://site/ws"})
    tap._on_ws_frame({"requestId": "4", "response": {"payloadData": "frame-1"}})

    log = asyncio.run(tap.network_log())
    by_url = {e["url"]: e for e in log}
    assert "https://site/a.png" not in by_url  # images are not logged
    chat = by_url["https://site/api/chat"]
    assert chat["status"] == 429 and chat["status_text"] == "Too Many" and chat["size"] == 321 and chat["finished"]
    assert chat["request_body"] == '{"q": "hi"}'
    assert by_url["https://site/api/x"]["failed"] == "net::ERR_BLOCKED_BY_CLIENT"
    assert by_url["wss://site/ws"]["frames"] == [{"dir": "recv", "data": "frame-1"}]


# -- error surfaces --------------------------------------------------------------------------------


def test_cli_prints_bundle_path_and_survives_unexpected_errors(home, monkeypatch, capsys):
    def fails(args):
        exc = ResponseError("Could not decode the answer stream")
        exc.diagnostics = "/x/bundle"
        raise exc

    def crashes(args):
        raise KeyError("oops")

    for fn, expect in ((fails, "[diagnostics saved: /x/bundle"), (crashes, "error: KeyError")):
        monkeypatch.setattr(cli, "cmd_report", fn)
        with pytest.raises(SystemExit) as e:
            cli.main(["report"])
        assert e.value.code == 1
        assert expect in capsys.readouterr().err


def test_cli_report_lists_and_zips(home, prov, tmp_path, capsys):
    with pytest.raises(SystemExit) as e:
        cli.main(["report"])
    assert e.value.code == 0
    path = _save(prov, SendFailed("x"))
    capsys.readouterr()
    with pytest.raises(SystemExit):
        cli.main(["report"])
    assert path.name in capsys.readouterr().out
    with pytest.raises(SystemExit):
        cli.main(["report", path.name])
    assert "send_failed" in capsys.readouterr().out
    out = tmp_path / "out.zip"
    with pytest.raises(SystemExit):
        cli.main(["report", "--zip", "-o", str(out)])
    assert out.exists()


def test_mcp_error_carries_bundle_path():
    from chatmux.mcp_server import _error

    exc = ResponseError("timed out", conversation_id="c-1")
    exc.diagnostics = "/x/bundle"
    out = _error(exc)
    assert out["diagnostics"] == "/x/bundle" and out["conversation_id"] == "c-1" and "diagnostics_hint" in out


def test_interrupted_job_keeps_worker_output(home):
    job = {"id": "jx", "kind": "ask", "status": "running", "pid": 999999, "heartbeat": 0, "created_at": 0,
           "progress": {}}
    jobs._write(job)
    (jobs.config.jobs_dir() / "jx.log").write_text("Traceback (most recent call last):\nImportError: nope\n",
                                                   encoding="utf-8")
    got = jobs.load_job("jx")
    assert got["status"] == "interrupted"
    assert "ImportError: nope" in got["error"]["worker_log"]
    assert "jx.log" in got["error"]["message"]


def test_redact_body_redacts_api_keys_csrf_and_bearer_without_touching_author():
    raw = json.dumps({
        "author": {"role": "assistant"},
        "api_key": "sk-test-123",
        "csrf": "csrf-val",
        "bearer": "tok-xyz",
        "access_token": "acc-999",
    })
    redacted = json.loads(diagnostics.redact_body(raw) or "{}")
    assert redacted["author"] == {"role": "assistant"}
    assert redacted["api_key"] == "[redacted]"
    assert redacted["csrf"] == "[redacted]"
    assert redacted["bearer"] == "[redacted]"
    assert redacted["access_token"] == "[redacted]"
    form = diagnostics.redact_body("api_key=abc&csrf_token=def&q=hello")
    assert "api_key=[redacted]" in form and "csrf_token=[redacted]" in form and "q=hello" in form
