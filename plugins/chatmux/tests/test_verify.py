"""`chatmux verify`: the live-check matrix, run against a fake client (no browser, no site).

The fake answers the way a working site would (it even reads the attached file to find the code word) and
writes a diagnostics-bundle folder per answer like the real engine does with diagnostics=always, so status
logic, parity, fixture recording and the report are all exercised offline.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from chatmux import config, doctor, verify
from chatmux.errors import UsageLimit
from chatmux.providers import get_provider
from chatmux.types import ChatResult, Media

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("CHATMUX_HOME", str(tmp_path / "home"))
    return tmp_path / "home"


class FakeLLM:
    """Answers verify's prompts correctly; each answer gets a bundle with report.json (+ stream.txt if given)."""

    def __init__(self, tmp: Path, provider: str = "perplexity", source: str = "network", page_text=None,
                 warnings=(), stream: str | None = None, fail_on: dict | None = None, text_override=None):
        self.settings: dict = {}
        self.settings_seen: list = []  # diagnostics setting during each ask
        self.tmp, self.provider, self.source = tmp, provider, source
        self.page_text, self.warnings, self.stream = page_text, list(warnings), stream
        self.fail_on, self.text_override = fail_on or {}, text_override
        self.calls: list[tuple[str, dict]] = []
        self.files_seen: list[tuple[str, bytes]] = []  # attached files as they existed during the ask
        tmp.mkdir(parents=True, exist_ok=True)

    async def list_options(self, target):
        return {"target": target, "modes": ["chat", "search"], "models": ["Best", "Sonar"]}

    def _answer(self, prompt, kw):
        if self.text_override is not None:
            return self.text_override
        if "code word" in prompt:
            note = Path(kw["files"][0]).read_text(encoding="utf-8")
            return re.search(r"code word is: (\w+)", note).group(1)
        if "color" in prompt:
            return "Red."
        if "17 * 23" in prompt:
            return "391"
        if "Search the web" in prompt:
            return "Python 3.x is the latest stable release [1]."
        return "pong"

    async def ask(self, target, prompt, **kw):
        self.calls.append((prompt, kw))
        self.settings_seen.append(self.settings.get("diagnostics"))
        for f in kw.get("files") or []:
            p = Path(f)
            self.files_seen.append((p.name, p.read_bytes()))
        for needle, exc in self.fail_on.items():
            if needle in prompt:
                raise exc
        text = self._answer(prompt, kw)
        bundle = self.tmp / f"bundle-{len(self.calls)}"
        bundle.mkdir()
        page = text if self.page_text is None else self.page_text
        (bundle / "report.json").write_text(json.dumps({"page": {"last_assistant_text": page}}), encoding="utf-8")
        if self.stream is not None:
            (bundle / "stream.txt").write_text(self.stream, encoding="utf-8")
        sources = [{"url": "https://www.python.org/"}] if kw.get("mode") == "search" else []
        return ChatResult(provider=self.provider, account="default", text=text, conversation_id="conv-1",
                          source=self.source, sources=sources, warnings=list(self.warnings),
                          meta={"diagnostics": str(bundle)})


def _status(report):
    return {r["check"]: r["status"] for r in report["checks"]}


async def test_full_matrix_passes_and_writes_reports(home, tmp_path):
    llm = FakeLLM(tmp_path)
    report = await verify.run(llm, "perplexity", pause=0, fixtures_dir=tmp_path / "fx")
    st = _status(report)
    assert llm.settings_seen and set(llm.settings_seen) == {"always"}  # every ask has diagnostics on
    assert "diagnostics" not in llm.settings  # and the setting is restored afterwards
    assert st["options"] == st["chat"] == st["followup"] == st["search"] == "PASS"
    assert st["inline_text"] == st["upload_text"] == st["upload_image"] == "PASS"
    assert "image" not in st and "research" not in st  # slow checks are opt-in
    followup_kw = next(kw for p, kw in llm.calls if p.startswith("Repeat"))
    assert followup_kw["conversation_id"] == "conv-1"
    upload_kw = next(kw for p, kw in llm.calls if "code word" in p and kw["attach_mode"] == "upload")
    assert Path(upload_kw["files"][0]).name == "upload_text-note.txt"
    assert any(name == "upload_text-note.txt" and b"code word is:" in data for name, data in llm.files_seen)
    img_kw = next(kw for p, kw in llm.calls if "color" in p)
    assert Path(img_kw["files"][0]).name == "red-square.png"
    assert any(name == "red-square.png" and data[:8] == b"\x89PNG\r\n\x1a\n" for name, data in llm.files_seen)
    assert list(config.tmp_dir().glob("verify-*")) == []  # the workdir is removed after the run
    md = Path(report["path"])
    assert md.exists() and md.with_suffix(".json").exists()
    assert "Set `tested = True`" in md.read_text(encoding="utf-8")
    assert report["summary"]["FAIL"] == 0 and report["summary"]["DRIFT"] == 0


async def test_dom_answer_and_parity_mismatch_are_drift(home, tmp_path):
    r1 = await verify.run(FakeLLM(tmp_path / "a", source="dom"), "perplexity", only=["chat"], pause=0)
    assert _status(r1)["chat"] == "DRIFT"
    r2 = await verify.run(FakeLLM(tmp_path / "b", page_text="something completely different here"),
                          "perplexity", only=["chat"], pause=0)
    assert _status(r2)["chat"] == "DRIFT" and "parity" in r2["checks"][0]["reason"]


async def test_option_not_applied_is_a_failure(home, tmp_path):
    llm = FakeLLM(tmp_path, warnings=["Perplexity: search mode not found in the tools menu; using the default."])
    report = await verify.run(llm, "perplexity", only=["search"], pause=0)
    row = report["checks"][0]
    assert row["status"] == "FAIL" and "not applied" in row["reason"]


async def test_unrelated_warnings_do_not_fail_requested_options(home, tmp_path):
    unrelated = "Perplexity: model 'Opus' not found (the menu offers: Sonar); using the default."
    llm = FakeLLM(tmp_path / "a", warnings=[unrelated])
    report = await verify.run(llm, "perplexity", only=["search", "thinking", "upload_text"], pause=0)
    assert _status(report) == {"search": "PASS", "thinking": "PASS", "upload_text": "PASS"}
    llm = FakeLLM(tmp_path / "b", warnings=["Diagnostics could not be saved; see chatmux.log."])
    report = await verify.run(llm, "perplexity", only=["search", "upload_text"], pause=0)
    assert _status(report) == {"search": "PASS", "upload_text": "PASS"}


def test_not_applied_warnings_are_scoped_to_the_requested_option():
    search = verify.Check("search", "x", mode="search")
    assert verify._not_applied(search, ["search mode not found"]) == ["search mode not found"]
    assert verify._not_applied(search, ["model 'x' did not apply"]) == []
    thinking = verify.Check("thinking", "x", thinking="high")
    assert verify._not_applied(thinking, ["reasoning toggle unavailable"]) == ["reasoning toggle unavailable"]
    assert verify._not_applied(thinking, ["search mode not found"]) == []
    files = verify.Check("upload", "x", files=("text",))
    assert verify._not_applied(files, ["upload could not be completed"]) == ["upload could not be completed"]
    assert verify._not_applied(files, ["search mode not found"]) == []
    assert verify._not_applied(verify.Check("chat", "x"), ["anything not found"]) == []


async def test_run_restores_diagnostics_and_cleans_workdir(home, tmp_path):
    llm = FakeLLM(tmp_path / "ok")
    llm.settings["diagnostics"] = "off"
    await verify.run(llm, "perplexity", only=["upload_text"], pause=0)
    assert llm.settings == {"diagnostics": "off"} and llm.settings_seen == ["always"]
    assert list(config.tmp_dir().glob("verify-*")) == []
    # even when an ask fails and stops the run
    exc = UsageLimit("perplexity:default", "out of messages")
    failing = FakeLLM(tmp_path / "err", fail_on={"pong": exc})
    failing.settings["diagnostics"] = "off"
    await verify.run(failing, "perplexity", only=["chat"], pause=0)
    assert failing.settings == {"diagnostics": "off"} and failing.settings_seen == ["always"]
    assert list(config.tmp_dir().glob("verify-*")) == []


async def test_usage_limit_stops_the_run_with_bundle_details(home, tmp_path):
    bundle = tmp_path / "limit-bundle"
    bundle.mkdir()
    (bundle / "report.json").write_text(json.dumps({"category": "usage_limit", "diagnosis": "out of messages",
                                                    "hints": ["wait"]}), encoding="utf-8")
    exc = UsageLimit("perplexity:default", "out of messages")
    exc.diagnostics = str(bundle)
    report = await verify.run(FakeLLM(tmp_path, fail_on={"pong": exc}), "perplexity", pause=0)
    rows = {r["check"]: r for r in report["checks"]}
    assert rows["chat"]["status"] == "FAIL" and rows["chat"]["category"] == "usage_limit"
    assert rows["search"]["status"] == "SKIP" and "out of messages" in rows["search"]["reason"]
    assert rows["followup"]["status"] == "SKIP"


async def test_record_writes_a_fixture_that_replays(home, tmp_path):
    fx = json.loads((FIXTURES / "perplexity_sse.json").read_text(encoding="utf-8"))
    llm = FakeLLM(tmp_path, stream="".join(fx["chunks"]), text_override=fx["text"])
    check = verify.Check("chat", "replay", prompt="q", record=True)
    report = await verify.run(llm, "perplexity", record=True, checks=[check], fixtures_dir=tmp_path / "fx", pause=0)
    row = report["checks"][0]
    assert row["status"] == "PASS", row
    saved = json.loads(Path(row["fixture"]).read_text(encoding="utf-8"))
    parser = get_provider("perplexity").make_parser()
    for c in saved["chunks"]:
        parser.feed(c)
    parser.finish()
    assert parser.snapshot()[0] == saved["text"] == fx["text"]
    # a second run does not overwrite without force
    again = FakeLLM(tmp_path / "again", stream="".join(fx["chunks"]), text_override=fx["text"])
    report2 = await verify.run(again, "perplexity", record=True, checks=[check], fixtures_dir=tmp_path / "fx", pause=0)
    assert report2["checks"][0]["fixture"] is None and "exists" in report2["checks"][0]["fixture_note"]


def test_record_refuses_a_stream_that_does_not_replay(tmp_path):
    bundle = tmp_path / "b"
    bundle.mkdir()
    (bundle / "stream.txt").write_text("event: message\r\ndata: {}\r\n\r\n", encoding="utf-8")
    r = ChatResult(provider="perplexity", text="an answer the stream does not contain")
    path, note = verify.record_fixture("perplexity", verify.Check("chat", "x", prompt="q"), r, str(bundle), tmp_path)
    assert path is None and "different text" in note


def test_select_checks_and_parity():
    gem, ds, duck = get_provider("gemini"), get_provider("deepseek"), get_provider("duckai")
    names = [c.name for c, skip in verify.select_checks(gem, None, slow=True) if skip is None]
    assert {"image", "video", "research", "thinking"} <= set(names)
    skips = dict((c.name, s) for c, s in verify.select_checks(duck, None, slow=False))
    assert skips["search"] and skips["thinking"]  # duck.ai: chat only, no thinking picker
    assert dict((c.name, s) for c, s in verify.select_checks(ds, ["thinking"], False))["thinking"] is None
    with pytest.raises(ValueError):
        verify.select_checks(gem, ["nope"], False)
    assert verify.parity("Hello, world!", "hello world") == 1.0
    assert verify.parity("abc", None) is None
    assert verify.parity("abc", "error: boom") is None
    assert verify.parity("x" * 50, "y" * 50) < 0.6


def _bundle_with_network(tmp_path, entries, pattern=r"/api/old"):
    b = tmp_path / "bundle"
    b.mkdir()
    (b / "report.json").write_text(json.dumps({"target": "claude:default", "adapter": {"stream_pattern": pattern},
                                               "request": {"prompt_head": "Explain CRDTs"}}), encoding="utf-8")
    (b / "network.jsonl").write_text("\n".join(json.dumps(e) for e in entries) + "\n", encoding="utf-8")
    return b


def test_locate_finds_the_answer_request_and_saves_a_skeleton(tmp_path):
    uuid = "1b2c3d4e-aaaa-bbbb-cccc-1234567890ab"
    b = _bundle_with_network(tmp_path, [
        {"type": "Fetch", "method": "GET", "url": "https://claude.ai/api/organizations", "mime": "application/json",
         "response_body": '[{"uuid": "x"}]'},
        {"type": "Fetch", "method": "POST", "mime": "text/event-stream", "response_chars": 120,
         "url": f"https://claude.ai/api/organizations/{uuid}/chat_conversations/{uuid}/completion",
         "response_body": 'data: {"delta": {"text": "Conflict-free replicated "}}\n\ndata: {"delta": {"text": "data types merge"}}'},
    ])
    res = verify.locate(str(b), "Conflict-free replicated data types")
    best = res["matches"][0]
    assert best["url"].endswith("/completion") and best["score"] == 1.0
    assert best["stream_pattern"] == r"/api/organizations/[^/]+/chat_conversations/[^/]+/completion(?:\?|$)"
    assert best["stream_method"] == "POST" and best["stream_kind"] == "single"
    assert not best["matches_current_pattern"]
    skel = json.loads((b / "located-fixture.json").read_text(encoding="utf-8"))
    assert skel["provider"] == "claude" and skel["chunks"][0].startswith("data:")
    assert "stream_pattern = r" in verify.format_locate(res)


def test_locate_detects_websocket_and_long_poll_channels(tmp_path):
    ws = _bundle_with_network(tmp_path, [
        {"type": "WebSocket", "method": "WS", "url": "wss://copilot.microsoft.com/c/api/chat?api-version=2",
         "frames": [{"dir": "recv", "data": '{"event":"appendText","text":"Bonjour le monde"}'}]},
    ])
    m = verify.locate(str(ws), "bonjour monde", save=False)["matches"][0]
    assert m["stream_kind"] == "ws" and m["stream_method"] is None
    (tmp_path / "second").mkdir()
    poll = _bundle_with_network(tmp_path / "second", [
        {"type": "XHR", "method": "GET", "url": f"https://site/channel/bind?SID={i}", "mime": "text/plain",
         "response_body": f"part {i} of the answer about lighthouses"} for i in range(2)
    ])
    res = verify.locate(str(poll), "lighthouses answer", save=False)
    assert {m["stream_kind"] for m in res["matches"]} == {"multi"}


def test_locate_reports_no_match(tmp_path):
    b = _bundle_with_network(tmp_path, [{"type": "Fetch", "method": "GET", "url": "https://x/y", "response_body": "{}"}])
    res = verify.locate(str(b), "nothing like this")
    assert res["matches"] == [] and "chatmux capture" in verify.format_locate(res)


def test_cli_verify_and_locate(home, tmp_path, monkeypatch, capsys):
    from chatmux import cli

    fake = FakeLLM(tmp_path / "cli")

    class Ctx:
        async def __aenter__(self):
            return fake

        async def __aexit__(self, *a):
            return None

    monkeypatch.setattr(cli, "ChatMux", lambda *a, **k: Ctx())
    monkeypatch.setattr(verify, "PAUSE_SECONDS", 0)
    with pytest.raises(SystemExit) as e:
        cli.main(["verify", "perplexity", "--only", "chat,search"])
    assert e.value.code == 0
    out = capsys.readouterr().out
    assert "[PASS ] chat" in out and "[PASS ] search" in out

    b = _bundle_with_network(tmp_path, [{"type": "Fetch", "method": "POST", "url": "https://x.ai/api/chat",
                                         "mime": "text/event-stream", "response_body": "lighthouse keepers"}])
    with pytest.raises(SystemExit) as e:
        cli.main(["locate", str(b), "lighthouse", "keepers"])
    assert e.value.code == 0 and "stream_pattern = r" in capsys.readouterr().out


def test_report_zip_includes_verify_reports(home, tmp_path):
    import zipfile

    from chatmux import diagnostics

    d = diagnostics.bundles_dir()
    (d / "verify-perplexity-20261212-1200.md").write_text("# report", encoding="utf-8")
    (d / "verify-perplexity-20261212-1200.json").write_text("{}", encoding="utf-8")
    out = diagnostics.make_zip(tmp_path / "r.zip")
    names = zipfile.ZipFile(out).namelist()
    assert "verify/verify-perplexity-20261212-1200.md" in names and "verify/verify-perplexity-20261212-1200.json" in names
