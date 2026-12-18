"""Runtime layer: watchdog liveness, shared JSON state, the tap's streaming hand-over and request log, the
WebChannel reader's resync, and the browser manager's locking and non-blocking launch.

All offline: no browser is started and no site is contacted. CDP is a fake whose ``send`` the test controls,
Chrome's process and port probes are monkeypatched.
"""

from __future__ import annotations

import asyncio
import base64
import json
import sys
import threading
import time
from pathlib import Path

import pytest
from filelock import FileLock, Timeout

from chatmux import browser, config, diagnostics, streams, watchdog
from chatmux.browser import BrowserManager
from chatmux.errors import BrowserError
from chatmux.streams import WebChannelReader
from chatmux.tap import LOG_SIZE, NetworkTap

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("CHATMUX_HOME", str(tmp_path / "home"))
    return tmp_path / "home"


@pytest.fixture
def no_sleep(monkeypatch):
    """Retry loops (config's PermissionError retries) run without waiting."""
    monkeypatch.setattr(config.time, "sleep", lambda s: None)


# -- 1. watchdog: a busy browser is not "gone" -----------------------------------------------------


def test_watchdog_decision_needs_dead_pid_or_repeated_failures(monkeypatch):
    monkeypatch.setattr(watchdog, "pid_alive", lambda pid: True)
    assert watchdog.browser_gone(1, False, 0) == (False, 1)  # one missed probe: keep waiting
    assert watchdog.browser_gone(1, False, 1) == (False, 2)
    assert watchdog.browser_gone(1, False, 2) == (True, 3)  # MAX_FAILED_PROBES in a row
    assert watchdog.browser_gone(1, True, 2) == (False, 0)  # an answer resets the count
    monkeypatch.setattr(watchdog, "pid_alive", lambda pid: False)
    assert watchdog.browser_gone(1, False, 0) == (True, 1)  # dead pid: gone at once


def test_watchdog_keeps_browser_json_while_chrome_is_busy(home, monkeypatch):
    now = time.time()
    config.save_browser_state({"pid": 4242, "port": 1, "started_at": now, "last_used": now})
    answers = iter([None, None, {"Browser": "x"}, None, None, None])  # busy twice, answers, then hangs
    present = []

    def probe(port, timeout=1.0):
        present.append(config.browser_state() is not None)
        return next(answers)

    monkeypatch.setattr(watchdog, "cdp_version", probe)
    monkeypatch.setattr(watchdog, "pid_alive", lambda pid: True)
    monkeypatch.setattr(watchdog.time, "sleep", lambda s: None)
    monkeypatch.setattr(sys, "argv", ["watchdog", "4242"])
    watchdog.main()
    assert present == [True] * 6  # browser.json survived every round until the third failure in a row
    assert config.browser_state() is None


# -- 2. config: Windows PermissionError on shared JSON files ----------------------------------------


def _flaky_replace(monkeypatch, failures: int):
    real = config.os.replace
    calls = []

    def replace(src, dst):
        calls.append(dst)
        if len(calls) <= failures:
            raise PermissionError(13, "Access is denied")
        return real(src, dst)

    monkeypatch.setattr(config.os, "replace", replace)
    return calls


def test_write_json_retries_permission_error(home, monkeypatch, no_sleep):
    calls = _flaky_replace(monkeypatch, failures=3)
    config.save_settings({"routing": "fill-first"})
    assert len(calls) == 4
    assert config.load_settings()["routing"] == "fill-first"
    assert not list(home.glob("*.tmp"))


def test_write_json_gives_up_without_leaving_tmp(home, monkeypatch, no_sleep):
    _flaky_replace(monkeypatch, failures=1000)
    with pytest.raises(PermissionError):
        config.save_settings({"routing": "fill-first"})
    assert not list(home.glob("*.tmp"))


def test_read_json_retries_permission_error(home, monkeypatch, no_sleep):
    config.save_settings({"routing": "least-used"})
    real = Path.read_text
    left = {"n": 2}

    def read_text(self, *a, **kw):
        if self.name == "settings.json" and left["n"] > 0:
            left["n"] -= 1
            raise PermissionError(13, "Access is denied")
        return real(self, *a, **kw)

    monkeypatch.setattr(Path, "read_text", read_text)
    assert config.load_settings()["routing"] == "least-used"
    left["n"] = 1000  # still locked after the retries: raise rather than pretend the file is empty
    with pytest.raises(PermissionError):
        config.load_settings()
    monkeypatch.setattr(Path, "read_text", real)
    (home / "settings.json").write_text("{corrupt", encoding="utf-8")  # corrupt / missing: defaults
    assert config.load_settings()["routing"] == config.DEFAULT_SETTINGS["routing"]


def test_touch_browser_state_is_best_effort(home, monkeypatch, no_sleep):
    config.save_browser_state({"pid": 1, "port": 2, "last_used": 0})
    logged = []

    class FakeLogger:
        def warning(self, msg, *args):
            logged.append(msg % args)

    monkeypatch.setattr(diagnostics, "logger", lambda: FakeLogger())
    real_replace = config.os.replace
    _flaky_replace(monkeypatch, failures=1000)
    config.touch_browser_state()  # must not raise mid-stream
    assert logged and "browser.json" in logged[0]
    assert config.browser_state()["last_used"] == 0
    monkeypatch.setattr(config.os, "replace", real_replace)
    config.touch_browser_state()
    assert config.browser_state()["last_used"] > 0


# -- 3. conversations.json: locked read-modify-write ------------------------------------------------


def test_remember_conversation_holds_the_lock(home, monkeypatch):
    real_write = config._write_json
    held = []

    def write(path, data):
        if path.name == "conversations.json":
            try:
                FileLock(str(path) + ".lock").acquire(timeout=0)
            except Timeout:
                held.append(True)
            else:
                held.append(False)
        real_write(path, data)

    monkeypatch.setattr(config, "_write_json", write)
    config.remember_conversation("c1", "chatgpt", "work")
    assert held == [True]
    assert config.conversation_owner("c1")["account"] == "work"


def test_remember_conversation_loses_nothing_under_concurrency(home):
    def worker(n):
        for i in range(25):
            config.remember_conversation(f"t{n}-{i}", "gemini", f"acct{n}")

    threads = [threading.Thread(target=worker, args=(n,)) for n in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    data = json.loads((home / "conversations.json").read_text(encoding="utf-8"))
    assert len(data) == 100
    assert config.conversation_owner("t3-24")["account"] == "acct3"


def test_remember_conversation_trims_oldest(home):
    old = {f"old{i}": {"provider": "p", "account": "a", "at": i} for i in range(2001)}
    (config.home() / "conversations.json").write_text(json.dumps(old), encoding="utf-8")
    config.remember_conversation("new", "p", "b")
    data = json.loads((home / "conversations.json").read_text(encoding="utf-8"))
    assert len(data) == 1500 and "new" in data and "old2000" in data and "old0" not in data


# -- 4. tap: a released long-poll stays streaming; the next owner gets its chunks --------------------


def _b64(text: str) -> str:
    return base64.b64encode(text.encode()).decode()


class FakeCDP:
    """``send`` answers streamResourceContent from ``stream_replies`` (a dict, an exception or a future)."""

    def __init__(self, *stream_replies):
        self.stream_replies = list(stream_replies)
        self.calls: list[str] = []

    async def send(self, method, params=None):
        self.calls.append(method)
        if method == "Network.streamResourceContent":
            reply = self.stream_replies.pop(0)
            if isinstance(reply, asyncio.Future):
                reply = await reply
            if isinstance(reply, BaseException):
                raise reply
            return reply
        return {}


async def _settle():
    for _ in range(5):
        await asyncio.sleep(0)


def _open_long_poll(tap: NetworkTap, rid: str = "lp") -> None:
    tap._on_request({"requestId": rid, "type": "XHR", "request": {"url": "https://site/channel?x", "method": "GET"}})
    tap._on_response({"requestId": rid, "response": {"status": 200, "mimeType": "text/plain"}})


def _data(tap: NetworkTap, text: str, rid: str = "lp") -> None:
    tap._on_data({"requestId": rid, "data": _b64(text)})


async def test_tap_adopted_long_poll_is_not_streamed_twice():
    tap = NetworkTap(page=None)
    tap.cdp = FakeCDP({"bufferedData": _b64("buffered|")}, RuntimeError("second call would be refused"))
    first = tap.expect("/channel", method=None, kind="multi")
    _open_long_poll(tap)
    await _settle()
    _data(tap, "a1|")
    tap.cancel(first)
    _data(tap, "nobody's|")  # released: dropped
    second = tap.expect("/channel", method=None, kind="multi")  # adopts the open, still streaming long-poll
    await _settle()
    _data(tap, "b1|")
    _data(tap, "b2|")
    assert tap.cdp.calls.count("Network.streamResourceContent") == 1
    assert first.body_text == "buffered|a1|"
    assert second.body_text == "b1|b2|"
    tap._on_finished({"requestId": "lp"})
    await _settle()
    assert "Network.getResponseBody" not in tap.cdp.calls and "lp" not in tap._streaming


async def test_tap_refused_stream_call_does_not_strand_parked_chunks():
    loop = asyncio.get_running_loop()
    first_reply, second_reply = loop.create_future(), loop.create_future()
    tap = NetworkTap(page=None)
    tap.cdp = FakeCDP(first_reply, second_reply)
    first = tap.expect("/channel", method=None, kind="multi")
    _open_long_poll(tap)
    await _settle()  # the first streamResourceContent is still in flight...
    tap.cancel(first)
    second = tap.expect("/channel", method=None, kind="multi")  # ...when the long-poll is adopted again
    await _settle()
    _data(tap, "b1|")  # parked until the adopting call returns
    first_reply.set_result({"bufferedData": _b64("stale|")})
    await _settle()
    second_reply.set_result(RuntimeError("already streaming"))  # Chrome refuses the second call
    await _settle()
    _data(tap, "b2|")
    assert second.body_text == "b1|b2|"  # nothing stranded, nothing from before the adoption
    assert first.body_text == ""
    assert tap.cdp.calls.count("Network.streamResourceContent") == 2


# -- 5. tap: request log eviction after a redirect --------------------------------------------------


def test_tap_log_eviction_keeps_index_of_redirected_request():
    tap = NetworkTap(page=None)
    tap._on_request({"requestId": "r", "type": "Fetch", "request": {"url": "https://site/a", "method": "GET"}})
    tap._on_request({"requestId": "r", "type": "Fetch", "request": {"url": "https://site/b", "method": "GET"},
                     "redirectResponse": {"status": 302}})
    for i in range(LOG_SIZE - 1):  # pushes the first entry for "r" out of the log
        tap._on_request({"requestId": f"f{i}", "type": "XHR", "request": {"url": f"https://site/f{i}"}})
    assert "r" in tap._log_by_id and tap._log_by_id["r"]["url"] == "https://site/b"
    tap._on_response({"requestId": "r", "response": {"status": 200, "mimeType": "application/json"}})
    log = asyncio.run(tap.network_log())
    assert [e["status"] for e in log if e["id"] == "r"] == [200]


# -- 6. WebChannelReader: resynchronise after garbage -----------------------------------------------


def _frames(reader: WebChannelReader, text: str, size: int) -> list:
    out = []
    for i in range(0, len(text), size):
        out += list(reader.feed(text[i : i + size]))
    return out + list(reader.feed(None))


@pytest.mark.parametrize("size", [1, 7, 333, 10**6])
def test_webchannel_resyncs_after_mid_frame_start(size):
    a, b = '[[6,["noop"]]]', '[[7,["abc"]]]'
    clean = f"{len(a)}\n{a}{len(b)}\n{b}"
    # adopted mid-frame (with a "[" in the skipped tail), a stray closing bracket, a bogus header
    for garbage in ('xyz"]],[5,["q"]]]', "]]]", '1,"x"]],[', "3\n[[x"):
        assert _frames(WebChannelReader(), garbage + clean, size) == [json.loads(a), json.loads(b)], garbage


@pytest.mark.parametrize("size", [7, 333])
def test_webchannel_fixture_after_garbage(size):
    stream = "".join(json.loads((FIXTURES / "gemini_webchannel.json").read_text(encoding="utf-8"))["chunks"])
    expected = _frames(WebChannelReader(), stream, size)
    assert expected and _frames(WebChannelReader(), 'Ev"]],[4,["noop"]]]' + stream, size) == expected


# -- 7. browser: shutdown takes the cross-process browser.lock --------------------------------------


async def test_shutdown_waits_for_browser_lock(home, monkeypatch):
    monkeypatch.setattr(browser, "cdp_version", lambda port, timeout=1.0: None)
    config.save_browser_state({"pid": 0, "port": 1, "mode": "headless"})
    other = FileLock(str(home / "browser.lock"), thread_local=False)  # another process launching
    other.acquire()
    try:
        task = asyncio.ensure_future(BrowserManager(settings={"idle_timeout": 0}).shutdown())
        await asyncio.sleep(0.3)
        assert not task.done() and config.browser_state() is not None
    finally:
        other.release()
    await asyncio.wait_for(task, 10)
    assert config.browser_state() is None


# -- 8. browser: launching never blocks the event loop ----------------------------------------------


class _FakeProc:
    def __init__(self, code=None):
        self.pid, self.returncode, self._code = 4321, code, code

    def poll(self):
        return self._code


async def test_launch_keeps_event_loop_responsive(home, monkeypatch):
    probes = []

    def slow_probe(port, timeout=1.0):
        time.sleep(0.4)  # a blocking urlopen while Chrome starts
        probes.append(port)
        return {"Browser": "Chrome"} if len(probes) >= 3 else None

    monkeypatch.setattr(browser, "cdp_version", slow_probe)
    monkeypatch.setattr(browser, "find_browser", lambda explicit="": "chrome")
    monkeypatch.setattr(browser, "_detached_popen", lambda args: _FakeProc())
    ticks = []

    async def ticker():
        while True:
            ticks.append(time.monotonic())
            await asyncio.sleep(0.01)

    tick_task = asyncio.ensure_future(ticker())
    try:
        port = await BrowserManager(settings={"idle_timeout": 0})._launch("headless")
    finally:
        tick_task.cancel()
    gaps = [b - a for a, b in zip(ticks, ticks[1:])]
    assert len(probes) == 3 and max(gaps) < 0.25  # the loop kept running during each 0.4s probe
    assert config.browser_state()["pid"] == 4321 and config.browser_state()["port"] == port


async def test_launch_still_reports_a_handed_over_start(home, monkeypatch):
    monkeypatch.setattr(browser, "cdp_version", lambda port, timeout=1.0: None)
    monkeypatch.setattr(browser, "find_browser", lambda explicit="": "chrome")
    monkeypatch.setattr(browser, "_detached_popen", lambda args: _FakeProc(code=0))
    with pytest.raises(BrowserError, match="exited immediately"):
        await BrowserManager(settings={"idle_timeout": 0})._launch("background")
    assert config.browser_state() is None


async def test_busy_browser_gets_a_second_probe_while_its_pid_lives(monkeypatch):
    timeouts = []

    def probe(port, timeout=1.0):
        timeouts.append(timeout)
        return {"Browser": "Chrome"} if timeout > 1.0 else None

    monkeypatch.setattr(browser, "cdp_version", probe)
    monkeypatch.setattr(browser, "pid_alive", lambda pid: True)
    assert await browser._browser_answers({"pid": 1, "port": 2})
    assert timeouts == [1.0, 5.0]
    timeouts.clear()
    monkeypatch.setattr(browser, "pid_alive", lambda pid: False)
    assert not await browser._browser_answers({"pid": 1, "port": 2})
    assert timeouts == [1.0]  # a dead pid is stale at once


def test_patchdoc_negative_index_on_empty_list():
    doc = streams.PatchDoc()
    doc.apply("/fragments/-1/content", "append", "hello")
    assert doc.root == {"fragments": [{"content": "hello"}]}


async def test_tap_detach_clears_state_and_ws_expect_normalizes_method():
    tap = NetworkTap(page=None)
    cap = tap.expect(r"/c/api/chat", method="POST", kind="ws")
    assert cap.method is None
    tap._open["r1"] = ("https://site/x", "GET")
    tap._ws["w1"] = "wss://site/ws"
    await tap.detach()
    assert tap._captures == [] and tap._open == {} and tap._ws == {}
