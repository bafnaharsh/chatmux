"""The engine (client.py): slots, account locks, prewarm, logout, recover and diagnostics paths.

All offline: ChatMux is built without a browser (BrowserManager attaches lazily) and every call that would
reach Chrome goes to a fake page, tap, context or provider. ``no_browser`` makes any slip fail loudly.
"""

from __future__ import annotations

import asyncio
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path

import pytest

from chatmux import client, config, diagnostics
from chatmux.browser import BrowserManager
from chatmux.client import ChatMux, _Slot
from chatmux.errors import BrowserError, ResponseError
from chatmux.providers import Provider, StreamParser, get_provider
from chatmux.tap import NetworkTap
from chatmux.types import AskOptions, ChatResult, StreamEvent

# -- fakes ------------------------------------------------------------------------------------


class FakePage:
    def __init__(self, url: str = "about:blank", redirect: dict[str, str] | None = None) -> None:
        self.url = url
        self.closed = False
        self.gotos: list[str] = []
        self.redirect = redirect or {}  # requested URL -> where the site lands
        self.gate: asyncio.Event | None = None  # when set, goto waits for it (a slow navigation)

    def is_closed(self) -> bool:
        return self.closed

    async def close(self) -> None:
        self.closed = True

    async def goto(self, url: str, **_kw) -> None:
        self.gotos.append(url)
        if self.gate is not None:
            await self.gate.wait()
        self.url = self.redirect.get(url, url)


class FakeTap:
    def __init__(self, page: FakePage | None = None) -> None:
        self.page = page
        self.attached = False
        self.detached = 0

    async def attach(self, block_resources: bool = False) -> None:
        self.attached = True

    async def detach(self) -> None:
        self.detached += 1


class FakeCDP:
    def __init__(self, fail: bool = False) -> None:
        self.sent: list[tuple[str, dict]] = []
        self.detached = False
        self.fail = fail

    async def send(self, method: str, params: dict | None = None) -> None:
        if self.fail:
            raise RuntimeError("CDP went away")
        self.sent.append((method, params or {}))

    async def detach(self) -> None:
        self.detached = True


class FakeContext:
    def __init__(self, cdp: FakeCDP | None = None) -> None:
        self.new_pages: list[FakePage] = []
        self.cdp = cdp or FakeCDP()

    async def clear_cookies(self, **_kw) -> None:
        pass

    async def new_page(self) -> FakePage:
        page = FakePage()
        self.new_pages.append(page)
        return page

    async def new_cdp_session(self, page: FakePage) -> FakeCDP:
        return self.cdp


class NullParser(StreamParser):
    """Decodes nothing: every stream is "not recognised"."""

    def feed(self, text: str) -> None:
        pass

    def snapshot(self) -> tuple[str, str]:
        return "", ""


class FakeProv(Provider):
    name = "fake"
    title = "Fake"
    home_url = "https://fake.test/"
    login_url = "https://fake.test/login"
    hosts = ("fake.test",)
    cookie_domain_regex = r"(^|\.)fake\.test$"
    origins = ("https://fake.test",)
    supports_anonymous = True
    stream_pattern = r"/api/answer"
    conversation_url_template = "https://fake.test/c/{id}"
    conversation_url_regex = r"fake\.test/c/([\w-]+)"

    def __init__(self) -> None:
        self.answer = ""  # what the page shows as the last answer
        self.during_check = None  # called inside check_login, to look at the locks

    def new_chat_url(self, opts: AskOptions) -> str:  # like ChatGPT: options go in the query
        return self.home_url + (f"?model={opts.model}" if opts.model else "")

    async def wait_ready(self, page, timeout: float = 45):
        return object()

    async def check_login(self, page) -> bool | None:
        if self.during_check:
            self.during_check()
        return True

    async def last_assistant_text(self, page) -> str:
        return self.answer

    async def is_generating(self, page) -> bool:
        return False

    async def collect_media(self, page) -> list:
        return []

    async def detect_limit(self, page):
        return None

    async def submit(self, page, prompt: str, composer) -> None:
        pass

    async def continue_flow(self, page, opts, phase: int):
        return None

    def make_parser(self) -> StreamParser:
        return NullParser()


# -- fixtures and helpers ---------------------------------------------------------------------


@pytest.fixture(autouse=True)
def no_browser(monkeypatch):
    """Any attempt to reach Chrome fails the test."""

    async def refuse(*_a, **_k):
        raise AssertionError("a test tried to use the real browser")

    def refuse_launch(*_a, **_k):
        raise AssertionError("a test tried to launch Chrome")

    for name in ("context", "account_context", "new_window", "shutdown", "disconnect", "save_account",
                 "drop_account", "_connect"):
        monkeypatch.setattr(BrowserManager, name, refuse)
    monkeypatch.setattr(BrowserManager, "_launch", refuse_launch)


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("CHATMUX_HOME", str(tmp_path / "home"))
    return tmp_path / "home"


@pytest.fixture
def llm(home):
    settings = dict(config.DEFAULT_SETTINGS)
    settings.update(prewarm=False, diagnostics="off")
    return ChatMux(settings=settings)


@pytest.fixture
def prov(monkeypatch):
    p = FakeProv()
    real = client.get_provider
    monkeypatch.setattr(client, "get_provider", lambda name: p if name == "fake" else real(name))
    return p


def make_slot(prov: Provider, page: FakePage | None = None, account: str = "default") -> _Slot:
    page = page or FakePage(prov.home_url)
    return _Slot(prov, account, page, FakeTap(page), 0)  # type: ignore[arg-type]


def slot_with_prewarm(prov: Provider, account: str = "default") -> _Slot:
    """A slot with a spare tab whose prewarm is still running (never finishes by itself)."""
    slot = make_slot(prov, account=account)
    slot.spare = FakePage(prov.home_url)  # type: ignore[assignment]
    slot.spare_tap = FakeTap(slot.spare)  # type: ignore[assignment]
    slot.pending = asyncio.ensure_future(asyncio.Event().wait())
    return slot


def use_slot(llm: ChatMux, monkeypatch, slot: _Slot) -> None:
    async def fake_slot(_prov, _account):
        return slot

    monkeypatch.setattr(llm, "_slot", fake_slot)


def lock_path(account: str = "default") -> Path:
    return config.locks_dir() / f"fake.{account}.lock"


# (the lock object is kept in a variable: a collected FileLock releases its lock)
_LOCKER = "import sys; from filelock import FileLock; lk = FileLock(sys.argv[1]); lk.acquire(timeout=10); " \
          "print('locked', flush=True); sys.stdin.read()"
_TRY_LOCK = "import sys; from filelock import FileLock, Timeout\nlk = FileLock(sys.argv[1])\ntry:\n" \
            "    lk.acquire(timeout=0)\n    print('free')\nexcept Timeout:\n    print('busy')"


@contextmanager
def held_by_other_process(path: Path):
    """Another process holds the account's lock file for the duration of the block."""
    proc = subprocess.Popen([sys.executable, "-c", _LOCKER, str(path)], stdin=subprocess.PIPE,
                            stdout=subprocess.PIPE, text=True)
    try:
        assert proc.stdout is not None and proc.stdout.readline().strip() == "locked"
        yield
    finally:
        assert proc.stdin is not None
        proc.stdin.close()
        proc.wait(10)


def other_process_can_lock(path: Path) -> bool:
    out = subprocess.run([sys.executable, "-c", _TRY_LOCK, str(path)], capture_output=True, text=True, timeout=30)
    return out.stdout.strip() == "free"


# -- construction -----------------------------------------------------------------------------


def test_client_constructs_without_starting_a_browser(home):
    llm = ChatMux(settings=dict(config.DEFAULT_SETTINGS))
    assert llm.browser._browser is None and llm.browser._pw is None
    assert not llm.browser.connected and llm.browser.generation == 0
    assert llm._slots == {}


# -- issue 1: one way to drop a slot ----------------------------------------------------------


async def test_shutdown_browser_cancels_prewarm_and_detaches_taps(llm, prov, monkeypatch):
    slot = slot_with_prewarm(prov)
    llm._slots["fake:default"] = slot
    shut: list[bool] = []

    async def shutdown():
        shut.append(True)

    monkeypatch.setattr(llm.browser, "shutdown", shutdown)
    await llm.shutdown_browser()
    assert slot.pending.cancelled()
    assert slot.tap.detached == 1 and slot.spare_tap.detached == 1
    assert llm._slots == {} and shut == [True]


async def test_close_cancels_prewarm_and_detaches_taps(llm, prov, monkeypatch):
    slot = slot_with_prewarm(prov, account="work")
    llm._slots["fake:work"] = slot
    saved: list[tuple[str, str]] = []

    async def save_account(p, a):
        saved.append((p, a))

    async def disconnect():
        pass

    monkeypatch.setattr(llm.browser, "save_account", save_account)
    monkeypatch.setattr(llm.browser, "disconnect", disconnect)
    await llm.close()
    assert slot.pending.cancelled()
    assert slot.tap.detached == 1 and slot.spare_tap.detached == 1
    assert saved == [("fake", "work")] and llm._slots == {}


async def test_logout_drops_the_whole_slot(llm, prov, monkeypatch):
    config.set_account_state("fake", "work", "login")
    slot = slot_with_prewarm(prov, account="work")
    llm._slots["fake:work"] = slot
    dropped: list[tuple[str, str]] = []

    async def drop_account(p, a):
        dropped.append((p, a))

    monkeypatch.setattr(llm.browser, "drop_account", drop_account)
    await llm.logout("fake:work")
    assert slot.pending.cancelled()
    assert slot.tap.detached == 1 and slot.spare_tap.detached == 1
    assert "fake:work" not in llm._slots and dropped == [("fake", "work")]
    assert config.account_state("fake", "work") is None


# -- issue 2: logout of the default account closes its temporary tab -------------------------


@pytest.mark.parametrize("cdp_fails", [False, True])
async def test_logout_default_closes_its_temporary_tab(llm, prov, monkeypatch, cdp_fails):
    config.set_account_state("fake", "default", "anonymous")
    ctx = FakeContext(FakeCDP(fail=cdp_fails))

    async def context(need_window: bool = False):
        return ctx

    monkeypatch.setattr(llm.browser, "context", context)
    if cdp_fails:
        with pytest.raises(RuntimeError):
            await llm.logout("fake")
    else:
        await llm.logout("fake")
        assert ctx.cdp.sent == [("Storage.clearDataForOrigin", {"origin": "https://fake.test", "storageTypes": "all"})]
        assert config.account_state("fake", "default") is None
    assert len(ctx.new_pages) == 1 and ctx.new_pages[0].closed  # closed even when clearing failed
    assert ctx.cdp.detached


async def test_logout_default_reuses_the_working_tab_and_keeps_it(llm, prov, monkeypatch):
    config.set_account_state("fake", "default", "anonymous")
    slot = make_slot(prov)
    llm._slots["fake:default"] = slot
    ctx = FakeContext()

    async def context(need_window: bool = False):
        return ctx

    monkeypatch.setattr(llm.browser, "context", context)
    await llm.logout("fake")
    assert ctx.new_pages == []  # no temporary tab needed
    assert not slot.page.closed and slot.page.url == "about:blank"
    assert slot.tap.detached == 1


# -- issue 3: a spare that can never match is not waited for ---------------------------------


async def test_use_spare_does_not_wait_when_the_url_cannot_match(llm, prov):
    slot = make_slot(prov)
    slot.spare = FakePage(prov.home_url)  # type: ignore[assignment]
    slot.spare_tap = FakeTap(slot.spare)  # type: ignore[assignment]
    gate = asyncio.Event()
    slot.pending = asyncio.ensure_future(gate.wait())  # a prewarm that would take long
    before = slot.page
    loop = asyncio.get_running_loop()
    t0 = loop.time()
    await asyncio.wait_for(llm._use_spare(slot, prov.new_chat_url(AskOptions(model="gpt-x"))), 5)
    assert loop.time() - t0 < 1  # returned at once, not after the 20s wait
    assert slot.page is before and not slot.pending.done()  # no swap; the prewarm keeps going
    gate.set()
    await slot.pending


async def test_use_spare_waits_for_a_matching_prewarm_and_swaps(llm, prov):
    slot = make_slot(prov, FakePage("https://fake.test/c/abc"))
    spare = FakePage(prov.home_url)
    slot.spare, slot.spare_tap = spare, FakeTap(spare)  # type: ignore[assignment]
    old_page, old_tap, spare_tap = slot.page, slot.tap, slot.spare_tap

    async def finish():
        await asyncio.sleep(0.05)
        slot.spare_fresh = True

    slot.pending = asyncio.ensure_future(finish())
    await llm._use_spare(slot, prov.new_chat_url(AskOptions()))
    assert slot.page is spare and slot.tap is spare_tap
    assert slot.spare is old_page and slot.spare_tap is old_tap


# -- issue 4: the tap of a closed spare is detached -------------------------------------------


async def test_prewarm_detaches_the_tap_of_a_closed_spare(llm, prov, monkeypatch):
    monkeypatch.setattr(client, "NetworkTap", FakeTap)
    new_page = FakePage()

    async def free_page(_p, _a):
        return new_page

    monkeypatch.setattr(llm, "_free_page", free_page)
    slot = make_slot(prov)
    old_spare = FakePage(prov.home_url)
    old_spare.closed = True
    old_tap = FakeTap(old_spare)
    slot.spare, slot.spare_tap = old_spare, old_tap  # type: ignore[assignment]
    await llm._prewarm(slot)
    assert old_tap.detached == 1
    assert slot.spare is new_page and slot.spare_tap is not old_tap and slot.spare_tap.attached
    assert new_page.gotos == [prov.home_url] and slot.spare_fresh


# -- issue 5: the prewarm holds the account's file lock while it navigates --------------------


async def test_prewarm_is_skipped_while_another_process_holds_the_account(llm, prov):
    slot = make_slot(prov)
    spare = FakePage(prov.home_url)
    slot.spare, slot.spare_tap = spare, FakeTap(spare)  # type: ignore[assignment]
    with held_by_other_process(lock_path()):
        await asyncio.wait_for(llm._prewarm(slot), 5)  # skipped at once, not waited for
    assert spare.gotos == [] and not slot.spare_fresh
    assert not llm._file_lock(prov, "default").is_locked


async def test_prewarm_keeps_the_account_locked_until_its_navigation_ends(llm, prov):
    slot = make_slot(prov)
    spare = FakePage(prov.home_url)
    spare.gate = asyncio.Event()
    slot.spare, slot.spare_tap = spare, FakeTap(spare)  # type: ignore[assignment]
    account, lock, flock = await llm._acquire(prov, ["default"])  # the ask that starts the prewarm
    task = asyncio.ensure_future(llm._prewarm(slot))
    await asyncio.sleep(0.05)
    assert spare.gotos == [prov.home_url]  # it nests inside the ask's own lock instead of skipping
    flock.release()
    lock.release()  # the ask ends while the spare still loads
    assert not other_process_can_lock(lock_path())
    # an ask of this process is never blocked by its own prewarm
    _, lock2, flock2 = await asyncio.wait_for(llm._acquire(prov, ["default"]), 2)
    flock2.release()
    lock2.release()
    spare.gate.set()
    await task
    assert slot.spare_fresh
    assert other_process_can_lock(lock_path())


# -- issue 6: check_login takes the account locks ---------------------------------------------


async def test_check_login_holds_the_account_locks(llm, prov, monkeypatch):
    config.set_account_state("fake", "default", "login")
    use_slot(llm, monkeypatch, make_slot(prov))
    seen: dict[str, bool] = {}

    def during():
        seen["asyncio"] = llm._locks["fake:default"].locked()
        seen["file"] = llm._file_lock(prov, "default").is_locked

    prov.during_check = during
    assert await llm.check_login("fake") is True
    assert seen == {"asyncio": True, "file": True}
    assert not llm._locks["fake:default"].locked() and not llm._file_lock(prov, "default").is_locked


async def test_check_login_waits_for_a_busy_account_and_releases_on_error(llm, prov, monkeypatch):
    config.set_account_state("fake", "default", "login")
    _, lock, flock = await llm._acquire(prov, ["default"])  # an ask is using the account
    use_slot(llm, monkeypatch, make_slot(prov))
    task = asyncio.ensure_future(llm.check_login("fake"))
    await asyncio.sleep(0.6)
    assert not task.done()
    flock.release()
    lock.release()
    assert await asyncio.wait_for(task, 5) is True

    async def broken_slot(_p, _a):
        raise BrowserError("browser gone")

    monkeypatch.setattr(llm, "_slot", broken_slot)
    with pytest.raises(BrowserError):
        await llm.check_login("fake")
    assert not llm._locks["fake:default"].locked() and not llm._file_lock(prov, "default").is_locked


# -- issue 7: recover checks that the conversation reopened -----------------------------------


async def test_recover_raises_could_not_reopen_on_a_redirect(llm, prov, monkeypatch):
    config.set_account_state("fake", "default", "anonymous")
    page = FakePage(prov.home_url, redirect={"https://fake.test/c/abc": prov.home_url})
    use_slot(llm, monkeypatch, make_slot(prov, page))
    prov.answer = "an answer from another chat"
    with pytest.raises(ResponseError, match="could not reopen conversation abc") as ei:
        await llm.recover("fake", "abc", wait=0)
    assert ei.value.conversation_id is None
    assert diagnostics.classify(ei.value, prov, {})[0] == "conversation_reopen"
    assert not llm._locks["fake:default"].locked()


async def test_recover_reads_the_reopened_conversation(llm, prov, monkeypatch):
    config.set_account_state("fake", "default", "login")
    page = FakePage(prov.home_url)
    use_slot(llm, monkeypatch, make_slot(prov, page))
    prov.answer = "the finished answer"
    r = await llm.recover("fake", "abc", wait=0)
    assert page.gotos == ["https://fake.test/c/abc"]
    assert r.text == "the finished answer" and r.conversation_id == "abc" and r.source == "dom"


# -- issue 8: the undecodable-stream error counts characters ----------------------------------


async def test_undecodable_stream_error_counts_chars(llm, prov, monkeypatch):
    page = FakePage(prov.home_url)  # a fresh new chat: no navigation needed
    slot = _Slot(prov, "default", page, NetworkTap(page), 0)  # type: ignore[arg-type]
    use_slot(llm, monkeypatch, slot)

    async def started(_prov, _page, cap, *_a):
        cap._bind("r1", "https://fake.test/api/answer", None)
        cap._push_text("garbage")
        cap._finish()
        return True

    monkeypatch.setattr(llm, "_wait_started", started)
    tl = diagnostics.Timeline("ask")
    with pytest.raises(ResponseError) as ei:
        async for _ in llm._run_inner(prov, "default", {"mode": "anonymous"}, "hi", None, True, AskOptions(), (), tl):
            pass
    msg = str(ei.value)
    assert "could not decode" in msg and "7 chars" in msg and "bytes" not in msg
    assert diagnostics.classify(ei.value, prov, {})[0] == "format_changed"


# -- issue 9: WebSocket providers reload an adopted tab before the first ask ------------------


@pytest.mark.parametrize("name, url, dirty", [
    ("copilot", "https://copilot.microsoft.com/", True),  # ws site, tab adopted already loaded
    ("copilot", "about:blank", False),  # new window: its sockets open under the tap
    ("chatgpt", "https://chatgpt.com/", False),  # not a ws site
])
async def test_ws_slot_on_an_adopted_tab_navigates_before_the_first_ask(llm, monkeypatch, name, url, dirty):
    monkeypatch.setattr(client, "NetworkTap", FakeTap)
    page = FakePage(url)

    async def free_page(_p, _a):
        return page

    monkeypatch.setattr(llm, "_free_page", free_page)
    p = get_provider(name)
    slot = await llm._slot(p, "default")
    assert slot.page is page and slot.dirty is dirty
    if dirty:  # a new-chat ask will navigate (reopening the sockets under the tap)
        assert not await llm._is_fresh(slot, p.new_chat_url(AskOptions()))


# -- issue 10: bundles of successful asks are always reported in meta ------------------------


@pytest.mark.parametrize("setting, source, saved, warned", [
    ("always", "network", True, False),  # diagnostics=always: path in meta, no warning
    ("on", "dom", True, True),  # drift: path in meta plus the warning
    ("on", "network", False, False),  # nothing to save
])
async def test_run_puts_the_bundle_path_of_a_successful_ask_in_meta(
    llm, prov, monkeypatch, tmp_path, setting, source, saved, warned
):
    llm.settings["diagnostics"] = setting

    async def inner(*_a, **_k):
        yield StreamEvent("done", result=ChatResult(provider="fake", text="hi", source=source))

    monkeypatch.setattr(llm, "_run_inner", inner)
    bundle = tmp_path / "bundle"

    async def save_bundle(*_a, **_k):
        return bundle

    monkeypatch.setattr(diagnostics, "save_bundle", save_bundle)
    events = [ev async for ev in llm._run(prov, "default", {}, "hi", None, True, AskOptions())]
    r = events[-1].result
    assert r.meta.get("diagnostics") == (str(bundle) if saved else None)
    assert any("Diagnostics saved" in w for w in r.warnings) is warned


async def test_record_failure_followup_not_logged_in_marks_needs_login(llm, prov):
    from chatmux.errors import NotLoggedIn

    config.set_account_state("fake", "default", "login")
    state = config.account_state("fake", "default")
    llm._record_failure(prov, "default", state, ResponseError("fake could not reopen conversation abc"), True)
    assert not (config.account_state("fake", "default").get("health") or {}).get("needs_login")

    llm._record_failure(prov, "default", state, NotLoggedIn("fake:default", "expired"), True)
    assert config.account_state("fake", "default")["health"]["needs_login"] is True


async def test_wait_started_waits_for_composer_to_clear(llm, prov, monkeypatch):
    from chatmux.tap import StreamCapture

    class _Composer:
        def __init__(self) -> None:
            self.text = "hello"
            self.focused = 0

        async def focus(self) -> None:
            self.focused += 1

    class _Keyboard:
        def __init__(self, comp: _Composer) -> None:
            self.comp = comp
            self.presses: list[str] = []

        async def press(self, key: str) -> None:
            self.presses.append(key)
            self.comp.text = ""

    comp = _Composer()
    page = FakePage(prov.home_url)
    page.keyboard = _Keyboard(comp)  # type: ignore[attr-defined]
    monkeypatch.setattr(prov, "composer_text", lambda _c: asyncio.sleep(0, result=comp.text))
    monkeypatch.setattr(prov, "click_send", lambda _p: asyncio.sleep(0, result=False))
    monkeypatch.setattr(prov, "is_generating", lambda _p: asyncio.sleep(0, result=False))
    monkeypatch.setattr(prov, "last_assistant_text", lambda _p: asyncio.sleep(0, result=""))
    llm.settings["send_timeout"] = 5
    cap = StreamCapture(r"/api/answer", "POST", "single")
    cap._bind("r1", "https://fake.test/api/answer", None)
    started = await llm._wait_started(prov, page, cap, comp, "hello", "")
    assert started is True
    assert page.keyboard.presses == ["Enter"]


async def test_capture_detaches_cdp_and_closes_page(llm, prov, monkeypatch, tmp_path):
    cdp = FakeCDP()
    cdp.on = lambda *_a, **_k: None  # type: ignore[attr-defined]
    page = FakePage(prov.home_url)
    page.context = FakeContext(cdp)  # type: ignore[attr-defined]

    async def new_window(*_a, **_k):
        return page

    monkeypatch.setattr(llm.browser, "new_window", new_window)
    done = asyncio.get_running_loop().create_future()
    done.set_result(None)
    out = tmp_path / "cap.jsonl"
    count = await llm.capture("fake", out, done)
    assert count == 0 and cdp.detached and page.closed


async def test_login_account_on_anonymous_provider_fails_fast_when_logged_out(llm, prov, monkeypatch):
    from chatmux.errors import NotLoggedIn

    prov.supports_anonymous = True
    config.set_account_state("fake", "default", "login")
    use_slot(llm, monkeypatch, make_slot(prov))
    monkeypatch.setattr(prov, "check_login", lambda _p: asyncio.sleep(0, result=False))
    submitted = []
    monkeypatch.setattr(prov, "submit", lambda *_a: submitted.append(True))
    with pytest.raises(NotLoggedIn):
        await llm.ask("fake", "hi")
    assert submitted == []


async def test_option_redirect_off_host_raises_not_logged_in(llm, prov, monkeypatch):
    from chatmux.errors import NotLoggedIn

    prov.hosts = ("fake.test",)
    config.set_account_state("fake", "default", "anonymous")
    slot = make_slot(prov)
    use_slot(llm, monkeypatch, slot)

    async def fake_apply(page, _opts, _w):
        page.url = "https://accounts.example.com/signin"
        return None

    monkeypatch.setattr(prov, "apply_options", fake_apply)
    with pytest.raises(NotLoggedIn, match="requires a login for this option"):
        await llm.ask("fake", "logo", mode="image")
