"""One shared, detached Chrome process that holds every provider session.

* Launched as a normal Chrome (not a Playwright-launched one) with a dedicated
  profile in ``~/.chatmux/chrome-profile`` and a local CDP port, so logins behave
  exactly like in your everyday browser and persist between runs.
* Any chatmux process (CLI, MCP server, HTTP server, job workers) attaches to the same
  running browser via ``~/.chatmux/browser.json`` (Playwright ``connect_over_cdp``)
  instead of starting its own.
* A tiny watchdog process closes the browser after ``idle_timeout`` seconds of
  no use, so nothing lingers in memory.
* "background" mode parks a real window off-screen (sites detect headless Chrome more
  often); "headless" has no window; "visible" is a normal window. Login and "open"
  windows are moved on-screen only while a human needs them.
* The "default" account of each provider uses the persistent profile. Other accounts
  get isolated browser contexts in the same Chrome, with their sessions saved to
  ``~/.chatmux/accounts/`` (see ``account_context``).

Closing this process's connection (``disconnect``) never closes Chrome; ``shutdown``
closes it for every process. On Linux, "background" and "visible" need a display.
"""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import time
import urllib.request
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, AsyncIterator

from filelock import FileLock
from playwright.async_api import Browser, BrowserContext, Page, Playwright, async_playwright

from . import config, diagnostics
from .errors import BrowserError
from .jobs import pid_alive

# Window position for hidden windows in "background" mode: far outside any monitor (the same coordinates
# Windows uses for minimized windows). The window stays a normal, un-minimized window.
OFFSCREEN = (-32000, -32000)


def find_browser(explicit: str = "") -> str | None:
    """Path of a Chromium-based browser: ``explicit`` (path or command name) if given, else the first known
    install location (Windows, macOS), else the first browser command on PATH (Linux and others).

    An explicit value that does not exist returns None; it does not fall back to auto-detection.
    """
    if explicit:
        return explicit if Path(explicit).exists() or shutil.which(explicit) else None
    candidates: list[str] = []
    if sys.platform == "win32":
        roots = [os.environ.get(k, "") for k in ("PROGRAMFILES", "PROGRAMFILES(X86)", "LOCALAPPDATA")]
        for root in filter(None, roots):
            candidates += [
                f"{root}/Google/Chrome/Application/chrome.exe",
                f"{root}/Microsoft/Edge/Application/msedge.exe",
                f"{root}/BraveSoftware/Brave-Browser/Application/brave.exe",
                f"{root}/Chromium/Application/chrome.exe",
            ]
    elif sys.platform == "darwin":
        for app in ("Google Chrome", "Microsoft Edge", "Brave Browser", "Chromium"):
            candidates.append(f"/Applications/{app}.app/Contents/MacOS/{app}")
    for path in candidates:
        if Path(path).exists():
            return path
    for name in ("google-chrome", "google-chrome-stable", "chromium", "chromium-browser",
                 "microsoft-edge", "brave-browser", "chrome", "msedge"):
        found = shutil.which(name)
        if found:
            return found
    return None


def cdp_version(port: int, timeout: float = 1.0) -> dict[str, Any] | None:
    """``/json/version`` of the CDP endpoint on ``port``, or None if nothing answers in time.

    This is the liveness check for the browser named in browser.json (here, in the watchdog, the CLI's
    status output, doctor and diagnostics).
    It only proves that *something* serves CDP on the port, not that it is the recorded pid.
    """
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/json/version", timeout=timeout) as r:
            return json.loads(r.read().decode())
    except Exception:
        return None


def _free_port() -> int:
    # Ask the OS for a free port, then release it for Chrome. Another process could grab it in between;
    # Chrome then never answers on it and _launch fails with its 30s timeout.
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _detached_popen(args: list[str]) -> subprocess.Popen:
    """Start a process that outlives the caller (Chrome, the watchdog).

    stdio goes to DEVNULL so the child never inherits the caller's pipes (``chatmux mcp`` talks MCP over
    stdout). Windows: no console, own process group (a Ctrl+C in the caller's console does not reach it),
    and breakaway from the caller's job object, so closing a terminal or an MCP host that kills its job does
    not kill the browser. POSIX: a new session, so the terminal's hangup/SIGINT does not reach it.
    """
    kwargs: dict[str, Any] = dict(stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    if sys.platform == "win32":
        flags = subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP
        breakaway = 0x01000000  # CREATE_BREAKAWAY_FROM_JOB: survive the parent's job object
        try:
            return subprocess.Popen(args, creationflags=flags | breakaway, **kwargs)
        except OSError:  # the job does not allow breakaway: start it inside the job after all
            return subprocess.Popen(args, creationflags=flags, **kwargs)
    return subprocess.Popen(args, start_new_session=True, **kwargs)


def kill_pid(pid: int) -> None:
    """Stop a process; never raises. Windows force-kills the whole tree (/T /F) so Chrome's renderer/GPU
    child processes go too; elsewhere SIGTERM is sent to the pid only."""
    try:
        if sys.platform == "win32":
            subprocess.run(
                ["taskkill", "/PID", str(pid), "/T", "/F"],
                capture_output=True,
                timeout=5,
            )
        else:
            os.kill(pid, signal.SIGTERM)
    except Exception:
        pass


async def _probe(port: int, timeout: float = 1.0) -> dict[str, Any] | None:
    """``cdp_version`` in a worker thread, so the HTTP round trip never blocks the event loop."""
    return await asyncio.to_thread(cdp_version, port, timeout)


async def _browser_answers(state: dict[str, Any]) -> bool:
    """Whether the browser recorded in browser.json (``state``) serves CDP.

    A busy Chrome can miss the 1s probe. While its pid is alive it gets a second, longer one: dropping
    browser.json for a running Chrome would make the next launch hand over to it and fail.
    """
    if await _probe(state["port"]):
        return True
    return pid_alive(state.get("pid")) and bool(await _probe(state["port"], timeout=5.0))


@asynccontextmanager
async def _browser_file_lock() -> AsyncIterator[None]:
    """Hold the cross-process ``browser.lock`` (attach, launch and shutdown of the shared Chrome).

    thread_local=False: the lock is acquired in a worker thread (to_thread, so the event loop does not
    block while another process launches) but released on the event-loop thread.
    """
    lock = FileLock(str(config.home() / "browser.lock"), thread_local=False)
    await asyncio.to_thread(lock.acquire, timeout=60)
    try:
        yield
    finally:
        lock.release()


class BrowserManager:
    """This process's handle on the shared browser (one per ChatMux client).

    Attaches lazily on first use and launches Chrome only when no live browser is recorded in browser.json.
    ``_lock`` serialises attach/launch/shutdown within this process; the ``browser.lock`` file lock does it
    across processes, so two processes starting at once never both launch Chrome on the same profile, and a
    shutdown never overlaps another process's attach or launch.
    """

    def __init__(self, settings: dict[str, Any] | None = None) -> None:
        self.settings = settings or config.load_settings()
        self._pw: Playwright | None = None
        self._browser: Browser | None = None
        self._context: BrowserContext | None = None
        self._lock = asyncio.Lock()
        self.mode: str | None = None  # mode of the browser we are attached to (may differ from settings)
        self.port: int | None = None
        # Bumps whenever we (re)connect or shut down; tabs from older generations are stale. The engine stores
        # the generation in each worker-tab slot and drops slots whose generation no longer matches.
        self.generation = 0
        # non-default accounts: isolated contexts inside the same Chrome process, keyed "provider:account"
        self._isolated: dict[str, BrowserContext] = {}
        # CDP browserContextId of each isolated context (None when it could not be determined)
        self._isolated_ids: dict[str, str | None] = {}

    @property
    def connected(self) -> bool:
        return bool(self._browser and self._browser.is_connected())

    async def context(self, need_window: bool = False) -> BrowserContext:
        """Return the shared browser context, attaching to or launching Chrome as needed.

        ``need_window`` guarantees a browser that can show a window (relaunches a
        headless one in background mode).

        The returned context is Chrome's default one (the persistent profile). If the browser died since
        the last call, this reattaches or relaunches and bumps ``generation``.
        """
        async with self._lock:
            if self.connected and not (need_window and self.mode == "headless"):
                assert self._context is not None
                return self._context
            async with _browser_file_lock():
                state = config.browser_state()
                if state and await _browser_answers(state):
                    if need_window and state.get("mode") == "headless":
                        # A headless browser cannot show a login window: close it (for every process;
                        # they reattach on their next call) and launch a windowed one below.
                        await self._connect(state["port"], state.get("mode"))
                        await self._shutdown_locked()
                    else:
                        if not self.connected:
                            await self._connect(state["port"], state.get("mode"))
                        assert self._context is not None
                        return self._context
                elif state:
                    config.save_browser_state(None)  # stale
                mode = self.settings.get("mode", "background")
                if need_window and mode == "headless":
                    mode = "background"
                port = await self._launch(mode)
                await self._connect(port, mode)
            assert self._context is not None
            return self._context

    async def _launch(self, mode: str) -> int:
        """Start Chrome detached, wait for its CDP port, record it in browser.json and start the watchdog.

        Called with ``browser.lock`` held. Waits up to 30s while Chrome starts, without blocking the event
        loop (the MCP and HTTP servers keep serving): the probes run in a worker thread.
        """
        exe = find_browser(self.settings.get("browser_path", ""))
        if not exe:
            raise BrowserError(
                "No Chromium-based browser found. Install Google Chrome or Microsoft Edge, "
                "or set browser_path in ~/.chatmux/settings.json (or CHATMUX_BROWSER)."
            )
        port = _free_port()
        # The dedicated --user-data-dir matters twice: recent Chrome refuses remote debugging on the default
        # profile, and a profile already used by a running Chrome would hand the launch over to that process.
        # The --disable-*background* flags and CalculateNativeWinOcclusion (Windows occlusion tracking) keep
        # an off-screen or covered window's tabs running at full speed (timers, rendering), so pages keep
        # working while nobody looks at them. The other disabled features cut prompts and background traffic.
        args = [
            exe,
            f"--remote-debugging-port={port}",
            "--remote-debugging-address=127.0.0.1",
            f"--user-data-dir={config.profile_dir()}",
            "--no-first-run",
            "--no-default-browser-check",
            "--disable-sync",
            "--mute-audio",
            "--hide-crash-restore-bubble",  # after a kill (watchdog/stop fallback) Chrome would offer a restore
            "--disable-background-timer-throttling",
            "--disable-backgrounding-occluded-windows",
            "--disable-renderer-backgrounding",
            "--disable-features=Translate,MediaRouter,CalculateNativeWinOcclusion,"
            "OptimizationGuideModelDownloading,AutofillServerCommunication",
            "--window-size=1280,900",
        ]
        if mode == "headless":
            args.append("--headless=new")
        elif mode == "background":
            args.append(f"--window-position={OFFSCREEN[0]},{OFFSCREEN[1]}")
        args.append("about:blank")
        proc = _detached_popen(args)
        deadline = time.monotonic() + 30
        delay = 0.1
        while time.monotonic() < deadline:
            if await _probe(port, timeout=0.5):
                break
            # An early exit usually means another Chrome already owns the profile (e.g. a browser.json that
            # was dropped while its Chrome kept running): the launch was handed over to it.
            if proc.poll() is not None:
                raise BrowserError(
                    f"Browser exited immediately (code {proc.returncode}). Is another instance "
                    f"using the profile {config.profile_dir()}? Try `chatmux stop`."
                )
            await asyncio.sleep(delay)
            delay = min(delay * 1.5, 0.25)
        else:
            await asyncio.to_thread(kill_pid, proc.pid)
            raise BrowserError("Browser did not open its debugging port within 30s.")
        now = time.time()
        config.save_browser_state(
            {"pid": proc.pid, "port": port, "mode": mode, "exe": exe, "started_at": now, "last_used": now}
        )
        self._spawn_watchdog(proc.pid)
        return port

    def _spawn_watchdog(self, pid: int) -> None:
        # Only the launching process starts one, so there is one watchdog per browser. Best effort: without
        # it the browser simply stays open until `chatmux stop`.
        if not self.settings.get("idle_timeout"):
            return
        try:
            _detached_popen([sys.executable, "-m", "chatmux.watchdog", str(pid)])
        except Exception:
            pass

    async def _connect(self, port: int, mode: str | None) -> None:
        """Attach Playwright to the Chrome on ``port`` (replacing any previous connection of this process)."""
        if self._pw is None:
            self._pw = await async_playwright().start()
        if self._browser:
            try:
                # For a connect_over_cdp browser, close() only disconnects (and closes the contexts this
                # connection created, i.e. isolated accounts); Chrome keeps running.
                await self._browser.close()
            except Exception:
                pass
        self._browser = await self._pw.chromium.connect_over_cdp(f"http://127.0.0.1:{port}")
        # contexts[0] is Chrome's default context: the persistent profile with the default accounts' logins.
        self._context = self._browser.contexts[0] if self._browser.contexts else await self._browser.new_context()
        self.port, self.mode = port, mode
        self._isolated.clear()
        self._isolated_ids.clear()
        self.generation += 1

    # -- accounts ----------------------------------------------------------------

    async def account_context(self, provider: str, account: str, need_window: bool = False) -> BrowserContext:
        """The browser context for ``provider:account``.

        "default" shares the persistent Chrome profile. Any other account gets an
        isolated context (own cookies/storage) restored from its saved session file.

        Isolated contexts are in-memory (incognito-like) and belong to this process's connection: they
        vanish on disconnect, reconnect or browser restart, so callers must ``save_account`` after a
        login or an answer to keep cookies the site refreshed.
        """
        base = await self.context(need_window=need_window)
        if account == config.DEFAULT_ACCOUNT:
            return base
        key = f"{provider}:{account}"
        ctx = self._isolated.get(key)
        if ctx is not None:
            return ctx
        assert self._browser is not None
        path = config.storage_state_path(provider, account)
        # Playwright does not expose a context's CDP browserContextId, which new_window needs to open a
        # positioned window in it. Diff the browser's context ids around the creation instead; if another
        # process created a context at the same moment the diff is ambiguous and the id stays None.
        bcdp = await self._browser.new_browser_cdp_session()
        try:
            before = set((await bcdp.send("Target.getBrowserContexts")).get("browserContextIds", []))
            ctx = await self._browser.new_context(
                # > 2 bytes: skip an empty or "{}" file
                storage_state=str(path) if path.exists() and path.stat().st_size > 2 else None,
                no_viewport=True,  # pages take the real window size instead of an emulated viewport
            )
            after = set((await bcdp.send("Target.getBrowserContexts")).get("browserContextIds", []))
        finally:
            try:
                await bcdp.detach()
            except Exception:
                pass
        new_ids = after - before
        self._isolated[key] = ctx
        self._isolated_ids[key] = new_ids.pop() if len(new_ids) == 1 else None
        return ctx

    async def save_account(self, provider: str, account: str) -> None:
        """Persist an isolated account's cookies/storage so it survives browser restarts.

        No-op for the default account or a context this process has not opened. Best effort: on failure the
        previously saved session stays in place.
        """
        ctx = self._isolated.get(f"{provider}:{account}")
        if ctx is None:
            return
        path = config.storage_state_path(provider, account)
        try:
            await ctx.storage_state(path=str(path), indexed_db=True)  # IndexedDB too, not only cookies/localStorage
        except Exception:
            try:  # e.g. an older Playwright without the indexed_db argument
                await ctx.storage_state(path=str(path))
            except OSError as exc:
                from . import diagnostics

                diagnostics.logger().warning("save_account %s:%s failed: %s", provider, account, exc)
            except Exception:
                pass

    async def drop_account(self, provider: str, account: str) -> None:
        """Close an isolated account's context (used by logout). The saved session file is not touched here:
        config.set_account_state(..., None) deletes it."""
        ctx = self._isolated.pop(f"{provider}:{account}", None)
        self._isolated_ids.pop(f"{provider}:{account}", None)
        if ctx is not None:
            try:
                await ctx.close()
            except Exception:
                pass

    # -- windows ---------------------------------------------------------------

    async def new_window(
        self, url: str, visible: bool = True, provider: str | None = None, account: str = config.DEFAULT_ACCOUNT
    ) -> Page:
        """Open ``url`` in a brand-new window (on-screen if ``visible``) for the given account.

        Worker tabs get hidden windows (off-screen in background mode); login/open windows are visible.
        Normally the window is created at its final position via ``Target.createTarget`` bounds and only
        then navigated, so a hidden window does not show up on screen. The plain ``new_page`` fallback
        (isolated context whose CDP id is unknown) can only move the window after it opened. A visible
        window relaunches a headless browser first (``need_window``).
        """
        if provider and account != config.DEFAULT_ACCOUNT:
            ctx = await self.account_context(provider, account, need_window=visible)
            ctx_id = self._isolated_ids.get(f"{provider}:{account}")
        else:
            ctx = await self.context(need_window=visible)
            ctx_id = None  # createTarget without browserContextId = the default context
        if ctx is not self._context and not ctx_id:  # couldn't resolve the CDP id: plain new page
            page = await ctx.new_page()
            await self._apply_visibility(page, visible)
            if url != "about:blank":
                await page.goto(url, wait_until="domcontentloaded")
            return page
        assert self._browser is not None
        params: dict[str, Any] = {"url": "about:blank", "newWindow": True}
        if ctx_id:
            params["browserContextId"] = ctx_id
        if self.mode != "headless":
            if visible:
                params.update(left=80, top=60, width=1200, height=860)
            else:
                params.update(left=OFFSCREEN[0], top=OFFSCREEN[1], width=1280, height=900)
        bcdp = await self._browser.new_browser_cdp_session()
        try:
            # Armed before createTarget so the new page's event cannot be missed.
            async with ctx.expect_page(timeout=15000) as info:
                try:
                    await bcdp.send("Target.createTarget", params)
                except Exception:  # older browsers: no bounds on createTarget
                    fallback = {"url": "about:blank", "newWindow": True}
                    if ctx_id:
                        fallback["browserContextId"] = ctx_id
                    await bcdp.send("Target.createTarget", fallback)
            page = await info.value
        finally:
            try:
                await bcdp.detach()
            except Exception:
                pass
        await self._apply_visibility(page, visible)
        if url != "about:blank":
            await page.goto(url, wait_until="domcontentloaded")
        return page

    async def _apply_visibility(self, page: Page, visible: bool) -> None:
        if self.mode == "headless":
            return
        if visible:
            await self.show_window(page)
        elif self.mode == "background":
            await self.hide_window(page)

    async def _set_window_bounds(self, page: Page, bounds_list: list[dict[str, Any]]) -> None:
        cdp = None
        try:
            cdp = await page.context.new_cdp_session(page)
            win = await cdp.send("Browser.getWindowForTarget")
            wid = win["windowId"]
            for bounds in bounds_list:
                await cdp.send("Browser.setWindowBounds", {"windowId": wid, "bounds": bounds})
        except Exception:
            pass
        finally:
            if cdp is not None:
                try:
                    await cdp.detach()
                except Exception:
                    pass

    async def show_window(self, page: Page, width: int = 1200, height: int = 860) -> None:
        """Bring the page's window on-screen and to the front (for a human: login, captcha, `chatmux open`).

        Best effort: CDP errors are ignored (e.g. headless has no window).
        """
        # A minimized/maximized window must be restored to "normal" before CDP lets it be moved or resized.
        await self._set_window_bounds(page, [
            {"windowState": "normal"},
            {"left": 80, "top": 60, "width": width, "height": height},
        ])
        await page.bring_to_front()

    async def hide_window(self, page: Page) -> None:
        """Park the page's window off-screen again (background mode only; a no-op otherwise). Best effort."""
        if self.mode != "background":
            return
        await self._set_window_bounds(page, [{"left": OFFSCREEN[0], "top": OFFSCREEN[1]}])

    # -- shutdown --------------------------------------------------------------

    async def shutdown(self) -> None:
        """Close the shared browser for every process.

        Attaches first if needed, so Chrome can be asked to quit cleanly over CDP rather than killed.
        Holds this process's lock and the cross-process ``browser.lock``, so it never races another
        process's ``context()`` (which could otherwise attach to, or launch next to, a closing browser).
        """
        async with self._lock, _browser_file_lock():
            state = config.browser_state()
            if not self.connected and state and await _probe(state["port"]):
                await self._connect(state["port"], state.get("mode"))
            await self._shutdown_locked()

    async def _shutdown_locked(self) -> None:
        # Caller holds _lock and browser.lock. Graceful Browser.close, then ~5s for the port to go quiet, then
        # kill the recorded pid; browser.json is removed either way. Other processes notice on their next call.
        state = config.browser_state()
        if self._browser and self._browser.is_connected():
            bcdp = None
            try:
                bcdp = await self._browser.new_browser_cdp_session()
                await bcdp.send("Browser.close")
            except Exception:
                pass
            finally:
                if bcdp is not None:
                    try:
                        await bcdp.detach()
                    except Exception:
                        pass
        if state:
            delay = 0.1
            for _ in range(20):
                if not await _probe(state["port"], timeout=0.3):
                    break
                await asyncio.sleep(delay)
                delay = min(delay * 1.5, 0.25)
            else:
                await asyncio.to_thread(kill_pid, state["pid"])
            config.save_browser_state(None)
        self._browser = None
        self._context = None
        self.mode = None
        self.port = None
        self._isolated.clear()
        self._isolated_ids.clear()
        self.generation += 1

    async def disconnect(self) -> None:
        """Detach this process; the browser keeps running for other processes / the next call.

        Also closes this process's isolated account contexts (they belong to the connection): save them
        with ``save_account`` first, as ChatMux.close does. Stops Playwright; a later ``context()`` starts it again.
        """
        self._isolated.clear()
        self._isolated_ids.clear()
        if self._browser:
            try:
                await self._browser.close()
            except Exception:
                pass
        self._browser = None
        self._context = None
        self.mode = None
        self.port = None
        if self._pw:
            try:
                await self._pw.stop()
            except Exception:
                pass
            self._pw = None
