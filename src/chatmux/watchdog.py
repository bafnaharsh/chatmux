"""Detached helper: closes the shared browser after ``idle_timeout`` seconds of no use.

Started by whichever chatmux process launched Chrome; exits as soon as that Chrome
is gone or replaced, so at most one watchdog per browser is alive.
Usage: python -m chatmux.watchdog <chrome-pid>

It runs as its own detached process (browser._detached_popen) because the launching process is often
short-lived (a one-shot CLI call) while the browser is meant to stay warm for the next call. "Use" is
browser.json's ``last_used``, which every chatmux process refreshes via config.touch_browser_state().
The browser's identity is the pid in browser.json: a different pid means another browser replaced ours.
"""

from __future__ import annotations

import sys
import time

from . import config
from .browser import cdp_version, kill_pid
from .jobs import pid_alive

POLL_SECONDS = 15  # polling interval: the browser closes up to ~15s after idle_timeout elapses
# Consecutive failed /json/version probes after which a browser whose pid still looks alive counts as gone
# (~45s at POLL_SECONDS). A busy Chrome can miss one 1s probe; a pid that was reused would otherwise keep
# browser.json (and this watchdog) alive forever.
MAX_FAILED_PROBES = 3


def browser_gone(pid: int, answered: bool, failed: int) -> tuple[bool, int]:
    """One round's liveness decision: ``(gone, consecutive failed probes so far)``.

    ``answered`` is this round's CDP probe. A single failed probe is not proof: dropping browser.json for a
    Chrome that was only busy makes the next chatmux call launch a second Chrome on the same profile, which
    hands the launch over to the running one and exits ("Browser exited immediately"), and the surviving
    Chrome is left without a watchdog. So the browser is gone only when its pid is dead, or after
    MAX_FAILED_PROBES failed probes in a row.
    """
    if answered:
        return False, 0
    failed += 1
    return (not pid_alive(pid) or failed >= MAX_FAILED_PROBES), failed


def _forget(pid: int) -> None:
    # Only clear browser.json if it still describes our browser: another process may have launched a new
    # one meanwhile.
    current = config.browser_state()
    if current and current.get("pid") == pid:
        config.save_browser_state(None)


def _close_gracefully(port: int) -> bool:
    """Ask Chrome to quit over CDP (``Browser.close``), which lets it write the profile (cookies, logins)
    cleanly; a kill is the fallback. Playwright is imported here, only when a close is due."""
    try:
        from playwright.sync_api import sync_playwright

        with sync_playwright() as pw:
            browser = pw.chromium.connect_over_cdp(f"http://127.0.0.1:{port}")
            browser.new_browser_cdp_session().send("Browser.close")
        return True
    except Exception:
        return False


def main() -> None:
    pid = int(sys.argv[1])
    failed = 0
    while True:
        time.sleep(POLL_SECONDS)
        try:
            state = config.browser_state()
        except OSError:
            continue  # unreadable for longer than _read_json retries (Windows: being replaced): next round
        if not state or state.get("pid") != pid:
            return  # browser replaced or stopped by someone else
        gone, failed = browser_gone(pid, bool(cdp_version(state["port"])), failed)
        if gone:
            # browser.json is dropped so the next chatmux call launches a fresh browser.
            _forget(pid)
            return  # browser closed (e.g. by the user)
        if failed:
            continue  # not answering but still running (busy?): probe again next round
        # Settings are re-read every round: a changed idle_timeout applies without restarting the
        # watchdog, and 0 keeps the browser open (the watchdog keeps waiting until the browser is gone).
        try:
            timeout = config.load_settings().get("idle_timeout") or 0
        except OSError:
            continue
        if timeout and time.time() - state.get("last_used", state.get("started_at", 0)) > timeout:
            killed = False
            if not _close_gracefully(state["port"]):
                kill_pid(pid)
                killed = True
            # Give Chrome ~5s to release its port, then kill it (with its process tree on Windows).
            for _ in range(20):
                if not cdp_version(state["port"], timeout=0.3):
                    break
                time.sleep(0.25)
            else:
                if not killed:
                    kill_pid(pid)
            _forget(pid)
            return


if __name__ == "__main__":
    main()
