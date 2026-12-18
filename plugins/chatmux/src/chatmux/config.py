"""Paths, user settings and per-provider setup state.

Everything lives under ``~/.chatmux`` (override with the ``CHATMUX_HOME`` env var):

    chrome-profile/   dedicated Chrome profile that holds your provider logins
    settings.json     optional user settings (see DEFAULT_SETTINGS)
    accounts.json     which provider accounts are set up, each as "login" or "anonymous"
    accounts/         saved sessions of non-default accounts (isolated browser contexts)
    conversations.json which account owns each conversation id
    history/          conversation transcripts for provider handoff (history.py)
    options.json      the user's menu-label overrides (catalog.py; `chatmux options <p> --set`)
    catalog/          menu entries seen per provider and account, with a change log (catalog.py)
    media/            downloaded generated images / videos
    jobs/             background jobs (one JSON file + log each)
    tmp/              bundles of attached files
    diagnostics/      failure bundles and doctor reports (`chatmux report`)
    logs/             chatmux.log
    browser.json      the running background browser (pid, CDP port, mode, last use)
    locks/            cross-process locks, one per account tab

Several chatmux processes (CLI, MCP server, HTTP server, job workers) share these files, so JSON is written
atomically (tmp file + ``os.replace``) and accounts.json and conversations.json are read-modify-written under a
file lock. The path helpers create their directory on every call, so callers never need to.
"""

from __future__ import annotations

import json
import os
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

from filelock import FileLock

from . import health as _health

DEFAULT_SETTINGS: dict[str, Any] = {
    # Path to a Chromium-based browser. Empty = auto-detect Chrome, Edge, Brave, Chromium.
    "browser_path": "",
    # "background": real browser window parked off-screen (most compatible, default)
    # "headless":   no window at all (lowest overhead, some sites block it)
    # "visible":    normal on-screen window (debugging)
    "mode": "background",
    # Seconds without use before the idle watchdog (watchdog.py) closes the shared browser. 0 = never
    # (no watchdog is started for a browser launched while it is 0). "Use" = browser.json's last_used.
    "idle_timeout": 600,
    # Max seconds to wait for a full answer (x6 for research/video modes), and max seconds of silence
    # mid-stream while the page no longer shows the answer generating.
    "response_timeout": 600,
    "stall_timeout": 180,
    # Seconds to wait for the provider to start streaming after we hit send.
    "send_timeout": 30,
    # Block images/fonts/media in worker tabs to save memory and bandwidth (tap.BLOCKED_RESOURCE_PATTERNS;
    # lifted for the duration of image/video asks so generated media can load).
    "block_resources": True,
    # Keep a second tab per account with a fresh chat loaded (it loads while the current answer
    # streams), so the next new-chat ask skips the page load.
    "prewarm": True,
    # How a bare "provider" target picks among its accounts:
    # "round-robin" (least recently used), "fill-first" (default account until it's out), "least-used" (today).
    "routing": "round-robin",
    # Attached text files up to this many characters in total go inline in the prompt
    # (works everywhere, even logged out); bigger sets are bundled into one uploaded file.
    "inline_files_max_chars": 60000,
    # Diagnostics bundles (screenshot, DOM, network log, timeline) in ~/.chatmux/diagnostics:
    # "on" = failures and adapter drift, "always" = every ask, "off".
    "diagnostics": "on",
    # Keep a local transcript of each conversation (~/.chatmux/history, see history.py). Needed to continue a
    # conversation on another provider/account (handoff); not kept for temporary asks.
    "history": True,
    # Max characters of the first message of a handoff (the transcript + the new prompt; the new prompt is
    # never cut, older messages are left out first).
    "handoff_max_chars": 60000,
}


def home() -> Path:
    """The state directory. CHATMUX_HOME is read on every call, so tests and live experiments can point it
    at a scratch folder without touching the user's real logins."""
    p = Path(os.environ.get("CHATMUX_HOME") or Path.home() / ".chatmux")
    p.mkdir(parents=True, exist_ok=True)
    return p


def profile_dir() -> Path:
    p = home() / "chrome-profile"
    p.mkdir(parents=True, exist_ok=True)
    return p


def locks_dir() -> Path:
    """Per-account lock files (``<provider>.<account>.lock``): client._acquire holds one while it uses that
    account's tab, so two processes never drive the same account at once."""
    p = home() / "locks"
    p.mkdir(parents=True, exist_ok=True)
    return p


def read_json(path: Path, default: Any) -> Any:
    """Missing or corrupt file -> ``default``.

    A PermissionError (Windows: a writer is replacing the file right now) is retried for ~0.75s and then
    propagates, like any other OS error: returning ``default`` would let a read-modify-write wipe the file.
    """
    for i in range(6):
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (FileNotFoundError, json.JSONDecodeError, UnicodeDecodeError):
            return default
        except PermissionError:
            if i == 5:
                raise
            time.sleep(0.05 * (i + 1))


def write_json(path: Path, data: Any) -> None:
    """Atomic replace, so a concurrent reader sees the old or the new file, never half of one.

    The tmp name is unique per process and thread, so concurrent writers never clobber each other's tmp
    file; without a lock, the last writer still wins. On Windows ``os.replace`` fails with PermissionError
    while another process has the target open: retried for ~2.75s, like the job status writer (jobs._write).
    """
    tmp = path.with_name(f"{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    try:
        for i in range(10):
            try:
                os.replace(tmp, path)
                return
            except PermissionError:  # Windows: a reader has the file open
                time.sleep(0.05 * (i + 1))
        os.replace(tmp, path)  # last try: let the error propagate
    except BaseException:
        try:  # don't leave the per-process tmp file behind
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise


_read_json = read_json
_write_json = write_json


def load_settings() -> dict[str, Any]:
    """Effective settings: DEFAULT_SETTINGS, overridden by settings.json, overridden by the CHATMUX_MODE and
    CHATMUX_BROWSER env vars. Values are not validated."""
    settings = dict(DEFAULT_SETTINGS)
    settings.update(_read_json(home() / "settings.json", {}))
    env_mode = os.environ.get("CHATMUX_MODE")
    if env_mode:
        settings["mode"] = env_mode
    env_browser = os.environ.get("CHATMUX_BROWSER")
    if env_browser:
        settings["browser_path"] = env_browser
    return settings


def save_settings(updates: dict[str, Any]) -> dict[str, Any]:
    """Merge ``updates`` into settings.json (only the user's overrides are stored, never the defaults) and
    return the new effective settings."""
    current = _read_json(home() / "settings.json", {})
    current.update(updates)
    _write_json(home() / "settings.json", current)
    return load_settings()


# ---- accounts (provider instances) ------------------------------------------
#
# A *target* is "provider" or "provider:account", e.g. "chatgpt", "chatgpt:work",
# "chatgpt:anon". Each account is set up once, either logged in or anonymous.
# The "default" account lives in the shared Chrome profile; every other account
# gets its own isolated browser context whose cookies/storage are saved to
# accounts/<provider>/<account>.json.
#
# accounts.json: {provider: {account: {"mode": "login"|"anonymous", "updated_at", "health": {...},
# "last_conversation", ...}}}. "health" (cooldowns, needs_login, uses) is owned by health.py; routing
# (health.order_accounts) reads it to pick and skip accounts.

DEFAULT_ACCOUNT = "default"


def parse_target(target: str) -> tuple[str, str | None]:
    """"chatgpt:work" -> ("chatgpt", "work"); "chatgpt" (or "chatgpt:") -> ("chatgpt", None) = let routing pick."""
    provider, sep, account = (target or "").strip().partition(":")
    return provider.strip(), (account.strip() or None) if sep else None


def all_accounts() -> dict[str, dict[str, dict[str, Any]]]:
    return _read_json(home() / "accounts.json", {})


def accounts_for(provider: str) -> dict[str, dict[str, Any]]:
    return all_accounts().get(provider, {})


def account_state(provider: str, account: str) -> dict[str, Any] | None:
    return accounts_for(provider).get(account)


@contextmanager
def _json_locked(name: str) -> Iterator[dict[str, Any]]:
    """Read-modify-write the JSON object ``home()/name`` under a cross-process lock (``<name>.lock``).

    The caller mutates the yielded dict in place; it is written back when the block ends without error.
    """
    path = home() / name
    with FileLock(str(path) + ".lock"):
        data = _read_json(path, {})
        yield data
        _write_json(path, data)


@contextmanager
def _accounts_locked() -> Iterator[dict[str, Any]]:
    """Read-modify-write accounts.json under a cross-process lock."""
    with _json_locked("accounts.json") as data:
        yield data


def set_account_state(provider: str, account: str, mode: str | None, **extra: Any) -> None:
    """Set up (mode "login" / "anonymous") or remove (None) an account. Resets its health."""
    with _accounts_locked() as data:
        accts = data.setdefault(provider, {})
        if mode is None:
            accts.pop(account, None)
            storage_state_path(provider, account, create=False).unlink(missing_ok=True)
            if not accts:
                data.pop(provider, None)
        else:
            accts[account] = {"mode": mode, "updated_at": int(time.time()), **extra}


def record_success(provider: str, account: str, conversation_id: str | None = None) -> None:
    """Update the account's health after a finished answer. No-op for an account that is not set up."""
    with _accounts_locked() as data:
        st = data.get(provider, {}).get(account)
        if st is None:
            return
        st["health"] = _health.after_success(st.get("health") or {})
        if conversation_id:
            st["last_conversation"] = conversation_id


def record_failure(provider: str, account: str, reason: str, **kw: Any) -> None:
    """See health.after_failure for keyword arguments (until, base_cooldown, needs_login)."""
    with _accounts_locked() as data:
        st = data.get(provider, {}).get(account)
        if st is not None:
            st["health"] = _health.after_failure(st.get("health") or {}, reason, **kw)


def reset_health(provider: str, account: str | None = None) -> None:
    with _accounts_locked() as data:
        for name, st in data.get(provider, {}).items():
            if account is None or name == account:
                st.pop("health", None)


def valid_account_name(account: str) -> bool:
    # The name becomes a file name (accounts/<provider>/<account>.json, locks/<provider>.<account>.lock),
    # so path separators, "." / "..", and other special characters are rejected.
    return bool(account) and account not in (".", "..") and all(c.isalnum() or c in "-_." for c in account)


def storage_state_path(provider: str, account: str, *, create: bool = True) -> Path:
    """Playwright storage-state file (cookies, localStorage, IndexedDB) of a non-default account.

    Written by BrowserManager.save_account, loaded when its isolated context is created, deleted when the
    account is removed. The default account has none: its session lives in the Chrome profile.
    """
    p = home() / "accounts" / provider
    if create:
        p.mkdir(parents=True, exist_ok=True)
    return p / f"{account}.json"


def media_dir() -> Path:
    p = home() / "media"
    p.mkdir(parents=True, exist_ok=True)
    return p


def jobs_dir() -> Path:
    p = home() / "jobs"
    p.mkdir(parents=True, exist_ok=True)
    return p


def tmp_dir() -> Path:
    p = home() / "tmp"
    p.mkdir(parents=True, exist_ok=True)
    return p


# ---- conversation -> account map (so follow-ups go to the right account) ---------

def remember_conversation(conversation_id: str, provider: str, account: str) -> None:
    """Record which account owns a conversation, so a follow-up (or `chatmux recover`) that names only the
    provider is routed to that account: other accounts cannot open it.

    Called as soon as the engine learns the id (mid-stream), not only at the end. Read-modify-written under
    a cross-process lock like accounts.json, because the MCP server, job workers and CLI calls record
    conversations concurrently and a lost entry would route a follow-up to the wrong account.
    """
    with _json_locked("conversations.json") as data:
        data[conversation_id] = {"provider": provider, "account": account, "at": int(time.time())}
        # Trim to the newest 1500 once past 2000, so the sort runs only every ~500 new conversations.
        if len(data) > 2000:
            for cid, _entry in sorted(data.items(), key=lambda kv: kv[1].get("at", 0))[:-1500]:
                del data[cid]


def conversation_owner(conversation_id: str) -> dict[str, Any] | None:
    return _read_json(home() / "conversations.json", {}).get(conversation_id)


# ---- running browser state ------------------------------------------------
#
# browser.json describes the one shared Chrome: {"pid", "port", "mode", "exe", "started_at", "last_used"}.
# Written by BrowserManager._launch, deleted on shutdown and by the watchdog. Every chatmux process attaches to
# the browser it names; its pid identifies the browser for the watchdog. A file whose port no longer
# answers is stale and gets deleted by the next BrowserManager.context() (when its pid is still alive, only
# after a second, longer probe also fails).

def browser_state() -> dict[str, Any] | None:
    return _read_json(home() / "browser.json", None)


def save_browser_state(state: dict[str, Any] | None) -> None:
    """Write the browser state, or delete the file when ``state`` is None."""
    path = home() / "browser.json"
    if state is None:
        path.unlink(missing_ok=True)
    else:
        _write_json(path, state)


def touch_browser_state() -> None:
    """Mark the browser as used now; the watchdog's idle timer counts from ``last_used``.

    Callers touch it at the start and end of an ask and periodically while an answer streams. Unlocked
    read-modify-write: if the browser is shut down in between, this can write back a stale file, which the
    next context() call detects (dead port) and removes.

    Best effort: it never raises an OSError (e.g. a PermissionError that outlasts the retries), because it
    runs mid-stream and a missed touch only means the idle clock starts a little early. Failures are logged.
    """
    try:
        state = browser_state()
        if state:
            state["last_used"] = time.time()
            save_browser_state(state)
    except OSError as exc:
        from . import diagnostics  # imported here: diagnostics imports config

        diagnostics.logger().warning("could not update browser.json last_used: %r", exc)
