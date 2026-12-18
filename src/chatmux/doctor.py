"""`chatmux doctor`: check a machine end to end and say what to fix.

    chatmux doctor                         Python, packages, home folder, browser start, accounts, jobs
    chatmux doctor --network [targets]     also open each provider's site and look for the chat box
                                          (no prompt is sent)
    chatmux doctor --live [targets]        also send a tiny test prompt to each set-up target

Every failed site check saves a diagnostics bundle (screenshot, DOM, network log). The report is
written to ~/.chatmux/diagnostics/doctor-<time>.json (the newest 20 are kept); `chatmux report --zip`
includes the latest.

Each check is a dict from _check; ``ok`` is True (OK), False (FAIL) or None (WARN: works, but
needs attention, e.g. a login). --network opens the real sites in the user's browser profile and
--live sends a prompt from a real account: run them sparingly (heavy testing has gotten sessions
blocked). Both are skipped if the browser won't start.
"""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
import time
from typing import TYPE_CHECKING, Any, Callable, Sequence

from . import config, diagnostics
from .browser import cdp_version, find_browser
from .errors import BrowserError, NotLoggedIn
from .providers import PROVIDERS, get_provider
from .tap import NetworkTap
from .verify import PING

if TYPE_CHECKING:
    from .client import ChatMux

Notify = Callable[[str], None]


def _check(name: str, ok: bool | None, detail: str = "", fix: str | None = None, **extra: Any) -> dict[str, Any]:
    """One result row. ``ok``: True OK, False FAIL, None WARN. None-valued extras are dropped."""
    return {"check": name, "ok": ok, "detail": detail, "fix": fix, **{k: v for k, v in extra.items() if v is not None}}


def environment_checks(settings: dict[str, Any]) -> list[dict[str, Any]]:
    """Checks that need no browser: Python, packages, writable home, browser executable, display
    (Linux), proxy variables and whether a background job worker could start."""
    out = []
    v = sys.version_info
    out.append(_check("python", v >= (3, 10), sys.version.split()[0], None if v >= (3, 10) else "Install Python 3.10+."))
    env = diagnostics.environment(settings)
    pk = env["packages"]
    out.append(_check("playwright", bool(pk.get("playwright")), pk.get("playwright") or "missing",
                      None if pk.get("playwright") else "pip install -e . (or uv sync) in chatmux"))
    # optional: only `chatmux mcp` needs it, so missing is a WARN (None), not a FAIL
    out.append(_check("mcp (for `chatmux mcp`)", bool(pk.get("mcp")) or None, pk.get("mcp") or "not installed"))
    try:
        probe = config.home() / ".doctor-write-test"
        probe.write_text("ok", encoding="utf-8")
        probe.unlink()
        out.append(_check("home folder", True, str(config.home())))
    except OSError as exc:
        out.append(_check("home folder", False, f"{config.home()}: {exc}", "Set CHATMUX_HOME to a writable folder."))
    exe = find_browser(settings.get("browser_path", ""))
    out.append(_check(
        "browser executable", bool(exe), exe or "none found",
        None if exe else "Install Google Chrome or Microsoft Edge, or `chatmux config browser_path=<path to chrome>`.",
    ))
    mode = settings.get("mode", "background")
    # every mode but headless opens a real window ("background" parks it off-screen): Linux needs X/Wayland
    if sys.platform.startswith("linux") and mode != "headless" and not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
        out.append(_check("display", False, f"mode={mode} but no DISPLAY",
                          "Use `chatmux config mode=headless` or run under xvfb-run (logins need a display)."))
    proxies = env.get("proxy_env") or {}
    if proxies:
        out.append(_check("proxy environment", None, ", ".join(f"{k}={v}" for k, v in proxies.items()),
                          "Chrome uses the system proxy settings, not these variables."))
    # jobs.py launches workers as `sys.executable -m chatmux.jobs`: check that interpreter can import
    # the package in a fresh process, else every background job would die at start
    try:
        r = subprocess.run([sys.executable, "-c", "import chatmux.jobs, chatmux.client"], capture_output=True,
                           text=True, timeout=60)
        out.append(_check("background job worker", r.returncode == 0, sys.executable,
                          None if r.returncode == 0 else f"`{sys.executable} -c 'import chatmux.jobs'` failed: {r.stderr[-300:]}"))
    except Exception as exc:  # noqa: BLE001
        out.append(_check("background job worker", False, str(exc)))
    return out


async def browser_check(llm: "ChatMux") -> dict[str, Any]:
    """Start (or attach to) the shared browser and report its version and mode."""
    t = time.time()
    try:
        await llm.browser.context()
        config.touch_browser_state()  # counts as use, so the idle watchdog doesn't close it mid-doctor
        state = config.browser_state() or {}
        ver = (cdp_version(state.get("port", 0)) or {}).get("Browser")
        return _check("browser start", True, f"{ver}, mode {state.get('mode')}, {time.time() - t:.1f}s")
    except Exception as exc:  # noqa: BLE001
        fix = ("`chatmux stop` and retry; close other Chrome windows using the chatmux profile; "
               "or `chatmux config mode=headless`; or set browser_path.")
        return _check("browser start", False, f"{type(exc).__name__}: {exc}", fix)


def account_checks(llm: "ChatMux") -> list[dict[str, Any]]:
    """One row per set-up account from its stored health (see health.py); contacts no site.
    Cooling down or needing a login is a FAIL."""
    rows = llm.accounts()
    if not rows:
        return [_check("accounts", None, "none set up", "`chatmux login <provider>` or `chatmux login <provider> --anonymous`")]
    out = []
    for r in rows:
        if r["available"]:
            out.append(_check(f"account {r['target']}", True, f"{r['mode']}, {r['uses_today']} answers today"))
        else:
            out.append(_check(f"account {r['target']}", False, f"{r['mode']}: {r['unavailable_reason']}",
                              f"`chatmux accounts --reset {r['target']}` once it is usable again"
                              if r["cooldown_until"] else f"`chatmux login {r['target']}`"))
    return out


async def site_check(llm: "ChatMux", name: str, notify: Notify) -> dict[str, Any]:
    """Open the provider's home page in a scratch tab and look for the chat box. Sends nothing.

    Uses the default browser profile (not per-account contexts). Outcomes: chat box found -> OK;
    login wall -> WARN; firewall block page or browser check -> FAIL with a bundle (the "blocked"
    wording is what diagnostics.classify files under "network"); no chat box where a login is
    needed (no anonymous mode, or the page says log in / sign in) -> WARN; anything else -> FAIL
    with a bundle (likely stale composer selectors).
    """
    prov = get_provider(name)
    tl = diagnostics.Timeline("doctor --network")
    page = tap = None
    t = time.time()
    try:
        page = await llm.browser.new_window("about:blank", visible=llm.browser.mode == "visible")
        tap = NetworkTap(page)  # only so a failure bundle has the network and console log
        await tap.attach(block_resources=bool(llm.settings.get("block_resources")))
        tl.page, tl.tap = page, tap
        tl.add("navigate", url=prov.home_url)
        await llm._goto(page, prov.home_url)
        tl.add("loaded", url=page.url)
        try:
            await prov.wait_ready(page, timeout=25)
            res = _check(f"site {name}", True, f"chat box found at {page.url} ({time.time() - t:.1f}s)")
        except NotLoggedIn as exc:
            res = _check(f"site {name}", None, f"reachable; {exc}", f"`chatmux login {name}`")
        except BrowserError as exc:
            low = str(exc).lower()
            if "blocked" in low or "browser check" in low:  # wording from Provider.wait_ready
                raise
            text = ""
            try:
                text = (await page.evaluate("() => document.body ? document.body.innerText : ''"))[:3000].lower()
            except Exception:
                pass
            # a corporate block page whose title wait_ready didn't recognise
            if "block" in text and ("website" in text or "firewall" in text or "policy" in text):
                raise BrowserError(f"{prov.title} is blocked on this network (block page shown).") from None
            if not prov.supports_anonymous or "log in" in text or "sign in" in text:
                res = _check(f"site {name}", None, f"reachable, but no chat box without a login ({page.url})",
                             f"`chatmux login {name}`; if already logged in, the composer selectors need updating")
            else:
                raise
        if res["ok"] is not True:
            tl.add("result", detail=res["detail"])
        return res
    except Exception as exc:  # noqa: BLE001
        tl.add("error", type=type(exc).__name__, message=str(exc))
        # not gated by diagnostics.wanted(): doctor always saves a bundle for a failed site
        path = await diagnostics.save_bundle(llm.settings, prov, None, exc, tl, note="doctor --network")
        low = str(exc).lower()
        if "blocked" in low or "unreachable" in low:
            fix = "network/firewall: not fixable in code"
        elif path:
            fix = f"see {path}/SUMMARY.md"
        else:  # save_bundle returns None when the bundle could not be written (it logs why)
            fix = f"no diagnostics bundle could be saved; see {config.home() / 'logs' / 'chatmux.log'}"
        return _check(f"site {name}", False, f"{type(exc).__name__}: {str(exc)[:200]}", fix,
                      diagnostics=str(path) if path else None)
    finally:
        if tap is not None:
            await tap.detach()
        if page is not None and not page.is_closed():
            try:
                await page.close()
            except Exception:
                pass
        notify(f"checked {name}")


async def live_check(llm: "ChatMux", target: str) -> dict[str, Any]:
    """Send PING through the normal ask path (account routing, diagnostics). OK if "pong" comes back
    via the network stream; WARN if the answer had to be read from the page (adapter drift)."""
    t = time.time()
    try:
        r = await asyncio.wait_for(llm.ask(target, PING), float(llm.settings.get("response_timeout", 600)))
    except Exception as exc:  # noqa: BLE001
        return _check(f"ask {target}", False, f"{type(exc).__name__}: {str(exc)[:300]}",
                      "see the diagnostics bundle" if getattr(exc, "diagnostics", None) else None,
                      diagnostics=getattr(exc, "diagnostics", None))
    ok = "pong" in r.text.lower()
    detail = f"{time.time() - t:.1f}s, {len(r.text)} chars, source={r.source}" + (f", {len(r.warnings)} warnings" if r.warnings else "")
    if r.source == "dom":
        return _check(f"ask {r.target}", None, detail + "; answer read from the page: the network adapter needs updating",
                      "see the diagnostics bundle", diagnostics=r.meta.get("diagnostics"))
    return _check(f"ask {r.target}", ok, detail if ok else f"{detail}; unexpected answer {r.text[:80]!r}")


async def run(
    llm: "ChatMux",
    network: Sequence[str] | None = None,
    live: Sequence[str] | None = None,
    notify: Notify | None = None,
) -> dict[str, Any]:
    """Run every check and write the report. ``network`` / ``live``: None skips that stage, an empty
    list means all providers / all available accounts. Checks run one at a time."""
    say = notify or (lambda _m: None)
    checks = environment_checks(llm.settings)
    say("environment checked; starting the browser")
    checks.append(await browser_check(llm))
    checks += account_checks(llm)
    browser_ok = any(c["check"] == "browser start" and c["ok"] for c in checks)
    if network is not None and browser_ok:
        names = list(network) or list(PROVIDERS)
        for name in names:
            say(f"opening {name} ...")
            checks.append(await site_check(llm, name.split(":")[0], say))  # per site: an account part is ignored
    if live is not None and browser_ok:
        targets = list(live) or [a["target"] for a in llm.accounts() if a["available"]]
        for t in targets:
            say(f"asking {t} ...")
            checks.append(await live_check(llm, t))
    report = {
        "created_at": time.time(),
        "environment": diagnostics.environment(llm.settings),
        "checks": checks,
        "failed": sum(1 for c in checks if c["ok"] is False),
        "warnings": sum(1 for c in checks if c["ok"] is None),
    }
    # beside the bundles: diagnostics.make_zip packs the newest doctor-*.json (names sort by time)
    path = diagnostics.bundles_dir() / f"doctor-{time.strftime('%Y%m%d-%H%M%S')}.json"
    path.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    diagnostics.prune_doctor_reports()  # only the newest KEEP_DOCTOR_REPORTS are kept
    report["path"] = str(path)
    diagnostics.logger().info("doctor: %d failed, %d warnings -> %s", report["failed"], report["warnings"], path)
    return report


def format_report(report: dict[str, Any]) -> str:
    """The report as text lines for the terminal ([OK  ] / [FAIL] / [WARN], fixes for non-OK rows)."""
    lines = []
    for c in report["checks"]:
        mark = {True: "OK  ", False: "FAIL", None: "WARN"}[c["ok"]]
        lines.append(f"[{mark}] {c['check']:28} {c['detail']}")
        if c.get("fix") and c["ok"] is not True:
            lines.append(f"       fix: {c['fix']}")
        if c.get("diagnostics"):
            lines.append(f"       diagnostics: {c['diagnostics']}")
    lines.append(f"\n{report['failed']} failed, {report['warnings']} warnings. Report: {report['path']}")
    if report["failed"] or report["warnings"]:
        lines.append("Send `chatmux report --zip` output for a fix.")
    return "\n".join(lines)


__all__ = ["run", "format_report", "PING"]
