"""Account health and routing (pure functions, no browser).

Each account entry in accounts.json may carry a ``health`` dict:

    last_used        epoch seconds of the last successful answer
    day / uses_today successful answers on that (local) day
    fails            consecutive failures
    cooldown_until   epoch seconds; the account is skipped until then
    reason           why it is cooling down / last error
    needs_login      the saved login expired: skipped until `chatmux login` again
    last_error_at    epoch seconds of the last failure

Nothing here does I/O: config.record_success / record_failure apply after_success / after_failure
under the accounts.json file lock, client._record_failure decides which cooldown each kind of
error gets, and client picks accounts with order_accounts (setting ``routing``). Because the state
lives in accounts.json, routing and cooldowns hold across processes (CLI, MCP server, job workers).
`chatmux login` rewrites the account entry and `chatmux accounts --reset` drops ``health``, which
clears both cooldowns and needs_login.
"""

from __future__ import annotations

import datetime as _dt
import re
import time
from typing import Any

DEFAULT_ACCOUNT = "default"
ROUTING_STRATEGIES = ("round-robin", "fill-first", "least-used")

# Text a site shows when an account is out of messages. Only checked after a request failed,
# so an answer that merely talks about rate limits can't trigger it. Callers: Provider.detect_limit
# (providers/base.py, page text) and client._raise_http_error (HTTP error body). The "... limits?\b"
# branch must end on a whole word: "rate limiting" in ordinary page text caused false positives.
# A false positive here cools a healthy account down; diagnostics' usage_limit hints point here.
LIMIT_RE = re.compile(
    r"(you['’]ve (?:hit|reached|used)[^.\n]{0,80}(?:limit|messages|queries)"
    r"|(?:usage|message|messages|daily|hourly|rate|free[- ]plan|query) limits?\b"
    r"|too many (?:requests|messages|queries)"
    r"|out of (?:free )?(?:messages|queries|credits)"
    r"|limit (?:resets|will reset|reached)"
    r"|(?:limit|rate limit|quota|cooldown|wait|many requests)[^.!\n]{0,100}try again(?: later| in \d| after| at| tomorrow)?"
    r"|try again(?: later| in \d| after| at| tomorrow)?[^.!\n]{0,100}(?:limit|rate limit|quota|cooldown|wait|many requests))",
    re.I,
)

# Seconds per unit, keyed by the unit word with its plural "s" stripped (see parse_reset_time).
_UNIT = {"s": 1, "sec": 1, "second": 1, "m": 60, "min": 60, "minute": 60, "h": 3600, "hr": 3600, "hour": 3600}


def today() -> str:
    """Local date (ISO). ``uses_today`` only counts while ``day`` equals this; it is never cleared."""
    return _dt.date.today().isoformat()


def limit_snippet(text: str) -> str | None:
    """The sentence around a usage-limit message in page text, if there is one."""
    m = LIMIT_RE.search(text or "")
    if not m:
        return None
    start = max(text.rfind("\n", 0, m.start()), text.rfind(". ", 0, m.start()) + 1, m.start() - 160, 0)
    end_candidates = [i for i in (text.find("\n", m.end()), text.find(". ", m.end())) if i != -1]
    end = min(end_candidates + [m.end() + 200])
    snippet = text[start:end].strip()
    # include the next line too: reset times are often on their own line
    nxt = text[end:end + 160].strip().split("\n")[0]
    if nxt and re.search(r"\d|tomorrow|reset", nxt, re.I):
        snippet += " " + nxt
    return snippet[:400]


def parse_reset_time(text: str, now: float | None = None) -> float | None:
    """Best-effort epoch time from "try again in 3 hours", "resets at 4:15 PM", "until tomorrow".

    Tried in order: a relative duration, a clock time, then "tomorrow" (00:05 local next day).
    Clock times are read in this machine's timezone, and a time already past today means tomorrow.
    Without am/pm, an hour of 0 or 13-23 is 24-hour; an hour of 1-12 could be either half of the
    day ("resets at 4:15" usually means 4:15 pm), so the sooner of h:mm and (h+12):mm still to come
    is taken. None means unknown: after_failure then falls back to the doubling ``base_cooldown``.
    """
    now = time.time() if now is None else now
    t = (text or "").lower()
    m = re.search(r"\bin\s+(\d+(?:\.\d+)?)\s*(seconds?|secs?|minutes?|mins?|hours?|hrs?|h|m|s)\b", t)
    if m:
        unit = m.group(2).rstrip("s") or "s"
        return now + float(m.group(1)) * _UNIT.get(unit, 60)
    # am/pm as "pm", "p.m." or "p.m", ending on a word boundary (so "at 5 amazing" is not 5 am)
    m = re.search(r"\b(?:after|at|until|by|resets?)\s+(\d{1,2})(?::(\d{2}))?(?:\s*([ap])\.?m\b\.?)?", t)
    # a bare number ("at 5") is too ambiguous: require minutes or am/pm
    if m and (m.group(2) or m.group(3)):
        hour, minute = int(m.group(1)), int(m.group(2) or 0)
        ampm = m.group(3)
        if ampm == "p" and hour < 12:
            hour += 12
        elif ampm == "a" and hour == 12:
            hour = 0
        if hour < 24 and minute < 60:
            hours = [hour % 12, hour % 12 + 12] if not ampm and 1 <= hour <= 12 else [hour]
            base = _dt.datetime.fromtimestamp(now)
            times = []
            for h in hours:
                at = base.replace(hour=h, minute=minute, second=0, microsecond=0)
                if at.timestamp() <= now:
                    at += _dt.timedelta(days=1)
                times.append(at.timestamp())
            return min(times)
    if "tomorrow" in t:
        base = _dt.datetime.fromtimestamp(now)
        return (base + _dt.timedelta(days=1)).replace(hour=0, minute=5, second=0, microsecond=0).timestamp()
    return None


def is_available(state: dict[str, Any], now: float | None = None) -> tuple[bool, str | None, float | None]:
    """(usable, reason if not, cooldown end) for one account entry."""
    now = time.time() if now is None else now
    h = state.get("health") or {}
    if h.get("needs_login"):
        # no end time: only a new login clears it. client._candidates compares this exact reason
        # string to decide between NotLoggedIn and UsageLimit when no account is usable.
        return False, "login expired", None
    until = float(h.get("cooldown_until") or 0)
    if until > now:
        return False, h.get("reason") or "cooling down", until
    return True, None, None


def order_accounts(
    accounts: dict[str, dict[str, Any]], strategy: str = "round-robin", now: float | None = None
) -> tuple[list[str], list[tuple[str, str, float | None]]]:
    """Usable accounts in the order to try them, plus the skipped ones (name, reason, until).

    round-robin  least recently used first: spreads load, so each account hits fewer limits/blocks
    fill-first   the "default" account, then by name: one account is used until it cools down
    least-used   fewest answers today, then least recently used
    An unknown strategy is treated as round-robin. ``last_used`` only moves on success.
    """
    now = time.time() if now is None else now
    usable, skipped = [], []
    for name, st in accounts.items():
        ok, why, until = is_available(st, now)
        if ok:
            usable.append(name)
        else:
            skipped.append((name, why or "", until))

    def h(name: str) -> dict[str, Any]:
        return accounts[name].get("health") or {}

    def uses(name: str) -> int:
        return int(h(name).get("uses_today") or 0) if h(name).get("day") == today() else 0

    if strategy == "fill-first":
        usable.sort(key=lambda a: (a != DEFAULT_ACCOUNT, a))
    elif strategy == "least-used":
        usable.sort(key=lambda a: (uses(a), float(h(a).get("last_used") or 0), a))
    else:  # round-robin: least recently used first (works across processes)
        usable.sort(key=lambda a: (float(h(a).get("last_used") or 0), a != DEFAULT_ACCOUNT, a))
    return usable, skipped


def after_success(health: dict[str, Any], now: float | None = None) -> dict[str, Any]:
    """Health after an answer: clears cooldown, reason and needs_login, resets ``fails``, counts the use."""
    now = time.time() if now is None else now
    day = today()
    uses = int(health.get("uses_today") or 0) if health.get("day") == day else 0
    out = {k: v for k, v in health.items() if k not in ("cooldown_until", "reason", "needs_login")}
    out.update(last_used=now, day=day, uses_today=uses + 1, fails=0)
    return out


def after_failure(
    health: dict[str, Any],
    reason: str,
    *,
    until: float | None = None,
    base_cooldown: float = 0,
    needs_login: bool = False,
    now: float | None = None,
) -> dict[str, Any]:
    """Record a failure. ``until`` (a known reset time) wins; otherwise ``base_cooldown`` doubles
    with each consecutive failure, capped at 6 hours.

    ``fails`` counts consecutive failures of any kind (only a success resets it), so mixed errors
    compound the backoff. With neither ``until`` nor ``base_cooldown`` the failure is only counted:
    no new cooldown is set and an existing ``cooldown_until`` is kept. ``needs_login`` has no expiry.
    """
    now = time.time() if now is None else now
    fails = int(health.get("fails") or 0) + 1
    out = dict(health, fails=fails, reason=reason[:300], last_error_at=now)
    if needs_login:
        out["needs_login"] = True
    if until:
        out["cooldown_until"] = until
    elif base_cooldown:
        out["cooldown_until"] = now + min(base_cooldown * 2 ** (fails - 1), 6 * 3600)
    return out
