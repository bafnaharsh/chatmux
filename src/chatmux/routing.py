"""Account routing, failover classification, and failure health tracking."""

from __future__ import annotations

import datetime as _dt
import re
from typing import Any, Callable

from . import config, diagnostics, health, history as historymod
from .errors import (
    AttachmentError,
    BrowserError,
    NotLoggedIn,
    ProviderNotSetUp,
    ResponseError,
    SendFailed,
    UsageLimit,
)
from .providers import PROVIDERS, Provider


def as_epoch(value: Any) -> float | None:
    """A reset time given by a site (epoch s/ms or ISO string) as epoch seconds.

    Used for Claude's ``message_limit.resetsAt`` stream metadata. Numbers above 1e12 are taken as milliseconds.
    """
    if isinstance(value, (int, float)) and value > 0:
        return float(value) / (1000 if value > 1e12 else 1)
    if isinstance(value, str) and value:
        try:
            return _dt.datetime.fromisoformat(value.replace("Z", "+00:00")).timestamp()
        except ValueError:
            return None
    return None


def failure_kind(exc: BaseException) -> str | None:
    """How far a failure reaches: "account" (try the provider's next account), "provider" (skip to
    the next fallback target) or None (raise it: the request itself is bad, or the prompt was
    already sent and the answer can still be recovered).

    Used by stream() (failover), batch() (requeue the prompt for another account's worker) and
    record_failure(). Check order matters: UsageLimit is a ResponseError subclass.
    """
    if isinstance(exc, (UsageLimit, NotLoggedIn, SendFailed)):
        return "account"
    if isinstance(exc, ResponseError):
        if exc.conversation_id:
            return None  # the prompt went out: retrying elsewhere would send it twice; recover() fetches it
        return "account" if exc.status in (401, 403, 429) else "provider"
    if isinstance(exc, (BrowserError, AttachmentError, ProviderNotSetUp)):
        return "provider"
    return None


def candidates(
    prov: Provider, account: str | None, conversation_id: str | None, routing_mode: str = "round-robin"
) -> tuple[list[str], bool]:
    """Accounts to try, in order, and whether one was named (it is then tried even if cooling down).

    A conversation is routed to the account that started it (config.conversation_owner). Raises
    ProviderNotSetUp, NotLoggedIn (every account needs a login) or UsageLimit (none available; carries
    the soonest cooldown end); stream() turns those into a failover to the next target, if any.
    """
    if account is None and conversation_id:
        owner = config.conversation_owner(conversation_id)
        if owner and owner.get("provider") == prov.name:
            account = owner["account"]
    if account is not None:
        if not config.account_state(prov.name, account):
            raise ProviderNotSetUp(f"{prov.name}:{account}", prov.supports_anonymous)
        return [account], True
    accts = config.accounts_for(prov.name)
    if not accts:
        raise ProviderNotSetUp(prov.name, prov.supports_anonymous)
    usable, skipped = health.order_accounts(accts, routing_mode)
    if not usable:
        reasons = "; ".join(f"{n}: {r}" for n, r, _ in skipped)
        if all(r == "login expired" for _, r, _ in skipped):
            raise NotLoggedIn(prov.name, f"every account needs a new login ({reasons})")
        soonest = min((u for _, _, u in skipped if u), default=None)
        raise UsageLimit(prov.name, f"no account is available: {reasons}", soonest)
    return usable, False


def record_failure(
    prov: Provider, account: str, state: dict[str, Any], exc: BaseException, continuing: bool
) -> None:
    """Update the account's health so routing skips it for a while.

    Cooldowns are seconds for the first failure; health.after_failure doubles them for each
    consecutive failure (capped at 6h), and a site-given reset time (``until``) wins. Best effort:
    never raises, since it runs inside stream()'s error path.
    """
    msg = str(exc)
    if continuing and isinstance(exc, ResponseError) and "could not reopen" in msg.lower():
        return  # conversation could not be reopened (e.g. logged-out redirect): not the account's fault
    try:
        if isinstance(exc, UsageLimit):
            config.record_failure(prov.name, account, msg, until=exc.reset_at, base_cooldown=1800)
        elif isinstance(exc, NotLoggedIn):
            if state.get("mode") == "login":
                # stays out of routing until `chatmux login` / reset_health clears the mark
                config.record_failure(prov.name, account, msg, needs_login=True)
            else:  # anonymous account behind a sign-in wall: there is no login to renew, just wait
                config.record_failure(prov.name, account, msg, base_cooldown=1800)
        elif isinstance(exc, SendFailed):
            config.record_failure(prov.name, account, msg, base_cooldown=60)
        elif isinstance(exc, ResponseError) and exc.status in (401, 403):
            config.record_failure(prov.name, account, msg, base_cooldown=300)
        elif isinstance(exc, BrowserError) and re.search(r"blocked|unreachable", msg, re.I):
            # matches the wording of goto's "unreachable" and wait_ready's "blocked" errors
            for acct in config.accounts_for(prov.name):  # the network blocks the site, not one account
                config.record_failure(prov.name, acct, msg, base_cooldown=600)
        elif failure_kind(exc) is not None:
            config.record_failure(prov.name, account, msg)  # counted and shown, but no cooldown
    except Exception as rec_exc:
        diagnostics.logger().warning("could not record failure for %s:%s: %r", prov.name, account, rec_exc)


def pick_setup(
    resolve_fn: Callable[[str], tuple[Provider, str | None]], target: str
) -> tuple[Provider, str]:
    """One set-up account for a non-ask operation (list_options): the named one, else "default" if set
    up, else the first by name. Ignores health. Raises ProviderNotSetUp."""
    prov, account = resolve_fn(target)
    if account is None:
        accts = config.accounts_for(prov.name)
        if not accts:
            raise ProviderNotSetUp(prov.name, prov.supports_anonymous)
        account = config.DEFAULT_ACCOUNT if config.DEFAULT_ACCOUNT in accts else sorted(accts)[0]
    elif not config.account_state(prov.name, account):
        raise ProviderNotSetUp(f"{prov.name}:{account}", prov.supports_anonymous)
    return prov, account


def providers_info() -> list[dict[str, Any]]:
    """Every known provider's info, with its set-up accounts as {account: mode}. No browser work."""
    allacc = config.all_accounts()
    out = []
    for p in PROVIDERS.values():
        info = p.info()
        info["accounts"] = {a: s["mode"] for a, s in allacc.get(p.name, {}).items()}
        out.append(info)
    return out


def accounts_info() -> list[dict[str, Any]]:
    """Set-up accounts with their health: available, why not, cooldown end, uses today."""
    import time

    rows = []
    now = time.time()
    for prov, accts in config.all_accounts().items():
        for acct, st in accts.items():
            ok, why, until = health.is_available(st, now)
            h = st.get("health") or {}
            rows.append({
                "target": f"{prov}:{acct}",
                "provider": prov,
                "account": acct,
                "mode": st["mode"],
                "available": ok,
                "unavailable_reason": why,
                "cooldown_until": until,
                "uses_today": int(h.get("uses_today") or 0) if h.get("day") == health.today() else 0,
                "last_used": h.get("last_used"),
                "last_error": h.get("reason"),
            })
    return rows


def history_op(op: str, *args: Any) -> None:
    """history.begin / history.finish, best effort: a transcript problem never fails an ask."""
    try:
        getattr(historymod, op)(*args)
    except Exception as exc:  # noqa: BLE001
        diagnostics.logger().warning("history %s failed: %s: %s", op, type(exc).__name__, exc)
