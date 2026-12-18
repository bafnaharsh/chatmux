"""Exceptions raised by chatmux, and how the engine reacts to each.

The engine (``client._failure_kind``) sorts a failed attempt by how far the failure reaches:

* account-level - UsageLimit, NotLoggedIn, SendFailed, ResponseError with HTTP 401/403/429: the
  account's health is updated (cooldown or needs_login, see ``client._record_failure``) and routing
  tries the provider's next account;
* provider-level - BrowserError, AttachmentError, ProviderNotSetUp, any other ResponseError: the
  engine skips to the next fallback target;
* anything else is raised to the caller as is. So is any failure once answer text was streamed, and a
  ResponseError carrying ``conversation_id``: the prompt was already sent, so retrying elsewhere would
  send it twice; ``chatmux recover`` reads the answer later.

When the engine saves a diagnostics bundle for a failure it sets ``exc.diagnostics`` (the bundle's
path) on the exception; the MCP and HTTP servers return it. Errors that are the user's to act on
(ProviderNotSetUp, AnonymousNotSupported, UnknownProvider, JobNotFound, HandoffUnavailable) never get
a bundle (``diagnostics._NOT_BUGS``).
"""

from __future__ import annotations

import datetime as _dt


class ChatMuxError(Exception):
    """Base error for chatmux."""


class UnknownProvider(ChatMuxError):
    """The target names a provider that is not in the registry (``providers.get_provider``).

    The user's to fix: no failover, no diagnostics bundle; the HTTP server answers 400.
    """


class ProviderNotSetUp(ChatMuxError):
    """The provider (account) has never been set up: log in or opt into anonymous use first.

    Raised before anything is sent, when accounts.json has no entry for the target. Provider-level for
    failover (a fallback target may be set up), but never gets a diagnostics bundle.
    """

    def __init__(self, target: str, supports_anonymous: bool):
        self.target = target
        self.provider = target.split(":", 1)[0]
        self.supports_anonymous = supports_anonymous
        hint = f"run `chatmux login {target}` to log in"
        if supports_anonymous:
            hint += f", or `chatmux login {target} --anonymous` to use it without an account"
        super().__init__(f"'{target}' is not set up yet: {hint}.")


class NotLoggedIn(ChatMuxError):
    """The site shows a login gate or rejects the session: the saved login expired.

    Account-level. A "login" account is marked needs_login (routing skips it until `chatmux login`);
    an anonymous one just cools down. Also raised when every account of a provider needs a new login.
    ``provider`` may be a "provider:account" target.
    """

    def __init__(self, provider: str, detail: str = ""):
        self.provider = provider
        msg = f"Not logged in to '{provider}'. Run `chatmux login {provider}`."
        if detail:
            msg += f" ({detail})"
        super().__init__(msg)


class AnonymousNotSupported(ChatMuxError):
    """Anonymous (logged-out) use was requested for a provider that requires an account.

    The user's to act on: no failover, no diagnostics bundle; the HTTP server answers 400.
    """


class BrowserError(ChatMuxError):
    """The browser or page cannot be used: no browser found, launch failed, site unreachable or
    blocked (block page, bot check), composer not found.

    Provider-level: the engine skips to the next fallback target. When the message says the site is
    blocked or unreachable, every account of the provider cools down, since the network is at fault.
    """


class SendFailed(ChatMuxError):
    """We typed the prompt but the provider never started streaming an answer.

    Account-level with a short cooldown: the next account is tried. Raised only after the engine
    checked for a usage limit and an expired login, which are reported as UsageLimit / NotLoggedIn.
    """


class ResponseError(ChatMuxError):
    """The provider answered with an HTTP error or the stream broke (stall, timeout, undecodable body).

    ``status`` 401/403/429 makes it account-level; any other status (or None) is provider-level.
    A non-None ``conversation_id`` means the prompt WAS sent: the engine does not fail over (that would
    send it twice) and the answer can be fetched later with `chatmux recover <target> <id>`.
    """

    def __init__(self, message: str, status: int | None = None, conversation_id: str | None = None):
        self.status = status
        self.conversation_id = conversation_id  # set when the prompt was sent: use recover() for the answer
        super().__init__(message)


class UsageLimit(ResponseError):
    """The account is out of messages for now.

    Account-level (status is always 429). ``reset_at`` (epoch seconds, if the site said) sets how long
    the account cools down; routing/failover meanwhile tries another account. Also raised when every
    account of a provider is cooling down, with the soonest reset.
    """

    def __init__(self, target: str, detail: str = "", reset_at: float | None = None):
        self.target = target
        self.reset_at = reset_at
        when = ""
        if reset_at:
            when = f" until {_dt.datetime.fromtimestamp(reset_at):%Y-%m-%d %H:%M}"
        msg = f"'{target}' hit its usage limit{when}."
        if detail:
            msg += f" ({detail[:200]})"
        super().__init__(msg, 429)


class AttachmentError(ChatMuxError):
    """The site did not accept an attached file (e.g. uploads need a login).

    Provider-level: another fallback target may accept the upload. files.py also raises it for local
    problems before anything is sent (no file matches, unreadable file, too many files).
    """


class JobNotFound(ChatMuxError):
    """No (readable) background job with that id, or the job has nothing to recover.

    The user's to act on: no diagnostics bundle; the HTTP server answers 404.
    """


class HandoffUnavailable(ChatMuxError):
    """A follow-up names a conversation that lives on another provider/account, and chatmux has no transcript
    of it to hand over (history.plans). The caller's to act on: no diagnostics bundle, no failover reason
    beyond trying the next target; the HTTP server answers 409.
    """


class AllAttemptsFailed(ChatMuxError):
    """Raised by stream() when more than one target/account was tried and all failed before answering.
    ``failures`` holds one "target: error" line per attempt. A single failure is re-raised as itself."""

    def __init__(self, failures: list[str]):
        self.failures = failures
        super().__init__("Every target/account failed:\n  - " + "\n  - ".join(failures))
