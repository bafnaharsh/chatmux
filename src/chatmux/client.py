"""High-level async client.

    async with ChatMux() as llm:
        r = await llm.ask("chatgpt", "Explain CRDTs in two sentences")
        print(r.text, r.conversation_id)

        # specific account, model/thinking/tools
        r = await llm.ask("gemini:work", "A watercolor fox", mode="image")
        print(r.media[0].path)

        # same prompt to several providers at once
        results = await llm.fanout(["chatgpt", "gemini", "claude"], "Review this plan: ...")

        # many prompts spread over every set-up account
        results = await llm.batch(prompts, ["chatgpt", "gemini"])

        # attach files (text goes inline when it fits, images/PDFs are uploaded); fail over
        r = await llm.ask("chatgpt", "Review this", files=["src/**/*.py"], fallback=["gemini"])

Targets are "provider" (any set-up account of it, picked by availability) or
"provider:account" (a specific one, e.g. "chatgpt:work", "chatgpt:anon").
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any, AsyncIterator, Callable, Sequence

from filelock import FileLock
from playwright.async_api import Page

from . import config, diagnostics, history as historymod, routing, runner, session_ops, slots
from .browser import BrowserManager
from .errors import AllAttemptsFailed, AnonymousNotSupported, ChatMuxError
from .providers import Provider, get_provider
from .routing import as_epoch as _as_epoch, failure_kind as _failure_kind
from .runner import Failed as _Failed, Reading as _Reading, delta as _delta
from .slots import DEFAULT, Slot as _Slot, norm_url as _norm_url
from .tap import NetworkTap, StreamCapture
from .types import AskOptions, ChatResult, StreamEvent

Notify = Callable[[str], None]

__all__ = [
    "ChatMux",
    "ask_sync",
    "AllAttemptsFailed",
    "NetworkTap",
    "get_provider",
    "_Slot",
    "_Reading",
    "_Failed",
    "_delta",
    "_norm_url",
    "_as_epoch",
    "_failure_kind",
]


class ChatMux:
    """The engine behind the CLI, MCP server, HTTP server and background jobs.

    Keeps this process's working tabs (``_slots``) and per-account asyncio locks. ``settings`` is the
    live dict from config.load_settings(); front ends may change it after construction (one-shot CLI
    commands set ``settings["prewarm"] = False`` because the process exits right after the answer).
    """

    def __init__(self, settings: dict[str, Any] | None = None) -> None:
        self.settings = settings or config.load_settings()
        self.browser = BrowserManager(self.settings)
        self._slots: dict[str, _Slot] = {}
        self._locks: dict[str, asyncio.Lock] = {}
        self._flocks: dict[str, FileLock] = {}

    async def __aenter__(self) -> "ChatMux":
        return self

    async def __aexit__(self, *exc: Any) -> None:
        await self.close()

    async def close(self) -> None:
        """Detach from the browser. It keeps running (warm) until the idle watchdog closes it."""
        for slot in self._slots.values():
            await self._drop_slot(slot)
            if slot.account != DEFAULT:
                await self.browser.save_account(slot.provider.name, slot.account)
        self._slots.clear()
        await self.browser.disconnect()

    async def shutdown_browser(self) -> None:
        """Close the shared Chrome itself, for every process using it (not just this one's connection)."""
        for slot in self._slots.values():
            await self._drop_slot(slot)
        self._slots.clear()
        await self.browser.shutdown()

    @staticmethod
    async def _drop_slot(slot: _Slot) -> None:
        await slots.drop_slot(slot)

    # ------------------------------------------------------------------ targets

    @staticmethod
    def resolve(target: str) -> tuple[Provider, str | None]:
        """Parse "provider" / "provider:account". Account is None when not named (any account may be
        used). Raises UnknownProvider (via get_provider) or ChatMuxError for a bad account name."""
        name, account = config.parse_target(target)
        prov = get_provider(name)
        if account is not None and not config.valid_account_name(account):
            raise ChatMuxError(f"Invalid account name {account!r}: use letters, digits, '-', '_' or '.'.")
        return prov, account

    def providers(self) -> list[dict[str, Any]]:
        """Every known provider's info, with its set-up accounts as {account: mode}. No browser work."""
        return routing.providers_info()

    def accounts(self) -> list[dict[str, Any]]:
        """Set-up accounts with their health: available, why not, cooldown end, uses today."""
        return routing.accounts_info()

    def reset_health(self, target: str) -> None:
        """Clear cooldowns and "login expired" marks (one account, or every account of a provider)."""
        prov, account = self.resolve(target)
        config.reset_health(prov.name, account)

    # ------------------------------------------------------------------ setup

    def use_anonymous(self, target: str) -> str:
        """Set the account up in "anonymous" mode (a logged-out session; no browser work)."""
        prov, account = self.resolve(target)
        if not prov.supports_anonymous:
            raise AnonymousNotSupported(f"{prov.title} cannot be used without logging in.")
        account = account or DEFAULT
        config.set_account_state(prov.name, account, "anonymous")
        return f"{prov.name}:{account}"

    async def login(
        self,
        target: str,
        timeout: float = 600,
        user_done: asyncio.Future | None = None,
        notify: Notify | None = None,
    ) -> bool:
        """Open a visible window on the provider's login page and wait until logged in."""
        return await session_ops.login(self, target, timeout=timeout, user_done=user_done, notify=notify)

    async def check_login(self, target: str, require_setup: bool = True) -> bool | None:
        """Whether the account's working tab is logged in: True/False, or None when it can't be told."""
        return await session_ops.check_login(self, target, require_setup=require_setup)

    async def logout(self, target: str) -> None:
        """Forget an account: clears its cookies/storage (default account) or deletes its isolated session."""
        await session_ops.logout(self, target)

    async def open(self, target: str, user_done: asyncio.Future, timeout: float = 3600) -> None:
        """Show the provider in a visible window (change model/settings, pass a captcha, ...)."""
        await session_ops.open_window(self, target, user_done, timeout=timeout)

    async def list_options(self, target: str, cached: bool = False) -> dict[str, Any]:
        """What the provider's UI offers this account (live scan or cached catalog view)."""
        return await session_ops.list_options(self, target, cached=cached)

    # ------------------------------------------------------------------ chat

    async def ask(self, target: str, prompt: str, **kwargs: Any) -> ChatResult:
        """Like stream() (same keyword arguments, same failover and errors) but returns only the final result."""
        result: ChatResult | None = None
        async for ev in self.stream(target, prompt, **kwargs):
            if ev.type == "done":
                result = ev.result
        assert result is not None
        return result

    async def fanout(self, targets: Sequence[str], prompt: str, **kwargs: Any) -> list[ChatResult | Exception]:
        """Ask the same prompt on several providers/accounts concurrently. Errors are returned, not raised."""

        async def one(t: str) -> ChatResult | Exception:
            try:
                return await self.ask(t, prompt, **kwargs)
            except Exception as exc:  # noqa: BLE001
                return exc

        return list(await asyncio.gather(*(one(t) for t in targets)))

    async def batch(
        self, prompts: Sequence[str], targets: Sequence[str] | str, **kwargs: Any
    ) -> list[ChatResult | Exception]:
        """Spread many prompts over every usable account behind ``targets`` (one worker per account)."""
        return await runner.batch(self, prompts, targets, **kwargs)

    def stream(
        self,
        target: str,
        prompt: str,
        *,
        conversation_id: str | None = None,
        new_conversation: bool = True,
        model: str | None = None,
        thinking: str | None = None,
        mode: str | None = None,
        temporary: bool = False,
        save_media: bool = True,
        files: Sequence[str] | None = None,
        attach_mode: str = "auto",
        fallback: Sequence[str] | None = None,
        options: AskOptions | None = None,
        history: Sequence[dict[str, Any]] | None = None,
        tools: Sequence[str] | None = None,
    ) -> AsyncIterator[StreamEvent]:
        """Send ``prompt`` and stream the answer."""
        return runner.stream(
            self,
            target,
            prompt,
            conversation_id=conversation_id,
            new_conversation=new_conversation,
            model=model,
            thinking=thinking,
            mode=mode,
            temporary=temporary,
            save_media=save_media,
            files=files,
            attach_mode=attach_mode,
            fallback=fallback,
            options=options,
            history=history,
            tools=tools,
        )

    def _attempt(
        self,
        prov: Provider,
        plan: historymod.Plan,
        prompt: str,
        uploads: list[str],
        notes: list[str],
        opts: AskOptions,
        keep: bool,
        max_chars: int,
        failures: list[str],
    ) -> AsyncIterator[Any]:
        return runner.attempt(self, prov, plan, prompt, uploads, notes, opts, keep, max_chars, failures)

    def _history(self, op: str, *args: Any) -> None:
        routing.history_op(op, *args)

    def _candidates(
        self, prov: Provider, account: str | None, conversation_id: str | None
    ) -> tuple[list[str], bool]:
        return routing.candidates(prov, account, conversation_id, self.settings.get("routing", "round-robin"))

    def _record_failure(
        self, prov: Provider, account: str, state: dict[str, Any], exc: BaseException, continuing: bool
    ) -> None:
        routing.record_failure(prov, account, state, exc, continuing)

    def _run(
        self,
        prov: Provider,
        account: str,
        state: dict[str, Any],
        prompt: str,
        conversation_id: str | None,
        new_conversation: bool,
        opts: AskOptions,
        uploads: Sequence[str] = (),
    ) -> AsyncIterator[StreamEvent]:
        return runner.run(self, prov, account, state, prompt, conversation_id, new_conversation, opts, uploads)

    def _run_inner(
        self,
        prov: Provider,
        account: str,
        state: dict[str, Any],
        prompt: str,
        conversation_id: str | None,
        new_conversation: bool,
        opts: AskOptions,
        uploads: Sequence[str],
        tl: diagnostics.Timeline,
    ) -> AsyncIterator[StreamEvent]:
        return runner.run_inner(
            self, prov, account, state, prompt, conversation_id, new_conversation, opts, uploads, tl
        )

    async def _wait_started(
        self, prov: Provider, page: Page, cap: StreamCapture, composer: Any, prompt: str, before_dom: str,
        tl: diagnostics.Timeline | None = None,
    ) -> bool | str:
        return await runner.wait_started(self.settings, prov, page, cap, composer, prompt, before_dom, tl)

    async def _acquire(self, prov: Provider, candidates: list[str]) -> tuple[str, asyncio.Lock, FileLock]:
        return await slots.acquire(self.settings, self._locks, self._flocks, prov, candidates)

    def _file_lock(self, prov: Provider, account: str) -> FileLock:
        return slots.file_lock(self._flocks, prov, account)

    async def _pick_setup(self, target: str) -> tuple[Provider, str]:
        return routing.pick_setup(self.resolve, target)

    async def _slot(self, prov: Provider, account: str, conversation_id: str | None = None) -> _Slot:
        return await slots.ensure_slot(self, prov, account, conversation_id=conversation_id, tap_cls=NetworkTap)

    async def _free_page(self, prov: Provider, account: str, conversation_id: str | None = None) -> Page:
        return await slots.free_page(self.browser, self._slots, prov, account, conversation_id=conversation_id)

    async def _use_spare(self, slot: _Slot, url: str) -> None:
        await slots.use_spare(slot, url)

    async def _prewarm(self, slot: _Slot) -> None:
        await slots.prewarm(self, slot, tap_cls=NetworkTap)

    async def _is_fresh(self, slot: _Slot, url: str) -> bool:
        return await slots.is_fresh(slot, url)

    @staticmethod
    async def _goto(page: Page, url: str) -> None:
        await slots.goto(page, url)

    @staticmethod
    def _file_observations(prov: Provider, account: str, page: Page) -> list[dict[str, Any]]:
        return runner.file_observations(prov, account, page)

    # ----------------------------------------------------------- recovery & dev tools

    async def recover(
        self, target: str, conversation_id: str, wait: float = 900, save_media: bool = True
    ) -> ChatResult:
        """Read the latest answer of a conversation from the page, without sending anything."""
        return await session_ops.recover(self, target, conversation_id, wait=wait, save_media=save_media)

    async def _diagnose_failure(
        self, op: str, prov: Provider, account: str, exc: BaseException, note: str = ""
    ) -> None:
        await session_ops.diagnose_failure(self, op, prov, account, exc, note=note)

    async def capture(
        self, target: str, out_path: Path, user_done: asyncio.Future, notify: Notify | None = None
    ) -> int:
        """Record the provider's API traffic (non-GET XHR/fetch + WebSocket frames) to JSONL."""
        return await session_ops.capture(self, target, out_path, user_done, notify=notify)


def ask_sync(target: str, prompt: str, **kwargs: Any) -> ChatResult:
    """Blocking one-shot helper for simple scripts."""

    async def _main() -> ChatResult:
        async with ChatMux() as llm:
            return await llm.ask(target, prompt, **kwargs)

    return asyncio.run(_main())
