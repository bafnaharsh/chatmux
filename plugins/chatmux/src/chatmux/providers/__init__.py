"""Provider registry: every supported chat site, by name.

``PROVIDERS`` holds one adapter instance per site, shared by all accounts and concurrent asks (so
adapters keep no per-answer state; that lives in the parser from ``make_parser``). ``get_provider``
resolves a name or alias case-insensitively. A new adapter is not reachable until it is added to the
tuple below; ``ALIASES`` keys must be lowercase. See ``base.py`` for the full "Adding a provider" list.

Maturity lifecycle (``Provider.status``):
* ``verified``: chatgpt, gemini, and perplexity have live-verified core flows (``verified_scopes``).
* ``partial``: some scopes verified, others still unverified.
* ``experimental``: claude, deepseek, qwen, and the ``generic.py`` sites, written from public format notes.
"""

from __future__ import annotations

from ..errors import UnknownProvider
from .base import Provider, ProviderStatus, StreamParser
from .chatgpt import ChatGPT
from .claude import Claude
from .deepseek import DeepSeek
from .gemini import Gemini
from .generic import Copilot, DuckAI, Grok, Kimi, Mistral, ZAI
from .perplexity import Perplexity
from .qwen import Qwen

PROVIDERS: dict[str, Provider] = {
    p.name: p
    for p in (
        ChatGPT(), Claude(), Gemini(), Perplexity(), DeepSeek(), Qwen(),
        Grok(), Mistral(), Kimi(), ZAI(), Copilot(), DuckAI(),
    )
}

VERIFIED_PROVIDERS: dict[str, Provider] = {
    k: p for k, p in PROVIDERS.items() if p.status == "verified"
}
EXPERIMENTAL_PROVIDERS: dict[str, Provider] = {
    k: p for k, p in PROVIDERS.items() if p.status == "experimental"
}

# Alternative names users type (vendor, model family, domain) -> registry name. Keys are lowercase.
ALIASES = {
    "openai": "chatgpt", "gpt": "chatgpt", "chat.openai.com": "chatgpt", "chatgpt.com": "chatgpt",
    "anthropic": "claude", "claude.ai": "claude",
    "google": "gemini", "bard": "gemini", "gemini.google.com": "gemini",
    "pplx": "perplexity", "perplexity.ai": "perplexity",
    "ds": "deepseek", "chat.deepseek.com": "deepseek",
    "tongyi": "qwen", "chat.qwen.ai": "qwen",
    "xai": "grok", "grok.com": "grok",
    "lechat": "mistral", "le-chat": "mistral",
    "moonshot": "kimi",
    "glm": "zai", "z.ai": "zai", "zhipu": "zai",
    "bing": "copilot", "microsoft": "copilot",
    "duck": "duckai", "ddg": "duckai", "duck.ai": "duckai",
}


def get_provider(name: str) -> Provider:
    """The adapter for a provider name or alias (without the ``:account`` suffix); UnknownProvider if none."""
    key = (name or "").strip().lower()
    key = ALIASES.get(key, key)
    if key not in PROVIDERS:
        raise UnknownProvider(f"Unknown provider '{name}'. Available: {', '.join(PROVIDERS)}")
    return PROVIDERS[key]


def list_providers(*, include_experimental: bool = True) -> list[Provider]:
    """Registered provider adapters, optionally excluding ``experimental`` ones."""
    if include_experimental:
        return list(PROVIDERS.values())
    return [p for p in PROVIDERS.values() if p.status != "experimental"]


__all__ = [
    "EXPERIMENTAL_PROVIDERS",
    "PROVIDERS",
    "Provider",
    "ProviderStatus",
    "StreamParser",
    "VERIFIED_PROVIDERS",
    "get_provider",
    "list_providers",
]
