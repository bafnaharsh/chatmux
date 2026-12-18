"""Core helpers that need no browser: target parsing, the accounts store and conversation ownership
(``config``), snapshot diffing (``client._delta``), the provider registry and conversation URLs, and the HTTP
server's prompt folding and model-string parsing.

Tests that touch ~/.chatmux point CHATMUX_HOME at a temporary folder, so they never read or change real state.
"""

from __future__ import annotations

import pytest

from chatmux import config
from chatmux.client import ChatMux, _delta
from chatmux.errors import AnonymousNotSupported, UnknownProvider
from chatmux.providers import PROVIDERS, get_provider
from chatmux.server import build_prompt, parse_model
from chatmux.types import AskOptions


@pytest.fixture(autouse=True)
def isolated_home(tmp_path, monkeypatch):
    monkeypatch.setenv("CHATMUX_HOME", str(tmp_path))


def test_parse_target():
    assert config.parse_target("chatgpt") == ("chatgpt", None)
    assert config.parse_target("chatgpt:work") == ("chatgpt", "work")
    with pytest.raises(UnknownProvider):
        ChatMux.resolve("nope")
    prov, acct = ChatMux.resolve("gpt:alt")
    assert prov.name == "chatgpt" and acct == "alt"


def test_accounts_roundtrip():
    llm = ChatMux()
    assert llm.use_anonymous("chatgpt:anon") == "chatgpt:anon"
    assert llm.use_anonymous("gemini") == "gemini:default"
    config.set_account_state("chatgpt", "work", "login")
    assert set(config.accounts_for("chatgpt")) == {"anon", "work"}
    assert {a["target"] for a in llm.accounts()} == {"chatgpt:anon", "chatgpt:work", "gemini:default"}
    config.set_account_state("chatgpt", "anon", None)
    assert set(config.accounts_for("chatgpt")) == {"work"}
    with pytest.raises(AnonymousNotSupported):
        llm.use_anonymous("claude")


def test_conversation_owner():
    config.remember_conversation("abc", "chatgpt", "work")
    assert config.conversation_owner("abc")["account"] == "work"
    assert config.conversation_owner("zzz") is None


def test_delta():
    assert _delta("Hello wor", "Hello") == (" wor", "Hello wor")
    # earlier text re-rendered: keep going from the printed position, never repeat
    assert _delta("Hello, World!", "Hello wor") == ("rld!", "Hello, World!")
    assert _delta("Hi", "Hello") == ("", "Hello")


def test_provider_registry():
    assert len(PROVIDERS) >= 12
    for p in PROVIDERS.values():
        assert p.home_url.startswith("https://")
        assert p.stream_pattern
        assert p.owns_url(p.home_url)
        assert p.new_chat_url(AskOptions()).startswith("https://")
    assert get_provider("ChatGPT.com").name == "chatgpt"


def test_conversation_urls():
    cg = get_provider("chatgpt")
    assert cg.conversation_id_from_url("https://chatgpt.com/c/6b1c54fe-a25c-83ea-84c7-ac9fea56f119") == (
        "6b1c54fe-a25c-83ea-84c7-ac9fea56f119"
    )
    assert cg.conversation_id_from_url("https://chatgpt.com/uc/6b1c54fe-a25c-83ea-84c7-ac9fea56f119")
    assert get_provider("gemini").conversation_id_from_url("https://gemini.google.com/app/a1a921a34335fb57") == (
        "a1a921a34335fb57"
    )
    url = cg.new_chat_url(AskOptions(model="gpt-x", temporary=True, mode="search"))
    assert "model=gpt-x" in url and "temporary-chat=true" in url and "hints=search" in url


def test_build_prompt():
    msgs = [
        {"role": "system", "content": "Be terse."},
        {"role": "user", "content": "What is 2+2?"},
        {"role": "assistant", "content": "4"},
        {"role": "user", "content": [{"type": "text", "text": "And 3+3?"}]},
    ]
    p = build_prompt(msgs, continuing=False)
    assert "Be terse." in p and "User: What is 2+2?" in p and "Assistant: 4" in p and p.endswith("And 3+3?")
    assert build_prompt(msgs, continuing=True) == "And 3+3?"
    assert build_prompt([{"role": "user", "content": "hi"}], continuing=False) == "hi"
    with pytest.raises(ValueError):
        build_prompt([], continuing=False)


def test_parse_model():
    assert parse_model("gemini:work/deeper") == ("gemini:work", "deeper")
    assert parse_model("chatgpt") == ("chatgpt", None)


def test_account_name_validation_and_delete_no_mkdir(tmp_path):
    from chatmux import client, errors

    assert not config.valid_account_name(".")
    assert not config.valid_account_name("..")
    assert config.valid_account_name("work-1")
    config.set_account_state("chatgpt", "missing", None)
    assert not (tmp_path / "accounts" / "chatgpt").exists()
    assert errors.AllAttemptsFailed is client.AllAttemptsFailed
