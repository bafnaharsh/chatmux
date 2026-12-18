"""Tests for conversation transcripts and provider handoff (history.py, and ChatMux.stream's use of it).

Offline: ``home`` points CHATMUX_HOME at a temporary folder; stream-level tests replace ChatMux._run with
``FakeSites``, which plays every site: it records what each attempt was sent (target, conversation, new chat,
prompt, uploads) and answers with a canned text, or raises a planned error. No browser starts.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from chatmux import config, history
from chatmux.client import AllAttemptsFailed, ChatMux
from chatmux.errors import AttachmentError, HandoffUnavailable, ResponseError, UsageLimit
from chatmux.types import ChatResult, StreamEvent


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("CHATMUX_HOME", str(tmp_path / "home"))
    monkeypatch.setattr(history, "_last_prune", 1e18)  # no pruning mid-test
    return tmp_path / "home"


def record(cid: str, target: str, prompt: str, answer: str, plan: history.Plan | None = None, **kw: Any) -> None:
    history.begin(cid, target, prompt, kw.get("uploads", []), plan)
    assert history.finish(cid, target, answer, kw.get("media", []))


def remember(cid: str, target: str) -> None:
    p, a = target.split(":")
    config.remember_conversation(cid, p, a)


# ------------------------------------------------------------------ store

def test_begin_finish_records_a_thread(home):
    history.begin("p1", "perplexity:default", "What is X?", [], history.Plan("new"))
    t = history.thread_of("p1")
    assert t["turns"] == [] and "p1" in t["pending"]  # nothing recorded until the answer arrives
    assert history.finish("p1", "perplexity:default", "X is Y.")
    t = history.thread_of("p1")
    assert [x["role"] for x in t["turns"]] == ["user", "assistant"]
    assert t["head"] == "p1" and t["natives"]["p1"]["seen"] == 2 and not t["partial"]
    assert t["pending"] == {}
    assert history.finish("p1", "perplexity:default", "again") is False  # nothing pending any more
    assert history.last_conversation() == "p1"


def test_continuing_an_unknown_chat_marks_the_thread_partial(home):
    record("x1", "claude:default", "go on", "ok", history.Plan("native", "x1"))
    assert history.thread_of("x1")["partial"] is True


def test_long_turns_are_capped(home, monkeypatch):
    monkeypatch.setattr(history, "MAX_TURN_CHARS", 100)
    record("p1", "perplexity:default", "q" * 500, "a" * 500, history.Plan("new"))
    t = history.thread_of("p1")["turns"]
    assert len(t[0]["text"]) < 200 and "400 more characters not kept" in t[0]["text"]


def test_from_messages_drops_the_new_prompt_and_keeps_instructions():
    turns = history.from_messages([
        {"role": "system", "content": "Be brief."},
        {"role": "user", "content": "Hi"},
        {"role": "assistant", "content": [{"type": "text", "text": "Hello"}]},
        {"role": "user", "content": "New question"},
    ])
    assert [(t["role"], t["text"]) for t in turns] == [
        ("user", "(Instructions) Be brief."), ("user", "Hi"), ("assistant", "Hello")]
    assert history.from_messages([{"role": "user", "content": "only"}]) is None


def test_mtime_sort_key_ignores_a_vanished_file(tmp_path):
    assert history._mtime(tmp_path / "gone.json") == 0.0


def test_history_reads_skip_unreadable_thread_files(home, monkeypatch):
    record("p1", "perplexity:default", "q", "a", history.Plan("new"))
    bad = history.history_dir() / "threads" / "bad.json"
    bad.write_text("{}", encoding="utf-8")
    bad.touch()  # newest, so it sorts first and is tried first
    real = config._read_json

    def read(p, default):
        if Path(p).name == bad.name:
            raise PermissionError("locked by another process")
        return real(p, default)

    monkeypatch.setattr(config, "_read_json", read)
    assert history.last_conversation() == "p1"
    assert [r["conversation_id"] for r in history.list_threads()] == ["p1"]
    assert history.thread_of("p1")["head"] == "p1"


def test_thread_of_and_plans_survive_permission_errors(home, monkeypatch):
    record("p1", "perplexity:default", "q", "a", history.Plan("new"))
    remember("p1", "perplexity:default")
    real = config._read_json
    index = history.history_dir() / "index.json"
    thread_file = history._thread_path("p1")

    def read(p, default):
        if Path(p) == index:
            raise PermissionError("index locked")
        return real(p, default)

    monkeypatch.setattr(config, "_read_json", read)
    assert history.thread_of("p1") is None
    # without the thread it falls back to the owner map: native same account, handoff error elsewhere
    (plan,) = history.plans("p1", "perplexity", None)
    assert plan.action == "native" and plan.conversation_id == "p1"
    with pytest.raises(HandoffUnavailable):
        history.plans("p1", "claude", None)

    # an unreadable owner map is treated like an unknown conversation rather than failing the ask
    def deny(*a, **k):
        raise PermissionError("owner map locked")

    monkeypatch.setattr(config, "conversation_owner", deny)
    (plan,) = history.plans("zzz", "claude", "work")
    assert plan.action == "native" and plan.conversation_id == "zzz"

    # a locked thread file read is ignored too
    monkeypatch.setattr(config, "_read_json", real)
    monkeypatch.setattr(config, "_read_json", lambda p, d: (_ for _ in ()).throw(PermissionError("locked"))
                        if Path(p) == thread_file else real(p, d))
    assert history.thread_of("p1") is None


# ------------------------------------------------------------------ planning

def test_same_target_continues_natively(home):
    remember("p1", "perplexity:default")
    record("p1", "perplexity:default", "q", "a", history.Plan("new"))
    (plan,) = history.plans("p1", "perplexity", None)
    assert (plan.action, plan.conversation_id, plan.account) == ("native", "p1", "default")
    (plan,) = history.plans("p1", "perplexity", "default")
    assert plan.action == "native"


def test_other_provider_or_account_gets_a_full_handoff(home):
    remember("p1", "perplexity:default")
    record("p1", "perplexity:default", "q", "a", history.Plan("new"))
    (plan,) = history.plans("p1", "claude", None)
    assert (plan.action, plan.conversation_id, plan.from_target) == ("full", None, "perplexity:default")
    assert len(plan.turns) == 2
    (plan,) = history.plans("p1", "perplexity", "work")  # another login of the same site can't open it either
    assert plan.action == "full" and plan.account == "work"


def test_old_id_follows_the_conversation_to_its_head(home):
    remember("p1", "perplexity:default")
    record("p1", "perplexity:default", "q1", "a1", history.Plan("new"))
    full = history.plans("p1", "claude", None)[0]
    record("c1", "claude:default", "q2", "a2", full)
    (plan,) = history.plans("p1", "claude", None)  # the caller still names the first id
    assert (plan.action, plan.conversation_id) == ("native", "c1")
    assert "moved on to c1" in plan.notes()[0]


def test_switching_back_sends_only_what_the_chat_missed(home):
    remember("p1", "perplexity:default")
    record("p1", "perplexity:default", "q1", "a1", history.Plan("new"))
    record("c1", "claude:default", "q2", "a2", history.plans("p1", "claude", None)[0])
    delta, full = history.plans("c1", "perplexity", None)
    assert (delta.action, delta.conversation_id, delta.account) == ("delta", "p1", "default")
    assert [t["text"] for t in delta.turns] == ["q2", "a2"]
    assert full.action == "full" and len(full.turns) == 4  # used if the old chat can't be reopened
    msg = delta.message("q3", 60000)
    assert "q2" in msg and "a2" in msg and "q1" not in msg and msg.endswith("My next message:\nq3")


def test_unknown_conversation_continues_as_before(home):
    (plan,) = history.plans("zzz", "claude", None)
    assert (plan.action, plan.conversation_id) == ("native", "zzz")


def test_conversation_elsewhere_without_transcript(home):
    remember("p1", "perplexity:default")
    with pytest.raises(HandoffUnavailable, match="no transcript"):
        history.plans("p1", "claude", None)
    seed = history.from_messages([{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello"},
                                  {"role": "user", "content": "next"}])
    (plan,) = history.plans("p1", "claude", None, seed=seed)
    assert plan.action == "full" and plan.seed and "Hello" in plan.message("next", 9000)
    assert "the messages you sent" in plan.notes()[0]


# ------------------------------------------------------------------ the handoff message

def test_full_message_pins_the_opening_request_and_never_cuts_the_new_prompt():
    turns = [{"role": "user", "text": "TASK: build a parser"}, {"role": "assistant", "text": "ok"}]
    for i in range(40):
        turns += [{"role": "user", "text": f"step {i} " + "x" * 900}, {"role": "assistant", "text": f"done {i} " + "y" * 900}]
    plan = history.Plan("full", turns=turns, from_target="chatgpt:default")
    new = "NEW PROMPT " * 2000  # longer than the budget on its own
    msg = plan.message(new, 20000)
    assert msg.endswith(new) and "TASK: build a parser" in msg and "done 39" in msg
    assert plan.omitted > 0 and f"{plan.omitted} earlier messages left out" in msg
    assert "chatgpt:default" in msg and "left out to fit handoff_max_chars" in plan.notes()[0]


def test_render_keeps_newest_and_the_end_of_a_partly_fitting_message():
    turns = [{"role": "user", "text": "first"}] + [{"role": "assistant", "text": f"w{i} " * 700} for i in range(3)]
    body, omitted = history.render(turns, 4000, pin_first=True)
    assert body.startswith("[User]\nfirst") and "w2" in body
    assert "[... beginning of this message left out ...]" in body
    assert omitted == 1 and "[... 1 earlier messages left out to fit ...]" in body
    body, omitted = history.render(turns[:2], 100_000, pin_first=False)
    assert omitted == 0 and "left out" not in body


def test_one_huge_message_is_shortened_in_the_middle():
    body, _ = history.render([{"role": "user", "text": "A" * 50_000 + "END"}], 12_000, pin_first=False)
    assert len(body) < 13_000 and body.endswith("END") and "characters left out" in body


def test_carried_files_are_existing_earlier_uploads_and_media(tmp_path):
    a, b = tmp_path / "a.png", tmp_path / "b.pdf"
    a.write_bytes(b"x")
    b.write_bytes(b"x")
    turns = [{"role": "user", "text": "see", "uploads": [str(a), str(tmp_path / "gone.png")]},
             {"role": "assistant", "text": "made", "media": [str(b)]}]
    assert history.carried_files(turns) == [str(b), str(a)]
    assert history.carried_files(turns, exclude=[str(a)]) == [str(b)]
    plan = history.Plan("full", turns=turns, from_target="chatgpt:default")
    assert "attached again: b.pdf, a.png" in plan.message("go", 60000) and plan.carried == [str(b), str(a)]


def test_format_thread_marks_switches(home):
    remember("p1", "perplexity:default")
    record("p1", "perplexity:default", "q1", "a1", history.Plan("new"))
    record("c1", "claude:default", "q2", "a2", history.plans("p1", "claude", None)[0])
    out = history.format_thread(history.thread_of("p1"))
    assert "handed off to claude:default (from perplexity:default, 2 messages carried)" in out
    rows = history.list_threads()
    assert rows[0]["conversation_id"] == "c1" and rows[0]["messages"] == 4 and rows[0]["switches"] == 1


# ------------------------------------------------------------------ stream()

class FakeSites:
    """Stands in for ChatMux._run. ``plan`` maps "provider:account" to a list of outcomes, used in order:
    an exception to raise before any text, or ("text", conversation id) to answer. Every call is logged."""

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []
        self.plan: dict[str, list[Any]] = {}
        self.n = 0

    async def __call__(self, prov, account, state, prompt, conversation_id, new_conversation, opts, uploads=()):
        target = f"{prov.name}:{account}"
        self.calls.append({"target": target, "conv": conversation_id, "new": new_conversation, "prompt": prompt,
                           "uploads": list(uploads)})
        outcome = (self.plan.get(target) or [None]).pop(0) if self.plan.get(target) else None
        if isinstance(outcome, BaseException):
            raise outcome
        self.n += 1
        cid = conversation_id or f"{prov.name[0]}{self.n}"
        text = outcome[0] if outcome else f"answer {self.n} from {target}"
        yield StreamEvent("conversation", cid)
        yield StreamEvent("text", text)
        yield StreamEvent("done", result=ChatResult(provider=prov.name, account=account, text=text, conversation_id=cid))


@pytest.fixture
def sites(home):
    for p in ("perplexity", "claude", "deepseek"):
        config.set_account_state(p, "default", "anonymous")
    config.set_account_state("claude", "work", "login")
    return FakeSites()


@pytest.fixture
def llm(sites):
    settings = dict(config.DEFAULT_SETTINGS)
    settings.update(prewarm=False, diagnostics="off")
    w = ChatMux(settings=settings)
    w._run = sites  # type: ignore[method-assign]
    return w


async def test_follow_up_on_another_provider_is_handed_off(llm, sites):
    r1 = await llm.ask("perplexity", "Plan a trip to Rome")
    r2 = await llm.ask("claude", "Make it 3 days", conversation_id=r1.conversation_id)
    call = sites.calls[-1]
    assert call["target"] == "claude:default" and call["conv"] is None and call["new"] is True
    assert "Plan a trip to Rome" in call["prompt"] and r1.text in call["prompt"]
    assert call["prompt"].endswith("My next message:\nMake it 3 days")
    assert r2.meta["handoff"]["strategy"] == "full" and r2.meta["handoff"]["from"] == "perplexity:default"
    assert any("Handed off from perplexity:default" in w for w in r2.warnings)
    t = history.thread_of(r2.conversation_id)
    assert t["head"] == r2.conversation_id and len(t["turns"]) == 4
    assert t["turns"][2]["text"] == "Make it 3 days"  # what the user sent, not the handoff framing


async def test_a_to_b_to_a_returns_with_only_the_missed_turns(llm, sites):
    r1 = await llm.ask("perplexity", "q1")
    r2 = await llm.ask("claude", "q2", conversation_id=r1.conversation_id)
    r3 = await llm.ask("perplexity", "q3", conversation_id=r2.conversation_id)
    call = sites.calls[-1]
    assert call["conv"] == r1.conversation_id  # Perplexity's own chat, reopened
    assert "q2" in call["prompt"] and r2.text in call["prompt"] and "q1" not in call["prompt"]
    assert r3.meta["handoff"]["strategy"] == "delta" and r3.conversation_id == r1.conversation_id
    # and onward to Claude again: its chat missed q3 only
    await llm.ask("claude", "q4", conversation_id=r1.conversation_id)
    call = sites.calls[-1]
    assert call["conv"] == r2.conversation_id and "q3" in call["prompt"] and "q2" not in call["prompt"]
    assert len(history.thread_of(r1.conversation_id)["turns"]) == 8


async def test_same_provider_follow_up_is_plain(llm, sites):
    r1 = await llm.ask("perplexity", "q1")
    r2 = await llm.ask("perplexity", "q2", conversation_id=r1.conversation_id)
    assert sites.calls[-1]["prompt"] == "q2" and sites.calls[-1]["conv"] == r1.conversation_id
    assert "handoff" not in r2.meta and not r2.warnings


async def test_named_other_account_is_a_handoff(llm, sites):
    r1 = await llm.ask("claude", "q1")  # claude: routes to default or work
    other = "work" if r1.account == "default" else "default"
    r2 = await llm.ask(f"claude:{other}", "q2", conversation_id=r1.conversation_id)
    assert sites.calls[-1]["conv"] is None and r2.meta["handoff"]["strategy"] == "full"


async def test_failed_reopen_of_the_old_chat_falls_back_to_a_full_handoff(llm, sites):
    r1 = await llm.ask("perplexity", "q1")
    r2 = await llm.ask("claude", "q2", conversation_id=r1.conversation_id)
    sites.plan["perplexity:default"] = [ResponseError("Perplexity could not reopen conversation p1")]
    r3 = await llm.ask("perplexity", "q3", conversation_id=r2.conversation_id)
    delta, full = sites.calls[-2:]
    assert delta["conv"] == r1.conversation_id and full["conv"] is None and "q1" in full["prompt"]
    assert r3.meta["handoff"]["strategy"] == "full"
    assert any("failed over from perplexity:default" in w for w in r3.warnings)


async def test_follow_up_fails_over_to_a_fallback_by_handoff(llm, sites):
    r1 = await llm.ask("perplexity", "q1")
    sites.plan["perplexity:default"] = [UsageLimit("perplexity:default", "out of messages")]
    r2 = await llm.ask("perplexity", "q2", conversation_id=r1.conversation_id, fallback=["deepseek"])
    assert r2.provider == "deepseek" and r2.meta["handoff"]["strategy"] == "full"
    assert "q1" in sites.calls[-1]["prompt"] and sites.calls[-1]["prompt"].endswith("q2")


async def test_follow_up_without_fallback_still_raises_its_own_error(llm, sites):
    r1 = await llm.ask("perplexity", "q1")
    sites.plan["perplexity:default"] = [UsageLimit("perplexity:default", "out of messages")]
    with pytest.raises(UsageLimit):
        await llm.ask("perplexity", "q2", conversation_id=r1.conversation_id)


async def test_failed_handoff_records_nothing_and_is_redone(llm, sites):
    r1 = await llm.ask("perplexity", "q1")
    sites.plan["deepseek:default"] = [ResponseError("server error", status=500)]
    with pytest.raises(ResponseError):
        await llm.ask("deepseek", "q2", conversation_id=r1.conversation_id)
    assert len(history.thread_of(r1.conversation_id)["turns"]) == 2
    r2 = await llm.ask("deepseek", "q2", conversation_id=r1.conversation_id)
    assert r2.meta["handoff"]["strategy"] == "full" and "q1" in sites.calls[-1]["prompt"]


async def test_refused_earlier_files_are_dropped_not_fatal(llm, sites, tmp_path):
    pic = tmp_path / "chart.png"
    pic.write_bytes(b"\x89PNG")
    r1 = await llm.ask("perplexity", "look at this", files=[str(pic)])
    sites.plan["claude:default"] = [AttachmentError("uploads need a login")]
    sites.plan["claude:work"] = [AttachmentError("uploads need a login")]
    r2 = await llm.ask("claude:default", "and now?", conversation_id=r1.conversation_id)
    first, retry = sites.calls[-2:]
    assert first["uploads"] == [str(pic)] and retry["uploads"] == []
    assert "attached again" not in retry["prompt"]
    assert any("did not take the conversation's earlier files" in w for w in r2.warnings)


async def test_temporary_and_history_off_keep_no_transcript(llm, sites):
    r1 = await llm.ask("perplexity", "secret", temporary=True)
    assert history.thread_of(r1.conversation_id) is None
    llm.settings["history"] = False
    r2 = await llm.ask("perplexity", "also secret")
    assert history.thread_of(r2.conversation_id) is None
    with pytest.raises(HandoffUnavailable):
        await llm.ask("claude", "next", conversation_id=r2.conversation_id)


async def test_api_messages_seed_a_handoff_without_a_transcript(llm, sites):
    llm.settings["history"] = False
    r1 = await llm.ask("perplexity", "Hi")
    llm.settings["history"] = True
    msgs = [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": r1.text},
            {"role": "user", "content": "And then?"}]
    r2 = await llm.ask("claude", "And then?", conversation_id=r1.conversation_id, history=msgs)
    assert r1.text in sites.calls[-1]["prompt"] and r2.meta["handoff"]["strategy"] == "full"
    assert len(history.thread_of(r2.conversation_id)["turns"]) == 4  # the seed became the thread


async def test_last_continues_the_newest_conversation_anywhere(llm, sites):
    await llm.ask("deepseek", "older")
    r1 = await llm.ask("perplexity", "newest")
    await llm.ask("claude", "next", conversation_id="last")
    assert "newest" in sites.calls[-1]["prompt"] and "older" not in sites.calls[-1]["prompt"]
    assert history.last_conversation() != r1.conversation_id  # the claude chat is the newest now


async def test_answer_lost_mid_stream_stays_pending_until_recovered(llm, sites):
    async def sent_then_timeout(prov, account, state, prompt, conversation_id, new_conversation, opts, uploads=()):
        yield StreamEvent("conversation", "p9")
        raise ResponseError("Timed out", conversation_id="p9")

    llm._run = sent_then_timeout  # type: ignore[method-assign]
    with pytest.raises(ResponseError):
        await llm.ask("perplexity", "slow question")
    t = history.thread_of("p9")
    assert t["turns"] == [] and t["pending"]["p9"]["prompt"] == "slow question"
    assert history.finish("p9", "perplexity:default", "the recovered answer")  # what recover() calls
    assert [x["text"] for x in history.thread_of("p9")["turns"]] == ["slow question", "the recovered answer"]


async def test_every_target_failing_reports_all_attempts(llm, sites):
    r1 = await llm.ask("perplexity", "q1")
    sites.plan["claude:default"] = [ResponseError("bad gateway", status=502)]
    sites.plan["claude:work"] = [ResponseError("bad gateway", status=502)]
    sites.plan["deepseek:default"] = [ResponseError("bad gateway", status=502)]
    with pytest.raises(AllAttemptsFailed):
        await llm.ask("claude", "q2", conversation_id=r1.conversation_id, fallback=["deepseek"])


# ------------------------------------------------------------------ front ends

class RecordingLLM:
    """For the HTTP app: records ask keyword arguments."""

    def __init__(self) -> None:
        self.kw: list[dict[str, Any]] = []

    async def close(self) -> None:
        pass

    async def ask(self, target: str, prompt: str, **kw: Any) -> ChatResult:
        self.kw.append(kw)
        return ChatResult(provider=target, text="ok", conversation_id="c-new")


def test_http_follow_up_passes_the_client_messages_as_history(home, monkeypatch):
    from fastapi.testclient import TestClient

    from chatmux import server

    fake = RecordingLLM()
    monkeypatch.setattr(server, "ChatMux", lambda: fake)
    msgs = [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello"},
            {"role": "user", "content": "next"}]
    with TestClient(server.create_app()) as client:
        assert client.post("/v1/chat/completions", json={"model": "claude", "messages": msgs,
                                                         "conversation_id": "p1"}).status_code == 200
        assert client.post("/v1/chat/completions", json={"model": "claude", "messages": msgs}).status_code == 200
        assert fake.kw[0]["history"] == msgs and "history" not in fake.kw[1]
        assert client.get("/v1/history").json() == {"conversations": []}
        assert client.get("/v1/history/p1").status_code == 404
        remember("p1", "perplexity:default")
        record("p1", "perplexity:default", "q", "a", history.Plan("new"))
        assert client.get("/v1/history").json()["conversations"][0]["conversation_id"] == "p1"
        body = client.get("/v1/history/p1").json()
        assert body["head"] == "p1" and "pending" not in body


def test_http_handoff_unavailable_is_a_409(home, monkeypatch):
    from fastapi.testclient import TestClient

    from chatmux import server

    class Raising(RecordingLLM):
        async def ask(self, target: str, prompt: str, **kw: Any) -> ChatResult:
            raise HandoffUnavailable("no transcript")

    monkeypatch.setattr(server, "ChatMux", lambda: Raising())
    with TestClient(server.create_app()) as client:
        resp = client.post("/v1/chat/completions", json={"model": "claude", "conversation_id": "p1",
                                                         "messages": [{"role": "user", "content": "x"}]})
    assert resp.status_code == 409 and resp.json()["error"]["type"] == "handoff_unavailable"


def test_mcp_history_tool_and_handoff_field(home):
    import asyncio

    from chatmux import mcp_server

    assert asyncio.run(mcp_server.conversation_history()) == {"conversations": []}
    assert "error" in asyncio.run(mcp_server.conversation_history("p1"))
    remember("p1", "perplexity:default")
    record("p1", "perplexity:default", "q", "a", history.Plan("new"))
    out = asyncio.run(mcp_server.conversation_history("p1"))
    assert out["head"] == "p1" and "pending" not in out
    r = ChatResult(provider="claude", text="t", meta={"handoff": {"strategy": "full"}, "internal": 1})
    d = mcp_server._result(r, include_reasoning=False)
    assert d["handoff"] == {"strategy": "full"} and "meta" not in d
    assert "hands the conversation over" in mcp_server.INSTRUCTIONS


def run_cli(argv: list[str]) -> int:
    from chatmux import cli

    with pytest.raises(SystemExit) as e:
        cli.main(argv)
    return e.value.code


def test_cli_history(home, capsys):
    assert run_cli(["history"]) == 0
    remember("p1", "perplexity:default")
    record("p1", "perplexity:default", "Plan a trip", "Rome it is", history.Plan("new"))
    record("c1", "claude:default", "3 days", "Day 1...", history.plans("p1", "claude", None)[0])
    capsys.readouterr()
    assert run_cli(["history"]) == 0
    out = capsys.readouterr().out
    assert "c1" in out and "claude:default" in out and "1 switch" in out
    assert run_cli(["history", "p1"]) == 0
    out = capsys.readouterr().out
    assert "handed off to claude:default" in out and "Rome it is" in out
    assert run_cli(["history", "nope"]) == 2
