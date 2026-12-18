"""Tests for routing/health, attachments, background jobs, council/task helpers and server helpers.

Everything runs offline. The ``home`` fixture points CHATMUX_HOME at a temporary folder. Councils and tasks run
against ``FakeLLM``, which returns canned answers, so the flow (anonymised labels, debate rounds, judge, verdict
tally) is tested without any site. Job tests exercise the JSON store and dead-worker detection without spawning
a real worker.
"""

from __future__ import annotations

import asyncio
import base64
import datetime as dt
import json
import time
from pathlib import Path

import pytest

from chatmux import config, files, health, jobs
from chatmux.client import _failure_kind, _norm_url, _as_epoch
from chatmux.errors import (
    AttachmentError,
    BrowserError,
    JobNotFound,
    NotLoggedIn,
    ResponseError,
    SendFailed,
    UsageLimit,
    ChatMuxError,
)
from chatmux.providers import get_provider
from chatmux.server import extract_images
from chatmux.tasks import (
    CouncilResult,
    PanelAnswer,
    council,
    debate_prompt,
    judge_prompt,
    parse_verdict,
    run_task,
    task_prompt,
)
from chatmux.types import ChatResult

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("CHATMUX_HOME", str(tmp_path / "home"))
    return tmp_path / "home"


# ------------------------------------------------------------------ health / routing

NOW = 1_800_000_000.0


def test_limit_snippet_and_reset_parsing():
    page = "Some header\nYou've reached our limit of messages per hour. Please try again later.\nfooter"
    snip = health.limit_snippet(page)
    assert snip and "reached our limit" in snip
    assert health.limit_snippet("A normal answer about rate limiting in APIs") is None
    assert health.parse_reset_time("try again in 3 hours", NOW) == NOW + 3 * 3600
    assert health.parse_reset_time("Try again in 45 minutes", NOW) == NOW + 45 * 60
    at = health.parse_reset_time("You can send more messages after 4:15 PM", NOW)
    assert at and dt.datetime.fromtimestamp(at).strftime("%H:%M") == "16:15" and at > NOW
    tomorrow = health.parse_reset_time("limit resets tomorrow", NOW)
    assert tomorrow and tomorrow > NOW
    assert health.parse_reset_time("no time here", NOW) is None


def test_order_accounts_strategies():
    accts = {
        "default": {"mode": "login", "health": {"last_used": NOW - 10, "day": health.today(), "uses_today": 9}},
        "b": {"mode": "login", "health": {"last_used": NOW - 100, "day": health.today(), "uses_today": 1}},
        "c": {"mode": "anonymous"},
        "cool": {"mode": "login", "health": {"cooldown_until": NOW + 60, "reason": "usage limit"}},
        "expired": {"mode": "login", "health": {"needs_login": True}},
    }
    usable, skipped = health.order_accounts(accts, "round-robin", NOW)
    assert usable == ["c", "b", "default"]  # never used first, then least recently used
    assert {s[0]: s[1] for s in skipped} == {"cool": "usage limit", "expired": "login expired"}
    assert health.order_accounts(accts, "fill-first", NOW)[0][0] == "default"
    assert health.order_accounts(accts, "least-used", NOW)[0] == ["c", "b", "default"]
    # cooldown over -> usable again
    assert "cool" in health.order_accounts(accts, "round-robin", NOW + 61)[0]


def test_failure_backoff_and_success_reset():
    h = health.after_failure({}, "send failed", base_cooldown=60, now=NOW)
    assert h["fails"] == 1 and h["cooldown_until"] == NOW + 60
    h = health.after_failure(h, "send failed", base_cooldown=60, now=NOW)
    assert h["cooldown_until"] == NOW + 120  # doubles
    for _ in range(20):
        h = health.after_failure(h, "x", base_cooldown=60, now=NOW)
    assert h["cooldown_until"] == NOW + 6 * 3600  # capped
    h = health.after_failure(h, "limit", until=NOW + 5, now=NOW)
    assert h["cooldown_until"] == NOW + 5  # a known reset time wins
    ok = health.after_success(h, now=NOW)
    assert "cooldown_until" not in ok and ok["fails"] == 0 and ok["uses_today"] >= 1


def test_record_success_and_failure_roundtrip(home):
    config.set_account_state("chatgpt", "default", "anonymous")
    config.record_failure("chatgpt", "default", "usage limit", until=time.time() + 600)
    ok, why, until = health.is_available(config.account_state("chatgpt", "default"))
    assert not ok and why == "usage limit" and until
    config.reset_health("chatgpt")
    assert health.is_available(config.account_state("chatgpt", "default"))[0]
    config.record_success("chatgpt", "default", "conv-1")
    st = config.account_state("chatgpt", "default")
    assert st["last_conversation"] == "conv-1" and st["health"]["uses_today"] == 1


def test_failure_kinds():
    assert _failure_kind(UsageLimit("chatgpt:a")) == "account"
    assert _failure_kind(NotLoggedIn("claude")) == "account"
    assert _failure_kind(SendFailed("x")) == "account"
    assert _failure_kind(ResponseError("x", 403)) == "account"
    assert _failure_kind(ResponseError("x", 500)) == "provider"
    assert _failure_kind(ResponseError("timed out", None, "conv-1")) is None  # sent: recover, don't resend
    assert _failure_kind(BrowserError("blocked")) == "provider"
    assert _failure_kind(AttachmentError("no uploads")) == "provider"
    assert _failure_kind(ValueError("bad")) is None
    assert _failure_kind(ChatMuxError("other")) is None


def test_small_client_helpers():
    assert _norm_url("https://chatgpt.com/#x") == _norm_url("https://chatgpt.com")
    assert _as_epoch(1_800_000_000_000) == 1_800_000_000.0
    assert _as_epoch(1_800_000_000) == 1_800_000_000.0
    assert _as_epoch("2027-01-01T00:00:00Z") == dt.datetime(2027, 1, 1, tzinfo=dt.timezone.utc).timestamp()
    assert _as_epoch("soon") is None and _as_epoch(None) is None
    e = UsageLimit("chatgpt:a", "You've hit the limit", NOW)
    assert e.status == 429 and "until" in str(e)


# ------------------------------------------------------------------ attachments

def test_files_inline_bundle_and_binary(home, tmp_path, monkeypatch):
    src = tmp_path / "proj"
    (src / "pkg").mkdir(parents=True)
    (src / "node_modules").mkdir()
    (src / "pkg" / "a.py").write_text("print('a')\n", encoding="utf-8")
    (src / "pkg" / "b.md").write_text("has ``` fence\n", encoding="utf-8")
    (src / "node_modules" / "skip.js").write_text("x", encoding="utf-8")
    (src / "img.png").write_bytes(b"\x89PNG\r\n\x1a\n\x00\x00binary")
    monkeypatch.chdir(src)

    found = files.expand(["."])
    names = sorted(files.display_name(p) for p in found)
    assert names == ["img.png", "pkg/a.py", "pkg/b.md"]

    prompt, uploads, notes = files.prepare("Review", ["pkg/*.py", "img.png"])
    assert prompt.startswith("Attached files:") and "### pkg/a.py" in prompt and prompt.endswith("Review")
    assert uploads == [str((src / "img.png").resolve())] and notes == []

    prompt, uploads, notes = files.prepare("Review", ["pkg"], max_inline_chars=5)
    assert prompt == "Review" and len(uploads) == 1 and uploads[0].endswith(".md") and notes
    bundle = Path(uploads[0]).read_text(encoding="utf-8")
    assert "### pkg/b.md\n````md" in bundle  # longer fence than the content's

    _, uploads, _ = files.prepare("x", ["pkg/a.py"], attach_mode="upload")
    assert uploads == [str((src / "pkg" / "a.py").resolve())]
    with pytest.raises(AttachmentError):
        files.prepare("x", ["missing.txt"])
    with pytest.raises(ValueError):
        files.prepare("x", ["pkg"], attach_mode="nope")
    assert files.prepare("x", None) == ("x", [], [])


# ------------------------------------------------------------------ gemini end markers

def test_gemini_completion_markers():
    fx = json.loads((FIXTURES / "gemini_webchannel.json").read_text(encoding="utf-8"))
    parser = get_provider("gemini").make_parser()
    seen_settling_before_done = False
    for chunk in fx["chunks"]:
        parser.feed(chunk)
        if parser.settling and not parser.done:
            seen_settling_before_done = True
    assert parser.settling and parser.done
    assert seen_settling_before_done
    assert parser.snapshot()[0] == fx["text"]


def test_judge_prompt_excludes_the_judges_own_answer_when_it_is_a_panelist():
    a = PanelAnswer("A", "chatgpt:default", "Answer A text")
    b = PanelAnswer("B", "gemini:default", "Answer B text")
    for judge in ("chatgpt", "chatgpt:default"):
        j = judge_prompt("Q?", [a, b], judge_target=judge)
        assert "panel of 1" in j and "## Panelist B" in j and "Answer B text" in j
        assert "Answer A text" not in j and "## Panelist A" not in j
    # a sole panelist judging itself keeps its answer: an empty prompt would help nobody
    own = judge_prompt("Q?", [a], judge_target="chatgpt")
    assert "panel of 1" in own and "Answer A text" in own
    # another account of the same provider is a different panelist answer
    other = judge_prompt("Q?", [a, b], judge_target="chatgpt:work")
    assert "Answer A text" in other and "Answer B text" in other and "panel of 2" in other


# ------------------------------------------------------------------ jobs

def _write_job(job):
    jobs._write(job)
    return job


def test_job_store_and_interruption(home):
    j = _write_job({"id": "20270101-000000-abcdef", "kind": "ask", "status": "running", "target": "gemini",
                    "prompt": "p", "created_at": time.time(), "pid": 999999999, "heartbeat": time.time(),
                    "progress": {"conversation_id": "c1", "target": "gemini:default", "partial": "so far"}})
    job = jobs.load_job(j["id"])  # the pid is dead -> interrupted, with a recover hint
    assert job["status"] == "interrupted" and "recover" in job["error"]["message"]
    assert jobs.recover_target(job) == ("gemini:default", "c1")
    rows = jobs.list_jobs()
    assert rows[0]["id"] == j["id"] and rows[0]["status"] == "interrupted" and rows[0]["chars"] == len("so far")

    import os
    alive = _write_job({"id": "20270101-000001-aaaaaa", "kind": "ask", "status": "running", "target": "x",
                        "prompt": "p", "created_at": time.time(), "pid": os.getpid(), "heartbeat": time.time()})
    assert jobs.load_job(alive["id"])["status"] == "running"
    assert jobs.pid_alive(os.getpid()) and not jobs.pid_alive(999999999)

    done = _write_job({"id": "20270101-000002-bbbbbb", "kind": "ask", "status": "done", "target": "x",
                       "prompt": "p", "created_at": time.time(), "finished_at": time.time(),
                       "result": {"text": "answer", "conversation_id": "c9"}})
    job = asyncio.run(jobs.wait_job(done["id"], timeout=0))
    assert job["result"]["text"] == "answer"
    assert jobs.cancel_job(done["id"])["status"] == "done"  # finished jobs are left alone

    with pytest.raises(JobNotFound):
        jobs.load_job("nope-000")
    with pytest.raises(JobNotFound):
        jobs.load_job("../etc/passwd")

    old = _write_job({"id": "20200101-000000-cccccc", "kind": "ask", "status": "done", "created_at": 1,
                      "finished_at": 1})
    assert jobs.prune() == 1 and not (config.jobs_dir() / f"{old['id']}.json").exists()


# ------------------------------------------------------------------ council / tasks

def test_parse_verdict():
    assert parse_verdict("review", "Looks fine.\n\nVERDICT: APPROVE") == "APPROVE"
    assert parse_verdict("review", "**VERDICT: request_changes**") == "REQUEST_CHANGES"
    assert parse_verdict("review", "VERDICT: APPROVE\n...later...\nVERDICT: NEEDS_DISCUSSION") == "NEEDS_DISCUSSION"
    assert parse_verdict("decide", "reasons\nCHOICE: Postgres") == "Postgres"
    assert parse_verdict("decide", "CHOICE: **SQLite**") == "SQLite"
    assert parse_verdict("diagnose", "ROOT CAUSE: the cache key ignores the locale.") == "the cache key ignores the locale."
    assert parse_verdict("plan", "anything") is None
    assert parse_verdict("review", "no verdict line") is None


def test_task_prompts():
    p = task_prompt("decide", "Which DB?", ["Postgres", "SQLite"])
    assert "# Question\n\nWhich DB?" in p and "- Postgres\n- SQLite" in p and "CHOICE:" in p
    assert "focusing on: error handling" in task_prompt("review", "error handling")
    assert "# Goal" in task_prompt("plan", "ship it") and "# Problem" in task_prompt("diagnose", "it crashes")
    with pytest.raises(ValueError):
        task_prompt("plan", "")
    with pytest.raises(ValueError):
        task_prompt("dance", "x")


def test_debate_and_judge_prompts_are_anonymous():
    a = PanelAnswer("A", "chatgpt:default", "Answer A text")
    b = PanelAnswer("B", "gemini:default", "Answer B text")
    bad = PanelAnswer("C", "perplexity:default", error="boom")
    d = debate_prompt("Q?", a, [a, b, bad])
    assert "Answer A text" in d and "## Panelist B" in d and "Answer B text" in d
    assert "## Panelist A" not in d and "Panelist C" not in d
    j = judge_prompt("Q?", [a, b, bad])
    assert "panel of 2" in j and "## Panelist A" in j and "## Panelist B" in j
    assert "chatgpt" not in j and "gemini" not in j


class FakeLLM:
    """Stands in for ChatMux.ask: answers by target, records prompts."""

    def __init__(self, answers, fail=()):
        self.answers, self.fail, self.calls = answers, set(fail), []

    async def ask(self, target, prompt, **kw):
        self.calls.append((target, prompt, kw))
        if target in self.fail:
            raise UsageLimit(target)
        text = self.answers[target]
        text = text(prompt) if callable(text) else text
        return ChatResult(provider=target.split(":")[0], account="default", text=text, conversation_id=f"c-{target}")


def test_council_flow_with_debate_and_judge():
    llm = FakeLLM({
        "chatgpt": lambda p: "SYNTH\nVERDICT: REQUEST_CHANGES" if "chairing a panel" in p else "bug in x\nVERDICT: REQUEST_CHANGES",
        "gemini": "fine\nVERDICT: APPROVE",
        "perplexity": "fails",
    }, fail={"perplexity"})
    r = asyncio.run(council(llm, "review this", ["chatgpt", "gemini", "perplexity"], rounds=1, task="review",
                            files=["/abs/a.py"]))
    assert isinstance(r, CouncilResult)
    assert r.synthesis.startswith("SYNTH") and r.judge == "chatgpt" and r.verdict == "REQUEST_CHANGES"
    assert r.votes == {"REQUEST_CHANGES": 1, "APPROVE": 1}
    assert len(r.rounds) == 2 and any(a.error for a in r.rounds[0])
    debate_calls = [c for c in llm.calls if "other panelists' answers" in c[1]]
    assert len(debate_calls) == 2 and all("VERDICT:" in c[1] for c in debate_calls)
    judge_calls = [c for c in llm.calls if "chairing a panel" in c[1]]
    assert len(judge_calls) == 1 and judge_calls[0][0] == "chatgpt"
    assert "panel of 1" in judge_calls[0][1]
    assert "bug in x" not in judge_calls[0][1] and "fine" in judge_calls[0][1]  # own answer excluded
    assert all(c[2]["files"] == ["/abs/a.py"] for c in llm.calls if c[0] != "perplexity")
    d = r.to_dict()
    assert d["text"] == r.synthesis and CouncilResult.from_dict(json.loads(json.dumps(d))).verdict == r.verdict


def test_council_all_fail_and_single_task():
    with pytest.raises(ChatMuxError):
        asyncio.run(council(FakeLLM({}, fail={"a", "b"}), "q", ["a", "b"]))
    llm = FakeLLM({"chatgpt": "Use it.\nCHOICE: SQLite"})
    r = asyncio.run(run_task(llm, "decide", "Which DB?", "chatgpt", options=["Postgres", "SQLite"]))
    assert r.verdict == "SQLite" and r.synthesis is None and r.text.startswith("Use it") and len(llm.calls) == 1
    # review without files: the text is the material
    llm = FakeLLM({"chatgpt": "VERDICT: APPROVE"})
    r = asyncio.run(run_task(llm, "review", "def f(): pass", ["chatgpt"]))
    assert "# Material\n\ndef f(): pass" in llm.calls[0][1] and r.verdict == "APPROVE"


# ------------------------------------------------------------------ server helpers

def test_extract_images(home):
    png = base64.b64encode(b"\x89PNG\r\n\x1a\nfake").decode()
    msgs = [
        {"role": "user", "content": [{"type": "image_url", "image_url": {"url": f"data:image/png;base64,{png}"}}]},
        {"role": "assistant", "content": "ok"},
        {"role": "user", "content": [
            {"type": "text", "text": "and this?"},
            {"type": "image_url", "image_url": {"url": "https://example.com/x.png"}},
            {"type": "input_image", "image_url": f"data:image/jpeg;base64,{png}"},
        ]},
    ]
    paths, warns = extract_images(msgs, continuing=False)
    assert len(paths) == 2 and paths[0].endswith(".png") and Path(paths[1]).suffix in (".jpg", ".jpeg")
    assert Path(paths[0]).read_bytes().startswith(b"\x89PNG") and len(warns) == 1
    paths, _ = extract_images(msgs, continuing=True)
    assert len(paths) == 1  # only the newest user message is sent
