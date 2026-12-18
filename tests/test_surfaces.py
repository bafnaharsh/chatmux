"""The three front ends' request handling: HTTP API (server.py), MCP tools (mcp_server.py), CLI (cli.py).

All offline. The HTTP app runs under Starlette's TestClient with ``server.ChatMux`` replaced by ``FakeLLM``;
MCP tools are called directly with ``mcp_server._client`` patched; CLI commands get a fake ChatMux. Nothing
starts a browser, spawns a job worker or contacts a site.
"""

from __future__ import annotations

import asyncio
import base64
import inspect
import json
from typing import Any

import pytest
from fastapi.testclient import TestClient

from chatmux import cli, config, mcp_server, server
from chatmux.client import ChatMux
from chatmux.errors import AnonymousNotSupported, BrowserError, ProviderNotSetUp, UsageLimit
from chatmux.types import ChatResult

PNG = base64.b64encode(b"\x89PNG\r\n\x1a\nfake").decode()
IMAGE_MSG = {"role": "user", "content": [
    {"type": "text", "text": "what is this?"},
    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{PNG}"}},
]}


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("CHATMUX_HOME", str(tmp_path / "home"))
    return tmp_path / "home"


class FakeLLM:
    """Stands in for client.ChatMux: records asks and recovers, returns canned answers, opens nothing."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, str, dict[str, Any]]] = []
        self.recovered: list[tuple[str, str, float]] = []

    async def close(self) -> None:
        pass

    async def ask(self, target: str, prompt: str, **kw: Any) -> ChatResult:
        self.calls.append((target, prompt, kw))
        return ChatResult(provider=target.split(":")[0], account="default", text="ok\nVERDICT: APPROVE",
                          conversation_id=f"c-{target}")

    async def recover(self, target: str, conversation_id: str, wait: float = 900) -> ChatResult:
        self.recovered.append((target, conversation_id, wait))
        return ChatResult(provider=target, account="default", text="answer", conversation_id=conversation_id)

    async def batch(self, prompts: list[str], targets: list[str], **kw: Any) -> list[ChatResult]:
        return [
            ChatResult(provider=targets[0].split(":")[0], account="default",
                       text=f"answer {i}", conversation_id=f"b-{i}")
            for i in range(len(prompts))
        ]

    def accounts(self) -> list[dict[str, Any]]:
        return [{
            "target": "chatgpt:work", "provider": "chatgpt", "account": "work",
            "mode": "login", "available": True, "unavailable_reason": None,
            "cooldown_until": None, "uses_today": 3,
        }]

    def providers(self) -> list[dict[str, Any]]:
        return [
            {"name": "chatgpt", "title": "ChatGPT", "tested": True, "accounts": {"work": "login"},
             "supports_anonymous": True, "modes": ["chat"]},
            {"name": "duckai", "title": "duck.ai", "tested": False, "accounts": {},
             "supports_anonymous": True, "modes": ["chat"]},
        ]


@pytest.fixture
def api(home, monkeypatch):
    """(TestClient, FakeLLM): the app's lifespan creates the fake instead of a ChatMux."""
    fake = FakeLLM()
    monkeypatch.setattr(server, "ChatMux", lambda: fake)
    with TestClient(server.create_app()) as client:
        yield client, fake


def _temp_images() -> list[str]:
    return [p.name for p in config.tmp_dir().glob("img-*")]


# ------------------------------------------------------------------ HTTP API (server.py)

BODY_ENDPOINTS = ["/v1/chat/completions", "/v1/fanout", "/v1/council", "/v1/jobs", "/v1/recover"]


@pytest.mark.parametrize("path", BODY_ENDPOINTS)
@pytest.mark.parametrize("raw, expect", [
    (b"{not json", "valid JSON"),
    (b"", "valid JSON"),
    (b"[1, 2]", "JSON object"),
    (b'"just a string"', "JSON object"),
    (b"null", "JSON object"),
])
def test_http_bad_body_is_a_400(api, path, raw, expect):
    client, fake = api
    resp = client.post(path, content=raw, headers={"content-type": "application/json"})
    assert resp.status_code == 400
    err = resp.json()["error"]
    assert expect in err["message"] and err["type"] == "invalid_request_error" and err["code"] == 400
    assert not fake.calls


@pytest.mark.parametrize("rounds", ["two", [1], {"n": 1}, "1.5"])
def test_http_council_non_numeric_rounds_is_a_400(api, rounds):
    client, fake = api
    resp = client.post("/v1/council", json={"targets": ["chatgpt"], "prompt": "q", "rounds": rounds})
    assert resp.status_code == 400 and "rounds" in resp.json()["error"]["message"]
    assert not fake.calls


def test_http_council_task_accepts_prompt_alias(api):
    client, fake = api
    resp = client.post("/v1/council", json={"targets": ["chatgpt"], "task": "plan", "prompt": "ship the beta"})
    assert resp.status_code == 200, resp.text
    assert "ship the beta" in fake.calls[-1][1]
    # both given: text wins
    resp = client.post("/v1/council", json={"targets": ["chatgpt"], "task": "plan", "text": "from text",
                                            "prompt": "from prompt"})
    assert resp.status_code == 200
    assert "from text" in fake.calls[-1][1] and "from prompt" not in fake.calls[-1][1]
    # a non-review task with neither is still rejected
    resp = client.post("/v1/council", json={"targets": ["chatgpt"], "task": "plan"})
    assert resp.status_code == 400


def test_http_rejected_requests_leave_no_temp_images(api):
    client, fake = api
    bad = [
        ("/v1/chat/completions", {"model": "chatgpt", "messages": [IMAGE_MSG], "files": "not-a-list"}),
        ("/v1/council", {"targets": ["chatgpt"], "messages": [IMAGE_MSG]}),  # no prompt
        ("/v1/council", {"targets": ["chatgpt"], "task": "decide", "messages": [IMAGE_MSG]}),  # no text
        ("/v1/council", {"targets": ["chatgpt"], "prompt": "q", "rounds": "x", "messages": [IMAGE_MSG]}),
        ("/v1/council", {"targets": ["chatgpt"], "prompt": "q", "files": [1], "messages": [IMAGE_MSG]}),
        ("/v1/fanout", {"targets": ["chatgpt"], "prompt": "q", "files": "x", "messages": [IMAGE_MSG]}),
        ("/v1/jobs", {"model": "chatgpt", "prompt": "q", "files": {"a": 1}, "messages": [IMAGE_MSG]}),
    ]
    for path, body in bad:
        resp = client.post(path, json=body)
        assert resp.status_code == 400, (path, body, resp.text)
        assert _temp_images() == [], (path, body)
    assert not fake.calls
    # an accepted request still uploads its image (and the review task may work from it alone)
    resp = client.post("/v1/council", json={"targets": ["chatgpt"], "task": "review", "messages": [IMAGE_MSG]})
    assert resp.status_code == 200, resp.text
    assert len(_temp_images()) == 1 and fake.calls[-1][2]["files"][0].endswith(".png")


def test_http_recover_caps_and_validates_wait(api):
    client, fake = api
    target = {"target": "chatgpt", "conversation_id": "c-9"}
    for wait, expect in ((None, 600.0), (99999, 1800.0), (30, 30.0), (0, 0.0), (-5, 0.0)):
        body = dict(target, **({} if wait is None else {"wait": wait}))
        resp = client.post("/v1/recover", json=body)
        assert resp.status_code == 200, resp.text
        assert fake.recovered[-1] == ("chatgpt", "c-9", expect)
    n = len(fake.recovered)
    for wait in ("soon", [1]):
        resp = client.post("/v1/recover", json=dict(target, wait=wait))
        assert resp.status_code == 400 and "wait" in resp.json()["error"]["message"]
    assert len(fake.recovered) == n


def test_http_council_passes_temporary(api, monkeypatch):
    client, fake = api
    resp = client.post("/v1/council", json={"targets": ["chatgpt", "gemini"], "prompt": "q", "temporary": True})
    assert resp.status_code == 200, resp.text
    assert fake.calls and all(kw.get("temporary") is True for _, _, kw in fake.calls)  # panelists and judge
    fake.calls.clear()
    resp = client.post("/v1/council", json={"targets": ["chatgpt"], "task": "diagnose", "text": "it crashes",
                                            "temporary": True})
    assert resp.status_code == 200 and fake.calls[-1][2]["temporary"] is True
    # background: the job's stored options carry it, as with the CLI's --temporary
    started: list[tuple[str, dict[str, Any]]] = []
    monkeypatch.setattr(server.jobsmod, "start_job",
                        lambda kind, **spec: started.append((kind, spec)) or {"id": "j1", "status": "queued"})
    resp = client.post("/v1/council", json={"targets": ["chatgpt"], "prompt": "q", "temporary": True,
                                            "background": True})
    assert resp.json() == {"job_id": "j1", "status": "queued"}
    assert started[0][0] == "council" and started[0][1]["options"]["temporary"] is True


def test_http_batch(api):
    client, fake = api
    resp = client.post("/v1/batch", json={
        "prompts": ["first", "second"],
        "targets": ["chatgpt", "gemini"],
        "mode": "chat",
    })
    assert resp.status_code == 200, resp.text
    assert [row["prompt"] for row in resp.json()["results"]] == ["first", "second"]
    assert [row["text"] for row in resp.json()["results"]] == ["answer 0", "answer 1"]

    bad = client.post("/v1/batch", json={"prompts": "only one", "targets": ["chatgpt"]})
    assert bad.status_code == 400


def test_http_accounts_are_sanitized(api):
    client, _ = api
    resp = client.get("/v1/accounts")
    assert resp.status_code == 200
    assert resp.json()["accounts"] == [{
        "target": "chatgpt:work",
        "provider": "chatgpt",
        "account": "work",
        "mode": "login",
        "available": True,
        "unavailable_reason": None,
        "cooldown_until": None,
        "uses_today": 3,
    }]
    dumped = json.dumps(resp.json())
    assert "cookies" not in dumped and "storage_state" not in dumped


def test_http_providers_include_status(api):
    client, _ = api
    resp = client.get("/v1/providers")
    assert resp.status_code == 200
    rows = {p["name"]: p for p in resp.json()["providers"]}
    assert rows["chatgpt"]["status"] == "verified"
    assert rows["duckai"]["status"] == "experimental"


@pytest.mark.parametrize("header", [
    {"X-Forwarded-For": "203.0.113.10"},
    {"Forwarded": "for=203.0.113.10"},
])
def test_http_proxy_headers_bypass_loopback(api, header):
    client, fake = api
    resp = client.post("/v1/chat/completions", json={
        "model": "chatgpt",
        "messages": [{"role": "user", "content": "hi"}],
        "files": ["/tmp/local-secret.txt"],
    }, headers=header)
    assert resp.status_code == 400
    assert "only accepted from this machine" in resp.json()["error"]["message"]
    assert not fake.calls


# ------------------------------------------------------------------ MCP tools (mcp_server.py)


class FakeSetup:
    """The setup calls of ChatMux, failing the way the real ones do (no browser)."""

    async def login(self, target: str, timeout: float = 600) -> bool:
        ChatMux.resolve(target)  # the real check: UnknownProvider, or ChatMuxError for a bad account name
        return True

    def use_anonymous(self, target: str) -> str:
        raise AnonymousNotSupported("Claude cannot be used without logging in.")

    async def check_login(self, target: str) -> bool | None:
        if target == "claude":
            raise ProviderNotSetUp("claude", False)
        exc = BrowserError("Could not start the browser")
        exc.diagnostics = "/x/bundle"  # type: ignore[attr-defined]
        raise exc


@pytest.fixture
def mcp_client(monkeypatch):
    """Patch mcp_server._client to return the given fake."""
    def use(fake: Any) -> Any:
        async def _client() -> Any:
            return fake
        monkeypatch.setattr(mcp_server, "_client", _client)
        return fake
    return use


def test_mcp_login_returns_error_for_bad_target(mcp_client):
    mcp_client(FakeSetup())
    out = asyncio.run(mcp_server.login("nosuchsite"))
    assert out["type"] == "UnknownProvider" and "error" in out
    out = asyncio.run(mcp_server.login("chatgpt:bad name!"))
    assert out["type"] == "ChatMuxError" and "account name" in out["error"]
    assert asyncio.run(mcp_server.login("chatgpt"))["logged_in"] is True


def test_mcp_setup_tools_use_structured_errors(mcp_client):
    mcp_client(FakeSetup())
    out = asyncio.run(mcp_server.use_anonymous("claude"))
    assert out["type"] == "AnonymousNotSupported" and "error" in out
    out = asyncio.run(mcp_server.check_login("claude"))
    assert out["not_set_up"] == "claude" and "next_step" in out  # _setup_hint via _error
    out = asyncio.run(mcp_server.check_login("chatgpt"))
    assert out["type"] == "BrowserError" and out["diagnostics"] == "/x/bundle" and "diagnostics_hint" in out


def test_mcp_setup_hint_honors_supports_login_false(monkeypatch):
    class NoLoginProvider:
        name = "duckai"
        supports_login = False
        supports_anonymous = True

    duck = NoLoginProvider()
    monkeypatch.setattr(mcp_server, "get_provider", lambda name: duck)
    hint = mcp_server._setup_hint(ProviderNotSetUp("duckai", True))
    assert hint["supports_login"] is False
    assert "call login" not in hint["next_step"].lower()


def test_mcp_module_never_prints_and_has_no_unused_logger():
    src = inspect.getsource(mcp_server)
    assert "print(" not in src  # stdout is the MCP protocol channel
    assert not hasattr(mcp_server, "log")


def test_mcp_council_and_tasks_pass_temporary(mcp_client, monkeypatch):
    fake = mcp_client(FakeLLM())
    out = asyncio.run(mcp_server.council("q", ["chatgpt", "gemini"], temporary=True))
    assert "error" not in out, out
    assert fake.calls and all(kw["temporary"] is True for _, _, kw in fake.calls)
    tools = {
        "review": lambda **kw: mcp_server.review(["chatgpt"], focus="def f(): pass", **kw),
        "decide": lambda **kw: mcp_server.decide("Which DB?", ["Postgres", "SQLite"], ["chatgpt"], **kw),
        "plan": lambda **kw: mcp_server.plan("ship it", ["chatgpt"], **kw),
        "diagnose": lambda **kw: mcp_server.diagnose("it crashes", ["chatgpt"], **kw),
    }
    for name, call in tools.items():
        for temporary in (True, False):
            fake.calls.clear()
            out = asyncio.run(call(temporary=temporary))
            assert "error" not in out, (name, out)
            assert fake.calls[-1][2]["temporary"] is temporary, name
    # background: stored in the job's options
    started: list[tuple[str, dict[str, Any]]] = []
    monkeypatch.setattr(mcp_server.jobsmod, "start_job",
                        lambda kind, **spec: started.append((kind, spec)) or {"id": "j1", "status": "queued"})
    asyncio.run(mcp_server.review(["chatgpt"], focus="x", background=True, temporary=True))
    asyncio.run(mcp_server.council("q", ["chatgpt"], background=True, temporary=True))
    assert [k for k, _ in started] == ["task", "council"]
    assert all(spec["options"]["temporary"] is True for _, spec in started)


# ------------------------------------------------------------------ CLI (cli.py)


class FakeBatchLLM:
    """ChatMux for `chatmux batch`: records batch() kwargs; answers, or raises ``fail``."""

    instances: list["FakeBatchLLM"] = []

    def __init__(self, fail: Exception | None = None) -> None:
        self.fail = fail
        self.kwargs: dict[str, Any] | None = None
        FakeBatchLLM.instances.append(self)

    async def __aenter__(self) -> "FakeBatchLLM":
        return self

    async def __aexit__(self, *exc: Any) -> None:
        pass

    async def batch(self, prompts: list[str], targets: list[str], **kw: Any) -> list[ChatResult]:
        self.kwargs = kw
        if self.fail:
            raise self.fail
        return [ChatResult(provider="chatgpt", account="default", text=f"answer {i}") for i, _ in enumerate(prompts)]


@pytest.fixture
def batch_env(home, tmp_path, monkeypatch):
    """A prompts file, and cli.ChatMux replaced; returns (prompts path, set_fail)."""
    FakeBatchLLM.instances = []
    prompts = tmp_path / "prompts.txt"
    prompts.write_text("first\nsecond\n", encoding="utf-8")
    fail: list[Exception | None] = [None]
    monkeypatch.setattr(cli, "ChatMux", lambda: FakeBatchLLM(fail[0]))

    def set_fail(exc: Exception | None) -> None:
        fail[0] = exc
    return prompts, set_fail


def _run(argv: list[str]) -> int:
    with pytest.raises(SystemExit) as e:
        cli.main(argv)
    return int(e.value.code or 0)


def test_cli_batch_has_no_conversation_flags(batch_env, capsys):
    prompts, _ = batch_env
    for flag in (["-c"], ["--continue"], ["--conversation", "abc"]):
        assert _run(["batch", "chatgpt", "-f", str(prompts), *flag]) == 2
        assert "unrecognized arguments" in capsys.readouterr().err
    assert not FakeBatchLLM.instances  # rejected by argparse before any client
    assert _run(["batch", "chatgpt", "-f", str(prompts), "--fallback", "gemini,claude"]) == 0
    kw = FakeBatchLLM.instances[-1].kwargs
    assert kw is not None and kw["fallback"] == ["gemini", "claude"]
    assert "conversation_id" not in kw and kw["new_conversation"] is True
    # ask keeps its conversation flags; council/tasks still have neither those nor --fallback
    args = cli.build_parser().parse_args(["ask", "chatgpt", "hi", "-c", "--fallback", "gemini"])
    assert args.cont and args.fallback == "gemini"
    for argv in (["council", "q", "-c"], ["plan", "x", "--fallback", "gemini"]):
        with pytest.raises(SystemExit):
            cli.build_parser().parse_args(argv)


def test_cli_batch_output_file_only_written_after_success(batch_env, tmp_path, capsys):
    prompts, set_fail = batch_env
    out = tmp_path / "results.jsonl"
    out.write_text("earlier results\n", encoding="utf-8")
    # a failed run leaves an existing file as it was
    set_fail(UsageLimit("chatgpt", "no account is available right now"))
    assert _run(["batch", "chatgpt", "-f", str(prompts), "-o", str(out)]) == 1
    assert out.read_text(encoding="utf-8") == "earlier results\n"
    # a successful run replaces it, and the handle is closed (Windows refuses to delete an open file)
    set_fail(None)
    assert _run(["batch", "chatgpt", "-f", str(prompts), "-o", str(out)]) == 0
    recs = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    assert [(r["index"], r["prompt"], r["text"]) for r in recs] == [(0, "first", "answer 0"), (1, "second", "answer 1")]
    out.unlink()
    assert capsys.readouterr().out == ""  # results went to the file, not stdout
    # an -o that can never be written is refused before the batch spends any messages
    n = len(FakeBatchLLM.instances)
    for bad in (tmp_path / "missing" / "out.jsonl", tmp_path):
        assert _run(["batch", "chatgpt", "-f", str(prompts), "-o", str(bad)]) == 2
    assert len(FakeBatchLLM.instances) == n
    # without -o the records go to stdout
    capsys.readouterr()
    assert _run(["batch", "chatgpt", "-f", str(prompts)]) == 0
    assert [json.loads(line)["index"] for line in capsys.readouterr().out.splitlines()] == [0, 1]
