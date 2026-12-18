"""Attachments privacy and encodings, temp cleanup, the job store's races and pruning, the cancel backstop,
doctor and diagnostics housekeeping, reset-time parsing.

All offline: no worker process, browser or website. Jobs are simulated by writing their JSON files; pids,
signals and the client are faked. The ``home`` fixture points CHATMUX_HOME at a temporary folder.
"""

from __future__ import annotations

import asyncio
import codecs
import datetime as dt
import json
import os
import signal
import time
import types
from pathlib import Path

import pytest

from chatmux import config, diagnostics, doctor, files, health, jobs
from chatmux.errors import AttachmentError, BrowserError, ResponseError
from chatmux.providers import get_provider


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("CHATMUX_HOME", str(tmp_path / "home"))
    return tmp_path / "home"


def _age(path: Path, seconds: float) -> None:
    t = time.time() - seconds
    os.utime(path, (t, t))


# ------------------------------------------------------------------ 1. hidden and secret files


@pytest.fixture
def proj(tmp_path, monkeypatch):
    src = tmp_path / "proj"
    for d in ("sub", "keys", ".github", ".aws"):
        (src / d).mkdir(parents=True)
    for name, text in {
        "a.py": "print('a')\n",
        "sub/b.txt": "bee\n",
        ".env": "API_KEY=SECRET-ENV\n",
        ".npmrc": "//registry/:_authToken=SECRET-NPM\n",
        "sub/.pypirc": "password = SECRET-PYPI\n",
        "server.pem": "-----BEGIN PRIVATE KEY----- SECRET-PEM\n",
        "id_rsa": "SECRET-RSA\n",
        "Credentials-prod.json": '{"secret": "SECRET-CRED"}\n',
        "keys/x.key": "SECRET-KEY\n",
        ".github/ci.yml": "on: push\n",
        ".aws/credentials": "SECRET-AWS\n",
    }.items():
        (src / name).write_text(text, encoding="utf-8")
    monkeypatch.chdir(src)
    return src


def test_folder_and_glob_skip_hidden_and_secret_files(home, proj):
    skipped: list[Path] = []
    found = files.expand(["."], skipped)
    assert sorted(files.display_name(p) for p in found) == ["a.py", "sub/b.txt"]
    assert sorted(files.display_name(p) for p in skipped) == [
        ".env", ".npmrc", "Credentials-prod.json", "id_rsa", "keys/x.key", "server.pem", "sub/.pypirc"]

    # the folder case through prepare: nothing secret in the prompt, a note names what was skipped
    prompt, uploads, notes = files.prepare("Q", ["."])
    assert "SECRET" not in prompt and uploads == []
    assert len(notes) == 1 and "Skipped 7 hidden or secret-looking" in notes[0] and ".env" in notes[0]

    # a glob: "*" never matches dot-files, and secret-looking matches are skipped; matched folders are filtered
    prompt, _, notes = files.prepare("Q", ["*"])
    assert "SECRET" not in prompt and "### a.py" in prompt and "### sub/b.txt" in prompt
    assert notes and "server.pem" in notes[0] and "keys/x.key" in notes[0] and "sub/.pypirc" in notes[0]

    # a glob that matches only hidden or secret files is an error, not a silently empty attachment
    with pytest.raises(AttachmentError, match="hidden or secret"):
        files.prepare("Q", [".*"])
    with pytest.raises(AttachmentError, match="hidden or secret"):
        files.prepare("Q", ["*.pem"])

    # a dot-folder typed literally in a glob's fixed part is the user's choice
    prompt, _, notes = files.prepare("Q", [".github/*.yml"])
    assert "### .github/ci.yml" in prompt and notes == []

    # a file named by its own path is attached even if hidden or secret-looking (explicit choice),
    # with a note naming it: it still goes to a third-party chat site
    prompt, _, notes = files.prepare("Q", [".env", "server.pem"])
    assert "SECRET-ENV" in prompt and "SECRET-PEM" in prompt
    assert len(notes) == 1 and "credential-looking" in notes[0] and "explicitly" in notes[0]
    assert ".env" in notes[0] and "server.pem" in notes[0]
    # a dot-folder named explicitly is walked (its own dot-files would still be skipped)
    (proj / ".github" / ".secrets").write_text("SECRET-GH\n", encoding="utf-8")
    skipped = []
    assert [p.name for p in files.expand([".github"], skipped)] == ["ci.yml"]
    assert [p.name for p in skipped] == [".secrets"]


def test_credential_looking_names_are_skipped_by_folder_but_allowed_explicitly(home, tmp_path, monkeypatch):
    src = tmp_path / "p"
    src.mkdir()
    (src / "db-password.txt").write_text("SECRET-PW\n", encoding="utf-8")
    (src / "ok.txt").write_text("ok\n", encoding="utf-8")
    monkeypatch.chdir(src)
    skipped: list[Path] = []
    assert [p.name for p in files.expand(["."], skipped)] == ["ok.txt"]
    assert [p.name for p in skipped] == ["db-password.txt"]
    prompt, _, notes = files.prepare("Q", ["db-password.txt"])
    assert "SECRET-PW" in prompt and len(notes) == 1 and "db-password.txt" in notes[0]


def test_read_text_reports_unreadable_file_as_attachment_error(home, tmp_path):
    with pytest.raises(AttachmentError, match="Cannot read"):
        files.read_text(tmp_path / "missing.txt")


# ------------------------------------------------------------------ 2. UTF-16/32 text with a BOM


def test_read_text_detects_bom_before_nul_check(home, tmp_path, monkeypatch):
    text = "hello wörld\r\nline 2\r\n"
    cases = {
        "ps.txt": text.encode("utf-16"),  # PowerShell `>`: UTF-16 LE with a BOM
        "be.txt": codecs.BOM_UTF16_BE + text.encode("utf-16-be"),
        "u32.txt": text.encode("utf-32"),
        "sig.txt": codecs.BOM_UTF8 + text.encode("utf-8"),
    }
    for name, data in cases.items():
        (tmp_path / name).write_bytes(data)
        assert files.read_text(tmp_path / name) == text, name  # BOM stripped, decoded
    # binary data that merely starts with a BOM still counts as binary
    (tmp_path / "bin.dat").write_bytes(b"\xff\xfeA\x00\x00\x00B\x00")
    assert files.read_text(tmp_path / "bin.dat") is None
    (tmp_path / "nul.dat").write_bytes(b"abc\x00def")
    assert files.read_text(tmp_path / "nul.dat") is None

    monkeypatch.chdir(tmp_path)
    prompt, uploads, _ = files.prepare("Q", ["ps.txt"])
    assert uploads == [] and "### ps.txt" in prompt and "hello wörld" in prompt  # inlined, not uploaded


# ------------------------------------------------------------------ 3. no orphan bundle; temp cleanup


def test_upload_limit_checked_before_bundle_and_tmp_cleanup(home, tmp_path, monkeypatch):
    src = tmp_path / "many"
    src.mkdir()
    for i in range(files.MAX_UPLOADS):
        (src / f"img{i}.png").write_bytes(b"\x89PNG\r\n\x1a\n\x00\x00binary")
    (src / "notes.md").write_text("x" * 100, encoding="utf-8")
    monkeypatch.chdir(src)
    # 10 binary files + the bundle of text files = 11 uploads: refused before the bundle is written
    with pytest.raises(AttachmentError, match="Too many files to upload"):
        files.prepare("Q", ["."], max_inline_chars=5)
    assert list(config.tmp_dir().glob("files-*.md")) == []

    tmp = config.tmp_dir()
    old, new = tmp / "files-1.md", tmp / "img-abc.png"
    old.write_text("old", encoding="utf-8")
    new.write_text("new", encoding="utf-8")
    (tmp / "verify-1").mkdir()
    _age(old, 3 * 86400)
    _age(tmp / "verify-1", 3 * 86400)
    assert files.cleanup_tmp() == 1
    assert not old.exists() and new.exists() and (tmp / "verify-1").is_dir()  # folders are left alone

    # prepare cleans up whenever files are attached
    _age(new, files.TMP_MAX_AGE + 60)
    files.prepare("Q", ["notes.md"])
    assert not new.exists()

    # best effort: never raises
    def boom():
        raise OSError("no disk")

    monkeypatch.setattr(config, "tmp_dir", boom)
    assert files.cleanup_tmp() == 0


# ------------------------------------------------------------------ 4. start_job race: grace for queued jobs


def _job(job_id: str, **kw) -> dict:
    job = {"id": job_id, "kind": "ask", "target": "gemini", "prompt": "p", "created_at": time.time(), **kw}
    jobs._write(job)
    return job


def test_queued_job_without_pid_is_not_marked_dead_during_start(home):
    # start_job has written the file but not yet the pid: a reader must not mark it interrupted
    j = _job("20270101-000000-aaaaaa", status="queued")
    assert jobs.load_job(j["id"])["status"] == "queued"
    assert jobs.list_jobs()[0]["status"] == "queued"
    # still without a pid after START_GRACE: the start failed, so it is interrupted
    late = _job("20270101-000001-bbbbbb", status="queued", created_at=time.time() - jobs.START_GRACE - 1)
    assert jobs.load_job(late["id"])["status"] == "interrupted"
    # a queued job whose recorded pid is dead is interrupted at once
    dead = _job("20270101-000002-cccccc", status="queued", pid=999999999)
    assert jobs.load_job(dead["id"])["status"] == "interrupted"


def test_load_job_rechecks_before_marking_interrupted(home, monkeypatch):
    # the worker finished between load_job's first read and its re-read: return the finished job
    old = _job("20270101-000020-aaaaaa", status="running", pid=999999999, heartbeat=0)
    done = {**old, "status": "done", "finished_at": time.time()}
    jobs._write(done)
    real_read = jobs._read
    first = [True]

    def stale_then_real(job_id):
        if first[0]:
            first[0] = False
            return dict(old)  # the stale "running" snapshot load_job saw first
        return real_read(job_id)

    monkeypatch.setattr(jobs, "_read", stale_then_real)
    assert jobs.load_job(old["id"])["status"] == "done"
    assert real_read(old["id"])["status"] == "done"  # not overwritten with "interrupted"


def test_recover_target_without_conversation_raises_job_not_recoverable(home):
    from chatmux.errors import JobNotFound

    job = _job("20270101-000010-dddddd", status="error", error={"message": "failed before sending"})
    with pytest.raises(jobs.JobNotRecoverable) as e:
        jobs.recover_target(job)
    assert isinstance(e.value, JobNotFound)  # CLI / HTTP / MCP treat it like a bad job id
    council = _job("20270101-000011-eeeeee", status="done", kind="council")
    with pytest.raises(jobs.JobNotRecoverable):
        jobs.recover_target(council)


# ------------------------------------------------------------------ 5. failed auto-recovery keeps both errors


class _FakeLLM:
    """Stands in for client.ChatMux inside jobs._run: the stream times out after sending, recovery fails."""

    orig_diag: str | None = "diag/original"
    rec_diag: str | None = "diag/recovery"

    def __init__(self, *a, **k):
        self.settings = {"response_timeout": 1}

    async def stream(self, target, prompt, **kw):
        exc = ResponseError("Timed out waiting for the answer", None, "conv-1")
        exc.diagnostics = self.orig_diag
        raise exc
        yield  # an async generator, like the real one

    async def recover(self, target, conversation_id, wait=0):
        exc = BrowserError("could not open the conversation page")
        exc.diagnostics = self.rec_diag
        raise exc

    async def close(self):
        pass


def test_failed_recovery_keeps_the_original_error(home, monkeypatch):
    import chatmux.client

    monkeypatch.setattr(chatmux.client, "ChatMux", _FakeLLM)
    job = _job("20270101-000003-dddddd", status="queued", options={})
    asyncio.run(jobs._run(job))
    stored = jobs._read(job["id"])
    err = stored["error"]
    assert stored["status"] == "error" and err["type"] == "ResponseError"
    assert err["message"] == ("Timed out waiting for the answer; recovering the answer also failed: "
                              "could not open the conversation page")
    assert err["conversation_id"] == "conv-1" and err["diagnostics"] == "diag/original"
    assert jobs.recover_target(stored) == ("gemini", "conv-1")  # `chatmux recover` still works

    # without a bundle for the original failure, the recovery's bundle is kept
    monkeypatch.setattr(_FakeLLM, "orig_diag", None)
    job = _job("20270101-000004-eeeeee", status="queued", options={})
    asyncio.run(jobs._run(job))
    assert jobs._read(job["id"])["error"]["diagnostics"] == "diag/recovery"


# ------------------------------------------------------------------ 6. prune: dead jobs and .tmp leftovers


def test_prune_uses_load_job_and_removes_stale_tmp_files(home):
    old = time.time() - 30 * 86400
    # dead worker, never marked by a reader: still "running" in the raw file
    dead = _job("20200101-000000-aaaaaa", status="running", pid=999999999, created_at=old, heartbeat=old)
    for ext in (".log", ".cancel"):
        (config.jobs_dir() / f"{dead['id']}{ext}").write_text("x", encoding="utf-8")
    # died recently: marked interrupted, but too young to prune
    recent = _job("20270101-000005-bbbbbb", status="running", pid=999999999, heartbeat=time.time() - 300)
    live = _job("20270101-000006-cccccc", status="running", pid=os.getpid(), heartbeat=time.time())
    orphan = config.jobs_dir() / f"{live['id']}.4242.tmp"
    fresh = config.jobs_dir() / f"{live['id']}.4243.tmp"
    orphan.write_text("{", encoding="utf-8")
    fresh.write_text("{", encoding="utf-8")
    _age(orphan, 2 * 3600)

    assert jobs.prune() == 1
    jd = config.jobs_dir()
    assert not any(jd.glob(f"{dead['id']}.*"))  # json, log and cancel flag gone
    assert jobs.load_job(recent["id"])["status"] == "interrupted"
    assert jobs.load_job(live["id"])["status"] == "running"
    assert not orphan.exists() and fresh.exists()


def test_prune_removes_orphaned_logs_and_cancel_flags(home):
    jd = config.jobs_dir()
    old_log, fresh_log = jd / "20200101-000000-orphan.log", jd / "20270101-000000-fresh.log"
    old_cancel, fresh_cancel = jd / "20200101-000001-orphan.cancel", jd / "20270101-000001-fresh.cancel"
    for p in (old_log, old_cancel, fresh_log, fresh_cancel):
        p.write_text("x", encoding="utf-8")
    _age(old_log, 30 * 86400)
    _age(old_cancel, 30 * 86400)
    live = _job("20270101-000021-ffffff", status="done", finished_at=time.time())
    live_log = jd / f"{live['id']}.log"
    live_log.write_text("keep", encoding="utf-8")
    _age(live_log, 30 * 86400)  # its .json still exists: not an orphan
    assert jobs.prune() == 0
    assert not old_log.exists() and not old_cancel.exists()
    assert fresh_log.exists() and fresh_cancel.exists() and live_log.exists()


# ------------------------------------------------------------------ 7. POSIX cancel backstop: the process group


def _fake_signals(monkeypatch, pgid: int, killpg_fails: bool = False) -> list:
    calls: list = []

    def killpg(g, sig):
        if killpg_fails:
            raise PermissionError("not allowed")
        calls.append(("killpg", g, sig))

    monkeypatch.setattr(os, "getpgid", lambda p: pgid, raising=False)
    monkeypatch.setattr(os, "killpg", killpg, raising=False)
    monkeypatch.setattr(os, "kill", lambda p, sig: calls.append(("kill", p, sig)))
    return calls


def test_terminate_group_signals_the_workers_group(monkeypatch):
    calls = _fake_signals(monkeypatch, pgid=4242)
    jobs._terminate_group(4242)  # the worker leads its own group (start_new_session)
    assert calls == [("killpg", 4242, signal.SIGTERM)]

    calls = _fake_signals(monkeypatch, pgid=1)
    jobs._terminate_group(4242)  # not its own group (pid reused?): only the pid
    assert calls == [("kill", 4242, signal.SIGTERM)]

    calls = _fake_signals(monkeypatch, pgid=4242, killpg_fails=True)
    jobs._terminate_group(4242)  # the group cannot be signalled: fall back to the pid
    assert calls == [("kill", 4242, signal.SIGTERM)]


def test_cancel_job_backstop_on_posix_kills_the_group(home, monkeypatch):
    j = _job("20270101-000007-dddddd", status="running", pid=4242, heartbeat=time.time())
    monkeypatch.setattr(jobs, "pid_alive", lambda pid: True)
    monkeypatch.setattr(jobs, "sys", types.SimpleNamespace(platform="linux"))
    calls = _fake_signals(monkeypatch, pgid=4242)
    job = jobs.cancel_job(j["id"], grace=0)
    assert calls == [("killpg", 4242, signal.SIGTERM)]
    assert job["status"] == "cancelled"


# ------------------------------------------------------------------ 8. doctor: no bundle saved


def test_doctor_site_check_fix_text_without_a_bundle(home, monkeypatch):
    class _Browser:
        mode = "background"

        async def new_window(self, *a, **k):
            raise RuntimeError("the window could not be opened")

    llm = types.SimpleNamespace(browser=_Browser(), settings={})

    async def no_bundle(*a, **k):
        return None

    monkeypatch.setattr(diagnostics, "save_bundle", no_bundle)
    res = asyncio.run(doctor.site_check(llm, "chatgpt", lambda m: None))
    assert res["ok"] is False and "None" not in res["fix"]
    assert "no diagnostics bundle" in res["fix"] and "chatmux.log" in res["fix"]
    assert "diagnostics" not in res


# ------------------------------------------------------------------ 9. doctor reports are pruned


def test_old_doctor_reports_are_pruned(home):
    d = diagnostics.bundles_dir()
    for i in range(25):
        (d / f"doctor-20270101-0000{i:02d}.json").write_text("{}", encoding="utf-8")
    (d / "20270101-000000-chatgpt-timeout").mkdir()
    diagnostics._prune()  # runs after every bundle
    left = sorted(f.name for f in d.glob("doctor-*.json"))
    assert len(left) == diagnostics.KEEP_DOCTOR_REPORTS == 20
    assert left[0] == "doctor-20270101-000005.json" and left[-1] == "doctor-20270101-000024.json"
    assert (d / "20270101-000000-chatgpt-timeout").is_dir()
    diagnostics.prune_doctor_reports(keep=3)  # doctor.run calls this after writing a report
    assert len(list(d.glob("doctor-*.json"))) == 3


# ------------------------------------------------------------------ 10. same-second bundles


def test_same_second_bundles_get_distinct_category_names(home, monkeypatch):
    real = time.strftime
    monkeypatch.setattr(time, "strftime", lambda fmt, *a: "20990101-000000" if fmt == "%Y%m%d-%H%M%S"
                        else real(fmt, *a))
    prov = get_provider("perplexity")
    paths = [asyncio.run(diagnostics.save_bundle({"diagnostics": "on"}, prov, "anon",
                                                  ResponseError("Could not decode the answer stream")))
             for _ in range(3)]
    assert [p.name for p in paths] == ["20990101-000000-perplexity-format_changed",
                                       "20990101-000000-perplexity-format_changed-2",
                                       "20990101-000000-perplexity-format_changed-3"]
    assert all(p.is_dir() and (p / "SUMMARY.md").exists() for p in paths)
    assert not any("ResponseError" in d.name for d in diagnostics.bundles_dir().iterdir())


# ------------------------------------------------------------------ 11. reset times


def _hm(ts: float | None) -> str:
    assert ts is not None
    return dt.datetime.fromtimestamp(ts).strftime("%d %H:%M")


def test_reset_time_am_pm_boundary_and_12_hour_guess():
    morning = dt.datetime(2027, 6, 15, 10, 0).timestamp()  # local time, no DST change nearby
    evening = dt.datetime(2027, 6, 15, 17, 0).timestamp()
    # no am/pm and an hour of 1-12: the sooner of h:mm and (h+12):mm still to come
    assert _hm(health.parse_reset_time("Your limit resets at 4:15", morning)) == "15 16:15"
    assert _hm(health.parse_reset_time("Your limit resets at 4:15", evening)) == "16 04:15"
    assert _hm(health.parse_reset_time("try again at 12:30", evening)) == "16 00:30"
    assert _hm(health.parse_reset_time("try again at 11:00", morning)) == "15 11:00"
    # 0 and 13-23 are 24-hour
    assert _hm(health.parse_reset_time("try again at 16:30", morning)) == "15 16:30"
    assert _hm(health.parse_reset_time("try again at 0:10", morning)) == "16 00:10"
    # am/pm forms, which must end on a word boundary
    assert _hm(health.parse_reset_time("try again at 4:15 PM", evening)) == "16 16:15"
    assert _hm(health.parse_reset_time("try again after 5 a.m. tomorrow", morning)) == "16 05:00"
    assert _hm(health.parse_reset_time("try again at 5pm", morning)) == "15 17:00"
    assert _hm(health.parse_reset_time("try again at 12 am", morning)) == "16 00:00"
    assert health.parse_reset_time("we meet at 5 amazing people", morning) is None
    assert health.parse_reset_time("doors open at 7 pmax", morning) is None
