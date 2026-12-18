"""Background jobs: long asks (deep research, video), councils and tasks that outlive the caller.

A job runs in its own detached worker process (``python -m chatmux.jobs <id>``), so an agent can
start one, go on working, and collect the answer later, even from another process. Each job is
``~/.chatmux/jobs/<id>.json`` (status, progress, result) plus ``<id>.log`` (the worker's output).

    job = start_job("ask", target="gemini", prompt="Deep research: ...", options={"mode": "research"})
    ...
    job = await wait_job(job["id"], timeout=600)    # "done": job["result"]["text"]

Statuses: queued -> running -> done | error | cancelled; "interrupted" if the worker died (crash,
reboot). A job that was interrupted or timed out after its prompt was sent keeps the
conversation id: ``chatmux recover <job-id>`` reads the answer from the site.

How the pieces talk (no locks; the JSON file is the only channel):
  * The worker owns the job file while it runs: it rewrites the whole dict on every update (atomic
    replace, see _write), with a heartbeat at least every HEARTBEAT seconds. Last writer wins.
  * Readers (CLI, MCP server, HTTP server) call load_job, which is also what marks a job whose pid is
    gone or whose heartbeat is older than STALE as "interrupted" (a dead worker cannot say so itself).
    A queued job gets START_GRACE seconds to record its pid first (start_job writes it just after
    the spawn), so a reader in between does not mark a starting job dead.
  * Cancelling writes ``<id>.cancel``; the worker's watchdog polls for it every second and cancels
    the job cleanly. cancel_job kills the process tree only as a backstop.
  * The worker's stdout/stderr (crash tracebacks included) land in ``<id>.log``; an "interrupted"
    error quotes its tail, and a crash caught by main() records the traceback in the error.
"""

from __future__ import annotations

import asyncio
import json
import os
import secrets
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from . import config
from .errors import JobNotFound, ResponseError


class JobNotRecoverable(JobNotFound):
    """The job exists but has no conversation id to recover an answer from (for example a job that
    failed before the prompt was sent). A JobNotFound so every front end treats it as a bad job id
    (CLI exit 2, HTTP 404); ``diagnostics._NOT_BUGS`` keeps it out of bundles too."""


TERMINAL = ("done", "error", "cancelled", "interrupted")
KINDS = ("ask", "council", "task")
HEARTBEAT = 10  # seconds between worker heartbeats
STALE = 120  # a running job whose heartbeat is older than this is presumed dead (also covers pid reuse)
START_GRACE = 60  # seconds a queued job may go without a pid (start_job records it right after the spawn)
PARTIAL_CHARS = 4000  # tail of the streamed text kept in progress
KEEP_DAYS = 14  # finished jobs older than this are pruned (whenever a new job starts)


# ------------------------------------------------------------------ store

def _path(job_id: str) -> Path:
    # ids come from users and MCP/HTTP clients: letters, digits, "-" and "_" only, so no path can escape jobs_dir
    if not job_id or not all(c.isalnum() or c in "-_" for c in job_id):
        raise JobNotFound(f"Invalid job id {job_id!r}.")
    return config.jobs_dir() / f"{job_id}.json"


def _read(job_id: str) -> dict[str, Any]:
    path = _path(job_id)
    # a writer may be mid-replace (Windows: PermissionError). Still unreadable after ~0.25s raises
    # JobNotFound, which list_jobs skips.
    for _ in range(5):
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            raise JobNotFound(f"No job {job_id!r} (see `chatmux jobs`).") from None
        except (json.JSONDecodeError, PermissionError):
            time.sleep(0.05)
    raise JobNotFound(f"Job {job_id!r} is unreadable.")


def _write(job: dict[str, Any]) -> None:
    """Atomically replace the job file, so readers never see a half-written JSON."""
    path = _path(job["id"])
    # temp name is unique per process (not per thread): <id>.<pid>.tmp
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(job, indent=2, default=str), encoding="utf-8")
    for i in range(10):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:  # Windows: a reader has the file open
            time.sleep(0.05 * (i + 1))
    os.replace(tmp, path)  # last try: let the error propagate


def pid_alive(pid: int | None) -> bool:
    """Whether a process with this pid exists. A pid that was reused looks alive; load_job's
    heartbeat check catches that. On Windows a process we may not query counts as dead; on POSIX
    (PermissionError) as alive."""
    if not pid:
        return False
    if sys.platform == "win32":
        import ctypes

        kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
        handle = kernel32.OpenProcess(0x1000, False, int(pid))  # PROCESS_QUERY_LIMITED_INFORMATION
        if not handle:
            return False
        try:
            code = ctypes.c_ulong()
            if not kernel32.GetExitCodeProcess(handle, ctypes.byref(code)):
                return False
            return code.value == 259  # STILL_ACTIVE
        finally:
            kernel32.CloseHandle(handle)
    try:
        os.kill(int(pid), 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _is_dead(job: dict[str, Any]) -> bool:
    """Whether a queued/running job's worker is gone or stalled. A queued job without a pid is
    left alone for START_GRACE seconds after its creation: start_job writes the file before the pid."""
    beat = float(job.get("heartbeat") or job.get("created_at") or 0)
    starting = (job.get("status") == "queued" and not job.get("pid")
                and time.time() - float(job.get("created_at") or 0) < START_GRACE)
    return not starting and (not pid_alive(job.get("pid")) or time.time() - beat > STALE)


def load_job(job_id: str) -> dict[str, Any]:
    """The job, with a dead worker detected and marked "interrupted".

    Every reader goes through this, so the check runs (and may write the file) on any status or list
    call. "interrupted" is not strictly final: a worker that was only stalled (no heartbeat for
    STALE seconds) overwrites it with its own status on its next write. A queued job without a pid
    is left alone for START_GRACE seconds after its creation: start_job has written the file but
    not yet the pid, and marking it would make the worker's main() refuse to run it.
    """
    job = _read(job_id)
    if job.get("status") in ("queued", "running") and _is_dead(job):
        # Re-read before overwriting: the worker may have finished between our first read and now,
        # or written a fresh heartbeat. Never turn a terminal/ live job into "interrupted".
        current = _read(job_id)
        if current.get("status") not in ("queued", "running") or not _is_dead(current):
            return current
        job = current
        job["status"] = "interrupted"
        job["finished_at"] = time.time()
        cid = (job.get("progress") or {}).get("conversation_id")
        job["error"] = {
            "type": "Interrupted",
            "message": "The job's worker process stopped before finishing."
            + (f" The prompt was sent: run `chatmux recover {job_id}` to fetch the answer." if cid else ""),
            "conversation_id": cid,
        }
        tail = worker_log_tail(job_id)
        if tail:
            job["error"]["worker_log"] = tail
            job["error"]["message"] += f" Worker output: {config.jobs_dir() / (job_id + '.log')}"
        _write(job)
    return job


def worker_log_tail(job_id: str, lines: int = 30) -> str:
    """The end of the worker's stdout/stderr (a crash traceback lands here)."""
    try:
        text = (config.jobs_dir() / f"{job_id}.log").read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""
    return "\n".join(text.strip().splitlines()[-lines:])


def summary(job: dict[str, Any]) -> dict[str, Any]:
    """A compact view (no full text) for listings. ``chars`` counts the result, or the partial tail."""
    prog = job.get("progress") or {}
    res = job.get("result") or {}
    text = res.get("text") or prog.get("partial") or ""
    return {
        "id": job["id"],
        "kind": job.get("kind"),
        "status": job.get("status"),
        "target": job.get("target") or ",".join(job.get("targets") or []),
        "prompt": (job.get("prompt") or "")[:80],
        "created_at": job.get("created_at"),
        "finished_at": job.get("finished_at"),
        "chars": len(text),
        "note": prog.get("note"),
        "conversation_id": res.get("conversation_id") or prog.get("conversation_id"),
        "error": (job.get("error") or {}).get("message"),
    }


def list_jobs(limit: int = 30, status: str | None = None) -> list[dict[str, Any]]:
    """Summaries, most recently written first. Goes through load_job, so listing also marks dead jobs."""
    files = sorted(config.jobs_dir().glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
    out = []
    for f in files:
        try:
            job = load_job(f.stem)
        except JobNotFound:
            continue
        if status and job.get("status") != status:
            continue
        out.append(summary(job))
        if len(out) >= limit:
            break
    return out


def prune(days: float = KEEP_DAYS) -> int:
    """Delete finished jobs older than ``days``; returns how many.

    Goes through load_job, so a dead job still marked queued/running is marked interrupted and can
    be pruned too. An interrupted job's age counts from its last heartbeat (or creation), not from
    when a reader noticed it was dead. Also removes ``.tmp`` files that a writer left behind (it
    died between writing and replacing, see _write).
    """
    now = time.time()
    cutoff = now - days * 86400
    n = 0
    for f in config.jobs_dir().glob("*.json"):
        try:
            job = load_job(f.stem)
        except Exception:  # noqa: BLE001  (unreadable, or not a job id)
            continue
        if job.get("status") not in TERMINAL:
            continue
        if job.get("status") == "interrupted":
            last = max(float(job.get("heartbeat") or 0), float(job.get("created_at") or 0))
        else:
            last = float(job.get("finished_at") or job.get("created_at") or 0)
        if last < cutoff:
            f.unlink(missing_ok=True)
            f.with_suffix(".log").unlink(missing_ok=True)
            f.with_suffix(".cancel").unlink(missing_ok=True)
            n += 1
    # a live writer replaces its <id>.<pid>.tmp within seconds: an hour-old one is an orphan
    for t in config.jobs_dir().glob("*.tmp"):
        try:
            if t.stat().st_mtime < now - 3600:
                t.unlink()
        except OSError:
            pass
    # worker logs / cancel flags left behind when the job JSON is already gone
    for f in [*config.jobs_dir().glob("*.log"), *config.jobs_dir().glob("*.cancel")]:
        try:
            if not f.with_suffix(".json").exists() and f.stat().st_mtime < cutoff:
                f.unlink()
        except OSError:
            pass
    return n


# ------------------------------------------------------------------ control

def start_job(kind: str = "ask", **spec: Any) -> dict[str, Any]:
    """Create a job and launch its worker. ``spec`` for each kind:

    ask      target, prompt, options={conversation_id, model, thinking, mode, temporary,
             files, attach_mode, fallback, save_media, new_conversation}
    council  prompt, targets, judge, rounds, options={files, thinking, mode, ...}
    task     task ("review"|"decide"|"plan"|"diagnose"), text, targets, judge, rounds,
             task_options (decide's choices), options={files, ...}

    Returns the job as stored right after the launch (usually still "queued"). The spec keys are
    read back by _run: changing them means changing both.
    """
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {', '.join(KINDS)}")
    try:
        prune()  # opportunistic housekeeping; must never stop a job from starting
    except Exception:
        pass
    # sortable by creation time; the random suffix keeps ids started in the same second apart
    job_id = time.strftime("%Y%m%d-%H%M%S") + "-" + secrets.token_hex(3)
    job: dict[str, Any] = {
        "id": job_id,
        "kind": kind,
        "status": "queued",
        "created_at": time.time(),
        # the caller's cwd: the worker chdirs here so relative paths in the spec (files) resolve as
        # they would for the caller
        "cwd": os.getcwd(),
        **json.loads(json.dumps(spec, default=str)),  # must survive the trip through JSON
    }
    _write(job)  # must exist before the worker starts: main() reads it
    log = open(config.jobs_dir() / f"{job_id}.log", "ab")
    try:
        job["pid"] = _spawn([sys.executable, "-m", "chatmux.jobs", job_id], log)
    finally:
        log.close()  # the child has its own handle to the log
    # Record the spawned pid unless the worker already wrote its own. The worker always writes
    # os.getpid() once it runs: on Windows a venv's python.exe can be a launcher that starts the real
    # interpreter as a child, so the Popen pid is not always the worker's.
    try:
        cur = _read(job_id)
        if cur.get("status") == "queued" and not cur.get("pid"):  # the worker hasn't started writing yet
            cur["pid"] = job["pid"]
            _write(cur)
        return cur
    except JobNotFound:
        return job


def _spawn(cmd: list[str], log: Any) -> int:
    """Start ``cmd`` fully detached from the caller (no console, own process group/session), so it
    outlives the CLI or MCP host that started it. Output goes to ``log``. Returns the pid."""
    kw: dict[str, Any] = dict(stdin=subprocess.DEVNULL, stdout=log, stderr=log, cwd=os.getcwd(), close_fds=True)
    if sys.platform == "win32":
        base = subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW
        try:  # also leave the caller's job object, so closing the caller doesn't kill the worker
            return subprocess.Popen(cmd, creationflags=base | subprocess.CREATE_BREAKAWAY_FROM_JOB, **kw).pid
        except OSError:
            # the parent's job object forbids breakaway: the worker then stays in it, and dies with
            # the caller if that job kills its processes on close
            return subprocess.Popen(cmd, creationflags=base, **kw).pid
    # new session: no SIGHUP/Ctrl+C from the caller's terminal
    return subprocess.Popen(cmd, start_new_session=True, **kw).pid


async def wait_job(job_id: str, timeout: float = 600, poll: float = 1.0) -> dict[str, Any]:
    """Wait until the job finishes or ``timeout`` passes; returns the job either way (check its
    status). Polls the file, so it works from any process."""
    loop = asyncio.get_running_loop()
    deadline = loop.time() + max(0.0, timeout)
    while True:
        job = load_job(job_id)
        if job.get("status") in TERMINAL or loop.time() >= deadline:
            return job
        await asyncio.sleep(min(poll, max(0.05, deadline - loop.time())))


def cancel_job(job_id: str, grace: float = 10) -> dict[str, Any]:
    """Ask the worker to stop; kill it if it hasn't after ``grace`` seconds.

    Blocking (time.sleep): async callers run it in a thread (asyncio.to_thread).
    """
    job = load_job(job_id)
    if job.get("status") in TERMINAL:
        return job
    # the polite path: the worker's watchdog sees this within a second and cancels the job task,
    # which records "cancelled" and detaches from the browser cleanly (ChatMux.close)
    _path(job_id).with_suffix(".cancel").write_text(str(time.time()), encoding="utf-8")
    deadline = time.time() + grace
    while time.time() < deadline:
        time.sleep(0.5)
        job = load_job(job_id)
        if job.get("status") in TERMINAL:
            return job
    # backstop: the worker ignored the flag (hung, or busy outside the event loop)
    pid = job.get("pid")
    if pid and pid_alive(pid):
        try:
            if sys.platform == "win32":  # /T: the whole tree
                subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"], capture_output=True, timeout=15)
            else:
                _terminate_group(int(pid))
        except Exception:
            pass
    job = _read(job_id)
    if job.get("status") not in TERMINAL:  # a killed worker can't record it; do it for it
        job.update(status="cancelled", finished_at=time.time())
        _write(job)
    return job


def _terminate_group(pid: int) -> None:
    """POSIX: SIGTERM the worker's whole process group (the session _spawn's start_new_session gave
    it, so its child processes stop too); just the pid if it does not lead its own group (a reused
    pid must not take an unrelated group down) or the group cannot be signalled. The shared browser
    is not in it: browser.py starts it in a session of its own."""
    import signal

    try:
        pgid = os.getpgid(pid)
    except OSError:
        pgid = None
    if pgid == pid:
        try:
            os.killpg(pgid, signal.SIGTERM)
            return
        except OSError:
            pass
    os.kill(pid, signal.SIGTERM)


def recover_target(job: dict[str, Any]) -> tuple[str, str]:
    """(target incl. account, conversation id) to recover an interrupted / timed-out job's answer.

    Only "ask" jobs qualify: councils and tasks span several conversations. The worker records the
    conversation id and the owning "provider:account" in progress as soon as the stream reports them.
    """
    prog = job.get("progress") or {}
    err = job.get("error") or {}
    cid = prog.get("conversation_id") or err.get("conversation_id") or (job.get("result") or {}).get("conversation_id")
    target = prog.get("target") or job.get("target")
    if job.get("kind") != "ask" or not cid or not target:
        raise JobNotRecoverable(f"Job {job['id']} has no conversation to recover (it never got a conversation id).")
    return target, cid


# ------------------------------------------------------------------ worker

class _Progress:
    """Throttled writes of the worker's progress into the job file.

    Every update refreshes the in-memory heartbeat, but the file is rewritten at most every 2s
    unless ``force`` (status changes, conversation id, the watchdog's heartbeat). None-valued fields
    are ignored, so an update never erases a known value.
    """

    def __init__(self, job: dict[str, Any]):
        self.job = job
        self.last = 0.0
        job.setdefault("progress", {})

    def update(self, force: bool = False, **fields: Any) -> None:
        self.job["progress"].update({k: v for k, v in fields.items() if v is not None})
        now = time.time()
        self.job["heartbeat"] = now
        if force or now - self.last > 2:
            self.last = now
            _write(self.job)


async def _run(job: dict[str, Any]) -> None:
    """Run one job in the worker and record its outcome in ``job`` (and the file). Never raises for
    the job's own errors: they become status "error" with ``error`` set (incl. ``diagnostics``)."""
    from .client import ChatMux
    from .tasks import council, run_task

    prog = _Progress(job)
    job.update(status="running", started_at=time.time(), pid=os.getpid())
    prog.update(force=True, note="starting")
    opts = dict(job.get("options") or {})
    cancel_flag = _path(job["id"]).with_suffix(".cancel")
    main = asyncio.current_task()

    async def watchdog() -> None:
        # keeps the heartbeat fresh while the stream is quiet (deep research can be silent for
        # minutes) and turns the .cancel flag into a task cancellation
        beat = time.time()
        while True:
            await asyncio.sleep(1)
            if cancel_flag.exists():
                assert main is not None
                main.cancel()
                return
            if time.time() - beat >= HEARTBEAT:
                beat = time.time()
                prog.update(force=True)

    dog = asyncio.ensure_future(watchdog())
    llm = ChatMux()
    try:
        if job["kind"] == "ask":
            text = ""
            async for ev in llm.stream(job["target"], job["prompt"], **opts):
                if ev.type == "text":
                    text += ev.delta
                    prog.update(partial=text[-PARTIAL_CHARS:], chars=len(text))
                elif ev.type == "conversation":
                    # saved at once so `chatmux recover` works even if this worker dies. client.stream
                    # records the conversation's owner before yielding this event, so the lookup
                    # finds the account that actually answered.
                    owner = config.conversation_owner(ev.delta) or {}
                    acct = f"{owner['provider']}:{owner['account']}" if owner.get("account") else None
                    prog.update(force=True, conversation_id=ev.delta, target=acct)
                elif ev.type == "status":
                    if ev.delta.strip():
                        prog.update(force=True, note=ev.delta.strip()[:200])
                elif ev.type == "done" and ev.result is not None:
                    job["result"] = ev.result.to_dict()
        elif job["kind"] == "council":
            r = await council(
                llm, job["prompt"], job["targets"], judge=job.get("judge"), rounds=int(job.get("rounds") or 0),
                notify=lambda m: prog.update(force=True, note=m), **opts,
            )
            job["result"] = r.to_dict()
        else:
            r = await run_task(
                llm, job["task"], job.get("text") or "", job["targets"], judge=job.get("judge"),
                rounds=int(job.get("rounds") or 0), options=job.get("task_options"),
                notify=lambda m: prog.update(force=True, note=m), **opts,
            )
            job["result"] = r.to_dict()
        job.update(status="done", finished_at=time.time())
    except asyncio.CancelledError:  # from the watchdog (.cancel flag)
        job.update(status="cancelled", finished_at=time.time())
    except Exception as exc:  # noqa: BLE001
        cid = getattr(exc, "conversation_id", None) or job["progress"].get("conversation_id")
        message = str(exc)
        diag = getattr(exc, "diagnostics", None)
        # client sets conversation_id on a ResponseError only once the prompt was sent
        if job["kind"] == "ask" and isinstance(exc, ResponseError) and exc.conversation_id:
            # timed out / stalled after sending: the site usually finishes anyway; read it from the page
            prog.update(force=True, note=f"{exc} -- recovering the answer from the page")
            try:
                target = job["progress"].get("target") or job["target"]
                r = await llm.recover(target, exc.conversation_id, wait=float(llm.settings["response_timeout"]))
                r.warnings.insert(0, f"Recovered after: {exc}")
                job["result"] = r.to_dict()
                job.update(status="done", finished_at=time.time())
            except Exception as exc2:  # noqa: BLE001
                # the original failure stays the error (type, conversation id, its bundle first);
                # the recovery's failure is appended to the message
                message = f"{exc}; recovering the answer also failed: {exc2}"
                diag = diag or getattr(exc2, "diagnostics", None)
        if job.get("status") != "done":
            job.update(
                status="error",
                finished_at=time.time(),
                error={"type": type(exc).__name__, "message": message, "conversation_id": cid,
                       "diagnostics": diag},
            )
    finally:
        dog.cancel()
        try:
            # bounded: a hung browser must not keep the final status from being written
            await asyncio.wait_for(llm.close(), 15)
        except BaseException:
            pass
        cancel_flag.unlink(missing_ok=True)
        if job.get("result"):
            job["progress"].pop("partial", None)  # the full text is in result
        prog.update(force=True)


def main(argv: list[str] | None = None) -> int:
    """Worker entry point (``python -m chatmux.jobs <id>``), started by _spawn. stdout/stderr go to
    ``<id>.log``. Runs a job only while it is still "queued", so a job never runs twice."""
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 1:
        print("usage: python -m chatmux.jobs <job-id>", file=sys.stderr)
        return 2
    job = _read(argv[0])
    if job.get("status") != "queued":
        print(f"job {job['id']} is {job.get('status')}; not running it again", file=sys.stderr)
        return 1
    if job.get("cwd"):  # the caller's cwd, so relative paths in the spec resolve (best effort)
        try:
            os.chdir(job["cwd"])
        except OSError:
            pass
    try:
        asyncio.run(_run(job))
    except BaseException as exc:  # crash outside the job's own handling: leave a readable error behind
        import traceback

        traceback.print_exc()  # into <id>.log
        # ``job`` is the dict _run was mutating, so the progress recorded so far is kept
        job.update(status="error", finished_at=time.time(),
                   error={"type": type(exc).__name__, "message": f"worker crashed: {exc}",
                          "worker_log": traceback.format_exc()[-4000:]})
        _write(job)
        return 1
    print(f"job {job['id']}: {job.get('status')}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
