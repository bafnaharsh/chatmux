"""OpenAI-compatible HTTP API, so existing OpenAI clients/agents can use web chats.

    chatmux serve                      # http://127.0.0.1:8765/v1
    OPENAI_BASE_URL=http://127.0.0.1:8765/v1 OPENAI_API_KEY=x your-tool ...

model:   "provider", "provider:account", optionally "/site-model", e.g.
         "chatgpt", "chatgpt:work", "gemini/deeper", "claude:team/opus"
extras (request body, all optional):
         conversation_id   continue a web conversation (returned as `conversation_id`)
         mode              chat | search | research | image | video | canvas
         thinking          off | low | medium | high | max   (`reasoning_effort` is mapped too)
         temporary         true = don't save to the site's history
         fallback          ["gemini", ...] targets to use if every account of the model fails
         files             local paths to attach (only from loopback clients); attach_mode
         web_model         site model name, instead of the "/site-model" suffix
         tools             ["Study and learn", ...] more tools to switch on, by their label in the site's UI
Images in messages (`image_url` parts with data: URLs) are uploaded to the site.
Responses carry a `chatmux` object with target, conversation_id, media, sources, warnings.

Only the newest user message is sent when `conversation_id` is given (the site keeps the
history). Otherwise earlier messages are folded into one prompt as a transcript. A `conversation_id` from
another provider/account than `model` is handed off (history.py): the new site gets the conversation so far,
from chatmux's transcript, or from `messages` when there is none (409 handoff_unavailable without either).

Also: POST /v1/fanout, POST /v1/council (council or a task: review/decide/plan/diagnose),
POST/GET/DELETE /v1/jobs (background jobs; GET /v1/jobs/{id}?wait=60), POST /v1/recover,
GET /v1/history (conversations, newest first) and GET /v1/history/{conversation_id} (one transcript),
GET /v1/options/{target}?cached=false (what the site's menus offer now, what changed, the overrides) and
PUT /v1/options/{provider}/overrides {"key": "mode:research", "labels": ["Deep research"]} (labels: [] removes).
These mirror the CLI (cli.py) and MCP tools (mcp_server.py) over client.ChatMux, jobs.py and tasks.py.

Errors use OpenAI's shape {"error": {"message", "type", "code"}}, plus "diagnostics" (bundle path) when one
was saved. Status: a body that is not a JSON object (read_body), UnknownProvider / ValueError /
AnonymousNotSupported 400, JobNotFound 404, AttachmentError 422, ProviderNotSetUp 409, HandoffUnavailable 409,
NotLoggedIn 401,
usage limit (ResponseError 429) 429, other ChatMuxError 502, anything else 500.

Security: the API drives the user's logged-in accounts. run() refuses a non-loopback host without
--api-key; with a key every /v1 path needs "Authorization: Bearer <key>". `files` (local paths) are taken
only from loopback clients, so a remote client cannot make the server read and upload local files.

Layout: request helpers (prompt folding, images, model parsing, usage); create_app() (error mapping,
auth middleware, ask_kwargs, endpoints); run().
"""

from __future__ import annotations

import asyncio
import base64
import binascii
import ipaddress
import json
import mimetypes
import secrets
import time
import uuid
from contextlib import asynccontextmanager
from typing import Any, AsyncIterator

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse

from . import catalog, config, history as historymod, jobs as jobsmod
from .client import ChatMux
from .errors import (
    AnonymousNotSupported,
    AttachmentError,
    HandoffUnavailable,
    JobNotFound,
    NotLoggedIn,
    ProviderNotSetUp,
    ResponseError,
    UnknownProvider,
    ChatMuxError,
)
from .tasks import TASKS, council, run_task
from .types import ChatResult

# OpenAI `reasoning_effort` values -> chatmux thinking levels (an explicit `thinking` wins)
_EFFORT = {"none": "off", "minimal": "off", "low": "low", "medium": "medium", "high": "high", "xhigh": "max", "max": "max"}


def _content_text(content: Any) -> str:
    """Text of a message's content: a string, or the text parts of a list (images: extract_images)."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for p in content:
            if isinstance(p, dict) and p.get("type") in ("text", "input_text") and isinstance(p.get("text"), str):
                parts.append(p["text"])
            elif isinstance(p, str):
                parts.append(p)
        return "\n".join(parts)
    return "" if content is None else str(content)


def build_prompt(messages: list[dict[str, Any]], continuing: bool) -> str:
    """Fold OpenAI chat messages into the single prompt a web chat takes.

    continuing (a conversation_id was given): only the newest user message; the site already keeps the
    conversation's history, so earlier messages (system messages included) are not resent.
    Otherwise: system/developer messages become "Instructions", earlier turns a transcript, then the
    newest user message. Messages after it (e.g. an assistant prefill) are dropped. Raises ValueError."""
    msgs = [(m.get("role", "user"), _content_text(m.get("content"))) for m in messages if isinstance(m, dict)]
    msgs = [(r, t) for r, t in msgs if t.strip()]
    if not msgs:
        raise ValueError("messages contain no text")
    # no user message at all: treat the last message as the question
    last_user = max((i for i, (r, _) in enumerate(msgs) if r == "user"), default=len(msgs) - 1)
    if continuing:
        return msgs[last_user][1]
    system = "\n\n".join(t for r, t in msgs if r in ("system", "developer"))
    history = [(r, t) for r, t in msgs[:last_user] if r not in ("system", "developer")]
    question = msgs[last_user][1]
    parts = []
    if system:
        parts.append(f"Instructions:\n{system}")
    if history:
        names = {"user": "User", "assistant": "Assistant", "tool": "Tool result"}
        convo = "\n\n".join(f"{names.get(r, r.title())}: {t}" for r, t in history)
        parts.append(f"Conversation so far:\n{convo}")
    if parts:
        parts.append(f"Now answer this message from the user:\n{question}")
        return "\n\n".join(parts)
    return question


def extract_images(messages: list[dict[str, Any]], continuing: bool) -> tuple[list[str], list[str]]:
    """Save data: URL images from the user messages that will be sent; returns (paths, warnings).

    Matches build_prompt: only the newest user message when continuing, else every user message.
    Remote (http) image URLs are not fetched; they are skipped with a warning. Files go to
    config.tmp_dir() and are uploaded like any attachment; files.cleanup_tmp (run by files.prepare) deletes
    them after two days. Until then a handoff of the conversation can attach them again (history.py)."""
    users = [m for m in messages if isinstance(m, dict) and m.get("role", "user") == "user"]
    if continuing:
        users = users[-1:]
    paths: list[str] = []
    warnings: list[str] = []
    for m in users:
        content = m.get("content")
        if not isinstance(content, list):
            continue
        for part in content:
            if not isinstance(part, dict) or part.get("type") not in ("image_url", "input_image"):
                continue
            url = part.get("image_url")
            url = url.get("url") if isinstance(url, dict) else url
            if not isinstance(url, str):
                continue
            if not url.startswith("data:"):
                warnings.append(f"image {url[:80]} skipped: only data: URLs are uploaded")
                continue
            header, _, data = url.partition(",")  # "data:image/png;base64" , payload
            mime = header[5:].split(";")[0] or "image/png"
            try:
                raw = base64.b64decode(data, validate=False) if ";base64" in header else data.encode()
            except (binascii.Error, ValueError):
                warnings.append("an image could not be decoded")
                continue
            ext = mimetypes.guess_extension(mime) or ".png"
            path = config.tmp_dir() / f"img-{uuid.uuid4().hex[:12]}{ext}"
            path.write_bytes(raw)
            paths.append(str(path))
    return paths, warnings


def _is_loopback(request: Request) -> bool:
    """The TCP peer is this machine. Gates `files` (local paths); see ask_kwargs.

    "testclient" is the host Starlette's TestClient reports. Pitfall: behind a reverse proxy on this
    machine every client looks local, so the files gate no longer distinguishes remote clients."""
    if request.headers.get("x-forwarded-for") or request.headers.get("forwarded"):
        return False
    host = request.client.host if request.client else ""
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return host in ("localhost", "testclient")


def parse_model(model: str) -> tuple[str, str | None]:
    """'gemini:work/deeper' -> ('gemini:work', 'deeper'): target, then the site's model name (or None)."""
    target, _, site_model = (model or "").partition("/")
    return target.strip(), (site_model.strip() or None)


def _usage(prompt: str, text: str) -> dict[str, int]:
    p, c = max(1, len(prompt) // 4), max(1, len(text) // 4)  # rough: the web apps don't report tokens
    return {"prompt_tokens": p, "completion_tokens": c, "total_tokens": p + c}


def _ext(r: ChatResult) -> dict[str, Any]:
    """The `chatmux` extension object added to chat completion responses (OpenAI clients ignore it)."""
    return {
        "target": r.target,
        "conversation_id": r.conversation_id,
        "url": r.url,
        "media": [m.__dict__ for m in r.media],
        "sources": r.sources,
        "warnings": r.warnings,
        "source": r.source,
        # the conversation moved here from another provider (history.py)
        **({"handoff": r.meta["handoff"]} if r.meta.get("handoff") else {}),
        # what each requested model / mode / tool matched in the site's menus (catalog.py)
        **({"options": r.meta["options"]} if r.meta.get("options") else {}),
    }


def create_app(api_key: str | None = None) -> FastAPI:
    """The FastAPI app. api_key: require "Authorization: Bearer <api_key>" on every /v1 path."""
    # One ChatMux per app (requests share its browser connection, tabs and account locks), created at
    # startup. close() at shutdown only detaches: the browser stays warm until its idle watchdog stops it.
    state: dict[str, ChatMux] = {}

    @asynccontextmanager
    async def lifespan(_app: Any) -> AsyncIterator[None]:
        state["llm"] = ChatMux()
        try:
            yield
        finally:
            await state["llm"].close()

    app = FastAPI(title="chatmux", lifespan=lifespan)

    def error(status: int, message: str, etype: str = "invalid_request_error") -> JSONResponse:
        """OpenAI-style error body, so OpenAI clients report the message."""
        return JSONResponse({"error": {"message": message, "type": etype, "code": status}}, status_code=status)

    def map_error(exc: Exception) -> JSONResponse:
        """Exception -> HTTP error (table in the module docstring), plus the diagnostics bundle path if saved."""
        resp = _map_error(exc)
        path = getattr(exc, "diagnostics", None)
        if path:
            body = json.loads(resp.body)
            body["error"]["diagnostics"] = path
            return JSONResponse(body, status_code=resp.status_code)
        return resp

    def _map_error(exc: Exception) -> JSONResponse:
        # Order matters: the specific ChatMuxError subclasses before the 502 catch-all.
        # ValueError covers bad requests found deeper down (e.g. an empty prompt, a council without targets).
        if isinstance(exc, (UnknownProvider, ValueError, AnonymousNotSupported, JobNotFound)):
            return error(404 if isinstance(exc, JobNotFound) else 400, str(exc))
        if isinstance(exc, AttachmentError):
            return error(422, str(exc), "attachment_error")
        if isinstance(exc, HandoffUnavailable):
            # follow-up on another provider, no transcript to carry: send `messages` with the history
            return error(409, str(exc), "handoff_unavailable")
        if isinstance(exc, ProviderNotSetUp):
            # never set up: the user must run `chatmux login <target>` (or --anonymous) first
            return error(409, str(exc), "not_set_up")
        if isinstance(exc, NotLoggedIn):
            return error(401, str(exc), "not_logged_in")
        if isinstance(exc, ResponseError) and exc.status == 429:  # includes UsageLimit
            return error(429, str(exc), "rate_limit")
        if isinstance(exc, ChatMuxError):
            # the upstream site failed (page/stream error, every account and fallback failed, ...)
            return error(502, str(exc), "provider_error")
        return error(500, f"{type(exc).__name__}: {exc}", "server_error")

    @app.middleware("http")
    async def auth(request: Request, call_next: Any) -> Any:
        """Bearer check on /v1 paths only (FastAPI's /docs and /openapi.json stay open)."""
        if api_key and request.url.path.startswith("/v1"):
            given = request.headers.get("authorization", "")
            if not secrets.compare_digest(given, f"Bearer {api_key}"):  # constant-time: no timing leak of the key
                return error(401, "invalid API key", "authentication_error")
        return await call_next(request)

    async def read_body(request: Request) -> dict[str, Any] | JSONResponse:
        """The request's JSON object, or a 400 error response to return as is (invalid JSON, not an object)."""
        try:
            body = await request.json()
        except ValueError:  # JSONDecodeError, or bytes that are not UTF-8 (UnicodeDecodeError)
            return error(400, "body must be valid JSON")
        if not isinstance(body, dict):
            return error(400, "body must be a JSON object")
        return body

    async def ask_kwargs(request: Request, body: dict[str, Any], site_model: str | None = None,
                   thinking: str | None = None) -> dict[str, Any]:
        """Ask options from a request body (shared by chat, fanout, jobs, council).

        Returns ChatMux.stream keyword arguments without None values, plus a private "_warnings" entry
        (image extraction warnings) that every caller must pop before passing the dict on.
        Raises ValueError (-> 400) for bad `files`, or `files` from a non-loopback client.
        Message images are written to temp files only after these checks, so a request rejected here
        leaves no files behind; callers do their own checks before calling this, for the same reason."""
        conversation_id = body.get("conversation_id")
        files = body.get("files") or []
        # Security: local paths make the server read this machine's files and send them to a web chat,
        # so only a client on this machine may name them. Images in messages (data: URLs) are fine from anywhere.
        if files and not _is_loopback(request):
            raise ValueError("files (local paths) are only accepted from this machine; send images as data: URLs")
        if not isinstance(files, list) or not all(isinstance(f, str) for f in files):
            raise ValueError("files must be a list of paths")
        images, img_warn = await asyncio.to_thread(
            extract_images, body.get("messages") or [], bool(conversation_id)
        )
        fallback = body.get("fallback") or []
        if isinstance(fallback, str):
            fallback = [t.strip() for t in fallback.split(",") if t.strip()]
        tools = body.get("tools") or []
        if isinstance(tools, str):
            tools = [tools]
        if not isinstance(tools, list) or not all(isinstance(t, str) for t in tools):
            raise ValueError("tools must be a list of labels, e.g. [\"Study and learn\"]")
        kw: dict[str, Any] = dict(
            conversation_id=conversation_id,
            model=site_model or body.get("web_model"),
            thinking=thinking or body.get("thinking") or _EFFORT.get(str(body.get("reasoning_effort") or "").lower()),
            mode=body.get("mode"),
            temporary=bool(body.get("temporary")),
            files=(list(files) + images) or None,
            attach_mode=body.get("attach_mode") or "auto",
            fallback=fallback or None,
            tools=tools or None,
            # a follow-up on another provider is handed off (history.py); the client's own messages serve as
            # the conversation so far when chatmux has no transcript of it
            history=([m for m in body.get("messages") or [] if isinstance(m, dict)] or None) if conversation_id else None,
        )
        if img_warn:
            kw["_warnings"] = img_warn
        return {k: v for k, v in kw.items() if v is not None}

    @app.get("/v1/models")
    async def models() -> dict[str, Any]:
        """Set-up providers only: "provider" (any usable account) and each "provider:account"."""
        now = int(time.time())
        data = []
        for p in state["llm"].providers():
            status = p.get("status") or ("verified" if p.get("name") in ("chatgpt", "gemini", "perplexity")
                                         else "experimental")
            metadata = {"status": status, "tested": bool(p.get("tested", status == "verified"))}
            if not p["accounts"]:
                continue
            data.append({"id": p["name"], "object": "model", "created": now, "owned_by": p["title"], **metadata})
            for acct in p["accounts"]:
                data.append({"id": f"{p['name']}:{acct}", "object": "model", "created": now,
                             "owned_by": p["title"], **metadata})
        return {"object": "list", "data": data}

    @app.get("/v1/providers")
    async def providers() -> dict[str, Any]:
        verified = {"chatgpt", "gemini", "perplexity"}
        rows = []
        for info in state["llm"].providers():
            row = dict(info)
            status = row.get("status") or ("verified" if row.get("name") in verified else "experimental")
            row["status"] = status
            row["tested"] = bool(row.get("tested", status == "verified"))
            rows.append(row)
        return {"providers": rows}

    @app.get("/v1/accounts")
    async def accounts() -> dict[str, Any]:
        """Sanitized account metadata only; browser cookies and storage_state are never exposed."""
        rows = []
        for row in state["llm"].accounts():
            rows.append({
                "target": row.get("target"),
                "provider": row.get("provider"),
                "account": row.get("account"),
                "mode": row.get("mode"),
                "available": row.get("available"),
                "unavailable_reason": row.get("unavailable_reason"),
                "cooldown_until": row.get("cooldown_until"),
                "uses_today": row.get("uses_today", 0),
            })
        return {"accounts": rows}

    @app.post("/v1/chat/completions")
    async def chat(request: Request) -> Any:
        """OpenAI chat completions over ChatMux.ask (non-streaming) or ChatMux.stream (stream: true)."""
        body = await read_body(request)
        if isinstance(body, JSONResponse):
            return body
        llm = state["llm"]
        target, site_model = parse_model(str(body.get("model") or ""))
        if not target:
            return error(400, "model is required, e.g. 'chatgpt' or 'gemini:work'")
        conversation_id = body.get("conversation_id")
        thinking = body.get("thinking") or _EFFORT.get(str(body.get("reasoning_effort") or "").lower())
        try:
            prompt = build_prompt(body.get("messages") or [], continuing=bool(conversation_id))
        except ValueError as exc:
            return error(400, str(exc))
        try:
            kwargs = await ask_kwargs(request, body, site_model, thinking)
        except ValueError as exc:
            return error(400, str(exc))
        cid = f"chatcmpl-{uuid.uuid4().hex[:24]}"
        created = int(time.time())
        model_name = body.get("model")

        img_warn = kwargs.pop("_warnings", [])
        if not body.get("stream"):
            try:
                r = await llm.ask(target, prompt, **kwargs)
            except Exception as exc:  # noqa: BLE001
                return map_error(exc)
            r.warnings.extend(img_warn)
            msg: dict[str, Any] = {"role": "assistant", "content": r.text}
            if r.reasoning:
                msg["reasoning_content"] = r.reasoning
            return {
                "id": cid, "object": "chat.completion", "created": created, "model": model_name,
                "choices": [{"index": 0, "message": msg, "finish_reason": "stop"}],
                "usage": _usage(prompt, r.text),
                "conversation_id": r.conversation_id,
                "chatmux": _ext(r),
            }

        # Streaming. Once StreamingResponse starts, the 200 status is sent and cannot change. So the first
        # event is awaited here: picking the account, setup/login checks and sending the prompt happen
        # before it, and their errors still become a proper HTTP status. Later errors go out as an SSE
        # error chunk (see gen).
        events = llm.stream(target, prompt, **kwargs)
        try:  # surface setup/login errors as a proper HTTP status before streaming starts
            first = await events.__anext__()
        except StopAsyncIteration:
            return error(502, "empty answer", "provider_error")
        except Exception as exc:  # noqa: BLE001
            return map_error(exc)

        def chunk(delta: dict[str, Any], finish: str | None = None, **extra: Any) -> str:
            obj = {"id": cid, "object": "chat.completion.chunk", "created": created, "model": model_name,
                   "choices": [{"index": 0, "delta": delta, "finish_reason": finish}], **extra}
            return f"data: {json.dumps(obj, ensure_ascii=False)}\n\n"

        async def gen() -> AsyncIterator[str]:
            yield chunk({"role": "assistant", "content": ""})
            ev = first
            try:
                while True:
                    if ev.type == "text":
                        yield chunk({"content": ev.delta})
                    elif ev.type == "reasoning":
                        yield chunk({"reasoning_content": ev.delta})
                    elif ev.type == "status":
                        # SSE comment line: OpenAI clients ignore it, raw readers see progress
                        yield ": " + ev.delta.replace("\n", " ") + "\n\n"
                    elif ev.type == "done" and ev.result is not None:
                        # final chunk carries conversation_id and the chatmux object (OpenAI clients ignore extras)
                        r = ev.result
                        r.warnings.extend(img_warn)
                        yield chunk({}, "stop", conversation_id=r.conversation_id, chatmux=_ext(r),
                                    usage=_usage(prompt, r.text))
                    try:
                        ev = await events.__anext__()
                    except StopAsyncIteration:
                        break
            except Exception as exc:  # noqa: BLE001
                # mid-stream failure: the status is already 200, so report it in-band
                err = {'message': str(exc), 'type': type(exc).__name__}
                if getattr(exc, "diagnostics", None):
                    err["diagnostics"] = exc.diagnostics  # type: ignore[attr-defined]
                yield f"data: {json.dumps({'error': err})}\n\n"
            finally:
                # also runs when the HTTP client disconnects: closing the client's stream releases the account
                await events.aclose()
            yield "data: [DONE]\n\n"

        return StreamingResponse(gen(), media_type="text/event-stream")

    @app.post("/v1/fanout")
    async def fanout(request: Request) -> Any:
        """{"targets": ["chatgpt", "gemini"], "prompt": "...", ...extras} -> one result per target."""
        body = await read_body(request)
        if isinstance(body, JSONResponse):
            return body
        targets = body.get("targets") or []
        if not targets or not body.get("prompt"):
            return error(400, "targets and prompt are required")
        try:
            kw = await ask_kwargs(request, body)
        except ValueError as exc:
            return error(400, str(exc))
        # fanout starts a new chat on each target and takes no fallback (as the MCP fanout tool)
        kw.pop("_warnings", None)
        kw.pop("conversation_id", None)
        kw.pop("fallback", None)
        kw.pop("history", None)
        # ChatMux.fanout returns exceptions in place of results: one error entry per failed target
        results = await state["llm"].fanout(targets, body["prompt"], **kw)
        return {"results": [r.to_dict() if isinstance(r, ChatResult) else {"target": t, "error": str(r),
                                                                     "diagnostics": getattr(r, "diagnostics", None)}
                            for t, r in zip(targets, results)]}

    @app.post("/v1/batch")
    async def batch(request: Request) -> Any:
        """{"prompts": [...], "targets": [...], "mode": ..., "thinking": ...}."""
        body = await read_body(request)
        if isinstance(body, JSONResponse):
            return body
        prompts = body.get("prompts")
        targets = body.get("targets")
        if not isinstance(prompts, list) or not prompts or not all(isinstance(p, str) for p in prompts):
            return error(400, "prompts must be a non-empty list of strings")
        if not isinstance(targets, list) or not targets or not all(isinstance(t, str) for t in targets):
            return error(400, "targets must be a non-empty list of strings")
        try:
            results = await state["llm"].batch(
                prompts,
                targets,
                mode=body.get("mode"),
                thinking=body.get("thinking"),
            )
        except Exception as exc:  # noqa: BLE001
            return map_error(exc)
        rows = []
        for i, (prompt, result) in enumerate(zip(prompts, results)):
            if isinstance(result, ChatResult):
                row = result.to_dict()
            else:
                row = {
                    "error": str(result),
                    "diagnostics": getattr(result, "diagnostics", None),
                }
            rows.append({"index": i, "prompt": prompt, **row})
        return {"results": rows}

    def _prompt_of(body: dict[str, Any]) -> str:
        """A plain "prompt" if given, else the prompt folded from "messages" (build_prompt)."""
        if body.get("prompt"):
            return str(body["prompt"])
        return build_prompt(body.get("messages") or [], continuing=bool(body.get("conversation_id")))

    @app.post("/v1/council")
    async def council_ep(request: Request) -> Any:
        """{"targets": [...], "prompt": "...", "judge": ..., "rounds": 0, "files": [...]} for a council;
        for a task add "task": "review"|"decide"|"plan"|"diagnose" and send "text" ("prompt" works too;
        "text" wins if both are given) (+ "options": [...] for decide); "temporary": true as in chat;
        "background": true returns a job instead.
        tasks.council / tasks.run_task, or jobs.start_job("council" | "task")."""
        body = await read_body(request)
        if isinstance(body, JSONResponse):
            return body
        targets = body.get("targets") or []
        task = body.get("task")
        if not targets:
            return error(400, "targets are required")
        if task and task not in TASKS:
            return error(400, f"task must be one of {', '.join(TASKS)}")
        try:
            rounds = int(body.get("rounds") or 0)
        except (TypeError, ValueError):
            return error(400, "rounds must be a whole number")
        text = (body.get("text") or body.get("prompt")) if task else body.get("prompt")
        # checked before ask_kwargs writes message images to temp files, so a rejected request leaves none;
        # only review may lack text (it can work from files alone), which needs ask_kwargs' file list
        if not text and task != "review":
            return error(400, "prompt (or text for a task) is required")
        try:
            kw = await ask_kwargs(request, body)
        except ValueError as exc:
            return error(400, str(exc))
        if not text and not kw.get("files"):  # no files at all, so no images were written either
            return error(400, "prompt (or text for a task) is required")
        # not passed to councils/tasks; temporary is (panelists and the judge take it like any ask, as in the CLI)
        for k in ("_warnings", "conversation_id", "fallback", "history"):
            kw.pop(k, None)
        spec = dict(targets=targets, judge=body.get("judge"), rounds=rounds, options=kw)
        try:
            if body.get("background"):
                if task:
                    job = jobsmod.start_job("task", task=task, text=text or "", task_options=body.get("options"), **spec)
                else:
                    job = jobsmod.start_job("council", prompt=text, **spec)
                return {"job_id": job["id"], "status": job["status"]}
            llm = state["llm"]
            if task:
                r = await run_task(llm, task, text or "", targets, judge=spec["judge"], rounds=spec["rounds"],
                                   options=body.get("options"), **kw)
            else:
                r = await council(llm, text, targets, judge=spec["judge"], rounds=spec["rounds"], **kw)
        except Exception as exc:  # noqa: BLE001
            return map_error(exc)
        return r.to_dict()

    @app.post("/v1/jobs")
    async def create_job(request: Request) -> Any:
        """Same body as /v1/chat/completions (model + messages, or model + prompt); returns a job.
        jobs.start_job("ask"): the answer is generated by a detached worker process; poll GET /v1/jobs/{id}."""
        body = await read_body(request)
        if isinstance(body, JSONResponse):
            return body
        target, site_model = parse_model(str(body.get("model") or body.get("target") or ""))
        if not target:
            return error(400, "model (target) is required")
        try:
            prompt = _prompt_of(body)
            kw = await ask_kwargs(request, body, site_model)
        except ValueError as exc:
            return error(400, str(exc))
        kw.pop("_warnings", None)
        try:
            job = jobsmod.start_job("ask", target=target, prompt=prompt, options=kw)
        except Exception as exc:  # noqa: BLE001
            return map_error(exc)
        return {"job_id": job["id"], "status": job["status"]}

    @app.get("/v1/history")
    async def get_history(limit: int = 20) -> Any:
        """Recorded conversations, newest first (history.list_threads)."""
        return {
            "conversations": await asyncio.to_thread(
                historymod.list_threads, limit=max(1, min(limit, 500))
            )
        }

    @app.get("/v1/history/{conversation_id}")
    async def get_thread(conversation_id: str) -> Any:
        """The transcript of the conversation (any of its ids), with where it moved between providers."""
        thread = await asyncio.to_thread(historymod.thread_of, conversation_id)
        if thread is None:
            return error(404, f"No transcript of conversation {conversation_id}.")
        thread.pop("pending", None)
        return thread

    @app.get("/v1/options/{target}")
    async def get_options(target: str, cached: bool = False) -> Any:
        """What the provider's menus offer this account (a live scan opens the site; cached reads the last
        scan), with thinking_map / mode_map, changes since the last scan and the overrides (client.list_options)."""
        try:
            return await state["llm"].list_options(target, cached=cached)
        except Exception as exc:  # noqa: BLE001
            return map_error(exc)

    @app.put("/v1/options/{provider}/overrides")
    async def put_override(provider: str, request: Request) -> Any:
        """Set (labels non-empty) or remove one label override in ~/.chatmux/options.json (catalog.set_override)."""
        body = await read_body(request)
        if isinstance(body, JSONResponse):
            return body
        labels = body.get("labels")
        if isinstance(labels, str):
            labels = [labels]
        if labels is not None and (not isinstance(labels, list) or not all(isinstance(x, str) for x in labels)):
            return error(400, "labels must be a list of strings")
        try:
            name = ChatMux.resolve(provider)[0].name
            overrides = await asyncio.to_thread(
                catalog.set_override, name, str(body.get("key") or ""), labels or None
            )
            return {"provider": name, "overrides": overrides}
        except Exception as exc:  # noqa: BLE001
            return map_error(exc)

    @app.get("/v1/jobs")
    async def get_jobs(status: str | None = None, limit: int = 30) -> Any:
        return {
            "jobs": await asyncio.to_thread(
                jobsmod.list_jobs, limit=limit, status=status
            )
        }

    @app.get("/v1/jobs/{job_id}")
    async def get_job(job_id: str, wait: float = 0) -> Any:
        """The raw job record (jobs.load_job), after waiting up to ?wait= seconds (max 600, as MCP get_job)."""
        try:
            return await jobsmod.wait_job(job_id, timeout=max(0.0, min(wait, 600.0)))
        except Exception as exc:  # noqa: BLE001
            return map_error(exc)

    @app.delete("/v1/jobs/{job_id}")
    async def delete_job(job_id: str) -> Any:
        """Cancel (not delete) the job; returns its record. The job file stays."""
        try:
            # cancel_job blocks (sleeps while the worker gets a grace period to stop): keep it off the event loop
            return await asyncio.to_thread(jobsmod.cancel_job, job_id)
        except Exception as exc:  # noqa: BLE001
            return map_error(exc)

    @app.post("/v1/recover")
    async def recover(request: Request) -> Any:
        """{"job_id": ...} or {"target": ..., "conversation_id": ...}: read the answer from the site.
        "wait": seconds to wait while the site is still generating (default 600, max 1800, as MCP recover)."""
        body = await read_body(request)
        if isinstance(body, JSONResponse):
            return body
        try:
            wait = max(0.0, min(float(600 if body.get("wait") is None else body["wait"]), 1800.0))
        except (TypeError, ValueError):
            return error(400, "wait must be a number of seconds")
        try:
            if body.get("job_id"):
                job = await asyncio.to_thread(jobsmod.load_job, body["job_id"])
                target, conv = await asyncio.to_thread(jobsmod.recover_target, job)
            else:
                target, conv = body.get("target") or body.get("model"), body.get("conversation_id")
                if not target or not conv:
                    return error(400, "job_id, or target and conversation_id, are required")
            r = await state["llm"].recover(target, conv, wait=wait)
        except Exception as exc:  # noqa: BLE001
            return map_error(exc)
        return r.to_dict()

    return app


def run(host: str = "127.0.0.1", port: int = 8765, api_key: str | None = None) -> None:
    """`chatmux serve`. Blocks; uvicorn runs its own event loop."""
    import uvicorn

    # Anyone who can reach the port could chat as the user, so a non-loopback host needs a key.
    # A literal name check: other spellings of loopback (127.0.0.2, [::1]) are refused too, erring safe.
    if host not in ("127.0.0.1", "localhost", "::1") and not api_key:
        raise SystemExit("Refusing to listen beyond localhost without --api-key (it drives your logged-in accounts).")
    print(f"chatmux OpenAI-compatible API on http://{host}:{port}/v1", flush=True)
    uvicorn.run(create_app(api_key), host=host, port=port, log_level="warning")


if __name__ == "__main__":
    run()
