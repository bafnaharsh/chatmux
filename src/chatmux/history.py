"""Local conversation transcripts, and handing a conversation from one provider (or account) to another.

Why: a web chat lives on the site and account that started it. Another provider, or another login of the same
provider, cannot open it. To continue a conversation somewhere else ("handoff"), chatmux keeps its own copy of
each conversation and sends it to the new site as context.

Model: a **thread** is one logical conversation. It holds the transcript (``turns``) and every site chat
("native" conversation) that took part in it, with how many turns each has seen. ``head`` is the chat that
answered last. A follow-up names any conversation id of the thread plus a target, and ``plans()`` decides:

  native  the target is where the thread was last answered: continue that chat as usual (also when the caller
          named an older id of the thread: the conversation moved on, so it continues where it now lives)
  delta   the target holds an earlier chat of this thread (A -> B -> back to A): reopen that chat and send it
          only the turns it missed. It keeps its own context, uploads and reasoning, and the message stays short.
  full    otherwise: a new chat on the target, seeded with the transcript (opening request + newest turns, within
          ``handoff_max_chars``); earlier uploads still on disk are attached again.

A delta that fails before answering (chat deleted, account out of messages, logged-out redirect) falls back to a
full handoff on the same provider. The provider being left is never contacted, so a site that is out of
messages, logged out or blocked can always be switched away from. The stored transcript keeps what the user
actually sent: the handoff framing goes only into the outgoing message.

Recording: client.stream() calls begin() when the site assigns the conversation id (the prompt is "pending")
and finish() with the answer; ChatMux.recover() also calls finish(), so an answer read back after a timeout
completes the turn. Nothing is recorded for ``temporary`` asks or with the ``history`` setting off, and the
thread only changes once an answer arrived: a handoff that fails is simply redone by the next attempt.

Files (``~/.chatmux/history``): ``threads/<thread id>.json`` (the thread id is its first conversation id) and
``index.json`` (conversation id -> thread id). One lock (``history.lock``) covers both; writes are one per
ask. Transcripts hold prompts and answers as plain text, like the sites' own histories, and leave the machine
only as the context of a handoff the caller asked for. Ideas taken from T3 Code's provider handoff
(github.com/pingdotgg/t3code): built only from the local record, budgeted, newest prompt never cut,
"delta since the target last saw it" when switching back.
"""

from __future__ import annotations

import re
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator, Sequence

from filelock import FileLock

from . import config
from .errors import HandoffUnavailable

MAX_TURN_CHARS = 40_000  # per stored message: inline attachments can be large
MAX_CARRIED_FILES = 10  # earlier files attached again on a handoff (files.MAX_UPLOADS per prompt)
KEEP_THREADS = 1000  # newest threads kept
KEEP_DAYS = 90
PENDING_DAYS = 7  # a prompt whose answer never arrived (and was never recovered) is dropped after this
DEFAULT_MAX_CHARS = 60_000  # the ``handoff_max_chars`` setting: whole first message of a handoff, new prompt included


def enabled(settings: dict[str, Any]) -> bool:
    return bool(settings.get("history", True))


# ------------------------------------------------------------------ storage

def history_dir() -> Path:
    p = config.home() / "history"
    (p / "threads").mkdir(parents=True, exist_ok=True)
    return p


def _safe(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]", "_", name)[:150]


def _thread_path(thread_id: str) -> Path:
    return history_dir() / "threads" / f"{_safe(thread_id)}.json"


@contextmanager
def _locked() -> Iterator[dict[str, str]]:
    """The index (conversation id -> thread id) under the history lock; written back when the block ends."""
    d = history_dir()
    with FileLock(str(d / "history.lock"), timeout=30):
        index = config._read_json(d / "index.json", {})
        yield index
        config._write_json(d / "index.json", index)


def _load_thread(thread_id: str | None) -> dict[str, Any] | None:
    if not thread_id:
        return None
    try:
        doc = config._read_json(_thread_path(thread_id), None)
    except OSError:  # a locked/unreadable file (Windows replace race) must not fail the ask
        return None
    return doc if isinstance(doc, dict) else None


def thread_of(conversation_id: str | None) -> dict[str, Any] | None:
    """The thread a conversation id belongs to, or None."""
    if not conversation_id:
        return None
    try:
        tid = config._read_json(history_dir() / "index.json", {}).get(conversation_id)
    except OSError:
        return None
    return _load_thread(tid)


def _new_thread(thread_id: str, partial: bool) -> dict[str, Any]:
    now = time.time()
    return {"thread_id": thread_id, "created_at": now, "updated_at": now, "partial": partial, "turns": [],
            "natives": {}, "head": None, "switches": [], "pending": {}}


def _cap(text: str) -> str:
    if len(text) <= MAX_TURN_CHARS:
        return text
    return text[:MAX_TURN_CHARS] + f"\n[... {len(text) - MAX_TURN_CHARS} more characters not kept]"


# ------------------------------------------------------------------ planning

def _split_target(target: str | None) -> tuple[str, str]:
    p, _, a = (target or "").partition(":")
    return p, a


def _matches(target: str | None, provider: str, account: str | None) -> bool:
    p, a = _split_target(target)
    return p == provider and (account is None or a == account)


@dataclass
class Plan:
    """How one target takes the ask (see the module docstring). ``stream()`` turns it into an attempt.

    action           "new" (fresh chat), "last" (the account's last chat, new_conversation=False),
                     "native", "delta" or "full"
    conversation_id  the site chat to continue (native, delta); None opens a new chat
    account          the account that owns it (native/delta with a known transcript), else the requested one
    turns            what the message carries: the turns the chat missed (delta) or the transcript (full)
    from_target      where the conversation was last answered ("provider:account")
    """

    action: str
    conversation_id: str | None = None
    account: str | None = None
    thread_id: str | None = None
    turns: list[dict[str, Any]] = field(default_factory=list)
    from_target: str | None = None
    requested: str | None = None  # the conversation id the caller named
    partial: bool = False  # the transcript misses the conversation's start (it predates chatmux's records)
    seed: bool = False  # turns come from the caller (HTTP ``messages``), not from a local thread
    omitted: int = 0
    carried: list[str] = field(default_factory=list)
    carry_files: bool = True  # attach earlier files again (turned off when the site refuses them)

    @property
    def is_handoff(self) -> bool:
        return self.action in ("delta", "full")

    @property
    def continuing(self) -> bool:
        """Continues an existing site chat (failures are then not the account's fault, see _record_failure)."""
        return self.action in ("native", "delta", "last")

    def message(self, prompt: str, max_chars: int, uploads: Sequence[str] = ()) -> str:
        """The text to send: ``prompt`` as is, or wrapped with the carried turns. Sets ``omitted`` and
        ``carried`` (earlier files to attach again, after the caller's own ``uploads``)."""
        if not self.is_handoff:
            return prompt
        label = self.from_target or "another assistant"
        if self.action == "delta":
            header = (
                f"Since your last reply, this conversation continued with another AI assistant ({label}). Here is "
                "what was said there, so you are up to date: treat it as part of our conversation and answer my "
                "next message directly, without commenting on the switch."
            )
            title, pin_first = "Messages since your last reply", False
        else:
            partial = " Its earliest messages are not available." if self.partial else ""
            header = (
                f"This conversation started with another AI assistant ({label}). The transcript so far is below so you "
                "can continue it: treat it as our conversation, keep its context, decisions and constraints, and "
                f"answer my next message directly, without commenting on the switch.{partial}"
            )
            title, pin_first = "Conversation so far", True
        frame = f"{header}\n\n=== {title} ===\n\n{{body}}\n\n=== End of {title.lower()} ===\n\nMy next message:\n{prompt}"
        budget = max(2000, max_chars - len(frame))  # the new prompt is never cut: history gets what is left
        body, self.omitted = render(self.turns, budget, pin_first)
        self.carried = carried_files(self.turns, exclude=uploads, limit=max(0, MAX_CARRIED_FILES - len(uploads))
                                     ) if self.carry_files else []
        if self.carried:
            names = ", ".join(Path(f).name for f in self.carried)
            body += f"\n\n[Files shared earlier in the conversation, attached again: {names}]"
        return frame.replace("{body}", body, 1)

    def notes(self) -> list[str]:
        """Warnings for the result, saying what happened to the conversation."""
        if self.action == "native" and self.requested and self.conversation_id != self.requested:
            return [f"Conversation {self.requested} moved on to {self.conversation_id} on {self.from_target}; "
                    "continued there."]
        if not self.is_handoff:
            return []
        n = len(self.turns)
        extra = (f"; {self.omitted} older messages left out to fit handoff_max_chars" if self.omitted else "")
        extra += f"; re-attached {len(self.carried)} earlier files" if self.carried else ""
        if self.action == "delta":
            return [f"Handed back from {self.from_target}: continued this target's earlier chat "
                    f"{self.conversation_id} and sent it the {n} messages it missed{extra}."]
        source = "the messages you sent" if self.seed else "the conversation's transcript"
        return [f"Handed off from {self.from_target}: new chat seeded with {source} ({n} messages{extra})."]

    def meta(self) -> dict[str, Any]:
        """``result.meta["handoff"]``, for callers that act on it."""
        return {"strategy": self.action, "from": self.from_target, "from_conversation": self.requested,
                "messages": len(self.turns), "omitted": self.omitted, "files": len(self.carried)}


def plans(conversation_id: str, provider: str, account: str | None,
          seed: list[dict[str, Any]] | None = None) -> list[Plan]:
    """The attempts for a follow-up to ``conversation_id`` on ``provider[:account]``, in order.

    ``seed`` is a transcript supplied by the caller (from_messages), used for a handoff only when chatmux has no
    thread for the conversation. Raises HandoffUnavailable when the conversation lives elsewhere and there is
    nothing to carry."""
    thread = thread_of(conversation_id)
    if thread and thread.get("head") and thread.get("turns"):
        turns, natives, head = thread["turns"], thread.get("natives") or {}, thread["head"]
        head_target = (natives.get(head) or {}).get("target")
        tid = thread["thread_id"]
        if _matches(head_target, provider, account):
            return [Plan("native", head, _split_target(head_target)[1], tid, from_target=head_target,
                         requested=conversation_id)]
        # an earlier chat of this thread on the target: the one that saw the most
        best: tuple[str, dict[str, Any]] | None = None
        for cid, n in natives.items():
            seen = int(n.get("seen") or 0)
            if cid != head and _matches(n.get("target"), provider, account) and 0 < seen < len(turns):
                if best is None or seen > int(best[1].get("seen") or 0):
                    best = (cid, n)
        full = Plan("full", None, account, tid, list(turns), head_target, conversation_id, bool(thread.get("partial")))
        if best is not None:
            delta = Plan("delta", best[0], _split_target(best[1]["target"])[1], tid,
                         list(turns[int(best[1]["seen"]):]), head_target, conversation_id)
            return [delta, full]
        return [full]
    try:
        owner = config.conversation_owner(conversation_id)
    except OSError:  # treat an unreadable owner map like an unknown conversation
        owner = None
    owner_target = f"{owner.get('provider')}:{owner.get('account')}" if owner else None
    tid = thread["thread_id"] if thread else None
    if owner is None or _matches(owner_target, provider, account):
        # same site and account (or a conversation chatmux never saw): continue it as is
        return [Plan("native", conversation_id, account, tid, from_target=owner_target, requested=conversation_id)]
    if seed:
        return [Plan("full", None, account, None, list(seed), owner_target, conversation_id, seed=True)]
    raise HandoffUnavailable(
        f"Conversation {conversation_id} lives on {owner_target}; continuing it on {provider}"
        f"{':' + account if account else ''} means handing its history over, but chatmux has no transcript of it "
        "(it started before chatmux kept transcripts, or with the history setting off). Continue it on "
        f"{owner_target}, or start a new chat that includes the context."
    )


def render(turns: Sequence[dict[str, Any]], budget: int, pin_first: bool) -> tuple[str, int]:
    """Turns as "[User]" / "[Assistant]" blocks within ``budget`` characters. Returns (text, messages left out).

    Newest turns are kept first; with ``pin_first`` the opening message is always kept (it usually states the
    task). A message too long for a fair share is shortened in the middle; the oldest message that only partly
    fits keeps its end. Left-out messages are marked in place."""
    blocks = [f"[{'User' if t.get('role') == 'user' else 'Assistant'}]\n{(t.get('text') or '').strip()}" for t in turns]
    if not blocks:
        return "", 0
    share = max(4000, budget // 3)
    blocks = [_shorten(b, share) for b in blocks]
    first: list[str] = []
    if pin_first:
        first, blocks = [_shorten(blocks[0], max(1000, budget // 4))], blocks[1:]
    used = sum(len(b) + 2 for b in first)
    tail: list[str] = []
    for i in range(len(blocks) - 1, -1, -1):
        b = blocks[i]
        room = budget - used
        if len(b) + 2 <= room:
            tail.insert(0, b)
            used += len(b) + 2
            continue
        omitted = i + 1  # blocks[0..i] are not (fully) kept
        if room >= 1500:  # keep the end of this message rather than nothing
            cut = b[len(b) - (room - 80):]
            cut = cut[cut.find(" ") + 1:] if " " in cut[:200] else cut
            role = b.split("\n", 1)[0]
            tail.insert(0, f"{role}\n[... beginning of this message left out ...] {cut}")
            omitted = i
        marker = [f"[... {omitted} earlier messages left out to fit ...]"] if omitted else []
        return "\n\n".join(first + marker + tail), omitted
    return "\n\n".join(first + tail), 0


def _shorten(block: str, limit: int) -> str:
    if len(block) <= limit:
        return block
    head, tail = int(limit * 0.65), int(limit * 0.3)
    return f"{block[:head]}\n[... {len(block) - head - tail} characters left out ...]\n{block[-tail:]}"


def carried_files(turns: Sequence[dict[str, Any]], exclude: Sequence[str] = (), limit: int = MAX_CARRIED_FILES
                  ) -> list[str]:
    """Files uploaded (or generated) in these turns that still exist, newest first."""
    skip = {str(Path(e)) for e in exclude}
    out: list[str] = []
    for t in reversed(turns):
        for f in list(t.get("uploads") or []) + list(t.get("media") or []):
            if f not in out and f not in skip and Path(f).is_file():
                out.append(f)
    return out[:limit]


def from_messages(messages: Sequence[dict[str, Any]] | None) -> list[dict[str, Any]] | None:
    """Turns from OpenAI-style ``messages`` (the HTTP API sends its client's history), for a handoff when chatmux
    has no thread. The trailing user message(s) are left out: that is the new prompt. System and developer
    messages become "(Instructions)" user turns; image parts are dropped."""
    msgs = [m for m in (messages or []) if isinstance(m, dict)]
    while msgs and msgs[-1].get("role", "user") == "user":
        msgs.pop()
    turns = []
    for m in msgs:
        content = m.get("content")
        if isinstance(content, list):
            content = "\n".join(p.get("text", "") for p in content if isinstance(p, dict) and p.get("type") == "text")
        if not isinstance(content, str) or not content.strip():
            continue
        role = m.get("role", "user")
        text = f"(Instructions) {content}" if role in ("system", "developer") else content
        turns.append({"role": "assistant" if role == "assistant" else "user", "text": _cap(text), "at": None})
    return turns or None


# ------------------------------------------------------------------ recording

def begin(conversation_id: str, target: str, prompt: str, uploads: Sequence[str], plan: Plan | None) -> None:
    """The site assigned ``conversation_id`` to a sent prompt: remember the prompt until its answer arrives."""
    with _locked() as index:
        tid = (plan.thread_id if plan else None) or index.get(conversation_id) or conversation_id
        thread = _load_thread(tid) or _new_thread(tid, partial=bool(plan and plan.continuing))
        pending = {"prompt": _cap(prompt), "uploads": [str(Path(u)) for u in uploads], "target": target,
                   "at": time.time()}
        if plan is not None and plan.is_handoff:
            pending["switch"] = {"strategy": plan.action, "from": plan.from_target, "to": target,
                                 "from_conversation": plan.requested, "messages": len(plan.turns),
                                 "omitted": plan.omitted, "files": len(plan.carried)}
            if plan.seed and not thread["turns"]:
                pending["seed"] = plan.turns
        thread.setdefault("pending", {})[conversation_id] = pending
        index[conversation_id] = tid
        config._write_json(_thread_path(tid), thread)


def finish(conversation_id: str, target: str, answer: str, media: Sequence[str] = ()) -> bool:
    """Add the pending prompt of ``conversation_id`` and its answer to the thread. False when nothing was
    pending (already recorded, or the prompt was never begun)."""
    with _locked() as index:
        tid = index.get(conversation_id)
        thread = _load_thread(tid)
        p = (thread or {}).get("pending", {}).pop(conversation_id, None)
        if thread is None or p is None:
            return False
        now = time.time()
        if p.get("seed") and not thread["turns"]:
            thread["turns"] = list(p["seed"])
        thread["turns"].append({"role": "user", "text": p["prompt"], "uploads": p.get("uploads") or [],
                                "at": p.get("at"), "target": p.get("target") or target})
        thread["turns"].append({"role": "assistant", "text": _cap(answer), "media": [str(m) for m in media],
                                "at": now, "target": target, "conversation_id": conversation_id})
        thread["natives"][conversation_id] = {"target": target, "seen": len(thread["turns"]), "at": now}
        thread["head"] = conversation_id
        if p.get("switch"):
            thread["switches"].append({**p["switch"], "to": target, "conversation_id": conversation_id,
                                       "at_turn": len(thread["turns"]) - 2, "at": now})
        thread["updated_at"] = now
        config._write_json(_thread_path(tid), thread)
    _maybe_prune()
    return True


# ------------------------------------------------------------------ reading

def _mtime(f: Path) -> float:
    """Sort key for thread files; a file that vanished or is locked sorts oldest instead of failing."""
    try:
        return f.stat().st_mtime
    except OSError:
        return 0.0


def last_conversation() -> str | None:
    """The conversation id that answered last, across every provider (for ``--conversation last``)."""
    files = sorted((history_dir() / "threads").glob("*.json"), key=_mtime, reverse=True)
    for f in files:
        try:
            doc = config._read_json(f, None)
        except OSError:
            continue
        if isinstance(doc, dict) and doc.get("head"):
            return doc["head"]
    return None


def list_threads(limit: int = 20) -> list[dict[str, Any]]:
    """Newest threads first: head conversation, where it lives, message count, switches, first prompt."""
    rows = []
    files = sorted((history_dir() / "threads").glob("*.json"), key=_mtime, reverse=True)
    for f in files:
        try:
            d = config._read_json(f, None)
        except OSError:
            continue
        if not isinstance(d, dict) or not d.get("head"):
            continue
        first = next((t.get("text", "") for t in d.get("turns") or [] if t.get("role") == "user"), "")
        rows.append({"conversation_id": d["head"], "thread_id": d.get("thread_id"),
                     "target": (d.get("natives", {}).get(d["head"]) or {}).get("target"),
                     "messages": len(d.get("turns") or []), "switches": len(d.get("switches") or []),
                     "updated_at": d.get("updated_at"), "first": " ".join(first.split())[:80]})
        if len(rows) >= limit:
            break
    return rows


def format_thread(thread: dict[str, Any], width: int = 0) -> str:
    """A readable transcript, with a line where the conversation moved to another provider."""
    switches = {s.get("at_turn"): s for s in thread.get("switches") or []}
    lines = [f"Thread {thread.get('thread_id')}: {len(thread.get('turns') or [])} messages, "
             f"now on {(thread.get('natives', {}).get(thread.get('head')) or {}).get('target')} "
             f"(conversation {thread.get('head')})"]
    if thread.get("partial"):
        lines.append("(earlier messages of this conversation predate chatmux's transcript)")
    for i, t in enumerate(thread.get("turns") or []):
        s = switches.get(i)
        if s:
            how = "handed back to" if s.get("strategy") == "delta" else "handed off to"
            lines.append(f"\n----- {how} {s.get('to')} (from {s.get('from')}, {s.get('messages')} messages carried) -----")
        who = "user" if t.get("role") == "user" else f"assistant ({t.get('target')})"
        text = t.get("text") or ""
        if width and len(text) > width:
            text = text[:width] + f" [... {len(text) - width} more characters]"
        files = t.get("uploads") or t.get("media") or []
        lines.append(f"\n[{who}]" + (f" files: {', '.join(Path(f).name for f in files)}" if files else ""))
        lines.append(text)
    return "\n".join(lines)


# ------------------------------------------------------------------ pruning

_last_prune = 0.0


def _maybe_prune() -> None:
    """At most once an hour per process: drop threads past KEEP_THREADS or KEEP_DAYS, stale pending prompts."""
    global _last_prune
    now = time.time()
    if now - _last_prune < 3600:
        return
    _last_prune = now
    try:
        files = sorted((history_dir() / "threads").glob("*.json"), key=_mtime, reverse=True)
        drop = {f.stem for i, f in enumerate(files) if i >= KEEP_THREADS or now - _mtime(f) > KEEP_DAYS * 86400}
        with _locked() as index:
            for f in files:
                if f.stem in drop:
                    try:
                        f.unlink(missing_ok=True)
                    except OSError:  # held open / already gone: next prune will retry
                        pass
                    continue
                try:
                    d = config._read_json(f, None)
                except OSError:
                    continue
                if not isinstance(d, dict):
                    continue
                stale = [c for c, p in (d.get("pending") or {}).items() if now - float(p.get("at") or 0) > PENDING_DAYS * 86400]
                if stale:
                    for c in stale:
                        d["pending"].pop(c, None)
                    try:
                        config._write_json(f, d)
                    except OSError:
                        pass
            for cid in [c for c, t in index.items() if _safe(t) in drop]:
                index.pop(cid, None)
    except Exception:  # noqa: BLE001 - pruning is housekeeping, never worth failing an ask
        pass
