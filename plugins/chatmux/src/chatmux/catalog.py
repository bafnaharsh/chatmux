"""Dynamic site options: what each site's menus offer right now, and how a request is matched to it.

Why: chat sites rename, add and retire models, modes and tools without notice. Hard-coded labels break on
the day of an announcement. This module keeps the adapters' labels as *hints* and resolves every request
against the live menu:

* **Matching** (``best_match``): normalised text ("GPT-4o" = "gpt 4o" = "gpt-4o"), exact label before
  prefix, before all-words, before close spelling. "pro" picks "Gemini 3 Pro" over "Professional"; "4o" picks
  "GPT-4o", not "GPT-4o mini".
* **Thinking levels** (``thinking_tier``): menu entries are ranked by words (instant/fast -> off,
  auto -> medium, thinking/deeper -> high, pro/heavy -> max), so a renamed or new entry still maps; the
  nearest tier is used when the exact one is missing (with a warning).
* **Modes** (``MODE_WORDS``): synonyms per mode (research = "deep research", "deepsearch", "researcher" ...),
  after the user's overrides and the adapter's own ``mode_items``.
* **Tools** (``AskOptions.tools``, ``--tool``): any menu entry or composer toggle by its live label, so a
  feature announced today is usable today.

Stores (``~/.chatmux``):

* ``options.json``: the user's overrides, per provider, edited with ``chatmux options <p> --set key=labels``:
  ``model:<alias>`` (an alias for menu labels), ``mode:<mode>`` and ``thinking:<level>`` (labels to try first),
  ``tool:<name>`` (a short name for ``--tool``), ``opener:models`` / ``opener:tools`` (CSS selectors of the
  menu buttons, tried before the adapter's). Values are labels separated by "|".
* ``catalog/<provider>.json``: what was seen, per account (``accounts.<account>.groups.<group>.items``), the
  changes between full scans (``changes``: added / removed labels), and menu buttons that were found by page
  scanning when the adapter's selectors no longer matched (``openers``, tried first next time).

Written by client.list_options (a full scan, ``chatmux options``) and after every ask that opened a menu (that
menu only: additions are noted, removals need a full scan, since an ask sees only part of a menu).
"""

from __future__ import annotations

import difflib
import re
import time
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Sequence

from . import config

THINKING_LEVELS = ("off", "low", "medium", "high", "max")
LEVEL_TIER = {"off": 0, "low": 1, "medium": 2, "high": 3, "max": 4}

# Words that place a menu entry on the thinking ladder (matched as whole words or phrases of the normalised
# label only: descriptions mislead). The highest tier found wins; a "reducer" word lowers it by one.
TIER_WORDS: tuple[tuple[int, tuple[str, ...]], ...] = (
    (0, ("instant", "fast", "flash", "lite", "quick", "everyday", "no thinking", "non thinking", "speedy", "turbo")),
    (2, ("auto", "balanced", "standard", "adaptive", "smart")),
    (3, ("thinking", "think", "reasoning", "reason", "deeper", "extended", "deepthink", "reasoner")),
    (4, ("pro", "heavy", "max", "ultra", "deep think", "complex", "expert", "advanced", "maximum")),
)
TIER_REDUCERS = ("mini", "light", "lite", "low", "small", "nano")

# Synonyms of each mode's menu entry, most specific first (after overrides and the adapter's mode_items).
MODE_WORDS: dict[str, tuple[str, ...]] = {
    "search": ("web search", "search the web", "search", "browse", "internet"),
    "research": ("deep research", "deepsearch", "deep search", "researcher", "research"),
    "image": ("create image", "create an image", "image generation", "generate image", "create images", "image",
              "imagine", "draw", "picture"),
    "video": ("create video", "video generation", "generate video", "video", "veo", "sora"),
    "canvas": ("canvas", "artifacts", "artifact"),
}

# Menu entries that open a nested menu with more choices ("More models", "Legacy models", ...).
SUBMENU_RE = re.compile(r"^(more|other|legacy|additional|all|see more|show more|view all)\b.*|.*\b(models|more)$", re.I)

MIN_SCORE = 0.55  # below this a candidate is not a match


# ------------------------------------------------------------------ text

def norm(text: str) -> str:
    """Comparable form: NFKC, lowercase, punctuation and separators to spaces, letters and digits split
    ("GPT-4o" / "gpt 4o" / "gpt4o" -> "gpt 4 o"); dots inside numbers kept ("2.5")."""
    t = unicodedata.normalize("NFKC", text or "").lower()
    t = re.sub(r"(?<=\d)\.(?=\d)", "\x00", t)  # keep version dots
    t = re.sub(r"[^\w\x00]+|_", " ", t)
    t = t.replace("\x00", ".")
    t = re.sub(r"(?<=[a-z])(?=\d)|(?<=\d)(?=[a-z])", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def label_of(text: str) -> str:
    """The entry's name: its first non-empty line (menus put a description under the name)."""
    for line in (text or "").splitlines():
        if line.strip():
            return re.sub(r"\s+", " ", line).strip()
    return ""


def _has_phrase(haystack: str, phrase: str) -> bool:
    return bool(re.search(rf"(?:^| ){re.escape(phrase)}(?: |$)", haystack))


@dataclass
class Entry:
    """One menu entry / toggle as the page shows it. ``ref`` is whatever the caller needs to click it."""

    label: str
    text: str = ""  # label + description
    available: bool = True
    checked: bool = False
    submenu: bool = False  # opens more entries
    via: str = ""  # the submenu it was found in
    ref: Any = None

    def as_dict(self) -> dict[str, Any]:
        d = {"label": self.label, "available": self.available, "checked": self.checked}
        if self.text and self.text != self.label:
            d["description"] = self.text[len(self.label):].strip() if self.text.startswith(self.label) else self.text
        if self.via:
            d["via"] = self.via
        return d


@dataclass
class Match:
    entry: Entry
    score: float
    how: str  # "exact" | "prefix" | "words" | "contains" | "description" | "close" | "tier"
    want: str = ""
    others: list[str] = field(default_factory=list)  # equally good candidates (ambiguous)

    @property
    def is_close(self) -> bool:
        """Not an exact/prefix/all-words hit: worth telling the caller what was picked."""
        return self.how in ("contains", "description", "close", "tier")


_NUMBER = re.compile(r"\d+(?:\.\d+)*")


def _numbers_fit(want: str, label: str) -> bool:
    """Every version number in the request is in the label, or the label has a point release of it
    ("5" fits "5.5"; "4.5" does not fit "5"): fuzzy matches must not jump to another model generation."""
    have = _NUMBER.findall(label)
    return all(any(h == n or h.startswith(n + ".") for h in have) for n in _NUMBER.findall(want))


def score(want: str, entry: Entry, substring: bool = True) -> tuple[float, str]:
    """How well ``want`` names ``entry``: (0..1, how). ``substring=False`` for modes and tools, where
    "search" must not match "Deep research". The loose kinds (contains, description, close) also need the
    version numbers to fit (``_numbers_fit``)."""
    w, lab = norm(want), norm(entry.label)
    if not w or not lab:
        return 0.0, ""
    if w == lab:
        return 1.0, "exact"
    wt, lt = w.split(), lab.split()
    if lt[: len(wt)] == wt:
        return 0.9 - 0.02 * min(len(lt) - len(wt), 5), "prefix"
    if all(t in lt for t in wt):
        return 0.85 - 0.02 * min(len(lt) - len(wt), 5), "words"
    if _has_phrase(lab, w):
        return 0.8, "words"
    fits = _numbers_fit(w, lab)
    if fits and substring and w.replace(" ", "") in lab.replace(" ", ""):
        return 0.7, "contains"
    full = norm(entry.text)
    if full != lab and _numbers_fit(w, full) and (all(t in full.split() for t in wt) or _has_phrase(full, w)):
        return 0.6, "description"
    ratio = difflib.SequenceMatcher(None, w.replace(" ", ""), lab.replace(" ", "")).ratio()
    if fits and ratio >= 0.8:
        return round(0.7 * ratio, 3), "close"
    return 0.0, ""


def best_match(wants: Sequence[str] | str, entries: Sequence[Entry], substring: bool = True,
               only_available: bool = False) -> Match | None:
    """The entry that best matches the first ``want`` that matches anything (wants are in priority order).
    Ties go to the shorter label, then menu order; equally good alternatives are listed in ``others``."""
    if isinstance(wants, str):
        wants = [wants]
    pool = [e for e in entries if e.available] if only_available else list(entries)
    for want in wants:
        scored = []
        for i, e in enumerate(pool):
            s, how = score(want, e, substring)
            if s >= MIN_SCORE:
                scored.append((s, -len(e.label), -i, e, how))
        if scored:
            scored.sort(key=lambda x: (x[0], x[1], x[2]), reverse=True)
            top = scored[0]
            others = [x[3].label for x in scored[1:] if x[0] == top[0] and x[3].label != top[3].label]
            return Match(top[3], top[0], top[4], want, others)
    return None


def thinking_tier(entry: Entry) -> int | None:
    """Where an entry sits on the thinking ladder (0 = fastest .. 4 = most effort), None if its label says
    nothing about effort (e.g. a plain model name). Only the label counts: descriptions mislead ("Thinking:
    solves complex problems" is not the max tier, "Opus: for complex work" is not a thinking level)."""
    text = norm(entry.label)
    tier = None
    for t, words in TIER_WORDS:
        if any(_has_phrase(text, w) for w in words):
            tier = t if tier is None else max(tier, t)
    if tier is not None and tier > 0 and any(_has_phrase(text, w) for w in TIER_REDUCERS):
        tier -= 1
    return tier


def pick_thinking(level: str, entries: Sequence[Entry], hints: Sequence[str] = ()) -> Match | None:
    """The entry for a thinking level: the hints first (overrides, the adapter's thinking_items), then the
    entry whose tier equals the level's, then the nearest tier (``how == "tier"``, flagged as close)."""
    if hints:
        m = best_match(hints, entries, only_available=True)
        if m:
            return m
    target = LEVEL_TIER.get(level.lower())
    if target is None:
        return None
    ranked = [(thinking_tier(e), i, e) for i, e in enumerate(entries) if e.available and not e.submenu]
    ranked = [(t, i, e) for t, i, e in ranked if t is not None]
    if not ranked:
        return None
    if all(t != target for t, _, _ in ranked) and len({t for t, _, _ in ranked}) < 2:
        return None  # not a ladder of effort levels (one model with "flash" in its name): don't guess
    # exact tier first; otherwise nearest, ties toward the requested direction (more effort for high/max)
    up = target >= 2
    t, _, e = min(ranked, key=lambda x: (abs(x[0] - target), (x[0] < target) if up else (x[0] > target), x[1]))
    return Match(e, 0.9 if t == target else 0.5, "words" if t == target else "tier", level)


# ------------------------------------------------------------------ user overrides (options.json)

def _overrides_path() -> Path:
    return config.home() / "options.json"


def overrides(provider: str) -> dict[str, list[str]]:
    """The user's overrides for a provider: {"mode:research": ["Deep Research"], ...}."""
    data = config._read_json(_overrides_path(), {})
    raw = data.get(provider) if isinstance(data, dict) else None
    if not isinstance(raw, dict):
        return {}
    out: dict[str, list[str]] = {}
    for k, v in raw.items():
        vals = v if isinstance(v, list) else [v]
        out[str(k).lower()] = [str(x) for x in vals if str(x).strip()]
    return out


OVERRIDE_KINDS = ("model", "mode", "thinking", "tool", "opener")


def set_override(provider: str, key: str, labels: Sequence[str] | None) -> dict[str, list[str]]:
    """Set (or with ``labels`` None/empty, remove) one override. ``key`` is "<kind>:<name>", kind one of
    OVERRIDE_KINDS. Returns the provider's overrides."""
    kind, _, name = key.partition(":")
    kind, name = kind.strip().lower(), name.strip().lower()
    if kind not in OVERRIDE_KINDS or not name:
        raise ValueError(f"Override keys look like 'mode:research', 'thinking:max', 'model:fast', 'tool:study' or "
                         f"'opener:models' (kinds: {', '.join(OVERRIDE_KINDS)}); got {key!r}.")
    if kind == "thinking" and name not in THINKING_LEVELS:
        raise ValueError(f"thinking overrides are per level: {', '.join(THINKING_LEVELS)}.")
    if kind == "opener" and name not in ("models", "tools"):
        raise ValueError("opener overrides are 'opener:models' or 'opener:tools' (CSS selectors).")
    with config._json_locked("options.json") as data:
        prov = data.setdefault(provider, {})
        if labels:
            cleaned = [s.strip() for s in labels if s.strip()]
            if kind == "opener":
                cleaned = [s for s in cleaned if not _stale_opener(s)]
            if cleaned:
                prov[f"{kind}:{name}"] = cleaned
            else:
                prov.pop(f"{kind}:{name}", None)
        else:
            prov.pop(f"{kind}:{name}", None)
        if not prov:
            data.pop(provider, None)
        result = dict(data.get(provider) or {})
    return result


# ------------------------------------------------------------------ the seen catalog

def _catalog_name(provider: str) -> str:
    (config.home() / "catalog").mkdir(parents=True, exist_ok=True)
    return f"catalog/{provider}.json"


def load(provider: str) -> dict[str, Any]:
    data = config._read_json(config.home() / "catalog" / f"{provider}.json", {})
    return data if isinstance(data, dict) else {}


def account_view(provider: str, account: str) -> dict[str, Any]:
    return (load(provider).get("accounts") or {}).get(account) or {}


def learned_openers(provider: str, group: str) -> list[str]:
    return [s for s in ((load(provider).get("openers") or {}).get(group) or []) if not _stale_opener(s)]


_DYNAMIC_RADIX_ID = re.compile(r"#radix-[^,\s>+~]+")


def _stale_opener(selector: str) -> bool:
    """Radix-generated element ids change between page loads and must not persist as selectors."""
    return bool(_DYNAMIC_RADIX_ID.search(selector))


def learn_opener(provider: str, group: str, selector: str) -> None:
    """Remember a menu button found by scanning the page (the adapter's selectors no longer matched)."""
    if _stale_opener(selector):
        return
    with config._json_locked(_catalog_name(provider)) as data:
        openers = data.setdefault("openers", {})
        openers[group] = [s for s in openers.get(group, []) if not _stale_opener(s)]
        lst = openers[group]
        if selector in lst:
            lst.remove(selector)
        lst.insert(0, selector)
        del lst[3:]


def observe(provider: str, account: str, seen: dict[str, Any], complete: bool = False) -> dict[str, list[str]]:
    """Merge what a page showed into the catalog. ``seen`` = {"groups": {group: [Entry.as_dict()]},
    "current_model": label}. ``complete``: a full scan, so labels missing from a group were removed.
    Returns {"added": [...], "removed": [...]} labels ("group: label")."""
    now = time.time()
    added: list[str] = []
    removed: list[str] = []
    with config._json_locked(_catalog_name(provider)) as data:
        view = data.setdefault("accounts", {}).setdefault(account, {"groups": {}})
        groups = view.setdefault("groups", {})
        for group, items in (seen.get("groups") or {}).items():
            old = groups.get(group) or {}
            old_items = {i["label"]: i for i in old.get("items") or []}
            new_labels = [i["label"] for i in items]
            if old_items:  # the first sighting is not a change
                added += [f"{group}: {lbl}" for lbl in new_labels if lbl not in old_items]
                if complete:
                    removed += [f"{group}: {lbl}" for lbl in old_items if lbl not in set(new_labels)]
            if complete:
                merged = list(items)
            else:  # partial view: keep what this view did not show
                merged = list(items) + [i for lbl, i in old_items.items() if lbl not in set(new_labels)]
            groups[group] = {"items": merged, "seen_at": now, **({"scanned_at": now} if complete else
                                                                   {"scanned_at": old.get("scanned_at")})}
        if seen.get("current_model"):
            view["current_model"] = seen["current_model"]
        view["seen_at"] = now
        if added or removed:
            log = data.setdefault("changes", [])
            log.append({"at": now, "account": account, "added": added, "removed": removed})
            del log[:-30]
    return {"added": added, "removed": removed}


def known_labels(provider: str, account: str | None, group: str) -> list[str]:
    """Labels last seen in a group (any account when ``account`` is None), for "not found" messages."""
    accts = load(provider).get("accounts") or {}
    views = [accts.get(account) or {}] if account else list(accts.values())
    out: list[str] = []
    for v in views:
        for i in ((v.get("groups") or {}).get(group) or {}).get("items") or []:
            if i["label"] not in out:
                out.append(i["label"])
    return out


def removed_since(provider: str, label: str) -> float | None:
    """When a label (any group) was seen removed by a full scan, if it was."""
    n = norm(label)
    for ch in reversed(load(provider).get("changes") or []):
        for r in ch.get("removed") or []:
            if norm(r.split(": ", 1)[-1]) == n:
                return ch.get("at")
    return None


# ------------------------------------------------------------------ mapping preview (no browser)

def entries_from(items: Iterable[dict[str, Any]]) -> list[Entry]:
    out = []
    for i in items:
        desc = i.get("description") or ""
        out.append(Entry(label=i["label"], text=(i["label"] + (" " + desc if desc else "")),
                         available=i.get("available", True), checked=i.get("checked", False), via=i.get("via", "")))
    return out


def preview(prov: Any, groups: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    """Which entry each mode and thinking level would pick, given what the menus show. ``prov`` is a
    Provider (for its hints and overrides)."""
    models = entries_from(groups.get("models") or [])
    tools = entries_from((groups.get("tools") or []) + (groups.get("toggles") or []))
    thinking: dict[str, str | None] = {}
    for level in THINKING_LEVELS:
        m = pick_thinking(level, models, prov.wants("thinking", level)) if models else None
        thinking[level] = (m.entry.label + (" (closest)" if m.how == "tier" else "")) if m else None
    modes: dict[str, str | None] = {}
    for mode in sorted(set(prov.modes) | set(MODE_WORDS)):
        if mode == "chat":
            continue
        m = best_match(prov.wants("mode", mode), tools, substring=False) if tools else None
        modes[mode] = m.entry.label if m else None
    return {"thinking_map": thinking, "mode_map": modes}


def format_options(found: dict[str, Any]) -> str:
    """Human-readable `chatmux options` output."""
    lines = [f"{found.get('target')}" + (f"   (cached, scanned {time.strftime('%Y-%m-%d %H:%M', time.localtime(found['scanned_at']))})"
                                         if found.get("cached") and found.get("scanned_at") else "")]
    details = found.get("details") or {}
    if found.get("cached") and not details:
        return lines[0] + "\n(nothing scanned yet: `chatmux options <target>` opens the site and scans its menus)"
    for group in ("models", "tools", "toggles"):
        items = details.get(group) or []
        if not items:
            continue
        lines.append(f"\n{group}:")
        for i in items:
            mark = "*" if i.get("checked") or (group == "models" and i.get("label") == found.get("current_model")) else " "
            extra = "" if i.get("available", True) else "  (unavailable: needs a login or plan)"
            via = f"  [in {i['via']}]" if i.get("via") else ""
            desc = f"  - {i['description'][:70]}" if i.get("description") else ""
            lines.append(f"  {mark} {i['label']}{via}{extra}{desc}")
    tm = found.get("thinking_map") or {}
    if any(tm.values()):
        lines.append("\nthinking levels -> entry:")
        lines += [f"  {lvl:7} {tm.get(lvl) or '-'}" for lvl in THINKING_LEVELS]
    mm = found.get("mode_map") or {}
    if mm and details:
        lines.append("\nmodes -> entry:")
        lines += [f"  {m:9} {v or '- (not offered here now)'}" for m, v in mm.items()]
    ch = found.get("changes") or {}
    if ch.get("added") or ch.get("removed"):
        lines.append("\nchanged since the last scan:")
        lines += [f"  + {a}" for a in ch.get("added") or []] + [f"  - {r}" for r in ch.get("removed") or []]
    ov = found.get("overrides") or {}
    if ov:
        lines.append("\nyour overrides (~/.chatmux/options.json):")
        lines += [f"  {k} = {' | '.join(v)}" for k, v in ov.items()]
    if not details:
        lines.append("\n(no menus found: the site may need a login, or its menu buttons changed; "
                     "`chatmux open <target>` shows the page)")
    return "\n".join(lines)
