"""Attachments: turn paths/globs into inline prompt text and/or files to upload.

attach_mode:
  "auto"    text files go inline when they fit (works on every site, even logged out);
            otherwise they are bundled into one Markdown file and uploaded. Binary files
            (images, PDFs, ...) are always uploaded.
  "inline"  text files always inline (binary files are still uploaded)
  "upload"  every file is uploaded as is

Called by client.stream (via prepare) before any browser work, so a bad path fails fast with
AttachmentError. "Fits" means the files' total characters <= the ``inline_files_max_chars`` setting;
the decision is all-or-nothing (every text file inline, or all of them in one bundle). Relative
paths resolve against this process's cwd: the MCP server's cwd is not the agent's, so its tools
require absolute paths, and job workers chdir to the caller's cwd first (jobs.py).

Privacy: the files go to a third-party chat site. Folders and globs therefore never pick up hidden
(dot) files and folders or secret-looking files (SECRET_FILES: keys, keystores, credentials); prepare
says in a note what it skipped. A file named by its own path is always attached: that is the
user's explicit choice.
"""

from __future__ import annotations

import codecs
import fnmatch
import glob
import os
import re
import time
from pathlib import Path
from typing import Sequence

from . import config
from .errors import AttachmentError

SKIP_DIRS = {".git", ".hg", ".svn", "node_modules", "__pycache__", ".venv", "venv", ".mypy_cache", ".pytest_cache",
             "dist", "build", ".next", ".idea", ".vscode"}
# file names (matched lowercase) that folders and globs never attach: private keys, keystores, credentials.
# Dot-files (.env, .npmrc, .pypirc, .netrc, ...) are skipped by their leading dot already.
SECRET_FILES = ("*.pem", "*.key", "*.p8", "*.p12", "*.pfx", "*.jks", "*.keystore", "*.ppk", "*.ovpn", "*.kdbx",
                "*.gpg", "*.pgp", "*.asc", "id_rsa*", "id_ed25519*", "id_ecdsa*", "id_dsa*", "secrets.*",
                "*.env", "service-account*.json", "auth.json", "token*.json", "credentials*.json", ".netrc",
                "_netrc")
# basename heuristic (lowercase): catches credential-looking names the patterns above don't list (e.g.
# "db-password.txt", "my_api_key.md", "token-cache.json"). Only folders and globs skip these, never an
# explicitly named file (prepare adds a warning note for that).
_SECRET_NAME = re.compile(r"secret|credential|token|password|passwd|api[-_]?key|service[-_]?account", re.I)
MAX_FILES = 300
MAX_TEXT_FILE = 2_000_000  # bytes; bigger text files are uploaded, not read
MAX_UPLOADS = 10  # per prompt, counting the bundle of text files as one
TMP_MAX_AGE = 2 * 86400  # seconds; cleanup_tmp deletes older files in ~/.chatmux/tmp
# byte-order marks, longest first: the UTF-32 LE mark starts with the UTF-16 LE one
_BOMS = ((codecs.BOM_UTF32_LE, "utf-32"), (codecs.BOM_UTF32_BE, "utf-32"), (codecs.BOM_UTF8, "utf-8-sig"),
         (codecs.BOM_UTF16_LE, "utf-16"), (codecs.BOM_UTF16_BE, "utf-16"))


def _hidden(name: str) -> bool:
    return name.startswith(".") and name not in (".", "..")


def _private(name: str) -> bool:
    """A hidden (dot) name or a secret-looking file name: never picked up by a folder or a glob."""
    low = name.lower()
    return _hidden(low) or bool(_SECRET_NAME.search(low)) or any(fnmatch.fnmatchcase(low, pat) for pat in SECRET_FILES)


def _magic(s: str) -> bool:
    return any(c in s for c in "*?[")


def expand(paths: Sequence[str], skipped: list[Path] | None = None) -> list[Path]:
    """Expand globs and directories (recursively, skipping VCS/build/dependency folders).

    Returns resolved, de-duplicated file paths in a stable (sorted walk) order. Inside a walked
    directory, and in the part of a path that a glob's wildcards matched, hidden (dot) files and
    folders and secret-looking files (SECRET_FILES) are skipped; when ``skipped`` is given, the
    skipped files (and glob-matched dot-folders) are appended to it. A path given literally is
    attached even if it is hidden or looks secret, and so is a folder named literally (its contents
    are still filtered).
    """
    out: list[Path] = []
    seen: set[Path] = set()

    def add(p: Path) -> None:
        rp = p.resolve()
        if rp not in seen and rp.is_file():
            seen.add(rp)
            out.append(rp)

    def skip(p: Path) -> None:
        if skipped is not None:
            skipped.append(p.resolve())

    def walk(top: Path) -> None:
        for root, dirs, names in os.walk(top):
            # dot-folders are dropped silently, as before: they are mostly VCS/tool state (.git, .cache, ...)
            dirs[:] = sorted(d for d in dirs if d not in SKIP_DIRS and not d.startswith("."))
            for n in sorted(names):
                (skip if _private(n) else add)(Path(root) / n)

    for raw in paths:
        raw = os.path.expanduser(str(raw))
        if not _magic(raw):
            p = Path(raw)
            if p.is_dir():
                walk(p)
            elif p.exists():
                add(p)  # named explicitly: attached even if hidden or secret-looking
            else:
                raise AttachmentError(f"File not found: {raw}")
        else:
            matches = glob.glob(raw, recursive=True)
            if not matches:
                raise AttachmentError(f"No file matches {raw!r}.")
            # the pattern's literal leading folders were typed by the user; only what the wildcards
            # matched below them is filtered (so "~/.config/app/*.json" still works)
            base_parts: list[str] = []
            for part in Path(raw).parts:
                if _magic(part):
                    break
                base_parts.append(part)
            base = Path(*base_parts) if base_parts else Path()
            kept = 0
            for m in matches:
                p = Path(m)
                try:
                    rel = p.relative_to(base).parts
                except ValueError:
                    rel = p.parts[-1:]
                if any(_hidden(part) for part in rel) or (not p.is_dir() and _private(p.name)):
                    skip(p)
                    continue
                kept += 1
                if p.is_dir():
                    walk(p)
                else:
                    add(p)
            if not kept:
                raise AttachmentError(
                    f"Only hidden or secret-looking files match {raw!r}; they are never attached by a glob. "
                    "Name a file by its path to attach it."
                )
        # checked per argument, so one huge folder is walked in full before this trips
        if len(out) > MAX_FILES:
            raise AttachmentError(f"Too many files ({len(out)} > {MAX_FILES}); narrow the globs.")
    return out


def read_text(path: Path) -> str | None:
    """The file's text, or None if it looks binary (None means "upload it as is").

    Text means UTF-8, or UTF-8/16/32 with a byte-order mark (e.g. PowerShell's ``>`` output on
    Windows is UTF-16 with a BOM); anything else (e.g. cp1252) counts as binary. Files over
    MAX_TEXT_FILE also return None, so even attach_mode "inline" uploads them.
    """
    try:
        if path.stat().st_size > MAX_TEXT_FILE:
            return None
        data = path.read_bytes()
    except OSError as exc:
        raise AttachmentError(f"Cannot read {path}: {exc}") from exc
    # a BOM first: UTF-16/32 text is full of zero bytes, which the NUL check below would call binary
    for bom, enc in _BOMS:
        if data.startswith(bom):
            try:
                text = data.decode(enc)
            except UnicodeDecodeError:
                return None
            # binary data that merely starts with these bytes usually decodes to NUL characters
            return None if "\x00" in text[:4096] else text
    # NUL bytes in the head = binary
    if b"\x00" in data[:8192]:
        return None
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        return None


def display_name(path: Path) -> str:
    """The name the model sees in the "### <name>" header: cwd-relative if possible, with forward slashes."""
    try:
        return str(path.relative_to(Path.cwd())).replace("\\", "/")
    except ValueError:
        return str(path).replace("\\", "/")


def _fence(text: str) -> str:
    """A backtick fence longer than any backtick run in ``text``, so a file that itself contains
    Markdown code blocks cannot close its own fence early."""
    fence = "```"
    while fence in text:
        fence += "`"
    return fence


def render_files(items: list[tuple[str, str]]) -> str:
    """(name, text) pairs as Markdown sections; used both inline and for the uploaded bundle."""
    parts = []
    for name, text in items:
        fence = _fence(text)
        lang = Path(name).suffix.lstrip(".")
        parts.append(f"### {name}\n{fence}{lang}\n{text.rstrip()}\n{fence}")
    return "\n\n".join(parts)


def cleanup_tmp(max_age_seconds: float = TMP_MAX_AGE) -> int:
    """Delete files in ~/.chatmux/tmp (config.tmp_dir) older than ``max_age_seconds``; returns how many.

    Best effort, never raises. The folder holds prepare's uploaded bundles and the HTTP server's
    uploaded images (server.extract_images), each needed only while its ask runs. Subfolders are
    left alone.
    """
    n = 0
    try:
        cutoff = time.time() - max_age_seconds
        for f in config.tmp_dir().iterdir():
            try:
                if f.is_file() and f.stat().st_mtime < cutoff:
                    f.unlink()
                    n += 1
            except OSError:  # held open (Windows) or already gone: try again next time
                pass
    except Exception:  # noqa: BLE001
        pass
    return n


def _explicit_private(paths: Sequence[str], attached: Sequence[Path]) -> list[Path]:
    """The attached files that were named literally (no glob) and look private: the user's explicit choice,
    worth a warning because they go to a third-party chat site."""
    present = set(attached)
    out: list[Path] = []
    for raw in paths:
        raw = os.path.expanduser(str(raw))
        if _magic(raw):
            continue
        p = Path(raw)
        try:
            rp = p.resolve()
            if _private(p.name) and rp in present and rp not in out:
                out.append(rp)
        except OSError:
            continue
    return out


def prepare(
    prompt: str, files: Sequence[str] | None, attach_mode: str = "auto", max_inline_chars: int = 60000
) -> tuple[str, list[str], list[str]]:
    """Returns (prompt to send, files to upload, notes for the result's warnings).

    Inline files are prepended to the prompt (the question comes last). "inline" has no size cap,
    so a big set can exceed what a site accepts in one message. Hidden and secret-looking files
    that a folder or glob would have included are skipped, with a note naming them; a private-looking
    file named by its own path is attached as asked, with a note saying so. Also clears old temp
    files (cleanup_tmp) whenever files are attached.
    """
    if not files:
        return prompt, [], []
    if attach_mode not in ("auto", "inline", "upload"):
        raise ValueError("attach_mode must be auto, inline or upload")
    cleanup_tmp()
    skipped: list[Path] = []
    paths = expand(files, skipped)
    explicit = _explicit_private(files, paths)
    texts: list[tuple[str, str]] = []
    uploads: list[str] = []
    for p in paths:
        text = None if attach_mode == "upload" else read_text(p)
        if text is None:
            uploads.append(str(p))
        else:
            texts.append((display_name(p), text))
    notes: list[str] = []
    if skipped:
        names = [display_name(p) + ("/" if p.is_dir() else "") for p in dict.fromkeys(skipped)]
        shown = ", ".join(names[:10]) + (f" and {len(names) - 10} more" if len(names) > 10 else "")
        notes.append(f"Skipped {len(names)} hidden or secret-looking file(s) found by a folder or glob: {shown}. "
                     "Name a file by its path to attach it.")
    if explicit:
        names = ", ".join(display_name(p) for p in explicit)
        notes.append(f"Attached credential-looking file(s) named explicitly: {names}. They are included as "
                     "requested; make sure you mean to send them to the site.")
    total = sum(len(t) for _, t in texts)
    inline = bool(texts) and (attach_mode == "inline" or total <= max_inline_chars)
    bundled = bool(texts) and not inline
    # checked before the bundle is written, so this error leaves no orphan file behind
    n_uploads = len(uploads) + int(bundled)
    if n_uploads > MAX_UPLOADS:
        raise AttachmentError(f"Too many files to upload ({n_uploads} > {MAX_UPLOADS}).")
    if inline:
        prompt = f"Attached files:\n\n{render_files(texts)}\n\n---\n\n{prompt}"
    elif bundled:
        # one Markdown file under ~/.chatmux/tmp, uploaded first; cleanup_tmp deletes it after TMP_MAX_AGE
        bundle = config.tmp_dir() / f"files-{int(time.time() * 1000)}-{os.getpid()}.md"
        bundle.write_text(render_files(texts), encoding="utf-8")
        uploads.insert(0, str(bundle))
        notes.append(f"{len(texts)} text files ({total:,} chars) were bundled into one uploaded file.")
    return prompt, uploads, notes
