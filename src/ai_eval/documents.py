"""Load source documents and split them into chunks for test-set generation.

``load_documents`` reads Markdown and plain-text files (a single file or a directory walked
recursively, hidden files and directories skipped, in sorted order) into :class:`Document`
objects. ``chunk_document`` splits one into :class:`Chunk` objects of at most ``max_chars``
characters, packing whole paragraphs together and never letting a chunk span two Markdown
sections, so each chunk reads as a coherent passage a question can be written against.

Ids are stable: a document's id is its path relative to the loaded root (POSIX separators,
extension kept, e.g. ``guides/setup.md``), and a chunk's id is ``<doc_id>#<index>``. Loading the
same tree twice yields the same ids on any OS. Each chunk also records ``sha`` (a short content
hash) and its ``start``/``end`` character offsets in the document, so a generated case can be
traced back to — and re-checked against — the exact source text.
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Iterable

from pydantic import BaseModel, Field, model_validator

DEFAULT_EXTENSIONS: tuple[str, ...] = (".md", ".markdown", ".txt")
DEFAULT_MAX_CHARS = 1200
DEFAULT_MIN_CHARS = 200

_MARKDOWN_EXTS = {".md", ".markdown"}
_FRONT_MATTER = re.compile(r"\A---[ \t]*\n.*?\n---[ \t]*(?:\n|\Z)", re.DOTALL)
_HEADING = re.compile(r"^(#{1,6})[ \t]+(.+?)[ \t#]*$")
_PARAGRAPH = re.compile(r"\S(?:.*?)(?=\n[ \t]*\n|\Z)", re.DOTALL)
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")
_FENCE = re.compile(r"^[ \t]*(```|~~~)")


class Document(BaseModel):
    """One source file. ``text`` is the full file content (front matter included)."""

    doc_id: str = Field(min_length=1)
    path: str
    title: str
    text: str
    format: str = "text"  # "markdown" | "text"


class Chunk(BaseModel):
    """A contiguous passage of a document: ``text == document.text[start:end]``."""

    chunk_id: str = Field(min_length=1)
    doc_id: str = Field(min_length=1)
    index: int = Field(ge=0)
    text: str = Field(min_length=1)
    start: int = Field(ge=0)
    end: int = Field(ge=0)
    heading: str | None = None
    sha: str

    @model_validator(mode="after")
    def _span(self) -> Chunk:
        if self.end <= self.start:
            raise ValueError(f"end ({self.end}) must be > start ({self.start})")
        return self


def _is_hidden(path: Path, root: Path) -> bool:
    return any(part.startswith(".") for part in path.relative_to(root).parts)


def _title(text: str, fmt: str, fallback: str) -> str:
    body = _FRONT_MATTER.sub("", text, count=1) if fmt == "markdown" else text
    if fmt == "markdown":
        m = _FRONT_MATTER.match(text)
        if m:
            for line in m.group(0).splitlines():
                key, _, value = line.partition(":")
                if key.strip() == "title" and value.strip():
                    return value.strip().strip("'\"")
        for line in body.splitlines():
            h = _HEADING.match(line)
            if h:
                return h.group(2).strip()
    for line in body.splitlines():
        if line.strip():
            return line.strip()[:80]
    return fallback


def load_document(path: Path, root: Path | None = None) -> Document:
    """Load one file. ``doc_id`` is its path relative to ``root`` (default: its own directory)."""
    path = Path(path)
    base = Path(root) if root is not None else path.parent
    try:
        text = path.read_text(encoding="utf-8")
    except UnicodeDecodeError as e:
        raise ValueError(f"{path}: not valid UTF-8 text: {e}") from e
    text = text.replace("\r\n", "\n").replace("\r", "\n").lstrip("﻿")
    fmt = "markdown" if path.suffix.lower() in _MARKDOWN_EXTS else "text"
    doc_id = path.resolve().relative_to(base.resolve()).as_posix()
    return Document(
        doc_id=doc_id, path=str(path), title=_title(text, fmt, path.stem), text=text, format=fmt
    )


def load_documents(
    source: Path | str, extensions: Iterable[str] = DEFAULT_EXTENSIONS
) -> list[Document]:
    """Load a file, or every matching file under a directory (recursive, sorted, no hidden paths).

    Empty files are skipped. Raises ``FileNotFoundError`` for a missing path and ``ValueError``
    when a directory contains no matching non-empty files or ``source`` has another extension.
    """
    source = Path(source)
    exts = {e.lower() if e.startswith(".") else f".{e.lower()}" for e in extensions}
    if not source.exists():
        raise FileNotFoundError(f"No such file or directory: {source}")
    if source.is_file():
        if source.suffix.lower() not in exts:
            raise ValueError(f"{source}: unsupported extension (expected one of {sorted(exts)})")
        return [load_document(source)]
    files = sorted(
        (
            p
            for p in source.rglob("*")
            if p.is_file() and p.suffix.lower() in exts and not _is_hidden(p, source)
        ),
        key=lambda p: p.relative_to(source).as_posix(),
    )
    docs = [load_document(p, root=source) for p in files]
    docs = [d for d in docs if d.text.strip()]
    if not docs:
        raise ValueError(f"No {'/'.join(sorted(exts))} documents found in {source}")
    return docs


def _blocks(doc: Document) -> list[tuple[int, int, str | None, bool]]:
    """Paragraph spans ``(start, end, heading, is_heading)`` in document order.

    Front matter is skipped; fenced code blocks are kept whole even if they contain blank lines.
    """
    text = doc.text
    offset = 0
    if doc.format == "markdown":
        m = _FRONT_MATTER.match(text)
        if m:
            offset = m.end()
    spans: list[tuple[int, int]] = [
        (offset + m.start(), offset + m.start() + len(m.group(0).rstrip()))
        for m in _PARAGRAPH.finditer(text[offset:])
    ]
    if doc.format == "markdown":
        # Merge paragraphs that sit inside an unterminated code fence.
        merged: list[tuple[int, int]] = []
        open_fence = False
        for s, e in spans:
            fences = sum(1 for line in text[s:e].splitlines() if _FENCE.match(line))
            if open_fence and merged:
                merged[-1] = (merged[-1][0], e)
            else:
                merged.append((s, e))
            if fences % 2:
                open_fence = not open_fence
        spans = merged
        # Heading lines become blocks of their own (code paragraphs are left alone).
        split: list[tuple[int, int]] = []
        for s, e in spans:
            body = text[s:e]
            if any(_FENCE.match(line) for line in body.splitlines()):
                split.append((s, e))
                continue
            pos, run_start = s, s
            for line in body.split("\n"):
                line_end = pos + len(line)
                if _HEADING.match(line):
                    if run_start < pos:
                        split.append((run_start, pos - 1))
                    split.append((pos, line_end))
                    run_start = line_end + 1
                pos = line_end + 1
            if run_start < e:
                split.append((run_start, e))
        spans = [(s, s + len(text[s:e].rstrip())) for s, e in split if text[s:e].strip()]

    out: list[tuple[int, int, str | None, bool]] = []
    heading: str | None = None
    for s, e in spans:
        block = text[s:e]
        is_md_line = doc.format == "markdown" and "\n" not in block
        h = _HEADING.match(block) if is_md_line else None
        if h:
            heading = h.group(2).strip()
        out.append((s, e, heading, bool(h)))
    return out


def _split_long(text: str, start: int, end: int, max_chars: int) -> list[tuple[int, int]]:
    """Split ``text[start:end]`` into spans of at most ``max_chars``, preferring sentence ends."""
    pieces: list[tuple[int, int]] = []
    s = start
    while end - s > max_chars:
        window = text[s : s + max_chars + 1]
        cut = 0
        for m in _SENTENCE_END.finditer(window):
            if m.start() <= max_chars and m.start() > max_chars // 3:
                cut = m.start()
        if not cut:
            ws = window.rfind(" ", max_chars // 3, max_chars + 1)
            cut = ws if ws > 0 else max_chars
        pieces.append((s, s + cut))
        s += cut
        while s < end and text[s].isspace():
            s += 1
    if s < end:
        pieces.append((s, end))
    return pieces


def _sha(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:12]


def chunk_document(
    doc: Document, max_chars: int = DEFAULT_MAX_CHARS, min_chars: int = DEFAULT_MIN_CHARS
) -> list[Chunk]:
    """Split ``doc`` into chunks of at most ``max_chars`` characters.

    Paragraphs are packed greedily up to ``max_chars``; a paragraph longer than that is split at
    sentence (then word) boundaries. In Markdown a heading always starts a new chunk, so chunks
    never straddle sections, and each chunk records the nearest heading above it. A trailing
    chunk shorter than ``min_chars`` is merged into the previous one from the same section when
    that still fits. Deterministic: the same document always yields the same chunks.
    """
    if max_chars < 1:
        raise ValueError("max_chars must be >= 1")
    if not 0 <= min_chars <= max_chars:
        raise ValueError("min_chars must be between 0 and max_chars")
    text = doc.text
    groups: list[tuple[int, int, str | None]] = []
    cur: tuple[int, int, str | None, bool] | None = None  # (start, end, heading, heading-only)

    def flush() -> None:
        nonlocal cur
        if cur is not None:
            groups.append(cur[:3])
            cur = None

    for s, e, heading, is_heading in _blocks(doc):
        if is_heading:
            flush()
        pieces = _split_long(text, s, e, max_chars)
        if cur is not None and cur[3] and pieces and pieces[0][1] - cur[0] > max_chars:
            # Keep a heading with the start of its section instead of leaving it alone.
            budget = max_chars - (s - cur[0])
            if budget >= max_chars // 3:
                first = _split_long(text, s, e, budget)[0]
                rest = first[1]
                while rest < e and text[rest].isspace():
                    rest += 1
                pieces = [first] + (_split_long(text, rest, e, max_chars) if rest < e else [])
        for ps, pe in pieces:
            if cur is not None and cur[2] == heading and pe - cur[0] <= max_chars:
                cur = (cur[0], pe, heading, False)
            else:
                flush()
                cur = (ps, pe, heading, is_heading)
    flush()

    # Fold short tails into their predecessor within the same section.
    merged: list[tuple[int, int, str | None]] = []
    for g in groups:
        if (
            merged
            and g[1] - g[0] < min_chars
            and merged[-1][2] == g[2]
            and g[1] - merged[-1][0] <= max_chars
        ):
            merged[-1] = (merged[-1][0], g[1], g[2])
        else:
            merged.append(g)

    chunks: list[Chunk] = []
    for s, e, heading in merged:
        body = text[s:e]
        if not body.strip():
            continue
        i = len(chunks)
        chunks.append(
            Chunk(
                chunk_id=f"{doc.doc_id}#{i}",
                doc_id=doc.doc_id,
                index=i,
                text=body,
                start=s,
                end=e,
                heading=heading,
                sha=_sha(body),
            )
        )
    return chunks


def chunk_documents(
    docs: Iterable[Document], max_chars: int = DEFAULT_MAX_CHARS, min_chars: int = DEFAULT_MIN_CHARS
) -> list[Chunk]:
    """Chunk every document, in order. Duplicate ``doc_id`` values are an error."""
    seen: set[str] = set()
    out: list[Chunk] = []
    for doc in docs:
        if doc.doc_id in seen:
            raise ValueError(f"duplicate doc_id {doc.doc_id!r}")
        seen.add(doc.doc_id)
        out.extend(chunk_document(doc, max_chars=max_chars, min_chars=min_chars))
    return out
