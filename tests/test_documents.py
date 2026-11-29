from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from ai_eval.documents import (
    Chunk,
    Document,
    chunk_document,
    chunk_documents,
    load_document,
    load_documents,
)

GUIDE = """---
title: Setup Guide
tags: [docs]
---
# Setup

Install the package with pip.

## Configuration
Set `AI_EVAL_KEY` in the environment.
Keys are read once at startup.

```bash
# this is a shell comment, not a heading

export AI_EVAL_KEY=abc
```

## Troubleshooting

If the run hangs, lower `--concurrency`.
"""


def _md(text: str, doc_id: str = "guide.md") -> Document:
    return Document(doc_id=doc_id, path=doc_id, title="t", text=text, format="markdown")


def _tree(tmp_path: Path) -> Path:
    root = tmp_path / "docs"
    (root / "guides").mkdir(parents=True)
    (root / ".hidden").mkdir()
    (root / "guides" / "setup.md").write_text(GUIDE, encoding="utf-8")
    (root / "faq.txt").write_text("Refunds\n\nRefunds take 5 days.\n", encoding="utf-8")
    (root / "notes.MD").write_text("# Notes\n\nUpper-case extension.\n", encoding="utf-8")
    (root / "empty.md").write_text("   \n", encoding="utf-8")
    (root / "image.png").write_bytes(b"\x89PNG")
    (root / ".hidden" / "secret.md").write_text("# hidden\n", encoding="utf-8")
    (root / ".draft.md").write_text("# draft\n", encoding="utf-8")
    return root


def test_load_documents_walks_directory_sorted_with_relative_posix_ids(tmp_path):
    docs = load_documents(_tree(tmp_path))
    assert [d.doc_id for d in docs] == ["faq.txt", "guides/setup.md", "notes.MD"]
    by_id = {d.doc_id: d for d in docs}
    assert by_id["guides/setup.md"].format == "markdown"
    assert by_id["guides/setup.md"].title == "Setup Guide"  # front matter title wins
    assert by_id["notes.MD"].title == "Notes"  # first heading
    assert by_id["faq.txt"].format == "text"
    assert by_id["faq.txt"].title == "Refunds"  # first non-empty line


def test_load_documents_ids_are_stable_across_loads_and_roots(tmp_path):
    root = _tree(tmp_path)
    first = load_documents(root)
    again = load_documents(str(root))
    assert [d.model_dump() for d in first] == [d.model_dump() for d in again]
    assert chunk_documents(first) == chunk_documents(again)


def test_load_documents_extension_filter_and_single_file(tmp_path):
    root = _tree(tmp_path)
    assert [d.doc_id for d in load_documents(root, extensions=["txt"])] == ["faq.txt"]
    single = load_documents(root / "guides" / "setup.md")
    assert [d.doc_id for d in single] == ["setup.md"]


def test_load_documents_errors(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_documents(tmp_path / "missing")
    (tmp_path / "only.png").write_bytes(b"x")
    with pytest.raises(ValueError, match="No .* documents found"):
        load_documents(tmp_path)
    with pytest.raises(ValueError, match="unsupported extension"):
        load_documents(tmp_path / "only.png")
    bad = tmp_path / "bad.txt"
    bad.write_bytes(b"\xff\xfe\x00bad")
    with pytest.raises(ValueError, match="not valid UTF-8"):
        load_document(bad)


def test_load_document_normalises_line_endings_and_bom(tmp_path):
    path = tmp_path / "win.txt"
    path.write_bytes("﻿line one\r\n\r\nline two\r\n".encode("utf-8"))
    doc = load_document(path)
    assert doc.text == "line one\n\nline two\n"
    assert [c.text for c in chunk_document(doc, min_chars=0)] == ["line one\n\nline two"]


def test_chunks_follow_markdown_sections_and_skip_front_matter():
    doc = _md(GUIDE)
    chunks = chunk_document(doc, max_chars=1200, min_chars=0)
    assert [c.heading for c in chunks] == ["Setup", "Configuration", "Troubleshooting"]
    assert chunks[0].text == "# Setup\n\nInstall the package with pip."
    assert "title:" not in "".join(c.text for c in chunks)
    # The fenced block stays whole and its `# comment` line does not start a section.
    assert "# this is a shell comment" in chunks[1].text
    assert chunks[1].text.rstrip().endswith("```")
    assert [c.chunk_id for c in chunks] == ["guide.md#0", "guide.md#1", "guide.md#2"]


def test_chunk_offsets_ids_and_hashes_are_consistent():
    doc = _md(GUIDE)
    chunks = chunk_document(doc, max_chars=80, min_chars=0)
    assert len(chunks) > 3
    for i, c in enumerate(chunks):
        assert c.index == i
        assert c.chunk_id == f"guide.md#{i}"
        assert c.doc_id == "guide.md"
        assert doc.text[c.start : c.end] == c.text
        assert c.text == c.text.strip()
        assert len(c.sha) == 12
    assert all(a.end <= b.start for a, b in zip(chunks, chunks[1:]))
    assert chunk_document(doc, max_chars=80, min_chars=0) == chunks


def test_long_paragraph_splits_at_sentence_boundaries_within_limit():
    sentence = "The parts inventory is restocked every Monday morning. "
    doc = _md("# Inventory\n\n" + sentence * 40)
    chunks = chunk_document(doc, max_chars=300, min_chars=0)
    assert len(chunks) > 5
    assert all(len(c.text) <= 300 for c in chunks)
    assert all(c.heading == "Inventory" for c in chunks)
    assert all(c.text.endswith("morning.") for c in chunks)
    # The heading is kept with the start of its section rather than left on its own.
    assert chunks[0].text.startswith("# Inventory\n\nThe parts")


def test_unbroken_text_is_hard_split():
    doc = Document(doc_id="blob.txt", path="blob.txt", title="b", text="x" * 250)
    chunks = chunk_document(doc, max_chars=100, min_chars=0)
    assert [len(c.text) for c in chunks] == [100, 100, 50]


def test_paragraphs_pack_and_short_tail_merges():
    paras = ["Paragraph %d has some words in it." % i for i in range(6)]
    doc = Document(doc_id="p.txt", path="p.txt", title="p", text="\n\n".join(paras) + "\n\nEnd.")
    chunks = chunk_document(doc, max_chars=120, min_chars=20)
    assert all(len(c.text) <= 120 for c in chunks)
    joined = " ".join(c.text for c in chunks)
    assert all(p in joined for p in paras)
    assert chunks[-1].text.endswith("End.")  # the 4-char tail was folded into its predecessor
    assert chunks[-1].text != "End."
    assert chunks[0].text.count("Paragraph") >= 2  # paragraphs are packed, not one per chunk


def test_plain_text_hash_lines_are_not_headings():
    doc = Document(doc_id="t.txt", path="t.txt", title="t", text="# not a heading\nbody")
    [chunk] = chunk_document(doc)
    assert chunk.heading is None
    assert chunk.text == "# not a heading\nbody"


def test_empty_and_front_matter_only_documents_yield_no_chunks():
    assert chunk_document(_md("")) == []
    assert chunk_document(_md("---\ntitle: x\n---\n")) == []


def test_chunk_documents_rejects_duplicate_doc_ids_and_bad_limits():
    with pytest.raises(ValueError, match="duplicate doc_id"):
        chunk_documents([_md("a"), _md("b")])
    with pytest.raises(ValueError, match="max_chars"):
        chunk_document(_md("a"), max_chars=0)
    with pytest.raises(ValueError, match="min_chars"):
        chunk_document(_md("a"), max_chars=10, min_chars=11)


def test_chunk_model_validation():
    with pytest.raises(ValidationError):
        Chunk(chunk_id="a#0", doc_id="a", index=0, text="x", start=5, end=5, sha="0")
