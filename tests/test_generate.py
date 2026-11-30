from __future__ import annotations

import json

from typer.testing import CliRunner

from ai_eval.cli import app
from ai_eval.dataset import load_cases
from ai_eval.documents import Document
from ai_eval.generate import MockGenerator, allocate, generate_cases, parse_categories

DOCS = [
    Document(doc_id="a.md", path="a.md", title="Alpha", format="markdown",
             text="# Install\n\nInstall the tool with pip. It needs Python 3.10.\n"),
    Document(doc_id="b.md", path="b.md", title="Beta", format="markdown",
             text="# Config\n\nSet the API key in the environment. Keys are read at startup.\n"),
]


def test_mock_generation_smoke():
    res = generate_cases(DOCS, 5, MockGenerator(), seed=1)
    assert len(res.cases) == 5 and not res.failures
    assert res.by_category == {"answerable": 3, "unanswerable": 1, "multi_hop": 1}
    hop = next(c for c in res.cases if c.metadata["category"] == "multi_hop")
    assert sorted(hop.metadata["expected_doc_ids"]) == ["a.md", "b.md"]
    assert generate_cases(DOCS, 5, MockGenerator(), seed=1) == res


def test_category_mix():
    assert allocate(3, parse_categories("answerable=2,unanswerable=1")) == {"answerable": 2, "unanswerable": 1}


def test_generate_cli_mock(tmp_path, monkeypatch):
    docs = tmp_path / "docs"
    docs.mkdir()
    for d in DOCS:
        (docs / d.doc_id).write_text(d.text, encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    res = CliRunner().invoke(app, ["generate", "--docs", "docs", "--out", "out/cases.jsonl", "--n", "4"])
    assert res.exit_code == 0, res.output
    cases = load_cases(tmp_path / "out" / "cases.jsonl")
    assert len(cases) == 4
    assert all(json.dumps(c.metadata["tags"]) for c in cases)
