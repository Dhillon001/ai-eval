from __future__ import annotations

import pytest
from pydantic import ValidationError
from typer.testing import CliRunner

from ai_eval import generate as gen_mod
from ai_eval.cli import app
from ai_eval.dataset import load_cases
from ai_eval.documents import Document, chunk_documents
from ai_eval.generate import LLMGenerator, MockGenerator, QAPair, generate_cases
from ai_eval.quality import (
    QualityFilters,
    check_case,
    content_tokens,
    grounding_score,
    question_similarity,
)
from fakes import FakeOpenAIByPrompt

DOCS = [
    Document(doc_id="a.md", path="a.md", title="Alpha", format="markdown",
             text="# Install\n\nInstall the tool with pip. It needs Python 3.10 and 2 GB of memory.\n"),
    Document(doc_id="b.md", path="b.md", title="Beta", format="markdown",
             text="# Config\n\nSet the API key in the environment. Keys are read at startup.\n"),
]
CHUNKS = {c.doc_id: c for c in chunk_documents(DOCS)}
NO_DEDUP = QualityFilters(max_similarity=None)


# ---------------------------------------------------------------------------- tokens and scores


def test_content_tokens_normalise_case_plurals_and_numbers():
    assert content_tokens("The Keys are read at 1,200 startups.") == ["key", "read", "1200", "startup"]
    assert content_tokens("Python 3.10.") == ["python", "3.10"]
    assert content_tokens("the of and") == []
    assert content_tokens("Set `LOG_LEVEL` to *debug*") == content_tokens("Set LOGLEVEL to debug")


def test_grounding_score_full_partial_and_empty():
    src = [CHUNKS["a.md"].text]
    assert grounding_score("Install it with pip.", src) == (1.0, [])
    score, missing = grounding_score("Install it with conda on Windows.", src)
    assert score == pytest.approx(1 / 3) and missing == []  # install, conda, window
    assert grounding_score("It is.", src) == (1.0, [])  # no content words


def test_grounding_flags_numbers_missing_from_source():
    src = [CHUNKS["a.md"].text]
    assert grounding_score("It needs Python 3.10.", src)[1] == []
    score, missing = grounding_score("It needs Python 3.11 and 4 GB.", src)
    assert missing == ["3.11", "4"] and score < 1.0


def test_grounding_uses_all_source_chunks():
    src = [CHUNKS["a.md"].text, CHUNKS["b.md"].text]
    assert grounding_score("Install with pip; set the API key in the environment.", src)[0] == 1.0
    assert grounding_score("Install with pip; set the API key in the environment.", src[:1])[0] < 0.6


def test_question_similarity():
    q = "How do I install the tool with pip?"
    assert question_similarity(q, q.upper()) == 1.0
    assert question_similarity(q, "How do I install the tool using pip?") == pytest.approx(3 / 4)
    assert question_similarity(q, "Where is the API key read?") == 0.0
    assert question_similarity("Why?", "why?") == 1.0  # no content words: exact match only
    assert question_similarity("Why?", "How?") == 0.0


# ---------------------------------------------------------------------------- check_case


def _check(category="answerable", q="How is the tool installed?", a="Install the tool with pip.",
           chunks=(CHUNKS["a.md"],), filters=None, kept=()):
    return check_case(category, q, a, list(chunks), filters or QualityFilters(), kept)


def test_grounded_case_is_kept_with_score():
    verdict = _check()
    assert verdict.kept and verdict.reason is None and verdict.grounding == 1.0


@pytest.mark.parametrize(
    "kwargs, reason",
    [
        ({"q": "Why?"}, "question_too_short"),
        ({"q": "How " + "x" * 400 + "?"}, "question_too_long"),
        ({"a": "   "}, "answer_too_short"),
        ({"a": "pip " * 300}, "answer_too_long"),
        ({"a": "Use conda from the vendor's website."}, "ungrounded"),
        ({"a": "It needs Python 3.12."}, "ungrounded"),
    ],
)
def test_rejections(kwargs, reason):
    verdict = _check(**kwargs)
    assert not verdict.kept and verdict.reason == reason and verdict.detail


def test_unanswerable_is_not_grounding_checked():
    verdict = _check(category="unanswerable", a="The provided documents do not contain this information.")
    assert verdict.kept and verdict.grounding is None


def test_multi_hop_grounds_against_both_chunks():
    a = "Install with pip and set the API key in the environment."
    assert _check(category="multi_hop", a=a, chunks=(CHUNKS["a.md"], CHUNKS["b.md"])).kept
    assert _check(category="multi_hop", a=a, chunks=(CHUNKS["a.md"],)).reason == "ungrounded"


def test_near_duplicate_against_kept_questions():
    kept = [("gen-001", "Where is the API key read?"), ("gen-002", "How is the tool installed?")]
    verdict = _check(q="How is the tool installed ?", kept=kept)
    assert verdict.reason == "near_duplicate" and verdict.similar_to == "gen-002"
    assert "gen-002" in verdict.detail
    assert _check(q="How is the tool installed?", kept=kept, filters=NO_DEDUP).kept
    loose = QualityFilters(max_similarity=0.5)
    assert _check(q="How is the tool installed with pip?", kept=kept, filters=loose).reason == "near_duplicate"


def test_disabled_grounding_and_length_limits():
    filters = QualityFilters(min_grounding=None, max_question_chars=None, max_answer_chars=None)
    assert _check(a="Something unrelated: 42.", filters=filters).kept
    assert _check(q="How " + "x" * 1000, filters=filters).kept


def test_filter_validation():
    with pytest.raises(ValidationError):
        QualityFilters(min_grounding=1.5)
    with pytest.raises(ValidationError):
        QualityFilters(max_similarity=0)
    with pytest.raises(ValidationError):
        QualityFilters(min_question_chars=50, max_question_chars=10)


# ---------------------------------------------------------------------------- generate_cases


class ScriptedGenerator:
    """Returns the given pairs in order, regardless of category or chunks."""

    name = "scripted"
    model = "v1"

    def __init__(self, pairs):
        self.pairs = list(pairs)

    def generate(self, category, chunks, titles):
        q, a = self.pairs.pop(0)
        return QAPair(question=q, answer=a)


def test_generate_cases_filters_and_renumbers():
    pairs = [
        ("How do you install the tool?", "Install the tool with pip."),
        ("How do you install this tool?", "With pip."),  # near-duplicate of the first
        ("Which Python version is needed?", "Python 3.12."),  # number not in any source
        ("How much memory does it need?", "2 GB of memory."),
    ]
    res = generate_cases(DOCS[:1], 4, ScriptedGenerator(pairs), mix={"answerable": 1}, seed=0,
                         filters=QualityFilters(max_similarity=0.6))
    assert [c.id for c in res.cases] == ["gen-001", "gen-002"]
    assert [f.reason for f in res.filtered] == ["near_duplicate", "ungrounded"]
    assert res.filtered[0].question == "How do you install this tool?" and "gen-001" in res.filtered[0].detail
    assert res.by_category == {"answerable": 2} and not res.failures
    # grounding is checked against the planned chunk, so a kept case was grounded in its own source
    assert all(c.metadata["grounding"] >= 0.6 for c in res.cases)


def test_generate_cases_without_filters_is_unchanged():
    pairs = [("Which Python version is needed?", "Python 3.12.")]
    res = generate_cases(DOCS, 1, ScriptedGenerator(pairs), mix={"answerable": 1})
    assert len(res.cases) == 1 and not res.filtered
    assert "grounding" not in res.cases[0].metadata


def test_mock_generator_output_passes_default_filters():
    docs = DOCS + [
        Document(doc_id="c.md", path="c.md", title="Gamma", format="markdown",
                 text="# Limits\n\nRequests time out after 30 seconds. Retries use exponential backoff.\n"
                      "\n# Logging\n\nLogs go to stderr by default. Set LOG_LEVEL=debug for more.\n"),
    ]
    res = generate_cases(docs, 30, MockGenerator(), seed=2, filters=QualityFilters())
    assert len(res.cases) == 30 and not res.filtered
    grounded = [c for c in res.cases if c.metadata["category"] != "unanswerable"]
    assert grounded and all(c.metadata["grounding"] == 1.0 for c in grounded)
    assert all("grounding" not in c.metadata for c in res.cases if c not in grounded)


# ---------------------------------------------------------------------------- CLI


@pytest.fixture
def docs_dir(tmp_path, monkeypatch):
    docs = tmp_path / "docs"
    docs.mkdir()
    for d in DOCS:
        (docs / d.doc_id).write_text(d.text, encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    return docs


def _llm(monkeypatch, responder):
    client = FakeOpenAIByPrompt(responder)
    monkeypatch.setattr(
        gen_mod, "build_generator", lambda provider, model=None: LLMGenerator(provider, client=client)
    )


def _qa(q, a):
    return f'{{"question": "{q}", "answer": "{a}"}}'


def _grounded_or_not(prompt):
    if "Install the tool with pip" in prompt:
        return _qa("How is the tool installed?", "Install the tool with pip.")
    return _qa("How are keys rotated?", "Keys rotate every 90 days via the admin console.")


def test_cli_filters_by_default(docs_dir, tmp_path, monkeypatch):
    _llm(monkeypatch, _grounded_or_not)
    res = CliRunner().invoke(app, ["generate", "--docs", "docs", "--out", "out.jsonl", "--n", "2",
                                   "--provider", "openai", "--categories", "answerable"])
    assert res.exit_code == 0, res.output
    assert "Generated 1/2 cases" in res.output
    assert "Filtered 1: ungrounded 1" in res.output and "numbers not in source: 90" in res.output
    (case,) = load_cases(tmp_path / "out.jsonl")
    assert case.input == "How is the tool installed?" and case.metadata["grounding"] == 1.0


def test_cli_no_filter_and_thresholds(docs_dir, tmp_path, monkeypatch):
    _llm(monkeypatch, _grounded_or_not)
    base = ["generate", "--docs", "docs", "--n", "2", "--provider", "openai", "--categories", "answerable"]
    res = CliRunner().invoke(app, [*base, "--out", "all.jsonl", "--no-filter"])
    assert res.exit_code == 0, res.output
    assert "Filtered" not in res.output
    assert len(load_cases(tmp_path / "all.jsonl")) == 2
    res = CliRunner().invoke(app, [*base, "--out", "short.jsonl", "--max-answer-chars", "5"])
    assert res.exit_code == 1 and "answer_too_long" in res.output
    assert not (tmp_path / "short.jsonl").exists()


def test_cli_rejects_out_of_range_threshold(docs_dir):
    res = CliRunner().invoke(app, ["generate", "--docs", "docs", "--out", "x.jsonl", "--min-grounding", "2"])
    assert res.exit_code == 2
