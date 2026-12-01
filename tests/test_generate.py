from __future__ import annotations

import json

import pytest
from typer.testing import CliRunner

from ai_eval import generate as gen_mod
from ai_eval.cli import app
from ai_eval.dataset import load_cases
from ai_eval.documents import Document, chunk_documents
from ai_eval.generate import (
    UNANSWERABLE_ANSWER,
    GenerationError,
    LLMGenerator,
    MockGenerator,
    PlannedItem,
    QAPair,
    allocate,
    build_generation_prompt,
    build_generator,
    generate_cases,
    generate_from_dir,
    has_prose,
    make_case,
    parse_categories,
    parse_qa,
    plan,
    write_cases,
)
from fakes import FakeAnthropic, FakeAPIError, FakeOpenAI, FakeOpenAIByPrompt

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


# ---------------------------------------------------------------------------- helpers

MORE_DOCS = DOCS + [
    Document(doc_id="c.md", path="c.md", title="Gamma", format="markdown",
             text="# Limits\n\nRequests time out after 30 seconds. Retries use exponential backoff.\n"
                  "\n# Logging\n\nLogs go to stderr by default.\n"),
]


def _chunks(docs=MORE_DOCS):
    return [c for c in chunk_documents(docs) if has_prose(c)]


def _qa_json(q="What is X?", a="X is Y."):
    return json.dumps({"question": q, "answer": a})


class CountingResponder:
    """Answers each prompt with a unique question so the generator never sees duplicates."""

    def __init__(self, bad_when=None):
        self.n = 0
        self.bad_when = bad_when

    def __call__(self, prompt):
        self.n += 1
        if self.bad_when and self.bad_when in prompt:
            return "I cannot help with that."
        return _qa_json(f"Question {self.n}?", f"Answer {self.n}.")


# ---------------------------------------------------------------------------- categories and planning


@pytest.mark.parametrize(
    "spec, expected",
    [
        (None, {"answerable": 0.6, "unanswerable": 0.2, "multi_hop": 0.2}),
        ("answerable,multi_hop", {"answerable": 1.0, "multi_hop": 1.0}),
        ("answerable=3, unanswerable=1", {"answerable": 3.0, "unanswerable": 1.0}),
        ("Multi-Hop", {"multi_hop": 1.0}),
        (["answerable", "unanswerable=2"], {"answerable": 1.0, "unanswerable": 2.0}),
    ],
)
def test_parse_categories_valid(spec, expected):
    assert parse_categories(spec) == expected


@pytest.mark.parametrize(
    "spec, message",
    [
        ("", "no categories"),
        ("bogus", "unknown category"),
        ("answerable,answerable", "given twice"),
        ("answerable=-1", ">= 0"),
        ("answerable=lots", "invalid weight"),
        ("answerable=0,unanswerable=0", "all be zero"),
    ],
)
def test_parse_categories_invalid(spec, message):
    with pytest.raises(ValueError, match=message):
        parse_categories(spec)


@pytest.mark.parametrize("n", [0, 1, 2, 5, 7, 20, 101])
def test_allocate_sums_to_n(n):
    counts = allocate(n, parse_categories(None))
    assert sum(counts.values()) == n
    assert set(counts) <= {"answerable", "unanswerable", "multi_hop"}


def test_allocate_ties_follow_category_order_and_rejects_negative():
    assert allocate(1, parse_categories("answerable,unanswerable,multi_hop")) == {
        "answerable": 1, "unanswerable": 0, "multi_hop": 0,
    }
    assert allocate(4, parse_categories("unanswerable=0,multi_hop=1")) == {"multi_hop": 4}
    with pytest.raises(ValueError):
        allocate(-1, parse_categories(None))


def test_plan_is_seeded_and_uses_every_chunk_before_repeating():
    chunks = _chunks()
    first = plan(chunks, 10, parse_categories("answerable"), seed=7)
    assert first == plan(chunks, 10, parse_categories("answerable"), seed=7)
    ids = [item.chunks[0].chunk_id for item in first]
    assert set(ids[: len(chunks)]) == {c.chunk_id for c in chunks}
    seeds = {tuple(i.chunks[0].chunk_id for i in plan(chunks, len(chunks), parse_categories("answerable"), seed=s))
             for s in range(6)}
    assert len(seeds) > 1  # the seed actually changes the order


def test_plan_multi_hop_pairs_different_documents():
    items = plan(_chunks(), 12, parse_categories("multi_hop"), seed=3)
    assert len(items) == 12
    for item in items:
        assert item.category == "multi_hop" and len(item.chunks) == 2
        assert item.chunks[0].doc_id != item.chunks[1].doc_id


def test_plan_multi_hop_within_single_document_uses_different_chunks():
    chunks = _chunks([MORE_DOCS[2]])
    assert len(chunks) == 2
    for item in plan(chunks, 4, parse_categories("multi_hop"), seed=0):
        assert item.chunks[0].chunk_id != item.chunks[1].chunk_id


def test_plan_single_chunk_turns_multi_hop_into_answerable():
    items = plan(_chunks([DOCS[0]]), 3, parse_categories("answerable,multi_hop"), seed=0)
    assert [i.category for i in items] == ["answerable"] * 3


def test_plan_requires_chunks():
    with pytest.raises(ValueError, match="no chunks"):
        plan([], 3)


# ---------------------------------------------------------------------------- mock generator


def test_mock_answerable_answer_comes_from_the_chunk():
    res = generate_cases(MORE_DOCS, 6, MockGenerator(), mix=parse_categories("answerable"), seed=2)
    by_id = {c.chunk_id: c for c in _chunks()}
    for case in res.cases:
        (cid,) = case.metadata["source_chunk_ids"]
        assert case.expected in by_id[cid].text
        assert case.metadata["expected_doc_ids"] == [by_id[cid].doc_id]


def test_mock_unanswerable_and_multi_hop_shapes():
    res = generate_cases(MORE_DOCS, 6, MockGenerator(), mix=parse_categories("unanswerable,multi_hop"), seed=0)
    assert res.by_category == {"unanswerable": 3, "multi_hop": 3}
    for case in res.cases:
        if case.metadata["category"] == "unanswerable":
            assert case.expected == UNANSWERABLE_ANSWER
            assert case.metadata["expected_doc_ids"] == []
            assert len(case.metadata["source_chunk_ids"]) == 1
        else:
            assert len(case.metadata["expected_doc_ids"]) == 2
            assert case.input.startswith("Combining ")


def test_mock_reused_chunks_still_give_unique_questions():
    res = generate_cases(DOCS, 40, MockGenerator(), seed=0)
    assert len(res.cases) == 40 and not res.failures
    assert len({c.input.lower() for c in res.cases}) == 40
    assert len({c.id for c in res.cases}) == 40


def test_mock_generator_rejects_unknown_category():
    chunk = _chunks()[0]
    with pytest.raises(GenerationError, match="unknown category"):
        MockGenerator().generate("trick", [chunk], {})


def test_mock_skips_code_tables_and_headings():
    doc = Document(
        doc_id="d.md", path="d.md", title="Delta", format="markdown",
        text="# Usage\n\n```bash\nrm -rf / # not a sentence.\n```\n\n| a | b |\n|---|---|\n\n"
             "Run the command, e.g. with the flag set. Then check the output.\n",
    )
    res = generate_cases([doc], 2, MockGenerator(), mix=parse_categories("answerable"))
    answers = [c.expected for c in res.cases]
    assert answers == ["Run the command, e.g. with the flag set.", "Then check the output."]


def test_heading_only_documents_have_no_prose():
    doc = Document(doc_id="h.md", path="h.md", title="H", format="markdown", text="# Only\n\n## Headings\n")
    assert not any(has_prose(c) for c in chunk_documents([doc]))
    with pytest.raises(ValueError, match="no chunks with prose"):
        generate_cases([doc], 3, MockGenerator())


# ---------------------------------------------------------------------------- prompts and parsing


def test_generation_prompt_contains_passages_titles_and_headings():
    chunks = _chunks()
    titles = {"a.md": "Alpha", "b.md": "Beta", "c.md": "Gamma"}
    single = build_generation_prompt("answerable", chunks[:1], titles)
    assert chunks[0].text in single and "Passage (from Alpha — Install)" in single
    multi = build_generation_prompt("multi_hop", [chunks[0], chunks[1]], titles)
    assert "Passage 1" in multi and "Passage 2" in multi and "BOTH passages" in multi
    assert UNANSWERABLE_ANSWER in build_generation_prompt("unanswerable", chunks[:1], titles)
    with pytest.raises(GenerationError):
        build_generation_prompt("trick", chunks[:1], titles)


@pytest.mark.parametrize(
    "text",
    [
        '{"question": "Q?", "answer": "A."}',
        'Sure!\n```json\n{"question": " Q? ", "answer": "A."}\n```',
        'Here you go: {"question": "Q?", "answer": "A."} hope it helps',
    ],
)
def test_parse_qa_accepts_bare_fenced_and_embedded_json(text):
    assert parse_qa(text) == QAPair(question="Q?", answer="A.")


@pytest.mark.parametrize(
    "text, message",
    [
        ("no json here", "could not parse"),
        ("", "could not parse"),
        ('["question", "answer"]', "could not parse"),
        ('{"question": "Q?"}', "missing"),
        ('{"question": "Q?", "answer": "   "}', "missing"),
        ('{"question": 3, "answer": "A"}', "missing"),
    ],
)
def test_parse_qa_rejects_bad_output(text, message):
    with pytest.raises(GenerationError, match=message):
        parse_qa(text)


# ---------------------------------------------------------------------------- LLM generator with fake clients


def test_llm_generator_openai_builds_cases_and_counts_tokens():
    client = FakeOpenAIByPrompt(CountingResponder())
    generator = LLMGenerator("openai", client=client)
    res = generate_cases(MORE_DOCS, 5, generator, seed=1)
    assert len(res.cases) == 5 and not res.failures
    assert len(client.calls) == 5
    call = client.calls[0]
    assert call["model"] == "gpt-4o-mini" and call["temperature"] == 0.7
    assert call["messages"][0]["content"] == gen_mod.GENERATOR_SYSTEM
    assert generator.prompt_tokens == 50 and generator.completion_tokens == 25
    assert all(c.metadata["generator"] == "openai:gpt-4o-mini" for c in res.cases)
    for case in res.cases:
        if case.metadata["category"] == "unanswerable":
            assert case.expected == UNANSWERABLE_ANSWER  # forced, whatever the model said
        else:
            assert case.expected.startswith("Answer ")


def test_llm_generator_anthropic_parses_fenced_json():
    client = FakeAnthropic(text='```json\n{"question": "How is pip used?", "answer": "To install."}\n```')
    generator = LLMGenerator("anthropic", model="claude-test", client=client)
    pair = generator.generate("answerable", _chunks()[:1], {"a.md": "Alpha"})
    assert pair == QAPair(question="How is pip used?", answer="To install.")
    assert client.calls[0]["model"] == "claude-test"
    assert client.calls[0]["system"] == gen_mod.GENERATOR_SYSTEM
    assert "Install the tool with pip." in client.calls[0]["messages"][-1]["content"]
    assert (generator.prompt_tokens, generator.completion_tokens) == (12, 7)


def test_llm_unparseable_items_are_reported_not_fabricated():
    client = FakeOpenAIByPrompt(CountingResponder(bad_when="Gamma"))
    res = generate_cases(MORE_DOCS, 9, LLMGenerator("openai", client=client), mix=parse_categories("answerable"))
    gamma = [f for f in res.failures if any(cid.startswith("c.md") for cid in f.chunk_ids)]
    assert gamma and len(gamma) == len(res.failures)
    assert all("could not parse" in f.error for f in res.failures)
    assert len(res.cases) + len(res.failures) == 9
    assert all(not any(cid.startswith("c.md") for cid in c.metadata["source_chunk_ids"]) for c in res.cases)
    # ids stay contiguous even when items are skipped
    assert [c.id for c in res.cases] == [f"gen-{i:03d}" for i in range(1, len(res.cases) + 1)]


def test_llm_duplicate_questions_are_dropped():
    client = FakeOpenAI(text=_qa_json("Same question?", "Same answer."))
    res = generate_cases(MORE_DOCS, 3, LLMGenerator("openai", client=client), mix=parse_categories("answerable"))
    assert len(res.cases) == 1
    assert [f.error for f in res.failures] == ["duplicate question", "duplicate question"]


def test_llm_sdk_errors_are_recorded_and_generation_continues():
    client = FakeOpenAI(fail=True)
    res = generate_cases(DOCS, 2, LLMGenerator("openai", client=client, max_retries=0))
    assert not res.cases
    assert [f.error for f in res.failures] == ["RuntimeError: boom"] * 2


def test_llm_transient_errors_are_retried():
    client = FakeOpenAI(text=_qa_json(), errors=[FakeAPIError(503, retry_after=0)])
    pair = LLMGenerator("openai", client=client, max_retries=2).generate("answerable", _chunks()[:1], {})
    assert pair.question == "What is X?"
    assert len(client.calls) == 2


def test_build_generator_and_provider_validation():
    assert isinstance(build_generator("mock"), MockGenerator)
    client = FakeOpenAI()
    llm = build_generator("openai", model="gpt-x", client=client)
    assert isinstance(llm, LLMGenerator) and llm.model == "gpt-x" and llm.client is client
    assert build_generator("anthropic").model == "claude-haiku-5-5"
    with pytest.raises(ValueError, match="Unknown generator provider"):
        build_generator("cohere")
    with pytest.raises(ValueError, match="openai' or 'anthropic"):
        LLMGenerator("mock")


# ---------------------------------------------------------------------------- cases, files, orchestration


def test_make_case_metadata():
    chunks = _chunks()
    a, c = chunks[0], next(ch for ch in chunks if ch.doc_id == "c.md")
    hop = make_case("x-1", PlannedItem(category="multi_hop", chunks=[a, c]), QAPair(question="Q", answer="A"), "mock")
    assert hop.metadata["expected_doc_ids"] == ["a.md", "c.md"]
    assert hop.metadata["source_chunk_ids"] == [a.chunk_id, c.chunk_id]
    assert hop.metadata["source_chunk_shas"] == [a.sha, c.sha]
    assert hop.metadata["tags"] == ["generated", "multi_hop"] and hop.metadata["judge_criteria"]
    same_doc = [ch for ch in chunks if ch.doc_id == "c.md"]
    one = make_case("x-2", PlannedItem(category="multi_hop", chunks=same_doc), QAPair(question="Q", answer="A"), "mock")
    assert one.metadata["expected_doc_ids"] == ["c.md"]  # de-duplicated
    no = make_case("x-3", PlannedItem(category="unanswerable", chunks=[a]), QAPair(question="Q", answer="A"), "mock")
    assert no.metadata["expected_doc_ids"] == [] and no.metadata["source_chunk_ids"] == [a.chunk_id]


def test_generate_cases_validation_ids_and_progress():
    with pytest.raises(ValueError, match="n must be"):
        generate_cases(DOCS, 0, MockGenerator())
    done = []
    res = generate_cases(DOCS, 1200, MockGenerator(), id_prefix="docs", on_item_done=done.append)
    assert done == list(range(1200))
    assert res.cases[0].id == "docs-0001" and res.cases[-1].id == "docs-1200"
    assert (res.requested, res.documents, res.chunks) == (1200, 2, 2)


def test_write_cases_round_trip(tmp_path):
    res = generate_cases(MORE_DOCS, 6, MockGenerator(), seed=4)
    path = write_cases(res.cases, tmp_path / "nested" / "cases.jsonl")
    lines = path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 6
    for line in lines:
        data = json.loads(line)
        assert "messages" not in data and "checks" not in data
    assert load_cases(path) == res.cases


def test_generate_from_dir(tmp_path):
    for d in MORE_DOCS:
        (tmp_path / d.doc_id).write_text(d.text, encoding="utf-8")
    (tmp_path / "ignored.py").write_text("print('x')\n", encoding="utf-8")
    res = generate_from_dir(tmp_path, 6, seed=1)
    assert len(res.cases) == 6 and res.documents == 3
    client = FakeOpenAIByPrompt(CountingResponder())
    res = generate_from_dir(tmp_path, 3, provider="openai", client=client)
    assert len(res.cases) == 3 and len(client.calls) == 3


# ---------------------------------------------------------------------------- CLI


@pytest.fixture
def docs_dir(tmp_path, monkeypatch):
    docs = tmp_path / "docs"
    docs.mkdir()
    for d in MORE_DOCS:
        (docs / d.doc_id).write_text(d.text, encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    return docs


def _invoke(*args):
    return CliRunner().invoke(app, ["generate", *args])


def test_cli_is_deterministic_and_respects_options(docs_dir, tmp_path):
    args = ["--docs", "docs", "--n", "6", "--seed", "3", "--categories", "answerable=1,unanswerable=1",
            "--id-prefix", "kb"]
    assert _invoke(*args, "--out", "one.jsonl").exit_code == 0
    res = _invoke(*args, "--out", "two.jsonl")
    assert res.exit_code == 0, res.output
    assert "Generated 6/6 cases from 3 documents" in res.output
    assert (tmp_path / "one.jsonl").read_text() == (tmp_path / "two.jsonl").read_text()
    cases = load_cases(tmp_path / "one.jsonl")
    assert {c.metadata["category"] for c in cases} == {"answerable", "unanswerable"}
    assert all(c.id.startswith("kb-") for c in cases)


@pytest.mark.parametrize(
    "args, message",
    [
        (["--docs", "docs", "--provider", "cohere"], "unknown provider"),
        (["--docs", "missing"], "missing"),
        (["--docs", "docs", "--categories", "bogus"], "unknown category"),
    ],
)
def test_cli_bad_parameters_exit_2(docs_dir, tmp_path, args, message):
    res = _invoke(*args, "--out", "out.jsonl")
    assert res.exit_code == 2
    assert message in res.output
    assert not (tmp_path / "out.jsonl").exists()


def test_cli_reports_skipped_items(docs_dir, tmp_path, monkeypatch):
    client = FakeOpenAIByPrompt(CountingResponder(bad_when="Logs go to stderr"))
    monkeypatch.setattr(gen_mod, "build_generator", lambda provider, model=None: LLMGenerator(provider, client=client))
    res = _invoke("--docs", "docs", "--out", "out.jsonl", "--n", "6", "--provider", "openai",
                  "--categories", "answerable", "--no-filter")
    assert res.exit_code == 0, res.output
    assert "Generated 5/6 cases" in res.output
    assert "skipped answerable (c.md#1): could not parse generator output as JSON" in res.output
    assert len(load_cases(tmp_path / "out.jsonl")) == 5


def test_cli_exits_1_when_nothing_is_generated(docs_dir, tmp_path, monkeypatch):
    client = FakeOpenAI(text="not json")
    monkeypatch.setattr(gen_mod, "build_generator", lambda provider, model=None: LLMGenerator(provider, client=client))
    res = _invoke("--docs", "docs", "--out", "out.jsonl", "--n", "2", "--provider", "anthropic")
    assert res.exit_code == 1
    assert "No cases generated" in res.output
    assert not (tmp_path / "out.jsonl").exists()
