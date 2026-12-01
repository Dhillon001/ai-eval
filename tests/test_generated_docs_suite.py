from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import httpx

from ai_eval.adapters import build_adapter
from ai_eval.adapters.http import HTTPAdapter
from ai_eval.dataset import load_cases, load_suite
from ai_eval.generate import UNANSWERABLE_ANSWER
from ai_eval.scorers import build_scorer
from fakes import FakeAnthropic

ROOT = Path(__file__).resolve().parents[1]
SUITE = ROOT / "configs/generated_docs_suite.yaml"
CASES = ROOT / "datasets/examples/generated_docs_v1.jsonl"
DOCS = ROOT / "docs"


def test_generated_docs_dataset_shape():
    cases = load_cases(CASES)
    assert len(cases) == 24
    assert [c.id for c in cases] == [f"docs-{i:03d}" for i in range(1, 25)]
    assert len({c.input.lower() for c in cases}) == len(cases), "questions must be unique"
    per_category = Counter(c.metadata["category"] for c in cases)
    assert per_category == {"answerable": 14, "unanswerable": 5, "multi_hop": 5}
    for case in cases:
        meta = case.metadata
        assert meta["generator"] == "mock:template", case.id
        assert meta["tags"] == ["generated", meta["category"]], case.id
        assert meta["judge_criteria"] and case.expected, case.id
        assert meta["source_chunk_ids"] and len(meta["source_chunk_ids"]) == len(meta["source_chunk_shas"])
        if meta["category"] == "unanswerable":
            assert meta["expected_doc_ids"] == [], case.id
            assert case.expected == UNANSWERABLE_ANSWER
        else:
            # Quality filters ran: every kept answer is grounded in its source chunk(s).
            assert meta["grounding"] >= 0.6, case.id
            assert meta["expected_doc_ids"], case.id
        if meta["category"] == "multi_hop":
            assert len(meta["source_chunk_ids"]) == 2, case.id


def test_generated_docs_dataset_points_at_repo_docs():
    for case in load_cases(CASES):
        for doc_id in case.metadata["expected_doc_ids"]:
            assert (DOCS / doc_id).is_file(), f"{case.id}: {doc_id} is not a file under docs/"
        for chunk_id in case.metadata["source_chunk_ids"]:
            doc_id, _, index = chunk_id.rpartition("#")
            assert (DOCS / doc_id).is_file() and index.isdigit(), f"{case.id}: bad chunk id {chunk_id}"


def test_generated_docs_suite_config_builds():
    suite = load_suite(SUITE, project_root=ROOT)
    assert Path(suite.dataset) == CASES.resolve()
    adapter_cfg = dict(suite.adapter)
    assert adapter_cfg.pop("type") == "http"
    assert isinstance(build_adapter("http", adapter_cfg), HTTPAdapter)
    scorers = [build_scorer(spec) for spec in suite.scorers]
    assert [s.name for s in scorers] == ["retrieval:recall@5", "llm_judge"]


def _rag_service(cases):
    """A fake RAG service that answers each generated question with its expected answer and
    retrieves the case's source documents ranked behind a distractor."""
    by_question = {c.input: c for c in cases}

    def handle(request: httpx.Request) -> httpx.Response:
        case = by_question[json.loads(request.content)["question"]]
        retrieved = ["CHANGELOG.md", *case.metadata["expected_doc_ids"]]
        return httpx.Response(200, json={"answer": case.expected, "retrieved_ids": retrieved})

    return httpx.MockTransport(handle)


def test_generated_docs_suite_scores_a_rag_service_end_to_end():
    suite = load_suite(SUITE, project_root=ROOT)
    cases = load_cases(Path(suite.dataset))
    adapter_cfg = {k: v for k, v in suite.adapter.items() if k != "type"}
    build_adapter("http", adapter_cfg)  # the suite's options pass the http adapter's validation
    adapter = HTTPAdapter(transport=_rag_service(cases), **adapter_cfg)
    retrieval_spec, judge_spec = suite.scorers
    retrieval = build_scorer(retrieval_spec)
    fake_judge = FakeAnthropic('{"pass": true, "score": 0.9, "reason": "ok"}')
    judge = build_scorer({**judge_spec, "client": fake_judge})

    skipped = 0
    for case in cases:
        run = adapter.run(case)
        assert run.error is None, case.id
        assert run.output == case.expected
        r = retrieval.score(case, run)
        assert r.passed, (case.id, r.details)
        skipped += "skipped" in r.details
        assert judge.score(case, run).passed, case.id
    # Only unanswerable cases (no expected documents) skip the retrieval check.
    assert skipped == 5
    prompt = fake_judge.calls[-1]["messages"][0]["content"]
    assert cases[-1].metadata["judge_criteria"] in prompt
