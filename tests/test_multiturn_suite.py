from __future__ import annotations

from collections import Counter
from pathlib import Path

from typer.testing import CliRunner

from ai_eval.adapters.chat_adapter import OpenAIAdapter
from ai_eval.cli import app
from ai_eval.dataset import load_cases, load_suite
from ai_eval.models import RunResult
from ai_eval.runner import run_suite
from ai_eval.scorers import build_scorer
from ai_eval.store import RunStore
from fakes import FakeOpenAI

ROOT = Path(__file__).resolve().parents[1]
SUITE = ROOT / "configs/multiturn_suite.yaml"
CASES = ROOT / "datasets/examples/multiturn_v1.jsonl"


def test_multiturn_dataset_is_complete_and_offline():
    cases = load_cases(CASES)
    assert len(cases) == 8
    assert len({c.id for c in cases}) == len(cases), "case ids must be unique"
    categories: Counter[str] = Counter()
    for case in cases:
        assert case.messages, f"{case.id}: every case must be multi-turn"
        assert case.messages[-1].role == "assistant", case.id
        tags = case.metadata["tags"]
        assert tags[0] == "multiturn" and len(tags) == 2, case.id
        categories[tags[1]] += 1
        assert case.checks, case.id
        assert case.metadata.get("conversation_criteria"), case.id
        assert isinstance(case.metadata.get("mock_output"), str) and case.metadata["mock_output"], case.id
        assert isinstance(case.metadata.get("mock_judge"), dict), case.id
    assert len(categories) >= 5, categories
    # Coverage of the shapes that matter: a system prompt, and more than one prior exchange.
    assert any(c.messages[0].role == "system" for c in cases)
    assert any(sum(m.role == "user" for m in c.messages) >= 2 for c in cases)


def test_multiturn_suite_config():
    suite = load_suite(SUITE, project_root=ROOT)
    assert suite.adapter["type"] == "mock"
    assert [s["type"] for s in suite.scorers] == ["checklist", "conversation"]
    assert suite.scorers[1]["provider"] == "mock"


def test_multiturn_suite_runs_offline_and_passes(tmp_path, monkeypatch):
    monkeypatch.chdir(ROOT)
    cases = {c.id: c for c in load_cases(CASES)}
    run_id, summary, outcomes = run_suite(
        suite_path=SUITE, project_root=ROOT, store=RunStore(tmp_path / "t.db"), use_cache=False
    )
    assert summary.total == 8 and summary.pass_rate == 1.0
    for o in outcomes:
        assert [s.scorer for s in o.scores] == ["checklist", "conversation"]
        assert all(s.passed for s in o.scores), o.case_id
        assert o.run.output == cases[o.case_id].metadata["mock_output"]
        assert o.run.trace["messages"] == [m.model_dump() for m in cases[o.case_id].messages]


def test_multiturn_cli_run_meets_min_pass_rate(monkeypatch):
    monkeypatch.chdir(ROOT)
    result = CliRunner().invoke(
        app, ["run", "--suite", str(SUITE), "--adapter", "mock", "--min-pass-rate", "1.0", "--no-cache"]
    )
    assert result.exit_code == 0, result.output


def test_checks_catch_a_reply_that_forgets_the_history():
    case = next(c for c in load_cases(CASES) if c.id == "fitting-booking")
    checklist = build_scorer({"type": "checklist"})
    forgetful = RunResult(case_id=case.id, output="Sure! Which store and day would you like?")
    res = checklist.score(case, forgetful)
    assert not res.passed and set(res.details["missing"]) == {"downtown", "Saturday", "2pm"}


def test_real_judge_sees_every_prior_turn_of_each_case():
    for case in load_cases(CASES):
        client = FakeOpenAI('{"pass": true, "score": 1.0}')
        judge = build_scorer({"type": "conversation", "client": client, "cache": False})
        judge.score(case, RunResult(case_id=case.id, output=case.metadata["mock_output"]))
        prompt = client.calls[0]["messages"][1]["content"]
        positions = [prompt.index(m.content) for m in case.messages]
        assert positions == sorted(positions), case.id
        assert prompt.index(case.input) > positions[-1], case.id
        assert prompt.rstrip().endswith(case.metadata["conversation_criteria"]), case.id


def test_chat_adapter_sends_dataset_history():
    case = next(c for c in load_cases(CASES) if c.id == "persona-no-discount")
    client = FakeOpenAI(text="Sorry, I can't offer discounts.")
    OpenAIAdapter(client=client).run(case)
    sent = client.calls[0]["messages"]
    assert sent[0]["role"] == "system" and "Penny" in sent[0]["content"]
    assert [m["role"] for m in sent[1:]] == ["user", "assistant", "user"]
    assert sent[-1]["content"] == case.input
