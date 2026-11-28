from __future__ import annotations

import pytest

from ai_eval.models import EvalCase, RunResult
from ai_eval.scorers import build_scorer
from ai_eval.scorers.llm_judge import LLMJudgeScorer, format_transcript
from fakes import FakeOpenAI

HISTORY = [
    {"role": "system", "content": "You are a store assistant."},
    {"role": "user", "content": "I want the blue kettle."},
    {"role": "assistant", "content": "The blue kettle is $40."},
]


def _multi(**kw) -> EvalCase:
    return EvalCase(id="m", input="Is it in stock?", messages=HISTORY, **kw)


def _prompt(client: FakeOpenAI) -> str:
    return client.calls[0]["messages"][1]["content"]


def test_criteria_judge_sees_prior_turns_for_multi_turn_cases():
    client = FakeOpenAI('{"pass": true, "score": 1.0}')
    LLMJudgeScorer(client=client).score(_multi(), RunResult(case_id="m", output="Yes"))
    prompt = _prompt(client)
    assert "Conversation so far" in prompt
    assert prompt.index("I want the blue kettle.") < prompt.index("The blue kettle is $40.")
    assert prompt.index("The blue kettle is $40.") < prompt.index("Is it in stock?")


def test_single_turn_prompts_are_unchanged():
    client = FakeOpenAI('{"pass": true, "score": 1.0}')
    LLMJudgeScorer(client=client).score(
        EvalCase(id="s", input="q", expected="a"), RunResult(case_id="s", output="a")
    )
    prompt = _prompt(client)
    assert "Conversation" not in prompt
    assert "\n\nUser input:\nq\n\nAssistant response:\na\n\nCriteria:\na\n" in prompt


def test_faithfulness_includes_history_after_context():
    client = FakeOpenAI('{"pass": true, "score": 1.0}')
    f = build_scorer({"type": "faithfulness", "client": client})
    f.score(_multi(context="Blue kettle: 3 in stock"), RunResult(case_id="m", output="Yes, 3"))
    prompt = _prompt(client)
    assert prompt.index("Blue kettle: 3 in stock") < prompt.index("I want the blue kettle.")
    assert prompt.index("I want the blue kettle.") < prompt.index("User question:\nIs it in stock?")


def test_conversation_mode_grades_whole_dialogue_against_conversation_criteria():
    client = FakeOpenAI('{"pass": false, "score": 0.3, "reason": "forgot the color"}')
    j = build_scorer({"type": "conversation", "client": client})
    assert j.name == "conversation" and j.mode == "conversation"
    case = _multi(metadata={"conversation_criteria": "Stays on the blue kettle", "judge_criteria": "x"})
    s = j.score(case, RunResult(case_id="m", output="Which kettle?"))
    assert s.scorer == "conversation" and not s.passed and s.score == 0.3
    prompt = _prompt(client)
    assert "whole multi-turn conversation" in prompt
    assert "[System]\nYou are a store assistant." in prompt
    assert prompt.rstrip().endswith("Stays on the blue kettle")
    assert prompt.index("[User]\nIs it in stock?") < prompt.index("[Assistant]\nWhich kettle?")


def test_conversation_mode_via_llm_judge_mode_and_criteria_fallback():
    client = FakeOpenAI('{"score": 0.9}')
    j = build_scorer({"type": "llm_judge", "mode": "conversation", "client": client})
    s = j.score(_multi(metadata={"judge_criteria": "Answers stock"}), RunResult(case_id="m", output="Yes"))
    assert s.passed and s.scorer == "conversation"
    assert "Answers stock" in _prompt(client)


def test_conversation_mode_works_for_single_turn_cases():
    case = EvalCase(id="s", input="hi")
    assert format_transcript(case, "hello") == "[User]\nhi\n\n[Assistant]\nhello"
    client = FakeOpenAI('{"pass": true, "score": 1.0}')
    s = LLMJudgeScorer(mode="conversation", client=client).score(case, RunResult(case_id="s", output="hello"))
    assert s.passed and "helpful, accurate and consistent" in _prompt(client)


def test_conversation_mode_mock_provider_replays_verdict():
    j = build_scorer({"type": "conversation", "provider": "mock"})
    case = _multi(metadata={"mock_judge": {"pass": True, "score": 0.8, "reason": "ok"}})
    s = j.score(case, RunResult(case_id="m", output="Yes"))
    assert s.passed and s.score == 0.8 and s.scorer == "conversation"


def test_conversation_errors_fail_and_bad_mode_rejected():
    j = LLMJudgeScorer(mode="conversation", client=FakeOpenAI("{}"))
    assert not j.score(_multi(), RunResult(case_id="m", output="", error="boom")).passed
    with pytest.raises(ValueError, match="conversation"):
        LLMJudgeScorer(mode="dialogue")
