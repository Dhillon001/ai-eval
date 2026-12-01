"""Quality filters for generated eval cases (``ai-eval generate``).

Generated test sets are only as good as their worst cases, so every candidate case can be
checked before it is kept:

- **Grounding**: for ``answerable`` and ``multi_hop`` cases, the expected answer must be
  supported by the source chunk(s). The grounding score is the fraction of the answer's content
  words (stopwords dropped, light plural/suffix normalisation) that occur in the source text;
  any number in the answer that does not appear in the source fails the check outright, since
  invented figures are the most common way generated answers go wrong. ``unanswerable`` cases
  have a fixed refusal answer and are not grounding-checked.
- **Near-duplicate questions**: a question whose content-word Jaccard similarity with an
  already-kept question reaches ``max_similarity`` is dropped (the first one wins).
- **Length limits**: questions and answers must fall within configured character limits.

The checks are lexical and deterministic — no model calls — so they run offline and in CI.
They catch hallucinated or copied-wrong answers and templated near-repeats; they are not a
substitute for reviewing a sample of the generated cases by hand.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence

from pydantic import BaseModel, Field, model_validator

from ai_eval.documents import Chunk

GROUNDED_CATEGORIES: tuple[str, ...] = ("answerable", "multi_hop")

_TOKEN = re.compile(r"[a-z0-9]+(?:[.,][0-9]+)*")
_MARKUP = re.compile(r"[_*`]")
_NUMBER = re.compile(r"^[0-9]+(?:[.,][0-9]+)*$")

STOPWORDS = frozenset(
    """
    a about above after again against all also am an and any are as at be because been before
    being below between both but by can could did do does doing down during each few for from
    further had has have having he her here hers him his how i if in into is it its itself just
    me more most my no nor not now of off on once only or other our ours out over own same she
    should so some such than that the their theirs them then there these they this those through
    to too under until up very was we were what when where which while who whom why will with
    would you your yours
    """.split()
)


class QualityFilters(BaseModel):
    """Thresholds for :func:`check_case`. Set a threshold to ``None`` to disable that check."""

    min_grounding: float | None = Field(default=0.6, ge=0.0, le=1.0)
    max_similarity: float | None = Field(default=0.9, gt=0.0, le=1.0)
    min_question_chars: int = Field(default=10, ge=0)
    max_question_chars: int | None = Field(default=400, ge=1)
    min_answer_chars: int = Field(default=1, ge=0)
    max_answer_chars: int | None = Field(default=1000, ge=1)

    @model_validator(mode="after")
    def _limits(self) -> QualityFilters:
        if self.max_question_chars is not None and self.max_question_chars < self.min_question_chars:
            raise ValueError("max_question_chars must be >= min_question_chars")
        if self.max_answer_chars is not None and self.max_answer_chars < self.min_answer_chars:
            raise ValueError("max_answer_chars must be >= min_answer_chars")
        return self


class FilterVerdict(BaseModel):
    """Outcome of :func:`check_case`. ``reason`` is ``None`` when the case is kept."""

    reason: str | None = None
    detail: str = ""
    grounding: float | None = None
    similar_to: str | None = None

    @property
    def kept(self) -> bool:
        return self.reason is None


def _normalise(token: str) -> str:
    if _NUMBER.match(token):
        return token.replace(",", "")
    if len(token) > 4 and token.endswith("ies"):
        return token[:-3] + "y"
    if len(token) > 3 and token.endswith("s") and not token.endswith(("ss", "us", "is")):
        return token[:-1]
    return token


def tokens(text: str) -> list[str]:
    """Lower-cased, normalised word and number tokens of ``text``.

    Markdown emphasis/code characters (``_ * ` ``) are removed first, so ``LOG_LEVEL`` in a source
    and ``LOGLEVEL`` in a cleaned answer compare equal.
    """
    text = _MARKUP.sub("", text.lower())
    return [_normalise(t.rstrip(".,")) for t in _TOKEN.findall(text) if t.rstrip(".,")]


def content_tokens(text: str) -> list[str]:
    """:func:`tokens` without stopwords."""
    return [t for t in tokens(text) if t not in STOPWORDS]


def _numbers(toks: Iterable[str]) -> set[str]:
    return {t for t in toks if _NUMBER.match(t)}


def grounding_score(answer: str, sources: Sequence[str]) -> tuple[float, list[str]]:
    """Fraction of the answer's content words found in ``sources``, plus unsupported numbers.

    An answer with no content words (``"It is."``) scores 1.0.
    """
    source_tokens = set()
    for text in sources:
        source_tokens.update(tokens(text))
    answer_tokens = content_tokens(answer)
    missing_numbers = sorted(_numbers(answer_tokens) - source_tokens)
    if not answer_tokens:
        return 1.0, missing_numbers
    found = sum(1 for t in answer_tokens if t in source_tokens)
    return found / len(answer_tokens), missing_numbers


def question_similarity(a: str, b: str) -> float:
    """Jaccard similarity of the content-word sets of two questions (0..1)."""
    ta, tb = set(content_tokens(a)), set(content_tokens(b))
    if not ta and not tb:
        return 1.0 if a.strip().lower() == b.strip().lower() else 0.0
    return len(ta & tb) / len(ta | tb)


def check_case(
    category: str,
    question: str,
    answer: str,
    chunks: Sequence[Chunk],
    filters: QualityFilters,
    kept_questions: Sequence[tuple[str, str]] = (),
) -> FilterVerdict:
    """Apply length, grounding and near-duplicate checks to one candidate case.

    ``kept_questions`` holds ``(case_id, question)`` pairs already accepted; the first one at or
    above ``max_similarity`` is reported as ``similar_to``. Checks run cheapest first and stop at
    the first failure.
    """
    q, a = question.strip(), answer.strip()
    if len(q) < filters.min_question_chars:
        return FilterVerdict(reason="question_too_short", detail=f"{len(q)} < {filters.min_question_chars} chars")
    if filters.max_question_chars is not None and len(q) > filters.max_question_chars:
        return FilterVerdict(reason="question_too_long", detail=f"{len(q)} > {filters.max_question_chars} chars")
    if len(a) < filters.min_answer_chars:
        return FilterVerdict(reason="answer_too_short", detail=f"{len(a)} < {filters.min_answer_chars} chars")
    if filters.max_answer_chars is not None and len(a) > filters.max_answer_chars:
        return FilterVerdict(reason="answer_too_long", detail=f"{len(a)} > {filters.max_answer_chars} chars")

    grounding: float | None = None
    if category in GROUNDED_CATEGORIES and filters.min_grounding is not None:
        grounding, missing_numbers = grounding_score(a, [c.text for c in chunks])
        grounding = round(grounding, 3)
        if missing_numbers:
            return FilterVerdict(
                reason="ungrounded",
                detail=f"numbers not in source: {', '.join(missing_numbers)}",
                grounding=grounding,
            )
        if grounding < filters.min_grounding:
            return FilterVerdict(
                reason="ungrounded",
                detail=f"grounding {grounding:.2f} < {filters.min_grounding:.2f}",
                grounding=grounding,
            )

    if filters.max_similarity is not None:
        for case_id, other in kept_questions:
            sim = question_similarity(q, other)
            if sim >= filters.max_similarity:
                return FilterVerdict(
                    reason="near_duplicate",
                    detail=f"similarity {sim:.2f} with {case_id}",
                    grounding=grounding,
                    similar_to=case_id,
                )
    return FilterVerdict(grounding=grounding)
