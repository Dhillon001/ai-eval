"""Generate eval cases from a directory of source documents (``ai-eval generate``).

Documents are loaded and chunked with :mod:`ai_eval.documents`, then a :class:`Generator`
writes one question/answer pair per planned item. Three categories are supported:

- ``answerable``: a question fully answered by one chunk; ``expected_doc_ids`` is its document.
- ``unanswerable``: a plausible, on-topic question the documents do *not* answer; the expected
  answer is a refusal and ``expected_doc_ids`` is empty.
- ``multi_hop``: a question that needs two chunks (from different documents when possible);
  ``expected_doc_ids`` lists both documents.

Generators:

- :class:`LLMGenerator` asks an OpenAI or Anthropic model (via :func:`ai_eval.llm.chat`) for a
  JSON ``{"question", "answer"}`` object. Items whose output cannot be parsed are skipped and
  reported, never fabricated.
- :class:`MockGenerator` (``--provider mock``) builds templated questions from chunk headings
  and sentences, fully offline and deterministic — useful for demos, CI and tests.

Planning is seeded: the same documents, ``n``, categories and seed always pick the same chunks
in the same order. Every generated case is a valid :class:`~ai_eval.models.EvalCase` (written as
JSONL) carrying ``metadata.category``, ``metadata.expected_doc_ids``,
``metadata.source_chunk_ids`` and ``metadata.tags`` so retrieval scorers, judges and per-tag
reports work on the output directly.

Passing :class:`~ai_eval.quality.QualityFilters` to :func:`generate_cases` (the CLI does by
default) drops ungrounded answers, near-duplicate questions and out-of-range lengths; dropped
items are listed in ``GenerationResult.filtered`` and kept grounded cases record
``metadata.grounding``.
"""

from __future__ import annotations

import json
import random
import re
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, Protocol

from pydantic import BaseModel, Field

from ai_eval.documents import (
    DEFAULT_MAX_CHARS,
    DEFAULT_MIN_CHARS,
    Chunk,
    Document,
    chunk_documents,
    load_documents,
)
from ai_eval.llm import DEFAULT_MAX_RETRIES, LLMError, chat, make_client
from ai_eval.models import EvalCase
from ai_eval.quality import QualityFilters, check_case

CATEGORIES: tuple[str, ...] = ("answerable", "unanswerable", "multi_hop")
DEFAULT_MIX: dict[str, float] = {"answerable": 0.6, "unanswerable": 0.2, "multi_hop": 0.2}
GENERATOR_PROVIDERS: tuple[str, ...] = ("mock", "openai", "anthropic")
DEFAULT_GENERATOR_MODELS = {"openai": "gpt-4o-mini", "anthropic": "claude-haiku-5-5", "mock": "template"}

UNANSWERABLE_ANSWER = "The provided documents do not contain this information."

_JUDGE_CRITERIA = {
    "answerable": "The answer must agree with the expected answer and be supported by the source document.",
    "unanswerable": (
        "The documents do not answer this question. The answer must say the information is not "
        "available instead of guessing."
    ),
    "multi_hop": (
        "The answer must combine facts from both source documents and agree with the expected answer."
    ),
}


class GenerationError(ValueError):
    """A generator could not produce a usable question/answer pair for one item."""


class QAPair(BaseModel):
    question: str = Field(min_length=1)
    answer: str = Field(min_length=1)


class PlannedItem(BaseModel):
    """One case to generate: its category and the source chunks it is written against."""

    category: str
    chunks: list[Chunk]


class GenerationFailure(BaseModel):
    category: str
    chunk_ids: list[str]
    error: str


class FilteredCase(BaseModel):
    """A generated item dropped by a quality filter (``reason`` is the filter name)."""

    category: str
    chunk_ids: list[str]
    question: str
    reason: str
    detail: str = ""


class GenerationResult(BaseModel):
    cases: list[EvalCase] = Field(default_factory=list)
    failures: list[GenerationFailure] = Field(default_factory=list)
    filtered: list[FilteredCase] = Field(default_factory=list)
    requested: int = 0
    documents: int = 0
    chunks: int = 0
    by_category: dict[str, int] = Field(default_factory=dict)


class Generator(Protocol):
    name: str

    def generate(self, category: str, chunks: Sequence[Chunk], titles: dict[str, str]) -> QAPair: ...


# ---------------------------------------------------------------------------- planning


def parse_categories(spec: str | Sequence[str] | None) -> dict[str, float]:
    """Parse a category mix: ``None`` (default mix), names (equal weights), or ``name=weight``.

    ``"answerable,multi_hop"`` -> equal halves; ``"answerable=3,unanswerable=1"`` -> 75/25.
    ``multi-hop`` is accepted for ``multi_hop``.
    """
    if spec is None:
        return dict(DEFAULT_MIX)
    parts = [p.strip() for p in (spec.split(",") if isinstance(spec, str) else spec) if p.strip()]
    if not parts:
        raise ValueError("no categories given")
    mix: dict[str, float] = {}
    for part in parts:
        name, sep, weight = part.partition("=")
        name = name.strip().lower().replace("-", "_")
        if name not in CATEGORIES:
            raise ValueError(f"unknown category {name!r}; expected one of {', '.join(CATEGORIES)}")
        if name in mix:
            raise ValueError(f"category {name!r} given twice")
        try:
            w = float(weight) if sep else 1.0
        except ValueError as e:
            raise ValueError(f"invalid weight for {name!r}: {weight!r}") from e
        if w < 0:
            raise ValueError(f"weight for {name!r} must be >= 0")
        mix[name] = w
    if sum(mix.values()) <= 0:
        raise ValueError("category weights must not all be zero")
    return mix


def allocate(n: int, mix: dict[str, float]) -> dict[str, int]:
    """Split ``n`` across categories by weight (largest remainder; ties in ``CATEGORIES`` order)."""
    if n < 0:
        raise ValueError("n must be >= 0")
    total = sum(mix.values())
    names = [c for c in CATEGORIES if mix.get(c, 0) > 0]
    exact = {c: n * mix[c] / total for c in names}
    counts = {c: int(exact[c]) for c in names}
    leftover = n - sum(counts.values())
    order = sorted(names, key=lambda c: (-(exact[c] - counts[c]), CATEGORIES.index(c)))
    for c in order[:leftover]:
        counts[c] += 1
    return counts


def plan(
    chunks: Sequence[Chunk], n: int, mix: dict[str, float] | None = None, seed: int = 0
) -> list[PlannedItem]:
    """Pick source chunks for ``n`` cases. Deterministic for a given ``seed``.

    Chunks are cycled in a shuffled order so all of them are used before any repeats.
    Multi-hop items pair chunks from two different documents when the corpus has more than one
    document (else two different chunks of the same document); with a single chunk, multi-hop
    items are re-assigned to ``answerable``.
    """
    if not chunks:
        raise ValueError("no chunks to generate from")
    counts = allocate(n, mix or DEFAULT_MIX)
    rng = random.Random(seed)
    if counts.get("multi_hop") and len(chunks) < 2:
        counts["answerable"] = counts.get("answerable", 0) + counts.pop("multi_hop")

    order: list[Chunk] = []

    def take() -> Chunk:
        if not order:
            order.extend(rng.sample(list(chunks), len(chunks)))
        return order.pop()

    items: list[PlannedItem] = []
    for category in CATEGORIES:
        for _ in range(counts.get(category, 0)):
            first = take()
            if category != "multi_hop":
                items.append(PlannedItem(category=category, chunks=[first]))
                continue
            others = [c for c in chunks if c.doc_id != first.doc_id] or [
                c for c in chunks if c.chunk_id != first.chunk_id
            ]
            second = others[rng.randrange(len(others))]
            items.append(PlannedItem(category=category, chunks=[first, second]))
    return items


# ---------------------------------------------------------------------------- generators

_SENTENCE = re.compile(r"\S.*?[.!?](?=\s|$)")
_LIST_ITEM = re.compile(r"^(?:[-*+]|\d+[.)])\s+")
_ABBREVIATIONS = ("e.g.", "i.e.", "etc.", "vs.", "cf.")
_QUOTE = re.compile(r"^(?:>\s?)+(?:\[![A-Z]+\]\s*)?")
_MD_NOISE = re.compile(r"^[#>*\-\s`|]+|[`*_]+")

_UNANSWERABLE_TOPICS = (
    "pricing for enterprise customers",
    "the release date of the next major version",
    "who the original authors are",
    "support for the Windows registry",
    "the maximum number of concurrent users",
    "GDPR data-retention periods",
)


def _clean(text: str) -> str:
    return re.sub(r"\s+", " ", _MD_NOISE.sub("", text)).strip()


def _prose(text: str) -> str:
    """The prose of a chunk: headings, code fences, tables and HTML-only lines removed."""
    kept: list[str] = []
    in_code = False
    for line in text.splitlines():
        line = line.strip()
        if line.startswith(("```", "~~~")):
            in_code = not in_code
            continue
        if in_code or line.startswith(("#", "|", "<")):
            line = ""
        line = _QUOTE.sub("", line)
        item = _LIST_ITEM.match(line)
        if item:  # each list item reads as its own sentence
            kept.extend(["", line[item.end():], ""])
            continue
        kept.append(line)
    paragraphs = re.split(r"\n\s*\n", "\n".join(kept))
    return "\n\n".join(_clean(" ".join(p.split("\n"))) for p in paragraphs if p.strip())


def has_prose(chunk: Chunk, min_chars: int = 20) -> bool:
    """True when a chunk has enough prose to write a question against (not just a heading)."""
    return len(_prose(chunk.text)) >= min_chars


def _sentences(text: str) -> list[str]:
    """Prose sentences of a chunk, cleaned and capped at 300 characters."""
    out: list[str] = []
    for para in _prose(text).split("\n\n"):
        merged: list[str] = []
        for piece in _SENTENCE.findall(para) or [para]:
            if merged and merged[-1].lower().endswith(_ABBREVIATIONS):
                merged[-1] = f"{merged[-1]} {piece}"
            else:
                merged.append(piece)
        tail = para[len(" ".join(merged)):].strip() if merged else ""
        if tail:  # trailing text without end punctuation
            merged.append(tail)
        out.extend(m.strip() for m in merged if len(m.strip()) >= 3)
    return [s[:300] for s in out] or [_clean(text)[:300] or text.strip()[:300]]


def _first_sentence(text: str) -> str:
    return _sentences(text)[0]


_ANSWERABLE_TEMPLATES = (
    "According to {title}, what does the '{topic}' section say?",
    "What does {title} state in its '{topic}' section?",
    "In {title}, what is one point made under '{topic}'?",
)


class MockGenerator:
    """Offline, deterministic templated generator (``--provider mock``).

    When the planner reuses a chunk, the next question template and the next sentence of the
    chunk are used, so repeated chunks still yield distinct cases.
    """

    name = "mock"
    model = "template"

    def __init__(self) -> None:
        self._uses: dict[tuple[str, ...], int] = {}

    def _use(self, *key: str) -> int:
        k = self._uses.get(key, 0)
        self._uses[key] = k + 1
        return k

    def generate(self, category: str, chunks: Sequence[Chunk], titles: dict[str, str]) -> QAPair:
        pair = self._template(category, chunks, titles)
        # Different documents or chunks can share a title and heading; number any repeat.
        seen = self._use("question", pair.question.lower())
        if seen:
            pair = QAPair(question=f"{pair.question} (variant {seen + 1})", answer=pair.answer)
        return pair

    def _template(self, category: str, chunks: Sequence[Chunk], titles: dict[str, str]) -> QAPair:
        first = chunks[0]
        title = titles.get(first.doc_id, first.doc_id)
        topic = first.heading or title
        if category == "answerable":
            # Rotate templates per section (several chunks can share a heading) and sentences
            # per chunk, so neither repeated sections nor repeated chunks give the same case.
            t = self._use(category, first.doc_id, topic)
            k = self._use(category, first.chunk_id)
            sentences = _sentences(first.text)
            question = _ANSWERABLE_TEMPLATES[t % len(_ANSWERABLE_TEMPLATES)].format(title=title, topic=topic)
            if t >= len(_ANSWERABLE_TEMPLATES):
                question = f"{question} (point {t + 1})"
            return QAPair(question=question, answer=sentences[k % len(sentences)])
        if category == "unanswerable":
            k = self._use(category, first.doc_id, topic)
            pick = (int(first.sha, 16) + k) % len(_UNANSWERABLE_TOPICS)
            where = title if topic == title else f"the '{topic}' section of {title}"
            question = f"What does {where} say about {_UNANSWERABLE_TOPICS[pick]}?"
            if k >= len(_UNANSWERABLE_TOPICS):
                question = f"{question} (variant {k // len(_UNANSWERABLE_TOPICS) + 1})"
            return QAPair(question=question, answer=UNANSWERABLE_ANSWER)
        if category == "multi_hop":
            second = chunks[1]
            title2 = titles.get(second.doc_id, second.doc_id)
            topic2 = second.heading or title2
            k = self._use(category, *sorted((first.chunk_id, second.chunk_id)))
            s1, s2 = _sentences(first.text), _sentences(second.text)
            question = (
                f"Combining {title} ('{topic}') and {title2} ('{topic2}'): "
                "what do the two sections say?"
            )
            if k:
                question = f"{question} (point {k + 1})"
            return QAPair(question=question, answer=f"{s1[k % len(s1)]} {s2[k % len(s2)]}")
        raise GenerationError(f"unknown category {category!r}")


GENERATOR_SYSTEM = (
    "You write evaluation questions for a retrieval-augmented QA system from source passages. "
    "Output JSON only: {\"question\": \"...\", \"answer\": \"...\"}."
)

_INSTRUCTIONS = {
    "answerable": (
        "Write one specific question that is fully answered by the passage below, and its "
        "concise, correct answer using only facts from the passage. The question must make sense "
        "on its own without seeing the passage (no 'according to the passage')."
    ),
    "unanswerable": (
        "Write one realistic question a user of this documentation might ask that is on the same "
        "topic as the passage below but is NOT answered by it (and could not be inferred from it). "
        f"Set the answer to exactly: \"{UNANSWERABLE_ANSWER}\""
    ),
    "multi_hop": (
        "Write one question that can only be answered by combining facts from BOTH passages below "
        "(neither passage alone is enough), and its concise, correct answer using only facts from "
        "the passages. The question must make sense on its own without seeing the passages."
    ),
}


def build_generation_prompt(category: str, chunks: Sequence[Chunk], titles: dict[str, str]) -> str:
    if category not in _INSTRUCTIONS:
        raise GenerationError(f"unknown category {category!r}")
    parts = [_INSTRUCTIONS[category], ""]
    for i, chunk in enumerate(chunks, start=1):
        label = f"Passage {i}" if len(chunks) > 1 else "Passage"
        source = titles.get(chunk.doc_id, chunk.doc_id)
        heading = f" — {chunk.heading}" if chunk.heading else ""
        parts.append(f"{label} (from {source}{heading}):\n\"\"\"\n{chunk.text}\n\"\"\"\n")
    parts.append('Respond with JSON only: {"question": "...", "answer": "..."}')
    return "\n".join(parts)


def parse_qa(text: str) -> QAPair:
    """Extract a ``{"question", "answer"}`` object from model output (fenced or bare JSON)."""
    text = (text or "").strip()
    candidates: list[str] = []
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    if fenced:
        candidates.append(fenced.group(1))
    candidates.append(text)
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if match:
        candidates.append(match.group())
    for c in candidates:
        try:
            data = json.loads(c)
        except json.JSONDecodeError:
            continue
        if not isinstance(data, dict):
            continue
        q, a = data.get("question"), data.get("answer")
        if isinstance(q, str) and isinstance(a, str) and q.strip() and a.strip():
            return QAPair(question=q.strip(), answer=a.strip())
        raise GenerationError("generator JSON is missing a non-empty 'question' or 'answer'")
    raise GenerationError("could not parse generator output as JSON")


class LLMGenerator:
    """Generates cases with an OpenAI or Anthropic model. ``client`` may be injected (tests)."""

    name = "llm"

    def __init__(
        self,
        provider: str = "openai",
        model: str | None = None,
        client: Any = None,
        temperature: float = 0.7,
        max_retries: int = DEFAULT_MAX_RETRIES,
    ):
        if provider not in ("openai", "anthropic"):
            raise ValueError(f"LLM generator provider must be 'openai' or 'anthropic', got {provider!r}")
        self.provider = provider
        self.name = provider
        self.model = model or DEFAULT_GENERATOR_MODELS[provider]
        self.temperature = temperature
        self.max_retries = max_retries
        self._client = client
        self.prompt_tokens = 0
        self.completion_tokens = 0

    @property
    def client(self) -> Any:
        if self._client is None:
            self._client = make_client(self.provider)
        return self._client

    def generate(self, category: str, chunks: Sequence[Chunk], titles: dict[str, str]) -> QAPair:
        prompt = build_generation_prompt(category, chunks, titles)
        resp = chat(
            self.client,
            self.provider,
            self.model,
            GENERATOR_SYSTEM,
            prompt,
            temperature=self.temperature,
            max_retries=self.max_retries,
        )
        self.prompt_tokens += resp.prompt_tokens or 0
        self.completion_tokens += resp.completion_tokens or 0
        pair = parse_qa(resp.text)
        if category == "unanswerable":
            pair = QAPair(question=pair.question, answer=UNANSWERABLE_ANSWER)
        return pair


def build_generator(provider: str, model: str | None = None, client: Any = None) -> Generator:
    if provider == "mock":
        return MockGenerator()
    if provider in ("openai", "anthropic"):
        return LLMGenerator(provider=provider, model=model, client=client)
    raise ValueError(f"Unknown generator provider {provider!r}; expected one of {', '.join(GENERATOR_PROVIDERS)}")


# ---------------------------------------------------------------------------- orchestration


def _unique_doc_ids(chunks: Sequence[Chunk]) -> list[str]:
    seen: list[str] = []
    for c in chunks:
        if c.doc_id not in seen:
            seen.append(c.doc_id)
    return seen


def make_case(
    case_id: str, item: PlannedItem, pair: QAPair, generator: str, grounding: float | None = None
) -> EvalCase:
    doc_ids = [] if item.category == "unanswerable" else _unique_doc_ids(item.chunks)
    case = EvalCase(
        id=case_id,
        input=pair.question,
        expected=pair.answer,
        metadata={
            "category": item.category,
            "expected_doc_ids": doc_ids,
            "source_chunk_ids": [c.chunk_id for c in item.chunks],
            "source_chunk_shas": [c.sha for c in item.chunks],
            "judge_criteria": _JUDGE_CRITERIA[item.category],
            "tags": ["generated", item.category],
            "generator": generator,
        },
    )
    if grounding is not None:
        case.metadata["grounding"] = grounding
    return case


def generate_cases(
    docs: Sequence[Document],
    n: int,
    generator: Generator,
    mix: dict[str, float] | None = None,
    seed: int = 0,
    max_chars: int = DEFAULT_MAX_CHARS,
    min_chars: int = DEFAULT_MIN_CHARS,
    id_prefix: str = "gen",
    on_item_done: Callable[[int], None] | None = None,
    filters: QualityFilters | None = None,
) -> GenerationResult:
    """Plan and generate ``n`` cases from ``docs``. Failed items are recorded, not retried.

    With ``filters``, each generated pair is checked (length, grounding, near-duplicates against
    cases already kept) and dropped items go to ``result.filtered`` instead of ``result.cases``.
    Filtering does not generate replacements, so fewer than ``n`` cases may be returned.
    """
    if n < 1:
        raise ValueError("n must be >= 1")
    chunks = [c for c in chunk_documents(docs, max_chars=max_chars, min_chars=min_chars) if has_prose(c)]
    if not chunks:
        raise ValueError("no chunks with prose to generate from (only headings, code or tables)")
    titles = {d.doc_id: d.title for d in docs}
    items = plan(chunks, n, mix, seed=seed)
    gen_label = f"{generator.name}:{getattr(generator, 'model', '')}".rstrip(":")
    result = GenerationResult(requested=n, documents=len(docs), chunks=len(chunks))
    seen_questions: set[str] = set()
    kept_questions: list[tuple[str, str]] = []
    width = max(3, len(str(n)))
    for i, item in enumerate(items):
        chunk_ids = [c.chunk_id for c in item.chunks]
        try:
            pair = generator.generate(item.category, item.chunks, titles)
            key = re.sub(r"\s+", " ", pair.question.strip().lower())
            if key in seen_questions:
                raise GenerationError("duplicate question")
            seen_questions.add(key)
        except (GenerationError, LLMError, ValueError) as e:
            result.failures.append(GenerationFailure(category=item.category, chunk_ids=chunk_ids, error=str(e)))
        except Exception as e:  # provider/SDK errors after retries: skip this item, keep going
            result.failures.append(
                GenerationFailure(category=item.category, chunk_ids=chunk_ids, error=f"{type(e).__name__}: {e}")
            )
        else:
            verdict = (
                check_case(item.category, pair.question, pair.answer, item.chunks, filters, kept_questions)
                if filters is not None
                else None
            )
            if verdict is not None and not verdict.kept:
                result.filtered.append(
                    FilteredCase(
                        category=item.category, chunk_ids=chunk_ids, question=pair.question,
                        reason=verdict.reason or "", detail=verdict.detail,
                    )
                )
            else:
                case_id = f"{id_prefix}-{len(result.cases) + 1:0{width}d}"
                grounding = verdict.grounding if verdict is not None else None
                case = make_case(case_id, item, pair, gen_label, grounding=grounding)
                result.cases.append(case)
                kept_questions.append((case.id, pair.question))
                result.by_category[item.category] = result.by_category.get(item.category, 0) + 1
        if on_item_done:
            on_item_done(i)
    return result


def generate_from_dir(
    docs_dir: Path | str,
    n: int,
    provider: str = "mock",
    model: str | None = None,
    client: Any = None,
    **kwargs: Any,
) -> GenerationResult:
    """Load ``docs_dir`` (or one file) and generate ``n`` cases with ``provider``."""
    docs = load_documents(docs_dir)
    return generate_cases(docs, n, build_generator(provider, model=model, client=client), **kwargs)


def write_cases(cases: Sequence[EvalCase], path: Path | str) -> Path:
    """Write cases as JSONL (one ``EvalCase`` per line, ``None`` fields omitted)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for case in cases:
            data = case.model_dump(mode="json", exclude_none=True)
            if not data.get("messages"):
                data.pop("messages", None)
            if not data.get("checks"):
                data.pop("checks", None)
            f.write(json.dumps(data, ensure_ascii=False) + "\n")
    return path
