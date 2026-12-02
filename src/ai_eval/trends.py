"""How a suite's results move across stored runs: pass rate, mean score and cost over time."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

from pydantic import BaseModel, Field

from ai_eval.models import EvalRunSummary
from ai_eval.store import RunStore


class TrendPoint(BaseModel):
    """One stored run of the suite, reduced to the numbers worth plotting."""

    run_id: str
    created_at: datetime
    adapter: str
    model: str | None = None
    git_sha: str | None = None
    total: int
    passed: int
    pass_rate: float
    mean_score: float
    cost_usd: float | None = None
    errors: int = 0

    @classmethod
    def from_summary(cls, s: EvalRunSummary) -> TrendPoint:
        m = s.metadata
        cost = m.get("cost_usd")
        return cls(
            run_id=s.run_id,
            created_at=s.created_at,
            adapter=s.adapter,
            model=s.model,
            git_sha=s.git_sha,
            total=s.total,
            passed=s.passed,
            pass_rate=s.pass_rate,
            mean_score=s.mean_score,
            cost_usd=float(cost) if cost is not None else None,
            errors=int(m.get("errors") or 0),
        )


class SuiteTrends(BaseModel):
    """A suite's runs, oldest first, with the change from the first to the latest run."""

    suite_name: str
    points: list[TrendPoint] = Field(default_factory=list)

    @property
    def first(self) -> TrendPoint | None:
        return self.points[0] if self.points else None

    @property
    def latest(self) -> TrendPoint | None:
        return self.points[-1] if self.points else None

    def _change(self, attr: str) -> float | None:
        if len(self.points) < 2:
            return None
        a, b = getattr(self.points[0], attr), getattr(self.points[-1], attr)
        return None if a is None or b is None else round(b - a, 6)

    @property
    def pass_rate_change(self) -> float | None:
        return self._change("pass_rate")

    @property
    def mean_score_change(self) -> float | None:
        return self._change("mean_score")

    @property
    def cost_change(self) -> float | None:
        return self._change("cost_usd")

    @property
    def total_cost(self) -> float | None:
        costs = [p.cost_usd for p in self.points if p.cost_usd is not None]
        return round(sum(costs), 6) if costs else None

    @property
    def best(self) -> TrendPoint | None:
        """The run with the highest pass rate (mean score breaks ties; the later run wins a full tie)."""
        if not self.points:
            return None
        return max(reversed(self.points), key=lambda p: (p.pass_rate, p.mean_score))

    def to_dict(self) -> dict:
        return {
            "suite_name": self.suite_name,
            "runs": [p.model_dump(mode="json") for p in self.points],
            "pass_rate_change": self.pass_rate_change,
            "mean_score_change": self.mean_score_change,
            "cost_change": self.cost_change,
            "total_cost_usd": self.total_cost,
        }


def collect_trends(store: RunStore, suite_name: str, limit: int | None = None) -> SuiteTrends:
    """The suite's stored runs, oldest first; with ``limit``, only the most recent ``limit`` runs."""
    summaries = store.list_suite_runs(suite_name, limit=limit)
    points = [TrendPoint.from_summary(s) for s in reversed(summaries)]
    return SuiteTrends(suite_name=suite_name, points=points)


def resolve_suite_name(ref: str | Path, project_root: Path) -> str:
    """``--suite`` accepts a suite YAML path (its ``name`` is used) or a suite name as stored."""
    from ai_eval.dataset import load_suite

    path = Path(ref)
    path = path if path.is_absolute() else project_root / path
    if path.is_file():
        return load_suite(path, project_root=project_root).name
    if path.suffix in {".yaml", ".yml"}:
        raise ValueError(f"Suite file not found: {path}")
    return str(ref)
