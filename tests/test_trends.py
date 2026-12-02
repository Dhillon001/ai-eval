from __future__ import annotations

import json
import shutil
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from typer.testing import CliRunner

from ai_eval.cli import app
from ai_eval.models import EvalRunSummary
from ai_eval.report import _trend_chart, write_trends_report
from ai_eval.store import RunStore
from ai_eval.trends import SuiteTrends, TrendPoint, collect_trends, resolve_suite_name

ROOT = Path(__file__).resolve().parents[1]


def test_trends_cli_smoke(tmp_path, monkeypatch):
    shutil.copytree(ROOT / "configs", tmp_path / "configs")
    shutil.copytree(ROOT / "datasets", tmp_path / "datasets")
    monkeypatch.chdir(tmp_path)
    runner = CliRunner()
    for _ in range(2):
        res = runner.invoke(app, ["run", "--suite", "configs/example_suite.yaml", "--adapter", "mock"])
        assert res.exit_code == 0, res.output

    res = runner.invoke(app, ["trends", "--suite", "configs/example_suite.yaml", "--json"])
    assert res.exit_code == 0, res.output
    data = json.loads(res.output)
    assert data["suite_name"] == "example-chat-v1"
    assert len(data["runs"]) == 2
    assert data["pass_rate_change"] == 0.0
    html = Path(data["report"]).read_text(encoding="utf-8")
    assert "<svg" in html and "example-chat-v1" in html

    res = runner.invoke(app, ["trends", "--suite", "no-such-suite"])
    assert res.exit_code == 1


# --- helpers ---------------------------------------------------------------------------------

T0 = datetime(2026, 11, 1, 12, 0, tzinfo=timezone.utc)


def _summary(
    run_id: str,
    day: int,
    passed: int,
    total: int = 4,
    mean_score: float | None = None,
    suite: str = "trend-suite",
    cost: float | None = None,
    errors: int | None = None,
    model: str | None = "m-1",
    git_sha: str | None = None,
) -> EvalRunSummary:
    metadata: dict = {}
    if cost is not None:
        metadata["cost_usd"] = cost
    if errors is not None:
        metadata["errors"] = errors
    return EvalRunSummary(
        run_id=run_id,
        suite_name=suite,
        created_at=T0 + timedelta(days=day),
        adapter="mock",
        model=model,
        config_hash="h",
        git_sha=git_sha,
        total=total,
        passed=passed,
        pass_rate=passed / total,
        mean_score=mean_score if mean_score is not None else passed / total,
        metadata=metadata,
    )


def _store(tmp_path: Path, *summaries: EvalRunSummary) -> RunStore:
    store = RunStore.default(tmp_path)
    for s in summaries:
        store.save_run(s, [], [])
    return store


def _points(*summaries: EvalRunSummary) -> SuiteTrends:
    return SuiteTrends(suite_name="trend-suite", points=[TrendPoint.from_summary(s) for s in summaries])


# --- store ---------------------------------------------------------------------------------


def test_list_suite_runs_filters_by_suite_newest_first_and_limits(tmp_path):
    store = _store(
        tmp_path,
        _summary("r2", 2, 3),
        _summary("r1", 1, 2),
        _summary("other", 5, 4, suite="other-suite"),
        _summary("r3", 3, 4),
    )
    assert [s.run_id for s in store.list_suite_runs("trend-suite")] == ["r3", "r2", "r1"]
    assert [s.run_id for s in store.list_suite_runs("trend-suite", limit=2)] == ["r3", "r2"]
    assert store.list_suite_runs("missing") == []
    assert store.suite_names() == ["other-suite", "trend-suite"]


def test_suite_names_empty_store(tmp_path):
    assert RunStore.default(tmp_path).suite_names() == []


# --- model ---------------------------------------------------------------------------------


def test_trend_point_from_summary_reads_cost_and_errors_from_metadata():
    p = TrendPoint.from_summary(_summary("r1", 0, 3, cost=0.0125, errors=2, git_sha="abc"))
    assert (p.run_id, p.passed, p.total, p.pass_rate) == ("r1", 3, 4, 0.75)
    assert p.cost_usd == pytest.approx(0.0125)
    assert p.errors == 2
    assert p.git_sha == "abc"

    bare = TrendPoint.from_summary(_summary("r2", 0, 3))
    assert bare.cost_usd is None
    assert bare.errors == 0


def test_suite_trends_changes_totals_and_best():
    t = _points(
        _summary("a", 0, 2, mean_score=0.5, cost=0.01),
        _summary("b", 1, 4, mean_score=0.9, cost=0.02),
        _summary("c", 2, 3, mean_score=0.8, cost=0.015),
    )
    assert t.first.run_id == "a" and t.latest.run_id == "c"
    assert t.pass_rate_change == pytest.approx(0.25)
    assert t.mean_score_change == pytest.approx(0.3)
    assert t.cost_change == pytest.approx(0.005)
    assert t.total_cost == pytest.approx(0.045)
    assert t.best.run_id == "b"


def test_suite_trends_best_tie_prefers_later_run_and_score_breaks_ties():
    t = _points(_summary("a", 0, 4, mean_score=0.9), _summary("b", 1, 4, mean_score=0.9))
    assert t.best.run_id == "b"
    t = _points(_summary("a", 0, 4, mean_score=0.95), _summary("b", 1, 4, mean_score=0.9))
    assert t.best.run_id == "a"


def test_suite_trends_single_and_empty():
    one = _points(_summary("a", 0, 2))
    assert one.pass_rate_change is None and one.mean_score_change is None and one.cost_change is None
    assert one.total_cost is None
    assert one.best.run_id == "a"

    empty = SuiteTrends(suite_name="x")
    assert empty.first is None and empty.latest is None and empty.best is None
    assert empty.to_dict()["runs"] == []


def test_cost_change_is_none_when_an_endpoint_is_unpriced():
    t = _points(_summary("a", 0, 2), _summary("b", 1, 3, cost=0.02))
    assert t.cost_change is None
    assert t.total_cost == pytest.approx(0.02)


def test_to_dict_is_json_serialisable():
    t = _points(_summary("a", 0, 2, cost=0.01), _summary("b", 1, 3, cost=0.01))
    data = json.loads(json.dumps(t.to_dict()))
    assert [r["run_id"] for r in data["runs"]] == ["a", "b"]
    assert data["cost_change"] == 0.0
    assert data["total_cost_usd"] == pytest.approx(0.02)
    assert data["runs"][0]["created_at"].startswith("2026-11-01T12:00:00")


# --- collect / resolve ---------------------------------------------------------------------


def test_collect_trends_is_oldest_first_and_limit_keeps_most_recent(tmp_path):
    store = _store(tmp_path, _summary("r3", 3, 4), _summary("r1", 1, 1), _summary("r2", 2, 2))
    assert [p.run_id for p in collect_trends(store, "trend-suite").points] == ["r1", "r2", "r3"]
    assert [p.run_id for p in collect_trends(store, "trend-suite", limit=2).points] == ["r2", "r3"]
    assert collect_trends(store, "nope").points == []


def test_resolve_suite_name_from_yaml_name_or_missing_file(tmp_path):
    assert resolve_suite_name("configs/example_suite.yaml", ROOT) == "example-chat-v1"
    assert resolve_suite_name(ROOT / "configs" / "example_suite.yaml", tmp_path) == "example-chat-v1"
    assert resolve_suite_name("some-stored-suite", tmp_path) == "some-stored-suite"
    with pytest.raises(ValueError, match="Suite file not found"):
        resolve_suite_name("configs/missing.yaml", tmp_path)


# --- HTML report ---------------------------------------------------------------------------


def test_trends_report_has_cards_charts_and_rows_newest_first(tmp_path):
    t = _points(
        _summary("run-old", 0, 2, cost=0.01, git_sha="0123456789abcdef"),
        _summary("run-new", 1, 1, cost=0.02),
    )
    html = write_trends_report(t, tmp_path / "out" / "trends.html").read_text(encoding="utf-8")
    assert html.count("<svg") == 3
    assert "Latest pass rate" in html and "25.0%" in html
    assert "−25.0%" in html and "class='down'" in html  # pass rate dropped
    assert "Best pass rate" in html and "run run-old" in html
    assert html.index("run-new") < html.index("<code>run-old</code>")
    assert "0123456789" in html and "0123456789a" not in html
    assert "<tr class='fail'>" in html


def test_trends_report_escapes_suite_and_model_names(tmp_path):
    s = _summary("r1", 0, 2, suite="<b>suite</b>", model="<script>x</script>")
    t = SuiteTrends(suite_name="<b>suite</b>", points=[TrendPoint.from_summary(s)])
    html = write_trends_report(t, tmp_path / "t.html").read_text(encoding="utf-8")
    assert "<script>x</script>" not in html and "&lt;script&gt;" in html
    assert "<b>suite</b>" not in html


def test_trends_report_without_runs_or_cost(tmp_path):
    html = write_trends_report(SuiteTrends(suite_name="s"), tmp_path / "e.html").read_text(encoding="utf-8")
    assert "No stored runs" in html and "<svg" not in html

    t = _points(_summary("a", 0, 2), _summary("b", 1, 3))
    html = write_trends_report(t, tmp_path / "nc.html").read_text(encoding="utf-8")
    assert html.count("<svg") == 2
    assert "No data." in html and "no priced model" in html


def test_trend_chart_breaks_line_at_missing_values():
    labels = ["d1", "d2", "d3", "d4", "d5"]
    svg = _trend_chart("Cost", [0.1, 0.2, None, 0.3, 0.4], labels, ".2f")
    assert svg.count("<polyline") == 2
    assert svg.count("<circle") == 4
    # A lone point between gaps gets a dot but no line.
    svg = _trend_chart("Cost", [0.1, None, 0.3], labels[:3], ".2f")
    assert svg.count("<polyline") == 0 and svg.count("<circle") == 2


def test_trend_chart_single_point_is_centred():
    svg = _trend_chart("Pass rate", [0.5], ["only"], ".0%", y_max=1.0)
    assert "cx='340.0'" in svg  # midway between left=56 and 640-16
    assert svg.count("only") >= 1 and "<polyline" not in svg


# --- CLI -----------------------------------------------------------------------------------


def test_trends_cli_table_shows_changes_and_cost(tmp_path, monkeypatch):
    _store(
        tmp_path,
        _summary("run-a", 0, 2, cost=0.01),
        _summary("run-b", 1, 4, cost=0.03),
    )
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("COLUMNS", "200")
    res = CliRunner().invoke(app, ["trends", "--suite", "trend-suite"])
    assert res.exit_code == 0, res.output
    out = res.output
    assert "run-a" in out and "run-b" in out
    assert out.index("run-a") < out.index("run-b")  # oldest first
    assert "(+50.0%)" in out
    assert "Since first run: pass rate (+50.0%)" in out
    assert "cost (+$0.0200)" in out
    assert "Total cost across these runs: $0.0400" in out
    assert (tmp_path / ".ai-eval" / "reports" / "trends-trend-suite.html").is_file()


def test_trends_cli_limit_and_custom_out(tmp_path, monkeypatch):
    _store(tmp_path, _summary("r1", 1, 1), _summary("r2", 2, 2), _summary("r3", 3, 3))
    monkeypatch.chdir(tmp_path)
    res = CliRunner().invoke(
        app, ["trends", "--suite", "trend-suite", "--limit", "2", "--out", "custom/t.html", "--json"]
    )
    assert res.exit_code == 0, res.output
    data = json.loads(res.output)
    assert [r["run_id"] for r in data["runs"]] == ["r2", "r3"]
    assert data["pass_rate_change"] == pytest.approx(0.25)
    assert Path(data["report"]) == tmp_path / "custom" / "t.html"
    assert (tmp_path / "custom" / "t.html").is_file()


def test_trends_cli_slugifies_report_name(tmp_path, monkeypatch):
    _store(tmp_path, _summary("r1", 1, 1, suite="My Suite/v2"))
    monkeypatch.chdir(tmp_path)
    res = CliRunner().invoke(app, ["trends", "--suite", "My Suite/v2", "--json"])
    assert res.exit_code == 0, res.output
    assert Path(json.loads(res.output)["report"]).name == "trends-My-Suite-v2.html"


def test_trends_cli_unknown_suite_lists_known_suites(tmp_path, monkeypatch):
    _store(tmp_path, _summary("r1", 1, 1))
    monkeypatch.chdir(tmp_path)
    res = CliRunner().invoke(app, ["trends", "--suite", "nope"])
    assert res.exit_code == 1
    assert "No stored runs" in res.output and "trend-suite" in res.output


def test_trends_cli_missing_suite_file_is_a_usage_error(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    res = CliRunner().invoke(app, ["trends", "--suite", "configs/missing.yaml"])
    assert res.exit_code == 2


def test_trends_cli_rejects_non_positive_limit(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    res = CliRunner().invoke(app, ["trends", "--suite", "x", "--limit", "0"])
    assert res.exit_code == 2
