from __future__ import annotations

import html
import json
from pathlib import Path

from ai_eval.calibrate import CalibrationItem, CalibrationResult, ConfusionMatrix
from ai_eval.models import CaseOutcome, EvalCase, EvalRunSummary, RunExport, ScoreResult
from ai_eval.stats import ConfidenceInterval, compare_significance, mean_score_ci, pass_rate_ci
from ai_eval.store import RunStore
from ai_eval.trends import SuiteTrends, TrendPoint


_BASE_CSS = """\
    body { font-family: system-ui, sans-serif; margin: 1.5rem; }
    table { border-collapse: collapse; width: 100%; }
    th, td { border: 1px solid #ccc; padding: 0.5rem; vertical-align: top; }
    tr.fail { background: #fff0f0; }
    tr.pass { background: #f6fff6; }
    details.case { border: 1px solid #ccc; border-left-width: 6px; border-radius: 6px; margin: 0.5rem 0; }
    details.case.pass { border-left-color: #2a2; }
    details.case.fail { border-left-color: #d33; }
    details.case.error { border-left-color: #a0a; }
    details.case > summary { cursor: pointer; padding: 0.5rem 0.75rem; }
    details.case .body { padding: 0 0.75rem 0.75rem; }
    .status { font-weight: 600; text-transform: uppercase; font-size: 0.8rem; }
    .mean, .lat { color: #555; font-size: 0.85rem; margin-left: 0.5rem; }
    .badge { font-size: 0.75rem; border-radius: 4px; padding: 0.1rem 0.4rem; margin-left: 0.25rem; }
    .badge.pass { background: #e3f6e3; }
    .badge.fail { background: #fbe0e0; }
    .badge.flaky { background: #fff1c2; color: #7a5a00; font-weight: 600; }
    .badge.samples { background: #eef0f4; color: #444; }
    .ci { color: #666; font-size: 0.8rem; white-space: nowrap; }
    .field { margin: 0.5rem 0; }
    .flabel { font-size: 0.8rem; color: #555; text-transform: uppercase; }
    .field pre { background: #f7f7f7; padding: 0.4rem; border-radius: 4px; }
    table.scores { margin: 0.5rem 0; }
    .reason { margin-bottom: 0.25rem; }
    pre { white-space: pre-wrap; margin: 0; }
    .cards { display: flex; flex-wrap: wrap; gap: 0.75rem; margin: 1rem 0 1.5rem; }
    .card { border: 1px solid #ccc; border-radius: 8px; padding: 0.75rem 1rem; min-width: 10rem; }
    .card .label { font-size: 0.8rem; color: #555; text-transform: uppercase; letter-spacing: 0.03em; }
    .card .value { font-size: 1.6rem; font-weight: 600; margin: 0.2rem 0; }
    .card .sub { font-size: 0.8rem; color: #666; }
    .card.bad { border-color: #d33; background: #fff0f0; }
    .card.warn { border-color: #d9a400; background: #fffbea; }
    table.tags { width: auto; margin-bottom: 1.5rem; }
"""


def _case_score(o: CaseOutcome) -> float:
    if not o.scores:
        return 1.0 if o.run.error is None else 0.0
    return sum(s.score for s in o.scores) / len(o.scores)


def _scorer_means(outcomes: list[CaseOutcome]) -> dict[str, float]:
    buckets: dict[str, list[float]] = {}
    for o in outcomes:
        for s in o.scores:
            buckets.setdefault(s.scorer, []).append(s.score)
    return {k: sum(v) / len(v) for k, v in buckets.items()}


def _tag_pass_rates(outcomes: list[CaseOutcome], cases: dict[str, EvalCase]) -> dict[str, float]:
    buckets: dict[str, list[bool]] = {}
    for o in outcomes:
        case = cases.get(o.case_id)
        tags = (case.metadata.get("tags") if case else None) or ["untagged"]
        for t in tags:
            buckets.setdefault(str(t), []).append(o.passed)
    return {t: sum(v) / len(v) for t, v in sorted(buckets.items())}


def _tag_stats(outcomes: list[CaseOutcome], cases: dict[str, EvalCase]) -> list[dict]:
    """Per-tag counts, pass rate and mean score; cases without tags fall under ``untagged``."""
    buckets: dict[str, list[CaseOutcome]] = {}
    for o in outcomes:
        case = cases.get(o.case_id)
        tags = (case.metadata.get("tags") if case else None) or ["untagged"]
        for t in tags:
            buckets.setdefault(str(t), []).append(o)
    rows = []
    for tag, group in sorted(buckets.items()):
        passed = sum(1 for o in group if o.passed)
        rows.append(
            {
                "tag": tag,
                "total": len(group),
                "passed": passed,
                "pass_rate": passed / len(group),
                "mean_score": sum(_case_score(o) for o in group) / len(group),
                "errors": sum(1 for o in group if o.run.error),
            }
        )
    return rows


def _pct_ci(ci: ConfidenceInterval) -> str:
    return f"{ci.level:.0%} CI {ci.low:.1%}–{ci.high:.1%}"


def _score_ci(ci: ConfidenceInterval) -> str:
    return f"{ci.level:.0%} CI {ci.low:.3f}–{ci.high:.3f}"


def _flaky_badge(o: CaseOutcome) -> str:
    """``flaky k/n`` when repeated samples disagree, ``k/n samples`` for other repeated cases,
    nothing for single-sample cases."""
    if o.repeats <= 1:
        return ""
    k, n = o.passed_samples, o.repeats
    if o.flaky:
        return (
            f"<span class='badge flaky' title='samples disagree across repeats'>"
            f"flaky {k}/{n}</span>"
        )
    return f"<span class='badge samples'>{k}/{n} samples</span>"


def _summary_cards(summary: EvalRunSummary, outcomes: list[CaseOutcome]) -> str:
    m = summary.metadata
    cost = m.get("cost_usd")
    pr_ci, ms_ci = pass_rate_ci(outcomes), mean_score_ci(outcomes)
    cards = [
        (
            "Pass rate",
            f"{summary.pass_rate:.1%}",
            f"{summary.passed}/{summary.total} cases" + (f" · {_pct_ci(pr_ci)}" if outcomes else ""),
        ),
        (
            "Mean score",
            f"{summary.mean_score:.3f}",
            _score_ci(ms_ci) if outcomes else "across all scorers",
        ),
        ("Errors", str(m.get("errors", 0)), "adapter or scorer errors"),
        (
            "Latency p50 / p95",
            f"{m.get('latency_ms_p50', 0):.0f} / {m.get('latency_ms_p95', 0):.0f} ms",
            "per case",
        ),
        (
            "Cost",
            f"${cost:.4f}" if cost is not None else "n/a",
            (
                f"system ${m.get('cost_usd_system') or 0:.4f} + judge ${m.get('cost_usd_judge') or 0:.4f}"
                if cost is not None
                else "no priced model"
            ),
        ),
    ]
    repeats = max((o.repeats for o in outcomes), default=1)
    if repeats > 1:
        n_flaky = sum(1 for o in outcomes if o.flaky)
        cards.append(("Flaky cases", str(n_flaky), f"mixed outcomes across up to {repeats} repeats"))
    out = []
    for label, value, sub in cards:
        cls = " bad" if label == "Errors" and m.get("errors") else ""
        if label == "Flaky cases" and value != "0":
            cls = " warn"
        out.append(
            f"<div class='card{cls}'><div class='label'>{html.escape(label)}</div>"
            f"<div class='value'>{html.escape(value)}</div><div class='sub'>{html.escape(sub)}</div></div>"
        )
    return f"<section class='cards'>{''.join(out)}</section>"


def _tag_table(outcomes: list[CaseOutcome], cases: dict[str, EvalCase]) -> str:
    rows = "".join(
        f"<tr><td>{html.escape(r['tag'])}</td><td>{r['passed']}/{r['total']}</td>"
        f"<td>{r['pass_rate']:.1%}</td><td>{r['mean_score']:.3f}</td><td>{r['errors']}</td></tr>"
        for r in _tag_stats(outcomes, cases)
    )
    return (
        "<h2>By tag</h2><table class='tags'><thead><tr><th>Tag</th><th>Passed</th><th>Pass rate</th>"
        f"<th>Mean score</th><th>Errors</th></tr></thead><tbody>{rows}</tbody></table>"
    )


def compare_runs(
    baseline: EvalRunSummary,
    candidate: EvalRunSummary,
    baseline_outcomes: list[CaseOutcome],
    candidate_outcomes: list[CaseOutcome],
    baseline_cases: dict[str, EvalCase] | None = None,
    candidate_cases: dict[str, EvalCase] | None = None,
    score_drop_threshold: float = 0.1,
) -> dict:
    """Diff two runs. A regression is a case that flipped pass->fail, or (still passing/failing)
    whose mean score dropped by more than `score_drop_threshold`. ``significance`` holds a McNemar
    test on pass/fail flips and paired-bootstrap CIs and p-values for the pass-rate and mean-score
    deltas (see ``ai_eval.stats.compare_significance``)."""
    b_map = {o.case_id: o for o in baseline_outcomes}
    c_map = {o.case_id: o for o in candidate_outcomes}

    regressions: list[str] = []
    improvements: list[str] = []
    score_drops: list[dict] = []
    for cid in sorted(set(b_map) & set(c_map)):
        b, c = b_map[cid], c_map[cid]
        if b.passed and not c.passed:
            regressions.append(cid)
        elif not b.passed and c.passed:
            improvements.append(cid)
        else:
            delta = _case_score(c) - _case_score(b)
            if delta < -score_drop_threshold:
                score_drops.append({"case_id": cid, "delta": round(delta, 4)})

    b_means, c_means = _scorer_means(baseline_outcomes), _scorer_means(candidate_outcomes)
    scorer_deltas = {
        k: round(c_means.get(k, 0.0) - b_means.get(k, 0.0), 4) for k in sorted(set(b_means) | set(c_means))
    }

    result = {
        "baseline_run_id": baseline.run_id,
        "candidate_run_id": candidate.run_id,
        "baseline_pass_rate": baseline.pass_rate,
        "candidate_pass_rate": candidate.pass_rate,
        "pass_rate_delta": candidate.pass_rate - baseline.pass_rate,
        "mean_score_delta": candidate.mean_score - baseline.mean_score,
        "regressions": regressions,
        "score_drops": score_drops,
        "improvements": improvements,
        "missing_in_candidate": sorted(set(b_map) - set(c_map)),
        "new_in_candidate": sorted(set(c_map) - set(b_map)),
        "scorer_mean_deltas": scorer_deltas,
        # Paired tests over the cases present in both runs: is the change more than noise?
        "significance": compare_significance(baseline_outcomes, candidate_outcomes).model_dump(),
    }
    if baseline_cases is not None and candidate_cases is not None:
        b_tags = _tag_pass_rates(baseline_outcomes, baseline_cases)
        c_tags = _tag_pass_rates(candidate_outcomes, candidate_cases)
        result["tag_pass_rate_deltas"] = {
            t: round(c_tags.get(t, 0.0) - b_tags.get(t, 0.0), 4) for t in sorted(set(b_tags) | set(c_tags))
        }
    return result


def regression_gate(
    diff: dict,
    *,
    fail_on_score_drop: bool = False,
    alpha: float | None = None,
    min_effect: float | None = None,
) -> dict:
    """Decide whether a ``compare_runs`` diff should fail a CI gate.

    Without ``alpha`` / ``min_effect`` any regression (and, with ``fail_on_score_drop``, any
    per-case score drop) fails. With them, regressions and score drops still trigger the check,
    but the gate only fails when the run-level change is a real, large-enough drop:

    - ``alpha``: the paired test must be significant (``p < alpha``) — McNemar for pass/fail
      flips, paired bootstrap for the mean-score delta.
    - ``min_effect``: the net drop must be at least this big — pass rate (as a fraction) for
      regressions, mean score for score drops.

    Both also require the net change to point the wrong way, so a few regressions outweighed by
    improvements never fail. Returns ``{"failed", "reasons", "ignored", "alpha", "min_effect",
    "fail_on_score_drop"}``; ``ignored`` explains triggers that were waived as noise or too small.
    """
    if alpha is not None and not 0.0 < alpha <= 1.0:
        raise ValueError(f"alpha must be in (0, 1], got {alpha}")
    if min_effect is not None and min_effect < 0:
        raise ValueError(f"min_effect must be >= 0, got {min_effect}")
    strict = alpha is None and min_effect is None
    sig = diff.get("significance") or {}
    reasons: list[str] = []
    ignored: list[str] = []

    def check(what: str, count: int, p_value: float | None, delta: dict | None) -> None:
        if strict:
            reasons.append(f"{count} {what}")
            return
        estimate = delta["estimate"] if delta else 0.0
        why: list[str] = []
        if estimate >= 0:
            why.append(f"net delta {estimate:+.3f} is not a drop")
        if alpha is not None and (p_value is None or p_value >= alpha):
            why.append(f"p={p_value if p_value is not None else 1.0:.3g} >= alpha {alpha:g}")
        if min_effect is not None and -estimate < min_effect - 1e-9:
            why.append(f"drop {max(-estimate, 0.0):.3f} < min effect {min_effect:g}")
        p_txt = f", p={p_value:.3g}" if p_value is not None else ""
        if why:
            ignored.append(f"{count} {what} ({'; '.join(why)})")
        else:
            reasons.append(f"{count} {what} (net delta {estimate:+.3f}{p_txt})")

    if diff.get("regressions"):
        check(
            "regression(s)", len(diff["regressions"]),
            (sig.get("mcnemar") or {}).get("p_value"), sig.get("pass_rate_delta"),
        )
    if fail_on_score_drop and diff.get("score_drops"):
        score = sig.get("score_delta")
        check("score drop(s)", len(diff["score_drops"]), score["p_value"] if score else None, score)
    return {
        "failed": bool(reasons),
        "reasons": reasons,
        "ignored": ignored,
        "alpha": alpha,
        "min_effect": min_effect,
        "fail_on_score_drop": fail_on_score_drop,
    }


def _order_failures_first(outcomes: list[CaseOutcome]) -> list[CaseOutcome]:
    """Errors first, then other failures (lowest score first), then passes in original order."""
    def key(o: CaseOutcome) -> tuple:
        if o.passed:
            return (2, 0.0)
        return (0 if o.run.error else 1, _case_score(o))

    return sorted(outcomes, key=key)


def _judge_reason(s: ScoreResult) -> str | None:
    parsed = s.details.get("parsed")
    if isinstance(parsed, dict) and parsed.get("reason"):
        return str(parsed["reason"])
    return None


def _pre(label: str, text: str | None) -> str:
    if not text:
        return ""
    return f"<div class='field'><div class='flabel'>{html.escape(label)}</div><pre>{html.escape(text)}</pre></div>"


def _score_table(scores: list[ScoreResult]) -> str:
    if not scores:
        return ""
    rows = []
    for s in scores:
        reason = _judge_reason(s)
        extra = {k: v for k, v in s.details.items() if k not in ("raw", "parsed")}
        detail_bits = []
        if reason:
            detail_bits.append(f"<div class='reason'><b>Judge:</b> {html.escape(reason)}</div>")
        if extra:
            detail_bits.append(f"<pre>{html.escape(json.dumps(extra, indent=2, default=str))}</pre>")
        rows.append(
            f"<tr class='{'pass' if s.passed else 'fail'}'><td>{html.escape(s.scorer)}</td>"
            f"<td>{'pass' if s.passed else 'fail'}</td><td>{s.score:.2f}</td>"
            f"<td>{''.join(detail_bits)}</td></tr>"
        )
    return (
        "<table class='scores'><thead><tr><th>Scorer</th><th>Result</th><th>Score</th>"
        f"<th>Details</th></tr></thead><tbody>{''.join(rows)}</tbody></table>"
    )


def _case_details(outcome: CaseOutcome, case: EvalCase | None) -> str:
    status = "error" if outcome.run.error else ("pass" if outcome.passed else "fail")
    badges = " ".join(
        f"<span class='badge {'pass' if s.passed else 'fail'}'>{html.escape(s.scorer)} {s.score:.2f}</span>"
        for s in outcome.scores
    )
    body = [
        _pre("Error", outcome.run.error),
        _pre("Input", case.input if case else None),
        _pre("Context", case.context if case else None),
        _pre("Expected", case.expected if case else None),
        _pre("Output", outcome.run.output),
        _score_table(outcome.scores),
    ]
    if outcome.run.trace:
        body.append(
            "<details class='trace'><summary>Trace</summary>"
            f"<pre>{html.escape(json.dumps(outcome.run.trace, indent=2, default=str))}</pre></details>"
        )
    open_attr = "" if outcome.passed else " open"
    return (
        f"<details class='case {status}'{open_attr}><summary>"
        f"<span class='status'>{status}</span> <code>{html.escape(outcome.case_id)}</code>"
        f" <span class='mean'>score {_case_score(outcome):.2f}</span>"
        f" <span class='lat'>{outcome.run.latency_ms:.0f} ms</span> {_flaky_badge(outcome)} {badges}</summary>"
        f"<div class='body'>{''.join(body)}</div></details>"
    )


def write_html_report(
    summary: EvalRunSummary,
    outcomes: list[CaseOutcome],
    cases: dict[str, EvalCase],
    out_path: Path,
) -> Path:
    ordered = _order_failures_first(outcomes)
    n_fail = sum(1 for o in outcomes if not o.passed)
    n_flaky = sum(1 for o in outcomes if o.flaky)
    flaky_note = f" {n_flaky} case(s) are flaky (samples disagree across repeats)." if n_flaky else ""
    case_blocks = "".join(_case_details(o, cases.get(o.case_id)) for o in ordered)

    doc = f"""<!DOCTYPE html>
<html>
<head>
  <meta charset="utf-8"/>
  <title>Eval {html.escape(summary.run_id)}</title>
  <style>
{_BASE_CSS}  </style>
</head>
<body>
  <h1>Run {html.escape(summary.run_id)}</h1>
  <p>Suite: {html.escape(summary.suite_name)} | Adapter: {html.escape(summary.adapter)}
  | Model: {html.escape(summary.model or "-")}</p>
  {_summary_cards(summary, outcomes)}
  {_tag_table(outcomes, cases)}
  <h2>Cases</h2>
  <p>{n_fail} failing case(s) shown first and expanded; passing cases are collapsed.{flaky_note}</p>
  {case_blocks}
</body>
</html>
"""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(doc, encoding="utf-8")
    return out_path


def generate_report(project_root: Path, run_id: str) -> Path:
    store = RunStore.default(project_root)
    summary = store.get_run(run_id)
    if not summary:
        raise ValueError(f"Run not found: {run_id}")
    outcomes = store.get_outcomes(run_id)
    cases = store.get_cases(run_id)
    out_path = project_root / ".ai-eval" / "reports" / f"{run_id}.html"
    return write_html_report(summary, outcomes, cases, out_path)


def compare_exports(baseline: RunExport, candidate: RunExport) -> dict:
    return compare_runs(
        baseline.summary,
        candidate.summary,
        baseline.outcomes,
        candidate.outcomes,
        baseline.cases_by_id(),
        candidate.cases_by_id(),
    )


def print_compare_json(project_root: Path, baseline_id: str, candidate_id: str) -> str:
    store = RunStore.default(project_root)
    if not store.get_run(baseline_id) or not store.get_run(candidate_id):
        raise ValueError("Baseline or candidate run not found")
    result = compare_exports(store.export_run(baseline_id), store.export_run(candidate_id))
    return json.dumps(result, indent=2)


# --- side-by-side comparison report -----------------------------------------

_COMPARE_CSS = """\
    .card.good { border-color: #2a2; background: #f6fff6; }
    .delta { font-size: 0.85rem; font-weight: 600; }
    .delta.up { color: #1a7f1a; }
    .delta.down { color: #c22; }
    .delta.flat { color: #777; }
    table.diff td.num { text-align: right; white-space: nowrap; }
    tr.regression { background: #fff0f0; }
    tr.score_drop { background: #fff8ec; }
    tr.improvement { background: #f0fff0; }
    tr.missing, tr.new { background: #f4f4f8; }
    .kind { font-weight: 600; text-transform: uppercase; font-size: 0.75rem; white-space: nowrap; }
    .side { display: grid; grid-template-columns: 1fr 1fr; gap: 0.75rem; }
    .side pre { background: #f7f7f7; padding: 0.4rem; border-radius: 4px; }
    details.out > summary { cursor: pointer; color: #555; font-size: 0.85rem; }
"""

# Display order for case rows: what needs attention first.
_DIFF_KINDS = ("regression", "score_drop", "improvement", "missing", "new", "unchanged")
_DIFF_LABELS = {
    "regression": "Regression",
    "score_drop": "Score drop",
    "improvement": "Improvement",
    "missing": "Missing in B",
    "new": "New in B",
    "unchanged": "Unchanged",
}


def _fmt_delta(
    delta: float | None, fmt: str, *, higher_is_better: bool = True, prefix: str = "", unit: str = ""
) -> str:
    """A signed, colour-coded delta span; ``fmt`` is applied to the absolute value."""
    if delta is None:
        return "<span class='delta flat'>n/a</span>"
    if abs(delta) < 1e-9:
        return "<span class='delta flat'>±0</span>"
    good = (delta > 0) == higher_is_better
    sign = "+" if delta > 0 else "−"
    return f"<span class='delta {'up' if good else 'down'}'>{sign}{prefix}{format(abs(delta), fmt)}{unit}</span>"


def _compare_cards(baseline: RunExport, candidate: RunExport) -> str:
    a, b = baseline.summary, candidate.summary
    am, bm = a.metadata, b.metadata

    def num(m: dict, key: str) -> float | None:
        v = m.get(key)
        return float(v) if isinstance(v, (int, float)) else None

    def diff(x: float | None, y: float | None) -> float | None:
        return None if x is None or y is None else y - x

    a_err, b_err = float(am.get("errors", 0)), float(bm.get("errors", 0))
    a_cost, b_cost = num(am, "cost_usd"), num(bm, "cost_usd")
    rows = [
        ("Pass rate", f"{a.pass_rate:.1%}", f"{b.pass_rate:.1%}",
         _fmt_delta((b.pass_rate - a.pass_rate) * 100, ".1f", unit=" pts"), b.pass_rate - a.pass_rate),
        ("Mean score", f"{a.mean_score:.3f}", f"{b.mean_score:.3f}",
         _fmt_delta(b.mean_score - a.mean_score, ".3f"), b.mean_score - a.mean_score),
        ("Errors", f"{a_err:.0f}", f"{b_err:.0f}",
         _fmt_delta(b_err - a_err, ".0f", higher_is_better=False), a_err - b_err),
    ]
    for key, label in (("latency_ms_p50", "Latency p50"), ("latency_ms_p95", "Latency p95")):
        x, y = num(am, key), num(bm, key)
        rows.append((
            label, f"{x:.0f} ms" if x is not None else "n/a", f"{y:.0f} ms" if y is not None else "n/a",
            _fmt_delta(diff(x, y), ".0f", higher_is_better=False, unit=" ms"), 0.0,
        ))
    rows.append((
        "Cost", f"${a_cost:.4f}" if a_cost is not None else "n/a",
        f"${b_cost:.4f}" if b_cost is not None else "n/a",
        _fmt_delta(diff(a_cost, b_cost), ".4f", higher_is_better=False, prefix="$"),
        0.0,
    ))
    # Per-run CIs under the headline cards: overlapping intervals are a hint the gap is noise.
    ci_lines: dict[str, str] = {}
    if baseline.outcomes and candidate.outcomes:
        ci_lines["Pass rate"] = (
            f"A {_pct_ci(pass_rate_ci(baseline.outcomes))} · B {_pct_ci(pass_rate_ci(candidate.outcomes))}"
        )
        ci_lines["Mean score"] = (
            f"A {_score_ci(mean_score_ci(baseline.outcomes))} · B {_score_ci(mean_score_ci(candidate.outcomes))}"
        )
    out = []
    for label, av, bv, delta_html, goodness in rows:
        cls = " bad" if goodness < -1e-9 else (" good" if goodness > 1e-9 else "")
        ci_html = f"<div class='ci'>{html.escape(ci_lines[label])}</div>" if label in ci_lines else ""
        out.append(
            f"<div class='card{cls}'><div class='label'>{html.escape(label)}</div>"
            f"<div class='value'>{html.escape(av)} → {html.escape(bv)}</div>"
            f"<div class='sub'>{delta_html}</div>{ci_html}</div>"
        )
    return f"<section class='cards'>{''.join(out)}</section>"


def _case_diff_rows(baseline: RunExport, candidate: RunExport, diff: dict) -> list[dict]:
    a_map = {o.case_id: o for o in baseline.outcomes}
    b_map = {o.case_id: o for o in candidate.outcomes}
    kind_of: dict[str, str] = {cid: "regression" for cid in diff["regressions"]}
    kind_of.update({d["case_id"]: "score_drop" for d in diff["score_drops"]})
    kind_of.update({cid: "improvement" for cid in diff["improvements"]})
    kind_of.update({cid: "missing" for cid in diff["missing_in_candidate"]})
    kind_of.update({cid: "new" for cid in diff["new_in_candidate"]})
    rows = []
    for cid in set(a_map) | set(b_map):
        a, b = a_map.get(cid), b_map.get(cid)
        sa = _case_score(a) if a else None
        sb = _case_score(b) if b else None
        rows.append({
            "case_id": cid,
            "kind": kind_of.get(cid, "unchanged"),
            "a": a,
            "b": b,
            "delta": sb - sa if sa is not None and sb is not None else None,
        })
    rank = {k: i for i, k in enumerate(_DIFF_KINDS)}
    rows.sort(key=lambda r: (rank[r["kind"]], r["delta"] if r["delta"] is not None else 0.0, r["case_id"]))
    return rows


def _side_cell(o: CaseOutcome | None) -> str:
    if o is None:
        return "<td class='num'>—</td><td class='num'>—</td>"
    status = "error" if o.run.error else ("pass" if o.passed else "fail")
    return f"<td class='num'>{status} {_flaky_badge(o)}</td><td class='num'>{_case_score(o):.2f}</td>"


def _side_output(label: str, o: CaseOutcome | None) -> str:
    if o is None:
        return f"<div><div class='flabel'>{html.escape(label)}</div><pre>(not in this run)</pre></div>"
    text = o.run.output if not o.run.error else f"ERROR: {o.run.error}"
    badges = " ".join(
        f"<span class='badge {'pass' if s.passed else 'fail'}'>{html.escape(s.scorer)} {s.score:.2f}</span>"
        for s in o.scores
    )
    return (
        f"<div><div class='flabel'>{html.escape(label)} {badges}</div>"
        f"<pre>{html.escape(text or '')}</pre></div>"
    )


def _case_diff_table(rows: list[dict], cases: dict[str, EvalCase]) -> str:
    body = []
    for r in rows:
        case = cases.get(r["case_id"])
        details = (
            "<details class='out'><summary>outputs</summary>"
            + _pre("Input", case.input if case else None)
            + _pre("Expected", case.expected if case else None)
            + f"<div class='side'>{_side_output('A', r['a'])}{_side_output('B', r['b'])}</div></details>"
        )
        body.append(
            f"<tr class='{r['kind']}'><td class='kind'>{_DIFF_LABELS[r['kind']]}</td>"
            f"<td><code>{html.escape(r['case_id'])}</code>{details}</td>"
            f"{_side_cell(r['a'])}{_side_cell(r['b'])}"
            f"<td class='num'>{_fmt_delta(r['delta'], '.2f')}</td></tr>"
        )
    return (
        "<table class='diff cases'><thead><tr><th>Change</th><th>Case</th><th>A</th><th>A score</th>"
        f"<th>B</th><th>B score</th><th>Δ score</th></tr></thead><tbody>{''.join(body)}</tbody></table>"
    )


def _scorer_diff_table(baseline: RunExport, candidate: RunExport) -> str:
    am, bm = _scorer_means(baseline.outcomes), _scorer_means(candidate.outcomes)
    rows = []
    for k in sorted(set(am) | set(bm)):
        a, b = am.get(k), bm.get(k)
        rows.append(
            f"<tr><td>{html.escape(k)}</td>"
            f"<td class='num'>{'—' if a is None else f'{a:.3f}'}</td>"
            f"<td class='num'>{'—' if b is None else f'{b:.3f}'}</td>"
            f"<td class='num'>{_fmt_delta(None if a is None or b is None else b - a, '.3f')}</td></tr>"
        )
    return (
        "<h2>By scorer</h2><table class='diff tags'><thead><tr><th>Scorer</th><th>A mean</th>"
        f"<th>B mean</th><th>Δ</th></tr></thead><tbody>{''.join(rows)}</tbody></table>"
    )


def _tag_diff_table(baseline: RunExport, candidate: RunExport) -> str:
    a_stats = {r["tag"]: r for r in _tag_stats(baseline.outcomes, baseline.cases_by_id())}
    b_stats = {r["tag"]: r for r in _tag_stats(candidate.outcomes, candidate.cases_by_id())}

    def cell(r: dict | None) -> str:
        return "<td class='num'>—</td>" if r is None else (
            f"<td class='num'>{r['passed']}/{r['total']} ({r['pass_rate']:.1%})</td>"
        )

    rows = []
    for tag in sorted(set(a_stats) | set(b_stats)):
        a, b = a_stats.get(tag), b_stats.get(tag)
        delta = None if a is None or b is None else (b["pass_rate"] - a["pass_rate"]) * 100
        rows.append(
            f"<tr><td>{html.escape(tag)}</td>{cell(a)}{cell(b)}"
            f"<td class='num'>{_fmt_delta(delta, '.1f', unit=' pts')}</td></tr>"
        )
    return (
        "<h2>By tag</h2><table class='diff tags'><thead><tr><th>Tag</th><th>A passed</th>"
        f"<th>B passed</th><th>Δ pass rate</th></tr></thead><tbody>{''.join(rows)}</tbody></table>"
    )


def _p(p: float) -> str:
    return "&lt;0.001" if p < 0.001 else f"{p:.3f}"


def _significance_table(sig: dict) -> str:
    """Paired tests from ``compare_runs()['significance']``: is the change more than noise?"""
    level = sig["level"]
    alpha = 1.0 - level
    n = sig["n_pairs"]
    if not n:
        return "<h2>Significance</h2><p>No cases in common; nothing to test.</p>"

    def verdict(p: float, direction: float) -> str:
        if p >= alpha:
            return "<span class='delta flat'>not significant — could be noise</span>"
        word, cls = ("regression", "down") if direction < 0 else ("improvement", "up")
        return f"<span class='delta {cls}'>significant {word} (p &lt; {alpha:g})</span>"

    rows = []
    for key, label, scale, fmt, unit in (
        ("pass_rate_delta", "Pass rate Δ", 100.0, ".1f", " pts"),
        ("score_delta", "Mean score Δ", 1.0, ".3f", ""),
    ):
        d = sig.get(key)
        if not d:
            continue
        lo, hi = d["low"] * scale, d["high"] * scale
        rows.append(
            f"<tr><td>{label}</td><td class='num'>{_fmt_delta(d['estimate'] * scale, fmt, unit=unit)}</td>"
            f"<td class='num'>[{lo:+{fmt}}, {hi:+{fmt}}]{unit}</td>"
            f"<td class='num'>{_p(d['p_value'])}</td><td>{verdict(d['p_value'], d['estimate'])}</td></tr>"
        )
    mc = sig["mcnemar"]
    rows.append(
        f"<tr><td>Pass/fail flips (McNemar)</td>"
        f"<td class='num'>{mc['regressions']} regressed / {mc['improvements']} improved</td>"
        f"<td class='num'>—</td><td class='num'>{_p(mc['p_value'])}</td><td>{verdict(mc['p_value'], mc['improvements'] - mc['regressions'])}</td></tr>"
    )
    return (
        f"<h2>Significance</h2><p>Paired tests over {n} case(s) present in both runs; "
        f"{level:.0%} confidence intervals.</p>"
        "<table class='diff tags significance'><thead><tr><th>Metric</th><th>Change</th>"
        f"<th>{level:.0%} CI</th><th>p-value</th><th>Verdict</th></tr></thead>"
        f"<tbody>{''.join(rows)}</tbody></table>"
    )


def _run_label(s: EvalRunSummary) -> str:
    return f"{s.run_id} · {s.adapter}" + (f" / {s.model}" if s.model else "") + f" · {s.suite_name}"


def write_compare_report(baseline: RunExport, candidate: RunExport, out_path: Path) -> Path:
    """Side-by-side HTML diff of two runs: A = ``baseline``, B = ``candidate``.

    Cases are listed regressions first, then score drops, improvements, cases present in only
    one run, and finally unchanged cases. Classification matches ``ai-eval compare``.
    """
    a, b = baseline.summary, candidate.summary
    diff = compare_exports(baseline, candidate)
    rows = _case_diff_rows(baseline, candidate, diff)
    cases = {**baseline.cases_by_id(), **candidate.cases_by_id()}
    counts = {k: sum(1 for r in rows if r["kind"] == k) for k in _DIFF_KINDS}
    count_line = " | ".join(f"{_DIFF_LABELS[k]}: {counts[k]}" for k in _DIFF_KINDS)
    warn = (
        "<p><b>Note:</b> the runs are from different suites; only cases with matching ids are compared.</p>"
        if a.suite_name != b.suite_name
        else ""
    )

    doc = f"""<!DOCTYPE html>
<html>
<head>
  <meta charset="utf-8"/>
  <title>Compare {html.escape(a.run_id)} vs {html.escape(b.run_id)}</title>
  <style>
{_BASE_CSS}{_COMPARE_CSS}  </style>
</head>
<body>
  <h1>Run comparison</h1>
  <p><b>A (baseline):</b> {html.escape(_run_label(a))}<br/>
  <b>B (candidate):</b> {html.escape(_run_label(b))}</p>
  {warn}
  {_compare_cards(baseline, candidate)}
  <p class='counts'>{count_line}</p>
  {_significance_table(diff['significance'])}
  {_scorer_diff_table(baseline, candidate)}
  {_tag_diff_table(baseline, candidate)}
  <h2>Cases</h2>
  {_case_diff_table(rows, cases)}
</body>
</html>
"""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(doc, encoding="utf-8")
    return out_path


# --- judge calibration report -----------------------------------------------

_CALIBRATION_CSS = """\
    .card.good { border-color: #2a2; background: #f6fff6; }
    table.confusion { width: auto; margin-bottom: 0.5rem; }
    table.confusion td { text-align: center; min-width: 7rem; }
    table.confusion td .n { font-size: 1.4rem; font-weight: 600; display: block; }
    table.confusion td .what { font-size: 0.75rem; color: #555; }
    td.agree { background: #f0fff0; }
    td.fp { background: #fbe0e0; }
    td.fn { background: #fff1c2; }
    .note { color: #555; font-size: 0.9rem; }
    details.case.ffail { border-left-color: #d9a400; }
"""


def kappa_band(kappa: float | None) -> str:
    """Landis & Koch (1977) reading of Cohen's kappa."""
    if kappa is None:
        return "undefined"
    if kappa < 0:
        return "worse than chance"
    for upper, label in ((0.2, "slight"), (0.4, "fair"), (0.6, "moderate"), (0.8, "substantial")):
        if kappa <= upper:
            return label
    return "almost perfect"


def _opt(value: float | None, spec: str = ".3f") -> str:
    return "n/a" if value is None else f"{value:{spec}}"


def _calibration_cards(res: CalibrationResult) -> str:
    cm = res.confusion
    human_fail = cm.fp + cm.tn
    human_pass = cm.tp + cm.fn
    cards = [
        ("Accuracy", _opt(res.accuracy, ".1%"), f"{cm.tp + cm.tn}/{res.n} graded cases agree", ""),
        (
            "Cohen's kappa",
            _opt(res.kappa),
            kappa_band(res.kappa) if res.kappa is not None or not res.n else "one class only",
            "" if res.kappa is None else (" good" if res.kappa > 0.6 else (" bad" if res.kappa <= 0.4 else " warn")),
        ),
        (
            "False passes",
            str(cm.fp),
            f"judge passed {cm.fp}/{human_fail} human fails" if human_fail else "no human fails",
            " bad" if cm.fp else "",
        ),
        (
            "False fails",
            str(cm.fn),
            f"judge failed {cm.fn}/{human_pass} human passes" if human_pass else "no human passes",
            " warn" if cm.fn else "",
        ),
        (
            "Score correlation",
            _opt(res.spearman),
            f"Spearman · Pearson {_opt(res.pearson)} · {res.score_pairs} scored"
            if res.score_pairs
            else "no human scores",
            "",
        ),
        (
            "Cases",
            str(res.labeled),
            f"labeled · {res.n} graded · {len(res.errors)} errors · {res.unlabeled} unlabeled",
            " bad" if res.errors else "",
        ),
    ]
    out = [
        f"<div class='card{cls}'><div class='label'>{html.escape(label)}</div>"
        f"<div class='value'>{html.escape(value)}</div><div class='sub'>{html.escape(sub)}</div></div>"
        for label, value, sub, cls in cards
    ]
    return f"<section class='cards'>{''.join(out)}</section>"


def _confusion_table(cm: ConfusionMatrix) -> str:
    def cell(n: int, what: str, cls: str) -> str:
        return f"<td class='{cls}'><span class='n'>{n}</span><span class='what'>{what}</span></td>"

    return (
        "<h2>Confusion matrix</h2>"
        "<table class='confusion'><thead><tr><th></th><th>Judge pass</th><th>Judge fail</th></tr></thead>"
        "<tbody>"
        f"<tr><th>Human pass</th>{cell(cm.tp, 'agree', 'agree')}{cell(cm.fn, 'false fail', 'fn')}</tr>"
        f"<tr><th>Human fail</th>{cell(cm.fp, 'false pass', 'fp')}{cell(cm.tn, 'agree', 'agree')}</tr>"
        "</tbody></table>"
        "<p class='note'>False passes (the judge approves an answer a person rejected) are the costly "
        "error: they hide real failures from the eval.</p>"
    )


def _calibration_item(item: CalibrationItem, case: EvalCase | None, kind: str) -> str:
    human = "pass" if item.human_passed else "fail"
    if item.scored:
        judge = "pass" if item.judge_passed else "fail"
        title = f"judge {judge}, human {human}"
    else:
        title = f"human {human}"
    scores = []
    if item.judge_score is not None:
        scores.append(f"judge {item.judge_score:.2f}")
    if item.human_score is not None:
        scores.append(f"human {item.human_score:.2f}")
    score_txt = f" <span class='mean'>{html.escape(' · '.join(scores))}</span>" if scores else ""
    body = [
        _pre("Error", item.error),
        _pre("Input", case.input if case else None),
        _pre("Expected", case.expected if case else None),
        _pre("Output", item.output),
        _pre("Judge reason", item.reason),
    ]
    return (
        f"<details class='case {kind}' open><summary><span class='status'>{html.escape(title)}</span> "
        f"<code>{html.escape(item.case_id)}</code>{score_txt}</summary>"
        f"<div class='body'>{''.join(body)}</div></details>"
    )


def _calibration_rows(items: list[CalibrationItem]) -> str:
    rows = []
    for i in items:
        if not i.scored:
            verdict, cls = "error", "fail"
        else:
            verdict, cls = ("agree", "pass") if i.agrees else ("disagree", "fail")
        rows.append(
            f"<tr class='{cls}'><td><code>{html.escape(i.case_id)}</code></td>"
            f"<td>{'pass' if i.human_passed else 'fail'}</td>"
            f"<td>{'-' if i.judge_passed is None else ('pass' if i.judge_passed else 'fail')}</td>"
            f"<td>{_opt(i.human_score, '.2f')}</td><td>{_opt(i.judge_score, '.2f')}</td>"
            f"<td>{verdict}</td></tr>"
        )
    return (
        "<details><summary>All labeled cases</summary><table class='diff'><thead><tr><th>Case</th>"
        "<th>Human</th><th>Judge</th><th>Human score</th><th>Judge score</th><th>Verdict</th></tr></thead>"
        f"<tbody>{''.join(rows)}</tbody></table></details>"
    )


def write_calibration_report(
    res: CalibrationResult,
    out_path: Path,
    cases: dict[str, EvalCase] | None = None,
) -> Path:
    """HTML report of judge-vs-human agreement: summary cards, confusion matrix, the cases where
    the judge disagreed with people (false passes first), judge errors, and every labeled case.

    ``cases`` (by id) adds each case's input and expected answer to the disagreement list.
    """
    cases = cases or {}
    disagreements = sorted(res.disagreements, key=lambda i: (i.human_passed, i.case_id))  # false passes first
    if disagreements:
        dis_html = "".join(
            _calibration_item(i, cases.get(i.case_id), "fail" if i.judge_passed else "ffail")
            for i in disagreements
        )
        dis_intro = f"<p>{len(disagreements)} case(s); false passes listed first.</p>"
    else:
        dis_html = ""
        dis_intro = "<p>None — the judge agreed with every graded human label.</p>" if res.n else "<p>No graded cases.</p>"
    err_html = ""
    if res.errors:
        err_html = (
            f"<h2>Judge errors</h2><p>{len(res.errors)} case(s) excluded from the metrics.</p>"
            + "".join(_calibration_item(i, cases.get(i.case_id), "error") for i in res.errors)
        )

    doc = f"""<!DOCTYPE html>
<html>
<head>
  <meta charset="utf-8"/>
  <title>Calibration {html.escape(res.suite_name)}</title>
  <style>
{_BASE_CSS}{_CALIBRATION_CSS}  </style>
</head>
<body>
  <h1>Judge calibration</h1>
  <p>Suite: {html.escape(res.suite_name)} | Judge: {html.escape(res.judge)}</p>
  {_calibration_cards(res)}
  {_confusion_table(res.confusion)}
  <h2>Disagreements</h2>
  {dis_intro}
  {dis_html}
  {err_html}
  <h2>Cases</h2>
  {_calibration_rows(res.items)}
</body>
</html>
"""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(doc, encoding="utf-8")
    return out_path


_TRENDS_CSS = """\
    .chart { margin: 0.5rem 0 1.5rem; }
    .chart svg { max-width: 100%; height: auto; }
    .chart .axis { stroke: #ccc; stroke-width: 1; }
    .chart .grid { stroke: #eee; stroke-width: 1; }
    .chart .line { fill: none; stroke: #3366cc; stroke-width: 2; }
    .chart .dot { fill: #3366cc; }
    .chart text { font-size: 11px; fill: #666; }
    .up { color: #2a7a2a; }
    .down { color: #c33; }
    td.num { text-align: right; white-space: nowrap; }
    .note { color: #555; font-size: 0.9rem; }
"""


def _signed(delta: float | None, spec: str, higher_is_better: bool = True, prefix: str = "") -> str:
    """A coloured +/- change for the HTML trends page ('' when there is nothing to compare)."""
    if delta is None:
        return ""
    if abs(delta) < 1e-12:
        return f"<span class='sub'>±{prefix}{0:{spec}}</span>"
    good = (delta > 0) == higher_is_better
    sign = "+" if delta > 0 else "−"
    return f"<span class='{'up' if good else 'down'}'>{sign}{prefix}{abs(delta):{spec}}</span>"


def _trend_chart(
    title: str,
    values: list[float | None],
    labels: list[str],
    fmt: str,
    y_max: float | None = None,
    prefix: str = "",
) -> str:
    """An inline SVG line chart (no JavaScript); each point carries a hover title. Missing
    values (e.g. runs without a priced model) break the line instead of plotting as zero."""
    known = [v for v in values if v is not None]
    if not known:
        return f"<h3>{html.escape(title)}</h3><p class='note'>No data.</p>"
    w, h, left, right, top, bottom = 640, 170, 56, 16, 12, 24
    top_v = y_max if y_max is not None else (max(known) or 1.0) * 1.1
    n = len(values)

    def x(i: int) -> float:
        return left + (w - left - right) * (i / (n - 1) if n > 1 else 0.5)

    def y(v: float) -> float:
        return top + (h - top - bottom) * (1 - (v / top_v if top_v else 0))

    parts = []
    for frac in (0.0, 0.5, 1.0):
        gy = y(top_v * frac)
        parts.append(f"<line class='grid' x1='{left}' y1='{gy:.1f}' x2='{w - right}' y2='{gy:.1f}'/>")
        parts.append(
            f"<text x='{left - 6}' y='{gy + 4:.1f}' text-anchor='end'>{prefix}{top_v * frac:{fmt}}</text>"
        )
    parts.append(f"<line class='axis' x1='{left}' y1='{h - bottom}' x2='{w - right}' y2='{h - bottom}'/>")

    segment: list[str] = []
    segments: list[list[str]] = []
    for i, v in enumerate(values):
        if v is None:
            if segment:
                segments.append(segment)
            segment = []
            continue
        segment.append(f"{x(i):.1f},{y(v):.1f}")
    if segment:
        segments.append(segment)
    for seg in segments:
        if len(seg) > 1:
            parts.append(f"<polyline class='line' points='{' '.join(seg)}'/>")
    for i, v in enumerate(values):
        if v is not None:
            tip = html.escape(f"{labels[i]}: {prefix}{v:{fmt}}")
            parts.append(f"<circle class='dot' cx='{x(i):.1f}' cy='{y(v):.1f}' r='3.5'><title>{tip}</title></circle>")
    parts.append(f"<text x='{left}' y='{h - 6}'>{html.escape(labels[0])}</text>")
    if n > 1:
        parts.append(f"<text x='{w - right}' y='{h - 6}' text-anchor='end'>{html.escape(labels[-1])}</text>")

    return (
        f"<h3>{html.escape(title)}</h3><div class='chart'>"
        f"<svg viewBox='0 0 {w} {h}' width='{w}' height='{h}' role='img' aria-label='{html.escape(title)}'>"
        f"{''.join(parts)}</svg></div>"
    )


def _trend_cards(trends: SuiteTrends) -> str:
    latest, best = trends.latest, trends.best
    assert latest is not None and best is not None
    cost = latest.cost_usd
    total_cost = trends.total_cost
    cards = [
        ("Runs", str(len(trends.points)), f"{trends.points[0].created_at:%Y-%m-%d} → {latest.created_at:%Y-%m-%d}"),
        (
            "Latest pass rate",
            f"{latest.pass_rate:.1%}",
            f"{latest.passed}/{latest.total} cases",
            _signed(trends.pass_rate_change, ".1%"),
        ),
        (
            "Latest mean score",
            f"{latest.mean_score:.3f}",
            "across all scorers",
            _signed(trends.mean_score_change, ".3f"),
        ),
        (
            "Latest cost",
            f"${cost:.4f}" if cost is not None else "n/a",
            f"${total_cost:.4f} across all runs" if total_cost is not None else "no priced model",
            _signed(trends.cost_change, ".4f", higher_is_better=False, prefix="$"),
        ),
        ("Best pass rate", f"{best.pass_rate:.1%}", f"run {best.run_id}"),
    ]
    out = []
    for card in cards:
        label, value, sub = card[0], card[1], card[2]
        change = card[3] if len(card) > 3 else ""
        change_html = f"<div class='sub'>{change} since first run</div>" if change else ""
        out.append(
            f"<div class='card'><div class='label'>{html.escape(label)}</div>"
            f"<div class='value'>{html.escape(value)}</div><div class='sub'>{html.escape(sub)}</div>"
            f"{change_html}</div>"
        )
    return f"<section class='cards'>{''.join(out)}</section>"


def _trend_rows(trends: SuiteTrends) -> str:
    body = []
    points = trends.points
    for i in range(len(points) - 1, -1, -1):  # newest first
        p = points[i]
        prev: TrendPoint | None = points[i - 1] if i > 0 else None
        d_pass = None if prev is None else p.pass_rate - prev.pass_rate
        d_score = None if prev is None else p.mean_score - prev.mean_score
        cls = "pass" if prev is None or (d_pass or 0) >= 0 else "fail"
        body.append(
            f"<tr class='{cls}'><td>{html.escape(p.created_at.strftime('%Y-%m-%d %H:%M'))}</td>"
            f"<td><code>{html.escape(p.run_id)}</code></td>"
            f"<td>{html.escape(p.adapter)}</td><td>{html.escape(p.model or '-')}</td>"
            f"<td>{html.escape((p.git_sha or '-')[:10])}</td>"
            f"<td class='num'>{p.pass_rate:.1%} {_signed(d_pass, '.1%')}</td>"
            f"<td class='num'>{p.mean_score:.3f} {_signed(d_score, '.3f')}</td>"
            f"<td class='num'>{'$' + format(p.cost_usd, '.4f') if p.cost_usd is not None else 'n/a'}</td>"
            f"<td class='num'>{p.errors}</td></tr>"
        )
    return (
        "<table><thead><tr><th>Created</th><th>Run</th><th>Adapter</th><th>Model</th><th>Git SHA</th>"
        "<th>Pass rate (Δ prev)</th><th>Mean score (Δ prev)</th><th>Cost</th><th>Errors</th></tr></thead>"
        f"<tbody>{''.join(body)}</tbody></table>"
    )


def write_trends_report(trends: SuiteTrends, out_path: Path) -> Path:
    """HTML page of a suite's history: summary cards, pass rate / mean score / cost charts
    (oldest run on the left) and a table of every run, newest first."""
    title = f"Trends {trends.suite_name}"
    if not trends.points:
        content = "<p>No stored runs for this suite yet. Run <code>ai-eval run --suite ...</code> first.</p>"
    else:
        labels = [p.created_at.strftime("%Y-%m-%d %H:%M") for p in trends.points]
        content = (
            _trend_cards(trends)
            + _trend_chart("Pass rate", [p.pass_rate for p in trends.points], labels, ".0%", y_max=1.0)
            + _trend_chart(
                "Mean score", [p.mean_score for p in trends.points], labels, ".2f",
                y_max=max(1.0, max(p.mean_score for p in trends.points)),
            )
            + _trend_chart("Cost (USD)", [p.cost_usd for p in trends.points], labels, ".4f", prefix="$")
            + "<h2>Runs</h2><p class='note'>Newest first; Δ is the change from the previous run.</p>"
            + _trend_rows(trends)
        )
    doc = f"""<!DOCTYPE html>
<html>
<head>
  <meta charset="utf-8"/>
  <title>{html.escape(title)}</title>
  <style>
{_BASE_CSS}{_TRENDS_CSS}  </style>
</head>
<body>
  <h1>Suite trends</h1>
  <p>Suite: {html.escape(trends.suite_name)} | Runs: {len(trends.points)}</p>
  {content}
</body>
</html>
"""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(doc, encoding="utf-8")
    return out_path
