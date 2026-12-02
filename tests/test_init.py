from __future__ import annotations

import pytest
import yaml
from typer.testing import CliRunner

from ai_eval.cli import app
from ai_eval.dataset import load_cases, load_suite
from ai_eval.scaffold import (
    STARTER_CASES,
    WORKFLOW_PATH,
    _with_extra,
    render_workflow,
    scaffold_project,
    slugify,
)


def test_scaffold_mock_project_runs_offline(tmp_path, monkeypatch):
    project = tmp_path / "My Project"
    res = scaffold_project(project)

    assert res.suite_name == "my-project"
    assert res.suite_path == "evals/my-project.yaml"
    assert res.dataset_path == "evals/my-project.jsonl"
    assert res.min_pass_rate == 1.0
    assert {f.path: f.action for f in res.files} == {
        "evals/my-project.yaml": "created",
        "evals/my-project.jsonl": "created",
        WORKFLOW_PATH: "created",
        ".gitignore": "created",
    }

    suite = load_suite(project / res.suite_path, project_root=project)
    assert suite.name == "my-project"
    assert suite.adapter == {"type": "mock"}
    assert [s["type"] for s in suite.scorers] == ["checklist"]
    cases = load_cases(project / res.dataset_path)
    assert [c.id for c in cases] == [c["id"] for c in STARTER_CASES]
    assert any(c.is_multi_turn for c in cases)
    assert (project / ".gitignore").read_text() == ".ai-eval/\n"

    monkeypatch.chdir(project)
    out = CliRunner().invoke(app, ["run", "--suite", res.suite_path, "--min-pass-rate", "1.0"])
    assert out.exit_code == 0, out.output
    assert "4/4" in out.output


def test_workflow_is_valid_yaml_and_runs_the_suite(tmp_path):
    scaffold_project(tmp_path, name="demo")
    wf = yaml.safe_load((tmp_path / WORKFLOW_PATH).read_text())
    steps = wf["jobs"]["eval"]["steps"]
    runs = [s.get("run", "") for s in steps]
    assert "pip install ai-eval" in runs
    assert "ai-eval run --suite evals/demo.yaml --min-pass-rate 1" in runs
    assert not any("env" in s for s in steps)  # mock needs no secrets
    # `on` parses as True in YAML 1.1
    assert wf[True]["pull_request"] is None and wf[True]["push"] == {"branches": ["main"]}


@pytest.mark.parametrize(
    ("adapter", "key", "model"),
    [("openai", "OPENAI_API_KEY", "gpt-4o-mini"), ("anthropic", "ANTHROPIC_API_KEY", "claude-sonnet-4-5")],
)
def test_real_adapters_use_model_extra_and_secret(tmp_path, adapter, key, model):
    res = scaffold_project(tmp_path, name="Support Bot", adapter=adapter)
    assert res.suite_path == "evals/support-bot.yaml"
    assert res.min_pass_rate == 0.75

    suite = load_suite(tmp_path / res.suite_path, project_root=tmp_path)
    assert suite.name == "Support Bot"
    assert suite.adapter["type"] == adapter
    assert suite.adapter["model"] == model
    assert suite.adapter["system_prompt"]

    wf = yaml.safe_load((tmp_path / WORKFLOW_PATH).read_text())
    steps = wf["jobs"]["eval"]["steps"]
    assert f"pip install 'ai-eval[{adapter}]'" in [s.get("run") for s in steps]
    run_step = next(s for s in steps if s.get("name") == "Run eval suite")
    assert run_step["env"] == {key: f"${{{{ secrets.{key} }}}}"}
    assert run_step["run"].endswith("--min-pass-rate 0.75")


def test_custom_model_and_threshold(tmp_path):
    res = scaffold_project(tmp_path, adapter="openai", model="gpt-4.1", min_pass_rate=0.9)
    suite = load_suite(tmp_path / res.suite_path)
    assert suite.adapter["model"] == "gpt-4.1"
    assert "--min-pass-rate 0.9" in (tmp_path / WORKFLOW_PATH).read_text()


def test_refuses_to_overwrite_without_force(tmp_path):
    scaffold_project(tmp_path, name="demo")
    dataset = tmp_path / "evals" / "demo.jsonl"
    dataset.write_text('{"id": "mine", "input": "keep me"}\n')

    with pytest.raises(FileExistsError, match="evals/demo.jsonl"):
        scaffold_project(tmp_path, name="demo")
    assert "keep me" in dataset.read_text()

    res = scaffold_project(tmp_path, name="demo", force=True)
    assert {f.path: f.action for f in res.files}["evals/demo.jsonl"] == "overwritten"
    assert "keep me" not in dataset.read_text()


def test_conflict_writes_nothing(tmp_path):
    (tmp_path / ".github" / "workflows").mkdir(parents=True)
    (tmp_path / WORKFLOW_PATH).write_text("existing")
    with pytest.raises(FileExistsError):
        scaffold_project(tmp_path, name="demo")
    assert not (tmp_path / "evals").exists()
    assert not (tmp_path / ".gitignore").exists()
    # without CI the workflow isn't planned, so there's no conflict
    res = scaffold_project(tmp_path, name="demo", ci=False)
    assert res.workflow_path is None
    assert (tmp_path / WORKFLOW_PATH).read_text() == "existing"


def test_gitignore_appended_once(tmp_path):
    (tmp_path / ".gitignore").write_text("node_modules")
    res = scaffold_project(tmp_path, name="a", ci=False)
    assert res.files[-1].action == "updated"
    assert (tmp_path / ".gitignore").read_text() == "node_modules\n.ai-eval/\n"
    res = scaffold_project(tmp_path, name="b", ci=False)
    assert res.files[-1].action == "unchanged"
    assert (tmp_path / ".gitignore").read_text().count(".ai-eval") == 1


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"adapter": "http"}, "unknown adapter"),
        ({"adapter": "mock", "model": "gpt-4o"}, "--model"),
        ({"min_pass_rate": 1.5}, "between 0 and 1"),
    ],
)
def test_invalid_options(tmp_path, kwargs, match):
    with pytest.raises(ValueError, match=match):
        scaffold_project(tmp_path, **kwargs)
    assert list(tmp_path.iterdir()) == []


def test_helpers():
    assert slugify("Support Bot v2!") == "support-bot-v2"
    assert slugify("***") == "my-evals"
    assert _with_extra("ai-eval", "openai") == "ai-eval[openai]"
    assert _with_extra("ai-eval==0.3.0", "openai") == "ai-eval[openai]==0.3.0"
    assert _with_extra("git+https://github.com/x/ai-eval", "openai") == "git+https://github.com/x/ai-eval"
    wf = render_workflow("evals/s.yaml", "mock", 1.0, install_spec="git+https://github.com/x/ai-eval@main")
    assert "pip install 'git+https://github.com/x/ai-eval@main'" in wf


def test_init_cli(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    runner = CliRunner()
    out = runner.invoke(app, ["init", "proj", "--adapter", "openai", "--name", "chat"])
    assert out.exit_code == 0, out.output
    assert "evals/chat.yaml" in out.output
    assert "ai-eval[openai]" in out.output
    assert "OPENAI_API_KEY" in out.output
    assert (tmp_path / "proj" / WORKFLOW_PATH).exists()

    out = runner.invoke(app, ["init", "proj", "--name", "chat"])
    assert out.exit_code == 1
    assert "--force" in out.output

    out = runner.invoke(app, ["init", "proj", "--name", "chat", "--force", "--no-ci"])
    assert out.exit_code == 0, out.output
    assert "overwritten" in out.output

    out = runner.invoke(app, ["init", "other", "--adapter", "bogus"])
    assert out.exit_code == 2
    assert not (tmp_path / "other").exists()
