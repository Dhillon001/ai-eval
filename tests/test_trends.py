from __future__ import annotations

import json
import shutil
from pathlib import Path

from typer.testing import CliRunner

from ai_eval.cli import app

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
