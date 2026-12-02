from __future__ import annotations

import sys
from pathlib import Path

import pytest

import ai_eval

if sys.version_info >= (3, 11):
    import tomllib
else:  # pragma: no cover - Python 3.10
    tomllib = pytest.importorskip("tomli")

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def project() -> dict:
    with (ROOT / "pyproject.toml").open("rb") as fh:
        return tomllib.load(fh)["project"]


def test_version_matches_package(project: dict) -> None:
    assert project["version"] == ai_eval.__version__


def test_license_is_declared_and_shipped(project: dict) -> None:
    assert project["license"] == "MIT"
    for name in project["license-files"]:
        assert (ROOT / name).is_file()


def test_pypi_metadata_is_complete(project: dict) -> None:
    assert project["description"]
    assert project["authors"]
    assert project["keywords"]
    urls = project["urls"]
    for key in ("Homepage", "Repository", "Issues", "Changelog"):
        assert urls[key].startswith("https://github.com/Dhillon001/ai-eval")


def test_classifiers_match_supported_pythons(project: dict) -> None:
    classifiers = project["classifiers"]
    minimum = project["requires-python"].removeprefix(">=")
    assert f"Programming Language :: Python :: {minimum}" in classifiers
    assert not any(c.startswith("License ::") for c in classifiers), (
        "use the SPDX `license` field; License classifiers are rejected alongside it"
    )
