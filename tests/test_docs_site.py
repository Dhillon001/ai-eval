from __future__ import annotations

import importlib.util
import re
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "build_docs.py"


def _load_build_docs():
    spec = importlib.util.spec_from_file_location("build_docs", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules["build_docs"] = module
    spec.loader.exec_module(module)
    return module


bd = _load_build_docs()


class _IgnorePythonTags(yaml.SafeLoader):
    """mkdocs.yml uses !!python/name tags for markdown extensions; tests only need the nav."""


_IgnorePythonTags.add_multi_constructor("tag:yaml.org,2002:python/", lambda loader, suffix, node: None)


@pytest.fixture(scope="module")
def mkdocs_config() -> dict:
    return yaml.load((ROOT / "mkdocs.yml").read_text(encoding="utf-8"), Loader=_IgnorePythonTags)


@pytest.fixture(scope="module")
def pages() -> dict[str, str]:
    return bd.build_pages(
        (ROOT / "README.md").read_text(encoding="utf-8"),
        (ROOT / "docs" / "REFERENCE.md").read_text(encoding="utf-8"),
    )


def _headings(markdown: str) -> list[str]:
    lines = markdown.splitlines()
    return [
        m.group(2)
        for line, in_code in zip(lines, bd._code_mask(lines))
        if not in_code and (m := re.match(r"^(#{1,6})\s+(.*)$", line))
    ]


def test_nav_in_mkdocs_yml_matches_generated_pages(mkdocs_config, pages):
    assert mkdocs_config["nav"] == bd.nav()
    assert [next(iter(item.values())) for item in mkdocs_config["nav"]] == list(pages)
    assert mkdocs_config["docs_dir"] == "build/docs-src"
    assert mkdocs_config["theme"]["name"] == "material"


def test_every_readme_section_lands_on_exactly_one_page(pages):
    _, sections = bd.split_sections((ROOT / "README.md").read_text(encoding="utf-8"))
    site_headings = [bd.plain_heading(h) for name, text in pages.items() if name != bd.REFERENCE for h in _headings(text)]
    for section in sections:
        if section.heading in bd.SKIPPED_SECTIONS:
            continue
        assert site_headings.count(section.heading) == 1, section.heading
    assert all(text.strip() for text in pages.values())


def test_internal_links_resolve_to_pages_and_anchors(pages):
    anchors = {name: {bd.github_slug(h) for h in _headings(text)} for name, text in pages.items()}
    for name, text in pages.items():
        lines = text.splitlines()
        prose = "\n".join(line for line, code in zip(lines, bd._code_mask(lines)) if not code)
        for target in re.findall(r"\]\(([^)\s]+)\)", prose):
            assert not target.startswith(("../", "docs/")), f"{name}: unrewritten repo link {target}"
            if target.startswith(("http://", "https://", "mailto:")):
                continue
            path, _, anchor = target.partition("#")
            dest = path or name
            if dest in bd.STATIC_FILES:
                continue
            assert dest in pages, f"{name}: link to missing page {target}"
            if anchor:
                assert anchor in anchors[dest], f"{name}: link to missing anchor {target}"


def test_cross_page_anchor_and_repo_links_are_rewritten(pages):
    # The judge section links to the statistics section, which now lives on another page.
    assert "(statistics.md#-statistical-rigor)" in pages["judge-calibration.md"]
    assert "(reference.md#-evaluating-retrieval-vs-generation)" in pages["test-generation.md"]
    assert f"({bd.REPO_URL}/blob/main/configs/mcp_suite.yaml)" in pages["mcp.md"]
    assert f"({bd.REPO_URL}/blob/main/tests/fakes.py)" in pages[bd.REFERENCE]
    # Raw HTML blocks render their markdown; images become per-page-resolved markdown images.
    assert '<div align="center" markdown>' in pages[bd.INDEX]
    assert "](overview.svg){ width=\"100%\" }" in pages[bd.INDEX]
    assert bd.RAW_DOCS_URL not in "".join(pages.values())
    # GitHub-only chrome is dropped: section rules, the README's "More" pointer, the footer.
    assert "\n---\n" not in pages["scoring.md"]
    assert "Built with" not in "".join(pages.values())
    assert pages[bd.REFERENCE].startswith(f"# {bd.REFERENCE_TITLE}\n")


SAMPLE_README = """\
<div align="center">

# Tool

</div>

---

## 🚀 Quick start

```bash
## not a heading
echo "[x](configs/a.yaml)"
```

See [the rigor notes](#-statistical-rigor), [config](configs/a.yaml) and [ref](docs/REFERENCE.md#-cli).

---

## 📊 Statistical rigor

Back to [start](#-quick-start). <img src="docs/overview.svg" alt="a [b] c"/>
"""

SAMPLE_PAGES = (
    bd.Page(bd.INDEX, "Home", ("Quick start",)),
    bd.Page("stats.md", "Stats", ("Statistical rigor",)),
)


def test_split_ignores_headings_in_code_fences():
    intro, sections = bd.split_sections(SAMPLE_README)
    assert [s.heading for s in sections] == ["Quick start", "Statistical rigor"]
    assert "## not a heading" in sections[0].lines
    assert intro[0] == '<div align="center">'


def test_build_pages_on_a_sample_readme(monkeypatch):
    monkeypatch.setattr(bd, "PAGES", SAMPLE_PAGES)
    pages = bd.build_pages(SAMPLE_README, "> **Full reference.** see [README](../README.md)\n\n## CLI\n\n[home](../README.md)\n")
    index, stats = pages[bd.INDEX], pages["stats.md"]
    assert index.startswith('<div align="center" markdown>')
    assert "[the rigor notes](stats.md#-statistical-rigor)" in index
    assert f"[config]({bd.REPO_URL}/blob/main/configs/a.yaml)" in index
    assert "[ref](reference.md#-cli)" in index
    assert 'echo "[x](configs/a.yaml)"' in index, "code blocks are left alone"
    assert stats.startswith("# 📊 Statistical rigor\n"), "one-section pages are titled by their heading"
    assert "[start](index.md#-quick-start)" in stats
    assert "![a (b) c](overview.svg)" in stats
    assert "[home](index.md)" in pages[bd.REFERENCE]
    assert "Full reference.**" not in pages[bd.REFERENCE]


def test_unassigned_or_vanished_readme_sections_fail(monkeypatch):
    monkeypatch.setattr(bd, "PAGES", SAMPLE_PAGES[:1])
    with pytest.raises(ValueError, match="not assigned to a docs page.*Statistical rigor"):
        bd.build_pages(SAMPLE_README, "")
    monkeypatch.setattr(bd, "PAGES", SAMPLE_PAGES + (bd.Page("x.md", "X", ("Gone",)),))
    with pytest.raises(ValueError, match="no longer exist.*Gone"):
        bd.build_pages(SAMPLE_README, "")


def test_build_writes_pages_and_static_files(tmp_path):
    out = tmp_path / "site-src"
    (out / "stale.md").parent.mkdir(parents=True)
    (out / "stale.md").write_text("old")
    written = bd.build(out)
    names = sorted(p.name for p in written)
    assert names == sorted([*(p.file for p in bd.PAGES), bd.REFERENCE, *bd.STATIC_FILES])
    assert not (out / "stale.md").exists()
    assert bd.main(["--out", str(out)]) == 0


def test_mkdocs_strict_build(tmp_path):
    pytest.importorskip("mkdocs")
    pytest.importorskip("material")
    src = tmp_path / "src"
    bd.build(src)
    config = (ROOT / "mkdocs.yml").read_text(encoding="utf-8")
    config = config.replace("docs_dir: build/docs-src", f"docs_dir: {src}")
    config = config.replace("site_dir: site", f"site_dir: {tmp_path / 'site'}")
    cfg_path = tmp_path / "mkdocs.yml"
    cfg_path.write_text(config, encoding="utf-8")
    result = subprocess.run(
        [sys.executable, "-m", "mkdocs", "build", "--strict", "-q", "-f", str(cfg_path)],
        capture_output=True,
        text=True,
        cwd=tmp_path,
    )
    assert result.returncode == 0, result.stderr
    assert (tmp_path / "site" / "statistics" / "index.html").is_file()
