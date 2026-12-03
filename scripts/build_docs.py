"""Build the mkdocs source tree for the docs site from README.md and docs/REFERENCE.md.

The README stays the single source of truth: each of its `## ` sections is assigned to a
site page below, links are rewritten so they work on the site (cross-page anchors, repo files
-> GitHub URLs) and raw HTML blocks are marked so markdown inside them still renders. A README
section that isn't assigned to a page is an error, so the site can't silently fall behind.

    python scripts/build_docs.py            # writes build/docs-src (mkdocs.yml's docs_dir)
    mkdocs serve                            # or: mkdocs build --strict
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import sys
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "build" / "docs-src"
REPO_URL = "https://github.com/Dhillon001/ai-eval"
RAW_DOCS_URL = "https://raw.githubusercontent.com/Dhillon001/ai-eval/main/docs/"

INDEX = "index.md"
REFERENCE = "reference.md"


@dataclass(frozen=True)
class Page:
    file: str
    title: str
    # README `## ` headings (emoji stripped) that go on this page, in README order.
    sections: tuple[str, ...]


# Site pages in nav order. The README intro (before the first `## `) opens the home page.
PAGES: tuple[Page, ...] = (
    Page(INDEX, "Home", ("What's new in v0.3", "The problem", "How it works")),
    Page("quickstart.md", "Quick start", ("Quick start",)),
    Page("scoring.md", "Scoring", ("RAG can fail in two places", "Scorers", "Example: catching a bad change")),
    Page("ci-gate.md", "CI regression gate", ("CI regression gate",)),
    Page("mcp.md", "Evaluating MCP servers", ("Evaluating MCP servers",)),
    Page("statistics.md", "Statistical rigor", ("Statistical rigor",)),
    Page("judge-calibration.md", "Can you trust the judge?", ("Can you trust the judge?",)),
    Page("multi-turn.md", "Multi-turn conversations", ("Multi-turn conversations",)),
    Page("test-generation.md", "Generating test sets", ("Generating test sets",)),
)
# README sections that only make sense on GitHub (the site has a nav and its own footer).
SKIPPED_SECTIONS = frozenset({"More"})
REFERENCE_TITLE = "Full reference"
REFERENCE_INTRO = "Every option, command and detail: adapters, scorers, reports, cost tracking and the CLI."
STATIC_FILES = ("overview.svg",)

_FENCE = re.compile(r"^\s*(```|~~~)")
_LINK = re.compile(r"(\]\()([^)\s]+)(\))")
_HTML_BLOCK_OPEN = re.compile(r"^<(div|details)(\s[^>]*)?>\s*$")
_EMOJI_PREFIX = re.compile(r"^[^\w(]+")
_IMG = re.compile(r'<img\s+src="([^"]+)"\s+alt="([^"]*)"(?:\s+width="([^"]+)")?\s*/?>')


@dataclass
class Section:
    heading: str  # plain heading text, emoji stripped
    lines: list[str] = field(default_factory=list)


def plain_heading(text: str) -> str:
    """'📊 Statistical rigor' -> 'Statistical rigor'."""
    return _EMOJI_PREFIX.sub("", text).strip()


def github_slug(text: str) -> str:
    """GitHub's heading anchor (matches pymdownx.slugs.slugify(case='lower') used by the site)."""
    text = text.strip().lower()
    text = re.sub(r"[^\w\- ]", "", text)
    return text.replace(" ", "-")


def _code_mask(lines: list[str]) -> list[bool]:
    """True for lines inside (or delimiting) fenced code blocks."""
    mask, fence = [], None
    for line in lines:
        m = _FENCE.match(line)
        if fence is None and m:
            fence = m.group(1)
            mask.append(True)
        elif fence is not None:
            mask.append(True)
            if line.strip().startswith(fence):
                fence = None
        else:
            mask.append(False)
    return mask


def split_sections(markdown: str) -> tuple[list[str], list[Section]]:
    """Split on `## ` headings outside code fences. Returns (intro lines, sections)."""
    lines = markdown.splitlines()
    intro: list[str] = []
    sections: list[Section] = []
    for line, in_code in zip(lines, _code_mask(lines)):
        if not in_code and line.startswith("## "):
            sections.append(Section(plain_heading(line[3:])))
            sections[-1].lines.append(line)
        elif sections:
            sections[-1].lines.append(line)
        else:
            intro.append(line)
    return intro, sections


def _strip_rules(lines: list[str]) -> list[str]:
    """Drop the `---` separators between sections and the "Built with" footer (the site has
    its own layout and footer)."""
    text = "\n".join(lines)
    footer = re.search(r"\n<div[^>]*>\s*<sub>Built with[^\n]*\n</div>\s*$", text)
    if footer:
        lines = text[: footer.start()].splitlines()
    while lines and lines[-1].strip() in ("", "---"):
        lines = lines[:-1]
    while lines and lines[0].strip() in ("", "---"):
        lines = lines[1:]
    return lines


def _promote_headings(lines: list[str]) -> list[str]:
    """Move every heading (outside code) up one level: `## X` -> `# X`, `### Y` -> `## Y`."""
    return [
        line[1:] if not in_code and re.match(r"^#{2,6}\s", line) else line
        for line, in_code in zip(lines, _code_mask(lines))
    ]


def _rewrite_target(target: str, *, base: str, anchors: dict[str, str], page: str) -> str:
    if re.match(r"^[a-z][a-z0-9+.-]*:", target):  # http:, https:, mailto: ...
        return target
    if target.startswith("#"):
        dest = anchors.get(target[1:])
        return target if dest in (None, page) else f"{dest}{target}"
    path, _, anchor = target.partition("#")
    suffix = f"#{anchor}" if anchor else ""
    resolved = Path(base, path).as_posix()
    parts: list[str] = []
    for part in resolved.split("/"):
        if part == "..":
            if parts:
                parts.pop()
        elif part not in ("", "."):
            parts.append(part)
    resolved = "/".join(parts)
    if resolved == "README.md":
        return INDEX + suffix
    if resolved == "docs/REFERENCE.md":
        return (suffix if page == REFERENCE else REFERENCE + suffix) or REFERENCE
    if resolved.startswith("docs/") and resolved[5:] in STATIC_FILES:
        return resolved[5:] + suffix
    return f"{REPO_URL}/blob/main/{resolved}{suffix}"


def _img_to_markdown(m: re.Match[str]) -> str:
    src, alt, width = m.group(1), m.group(2).replace("[", "(").replace("]", ")"), m.group(3)
    return f"![{alt}]({src})" + (f'{{ width="{width}" }}' if width else "")


def convert(lines: list[str], *, base: str, anchors: dict[str, str], page: str) -> list[str]:
    """Rewrite links and mark raw HTML blocks so markdown inside them renders (md_in_html)."""
    out = []
    for line, in_code in zip(lines, _code_mask(lines)):
        if not in_code:
            # Absolute raw.githubusercontent URLs to docs/ become local files on the site.
            line = line.replace(RAW_DOCS_URL, os.path.relpath("docs", base).replace(os.sep, "/") + "/")
            # Raw <img> paths aren't resolved per page by mkdocs; markdown images are.
            line = _IMG.sub(_img_to_markdown, line)
            line = _LINK.sub(
                lambda m: m.group(1) + _rewrite_target(m.group(2), base=base, anchors=anchors, page=page) + m.group(3),
                line,
            )
            m = _HTML_BLOCK_OPEN.match(line)
            if m and "markdown" not in (m.group(2) or ""):
                line = f"<{m.group(1)}{m.group(2) or ''} markdown>"
        out.append(line)
    return out


def _anchor_map(sections: list[Section], page_of: dict[str, str]) -> dict[str, str]:
    """Anchor slug -> page file, for every heading in the README (outside code)."""
    anchors: dict[str, str] = {}
    for section in sections:
        page = page_of.get(section.heading)
        if page is None:
            continue
        for line, in_code in zip(section.lines, _code_mask(section.lines)):
            m = re.match(r"^(#{2,6})\s+(.*)$", line)
            if m and not in_code:
                anchors.setdefault(github_slug(m.group(2)), page)
    return anchors


def build_pages(readme: str, reference: str) -> dict[str, str]:
    """Return {page file: markdown} for the whole site."""
    intro, sections = split_sections(readme)
    page_of = {heading: page.file for page in PAGES for heading in page.sections}

    found = [s.heading for s in sections]
    unmapped = [h for h in found if h not in page_of and h not in SKIPPED_SECTIONS]
    if unmapped:
        raise ValueError(f"README sections not assigned to a docs page in scripts/build_docs.py: {unmapped}")
    missing = [h for h in page_of if h not in found]
    if missing:
        raise ValueError(f"docs pages reference README sections that no longer exist: {missing}")

    anchors = _anchor_map(sections, page_of)
    by_heading = {s.heading: s for s in sections}
    pages: dict[str, str] = {}
    for page in PAGES:
        body: list[str] = []
        if page.file == INDEX:
            body += _strip_rules(intro) + [""]
        elif len(page.sections) == 1:
            # A one-section page: its README heading becomes the page title (same anchor).
            body += _promote_headings(_strip_rules(by_heading[page.sections[0]].lines)) + [""]
        else:
            body += [f"# {page.title}", ""]
        if page.file == INDEX or len(page.sections) > 1:
            for heading in page.sections:
                body += _strip_rules(by_heading[heading].lines) + [""]
        pages[page.file] = "\n".join(convert(body, base=".", anchors=anchors, page=page.file)).rstrip() + "\n"

    # The reference repeats the README's hero and quick links for GitHub readers; on the site
    # the home page and the table of contents cover those, so it starts at its first section.
    _, ref_sections = split_sections(reference)
    ref_lines = [f"# {REFERENCE_TITLE}", "", REFERENCE_INTRO, ""]
    for section in ref_sections:
        ref_lines += _strip_rules(section.lines) + [""]
    ref_body = convert(ref_lines, base="docs", anchors={}, page=REFERENCE)
    pages[REFERENCE] = "\n".join(ref_body).rstrip() + "\n"
    return pages


def nav() -> list[dict[str, str]]:
    return [{page.title: page.file} for page in PAGES] + [{REFERENCE_TITLE: REFERENCE}]


def build(out_dir: Path = OUT_DIR, root: Path = ROOT) -> list[Path]:
    """Write the site's markdown and static files to `out_dir` (replacing it)."""
    pages = build_pages(
        (root / "README.md").read_text(encoding="utf-8"),
        (root / "docs" / "REFERENCE.md").read_text(encoding="utf-8"),
    )
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)
    written = []
    for name, text in pages.items():
        path = out_dir / name
        path.write_text(text, encoding="utf-8")
        written.append(path)
    for name in STATIC_FILES:
        written.append(Path(shutil.copy2(root / "docs" / name, out_dir / name)))
    return written


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=OUT_DIR, help="output directory (mkdocs docs_dir)")
    args = parser.parse_args(argv)
    try:
        written = build(args.out)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(f"Wrote {len(written)} files to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
