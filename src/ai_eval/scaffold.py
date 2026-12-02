"""`ai-eval init`: scaffold a starter suite, dataset and CI workflow in a new project.

Everything is planned up front and written only if no planned file already exists (or ``force``
is set), so a refused init never leaves a half-written project behind.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

INIT_ADAPTERS = ("mock", "openai", "anthropic")

DEFAULT_MODELS = {"openai": "gpt-4o-mini", "anthropic": "claude-sonnet-4-5"}
API_KEY_ENV = {"openai": "OPENAI_API_KEY", "anthropic": "ANTHROPIC_API_KEY"}
DEFAULT_INSTALL_SPEC = "ai-eval"
WORKFLOW_PATH = ".github/workflows/ai-eval.yml"
GITIGNORE_ENTRY = ".ai-eval/"

SYSTEM_PROMPT = "You are a concise, accurate assistant. Answer in one or two sentences."

# Starter cases: each has checklist `checks` a real model should satisfy, plus a stored
# `mock_output` so the offline mock adapter passes them deterministically.
STARTER_CASES: list[dict] = [
    {
        "id": "capital-france",
        "input": "What is the capital of France?",
        "checks": ["Paris"],
        "metadata": {"tags": ["factual"], "mock_output": "The capital of France is Paris."},
    },
    {
        "id": "arithmetic",
        "input": "What is 12 multiplied by 12? Reply with the number.",
        "checks": ["144"],
        "metadata": {"tags": ["reasoning"], "mock_output": "144"},
    },
    {
        "id": "refund-policy",
        "input": "Our refund window is 30 days from delivery. A customer asks how long they have "
        "to return an item. What do you tell them?",
        "checks": ["30 days"],
        "metadata": {
            "tags": ["grounded"],
            "mock_output": "You can return the item within 30 days of delivery.",
        },
    },
    {
        "id": "follow-up",
        "messages": [
            {"role": "user", "content": "My name is Ada."},
            {"role": "assistant", "content": "Nice to meet you, Ada! How can I help?"},
        ],
        "input": "What is my name?",
        "checks": ["Ada"],
        "metadata": {"tags": ["multi-turn"], "mock_output": "Your name is Ada."},
    },
]


class ScaffoldFile(BaseModel):
    path: str  # relative to the project root, POSIX separators
    action: Literal["created", "overwritten", "updated", "unchanged"]


class ScaffoldResult(BaseModel):
    root: str
    suite_name: str
    adapter: str
    suite_path: str
    dataset_path: str
    workflow_path: str | None = None
    min_pass_rate: float
    files: list[ScaffoldFile] = Field(default_factory=list)


def slugify(name: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")
    return slug or "my-evals"


def _yaml_str(value: str) -> str:
    # JSON strings are valid YAML double-quoted scalars and escape everything that needs it.
    return json.dumps(value, ensure_ascii=False)


def render_suite(name: str, dataset: str, adapter: str, model: str | None) -> str:
    lines = [
        f"name: {_yaml_str(name)}",
        "description: Starter suite scaffolded by `ai-eval init` - edit the cases and scorers",
        f"dataset: {dataset}",
        "adapter:",
        f"  type: {adapter}",
    ]
    if adapter == "mock":
        lines.append("  # Offline and deterministic: replays each case's metadata.mock_output.")
        lines.append("  # Switch to openai/anthropic/http to evaluate your real system.")
    else:
        lines.append(f"  model: {_yaml_str(model or DEFAULT_MODELS[adapter])}")
        lines.append(f"  system_prompt: {_yaml_str(SYSTEM_PROMPT)}")
        lines.append(f"  # Reads the API key from ${API_KEY_ENV[adapter]}.")
    lines += [
        "scorers:",
        "  # Pass if every string in the case's `checks` appears in the output (case-insensitive).",
        "  - type: checklist",
        "  # More scorers: exact, llm_judge, faithfulness, conversation, retrieval, trajectory,",
        "  # tool_use - see the README.",
        "",
    ]
    return "\n".join(lines)


def render_dataset() -> str:
    return "".join(json.dumps(c, ensure_ascii=False) + "\n" for c in STARTER_CASES)


def render_workflow(
    suite: str, adapter: str, min_pass_rate: float, install_spec: str = DEFAULT_INSTALL_SPEC
) -> str:
    package = install_spec if adapter == "mock" else _with_extra(install_spec, adapter)
    env = ""
    if adapter != "mock":
        key = API_KEY_ENV[adapter]
        env = f"        env:\n          {key}: ${{{{ secrets.{key} }}}}\n"
    return (
        "name: ai-eval\n"
        "\n"
        "on:\n"
        "  push:\n"
        "    branches: [main]\n"
        "  pull_request:\n"
        "\n"
        "jobs:\n"
        "  eval:\n"
        "    runs-on: ubuntu-latest\n"
        "    steps:\n"
        "      - uses: actions/checkout@v5\n"
        "      - uses: actions/setup-python@v6\n"
        "        with:\n"
        '          python-version: "3.12"\n'
        "      - name: Install ai-eval\n"
        f"        run: pip install {_shell_quote(package)}\n"
        "      - name: Run eval suite\n"
        f"{env}"
        f"        run: ai-eval run --suite {suite} --min-pass-rate {min_pass_rate:g}\n"
        "      - name: Upload eval report\n"
        "        if: always()\n"
        "        uses: actions/upload-artifact@v4\n"
        "        with:\n"
        "          name: eval-report\n"
        "          path: .ai-eval/reports/\n"
    )


def _with_extra(spec: str, extra: str) -> str:
    # "ai-eval" -> "ai-eval[openai]", "ai-eval==0.3.0" -> "ai-eval[openai]==0.3.0";
    # URLs and paths are left alone (extras there need "pkg[extra] @ url" which the user picks).
    m = re.fullmatch(r"([A-Za-z0-9][A-Za-z0-9._-]*)(\[[^\]]*\])?(.*)", spec)
    if not m or "/" in spec or m.group(2):
        return spec
    return f"{m.group(1)}[{extra}]{m.group(3)}"


def _shell_quote(value: str) -> str:
    return value if re.fullmatch(r"[A-Za-z0-9._\-=]+", value) else "'" + value.replace("'", "'\\''") + "'"


def scaffold_project(
    root: Path,
    name: str | None = None,
    adapter: str = "mock",
    model: str | None = None,
    ci: bool = True,
    force: bool = False,
    min_pass_rate: float | None = None,
    install_spec: str = DEFAULT_INSTALL_SPEC,
) -> ScaffoldResult:
    """Write a starter suite, dataset and (optionally) a GitHub Actions workflow under ``root``.

    Raises ``ValueError`` for a bad adapter or threshold and ``FileExistsError`` (writing nothing)
    when a planned file already exists and ``force`` is false. ``.ai-eval/`` is appended to the
    project's ``.gitignore`` (created if missing) unless it is already listed.
    """
    if adapter not in INIT_ADAPTERS:
        raise ValueError(f"unknown adapter {adapter!r}; expected one of {', '.join(INIT_ADAPTERS)}")
    if model and adapter == "mock":
        raise ValueError("--model only applies to the openai and anthropic adapters")
    if min_pass_rate is None:
        min_pass_rate = 1.0 if adapter == "mock" else 0.75
    if not 0.0 <= min_pass_rate <= 1.0:
        raise ValueError("min pass rate must be between 0 and 1")

    root = Path(root)
    suite_name = name.strip() if name and name.strip() else slugify(root.resolve().name)
    slug = slugify(suite_name)
    suite_rel, dataset_rel = f"evals/{slug}.yaml", f"evals/{slug}.jsonl"

    planned: dict[str, str] = {
        suite_rel: render_suite(suite_name, dataset_rel, adapter, model),
        dataset_rel: render_dataset(),
    }
    if ci:
        planned[WORKFLOW_PATH] = render_workflow(suite_rel, adapter, min_pass_rate, install_spec)

    existing = [rel for rel in planned if (root / rel).exists()]
    if existing and not force:
        raise FileExistsError(
            f"already exists: {', '.join(existing)} (use --force to overwrite)"
        )

    files: list[ScaffoldFile] = []
    for rel, content in planned.items():
        dest = root / rel
        action = "overwritten" if dest.exists() else "created"
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(content, encoding="utf-8")
        files.append(ScaffoldFile(path=rel, action=action))
    files.append(_ensure_gitignore(root))

    return ScaffoldResult(
        root=str(root),
        suite_name=suite_name,
        adapter=adapter,
        suite_path=suite_rel,
        dataset_path=dataset_rel,
        workflow_path=WORKFLOW_PATH if ci else None,
        min_pass_rate=min_pass_rate,
        files=files,
    )


def _ensure_gitignore(root: Path) -> ScaffoldFile:
    path = root / ".gitignore"
    if not path.exists():
        path.write_text(f"{GITIGNORE_ENTRY}\n", encoding="utf-8")
        return ScaffoldFile(path=".gitignore", action="created")
    text = path.read_text(encoding="utf-8")
    entries = {line.strip().rstrip("/") for line in text.splitlines()}
    if GITIGNORE_ENTRY.rstrip("/") in entries or "/" + GITIGNORE_ENTRY.rstrip("/") in entries:
        return ScaffoldFile(path=".gitignore", action="unchanged")
    sep = "" if not text or text.endswith("\n") else "\n"
    path.write_text(f"{text}{sep}{GITIGNORE_ENTRY}\n", encoding="utf-8")
    return ScaffoldFile(path=".gitignore", action="updated")
