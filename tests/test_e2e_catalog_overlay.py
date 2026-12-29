"""A benchmark cell's catalog facts reach the projects it builds, through the catalog.

The matrix launcher exports what a cell's provider entry says about the served
model (its context window, whether it takes images) as one overlay variable.
``tests/e2e/provider.py`` writes the overlay into a built repo's
``providers.yml`` between ``osprey init`` and ``osprey build``, so the render's
``api.providers`` entry carries it exactly as an operator's edit would, and
``tests/e2e/project_build.py`` is the one place a cell's tests run those two
verbs. With no overlay a build is untouched. None of this needs a model, so it
runs in the fast lane.
"""

from __future__ import annotations

import ast
import json
import shutil
from pathlib import Path

import pytest

from osprey.profiles.providers import (
    PROVIDERS_FILENAME,
    load_provider_catalog,
    packaged_catalog_path,
)
from tests.e2e import project_build
from tests.e2e.provider import (
    CATALOG_OVERLAY_ENV,
    FORCE_MODEL_ENV,
    FORCE_PROVIDER_ENV,
    apply_catalog_overlay,
    catalog_overlay,
    declared_supports_images,
)

E2E_ROOT = Path(__file__).resolve().parent / "e2e"


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    """A deployment repo as ``osprey init`` leaves its catalog: the packaged copy."""
    shutil.copyfile(packaged_catalog_path(), tmp_path / PROVIDERS_FILENAME)
    return tmp_path


@pytest.fixture
def cell(monkeypatch: pytest.MonkeyPatch):
    """Set the environment of a benchmark cell on the vllm provider."""

    def _set(overlay: dict | None, *, model: str = "muse-glimmer-30b") -> None:
        monkeypatch.setenv(FORCE_PROVIDER_ENV, "vllm")
        monkeypatch.setenv(FORCE_MODEL_ENV, model)
        if overlay is None:
            monkeypatch.delenv(CATALOG_OVERLAY_ENV, raising=False)
        else:
            monkeypatch.setenv(CATALOG_OVERLAY_ENV, json.dumps(overlay))

    return _set


# --- the overlay a cell carries ---------------------------------------------


@pytest.mark.parametrize("value", [None, "", "   "])
def test_no_overlay_is_an_empty_one(monkeypatch: pytest.MonkeyPatch, value: str | None) -> None:
    if value is None:
        monkeypatch.delenv(CATALOG_OVERLAY_ENV, raising=False)
    else:
        monkeypatch.setenv(CATALOG_OVERLAY_ENV, value)
    assert catalog_overlay() == {}


@pytest.mark.parametrize("raw", ["[]", '"x"', "{not json", '{"base_url": "http://x"}'])
def test_an_overlay_that_is_not_a_mapping_of_catalog_facts_is_refused(
    monkeypatch: pytest.MonkeyPatch, raw: str
) -> None:
    monkeypatch.setenv(CATALOG_OVERLAY_ENV, raw)
    with pytest.raises(ValueError, match=CATALOG_OVERLAY_ENV):
        catalog_overlay()


# --- into the built repo's catalog ------------------------------------------


def test_the_overlay_lands_in_the_forced_providers_catalog_entry(repo: Path, cell) -> None:
    cell({"context_window": 131072, "supports_images": True})
    before = load_provider_catalog(repo).entries

    apply_catalog_overlay(repo)

    after = load_provider_catalog(repo)  # the loader a build reads it with, validation included
    assert after.source == "repo"
    entry = after.entries["vllm"]
    assert entry["context_window"] == 131072
    assert entry["supports_images"] is True
    assert "muse-glimmer-30b" in entry["models"]
    assert entry["base_url"] == before["vllm"]["base_url"]
    untouched = {name: e for name, e in after.entries.items() if name != "vllm"}
    assert untouched == {name: e for name, e in before.items() if name != "vllm"}


def test_a_listed_model_is_not_listed_twice(repo: Path, cell) -> None:
    cell({"context_window": 262144}, model="kolibri-1")
    apply_catalog_overlay(repo)
    assert load_provider_catalog(repo).entries["vllm"]["models"].count("kolibri-1") == 1


def test_with_no_overlay_the_catalog_file_is_left_byte_for_byte(repo: Path, cell) -> None:
    cell(None)
    before = (repo / PROVIDERS_FILENAME).read_bytes()
    apply_catalog_overlay(repo)
    assert (repo / PROVIDERS_FILENAME).read_bytes() == before


def test_an_overlay_without_a_forced_provider_is_refused(
    repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv(FORCE_PROVIDER_ENV, raising=False)
    monkeypatch.setenv(CATALOG_OVERLAY_ENV, json.dumps({"context_window": 131072}))
    with pytest.raises(RuntimeError, match=FORCE_PROVIDER_ENV):
        apply_catalog_overlay(repo)


def test_an_overlay_for_a_provider_the_catalog_lacks_is_refused(
    repo: Path, cell, monkeypatch: pytest.MonkeyPatch
) -> None:
    cell({"context_window": 131072})
    monkeypatch.setenv(FORCE_PROVIDER_ENV, "no-such-gateway")
    with pytest.raises(RuntimeError, match="no-such-gateway"):
        apply_catalog_overlay(repo)


def test_the_overlaid_window_becomes_the_agents_context_limit(repo: Path, cell) -> None:
    """The catalog route end to end: the entry a build renders resolves to the launch variable."""
    from osprey.agent_runner.provider_env import _declared_context_window

    cell({"context_window": 131072})
    apply_catalog_overlay(repo)
    rendered = load_provider_catalog(repo).entries  # what the build writes as api.providers
    assert _declared_context_window("vllm", rendered) == 131072


# --- the session proxy reads the same fact -----------------------------------


def test_the_proxy_reads_supports_images_from_the_overlay_first(cell) -> None:
    packaged = load_provider_catalog(None).entries["vllm"].get("supports_images")
    cell({"supports_images": not packaged})
    assert declared_supports_images("vllm") is (not packaged)


def test_the_overlay_speaks_for_the_forced_provider_only(cell) -> None:
    cell({"supports_images": True})
    packaged = load_provider_catalog(None).entries["cborg"].get("supports_images")
    assert declared_supports_images("cborg") is packaged


def test_without_an_overlay_the_packaged_entry_answers(cell) -> None:
    cell(None)
    packaged = load_provider_catalog(None).entries["vllm"].get("supports_images")
    assert declared_supports_images("vllm") is packaged


# --- one place runs the two verbs -------------------------------------------


def test_init_and_build_applies_the_overlay_between_the_two_verbs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    steps: list[tuple] = []
    repo = tmp_path / "proj"

    def run_verb(verb, args, **kwargs):
        steps.append((verb, list(args), kwargs["timeout"], kwargs["cwd"]))

    monkeypatch.setattr(project_build, "_run_verb", run_verb)
    monkeypatch.setattr(
        project_build, "apply_catalog_overlay", lambda r: steps.append(("overlay", r))
    )

    project_build.init_and_build(
        repo,
        [str(repo), "--preset", "hello-world"],
        build_args=["--skip-deps", "--dev"],
        init_timeout=11,
        build_timeout=22,
        cwd=tmp_path,
        pre_build=lambda r: steps.append(("pre_build", r)),
    )

    assert steps == [
        ("init", [str(repo), "--preset", "hello-world"], 11, tmp_path),
        ("overlay", repo),
        ("pre_build", repo),
        ("build", ["--repo", str(repo), "--skip-deps", "--dev"], 22, tmp_path),
    ]


def _imports(path: Path) -> set[Path]:
    """The ``tests/e2e`` modules *path* imports."""
    found: set[Path] = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        names: list[str] = []
        if isinstance(node, ast.ImportFrom) and node.module:
            names = [node.module, *(f"{node.module}.{alias.name}" for alias in node.names)]
        elif isinstance(node, ast.Import):
            names = [alias.name for alias in node.names]
        for name in names:
            if not name.startswith("tests.e2e"):
                continue
            base = E2E_ROOT.parent.parent / Path(*name.split("."))
            for candidate in (base.with_suffix(".py"), base / "__init__.py"):
                if candidate.is_file():
                    found.add(candidate)
    return found


def _runs_osprey_init(path: Path) -> bool:
    """Whether *path* spells an ``osprey init`` command line: ``"init"`` in an argv."""
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.List | ast.Tuple):
            if any(isinstance(e, ast.Constant) and e.value == "init" for e in node.elts):
                return True
        if isinstance(node, ast.Call) and getattr(node.func, "id", "") != "_git":
            if any(isinstance(a, ast.Constant) and a.value == "init" for a in node.args):
                return True
    return False


def test_no_module_a_benchmark_cell_runs_spells_osprey_init_itself() -> None:
    """Every project a cell's test queries is built by ``init_and_build``.

    A cell runs the modules that carry an ``agentic`` marker. Those, the
    conftests above them and every ``tests/e2e`` module they import are scanned
    for an ``osprey init`` command line of their own. One that runs the verb
    itself builds without the cell's catalog overlay, so its agent runs with a
    context window nobody declared and the cell says nothing about it.
    """
    agentic = {
        path
        for path in E2E_ROOT.rglob("test_*.py")
        if "pytest.mark.agentic(" in path.read_text(encoding="utf-8")
    }
    assert agentic, "found no agentic module to scan"
    todo = list(agentic)
    reached: set[Path] = set()
    while todo:
        path = todo.pop()
        if path in reached:
            continue
        reached.add(path)
        todo.extend(_imports(path))
        folder = path.parent
        while folder != E2E_ROOT.parent:
            if (folder / "conftest.py").is_file():
                todo.append(folder / "conftest.py")
            folder = folder.parent

    home = Path(project_build.__file__).resolve()
    assert home in reached, "the scan must reach the shared builder"
    offenders = sorted(
        str(path.relative_to(E2E_ROOT.parent))
        for path in reached
        if path != home and _runs_osprey_init(path)
    )
    assert offenders == [], (
        f"these modules run `osprey init` themselves: {offenders}. Build through "
        f"tests.e2e.project_build.init_and_build, which applies the cell's catalog overlay."
    )
