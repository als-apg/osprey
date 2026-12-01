"""Shipped text names only files and pages that exist where it is read.

Five guards over the paths the shipped templates cite. Each one pins a class
of drift that has recurred: a prompt that sends the agent to a ``src/osprey/``
path (only a source checkout has one — a facility runs the installed package),
a ``config.yml`` comment that cites a docs page by a path the docs tree no
longer has, a generated README that tells the operator to copy or edit a file
the renderer never produces, and a prompt that names the reference facility's
own lattice constants where it should name this deployment's bindings file,
and a built README that describes web content the deployment does not hold.

The scans read template SOURCE, not a render: the offending text is literal in
the template, and a scan over the source names the line to fix. The one
positive check, that the lattice agent names the bindings file, reads the
rendered agent file, because that path is a render-time value.
"""

from __future__ import annotations

import re
from pathlib import Path

from tests._builds import BuiltProject, init_project, run_build

import osprey
from osprey import repo_layout
from osprey.facility.views import VIEWS_DIR
from osprey.facility.views.facts import CONFIGURATION_FILE, PYAML_DIR
from osprey_connectors.simulation.view import VARIABLES_FILE, VIEW_RELPATH
from osprey_connectors.workspace import BUILD_DIR_NAME

REPO_ROOT = Path(__file__).resolve().parents[2]
DOCS_SOURCE = REPO_ROOT / "docs" / "source"
PACKAGE_ROOT = Path(osprey.__file__).resolve().parent
TEMPLATES = PACKAGE_ROOT / "templates"
CLAUDE_CODE_TEMPLATES = TEMPLATES / "claude_code"

_SKIP_DIRS = {"__pycache__", "node_modules"}
_SKIP_SUFFIXES = {".pyc", ".png", ".jpg", ".jpeg", ".gif", ".ico", ".woff", ".woff2", ".ttf"}


def _text_files(root: Path) -> list[Path]:
    """Every readable text file under *root*, skipping caches and binaries."""
    found: list[Path] = []
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        if _SKIP_DIRS & set(path.relative_to(root).parts):
            continue
        if path.suffix.lower() in _SKIP_SUFFIXES:
            continue
        found.append(path)
    return found


def _read(path: Path) -> str | None:
    try:
        return path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        return None


def _rel(path: Path) -> str:
    return str(path.relative_to(REPO_ROOT)) if path.is_relative_to(REPO_ROOT) else str(path)


def _describe(hits: list[tuple[str, int, str]]) -> str:
    return "\n".join(f"  {path}:{lineno}: {line}" for path, lineno, line in hits)


# ---------------------------------------------------------------------------
# 1. Prompts cite the installed package, never a source checkout
# ---------------------------------------------------------------------------


def test_no_shipped_prompt_or_hook_cites_a_source_checkout_path() -> None:
    """Nothing under ``templates/claude_code/`` names a ``src/osprey/`` path.

    The agent reads these files on a facility's deployment, where OSPREY is an
    installed package: there is no ``src/`` tree to open. A worked example is
    named either by its dotted module (``osprey.services.bluesky_bridge...``)
    or by joining onto ``Path(osprey.__file__).parent``.
    """
    offenders: list[tuple[str, int, str]] = []
    for path in _text_files(CLAUDE_CODE_TEMPLATES):
        text = _read(path)
        if text is None:
            continue
        for lineno, line in enumerate(text.splitlines(), start=1):
            if "src/osprey/" in line:
                offenders.append((_rel(path), lineno, line.strip()))
    assert offenders == [], "Shipped prompt text cites a source-checkout path:\n" + _describe(
        offenders
    )


# ---------------------------------------------------------------------------
# 2. Every docs page a template cites is a page the docs tree has
# ---------------------------------------------------------------------------

#: The top-level sections of the OSPREY docs tree. A ``docs/`` path is only an
#: OSPREY docs citation when its first segment is one of these: ``docs/runbook.md``
#: in a deployment repo, or a design note under ``docs/superpowers/``, is not.
_DOCS_SECTIONS = sorted(
    p.name for p in DOCS_SOURCE.iterdir() if p.is_dir() and not p.name.startswith("_")
)

#: A docs page named by tree path: ``docs/how-to/x.rst`` (the retired short
#: form) or ``docs/source/how-to/x.rst`` (the real path). Both map to
#: ``docs/source/<path>``.
_DOCS_TREE_PATH = re.compile(
    r"\bdocs/(?:source/)?((?:"
    + "|".join(map(re.escape, _DOCS_SECTIONS))
    + r")/[\w./-]+?\.(?:rst|md))\b"
)

#: A docs page named by its published URL, which is the form a deployment can
#: actually open. ``how-to/x.html`` maps to ``docs/source/how-to/x.rst``.
_DOCS_PUBLISHED_URL = re.compile(r"https://als-apg\.github\.io/osprey/([\w./-]+?)\.html\b")


def _docs_page_exists(stem: str) -> bool:
    """``stem`` is a docs-relative path without extension (``how-to/x``)."""
    return any((DOCS_SOURCE / f"{stem}{suffix}").is_file() for suffix in (".rst", ".md"))


def _docs_citations(text: str) -> list[tuple[int, str, str]]:
    """``(lineno, cited text, docs-relative stem)`` for every citation in *text*."""
    cited: list[tuple[int, str, str]] = []
    for lineno, line in enumerate(text.splitlines(), start=1):
        for match in _DOCS_TREE_PATH.finditer(line):
            stem = re.sub(r"\.(?:rst|md)$", "", match.group(1))
            cited.append((lineno, match.group(0), stem))
        for match in _DOCS_PUBLISHED_URL.finditer(line):
            cited.append((lineno, match.group(0), match.group(1)))
    return cited


def test_every_docs_page_the_package_cites_exists() -> None:
    """A cited docs page, by tree path or by published URL, resolves under ``docs/source/``.

    Covers the whole installed package rather than the templates alone: a
    runtime message that cites a page reaches the operator by the same route a
    ``config.yml`` comment does.
    """
    assert DOCS_SOURCE.is_dir(), f"docs tree not found at {DOCS_SOURCE}"
    offenders: list[tuple[str, int, str]] = []
    seen_any = False
    for path in _text_files(PACKAGE_ROOT):
        text = _read(path)
        if text is None:
            continue
        for lineno, cited, stem in _docs_citations(text):
            seen_any = True
            if not _docs_page_exists(stem):
                offenders.append((_rel(path), lineno, cited))
    assert seen_any, "found no docs citations at all — the scan has stopped working"
    assert offenders == [], "Shipped text cites a docs page that does not exist:\n" + _describe(
        offenders
    )


def test_docs_citation_patterns_still_match_their_examples() -> None:
    """Each pattern proves it can fire, so a clean sweep is a result and not a bug."""
    assert _DOCS_TREE_PATH.search("see docs/how-to/monitor-agent.rst for more")
    assert _DOCS_TREE_PATH.search("(docs/source/how-to/deploy-project/index.rst)")
    assert _DOCS_PUBLISHED_URL.search(
        "https://als-apg.github.io/osprey/how-to/deploy-a-facility.html"
    )
    assert _docs_citations("x docs/how-to/a/b.rst y")[0][2] == "how-to/a/b"
    # Not OSPREY docs: a deployment repo's own docs/, a repo-internal design note.
    assert _docs_citations("mirrors project/docs/runbook.md") == []
    assert _docs_citations("see docs/superpowers/frontend-foundation/PROGRAM.md") == []
    assert _docs_citations("https://als-apg.github.io/osprey/reference/ports.html#x")[0][2] == (
        "reference/ports"
    )


# ---------------------------------------------------------------------------
# 3. A generated README names only files the renderer produces
# ---------------------------------------------------------------------------

#: Text a shipped README or ``.env.example`` may not carry. Each entry is a
#: file or command that has sent an operator to something the renderer does not
#: produce: the example env file is ``.env.example`` (never ``env.example``),
#: and a generated project has no Python package of its own, so no
#: ``registry.py`` and no ``context_classes.py`` exist to edit.
_NOT_RENDERED = (
    "cp env.example",
    "registry.py",
    "context_classes.py",
)


def _shipped_readmes_and_env_examples() -> list[Path]:
    files = sorted(TEMPLATES.glob("apps/*/README.md.j2"))
    files.append(TEMPLATES / "project" / "README.md.j2")
    files.append(TEMPLATES / "project" / "env.example.j2")
    return files


def test_shipped_readmes_name_only_files_the_renderer_produces() -> None:
    files = _shipped_readmes_and_env_examples()
    assert all(path.is_file() for path in files), [str(p) for p in files if not p.is_file()]
    offenders: list[tuple[str, int, str]] = []
    for path in files:
        text = path.read_text(encoding="utf-8")
        for lineno, line in enumerate(text.splitlines(), start=1):
            for needle in _NOT_RENDERED:
                if needle in line:
                    offenders.append((_rel(path), lineno, line.strip()))
    assert offenders == [], "A shipped README names a file the renderer never produces:\n" + (
        _describe(offenders)
    )


# ---------------------------------------------------------------------------
# 4. A prompt names this deployment's model, not the reference facility's
# ---------------------------------------------------------------------------

#: Symbols that exist only for the reference facility's bundled ring: the
#: ``FacilitySpec`` dataclass, the module that holds it, and the constant
#: carrying that one ring's declared parameters. A shipped prompt naming any of
#: them hands every facility's agent the reference facility's numbers.
_REFERENCE_FACILITY_LATTICE_SYMBOLS = ("facility_spec", "FacilitySpec", "ALS_U_AR")

#: What a channel does to the deck is read from the simulator view's variables
#: file, named by its path relative to the deployment repo root.
_BINDINGS_PATH = f"{BUILD_DIR_NAME}/{VIEW_RELPATH}/{VARIABLES_FILE}"

#: The section of the lattice-agent prompt that turns that path into an
#: instruction: read the bindings before answering anything about a channel.
_CHANNEL_SECTION_HEADING = "## What a Channel Drives"

PYAT_PROMPT = CLAUDE_CODE_TEMPLATES / "claude" / "agents" / "pyat-specialist.md.j2"

#: The lattice agent's file in a render.
PYAT_AGENT = Path(".claude") / "agents" / "pyat-specialist.md"


def test_no_shipped_prompt_names_a_reference_facility_lattice_symbol() -> None:
    """Nothing under ``templates/claude_code/`` cites the reference ring's spec.

    The agent reading these files serves whichever facility rendered them, and
    declared machine parameters belong to that facility's emitted model.
    """
    offenders: list[tuple[str, int, str]] = []
    for path in _text_files(CLAUDE_CODE_TEMPLATES):
        text = _read(path)
        if text is None:
            continue
        for lineno, line in enumerate(text.splitlines(), start=1):
            if any(symbol in line for symbol in _REFERENCE_FACILITY_LATTICE_SYMBOLS):
                offenders.append((_rel(path), lineno, line.strip()))
    assert offenders == [], (
        "Shipped prompt text names the reference facility's lattice spec; name "
        f"{_BINDINGS_PATH} instead:\n" + _describe(offenders)
    )


def test_the_pyat_prompt_names_the_bindings_file(built_demo: BuiltProject) -> None:
    """The lattice agent is told where the channel-to-element coupling lives.

    The negative guard above forbids the reference facility's symbols; this is
    the positive half: the rendered prompt says what a channel drives, and says
    it by the path of the simulator view's variables file.
    """
    agent = built_demo.build_dir / PYAT_AGENT
    assert agent.is_file(), f"the demo render holds no {PYAT_AGENT}"
    text = agent.read_text(encoding="utf-8")
    assert _BINDINGS_PATH in text, (
        f"the rendered {PYAT_AGENT} never names {_BINDINGS_PATH}, so the agent is not "
        "told where the simulator view records each channel's wiring"
    )
    assert _CHANNEL_SECTION_HEADING in text, (
        f"the rendered {PYAT_AGENT} has no {_CHANNEL_SECTION_HEADING!r} section, so the "
        "path may survive as a bare mention while the instruction that reads it is gone"
    )


#: The pyAML view's directory relative to the deployment repo root, where
#: ``mcp__python__execute`` runs.
_PYAML_VIEW_DIR = f"{BUILD_DIR_NAME}/{VIEWS_DIR}/{PYAML_DIR}"

#: The pyAML skill's file in a render.
PYAML_SKILL = Path(".claude") / "skills" / "pyaml-tools" / "SKILL.md"


def test_the_pyaml_skill_names_each_view_from_the_deployment_root(
    built_demo: BuiltProject,
) -> None:
    """The code the skill hands ``execute`` loads a file that is there.

    ``mcp__python__execute`` runs at the deployment repo root, so each view is
    named under the build directory, and each path the skill lists resolves
    from that root.
    """
    skill = built_demo.build_dir / PYAML_SKILL
    assert skill.is_file(), f"the demo render holds no {PYAML_SKILL}"
    text = skill.read_text(encoding="utf-8")
    assert f'Accelerator.load("{_PYAML_VIEW_DIR}/<model>/{CONFIGURATION_FILE}")' in text
    listed = re.findall(rf"`({re.escape(_PYAML_VIEW_DIR)}/[^`/]+/{CONFIGURATION_FILE})`", text)
    assert listed
    assert [path for path in listed if not (built_demo.repo / path).is_file()] == []


# ---------------------------------------------------------------------------
# 5. The built README describes web content only where the deployment holds it
# ---------------------------------------------------------------------------

_README = "README.md"
_CANOPY_HEADING = "## CANOPY screens"


def _web_paths_named(readme: str) -> set[str]:
    """Every ``web/...`` path the README names in backticks, without a trailing slash."""
    web = repo_layout.entry("web").path
    return {path.rstrip("/") for path in re.findall(rf"`({re.escape(web)}/[^`*<]*)`", readme)}


def test_the_built_readme_describes_the_web_content_a_deployment_holds(
    built_demo: BuiltProject,
) -> None:
    readme = (built_demo.build_dir / _README).read_text(encoding="utf-8")
    assert _CANOPY_HEADING in readme
    assert "\n\n\n" not in readme
    named = _web_paths_named(readme)
    assert named
    assert [path for path in sorted(named) if not (built_demo.repo / path).exists()] == []


def test_the_built_readme_names_no_web_content_a_deployment_lacks(tmp_path: Path) -> None:
    repo = init_project(tmp_path, "hello-world", "hello")
    web = repo_layout.entry("web").path
    assert not (repo / web).exists()
    built = run_build(repo)
    assert built.exit_code == 0, built.output
    readme = (repo / BUILD_DIR_NAME / _README).read_text(encoding="utf-8")
    assert _CANOPY_HEADING not in readme
    assert f"{web}/" not in readme
    assert "\n\n\n" not in readme
