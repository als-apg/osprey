"""Model-free probe of the instruction text the demo and hello-world builds put in front of the model.

It builds the demo preset (the root render plus every tier login) and the
hello-world preset, and proves on the real renders that:

* no helper loads ``CLAUDE.md``;
* each render places exactly the always-on pieces its preset and tier call for;
* "verify first" is said once to the main session and once to each helper;
* every instruction file a render ships (``CLAUDE.md``, output styles, helpers,
  skills) is its pieces' recorded text and nothing else, each piece once;
* no helper's text carries a piece meant for the main session.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from osprey.agent_runner.build_artifacts.catalog import fill_placeholders, helper_context
from osprey.cli.build_persistence import read_pieces_record
from osprey.cli.templates.claude_code import _FRONTMATTER, CLAUDE_MD_HEADER, EVERYONE_MARKER
from osprey.integrations.canopy.stage import CHECK_ENV, PAYLOAD_ENV
from tests.cli.instruction_count import PRESETS, _helpers, _split, count_presets

#: The homes a session reads before its first turn.
ALWAYS_ON_HOMES = frozenset({"claude-md", "output-style"})

#: What every login places wherever the facility has a timezone set.
EVERYONE = frozenset(
    {
        "identity",
        "facility",
        "facility-tools",
        "facility-tools-as-built",
        "safety",
        "error-handling",
        "timezone",
    }
)

#: The part of the facility-knowledge pointer a login with the graph helper also reads.
STRUCTURE = "facility-tools-structure"

#: The control-system directory's parts a deployment with the channel finder and
#: the server fleet reads.
DIRECTORY = frozenset(
    {
        "control-system-directory",
        "control-system-directory-curated-finder",
        "control-system-directory-names",
        "control-system-directory-fleet",
        "control-system-directory-open",
    }
)

#: The control-system login's main-session pieces.
CONTROL = (
    DIRECTORY
    | EVERYONE
    | {
        "artifacts",
        "context-management",
        "control-assistant",
        "control-system-safety",
        "control-system-safety-connections",
        "control-system-safety-write-switch",
        "error-diagnosis",
        "helper-roster",
        "helper-roster-list",
        "measurements",
        "output-style-control-operator",
        "single-pass-models-pyat",
        "target-roster",
        "target-roster-machines",
        "workflows",
    }
)

#: The always-on pieces each render places, by render label.
#: The parts of the logbook login's role the demo's logbook login places: its
#: logbook serves the SQL tool and shows pictures, so the one part left out is
#: the picture search without the picture view.
_LOGBOOK_ROLE_PARTS = frozenset(
    f"logbook-assistant-{part}"
    for part in (
        "tools-sql",
        "tools-browse",
        "tools-attachment-view",
        "tools-showing",
        "tools-keep-picture",
        "tools-authoring",
        "tools-workspace",
        "pictures",
        "pictures-view",
        "pictures-content",
        "pictures-caption",
        "pictures-show",
        "pictures-keep",
        "search",
        "search-pictures-view",
        "search-sql",
        "search-browse",
        "deep-research",
        "output",
        "confinement",
        "confinement-sql",
        "confinement-tools",
    )
)

EXPECTED_ALWAYS_ON: dict[str, frozenset[str]] = {
    # No helper, no machine switch, no pyAML view, and no control-system directory
    # or models to name: those pieces place nothing.
    "hello-world": CONTROL
    - DIRECTORY
    - {
        "helper-roster",
        "helper-roster-list",
        "measurements",
        "single-pass-models-pyat",
        "target-roster-machines",
    },
    "demo": CONTROL | {STRUCTURE, "output-style-structural-answers"},
    "demo/admin": CONTROL | {STRUCTURE, "output-style-structural-answers", "web-terminal-base"},
    "demo/readonly": CONTROL | {STRUCTURE, "output-style-structural-answers", "web-terminal-base"},
    "demo/readwrite": CONTROL | {STRUCTURE, "output-style-structural-answers", "web-terminal-base"},
    "demo/channel-finder": EVERYONE
    | DIRECTORY
    | {
        "artifacts",
        "channel-finder-assistant",
        "context-management",
        "error-diagnosis",
        "helper-roster",
        "helper-roster-list",
        "output-style-control-operator",
        "web-terminal-base",
        "workflows",
    },
    "demo/knowledge": EVERYONE
    | {
        "artifacts",
        STRUCTURE,
        "error-diagnosis",
        "helper-roster",
        "helper-roster-list",
        "knowledge-assistant",
        "output-style-control-operator",
        "output-style-structural-answers",
        "web-terminal-base",
    },
    "demo/logbook": EVERYONE
    | _LOGBOOK_ROLE_PARTS
    | {
        "artifacts",
        "context-management",
        STRUCTURE,
        "error-diagnosis",
        "helper-roster",
        "helper-roster-list",
        "logbook-assistant",
        "output-style-control-operator",
        "output-style-structural-answers",
        "web-terminal-base",
        "workflows",
    },
}

LABELS = sorted(EXPECTED_ALWAYS_ON)

_VERIFY_FIRST = re.compile(r"verify first", re.IGNORECASE)


@pytest.fixture(scope="module")
def built(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, dict[str, Any]]:
    """The presets built and counted: the parent and the counts."""
    parent = tmp_path_factory.mktemp("probe")
    with pytest.MonkeyPatch.context() as env:
        # Count on a host with no CANOPY payload staged, where the build leaves the
        # CANOPY panel and its skills out, so the expected pieces do not vary by host.
        env.delenv(PAYLOAD_ENV, raising=False)
        env.setenv(CHECK_ENV, "1")
        return parent, count_presets(parent)


@pytest.fixture(scope="module")
def new_counts(built: tuple[Path, dict[str, Any]]) -> dict[str, Any]:
    """The word counts of every render, by render label."""
    return built[1]


@pytest.fixture(scope="module")
def renders(built: tuple[Path, dict[str, Any]]) -> dict[str, Path]:
    """Every render of the demo and hello-world builds, by render label."""
    parent = built[0]
    found: dict[str, Path] = {}
    for preset in PRESETS:
        repo = parent / f"count-{preset}"
        found[preset] = repo / "build"
        for login, entry in _login_renders(_config(repo / "build")).items():
            found[f"{preset}/{login}"] = repo / entry["project_path"]
    return found


def _config(build: Path) -> dict[str, Any]:
    import yaml

    return yaml.safe_load((build / "config.yml").read_text(encoding="utf-8")) or {}


def _login_renders(config: dict[str, Any]) -> dict[str, Any]:
    return ((config.get("modules") or {}).get("web_terminals") or {}).get("renders") or {}


def _rows(render: Path) -> list[dict[str, Any]]:
    """The present rows of a render's pieces record that give their reader text."""
    record = read_pieces_record(render)
    assert record is not None, f"{render} has no pieces record"
    return [row for row in record["pieces"] if row["present"] and row["body"].strip()]


def _main_reads(render: Path) -> str:
    """Everything the main session reads before its first turn, joined."""
    parts = [(render / "CLAUDE.md").read_text(encoding="utf-8")]
    settings = json.loads((render / ".claude" / "settings.json").read_text(encoding="utf-8"))
    selected = settings.get("outputStyle")
    for path in sorted((render / ".claude" / "output-styles").glob("*.md")):
        meta, body = _split(path)
        if selected in (meta.get("name"), path.stem):
            parts.append(body)
    for path in sorted((render / ".claude" / "skills").glob("*/SKILL.md")):
        meta, _ = _split(path)
        if meta.get("disable-model-invocation") is not True:
            parts.append(f"{meta.get('name') or path.parent.name} {meta.get('description') or ''}")
    for meta, _ in _helpers(render).values():
        parts.append(str(meta.get("description") or ""))
    return "\n".join(parts)


def _instruction_files(render: Path) -> Iterator[tuple[Path, str]]:
    """Each instruction file a render ships, with the home its pieces are placed in."""
    yield render / "CLAUDE.md", "claude-md"
    for path in sorted((render / ".claude" / "output-styles").glob("*.md")):
        yield path, "output-style"
    for path in sorted((render / ".claude" / "agents").glob("*.md")):
        yield path, f"helper:{path.stem}"
    for path in sorted((render / ".claude" / "skills").glob("*/SKILL.md")):
        yield path, f"skill:{path.parent.name}"


def _carried(row: dict[str, Any], home: str) -> bool:
    """Whether the file at *home* carries *row*: its own home, or the everyone tail of a helper."""
    if any(r["home"] == home for r in row["readers"]):
        return True
    return home.startswith("helper:") and any(
        r["reader"] == "everyone" and r["read"] == "always" for r in row["readers"]
    )


def _body_in(row: dict[str, Any], home: str) -> str:
    """The text *row* gives the file at *home*: a helper's own placeholders filled."""
    body = row["body"].strip()
    if home.startswith("helper:"):
        body = fill_placeholders(body, helper_context({}, home.removeprefix("helper:")))
    return body


@pytest.mark.parametrize("label", LABELS)
def test_no_helper_loads_claude_md(label: str, new_counts: dict[str, Any]) -> None:
    for name, entry in new_counts[label]["helpers"].items():
        assert entry["omit_claude_md"] is True, f"{label}: {name} still loads CLAUDE.md"


@pytest.mark.parametrize("label", LABELS)
def test_each_render_places_exactly_its_always_on_pieces(
    label: str, renders: dict[str, Path]
) -> None:
    # A piece whose condition holds but whose text renders empty places nothing.
    placed = {
        row["name"]
        for row in _rows(renders[label])
        if any(r["read"] == "always" and r["home"] in ALWAYS_ON_HOMES for r in row["readers"])
    }
    expected = EXPECTED_ALWAYS_ON[label]
    assert placed == expected, (
        f"{label}: unexpected {sorted(placed - expected)}, missing {sorted(expected - placed)}"
    )


@pytest.mark.parametrize("label", LABELS)
def test_verify_first_is_said_once_to_every_reader(label: str, renders: dict[str, Path]) -> None:
    render = renders[label]
    said = len(_VERIFY_FIRST.findall(_main_reads(render)))
    assert said == 1, f"{label}: the main session is told to verify first {said} times"
    for name, (_, prompt) in _helpers(render).items():
        said = len(_VERIFY_FIRST.findall(prompt))
        assert said == 1, f"{label}: helper {name} is told to verify first {said} times"


@pytest.mark.parametrize("label", LABELS)
def test_every_shipped_instruction_text_traces_to_one_piece(
    label: str, renders: dict[str, Path]
) -> None:
    render = renders[label]
    rows = _rows(render)
    for path, home in _instruction_files(render):
        text = _FRONTMATTER.sub("", path.read_text(encoding="utf-8"), count=1)
        text = text.replace(CLAUDE_MD_HEADER, "", 1).replace(EVERYONE_MARKER, "", 1)
        where = f"{label}: {path.relative_to(render)}"
        for row in rows:
            if not _carried(row, home):
                continue
            body = _body_in(row, home)
            found = text.count(body)
            assert found == 1, f"{where} carries piece {row['name']} {found} times"
            text = text.replace(body, "", 1)
        assert not text.strip(), f"{where} carries text no piece gives:\n{text.strip()[:400]}"


@pytest.mark.parametrize("label", LABELS)
def test_no_helper_text_carries_a_main_session_piece(label: str, renders: dict[str, Path]) -> None:
    render = renders[label]
    main = [row for row in _rows(render) if all(r["reader"] == "main" for r in row["readers"])]
    for path in sorted((render / ".claude" / "agents").glob("*.md")):
        text = path.read_text(encoding="utf-8")
        for row in main:
            assert row["body"].strip() not in text, (
                f"{label}: helper {path.stem} carries the main-session piece {row['name']}"
            )
