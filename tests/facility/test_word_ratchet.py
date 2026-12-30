"""The engine's own words stay inside the engine's zones, and retired words stay gone.

The engine words (``ENGINE_WORDS``) are a permanent token: a file
outside ``ENGINE_ZONES`` that names a pyAT attribute or the ``axis`` key is
classifying a binding by the engine's words rather than by the ``role`` and
``plane`` the simulator view states.

The roster's retired word (``RETIRED_ROSTER_WORD``) is a second token, scanned
over every tracked file by content and by path. Only the code that reads the old
spelling, the frozen previous-release repo and the released notes keep it
(``RETIRED_ROSTER_READERS``); ``RETIRED_ROSTER_INTERIM`` names the trees a later
task still rewords, each row deleted by that task. A data line that must spell
the old key carries ``RETIRED_SPELLING_MARKER``. An allowlist row that stops
matching anything fails, so the list only shrinks.

The example deployment name that named a site (``SITE_EXAMPLE_WORD``) is a
third token, scanned over the core text under ``SITE_SCAN_PATHS``.

The phrase that named two login kinds (``RETIRED_TWO_KIND_PHRASE``) is a fourth
token, scanned over the folded text of ``TWO_KIND_SCAN_PATHS``, so a wrapped
phrase is found as an unwrapped one is. A file that must keep it is a
``RETIRED_TWO_KIND_READERS`` row with its reason; an allowlist row that stops
matching anything fails, so the list only shrinks.

The phrase that called a built-in feature an app (``RETIRED_BUILT_IN_APP_PHRASE``)
is a fifth token, scanned the same way over ``BUILT_IN_APP_SCAN_PATHS``, with
``RETIRED_BUILT_IN_APP_READERS`` as its allowlist.
"""

from __future__ import annotations

import re
import subprocess
from collections.abc import Callable, Mapping
from pathlib import Path

import pytest

from tests._vocabulary import (
    ENGINE_WORDS,
    RETIRED_BUILT_IN_APP_PHRASE,
    RETIRED_ROSTER_WORD,
    RETIRED_TWO_KIND_PHRASE,
    SITE_EXAMPLE_WORD,
    Phrase,
    fold_lines,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


# --- the fold a phrase row is matched over -----------------------------------------


@pytest.mark.parametrize(
    ("text", "folded"),
    [
        ("the tier\nor app", "the tier or app"),
        ("# the tier\n# or app", "# the tier or app"),
        ("    the tier\n    or app", "    the tier or app"),
        ("// the tier\n  // or app", "// the tier or app"),
        (" * the tier\n * or app", " * the tier or app"),
        ("; the tier\n;or app", "; the tier or app"),
        ("-- the tier\n-- or app", "-- the tier or app"),
        (".. the tier\n.. or app", ".. the tier or app"),
        ("> the tier\n> or app", "> the tier or app"),
        ("| the tier\n| or app", "| the tier or app"),
        ("\tthe tier\r\n\tor app", "\tthe tier or app"),
    ],
)
def test_fold_lines_joins_a_wrapped_line(text: str, folded: str) -> None:
    assert fold_lines(text).text == folded


@pytest.mark.parametrize(
    "text",
    [
        "the tier\n\nAnd app",
        "# the tier\n#\n# And app",
        "the tier\n   \nAnd app",
    ],
)
def test_fold_lines_keeps_a_break(text: str) -> None:
    lines = [line for _, line in fold_lines(text).lines()]

    assert len(lines) > 1
    assert not any(re.search(r"tier\s+(?:And\s+)?app", line) for line in lines)


@pytest.mark.parametrize("bullet", ["-", "+"])
def test_fold_lines_keeps_a_list_bullet(bullet: str) -> None:
    folded = fold_lines(f"{bullet} a tier\n{bullet} and an app")

    assert folded.text == f"{bullet} a tier {bullet} and an app"
    assert re.search(RETIRED_TWO_KIND_PHRASE, folded.text) is None


def test_fold_lines_folds_one_prefix_only() -> None:
    assert fold_lines("# the tier\n# # or app").text == "# the tier # or app"


def test_fold_lines_maps_an_offset_to_its_original_line() -> None:
    folded = fold_lines("one\n\n  # two\n  # three\nfour\n")

    for word, line in [("one", 1), ("two", 3), ("three", 4), ("four", 5)]:
        assert folded.line_at(folded.text.index(word)) == line
    assert [line for _, line in folded.lines()] == ["one", "", "  # two three four", ""]
    assert all(folded.text[start:].startswith(line) for start, line in folded.lines())


def test_the_two_kind_row_is_a_phrase_and_the_word_rows_are_not() -> None:
    assert isinstance(RETIRED_TWO_KIND_PHRASE, Phrase)
    assert isinstance(RETIRED_BUILT_IN_APP_PHRASE, Phrase)
    for row in (ENGINE_WORDS, RETIRED_ROSTER_WORD, SITE_EXAMPLE_WORD):
        assert not isinstance(row, Phrase)


#: Lists every file of the tree, also one not added to git yet; an ignored file is no source.
_LISTED_FILES = ("git", "ls-files", "--cached", "--others", "--exclude-standard")


def _planted_repo(root: Path, files: Mapping[str, str]) -> Path:
    subprocess.run(["git", "init", "-q", str(root)], check=True)
    for relative, text in files.items():
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    subprocess.run(["git", "add", "-A"], cwd=root, check=True)
    return root


def _line_hit_path(hit: str) -> str:
    return hit.rsplit(":", 1)[0]


def stale_allowlist_rows(
    root: Path,
    allowed: Mapping[str, str],
    hits: Callable[[Path, Mapping[str, str]], list[str]],
    hit_path: Callable[[str], str] = _line_hit_path,
) -> list[str]:
    """The globs of *allowed* that cover no file *hits* reports with no allowlist.

    An empty allowlist has no row to go stale, so the scan is not run.
    """
    if not allowed:
        return []
    hit_paths = {hit_path(hit) for hit in hits(root, {})}
    stale = []
    for glob in allowed:
        covered = subprocess.run(
            [*_LISTED_FILES, "--", f":(glob){glob}"],
            cwd=root,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.splitlines()
        if not hit_paths.intersection(covered):
            stale.append(glob)
    return stale


# --- the engine words -------------------------------------------------------------

#: The trees the engine-word scan reads, ``*.py`` only: a vendored minified
#: script matches the token without classifying anything.
ENGINE_SCAN_PATHS: tuple[str, ...] = (
    "src",
    "packages",
    "scripts",
    "tests/e2e",
    "tests/va/e2e",
    "tests/connectors",
    "tests/interfaces",
)

#: Where the engine words belong, each with why.
ENGINE_ZONES: dict[str, str] = {
    "src/osprey/simulation/engines/**": "the engine plug-ins translate wiring into engine words",
    "packages/osprey-pyorbit/**": "an engine package translates wiring into its engine's words",
    "packages/osprey-dt4acc/**": "an engine package translates wiring into its engine's words",
    "packages/osprey-connectors/src/osprey_connectors/simulation/engines.py": (
        "the engine plug-in contract's protocol table names the engine words a plug-in reads"
    ),
    "packages/osprey-facility/src/osprey_facility/layers/**": "the importers author a model's wiring in its engine's words",
    "packages/osprey-facility/src/osprey_facility/entries/**": (
        "an upgrade entry finds and moves the engine blocks an older facility authored"
    ),
    "packages/osprey-facility/tests/osprey_facility_tests/test_*_entry.py": (
        "the upgrade entries' tests author the engine blocks an older facility held"
    ),
    "src/osprey/templates/**/data/**": "a shipped facility definition states its engine blocks",
    "src/osprey/templates/facilities/**": "a shipped facility definition states its engine blocks",
    "src/osprey/apps/sdk/testing/**": "the SDK's synthetic facility trees state their engine blocks",
    "src/osprey/facility/views/facts.py": (
        "its one served-quantity table names each single-pass quantity by the binding's "
        "attribute and axis words, which a binding's role and plane cannot tell apart"
    ),
    "src/osprey/interfaces/lattice_dashboard/state.py": "walks the pyAT elements of a deck",
    "src/osprey/interfaces/lattice_dashboard/workers/**": "walk the pyAT elements of a deck",
    "scripts/facility_demo/**": "the demo generator authors the example facility's decks in the engine's format",
    "packages/osprey-facility/tests/osprey_facility_tests/test_fixture_mappings.py": (
        "pins the engine blocks each fixture mapping authors"
    ),
    "packages/osprey-facility/tests/osprey_facility_tests/test_layer_pyaml_mapping.py": (
        "pins the engine blocks the pyaml mapping authors"
    ),
    "packages/osprey-facility/tests/osprey_facility_tests/test_measurement_single_pass.py": (
        "its stand-in engine plug-in reads, and its line model wires, the engine blocks"
    ),
}


def engine_word_hits(root: Path, zones: Mapping[str, str] = ENGINE_ZONES) -> list[str]:
    """Every ``path:line`` under ``root`` outside ``zones`` naming an engine word."""
    includes = [f":(glob){path}/**/*.py" for path in ENGINE_SCAN_PATHS]
    excludes = [f":(exclude,glob){glob}" for glob in zones]
    result = subprocess.run(
        [
            "git",
            "grep",
            "--untracked",
            "-I",
            "-n",
            "-P",
            "-e",
            ENGINE_WORDS,
            "--",
            *includes,
            *excludes,
        ],
        cwd=root,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode in (0, 1), result.stderr
    return sorted(":".join(line.split(":", 2)[:2]) for line in result.stdout.splitlines() if line)


@pytest.mark.parametrize("text", ["KickAngle", "PolynomA", "PolynomB", "'axis'", '"axis"'])
def test_engine_words_pattern_finds_the_words(text: str) -> None:
    assert re.search(ENGINE_WORDS, text) is not None


@pytest.mark.parametrize("text", ["axis", "x_axis", "PolynomC", "KickAngles", "'axes'"])
def test_engine_words_pattern_leaves_other_words(text: str) -> None:
    assert re.search(ENGINE_WORDS, text) is None


def test_a_planted_engine_word_under_the_connectors_is_flagged(tmp_path: Path) -> None:
    line = "ATTRIBUTE = 'KickAngle'\n"
    root = _planted_repo(
        tmp_path,
        {
            "packages/osprey-connectors/src/osprey_connectors/simulation/planted.py": line,
            "src/osprey/simulation/engines/planted.py": line,
        },
    )

    assert engine_word_hits(root) == [
        "packages/osprey-connectors/src/osprey_connectors/simulation/planted.py:1"
    ]


def test_engine_words_survive_only_in_their_zones() -> None:
    assert engine_word_hits(REPO_ROOT) == []


# --- the roster's retired word ----------------------------------------------------

#: Where the retired word stays for good, each with why.
RETIRED_ROSTER_READERS: dict[str, str] = {
    "src/osprey/upgrade/entries/006-personas-dir-to-tiers/**": (  # retired-spelling
        "the step that renames the directory"
    ),
    "src/osprey/upgrade/entries/007-personas-dir-to-tiers-by-hand/**": (  # retired-spelling
        "what is left of that rename for a person to do"
    ),
    "src/osprey/upgrade/entries/008-roster-keys-to-tier/**": "the step that renames the keys",
    "src/osprey/upgrade/entries/022-roster-keys-to-tier-by-hand/**": (
        "what is left of that rename for a person to do"
    ),
    "plugins/osprey/skills/deployment-shape/scripts/vocabulary.txt": (
        "the words OSPREY has shipped, old ones included: an older deployment uses them"
    ),
    "tests/cli/test_retired_roster_keys.py": "proves nothing OSPREY writes or reads spells it",
    "tests/cli/test_retired_set_keys.py": "the refusal of a `--set` pair spelling it",
    "tests/cli/test_retired_tier_pins.py": "the refusal of a login's tier pinned under it",
    "tests/fixtures/previous_release_repo/**": "the frozen repo of the previous release",
    "tests/fixtures/previous_release.py": "the previous release's profile text, held as the swap table",
    "CHANGELOG.md": "released notes describe what shipped then",
}

#: Trees a later task still rewords; that task deletes its row.
RETIRED_ROSTER_INTERIM: dict[str, str] = {}

#: A line carrying this is not reported: a data line that must spell the old key.
RETIRED_SPELLING_MARKER = "retired-spelling"

#: The word, spelled without spelling it, for the tests below.
_WORD = "per" + "sona"


def retired_roster_hits(
    root: Path,
    allowed: Mapping[str, str] = {**RETIRED_ROSTER_READERS, **RETIRED_ROSTER_INTERIM},
) -> list[str]:
    """Every tracked ``path:line`` and ``path (name)`` naming the retired word.

    Content lines carrying ``RETIRED_SPELLING_MARKER`` and paths under an
    ``allowed`` glob are not reported.
    """
    excludes = [f":(exclude,glob){glob}" for glob in allowed]
    result = subprocess.run(
        [
            "git",
            "grep",
            "--untracked",
            "-I",
            "-n",
            "-P",
            "-e",
            RETIRED_ROSTER_WORD,
            "--",
            ".",
            *excludes,
        ],
        cwd=root,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode in (0, 1), result.stderr
    hits = [
        ":".join(line.split(":", 2)[:2])
        for line in result.stdout.splitlines()
        if line and RETIRED_SPELLING_MARKER not in line.split(":", 2)[2]
    ]
    paths = subprocess.run(
        [*_LISTED_FILES, "--", ".", *excludes],
        cwd=root,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.splitlines()
    hits += [f"{path} (name)" for path in paths if re.search(RETIRED_ROSTER_WORD, path)]
    return sorted(hits)


def _hit_path(hit: str) -> str:
    return hit.removesuffix(" (name)") if hit.endswith(" (name)") else hit.rsplit(":", 1)[0]


@pytest.mark.parametrize(
    "text",
    [
        _WORD,
        f"{_WORD}s",
        f"default_{_WORD}",
        f"test_{_WORD}_permissions",
        f"effective{_WORD.capitalize()}",
        f"{_WORD.capitalize()}Card",
        f"per-{_WORD}",
        _WORD.upper(),
    ],
)
def test_retired_roster_word_finds_the_word(text: str) -> None:
    assert re.search(RETIRED_ROSTER_WORD, text) is not None


@pytest.mark.parametrize(
    "text", ["personal", "Personal", "PERSONAL", "personality", "impersonate", "personally"]
)
def test_retired_roster_word_leaves_other_words(text: str) -> None:
    assert re.search(RETIRED_ROSTER_WORD, text) is None


def test_a_planted_retired_word_is_flagged(tmp_path: Path) -> None:
    root = _planted_repo(
        tmp_path,
        {
            "packages/osprey-connectors/src/planted.py": f"KIND = '{_WORD}'\n",
            ".github/workflows/ci.yml": f"# one {_WORD} image\n",
            "tests/interfaces/planted.test.mjs": f"// a per-{_WORD} key\n",
            f"{_WORD}s/x.yml": "kind: tier\n",
            "src/marked.py": f"KEY = '{_WORD}s'  # {RETIRED_SPELLING_MARKER}\n",
            "CHANGELOG.md": f"- the {_WORD} catalog\n",
            "src/clean.py": "PERSONAL = 'personal personality'\n",
        },
    )

    assert retired_roster_hits(root) == [
        ".github/workflows/ci.yml:1",
        "packages/osprey-connectors/src/planted.py:1",
        f"{_WORD}s/x.yml (name)",
        "tests/interfaces/planted.test.mjs:1",
    ]


def test_no_tracked_file_names_the_retired_word() -> None:
    assert retired_roster_hits(REPO_ROOT) == []


def test_every_retired_word_allowlist_entry_still_matches() -> None:
    stale = stale_allowlist_rows(
        REPO_ROOT,
        {**RETIRED_ROSTER_READERS, **RETIRED_ROSTER_INTERIM},
        retired_roster_hits,
        _hit_path,
    )
    assert stale == [], f"allowlist rows that cover no hit any more, delete them: {stale}"


# --- the site example name --------------------------------------------------------

#: The core text the site example name never enters.
SITE_SCAN_PATHS: tuple[str, ...] = ("src", "packages", "docs", "plugins", "README.md")


def site_example_hits(root: Path) -> list[str]:
    """Every ``path:line`` under ``SITE_SCAN_PATHS`` naming the site example name."""
    result = subprocess.run(
        [
            "git",
            "grep",
            "--untracked",
            "-I",
            "-n",
            "-P",
            "-e",
            SITE_EXAMPLE_WORD,
            "--",
            *SITE_SCAN_PATHS,
        ],
        cwd=root,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode in (0, 1), result.stderr
    return sorted(":".join(line.split(":", 2)[:2]) for line in result.stdout.splitlines() if line)


@pytest.mark.parametrize("text", ["als-assistant", "~/deployments/als-assistant/tiers"])
def test_site_example_word_finds_the_name(text: str) -> None:
    assert re.search(SITE_EXAMPLE_WORD, text) is not None


@pytest.mark.parametrize("text", ["my-assistant", "als-assistants-guide", "pals-assistant"])
def test_site_example_word_leaves_other_words(text: str) -> None:
    assert re.search(SITE_EXAMPLE_WORD, text) is None


def test_a_planted_site_example_is_flagged(tmp_path: Path) -> None:
    line = "osprey init als-assistant\n"
    root = _planted_repo(
        tmp_path,
        {
            "src/x.py": line,
            "docs/x.rst": line,
            "plugins/x/SKILL.md": line,
            "tests/x.py": line,
            "CHANGELOG.md": line,
        },
    )

    assert site_example_hits(root) == ["docs/x.rst:1", "plugins/x/SKILL.md:1", "src/x.py:1"]


def test_no_core_text_names_the_site_example() -> None:
    assert site_example_hits(REPO_ROOT) == []


# --- the retired two-kind phrase --------------------------------------------------

#: The core text the phrase never enters.
TWO_KIND_SCAN_PATHS: tuple[str, ...] = ("src", "docs/source", "plugins")

#: Where the phrase stays for good, each with why.
RETIRED_TWO_KIND_READERS: dict[str, str] = {}


def phrase_hits(root: Path, phrase: Phrase, pathspecs: list[str]) -> list[str]:
    """Every tracked text file's ``path:line`` where *phrase* starts in its folded text.

    ``git grep`` reads one line at a time, so the files are listed by git and
    each is folded and matched here. A file that is not text is skipped, as
    ``git grep -I`` skips it; hits starting on one line are one entry.
    """
    paths = subprocess.run(
        [*_LISTED_FILES, "-z", "--", *pathspecs],
        cwd=root,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.split("\0")
    hits: set[str] = set()
    for path in filter(None, paths):
        file = root / path
        if not file.is_file():
            continue
        data = file.read_bytes()
        if b"\0" in data[:8000]:
            continue
        folded = fold_lines(data.decode("utf-8", errors="replace"))
        for offset, line in folded.lines():
            for match in re.finditer(phrase, line):
                hits.add(f"{path}:{folded.line_at(offset + match.start())}")
    return sorted(hits)


def two_kind_phrase_hits(
    root: Path, allowed: Mapping[str, str] = RETIRED_TWO_KIND_READERS
) -> list[str]:
    """Every ``path:line`` under ``TWO_KIND_SCAN_PATHS`` naming the two-kind phrase."""
    excludes = [f":(exclude,glob){glob}" for glob in allowed]
    return phrase_hits(root, RETIRED_TWO_KIND_PHRASE, [*TWO_KIND_SCAN_PATHS, *excludes])


@pytest.mark.parametrize(
    "text",
    [
        "a tier or app file",
        "every Tier and App render",
        "the tiers and apps its roster names",
        "tiers or apps share a project",
        "a tier and an app are",
        "one per tier/app",
        "Tier, app and image renders",
        "TIER OR APP",
    ],
)
def test_two_kind_phrase_finds_the_phrase(text: str) -> None:
    assert re.search(RETIRED_TWO_KIND_PHRASE, text) is not None


@pytest.mark.parametrize(
    "text",
    [
        "the login's tier",
        "an app's panel",
        "tiers, apps, and secrets",
        "tier and application",
        "tiers/ and apps/ folders",
        "tiers, apps = _roster_layers(config)",
        "the tier and write switch",
        "framework artifacts, tiers, apps and secrets",
        "data, tiers, apps and watchdogs",
    ],
)
def test_two_kind_phrase_leaves_other_words(text: str) -> None:
    assert re.search(RETIRED_TWO_KIND_PHRASE, text) is None


def test_a_planted_two_kind_phrase_is_flagged(tmp_path: Path) -> None:
    line = "names the tier or app file\n"
    root = _planted_repo(
        tmp_path,
        {
            "src/x.py": line,
            "docs/source/x.rst": line,
            "plugins/x/SKILL.md": line,
            "docs/other/x.md": line,
            "tests/x.py": line,
            "CHANGELOG.md": line,
            "src/clean.py": "# the login's tier; an app's panel\n",
            # Wrapped across lines, each reported at the line the phrase starts on.
            "src/comment.py": "x = 1\n# names the tier\n# or app file\n",
            "src/docstring.py": 'def f():\n    """Names the tier\n    or app file."""\n',
            "docs/source/paragraph.rst": "Intro.\n\nEach tier\nor app file is built.\n",
            "docs/source/directive.rst": ".. note::\n\n   Each tier\n   and app render.\n",
            "plugins/x/quote.md": "> names the tier\n> or app file\n",
            "src/block.js": "/**\n * names the tier\n * or app file\n */\n",
            "src/comment.yaml": "# names the tier\n# or app file\nkey: 1\n",
            "src/twice.py": "# tier or app; tier\n# or app\n",
            # Broken by a blank line or a list bullet: stays clean.
            "docs/source/break.rst": "The tier\n\nAnd app files are built.\n",
            "plugins/x/list.md": "Kinds:\n\n- a tier\n- and an app\n",
        },
    )

    assert two_kind_phrase_hits(root) == [
        "docs/source/directive.rst:3",
        "docs/source/paragraph.rst:3",
        "docs/source/x.rst:1",
        "plugins/x/SKILL.md:1",
        "plugins/x/quote.md:1",
        "src/block.js:2",
        "src/comment.py:2",
        "src/comment.yaml:1",
        "src/docstring.py:2",
        "src/twice.py:1",
        "src/x.py:1",
    ]


def test_no_core_text_names_the_two_kind_phrase() -> None:
    assert two_kind_phrase_hits(REPO_ROOT) == []


def test_every_two_kind_allowlist_entry_still_matches() -> None:
    stale = stale_allowlist_rows(REPO_ROOT, RETIRED_TWO_KIND_READERS, two_kind_phrase_hits)
    assert stale == [], f"allowlist rows that cover no hit any more, delete them: {stale}"


def test_a_two_kind_allowlist_row_that_covers_no_hit_is_stale(tmp_path: Path) -> None:
    """The ratchet above has nothing to check while its allowlist is empty; this
    is the check it runs once a row is added."""
    root = _planted_repo(
        tmp_path, {"src/x.py": "names the tier or app file\n", "src/nomatch/x.py": "clean\n"}
    )
    allowed = {"src/x.py": "keeps the phrase", "src/nomatch/**": "keeps nothing"}

    assert stale_allowlist_rows(root, allowed, two_kind_phrase_hits) == ["src/nomatch/**"]


# --- the retired built-in-app phrase ----------------------------------------------

#: The core text the phrase never enters.
BUILT_IN_APP_SCAN_PATHS: tuple[str, ...] = ("src/osprey", "docs/source", "plugins")

#: Where the phrase stays for good, each with why.
RETIRED_BUILT_IN_APP_READERS: dict[str, str] = {}


def built_in_app_phrase_hits(
    root: Path, allowed: Mapping[str, str] = RETIRED_BUILT_IN_APP_READERS
) -> list[str]:
    """Every ``path:line`` under ``BUILT_IN_APP_SCAN_PATHS`` calling a built-in an app."""
    excludes = [f":(exclude,glob){glob}" for glob in allowed]
    return phrase_hits(root, RETIRED_BUILT_IN_APP_PHRASE, [*BUILT_IN_APP_SCAN_PATHS, *excludes])


@pytest.mark.parametrize(
    "text",
    [
        "the channel-finder app runs",
        "the Channel Finder app",
        "the shipped ARIEL app",
        "for the logbook app",
        "the knowledge app is the graph",
        "the Bluesky app",
        "the bundled logbook, knowledge and channel-finder apps",
        "the knowledge and logbook apps",
        "LOGBOOK APP",
    ],
)
def test_built_in_app_phrase_finds_the_phrase(text: str) -> None:
    assert re.search(RETIRED_BUILT_IN_APP_PHRASE, text) is not None


@pytest.mark.parametrize(
    "text",
    [
        "the channel finder reads it",
        "the channel-finder login",
        "the logbook login's render",
        '<div class="app-container" id="ariel-app">',
        "the bluesky-app fixture",
        "knowledge-app-mcp",
        "Create the Channel Finder FastAPI application",
        "the logbook application",
        "an app's panel",
        "the knowledge graph app",
    ],
)
def test_built_in_app_phrase_leaves_other_words(text: str) -> None:
    assert re.search(RETIRED_BUILT_IN_APP_PHRASE, text) is None


def test_a_planted_built_in_app_phrase_is_flagged(tmp_path: Path) -> None:
    line = "the channel-finder app reads it\n"
    root = _planted_repo(
        tmp_path,
        {
            "src/osprey/x.py": line,
            "docs/source/x.rst": line,
            "plugins/x/SKILL.md": line,
            "src/other/x.py": line,
            "docs/other/x.md": line,
            "tests/x.py": line,
            "changelog.d/x.changed.md": line,
            "src/osprey/clean.py": "# the channel finder; the channel-finder login\n",
            "src/osprey/ident.html": '<div id="ariel-app"></div>\n',
            # Wrapped across lines, reported at the line the phrase starts on.
            "src/osprey/comment.py": "x = 1\n# the shipped ARIEL\n# app ingests\n",
            "docs/source/paragraph.rst": "Intro.\n\nThe bundled logbook and knowledge\napps are built.\n",
        },
    )

    assert built_in_app_phrase_hits(root) == [
        "docs/source/paragraph.rst:3",
        "docs/source/x.rst:1",
        "plugins/x/SKILL.md:1",
        "src/osprey/comment.py:2",
        "src/osprey/x.py:1",
    ]


def test_no_core_text_calls_a_built_in_an_app() -> None:
    assert built_in_app_phrase_hits(REPO_ROOT) == []


def test_every_built_in_app_allowlist_entry_still_matches() -> None:
    stale = stale_allowlist_rows(REPO_ROOT, RETIRED_BUILT_IN_APP_READERS, built_in_app_phrase_hits)
    assert stale == [], f"allowlist rows that cover no hit any more, delete them: {stale}"


def test_a_built_in_app_allowlist_row_that_covers_no_hit_is_stale(tmp_path: Path) -> None:
    """The ratchet above has nothing to check while its allowlist is empty; this
    is the check it runs once a row is added."""
    root = _planted_repo(
        tmp_path,
        {"src/osprey/x.py": "the channel-finder app reads it\n", "src/nomatch/x.py": "clean\n"},
    )
    allowed = {"src/osprey/x.py": "keeps the phrase", "src/nomatch/**": "keeps nothing"}

    assert stale_allowlist_rows(root, allowed, built_in_app_phrase_hits) == ["src/nomatch/**"]
