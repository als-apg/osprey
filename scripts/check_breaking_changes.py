#!/usr/bin/env python3
"""Check that every breaking change says how an existing repository gets past it.

A change that breaks a deployment or facility repository ships an upgrade
entry, the folder ``osprey upgrade`` runs. ``check`` compares the working tree
with the last final framework release and reports:

* a breaking change without a valid ``Upgrade entry:`` line. A breaking change
  is a fragment, or a changelog bullet in a section that release does not hold,
  that starts with ``**Breaking change:**``;
* an upgrade entry that release does not hold and no breaking change names;
* a ``config:`` key that release's key manifest lists and today's does not,
  unless an example of a new automatic entry states the key before the step and
  not after it. A guided entry's example shows no result, so it proves nothing.

:data:`BULLET_ROWS` and :data:`KEY_ROWS` answer for what cannot carry its own
answer. A row that answers for nothing is reported too. A row whose bullet or
key the last final release has settled is not judged, so that a tag alone never
turns this check red. It is printed once it can be deleted: a key row at once, a
bullet row when a release of an earlier month holds its section, because until
then the "Upgrading to" page of the docs reads it.

Exit codes: 0 nothing to report; 1 a problem, one per line on stderr; 2 the
clone cannot answer (the tags are missing, or the clone is shallow).
"""

from __future__ import annotations

import argparse
import difflib
import re
import sys
from collections.abc import Collection, Iterator, Mapping
from pathlib import Path
from typing import Any, NamedTuple

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))

from changelog_fragments import (
    BULLET_RE,
    CHANGELOG,
    FRAGMENT_DIR,
    RELEASE_HEADING_RE,
    TREES,
    validate_dir,
)
from check_config_keys import walk_paths
from release_history import (
    ENTRIES,
    TAG_PREFIXES,
    HistoryUnavailable,
    entry_trees,
    final_releases,
    last_final_release,
    text_at,
)

REPO_ROOT = Path(__file__).resolve().parents[1]

#: The first words of every breaking change.
MARKER = "**Breaking change:**"

#: The reasons a change may give for having no entry, as changelog.d/README.md explains them.
REASONS = (
    "Python API only",
    "written by the build",
    "runtime behaviour",
    "example data",
    "command removed",
)

#: The catalog of the ``config:`` keys a release reads.
KEY_MANIFEST = "src/osprey/profiles/config_key_manifest.yml"

_THIS = "scripts/check_breaking_changes.py"
_ENTRY_FILE = "entry.yml"
_UNRELEASED = "Unreleased"
_LINE = re.compile(r"Upgrade entry:(?P<said>.*?)(?:<!--.*-->)?\s*")
_NONE = re.compile(r"none\b\s*(?:\((?P<reason>.*)\))?")
_PLACEHOLDER = re.compile(r"<[^<>]+>")

_WRITE_AN_ENTRY = (
    'the section "Shipping a format change" of '
    "docs/source/reference/contracts/versioned-things.rst says how to write one"
)
_LINE_FORMS = (
    "`Upgrade entry: <row>/<folder>[, <row>/<folder>...]` naming the folders under "
    + " and ".join(f"{directory}/ (row `{row}`)" for row, directory in ENTRIES.items())
    + " that bring an existing repository past the break, or `Upgrade entry: none (<reason>)` "
    f"when no repository has anything to change, with one of the reasons {', '.join(REASONS)}. "
    f"If a repository must change and no folder covers it, {_WRITE_AN_ENTRY}"
)


class Row(NamedTuple):
    """The entries that carry a break, or the reason there is none."""

    entries: tuple[str, ...] = ()
    reason: str = ""


_STANDIN = Row(
    ("deployment/012-live-standin-to-standin", "deployment/024-live-standin-to-standin-by-hand")
)
_BEHAVIOURS = Row(
    (
        "facility/005-behaviours-file",
        "facility/006-behaviours-file-by-hand",
        "facility/007-behaviours-keys",
        "facility/010-behaviours-keys-by-hand",
    )
)
_WIRING = Row(("facility/017-wiring-per-quantity", "facility/018-wiring-per-quantity-by-hand"))
_API = Row(reason="Python API only")
_API_AND_VIEW = Row(reason="Python API, and a view the build writes")

_CONNECTORS = "packages/osprey-connectors"
_FACILITY = "packages/osprey-facility"

#: The breaking bullets a package released without an entry line, each by the
#: tree of its changelog, its section and the words that follow the marker.
BULLET_ROWS: dict[tuple[str, str, str], Row] = {
    (_CONNECTORS, "2026.12.4", "the `short_name` keyword of `write_target_for_tool`"): _API,
    (_CONNECTORS, "2026.12.4", "`types.baseline_target` is renamed"): Row(
        ("deployment/013-serving-served-to-container",)
    ),
    (_CONNECTORS, "2026.12.5", "the active-scenario file records its apply time"): Row(
        ("deployment/046-scenario-apply-time",)
    ),
    (_CONNECTORS, "2026.12.5", "The archive manifest field `seeded_at`"): Row(
        ("deployment/037-archive-generated-until",)
    ),
    (_CONNECTORS, "2026.12.5", "The simulator view's `SeedRecord`"): _API,
    (_CONNECTORS, "2026.12.5", "The simulator view's `seeds.json`"): _BEHAVIOURS,
    (_CONNECTORS, "2026.12.5", "the simulator view's `scenarios.json`"): Row(
        (
            "facility/009-scenario-errors-address-keys",
            "facility/012-scenario-errors-by-location",
            "facility/013-scenario-servers-and-selections",
            "facility/014-stopped-servers",
        )
    ),
    (_CONNECTORS, "2026.12.5", "`simulation.status.STATUS_NO_DECK`"): Row(
        reason="the framework's changelog says the same"
    ),
    (_CONNECTORS, "2026.12.5", "`simulation.state.Overlap`"): Row(
        ("deployment/047-renamed-package-names",)
    ),
    (_CONNECTORS, "2026.12.5", "`IOC_HEALTH_SIGNALS`"): _API_AND_VIEW,
    (_CONNECTORS, "2026.12.5", "`simulation.view.SIMULATED_MODELS_FILE`"): _API_AND_VIEW,
    (_CONNECTORS, "2026.12.5", "The stand-in's connector type"): _STANDIN,
    (_CONNECTORS, "2026.12.5", "`SimulatorView.seed_array`"): _API,
    (_CONNECTORS, "2026.12.5", "`types.machine_kind`"): Row(
        ("deployment/047-renamed-package-names",)
    ),
    (_CONNECTORS, "2026.12.5", "The simulator view's `variables.json`"): _WIRING,
    (_FACILITY, "2026.11.1", "a facility tree is read from new paths"): Row(
        ("facility/002-regroup-facility-tree", "facility/003-regroup-facility-tree-by-hand")
    ),
    (_FACILITY, "2026.11.2", "A further address of a wiring record"): Row(
        ("facility/024-further-address-facts", "facility/025-further-address-facts-by-hand")
    ),
    (_FACILITY, "2026.12.3", "every input of the configuration export"): Row(
        reason="no final framework release read the file names it replaces"
    ),
    (_FACILITY, "2026.12.3", "`osprey_facility.layers.FORMER_HEADER`"): Row(
        ("facility/020-bundled-file-first-line",)
    ),
    (_FACILITY, "2026.12.6", "`facility.json` is now"): Row(reason="written by the build"),
    (_FACILITY, "2026.12.6", "a wiring record is one quantity"): _WIRING,
    (_FACILITY, "2026.12.6", "a channel's simulation is its behaviour"): _BEHAVIOURS,
    (_FACILITY, "2026.12.6", "a scenario's errors are read from `errors`"): Row(
        ("facility/009-scenario-errors-address-keys", "facility/012-scenario-errors-by-location")
    ),
    (_FACILITY, "2026.12.6", "a scenario's `channel_faults`"): Row(
        (
            "facility/008-channel-faults-by-word",
            "facility/011-channel-faults-by-word-by-hand",
            "facility/013-scenario-servers-and-selections",
            "facility/014-stopped-servers",
            "facility/015-scenario-selection-place-or-group",
        )
    ),
    (_FACILITY, "2026.12.6", "a scenario's `start` and `start_on`"): Row(
        ("facility/013-scenario-servers-and-selections", "facility/016-scenario-start-set")
    ),
    (_FACILITY, "2026.12.6", "the build refuses `linear`"): Row(
        ("facility/019-wired-channel-values",)
    ),
    (_FACILITY, "2026.12.6", "the module `osprey_facility.served`"): Row(
        ("deployment/047-renamed-package-names",)
    ),
}

#: The ``config:`` keys that are gone and that no automatic entry's example
#: shows leaving. A row answers for its key and every key below it.
KEY_ROWS: dict[str, Row] = {
    "control_system.connector.live_standin": _STANDIN,
    "phoebus": Row(("deployment/039-phoebus-bridge-keys",)),
    "services.bluesky.live_max_rows_per_run": Row(("deployment/045-live-rows-to-bytes",)),
    "services.live_standin": _STANDIN,
}


class EntryLine(NamedTuple):
    """What the last paragraph of a change says about its upgrade.

    A bullet merged from several changes keeps the line of each, one under the
    other, so both fields may be filled.
    """

    entries: tuple[str, ...]
    reasons: tuple[str, ...]


def entry_line(text: str) -> EntryLine | None:
    """The ``Upgrade entry:`` line that ends the change *text*, as it is written.

    ``None`` when the last paragraph is anything else. The names and reasons are
    not judged. An HTML comment may follow on the line.
    """
    entries: list[str] = []
    reasons: list[str] = []
    for line in re.split(r"\n\s*\n", text.strip())[-1].splitlines():
        match = _LINE.fullmatch(line.strip())
        if match is None:
            return None
        said = match["said"].strip()
        if none := _NONE.fullmatch(said):
            reasons.append((none["reason"] or "").strip())
        else:
            entries += [name.strip() for name in said.split(",") if name.strip()]
    return EntryLine(tuple(entries), tuple(reasons))


class Change(NamedTuple):
    """One fragment, or one bullet of a changelog section."""

    tree: str
    section: str | None
    where: str
    text: str

    @property
    def marked(self) -> bool:
        return self.text.startswith(MARKER)

    @property
    def message(self) -> str:
        """The text after the marker, on one line."""
        return " ".join(self.text.removeprefix(MARKER).split())


class _Report(NamedTuple):
    """What the parts of the check found: the problems, the settled rows, the entries named."""

    problems: list[str]
    settled: list[str]
    named: set[str]


def check(
    repo: Path, bullet_rows: Mapping[tuple[str, str, str], Row], key_rows: Mapping[str, Row]
) -> tuple[list[str], list[str]]:
    """Every problem, and every row that can be deleted."""
    release = last_final_release(repo)
    entries = _entries(repo)
    held = {f"{row}/{folder}" for row in ENTRIES for folder in entry_trees(repo, release, row)}
    new = entries.keys() - held
    changes, unreadable = read_changes(repo, release)
    marked = [change for change in changes if change.marked]
    report = _Report(unreadable, [], set())
    answered = _judge_bullet_rows(repo, release, bullet_rows, marked, entries, report)
    for change in marked:
        line = entry_line(change.text)
        if line is not None:
            report.named.update(line.entries)
            report.problems.extend(
                f"{change.where}: {wrong}" for wrong in _line_problems(line, entries)
            )
        elif change not in answered:
            report.problems.append(_without_line(change))
    _judge_keys(repo, release, new, entries, key_rows, report)
    unmarked = [change for change in changes if not change.marked]
    report.problems.extend(_unnamed(entry, unmarked) for entry in sorted(new - report.named))
    return report.problems, report.settled


# --- the changes --------------------------------------------------------------------


def release_before(repo: Path, version: str) -> str | None:
    """The tag of the newest final framework release of a month before that of *version*."""
    prefix = TAG_PREFIXES["deployment"]
    earlier = [
        tag
        for tag in final_releases(repo, "deployment")
        if _month(tag.removeprefix(prefix)) < _month(version)
    ]
    return earlier[-1] if earlier else None


def _month(version: str) -> tuple[int, int]:
    year, month = version.split(".")[:2]
    return int(year), int(month)


def read_changes(repo: Path, since: str) -> tuple[list[Change], list[str]]:
    """Every change the release tag *since* does not hold, and what cannot be read.

    A change is a fragment, or a bullet of a changelog section that release lacks.
    """
    held = _sections_at(repo, since)
    changes: list[Change] = []
    errors: list[str] = []
    for tree in TREES:
        directory = f"{tree.prefix}{FRAGMENT_DIR}"
        fragments, unread = validate_dir(repo / directory)
        errors += [f"{directory}/{error}" for error in unread]
        changes += [
            Change(tree.root, None, f"{directory}/{found.path.name}", "\n".join(found.lines))
            for found in fragments
        ]
        path = f"{tree.prefix}{CHANGELOG}"
        text = (repo / path).read_text(encoding="utf-8")
        changes += [
            Change(tree.root, section, f"{path}:{number}", bullet)
            for section, number, bullet in _bullets(text)
            if section not in held[tree.root]
        ]
    return changes, errors


def _sections_at(repo: Path, release: str) -> dict[str, set[str]]:
    """The dated sections the changelog of each tree held at *release*, by the tree's root."""
    sections = {}
    for tree in TREES:
        text = text_at(repo, release, f"{tree.prefix}{CHANGELOG}") or ""
        found = (RELEASE_HEADING_RE.match(line) for line in text.splitlines())
        sections[tree.root] = {match["version"] for match in found if match} - {_UNRELEASED}
    return sections


def _bullets(text: str) -> Iterator[tuple[str, int, str]]:
    """The section, first line number and text of each top-level bullet of a changelog."""
    section = ""
    start = 0
    bullet: list[str] = []
    for number, line in enumerate([*text.splitlines(), "#"], start=1):
        starts = BULLET_RE.match(line) or line.startswith("#")
        # A line without indent continues a bullet only inside its paragraph.
        if bullet and not starts and (not line or line.startswith(" ") or bullet[-1]):
            bullet.append(line.removeprefix("  ").rstrip())
            continue
        if bullet:
            yield section, start, "\n".join(bullet)
            bullet = []
        if heading := RELEASE_HEADING_RE.match(line):
            section = heading["version"]
        elif BULLET_RE.match(line):
            start, bullet = number, [line.removeprefix("- ").strip()]


def _without_line(change: Change) -> str:
    message = (
        f"{change.where}: this breaking change does not say how an existing repository gets past "
        f"it. Give it a last paragraph of one line, {_LINE_FORMS}"
    )
    if change.section not in (None, _UNRELEASED):
        message += (
            f". If {change.section} is already published, add a row to BULLET_ROWS in "
            f"{_THIS} instead"
        )
    return message


def _line_problems(line: EntryLine, entries: Mapping[str, str]) -> list[str]:
    """What is wrong with an ``Upgrade entry:`` line."""
    if not line.entries and not line.reasons:
        return [f"its `Upgrade entry:` line is empty. Write {_LINE_FORMS}"]
    return [
        f"its `Upgrade entry:` line names {_no_entry(name, entries)}. Write {_LINE_FORMS}"
        for name in line.entries
        if name not in entries
    ] + [
        f"its `Upgrade entry:` line says `none` with "
        f"{f'the reason `{reason}`' if reason else 'no reason'}. Write `none (<reason>)` with one "
        f"of {', '.join(REASONS)}. If a repository must change, name the entry that changes it; "
        f"{_WRITE_AN_ENTRY}"
        for reason in line.reasons
        if reason not in REASONS
    ]


# --- the entries --------------------------------------------------------------------


def _entries(repo: Path) -> dict[str, str]:
    """Every entry of both ledgers, by ``<row>/<folder>``, with its kind.

    The kind is empty when the entry file does not say; ``check_ledger.py`` reports that.
    """
    return {
        f"{row}/{path.parent.name}": _kind(path)
        for row, directory in ENTRIES.items()
        for path in sorted((repo / directory).glob(f"*/{_ENTRY_FILE}"))
    }


def _kind(path: Path) -> str:
    entry = _yaml(path)
    return str(entry.get("kind", "")) if isinstance(entry, dict) else ""


def _yaml(path: Path) -> Any:
    """What the file holds, or ``None`` when it does not parse, as some examples do on purpose."""
    try:
        return yaml.safe_load(path.read_text(encoding="utf-8"))
    except (yaml.YAMLError, ValueError):
        return None


def _folder(entry: str) -> str:
    row, _, folder = entry.partition("/")
    return f"{ENTRIES[row]}/{folder}"


def _no_entry(name: str, entries: Mapping[str, str]) -> str:
    near = difflib.get_close_matches(name, entries, n=1)
    return f"`{name}`, which is no entry" + (f" (is it `{near[0]}`?)" if near else "")


def _unnamed(entry: str, unmarked: list[Change]) -> str:
    message = (
        f"{_folder(entry)}: no breaking change names this upgrade entry, so the release notes do "
        "not say that a repository must change. End the changelog fragment of the change it "
        f"belongs to with the paragraph `Upgrade entry: {entry}`, and start that fragment with "
        f"`{MARKER}`"
    )
    for change in unmarked:
        line = entry_line(change.text)
        if line is not None and entry in line.entries:
            message += f". {change.where} has the line and lacks the start"
    return message


# --- the keys -----------------------------------------------------------------------


def _judge_keys(
    repo: Path,
    release: str,
    new: Collection[str],
    entries: Mapping[str, str],
    rows: Mapping[str, Row],
    report: _Report,
) -> None:
    """Judge the *rows*, and every key that is gone since *release*."""
    released = text_at(repo, release, KEY_MANIFEST)
    if released is None:
        raise HistoryUnavailable(f"{release} holds no {KEY_MANIFEST} to compare the keys with")
    before = _manifest_keys(released)
    today = _manifest_keys((repo / KEY_MANIFEST).read_text(encoding="utf-8"))
    covered: list[re.Pattern[str]] = []
    for key, row in rows.items():
        label = f"KEY_ROWS row `{key}`"
        at_or_below = _at_or_below(key)
        if not any(map(at_or_below.match, before)):
            report.settled.append(_settled(label, release))
            continue
        covered.append(at_or_below)
        report.named.update(row.entries)
        report.problems.extend(_row_problems(label, row, entries))
        if back := sorted(filter(at_or_below.match, today)):
            report.problems.append(
                f"{label}: {KEY_MANIFEST} lists `{back[0]}`, so the key is not gone; "
                f"delete the row in {_THIS}, or name in it only the keys that are gone"
            )
    # A deployment of that release is past every entry the release holds.
    examples = [
        (_config_paths(after.with_name("before")), _config_paths(after))
        for entry in sorted(new)
        if entries[entry] == "automatic"
        for after in sorted((repo / _folder(entry)).glob("example/*/after"))
    ]
    report.problems.extend(
        _lost(key, release)
        for key in sorted(before - today)
        if not any(pattern.match(key) for pattern in covered)
        and not any(_leaves(key, *example) for example in examples)
    )


def _manifest_keys(text: str) -> set[str]:
    return set(yaml.safe_load(text)["keys"])


def _at_or_below(key: str) -> re.Pattern[str]:
    """Matches *key* and every key below it; a ``<name>`` in it stands for any one segment."""
    literals = map(re.escape, _PLACEHOLDER.split(key))
    return re.compile(rf"{'[^.]+'.join(literals)}(?:\.|$)")


def _leaves(key: str, before: Collection[str], after: Collection[str]) -> bool:
    """Whether an example states *key* before its step and no longer after it."""
    states = _at_or_below(key).match
    return any(map(states, before)) and not any(map(states, after))


def _config_paths(root: Path) -> set[str]:
    """Every dotted key path under ``config:`` in the YAML files below *root*."""
    paths: set[str] = set()
    for path in root.rglob("*"):
        if path.suffix not in (".yml", ".yaml") or not path.is_file():
            continue
        document = _yaml(path)
        if isinstance(document, dict):
            paths.update(walk_paths(document.get("config")))
    return paths


def _lost(key: str, release: str) -> str:
    return (
        f"`{key}`: {release} reads this `config:` key, {KEY_MANIFEST} no longer lists it, and "
        "nothing shows what happens to a deployment that states it. If an automatic upgrade "
        "entry removes or renames the key, state it in an example of that entry, under `config:` "
        "in before/ and no longer in after/. If a guided entry leaves it to a person, or no "
        f"repository could state it, add a row to KEY_ROWS in {_THIS} with the entry or the "
        f"reason. If no entry covers it, {_WRITE_AN_ENTRY}"
    )


# --- the rows -----------------------------------------------------------------------


def row_for(change: Change, rows: Mapping[tuple[str, str, str], Row]) -> Row | None:
    """The row that answers for the breaking *change*, if there is one."""
    return next((row for key, row in rows.items() if _is_bullet(change, key)), None)


def _is_bullet(change: Change, key: tuple[str, str, str]) -> bool:
    tree, section, opening = key
    return (change.tree, change.section) == (tree, section) and change.message.startswith(opening)


def _judge_bullet_rows(
    repo: Path,
    release: str,
    rows: Mapping[tuple[str, str, str], Row],
    marked: list[Change],
    entries: Mapping[str, str],
    report: _Report,
) -> set[Change]:
    """The breaking bullets the *rows* answer for."""
    held = _sections_at(repo, release)
    earlier = release_before(repo, release.removeprefix(TAG_PREFIXES["deployment"]))
    settled = _sections_at(repo, earlier) if earlier else {}
    answered: set[Change] = set()
    for key, row in rows.items():
        tree, section, opening = key
        path = f"{tree}/{CHANGELOG}".removeprefix("/")
        label = f'BULLET_ROWS row "{opening}" ({path}, {section})'
        if section in held[tree]:
            if earlier and section in settled[tree]:
                report.settled.append(_settled(label, earlier))
            continue
        found = [change for change in marked if _is_bullet(change, key)]
        answered.update(found)
        report.named.update(row.entries)
        report.problems.extend(_row_problems(label, row, entries))
        if not found:
            report.problems.append(
                f"{label}: no bullet of that section starts with `{MARKER}` and these words; "
                f"correct the words in {_THIS}, or delete the row if the bullet is gone"
            )
        elif len(found) > 1:
            report.problems.append(
                f"{label}: {len(found)} bullets start with these words; "
                f"add words to the row in {_THIS} until one does"
            )
        elif entry_line(found[0].text) is not None:
            report.problems.append(
                f"{label}: {found[0].where} ends with its own `Upgrade entry:` line; "
                f"delete the row in {_THIS}"
            )
    return answered


def _row_problems(label: str, row: Row, entries: Mapping[str, str]) -> list[str]:
    if bool(row.entries) == bool(row.reason.strip()):
        return [f"{label}: give it either entries or a reason in {_THIS}"]
    return [
        f"{label}: it names {_no_entry(name, entries)}; correct it in {_THIS}"
        for name in row.entries
        if name not in entries
    ]


def _settled(label: str, release: str) -> str:
    return f"{label}: {release} settled it; delete the row in {_THIS}"


def main(argv: list[str] | None = None) -> int:
    """Parse *argv*, run the subcommand, and return the process exit code."""
    parser = argparse.ArgumentParser(
        prog="check_breaking_changes.py",
        description="Check that every breaking change names its upgrade entry.",
    )
    subcommands = parser.add_subparsers(dest="command", required=True)
    subcommands.add_parser("check", help="report every break without an answer")
    parser.parse_args(argv)
    try:
        problems, settled = check(REPO_ROOT, BULLET_ROWS, KEY_ROWS)
    except HistoryUnavailable as error:
        print(error, file=sys.stderr)
        return 2
    for row in settled:
        print(row)
    for problem in problems:
        print(problem, file=sys.stderr)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
