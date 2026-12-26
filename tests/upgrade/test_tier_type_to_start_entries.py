"""A login file's ``control_system.type`` becomes the target its sessions start on.

The type is the deployment's. ``tier-type-to-start`` rewrites the one key of a
login file whose type names a target, in place; every other login file that
sets a type is left byte for byte and listed by ``tier-type-to-start-by-hand``.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from osprey.cli.build_profile_start import TYPE_KEY
from osprey.upgrade.stamp import DEPLOYMENT_ENTRIES
from osprey_facility.ledger import load_entry_function
from tests.upgrade.entry_steps import write_file

STEP = DEPLOYMENT_ENTRIES / "018-tier-type-to-start" / "step.py"
CHECK = DEPLOYMENT_ENTRIES / "028-tier-type-to-start-by-hand" / "check.py"
START_KEY = "control_system.target_switch.start"
LOGIN = "tiers/operator.yml"


def _plan(root: Path) -> dict[str, bytes | None]:
    return load_entry_function(STEP, "plan")(root)  # type: ignore[return-value]


def _remaining(root: Path) -> list[str]:
    return load_entry_function(CHECK, "remaining")(root)  # type: ignore[return-value]


@pytest.mark.parametrize(
    ("connector", "target"),
    [("epics", "live"), ("virtual_accelerator", "va"), ("standin", "standin")],
)
def test_a_login_type_becomes_the_login_start_in_its_place(
    tmp_path: Path, connector: str, target: str
) -> None:
    text = (
        "name: operator\r\nconfig:\r\n  a:   1\r\n"
        "  {}: {}   # caf\u00e9 \U0001f600\r\n  z: [1,  2]\r\n"
    )
    path = write_file(tmp_path, LOGIN, text.format(TYPE_KEY, connector))

    changes = _plan(tmp_path)

    assert changes == {LOGIN: text.format(START_KEY, target).encode("utf-8")}
    path.write_bytes(changes[LOGIN] or b"")
    assert _plan(tmp_path) == {}
    assert _remaining(tmp_path) == []


def test_only_login_files_are_read(tmp_path: Path) -> None:
    text = f"config:\n  {TYPE_KEY}: epics\n"
    for rel in ("profile.yml", "profiles/night.yml", "tiers/notes.yaml", "tiers/.draft.yml"):
        write_file(tmp_path, rel, text)

    assert _plan(tmp_path) == {}
    assert _remaining(tmp_path) == []


@pytest.mark.parametrize(
    ("text", "says"),
    [
        (f"config:\n  {TYPE_KEY}: mock\n", "names no start"),
        (f"config:\n  {TYPE_KEY}:\n", "names no start"),
        (f"config:\n  {TYPE_KEY}: [epics]\n", "names no start"),
        (f"config:\n  {TYPE_KEY}: &t epics\n", f"{START_KEY}: live"),
        (f"x: &t epics\nconfig:\n  {TYPE_KEY}: *t\n", f"{START_KEY}: live"),
        ("config:\n  control_system:\n    type: epics\n", f"{START_KEY}: live"),
        (f"config:\n  {START_KEY}: standin\n  {TYPE_KEY}: epics\n", "delete the type"),
        (
            f"config:\n  {TYPE_KEY}: epics\n  control_system:\n"
            "    target_switch: {start: standin}\n",
            "delete the type",
        ),
        (
            f"config:\n  <<: {{{START_KEY}: standin}}\n  {TYPE_KEY}: epics\n",
            "delete the type",
        ),
        (f"config:\n  {TYPE_KEY}: epics\n  broken: [\n", "not valid YAML"),
        ("config:\n  control_system:\n    type: epics\n  broken: [\n", "not valid YAML"),
    ],
)
def test_a_type_the_step_cannot_decide_is_left_and_listed(
    tmp_path: Path, text: str, says: str
) -> None:
    write_file(tmp_path, LOGIN, text)

    assert _plan(tmp_path) == {}
    [sentence] = _remaining(tmp_path)
    assert sentence.startswith(f"`{LOGIN}`")
    assert says in sentence


def test_a_type_written_twice_is_left_and_each_is_listed(tmp_path: Path) -> None:
    write_file(tmp_path, LOGIN, f"config:\n  {TYPE_KEY}: epics\n  {TYPE_KEY}: standin\n")

    assert _plan(tmp_path) == {}
    assert len(_remaining(tmp_path)) == 2


def test_a_broken_file_that_sets_no_type_is_not_listed(tmp_path: Path) -> None:
    write_file(tmp_path, LOGIN, f"# {TYPE_KEY}: epics\nconfig:\n  control_system.writes: [\n")

    assert _plan(tmp_path) == {}
    assert _remaining(tmp_path) == []


@pytest.mark.parametrize("place", ["linked file", "linked directory", "other repository"])
def test_a_login_file_outside_this_repository_is_left_and_listed(
    tmp_path: Path, place: str
) -> None:
    root = tmp_path / "repo"
    text = f"config:\n  {TYPE_KEY}: epics\n"
    if place == "other repository":
        write_file(root, LOGIN, text)
        write_file(root, "tiers/.git", "gitdir: elsewhere\n")
    else:
        outside = write_file(tmp_path / "elsewhere", "operator.yml", text)
        link = root / (LOGIN if place == "linked file" else "tiers")
        link.parent.mkdir(parents=True)
        link.symlink_to(outside if place == "linked file" else outside.parent)

    assert _plan(root) == {}
    assert len(_remaining(root)) == 1


def test_an_empty_or_missing_login_directory_is_no_work(tmp_path: Path) -> None:
    assert _plan(tmp_path) == {}
    (tmp_path / "tiers").mkdir()
    write_file(tmp_path, LOGIN, "")
    assert _plan(tmp_path) == {}
    assert _remaining(tmp_path) == []


def test_the_rewritten_login_builds_where_the_old_one_was_refused(tmp_path: Path) -> None:
    from osprey.cli.build_profile_document import _read_profile_document
    from osprey.cli.build_profile_merge import render_document
    from osprey_connectors.errors import BuildProfileError

    host = {"name": "host", "config": {TYPE_KEY: "standin", "control_system.writes": "never"}}
    path = write_file(tmp_path, LOGIN, f"config:\n  {TYPE_KEY}: epics\n")
    with pytest.raises(BuildProfileError, match="deployment decides"):
        render_document(host, yaml.safe_load(path.read_bytes()), LOGIN, layer_path=path)

    path.write_bytes(_plan(tmp_path)[LOGIN] or b"")

    rendered = render_document(
        host, _read_profile_document(path, source=LOGIN), LOGIN, layer_path=path
    )
    assert rendered["config"][TYPE_KEY] == "standin"
    assert rendered["config"][START_KEY] == "live"
