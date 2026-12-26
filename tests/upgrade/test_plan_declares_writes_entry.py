"""The guided entry about a plan that says it writes nothing and moves a channel.

The plan loader says which plans a deployment has, and the check every launch
passes says which of them it refuses. The entry lists a plan file when it can see
that the launch may be refused, and each answer of the guide ends the list.
"""

from __future__ import annotations

import os
import re
import shutil
import warnings
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest

from osprey.services.bluesky_bridge import plan_loader
from osprey.services.bluesky_bridge.plan_metadata import (
    PlanMetadataError,
    parse_plan_metadata_dict,
)
from osprey.services.bluesky_bridge.plan_types import PlanSpec
from osprey.upgrade.stamp import DEPLOYMENT_ENTRIES
from osprey_facility.ledger import load_entry_function, load_ledger, verify_examples
from tests.services.bluesky_bridge._bridge_state import reset_bridge_state
from tests.upgrade.entry_steps import git_repository, snapshot, write_file

ENTRY = DEPLOYMENT_ENTRIES / "051-plan-declares-writes"
PLAN = "plans/nudge.py"

#: What a launch of a plan ends in.
RUNS, REFUSED, NOT_LOADED = "runs", "refused", "not loaded"

remaining: Callable[[Path], list[str]] = load_entry_function(ENTRY / "check.py", "remaining")


@pytest.fixture(autouse=True)
def _bridge(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[None]:
    """A bridge that knows the plans of the test's deployment and no others."""
    monkeypatch.delenv("BLUESKY_PLAN_MODULE", raising=False)
    monkeypatch.setattr(plan_loader, "_SHIPPED_PLANS_DIR", tmp_path / "none")
    reset_bridge_state()
    yield
    reset_bridge_state()


@pytest.fixture
def root(tmp_path: Path) -> Path:
    path = tmp_path / "repo"
    path.mkdir()
    return path


def _plan(
    *,
    writes: str | None = '"writes": False',
    field: str = "MovableChannel",
    imports: str = "",
    sets: bool = True,
) -> str:
    """A plan file that takes one channel through *field* and moves it, or only reads it."""
    moved = "Msg('set', device, 1.0)" if sets else "Msg('read', device)"
    return (
        "from bluesky.utils import Msg\n"
        "from pydantic import BaseModel\n"
        f"{imports or f'from osprey.services.bluesky_bridge.plan_fields import {field}'}\n"
        "PLAN_METADATA = {\n"
        '    "name": "nudge",\n'
        '    "description": "One plan.",\n'
        f"{'' if writes is None else f'    {writes},'}\n"
        "}\n"
        "class PARAMS(BaseModel):\n"
        f"    channel: {field}\n"
        "def build_plan(devices, params):\n"
        "    given = params.channel\n"
        "    device = devices[given if isinstance(given, str) else given[0]]\n"
        f"    yield {moved}\n"
    )


def _launch(root: Path, monkeypatch: pytest.MonkeyPatch, *, many: bool = False) -> str:
    """What the bridge makes of the plan ``nudge`` in the ``plans/`` of *root*."""
    monkeypatch.setenv("BLUESKY_PLAN_DIRS", str(root / "plans"))
    reset_bridge_state()
    plans = plan_loader.get_facility_plans().plans
    return _outcome(plans["nudge"], many=many) if "nudge" in plans else NOT_LOADED


def _outcome(spec: PlanSpec, *, many: bool = False) -> str:
    """Whether the check each launch passes lets *spec* move one channel."""
    pytest.importorskip("ophyd_async")
    from osprey.services.bluesky_bridge.devices.mock import MockSettable
    from osprey.services.bluesky_bridge.plan_writes import (
        UndeclaredWriteError,
        held_to_declaration,
    )

    params = spec.schema.model_validate({"channel": ["COR:SP"] if many else "COR:SP"})
    # As the worker reads it: a plan without metadata declares nothing.
    declares = spec.metadata is not None and spec.metadata.writes
    launch = held_to_declaration(
        spec.name, declares, spec.plan({"COR:SP": MockSettable(name="COR:SP")}, params)
    )
    try:
        list(launch)
    except UndeclaredWriteError:
        return REFUSED
    return RUNS


def test_the_entry_and_its_examples_hold() -> None:
    entries, problems = load_ledger(DEPLOYMENT_ENTRIES, "deployment")
    assert problems == []
    [entry] = [entry for entry in entries if entry.path == ENTRY]
    assert (entry.format, entry.kind) == (51, "guided")
    assert verify_examples(entry) == []


@pytest.mark.parametrize("example", ["listed", "done"])
def test_the_plans_of_the_examples_load(
    example: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    plans = tmp_path / "plans"
    shutil.copytree(ENTRY / "example" / example / "before" / "plans", plans)
    names = sorted(path.stem for path in plans.glob("*.py"))
    monkeypatch.setenv("BLUESKY_PLAN_DIRS", str(plans))
    assert sorted(plan_loader.get_facility_plans().plans) == names


# --- which plans are listed ---------------------------------------------------------------

_FIELDS = "osprey.services.bluesky_bridge.plan_fields"


@pytest.mark.parametrize(
    "field", ["MovableChannel", "MovableChannels", "OptionalMovableChannel", "'MovableChannel'"]
)
def test_a_plan_that_says_false_and_moves_a_channel_is_listed(
    root: Path, monkeypatch: pytest.MonkeyPatch, field: str
) -> None:
    kind = field.strip("'")
    write_file(root, PLAN, _plan(field=field, imports=f"from {_FIELDS} import {kind}"))
    assert _launch(root, monkeypatch, many=kind.endswith("s")) == REFUSED
    assert remaining(root) == [
        f"`{PLAN}` line 7 says the plan writes nothing, and line 10 takes a channel to move "
        f'(`{kind}`): state `"writes": True`, or use the readable type when the plan only '
        "reads that channel."
    ]


@pytest.mark.parametrize(
    ("field", "imports"),
    [
        ("Moved", f"from {_FIELDS} import MovableChannel as Moved"),
        ("fields.MovableChannel", f"import {_FIELDS} as fields"),
        (
            "fields.MovableChannel",
            "from osprey.services.bluesky_bridge import plan_fields as fields",
        ),
    ],
)
def test_a_movable_type_under_another_name_is_found(
    root: Path, monkeypatch: pytest.MonkeyPatch, field: str, imports: str
) -> None:
    write_file(root, PLAN, _plan(field=field, imports=imports))
    assert _launch(root, monkeypatch) == REFUSED
    [line] = remaining(root)
    assert "(`MovableChannel`)" in line


@pytest.mark.parametrize(
    "value",
    ["False", "0", "0.0", "'false'", "'No'", "'OFF'", "'f'", "'n'", "'0'", "b'false'"]
    + ["True", "1", "'true'", "'yes'", "'on'", "'t'", "'y'", "'1'", "b'true'"]
    + ["None", "''", "' no '", "2", "[]", "0j", "b'\\xff'"],
)
def test_a_value_is_false_when_the_plan_loader_takes_it_for_false(root: Path, value: str) -> None:
    raw = {"name": "nudge", "description": "One plan.", "writes": eval(value)}
    try:
        false = not parse_plan_metadata_dict(raw, source="nudge").writes
    except PlanMetadataError:
        false = False
    write_file(root, PLAN, _plan(writes=f'"writes": {value}'))
    assert bool(remaining(root)) is false


@pytest.mark.parametrize(
    ("writes", "listed", "outcome"),
    [
        ('"writes": True, "writes": False', True, REFUSED),
        ('"writes": False, "writes": True', False, RUNS),
        ('**{"writes": True}, "writes": False', True, REFUSED),
        ('"writes": False, **{"writes": True}', False, RUNS),
        (None, False, NOT_LOADED),
    ],
)
def test_the_last_statement_of_writes_counts(
    root: Path, monkeypatch: pytest.MonkeyPatch, writes: str | None, listed: bool, outcome: str
) -> None:
    write_file(root, PLAN, _plan(writes=writes))
    assert _launch(root, monkeypatch) == outcome
    assert bool(remaining(root)) is listed


@pytest.mark.parametrize(
    ("more", "listed", "outcome"),
    [
        ('PLAN_METADATA = {**PLAN_METADATA, "writes": True}\n', False, RUNS),
        ('PLAN_METADATA: dict = {**PLAN_METADATA, "writes": False}\n', True, REFUSED),
        ("PLAN_METADATA: dict\n", True, REFUSED),
        ("def later():\n    PLAN_METADATA = {'writes': True}\n", True, REFUSED),
    ],
)
def test_the_last_metadata_of_the_module_counts(
    root: Path, monkeypatch: pytest.MonkeyPatch, more: str, listed: bool, outcome: str
) -> None:
    write_file(root, PLAN, _plan() + more)
    assert _launch(root, monkeypatch) == outcome
    assert bool(remaining(root)) is listed


@pytest.mark.parametrize(
    ("source", "outcome"),
    [
        (_plan(writes='"writes": True'), RUNS),
        (_plan(field="ReadableChannel", sets=False), RUNS),
        # An import alone takes no channel.
        (
            _plan(
                field="ReadableChannel",
                imports=f"from {_FIELDS} import MovableChannel, ReadableChannel",
                sets=False,
            ),
            RUNS,
        ),
        # A triggered channel is new in this release, and the loader names the contradiction.
        (_plan(field="TriggeredChannel"), NOT_LOADED),
    ],
)
def test_a_plan_with_nothing_to_say_is_not_listed(
    root: Path, monkeypatch: pytest.MonkeyPatch, source: str, outcome: str
) -> None:
    write_file(root, PLAN, source)
    assert _launch(root, monkeypatch) == outcome
    assert remaining(root) == []


# --- the two answers ----------------------------------------------------------------------


def _guide() -> str:
    return (ENTRY / "guide.md").read_text(encoding="utf-8")


def test_yes_ends_the_list_and_the_plan_runs(root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    [answer] = re.findall(r"```python\n\s*(.+),\n\s*```", _guide())
    write_file(root, PLAN, _plan(writes=answer))
    assert remaining(root) == []
    assert _launch(root, monkeypatch) == RUNS


_READABLE = dict(re.findall(r"\| `(\w*Movable\w+)` \| `(\w+)` \|", _guide()))


@pytest.mark.parametrize("field", ["MovableChannel", "MovableChannels", "OptionalMovableChannel"])
def test_no_ends_the_list_and_the_plan_reads_the_same_channel(
    root: Path, monkeypatch: pytest.MonkeyPatch, field: str
) -> None:
    many = field.endswith("s")
    source = _plan(field=field, sets=False)
    write_file(root, PLAN, source)
    assert remaining(root)
    assert _launch(root, monkeypatch, many=many) == RUNS
    write_file(root, PLAN, source.replace(field, _READABLE[field]))
    assert remaining(root) == []
    assert _launch(root, monkeypatch, many=many) == RUNS


# --- the plans the note says to check by hand ---------------------------------------------


def test_a_plan_that_moves_a_readable_channel_is_refused_and_not_listed(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    write_file(root, PLAN, _plan(field="ReadableChannel"))
    assert _launch(root, monkeypatch) == REFUSED
    assert remaining(root) == []


def test_a_plan_of_the_plan_module_needs_metadata(root: Path) -> None:
    def module(metadata: str) -> str:
        fields = f"from {_FIELDS} import MovableChannel"
        types = "from osprey.services.bluesky_bridge.plan_types import PlanSpec"
        source = _plan(imports=f"{fields}\n{types}").partition("PLAN_METADATA")
        body = source[2].partition("}\n")[2]
        return (
            f"{source[0]}from osprey.services.bluesky_bridge.plan_metadata import PlanMetadata\n"
            f"{body}"
            "PLANS = {'nudge': PlanSpec(name='nudge', plan=build_plan, schema=PARAMS, "
            f"description='One plan.'{metadata})}}\n"
            "def get_devices():\n    return {}\n"
        )

    def outcome(name: str, metadata: str) -> str:
        path = write_file(root, name, module(metadata))
        return _outcome(plan_loader.load_facility_plans(str(path)).plans["nudge"])

    assert outcome("ops/plain.py", "") == REFUSED
    assert remaining(root) == []
    stated = "metadata=PlanMetadata(name='nudge', description='One plan.', writes=True)"
    assert outcome("ops/stated.py", f", {stated}") == RUNS


# --- which files are read -----------------------------------------------------------------


def test_every_python_file_of_the_repository_is_read(root: Path) -> None:
    for rel in ("plans/b.py", "plans/a.py", "ops/build/x.py", "top.py", "apps/trim/plans/t.py"):
        write_file(root, rel, _plan())
    git_repository(root / "shared")
    write_file(root, "shared/s.py", _plan())
    assert [line.split("`")[1] for line in remaining(root)] == [
        "top.py",
        "apps/trim/plans/t.py",
        "ops/build/x.py",
        "plans/a.py",
        "plans/b.py",
        "shared/s.py",
    ]


def test_what_the_build_and_the_agent_write_is_not_read(root: Path) -> None:
    for rel in ("build/a.py", "var/a.py", ".venv/a.py", "plans/.old/a.py", "plans/notes.txt"):
        write_file(root, rel, _plan())
    write_file(root, "plans/a.py/inside.txt", "a directory")
    assert remaining(root) == []


def test_links_are_read_as_files_and_not_followed_as_directories(
    root: Path, tmp_path: Path
) -> None:
    write_file(tmp_path, "elsewhere/a.py", _plan())
    (root / "plans").mkdir()
    (root / "plans" / "a.py").symlink_to(tmp_path / "elsewhere" / "a.py")
    (root / "plans" / "gone.py").symlink_to(tmp_path / "gone.py")
    (root / "loop").symlink_to(root)
    (root / "linked").symlink_to(tmp_path / "elsewhere")
    [line] = remaining(root)
    assert line.startswith("`plans/a.py` ")


@pytest.mark.parametrize(
    "fault",
    [
        b"\ndef (:\n",
        "\nx = 'Z\u00fcrich'\n".encode("latin-1"),
        b"\nx = '\0'\n",
        b"\nx = " + b"(" * 9999,
    ],
    ids=["syntax", "encoding", "nul", "nesting"],
)
def test_a_file_that_is_no_python_is_named_only_when_it_holds_plan_metadata(
    root: Path, fault: bytes
) -> None:
    for name, text in {
        "plan.py": _plan(writes='"writes": True'),
        "comment.py": "x = 1  # PLAN_METADATA\n",
        "other.py": "x = 1\n",
    }.items():
        (root / name).write_bytes(text.encode() + fault)
    assert remaining(root) == [
        "`plan.py` holds `PLAN_METADATA` and is not valid Python: repair the file, or delete it."
    ]


@pytest.mark.skipif(os.geteuid() == 0, reason="root reads every file")
def test_a_file_nobody_may_read_is_named(root: Path) -> None:
    path = write_file(root, PLAN, _plan())
    path.chmod(0)
    [line] = remaining(root)
    assert line.startswith(f"`{PLAN}` cannot be read")


def test_no_plan_file_is_run_or_changed(root: Path, capfd: pytest.CaptureFixture[str]) -> None:
    write_file(root, PLAN, "raise SystemExit\nx = '\\d'\n" + _plan())
    before = snapshot(root)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert len(remaining(root)) == 1
    assert snapshot(root) == before
    assert capfd.readouterr() == ("", "")
