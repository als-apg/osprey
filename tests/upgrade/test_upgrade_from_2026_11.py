"""``osprey upgrade`` on real 2026.11 deployments, from format 1 to current.

The snapshots under ``fixtures/from_2026_11/`` are what ``osprey init <preset>
--preset <preset> --no-git`` of the released 2026.11.0 and 2026.11.1 wrote, one
per shipped preset, each release installed from PyPI with the packages of its
own week and run with an empty environment. They are frozen: nothing
regenerates them. Each is an archive, because the ignore rules of this
repository and of the snapshot itself would drop files of a plain tree
(``.env``, ``var/``, ``*.jpg``). The ``.sha256`` file beside it lists every
path, so a file missing from the archive is seen.

Each deployment is upgraded as a person would: run ``osprey upgrade``, do what
the guide it stops at asks for, and run it again until nothing is left. The
last one is :mod:`tests.upgrade.hand_edited_2026_11`, which gives the shipped
entries work.

A command that fails on one of them fails the test with :data:`TRIPWIRE` first.
``OSPREY_CORPUS_RELEASE=YYYY.M`` judges them all as that release.
"""

from __future__ import annotations

import hashlib
import re
import tarfile
import traceback
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path

import pytest
import yaml
from click.testing import CliRunner, Result

from osprey.apps.loader import check_deployment
from osprey.cli.main import cli
from osprey.cli.variant_selection import (
    VARIANT_SETTING_FILENAME,
    VARIANT_SETTING_KEY,
    known_variants,
)
from osprey.upgrade.stamp import ledger_directory
from osprey_facility.format_stamp import FORMAT_STAMP_NAME
from osprey_facility.ledger import LedgerEntry, load_ledger
from tests.cli._lifecycle_build import invoke_build
from tests.fixtures.machine_repository import commit_all, git_init
from tests.upgrade.entry_steps import snapshot
from tests.upgrade.hand_edited_2026_11 import (
    ANSWERS,
    EXCLUDED_LOGIN,
    HIDDEN_APP,
    lay,
    published_passwords,
)
from tests.upgrade.test_upgrade_scenarios import FACILITY, _assert_current

pytestmark = [pytest.mark.slow]

SNAPSHOTS = Path(__file__).parent / "fixtures" / "from_2026_11"

#: What an unedited deployment of each release and preset asks of a person.
_PASSWORDS = {"034-published-password-defaults": published_passwords}
UNEDITED: dict[str, dict[str, Callable[[Path], None]]] = {
    "hello-world-2026.11.0": {},
    "hello-world-2026.11.1": {},
    "demo-2026.11.0": _PASSWORDS,
    "demo-2026.11.1": _PASSWORDS,
}

DEPLOYMENT_REGROUP = "002-regroup-deployment-root"
HOST_STEPS = "003-regroup-host-steps"

#: The automatic entries the hand-edited deployment leaves no work for. Its
#: clash over the behaviours file is the by-hand entry's to resolve, and it uses
#: the provider `amsc-i2`. Every unedited snapshot applies both.
BEHAVIOURS_FILE = "005-behaviours-file"
STOCK_BLOCK = "042-amsc-i2-stock-block"
UNEDITED_ONLY = {(BEHAVIOURS_FILE, "facility"), (STOCK_BLOCK, "deployment")}

#: The step for the endings of the health channels. It edits only where one block
#: states them for every build, and then leaves nothing to the by-hand entry after
#: it, so no deployment gives both work. The hand-edited one states them in two blocks;
#: :func:`test_one_block_of_health_endings_is_completed_without_a_stop` has one.
HEALTH_ENDINGS = "048-server-health-suffixes"
APPLIED_ELSEWHERE = {*UNEDITED_ONLY, (HEALTH_ENDINGS, "deployment")}

#: The by-hand entry for wiring records of several inputs that state no `setpoint`. No
#: file of 2026.11 holds such a record: `osprey-facility` 2026.12.0 to 2026.12.6 wrote
#: them. The entry has its own tests.
RECORD_SETPOINT = "027-record-setpoint-by-hand"
STOPS_ELSEWHERE = {(RECORD_SETPOINT, "facility")}


# --- what a failure says --------------------------------------------------------------

#: The page and its section that say how to add a ledger entry.
LEDGER_PAGE = "docs/source/reference/contracts/versioned-things.rst"
LEDGER_SECTION = "Shipping a format change"

#: How the failure of a command on a snapshot starts.
TRIPWIRE = (
    "A deployment of the last final release no longer upgrades, so a format change is "
    f'missing its ledger entry. The section "{LEDGER_SECTION}" of {LEDGER_PAGE} says how '
    "to add one."
)


def _assert_worked(command: str, result: Result, *, exit_code: int = 0) -> None:
    """``command`` ended with ``exit_code`` and no crash; its output follows the tripwire."""
    said = result.output
    crash = result.exception
    if crash is not None and not isinstance(crash, SystemExit):
        said += "".join(traceback.format_exception(crash))
    elif result.exit_code == exit_code and "Traceback" not in said:
        return
    raise AssertionError(f"{TRIPWIRE}\n\n{command} exits {result.exit_code}:\n{said}")


# --- running an upgrade to its end ---------------------------------------------------


@dataclass(frozen=True)
class _RunSeen:
    """What one ``osprey upgrade`` printed: entries as ``(name, row)``."""

    output: str
    applied: list[tuple[str, str]]
    stop: tuple[str, str] | None
    notices: list[tuple[str, str]]
    facility_stamped: bool


def _entries(output: str, header: str) -> list[tuple[str, str]]:
    """The entries the section ``header`` of a report names, in order."""
    if f"\n{header}\n" not in output:
        return []
    section = re.split(r"(?m)^(?=\S)", output.split(f"\n{header}\n", 1)[1], maxsplit=1)[0]
    return re.findall(r"(?m)^  (\d{3}-[\w-]+) \((\w+)\)", section)


def _run(repo: Path) -> _RunSeen:
    result = CliRunner().invoke(cli, ["upgrade", "--repo", str(repo)])
    left = _entries(result.output, "Left for you:")
    _assert_worked("osprey upgrade", result, exit_code=1 if left else 0)
    assert len(left) <= 1, result.output
    return _RunSeen(
        output=result.output,
        applied=_entries(result.output, "Applied automatically:"),
        stop=left[0] if left else None,
        notices=_entries(result.output, "Notices:"),
        facility_stamped=(repo / FACILITY / FORMAT_STAMP_NAME).exists(),
    )


def _upgrade_to_current(
    repo: Path, answers: Mapping[str, Callable[[Path], None]]
) -> list[_RunSeen]:
    """Run the upgrade, answer the stop, and repeat until a run leaves nothing.

    Every stop is answered once: a guide whose steps do not clear its own list
    fails here.
    """
    runs = [_run(repo)]
    answered: set[str] = set()
    while (stop := runs[-1].stop) is not None:
        name, _row = stop
        assert name in answers, f"no answer for {name}:\n{runs[-1].output}"
        assert name not in answered, f"{name} is still left:\n{runs[-1].output}"
        answered.add(name)
        answers[name](repo)
        runs.append(_run(repo))
    return runs


def _assert_finished(repo: Path) -> None:
    """The deployment is current, every build of it stands, and no more is to upgrade."""
    check = CliRunner().invoke(cli, ["upgrade", "--check", "--repo", str(repo)])
    _assert_worked("osprey upgrade --check", check)
    _assert_current(repo, repo / FACILITY)

    # `profile.yml` alone is built last, so its build is the one that stays.
    selected = repo / VARIANT_SETTING_FILENAME
    for overlay in [*known_variants(repo), None]:
        if overlay is None:
            selected.unlink(missing_ok=True)
        else:
            selected.write_text(f"{VARIANT_SETTING_KEY}={overlay}\n", encoding="utf-8")
        of = "profile.yml" if overlay is None else f"profiles/{overlay}.yml"
        validated = CliRunner().invoke(cli, ["validate", "--repo", str(repo)])
        _assert_worked(f"osprey validate ({of})", validated)
        _assert_worked(f"osprey build ({of})", invoke_build(repo))

    before = snapshot(repo)
    again = _run(repo)
    assert (again.applied, again.stop, again.notices) == ([], None, [])
    assert snapshot(repo) == before


def _unpack(name: str, into: Path) -> Path:
    """Lay the snapshot ``name`` out as a deployment in ``into``."""
    repo = into / name.rsplit("-", 1)[0]
    repo.mkdir()
    with tarfile.open(SNAPSHOTS / f"{name}.tar.gz") as archive:
        archive.extractall(repo, filter="data")
    return repo


# --- the snapshots -------------------------------------------------------------------


@pytest.mark.parametrize("name", UNEDITED)
def test_a_snapshot_holds_every_path_its_manifest_lists(name: str, tmp_path: Path) -> None:
    repo = _unpack(name, tmp_path)
    found = {}
    for path in repo.rglob("*"):
        rel = path.relative_to(repo).as_posix()
        if path.is_dir():
            found[f"{rel}/"] = "-"
        else:
            found[rel] = hashlib.sha256(path.read_bytes()).hexdigest()
    manifest = (SNAPSHOTS / f"{name}.sha256").read_text(encoding="utf-8")
    listed = dict(reversed(line.split(maxsplit=1)) for line in manifest.splitlines())
    assert found == listed


def test_every_snapshot_is_upgraded() -> None:
    assert {path.name.removesuffix(".tar.gz") for path in SNAPSHOTS.glob("*.tar.gz")} == set(
        UNEDITED
    )


@pytest.mark.parametrize("name", UNEDITED)
def test_an_unedited_deployment_upgrades_validates_and_builds(name: str, tmp_path: Path) -> None:
    repo = _unpack(name, tmp_path)
    runs = _upgrade_to_current(repo, UNEDITED[name])
    assert [run.stop[0] for run in runs if run.stop] == list(UNEDITED[name])
    assert (DEPLOYMENT_REGROUP, "deployment") in runs[0].applied
    assert UNEDITED_ONLY <= {entry for run in runs for entry in run.applied}
    _assert_finished(repo)


# --- the hand-edited deployment ------------------------------------------------------


@dataclass(frozen=True)
class _Walk:
    repo: Path
    runs: list[_RunSeen]


@pytest.fixture(scope="module")
def walked(tmp_path_factory: pytest.TempPathFactory) -> _Walk:
    """The hand-edited deployment, upgraded to current; only its ``build/`` changes after."""
    repo = _unpack("demo-2026.11.0", tmp_path_factory.mktemp("hand-edited"))
    lay(repo)
    return _Walk(repo, _upgrade_to_current(repo, ANSWERS))


def _shipped(kind: str) -> list[tuple[str, str]]:
    """Every shipped entry of ``kind``, the deployment's before the facility's."""

    def named(entry: LedgerEntry) -> tuple[str, str]:
        return f"{entry.format:03d}-{entry.slug}", entry.row

    entries: list[LedgerEntry] = []
    for row in ("deployment", "facility"):
        loaded, errors = load_ledger(ledger_directory(row), row)
        assert not errors
        entries += loaded
    return [named(entry) for entry in entries if entry.kind == kind]


def test_stops_come_in_format_order_and_every_guided_entry_stops_once(walked: _Walk) -> None:
    stops = [run.stop for run in walked.runs if run.stop]
    assert stops == [entry for entry in _shipped("guided") if entry not in STOPS_ELSEWHERE]
    assert [name for name, _row in stops] == list(ANSWERS)


def test_every_automatic_entry_is_applied_in_format_order(walked: _Walk) -> None:
    applied = [entry for run in walked.runs for entry in run.applied]
    assert applied == [entry for entry in _shipped("automatic") if entry not in APPLIED_ELSEWHERE]


def test_the_host_steps_are_shown_in_the_run_that_moves_the_root(walked: _Walk) -> None:
    (moving,) = [run for run in walked.runs if (DEPLOYMENT_REGROUP, "deployment") in run.applied]
    assert [run for run in walked.runs if (HOST_STEPS, "deployment") in run.notices] == [moving]
    # That run stops at the root's own remainder, so the note does not wait for the end.
    assert moving.stop == ("004-regroup-deployment-root-by-hand", "deployment")


def test_the_facility_row_waits_until_the_deployment_row_is_current(walked: _Walk) -> None:
    waiting = [run for run in walked.runs if run.stop and run.stop[1] == "deployment"]
    assert waiting == walked.runs[: len(waiting)]
    for run in waiting:
        assert "  → not reached: the deployment row stopped first\n" in run.output
        assert "facility" not in {row for _name, row in run.applied}
        assert not run.facility_stamped
    first = walked.runs[len(waiting)]
    assert re.search(r"(?m)^deployment: format .*\(current\)$", first.output)
    assert first.applied[0] == ("002-regroup-facility-tree", "facility")


def test_a_clash_resolved_by_hand_ends_with_the_later_spellings(walked: _Walk) -> None:
    """Each kept file was written with the old spellings, and a later entry rewrote them."""

    def held(rel: str) -> dict:
        return yaml.safe_load((walked.repo / rel).read_text(encoding="utf-8"))

    # Kept at the login remainder; `writes_enabled: false` before. The skill is what
    # the answer about another login's `exclude:` added.
    assert held("tiers/readonly.yml") == {
        "name": "Look only",
        "config": {"control_system.writes": "never"},
        "skills": ["demo-ui"],
    }
    # Kept at the facility tree's remainder; the errors stood under `faults` before.
    scenario = held(f"{FACILITY}/simulation/scenarios/orm-dual-fault.yaml")
    assert "faults" not in scenario
    assert scenario["errors"]["channels"]["SR:DIAG:BPM:17:POSITION:X"] == {"polarity": -1}
    # Kept at the behaviours file's remainder; every channel said `nominal` before.
    behaviours = held(f"{FACILITY}/simulation/behaviours.yaml")
    assert behaviours["SR:MAG:HCM:01:CURRENT:GOLDEN"] == {"start": 150.0}
    assert not [name for name, stated in behaviours.items() if "nominal" in stated]


def test_what_moved_and_was_rewritten_keeps_its_meaning(walked: _Walk) -> None:
    """One value per entry that carries a facility's choice to a new spelling."""
    profile = yaml.safe_load((walked.repo / "profile.yml").read_text(encoding="utf-8"))
    config = profile["config"]
    assert config["control_system.writes"] == "allowed"
    assert config["control_system.connector.virtual_accelerator.serving"] == "container"
    assert profile["virtual_accelerator"]["standin"] is True
    assert config["channel_directory"]["alarm_state"] == {"replay_file": "demo:example-alarms"}
    terminals = config["modules.web_terminals"]
    assert terminals["default_tier"] == "readonly"
    assert {user["name"]: user["tier"] for user in terminals["users"]} == {
        "alice": "operator",
        "bob": "readwrite",
        "carol": "admin",
        "dana": EXCLUDED_LOGIN,
    }
    operator = yaml.safe_load((walked.repo / "tiers/operator.yml").read_text(encoding="utf-8"))
    assert operator["config"] == {
        "control_system.target_switch.start": "va",
        "control_system.writes": "allowed",
    }
    context = walked.repo / "agent/context/alice/extra.md"
    assert context.read_text(encoding="utf-8") == "Alice reads currents in milliamperes.\n"
    rule = (walked.repo / "agent/rules/beam-check.md").read_text(encoding="utf-8")
    assert "Announce every dump." in rule


def test_an_excluded_shared_login_does_not_see_the_application_it_hid(walked: _Walk) -> None:
    """The login is a person's, so the `shown` line answers for it by its tier."""
    profile = yaml.safe_load((walked.repo / "profile.yml").read_text(encoding="utf-8"))
    assert EXCLUDED_LOGIN in profile["config"]["modules.web_terminals.shared"]
    apps = check_deployment(walked.repo)
    seen = {
        card: apps.selections[render].apps[HIDDEN_APP].shown
        for card, render in apps.card_render.items()
    }
    assert seen == {
        "alice": True,
        "bob": True,
        "carol": True,
        "dana": False,
        "knowledge": True,
        "logbook": True,
    }


def test_the_hand_edited_deployment_validates_and_builds(walked: _Walk) -> None:
    _assert_finished(walked.repo)


# --- the entry the hand-edited deployment rules out --------------------------------------


def test_one_block_of_health_endings_is_completed_without_a_stop(tmp_path: Path) -> None:
    repo = _unpack("hello-world-2026.11.0", tmp_path)
    profile = repo / "profile.yml"
    anchor = "\n  archiver.type: mock_archiver\n"
    text = profile.read_text(encoding="utf-8")
    assert text.count(anchor) == 1
    stated = '\n  pv_directory.display.ioc_health_suffixes:\n    heartbeat: ":HB"'
    profile.write_text(text.replace(anchor, f"{stated}{anchor}"), encoding="utf-8")

    (run,) = _upgrade_to_current(repo, {})

    assert (HEALTH_ENDINGS, "deployment") in run.applied
    config = yaml.safe_load(profile.read_text(encoding="utf-8"))["config"]
    assert config["channel_directory.display.server_health_suffixes"] == {
        "heartbeat": ":HB",
        "uptime": None,
    }
    _assert_finished(repo)


# --- a facility tree in another repository -------------------------------------------


def test_a_data_line_naming_another_repository_is_left_for_a_person(tmp_path: Path) -> None:
    """The regroup never follows ``data:`` out of the deployment's own repository."""
    repo = _unpack("hello-world-2026.11.1", tmp_path)
    machine = (repo / "data").rename(repo / "site-machine")
    git_init(machine)
    commit_all(machine, "the machine's own repository")
    profile = repo / "profile.yml"
    text = profile.read_text(encoding="utf-8")
    assert text.count("\ndata: data\n") == 1
    profile.write_text(text.replace("\ndata: data\n", "\ndata: site-machine\n"), encoding="utf-8")
    before = snapshot(machine)

    def copied_as_the_guide_says(root: Path) -> None:
        for path in (machine / "facility").rglob("*"):
            if path.is_file():
                to = root / FACILITY / path.relative_to(machine / "facility")
                to.parent.mkdir(parents=True, exist_ok=True)
                to.write_bytes(path.read_bytes())
        said = profile.read_text(encoding="utf-8")
        profile.write_text(said.replace("\ndata: site-machine\n", "\n"), encoding="utf-8")

    runs = _upgrade_to_current(
        repo, {"030-regroup-pipeline-and-foreign-data": copied_as_the_guide_says}
    )
    assert [run.stop for run in runs if run.stop] == [
        ("030-regroup-pipeline-and-foreign-data", "deployment")
    ]
    assert snapshot(machine) == before
    _assert_finished(repo)
