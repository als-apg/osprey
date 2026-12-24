"""``osprey facility validate``: every facility check and every view, nothing written.

The verb builds the facility file from ``facility/``, renders the repo's
main profile into a temporary directory and hands that render to
``render_facility_outputs``, then discards it. A clean repo without relation
claims or a kept response export exits 0 and prints nothing; the demo, which
ships the Appendix A claims, exits 0 with its two relation warnings and the
relation summary on stderr; a failing stage prints every one of its lines,
sorted, to stderr and exits 1. The repo's tree, ``build/`` included, is
byte-unchanged either way.
"""

from __future__ import annotations

import json
import re
import shutil
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
import yaml
from click.testing import CliRunner, Result

from osprey import repo_layout
from osprey.cli.build_persistence import read_pieces_record
from osprey.cli.facility_cmd import _relation_summary
from osprey.cli.main import cli
from osprey_connectors.workspace import BUILD_DIR_NAME
from osprey_facility.format_stamp import current_facility_format, write_facility_stamp
from osprey_facility.render import FACILITY_FILE
from tests._builds import Restorable, init_project, run_build
from tests.facility._appendix_a import (
    VARIANTS,
    Variant,
    appendix_a_tree,
    example_without_appendix_a,
)

pytestmark = pytest.mark.slow

#: A demo channel with a ``unit`` its authored layer states as ``mm``.
CHANNEL = "BR:DIAG:BPM:01:POSITION:X"


@pytest.fixture(scope="module")
def initialised(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A demo repo, initialised once for this module and never edited."""
    return init_project(tmp_path_factory.mktemp("ca"), "demo", "demo")


@pytest.fixture
def repo(initialised: Path, tmp_path: Path) -> Iterator[Path]:
    """A copy of the initialised repo this test may edit."""
    copy = tmp_path / initialised.name
    shutil.copytree(initialised, copy, symlinks=True)
    yield copy


@pytest.fixture(scope="module")
def _pristine_built(tmp_path_factory: pytest.TempPathFactory) -> Restorable:
    """The demo repo after one ``osprey build --skip-deps``, made once."""

    def make(parent: Path) -> tuple[Path, Result]:
        repo = init_project(parent, "demo", "demo")
        return repo, run_build(repo)

    return Restorable(tmp_path_factory.mktemp("ca-built"), make)


@pytest.fixture
def built(_pristine_built: Restorable) -> tuple[Path, Result]:
    """A built repo this test may edit, and what its build printed."""
    repo = _pristine_built.restore()
    return repo, _pristine_built.made


def _validate(repo: Path) -> Result:
    return CliRunner().invoke(cli, ["facility", "validate", "--repo", str(repo)])


def _snapshot(root: Path) -> dict[str, bytes | None]:
    """Every path under *root* with its bytes; ``None`` for a directory."""
    return {
        path.relative_to(root).as_posix(): (
            None if path.is_dir() and not path.is_symlink() else path.read_bytes()
        )
        for path in sorted(root.rglob("*"))
    }


def _fixes(repo: Path, *entries: dict[str, Any]) -> None:
    document = {"fixes": list(entries)}
    (repo / repo_layout.entry("facility").path / "provenance" / "fixes.yaml").write_text(
        yaml.safe_dump(document, sort_keys=False), encoding="utf-8"
    )


#: What ``facility validate`` reports of the example's limits: its setpoints with
#: no limits record, the first ten named. A report: the exit code stays 0.
LIMITS_STDERR = [
    "limits: 464 setpoints have no limits record; the target serves them writable with no range",
    "  BR:DIAG:TV:01:PADDLE:SP",
    "  BR:DIAG:TV:02:PADDLE:SP",
    "  BR:DIAG:TV:03:PADDLE:SP",
    "  BR:DIAG:TV:04:PADDLE:SP",
    "  BR:DIAG:TV:05:PADDLE:SP",
    "  BR:MAG:DIPOLE-RAMP:01:CURRENT:SP",
    "  BR:MAG:DIPOLE-RAMP:01:GAIN:SP",
    "  BR:MAG:DIPOLE-RAMP:01:OFFSET:SP",
    "  BR:MAG:KICKER:01:VOLTAGE:SP",
    "  BR:MAG:QD-RAMP:01:CURRENT:SP",
    "  and 454 more; --all-limits lists every one",
]


def test_a_clean_repo_exits_0_and_prints_only_its_limits_findings(
    repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Checking a facility file renders outside any build, so it asks no container runtime.

    The facility is the example without its Appendix A records, so no claim
    warns and no relation summary is printed; its open setpoints are reported.
    """
    facility_dir = repo / repo_layout.entry("facility").path
    shutil.rmtree(facility_dir)
    example_without_appendix_a(facility_dir)
    write_facility_stamp(facility_dir, current_facility_format())
    asked: list[Any] = []

    def _ask(config: Any = None) -> list[str]:
        asked.append(config)
        raise AssertionError("facility validate asked the container runtime")

    monkeypatch.setattr("osprey.deployment.runtime_helper.get_runtime_command", _ask)

    result = _validate(repo)

    assert asked == []
    assert result.exit_code == 0, result.output
    assert result.stdout == ""
    assert result.stderr.splitlines() == LIMITS_STDERR


def test_all_limits_lists_every_open_setpoint(repo: Path) -> None:
    result = CliRunner().invoke(cli, ["facility", "validate", "--repo", str(repo), "--all-limits"])
    assert result.exit_code == 0, result.output
    listed = [line for line in result.stderr.splitlines() if line.startswith("  ")]
    assert len(listed) == 464
    assert "more; --all-limits" not in result.stderr


#: What ``facility validate`` prints for the demo: one ``relation-coarse``
#: warning, the limits findings, then the relation summary.
DEMO_STDERR = [
    "facility: relation-coarse: relation type cabled_to \u2014 1 claim states less than the"
    " facility knows (1 place end); fix: name the device, port, unit or key attribute the"
    " claims leave out",
    *LIMITS_STDERR,
    "relations: 18 claims (16 stated, 2 inferred); 17 accepted, 0 contested, 1 superseded",
]


def test_the_demo_exits_0_with_its_relation_warning_and_summary(repo: Path) -> None:
    result = _validate(repo)

    assert result.exit_code == 0, result.output
    assert result.stdout == ""
    assert result.stderr.splitlines() == DEMO_STDERR


def test_a_wrapped_position_warns_in_validate_and_in_the_build(repo: Path) -> None:
    """A stated s before the start of a periodic deck builds, with one warning per verb."""
    devices = repo / repo_layout.entry("facility").path / "records" / "devices.yaml"
    records = yaml.safe_load(devices.read_text(encoding="utf-8"))
    records.append({"id": "SR/SPARE", "class": "Quadrupole", "model": "SR", "s": -1.3e-05})
    devices.write_text(yaml.safe_dump(records, sort_keys=False), encoding="utf-8")
    fragment = "place-wrapped: device SR/SPARE"

    validated = _validate(repo)
    built = run_build(repo)

    assert validated.exit_code == 0, validated.output
    assert " ".join(validated.stderr.split()).count(fragment) == 1, validated.stderr
    assert fragment not in validated.stdout
    assert built.exit_code == 0, built.output
    assert " ".join(built.stderr.split()).count(fragment) == 1, built.stderr


def test_a_render_warning_prints_once_in_validate_and_show(repo: Path) -> None:
    """A warning the render promotes reaches stderr once per verb, as the build prints it."""
    profile = repo / "profile.yml"
    text, count = re.subn(
        r"^# model: claude-sonnet-5\b.*$",
        "model: claude-unlisted-9",
        profile.read_text(encoding="utf-8"),
        flags=re.M,
    )
    assert count == 1
    profile.write_text(text, encoding="utf-8")
    fragment = "'anthropic' does not list claude-unlisted-9"

    for args in (["facility", "validate"], ["facility", "show"]):
        result = CliRunner().invoke(cli, [*args, "--repo", str(repo)])

        assert result.exit_code == 0, result.output
        assert " ".join(result.stderr.split()).count(fragment) == 1, result.stderr
        assert fragment not in result.stdout


def test_a_stock_build_prints_no_tolerance_warning(built: tuple[Path, Result]) -> None:
    _repo, result = built

    assert result.exit_code == 0, result.output
    assert "tolerance" not in result.stderr


def test_a_scenario_beyond_a_tolerance_warns_in_the_build_and_in_validate(
    built: tuple[Path, Result],
) -> None:
    repo, result = built
    assert result.exit_code == 0, result.output
    document = json.loads((repo / BUILD_DIR_NAME / FACILITY_FILE).read_text(encoding="utf-8"))
    channels = {channel["id"]: channel for channel in document["channels"]}
    setpoint = next(
        channel
        for _, channel in sorted(channels.items())
        if "absolute" in (channel.get("tolerance") or {})
        and "simulation" in channels.get(channel.get("pair", ""), {})
    )
    readback = setpoint["pair"]
    name = "settle-breach"
    (
        repo / repo_layout.entry("facility").path / "simulation" / "scenarios" / f"{name}.yaml"
    ).write_text(
        yaml.safe_dump(
            {"noise": {readback: {"absolute": setpoint["tolerance"]["absolute"]}}},
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    warning = f"scenario {name} moves {readback}"

    rebuilt = run_build(repo)
    validated = _validate(repo)

    assert rebuilt.exit_code == 0, rebuilt.output
    assert warning in rebuilt.stderr
    assert validated.exit_code == 0, validated.output
    assert warning in validated.stderr


def test_a_clean_run_leaves_the_repo_byte_unchanged(repo: Path) -> None:
    before = _snapshot(repo)

    result = _validate(repo)

    assert result.exit_code == 0, result.output
    assert _snapshot(repo) == before
    assert not (repo / BUILD_DIR_NAME).exists()


def test_a_run_repairs_nothing_the_build_would(built: tuple[Path, Result]) -> None:
    """Nothing is written for a missing facility description or per-user context."""
    repo, result = built
    assert result.exit_code == 0, result.output
    # The build placed the facility description: a piece composed into CLAUDE.md.
    render = repo / BUILD_DIR_NAME
    record = read_pieces_record(render)
    assert record is not None
    facility = next(row for row in record["pieces"] if row["name"] == "facility")
    assert facility["present"]
    assert facility["body"].strip() in (render / "CLAUDE.md").read_text(encoding="utf-8")
    # A repo with no deployment copy of the facility description, and a user
    # with no per-user context: the build would place both, validate never does.
    (repo / "agent" / "rules" / "facility.md").unlink()
    profile = repo / "profile.yml"
    text = profile.read_text(encoding="utf-8")
    assert text.count("\n    users:\n") == 1
    profile.write_text(
        text.replace(
            "\n    users:\n",
            "\n    users:\n"
            "      - name: dave\n"
            "        index: 5\n"
            "        tier: readonly\n"
            '        display_name: "Dave"\n',
        ),
        encoding="utf-8",
    )
    assert not (repo / "web-terminal-context" / "dave").exists()
    before = _snapshot(repo)

    result = _validate(repo)

    assert result.exit_code == 0, result.output
    assert _snapshot(repo) == before


def test_a_failing_run_leaves_the_repo_byte_unchanged(repo: Path) -> None:
    _fixes(repo, {"op": "drop", "kind": "device", "id": "SR/Q9", "why": "gone"})
    before = _snapshot(repo)

    result = _validate(repo)

    assert result.exit_code == 1, result.output
    assert _snapshot(repo) == before


def test_the_views_are_reached_only_through_render_facility_outputs(
    repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """One call, on a render outside the repo that is gone once the verb returns."""
    from osprey.facility.views import outputs as facility_outputs

    calls: list[tuple[Path, list[Path]]] = []
    real = facility_outputs.render_facility_outputs

    def spy(
        render_dir: Path, doc: Any, rendered_config: Any, facility_dir: Path, **kwargs: Any
    ) -> list[Path]:
        written = real(render_dir, doc, rendered_config, facility_dir, **kwargs)
        assert (render_dir / "config.yml").is_file()
        calls.append((render_dir, written))
        return written

    monkeypatch.setattr(facility_outputs, "render_facility_outputs", spy)

    result = _validate(repo)

    assert result.exit_code == 0, result.output
    ((render_dir, written),) = calls
    assert written == [
        render_dir / relative
        for relative in (
            "data/benchmarks/queries.json",
            "data/bluesky_devices.yml",
            "data/channel_limits.json",
            "data/facility_facts.json",
            "data/facility_facts.md",
            "data/graph/facility.ttl",
            "data/pyaml/BR/configuration.yaml",
            "data/pyaml/BR/lattice.json",
            "data/pyaml/BTS/configuration.yaml",
            "data/pyaml/LTB/configuration.yaml",
            "data/pyaml/SR/configuration.yaml",
            "data/pyaml/SR/crm.json",
            "data/pyaml/SR/lattice.json",
            "data/pyaml/SR/trm.json",
            "data/simulator/addresses.json",
            "data/simulator/behaviours.json",
            "data/simulator/decks/BR.json",
            "data/simulator/decks/BTS.json",
            "data/simulator/decks/LTB.json",
            "data/simulator/decks/SR.json",
            "data/simulator/follows.json",
            "data/simulator/scenarios/bpm-polarity/plots/corrector_bump_test.png",
            "data/simulator/scenarios/nominal/plots/orbit_rms.json",
            "data/simulator/scenarios/rf-thermal/plots/cavity_temperatures.json",
            "data/simulator/scenarios.json",
            "data/simulator/simulated_models.json",
            "data/simulator/variables.json",
            FACILITY_FILE,
        )
    ]
    assert repo not in render_dir.parents
    assert not render_dir.exists()


def test_an_omitted_view_is_named_on_stderr_and_the_run_passes(
    repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from osprey.facility import views

    stub = views.View(
        name="stub",
        path="stub",
        written_when=lambda _inputs: (False, "stub.enabled"),
        write=lambda _root, _inputs: pytest.fail("an omitted view is never written"),
    )
    monkeypatch.setattr(views, "VIEWS", (*views.VIEWS, stub))

    result = _validate(repo)

    assert result.exit_code == 0, result.output
    assert result.stdout == ""
    assert "view stub not written: stub.enabled" in result.stderr
    (line,) = [line for line in result.stderr.splitlines() if "view stub" in line]
    assert line == "  view stub not written: stub.enabled"


def test_a_stale_fix_prints_the_block_to_paste(repo: Path) -> None:
    imported = repo / repo_layout.entry("facility").path / "imported" / "mml" / "channels.yaml"
    imported.parent.mkdir(parents=True)
    imported.write_text(yaml.safe_dump([{"id": CHANNEL, "unit": "mm"}]), encoding="utf-8")
    _fixes(
        repo,
        {
            "op": "set",
            "kind": "channel",
            "id": CHANNEL,
            "fields": {"unit": "um"},
            "was": {"unit": {"mml": "m"}},
            "why": "The unit is micrometres.",
        },
    )

    result = _validate(repo)

    assert result.exit_code == 1, result.output
    assert result.stdout == ""
    assert result.stderr == (
        f"facility: fix-stale: channel {CHANNEL} — `was` does not match the layers; fix: "
        f"replace the fix with {{fields: {{unit: um}}, id: '{CHANNEL}', kind: channel, "
        "op: set, was: {unit: {authored: mm, mml: mm}}, why: The unit is micrometres.}\n"
    )


def test_every_error_of_the_failing_stage_is_printed_sorted(repo: Path) -> None:
    _fixes(
        repo,
        {"op": "drop", "kind": "device", "id": "SR/Q9", "why": "gone"},
        {"op": "drop", "kind": "device", "id": "SR/Q8", "why": "gone"},
    )

    result = _validate(repo)

    assert result.exit_code == 1, result.output
    assert result.stderr.splitlines() == [
        f"facility: fix-missing: device SR/{name} — no device SR/{name} exists; fix: remove "
        "the fix from provenance/fixes.yaml"
        for name in ("Q8", "Q9")
    ]


def test_a_profile_without_a_project_name_is_refused_with_builds_line_to_add(repo: Path) -> None:
    """The folder name is read nowhere after init: the verb refuses as ``osprey build`` does."""
    profile = repo / "profile.yml"
    lines = profile.read_text(encoding="utf-8").splitlines(keepends=True)
    kept = [line for line in lines if not line.startswith("project_name:")]
    assert len(kept) == len(lines) - 1
    profile.write_text("".join(kept), encoding="utf-8")
    before = _snapshot(repo)

    result = _validate(repo)

    assert result.exit_code == 1
    assert result.exception is None or isinstance(result.exception, SystemExit)
    assert "✗ The profile does not resolve." in result.stderr
    assert "profile.yml states no project_name" in result.stderr
    assert "    project_name: demo\n" in result.stderr
    assert "existing volumes keep their names" in result.stderr
    assert _snapshot(repo) == before


def test_validate_has_no_json_flag(repo: Path) -> None:
    result = CliRunner().invoke(cli, ["facility", "validate", "--json", "--repo", str(repo)])

    assert result.exit_code == 2


def _set_policy(repo: Path, variant: Variant) -> None:
    """Give the demo repo the ``provenance/policy.yaml`` of an Appendix A variant.

    The demo ships the Appendix A records, claims and policy; a variant
    differs only by its policy, and ``no_policy`` removes the file.
    """
    path = repo / repo_layout.entry("facility").path / "provenance" / "policy.yaml"
    policy = appendix_a_tree(variant).get("provenance/policy.yaml")
    if policy is None:
        path.unlink()
    else:
        path.write_text(yaml.safe_dump(policy, sort_keys=False), encoding="utf-8")


#: The summary line per Appendix A variant: two contested ``located_in``
#: claims without a policy; the policy supersedes one and settles the other.
RELATION_SUMMARIES: dict[str, str] = {
    "no_policy": "relations: 18 claims (16 stated, 2 inferred); 16 accepted, 2 contested",
    "located_in_precedence": (
        "relations: 18 claims (16 stated, 2 inferred); 17 accepted, 0 contested, 1 superseded"
    ),
}


@pytest.mark.parametrize("variant", VARIANTS)
def test_a_facility_with_claims_closes_with_the_relation_summary(
    repo: Path, variant: Variant
) -> None:
    """The summary counts claims by basis and standing, after every warning."""
    _set_policy(repo, variant)

    result = _validate(repo)

    assert result.exit_code == 0, result.output
    assert result.stdout == ""
    lines = result.stderr.splitlines()
    assert lines[-1] == RELATION_SUMMARIES[variant]
    assert [line for line in lines if line.startswith("relations:")] == [lines[-1]]


def test_the_summary_names_superseded_only_when_a_claim_is() -> None:
    claims = [
        {"standing": "accepted"},
        {"standing": "accepted", "basis": "inferred"},
        {"standing": "contested", "basis": "stated"},
    ]

    assert _relation_summary({"relations": claims}) == (
        "relations: 3 claims (2 stated, 1 inferred); 2 accepted, 1 contested"
    )
    assert _relation_summary({"relations": [*claims, {"standing": "superseded"}]}) == (
        "relations: 4 claims (3 stated, 1 inferred); 2 accepted, 1 contested, 1 superseded"
    )


def test_a_facility_without_claims_prints_no_summary() -> None:
    assert _relation_summary({}) is None
    assert _relation_summary({"relations": []}) is None
