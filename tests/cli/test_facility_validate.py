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

import shutil
from collections.abc import Callable
from dataclasses import dataclass
from functools import cache, cached_property
from pathlib import Path
from typing import Any

import pytest
import yaml
from click.testing import CliRunner, Result

from osprey import repo_layout
from osprey.cli import facility_cmd
from osprey.cli.build_persistence import read_pieces_record
from osprey.cli.facility_cmd import _relation_summary
from osprey.cli.main import cli
from osprey.facility import views
from osprey.facility.views import outputs as facility_outputs
from osprey_connectors.workspace import BUILD_DIR_NAME
from osprey_facility.format_stamp import current_facility_format, write_facility_stamp
from osprey_facility.render import FACILITY_FILE
from tests._builds import BuiltProject, copy_build, init_project, run_build
from tests.cli.test_facility_show import state_unlisted_model
from tests.facility._appendix_a import (
    VARIANTS,
    Variant,
    appendix_a_tree,
    example_without_appendix_a,
)

pytestmark = pytest.mark.slow

#: A demo channel with a ``unit`` its authored layer states as ``mm``.
CHANNEL = "BR:DIAG:BPM:01:POSITION:X"


def _validate(repo: Path, *args: str) -> Result:
    return CliRunner().invoke(cli, ["facility", "validate", "--repo", str(repo), *args])


def _snapshot(root: Path) -> dict[str, bytes | None]:
    """Every path under *root* with its bytes; ``None`` for a directory."""
    return {
        path.relative_to(root).as_posix(): (
            None if path.is_dir() and not path.is_symlink() else path.read_bytes()
        )
        for path in sorted(root.rglob("*"))
    }


@dataclass(frozen=True)
class RenderCall:
    """One call of ``render_facility_outputs``: where it rendered and what it wrote."""

    render_dir: Path
    written: list[Path]
    had_config: bool


class Validated:
    """One ``facility validate`` of a repo, run by the first test that reads it.

    Attributes:
        repo: The repo. No test edits it.
        calls: Each ``render_facility_outputs`` call of the run.
        in_memory: What the run built; ``None`` when it failed first.
        before: The repo's tree before the run.
        after: The repo's tree after it.
    """

    def __init__(self, repo: Path, *extra_views: views.View) -> None:
        self.repo = repo
        self.calls: list[RenderCall] = []
        self.in_memory: facility_cmd._InMemoryBuild | None = None
        self.before: dict[str, bytes | None] = {}
        self.after: dict[str, bytes | None] = {}
        self._extra_views = extra_views

    @cached_property
    def result(self) -> Result:
        """What the run printed, and its exit code."""
        real_render = facility_outputs.render_facility_outputs
        real_build = facility_cmd._build_in_memory

        def render(render_dir: Path, *args: Any, **kwargs: Any) -> list[Path]:
            written = real_render(render_dir, *args, **kwargs)
            had_config = (render_dir / "config.yml").is_file()
            self.calls.append(RenderCall(render_dir, written, had_config))
            return written

        def build(*args: Any, **kwargs: Any) -> facility_cmd._InMemoryBuild:
            self.in_memory = real_build(*args, **kwargs)
            return self.in_memory

        self.before = _snapshot(self.repo)
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(facility_outputs, "render_facility_outputs", render)
            patch.setattr(facility_cmd, "_build_in_memory", build)
            patch.setattr(views, "VIEWS", (*views.VIEWS, *self._extra_views))
            result = _validate(self.repo)
        self.after = _snapshot(self.repo)
        return result


@pytest.fixture(scope="module")
def demo(tmp_path_factory: pytest.TempPathFactory) -> Validated:
    """The demo repo as ``osprey init`` leaves it, validated."""
    return Validated(init_project(tmp_path_factory.mktemp("ca"), "demo", "demo"))


@pytest.fixture
def repo(demo: Validated, tmp_path: Path) -> Path:
    """A copy of the initialised demo repo this test may edit."""
    copy = tmp_path / demo.repo.name
    shutil.copytree(demo.repo, copy, symlinks=True)
    return copy


@dataclass(frozen=True)
class Warned:
    """A demo repo that passes with every warning the cases below look for.

    Attributes:
        validated: Its ``facility validate``.
        built: What a build of a copy of it printed.
        scenario_warning: The start of the tolerance warning its scenario gets.
    """

    validated: Validated
    built: Callable[[], Result]
    scenario_warning: str


@pytest.fixture(scope="module")
def warned(
    demo: Validated, built_demo: BuiltProject, tmp_path_factory: pytest.TempPathFactory
) -> Warned:
    """The demo repo with a wrapped position, an unlisted model, a scenario beyond a
    tolerance, no relation policy and a view that is never written."""
    home = tmp_path_factory.mktemp("ca-warned")
    repo = home / demo.repo.name
    shutil.copytree(demo.repo, repo, symlinks=True)
    _with_wrapped_position(repo)
    state_unlisted_model(repo)
    scenario_warning = _with_scenario_beyond_a_tolerance(repo, built_demo.facility)
    (repo / repo_layout.entry("facility").path / "provenance" / "policy.yaml").unlink()
    stub = views.View(
        name="stub",
        path="stub",
        written_when=lambda _inputs: (False, "stub.enabled"),
        write=lambda _root, _inputs: pytest.fail("an omitted view is never written"),
    )

    @cache
    def built() -> Result:
        copy = home / "built" / repo.name
        shutil.copytree(repo, copy, symlinks=True)
        return run_build(copy)

    return Warned(Validated(repo, stub), built, scenario_warning)


@pytest.fixture(scope="module")
def failed(demo: Validated, tmp_path_factory: pytest.TempPathFactory) -> Validated:
    """The demo repo with three fixes the build refuses, validated."""
    repo = tmp_path_factory.mktemp("ca-failed") / demo.repo.name
    shutil.copytree(demo.repo, repo, symlinks=True)
    facility = repo / repo_layout.entry("facility").path
    imported = facility / "imported" / "mml" / "channels.yaml"
    imported.parent.mkdir(parents=True)
    imported.write_text(yaml.safe_dump([{"id": CHANNEL, "unit": "mm"}]), encoding="utf-8")
    fixes = [
        {"op": "drop", "kind": "device", "id": "SR/Q9", "why": "gone"},
        {"op": "drop", "kind": "device", "id": "SR/Q8", "why": "gone"},
        {
            "op": "set",
            "kind": "channel",
            "id": CHANNEL,
            "fields": {"unit": "um"},
            "was": {"unit": {"mml": "m"}},
            "why": "The unit is micrometres.",
        },
    ]
    (facility / "provenance" / "fixes.yaml").write_text(
        yaml.safe_dump({"fixes": fixes}, sort_keys=False),
        encoding="utf-8",
    )
    return Validated(repo)


def _with_wrapped_position(repo: Path) -> None:
    """A device stated before the start of its periodic deck."""
    devices = repo / repo_layout.entry("facility").path / "records" / "devices.yaml"
    records = yaml.safe_load(devices.read_text(encoding="utf-8"))
    records.append({"id": "SR/SPARE", "class": "Quadrupole", "model": "SR", "s": -1.3e-05})
    devices.write_text(yaml.safe_dump(records, sort_keys=False), encoding="utf-8")


def _with_scenario_beyond_a_tolerance(repo: Path, facility: dict[str, Any]) -> str:
    """Add a scenario that moves a readback of *facility* by its setpoint's whole tolerance.

    Returns:
        The start of the warning it gets.
    """
    channels = {channel["id"]: channel for channel in facility["channels"]}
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
    return f"scenario {name} moves {readback}"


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


def test_all_limits_lists_every_open_setpoint(
    demo: Validated, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The flag changes what is printed of the facility, so it is read off one already built."""
    assert demo.result.exit_code == 0, demo.result.output
    monkeypatch.setattr(facility_cmd, "_build_in_memory", lambda *_a, **_kw: demo.in_memory)

    result = _validate(demo.repo, "--all-limits")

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


def test_the_demo_exits_0_with_its_relation_warning_and_summary(demo: Validated) -> None:
    result = demo.result

    assert result.exit_code == 0, result.output
    assert result.stdout == ""
    assert result.stderr.splitlines() == DEMO_STDERR


def test_a_wrapped_position_warns_in_validate_and_in_the_build(warned: Warned) -> None:
    """A stated s before the start of a periodic deck builds, with one warning per verb."""
    validated, built = warned.validated.result, warned.built()
    fragment = "place-wrapped: device SR/SPARE"

    assert validated.exit_code == 0, validated.output
    assert " ".join(validated.stderr.split()).count(fragment) == 1, validated.stderr
    assert fragment not in validated.stdout
    assert built.exit_code == 0, built.output
    assert " ".join(built.stderr.split()).count(fragment) == 1, built.stderr


def test_a_render_warning_prints_once(warned: Warned) -> None:
    """A warning the render promotes reaches stderr once, as the build prints it."""
    result = warned.validated.result
    fragment = "'anthropic' does not list claude-unlisted-9"

    assert result.exit_code == 0, result.output
    assert " ".join(result.stderr.split()).count(fragment) == 1, result.stderr
    assert fragment not in result.stdout


def test_a_stock_build_prints_no_tolerance_warning(built_demo: BuiltProject) -> None:
    assert built_demo.output
    assert "tolerance" not in built_demo.output


def test_a_scenario_beyond_a_tolerance_warns_in_the_build_and_in_validate(
    warned: Warned,
) -> None:
    validated, built = warned.validated.result, warned.built()

    assert built.exit_code == 0, built.output
    assert warned.scenario_warning in built.stderr
    assert validated.exit_code == 0, validated.output
    assert warned.scenario_warning in validated.stderr


def test_a_clean_run_leaves_the_repo_byte_unchanged(demo: Validated) -> None:
    assert demo.result.exit_code == 0, demo.result.output
    assert demo.after == demo.before
    assert not (demo.repo / BUILD_DIR_NAME).exists()


def test_a_run_repairs_nothing_the_build_would(built_demo: BuiltProject, tmp_path: Path) -> None:
    """Nothing is written for a missing facility description or per-user context."""
    repo = copy_build(built_demo.repo, tmp_path)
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


def test_a_failing_run_leaves_the_repo_byte_unchanged(failed: Validated) -> None:
    assert failed.result.exit_code == 1, failed.result.output
    assert failed.after == failed.before


def test_the_views_are_reached_only_through_render_facility_outputs(demo: Validated) -> None:
    """One call, on a render outside the repo that is gone once the verb returns."""
    assert demo.result.exit_code == 0, demo.result.output
    (call,) = demo.calls
    render_dir, written = call.render_dir, call.written
    assert call.had_config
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
    assert demo.repo not in render_dir.parents
    assert not render_dir.exists()


def test_an_omitted_view_is_named_on_stderr_and_the_run_passes(warned: Warned) -> None:
    result = warned.validated.result

    assert result.exit_code == 0, result.output
    assert result.stdout == ""
    (line,) = [line for line in result.stderr.splitlines() if "view stub" in line]
    assert line == "  view stub not written: stub.enabled"


#: The line of the fix whose ``was`` misses a layer: the whole fix, ready to paste.
STALE_FIX = (
    f"facility: fix-stale: channel {CHANNEL} — `was` does not match the layers; fix: "
    f"replace the fix with {{fields: {{unit: um}}, id: '{CHANNEL}', kind: channel, "
    "op: set, was: {unit: {authored: mm, mml: mm}}, why: The unit is micrometres.}"
)


def test_a_stale_fix_prints_the_block_to_paste(failed: Validated) -> None:
    result = failed.result

    assert result.exit_code == 1, result.output
    assert result.stdout == ""
    assert [line for line in result.stderr.splitlines() if "fix-stale" in line] == [STALE_FIX]


def test_every_error_of_the_failing_stage_is_printed_sorted(failed: Validated) -> None:
    result = failed.result

    assert result.exit_code == 1, result.output
    assert result.stderr.splitlines() == [
        STALE_FIX,
        *(
            f"facility: fix-missing: device SR/{name} — no device SR/{name} exists; fix: remove "
            "the fix from provenance/fixes.yaml"
            for name in ("Q8", "Q9")
        ),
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


def test_validate_has_no_json_flag(demo: Validated) -> None:
    assert _validate(demo.repo, "--json").exit_code == 2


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
    demo: Validated, warned: Warned, variant: Variant
) -> None:
    """The summary counts claims by basis and standing, after every warning.

    The demo ships the Appendix A records, claims and policy; a variant
    differs only by its policy, which ``no_policy`` has none of.
    """
    validated = {"no_policy": warned.validated, "located_in_precedence": demo}[variant]
    policy = validated.repo / repo_layout.entry("facility").path / "provenance" / "policy.yaml"
    stated = yaml.safe_load(policy.read_text(encoding="utf-8")) if policy.exists() else None
    assert stated == appendix_a_tree(variant).get("provenance/policy.yaml")

    result = validated.result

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
