"""``osprey sim status`` and ``osprey sim list`` on the simulator view.

``sim list`` names the view's scenarios, marking the active set with ``*``.

``sim status`` connects the deployment's in-process simulator to the simulator view
the build wrote, prints ``<model>: <status>`` per simulated model, then
``log: <absolute path>`` per model, the path being the file the composite
appends to. Conflict records from a model's log follow its ``log:`` line,
prefixed ``(log, …)`` so they never read as the model's status; every other
log record stays out. On a target served by any other connector, each model's
status is read from its status channel through that target's connector.
On the stand-in target the ``log:`` line and the conflict records are read from
the stand-in's own subdirectory, ``var/simulator/standin/<model>.log``.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from click.testing import CliRunner

from osprey.cli.sim import sim_group
from osprey_connectors.control_system._va_in_process_connector import (
    JOURNAL_REJECTED_EVENT,
    simulation_state_dir,
)
from osprey_connectors.simulation.state import CONFLICT_EVENT
from osprey_facility.records import FacilityRecords
from tests._facility_file import demo_facility_document
from tests.cli._lifecycle_build import stub_build
from tests.cli._simulator_view import (
    IN_PROCESS_CONFIG,
    NOMINAL,
    SR_BROKEN,
    SR_ERROR,
    add_deck_models,
    register_stub_engine,
    write_simulator_view,
)

OVERLAP_LINE = (
    "SR (log, instance in_process, pid 123): scenario-conflict on SR:MAG:HCM:01:CURRENT:SP"
)


@pytest.fixture(autouse=True)
def _stub_engine(monkeypatch: pytest.MonkeyPatch) -> None:
    register_stub_engine(monkeypatch)


@pytest.fixture
def deployment(lifecycle_repo: Path) -> Path:
    """An in-process deployment whose render holds the simulator view."""
    build = stub_build(lifecycle_repo, config=IN_PROCESS_CONFIG)
    write_simulator_view(build)
    return lifecycle_repo


def _view(repo: Path) -> Path:
    return repo / "build" / "data" / "simulator"


def _activate(repo: Path, *names: str) -> None:
    state = simulation_state_dir(_view(repo))
    state.mkdir(parents=True, exist_ok=True)
    (state / "active_scenarios").write_text("\n".join(names) + "\n", encoding="utf-8")


def _status(repo: Path, *args: str):
    return CliRunner().invoke(sim_group, ["status", "--repo", str(repo), *args])


def _log_lines(output: str) -> list[str]:
    return [line for line in output.splitlines() if line.startswith("log: ")]


def test_a_serving_model_reports_ok(deployment: Path) -> None:
    result = _status(deployment)

    assert result.exit_code == 0, result.output
    assert "SR: ok" in result.output.splitlines()


def test_a_failing_sr_scenario_prints_the_engines_error(deployment: Path) -> None:
    _activate(deployment, "nominal", "sr-broken")

    result = _status(deployment)

    assert result.exit_code == 1, result.output
    assert f"SR: FAILED: scenario sr-broken: {SR_ERROR}" in result.output.splitlines()


def test_a_model_whose_deck_is_missing_fails_and_the_others_serve(deployment: Path) -> None:
    add_deck_models(_view(deployment))

    result = _status(deployment)

    lines = result.output.splitlines()
    assert result.exit_code == 1, result.output
    (ring2,) = [line for line in lines if line.startswith("RING2: ")]
    assert ring2.startswith("RING2: FAILED: [Errno 2] No such file or directory")
    assert "decks/RING2.json" in ring2
    assert "SR: ok" in lines


def test_a_model_with_no_deck_is_not_built_and_is_no_failure(deployment: Path) -> None:
    add_deck_models(_view(deployment))
    (_view(deployment) / "decks").mkdir()
    (_view(deployment) / "decks" / "RING2.json").write_text("{}", encoding="utf-8")

    result = _status(deployment)

    lines = result.output.splitlines()
    assert result.exit_code == 0, result.output
    assert "RING2: ok" in lines
    assert "BR: no_deck (not built by design; its channels are the behaviour model's)" in lines
    records = [
        json.loads(line)
        for line in (deployment / "var" / "simulator" / "BR.log")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    assert [record["event"] for record in records] == ["unbuilt"]
    assert records[0]["status"] == "no_deck"


def test_a_failed_model_on_a_va_target_is_named_with_its_error(
    lifecycle_repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from osprey_connectors.factory import ConnectorFactory

    config = (
        "control_system:\n  type: virtual_accelerator\n"
        "  connector:\n    virtual_accelerator:\n      host: localhost\n"
    )
    add_deck_models(write_simulator_view(stub_build(lifecycle_repo, config=config)))
    ring2_error = "scenario ring2-errors: FileNotFoundError: /data/simulator/decks/RING2.json"
    connector = _StatusChannels(
        {
            "erf:SIM:RING2:STATUS": ring2_error,
            "erf:SIM:BR:STATUS": "no_deck",
            "erf:SIM:SR:STATUS": "ok",
        }
    )

    async def create(section: dict, control_target: str | None = None) -> _StatusChannels:
        del section, control_target
        return connector

    monkeypatch.setattr(ConnectorFactory, "create_control_system_connector", create)

    result = _status(lifecycle_repo, "--target", "va")

    lines = result.output.splitlines()
    assert result.exit_code == 1, result.output
    assert f"RING2: FAILED: {ring2_error}" in lines
    assert "BR: no_deck (not built by design; its channels are the behaviour model's)" in lines
    assert "SR: ok" in lines


def test_the_printed_log_is_the_file_the_composite_appended_to(deployment: Path) -> None:
    result = _status(deployment)

    lines = _log_lines(result.output)
    assert result.exit_code == 0, result.output
    assert len(lines) == 1
    printed = Path(lines[0].removeprefix("log: "))
    assert printed.is_absolute()
    assert printed.samefile(deployment / "var" / "simulator" / "SR.log")
    last = json.loads(printed.read_text(encoding="utf-8").splitlines()[-1])
    assert (last["instance"], last["pid"], last["model"]) == ("in_process", os.getpid(), "SR")


def test_an_conflict_record_prints_on_its_own_line_and_nothing_else_from_the_log(
    deployment: Path,
) -> None:
    log = deployment / "var" / "simulator" / "SR.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    records = [
        {"instance": "in_process", "pid": 120, "model": "SR", "event": "built", "status": "ok"},
        {"instance": "in_process", "pid": 121, "model": "SR", "event": "failed", "error": "boom"},
        {
            "instance": "in_process",
            "pid": 122,
            "model": "SR",
            "event": JOURNAL_REJECTED_EVENT,
            "address": "SR:VAC:PUMP:01:CURRENT:SP",
            "reason": "not writable",
        },
        {
            "instance": "in_process",
            "pid": 123,
            "model": "SR",
            "event": CONFLICT_EVENT,
            "target": "SR:MAG:HCM:01:CURRENT:SP",
        },
    ]
    text = "\n".join(json.dumps(record) for record in records)
    log.write_text(text + "\nnot json\n", encoding="utf-8")

    result = _status(deployment)

    lines = result.output.splitlines()
    assert result.exit_code == 0, result.output
    assert [line for line in lines if line.startswith("SR")] == ["SR: ok", OVERLAP_LINE]
    assert "boom" not in result.output
    assert "not writable" not in result.output


class _StatusChannels:
    """A connected connector serving status channels as char waveforms."""

    def __init__(self, values: dict[str, str]) -> None:
        self.values = values
        self.read: list[str] = []
        self.disconnected = False

    async def read_channel(self, address: str, timeout: float | None = None):
        del timeout
        self.read.append(address)
        codes = [*self.values[address].encode("utf-8"), 0, 0]
        return SimpleNamespace(value=codes)

    async def disconnect(self) -> None:
        self.disconnected = True


@pytest.mark.parametrize(
    ("config", "args"),
    [
        (
            "control_system:\n  type: virtual_accelerator\n"
            "  connector:\n    virtual_accelerator:\n      host: localhost\n",
            (),
        ),
        (
            "control_system:\n  type: epics\n"
            "  connector:\n    epics: {}\n    virtual_accelerator:\n      host: localhost\n",
            ("--target", "va"),
        ),
    ],
    ids=["baseline", "flag"],
)
def test_a_virtual_accelerator_target_reports_each_models_status_channel(
    lifecycle_repo: Path, monkeypatch: pytest.MonkeyPatch, config: str, args: tuple[str, ...]
) -> None:
    from osprey_connectors.factory import ConnectorFactory

    write_simulator_view(stub_build(lifecycle_repo, config=config))
    connector = _StatusChannels({"erf:SIM:SR:STATUS": SR_ERROR})
    asked: list[str | None] = []

    async def create(section: dict, control_target: str | None = None) -> _StatusChannels:
        del section
        asked.append(control_target)
        return connector

    monkeypatch.setattr(ConnectorFactory, "create_control_system_connector", create)

    result = _status(lifecycle_repo, *args)

    assert result.exit_code == 1, result.output
    assert f"SR: FAILED: {SR_ERROR}" in result.output.splitlines()
    assert connector.read == ["erf:SIM:SR:STATUS"]
    assert connector.disconnected
    assert asked == [args[1] if args else None]


@pytest.mark.parametrize(
    ("config", "args"),
    [
        (
            "control_system:\n  type: standin\n  connector:\n    standin: {}\n",
            (),
        ),
        (
            "control_system:\n  type: epics\n  connector:\n    epics: {}\n    standin: {}\n",
            ("--target", "standin"),
        ),
    ],
    ids=["baseline", "flag"],
)
def test_the_standin_target_names_and_reads_the_standins_own_log(
    lifecycle_repo: Path, monkeypatch: pytest.MonkeyPatch, config: str, args: tuple[str, ...]
) -> None:
    from osprey_connectors.factory import ConnectorFactory

    write_simulator_view(stub_build(lifecycle_repo, config=config))
    connector = _StatusChannels({"erf:SIM:SR:STATUS": "ok"})
    asked: list[str | None] = []

    async def create(section: dict, control_target: str | None = None) -> _StatusChannels:
        del section
        asked.append(control_target)
        return connector

    monkeypatch.setattr(ConnectorFactory, "create_control_system_connector", create)
    simulator_logs = lifecycle_repo / "var" / "simulator"
    standin_log = simulator_logs / "standin" / "SR.log"
    standin_log.parent.mkdir(parents=True, exist_ok=True)
    standin_log.write_text(
        json.dumps(
            {
                "instance": "standin",
                "pid": 321,
                "model": "SR",
                "event": CONFLICT_EVENT,
                "target": "SR:MAG:HCM:01:CURRENT:SP",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    (simulator_logs / "SR.log").write_text(
        json.dumps(
            {
                "instance": "in_process",
                "pid": 999,
                "model": "SR",
                "event": CONFLICT_EVENT,
                "target": "SR:MAG:HCM:01:CURRENT:SP",
            }
        )
        + "\n",
        encoding="utf-8",
    )

    result = _status(lifecycle_repo, *args)

    assert result.exit_code == 0, result.output
    lines = _log_lines(result.output)
    assert len(lines) == 1
    printed = Path(lines[0].removeprefix("log: "))
    assert printed.is_absolute()
    assert printed.samefile(standin_log)
    assert (
        "SR (log, instance standin, pid 321): scenario-conflict on SR:MAG:HCM:01:CURRENT:SP"
        in result.output.splitlines()
    )
    assert "pid 999" not in result.output
    assert asked == [args[1] if args else None]


def test_the_in_process_va_target_answers_from_the_composite(deployment: Path) -> None:
    """``va`` on the simulator in process is the composite, not a status channel."""
    result = _status(deployment, "--target", "va")

    assert result.exit_code == 0, result.output
    assert "SR: ok" in result.output.splitlines()


def test_a_render_without_a_view_is_refused(lifecycle_repo: Path) -> None:
    stub_build(lifecycle_repo, config=IN_PROCESS_CONFIG)

    result = _status(lifecycle_repo)

    assert result.exit_code == 1
    assert "No simulator view" in result.output


def test_a_view_from_another_schema_is_refused_naming_rebuild(deployment: Path) -> None:
    variables = _view(deployment) / "variables.json"
    document = json.loads(variables.read_text(encoding="utf-8"))
    variables.write_text(
        json.dumps({**document, "schema": "osprey.facility.simulator/1"}), encoding="utf-8"
    )

    result = _status(deployment)

    assert result.exit_code == 1
    assert "rebuild" in result.output


def test_list_names_the_views_scenarios_and_marks_the_active_set(deployment: Path) -> None:
    _activate(deployment, "nominal", "sr-broken")

    result = CliRunner().invoke(sim_group, ["list", "--repo", str(deployment)])

    assert result.exit_code == 0, result.output
    assert result.output.splitlines() == [
        "* nominal  (logbook: no)",
        "    Baseline machine.",
        "* sr-broken  (logbook: no)",
        "    SR cannot find a closed orbit.",
    ]


def test_list_names_the_built_in_still(lifecycle_repo: Path) -> None:
    from osprey.facility.views import ViewInputs
    from osprey.facility.views.simulator import write_simulator_view as render_simulator_view
    from osprey_facility.simulated_models import resolve_simulated

    stub_build(lifecycle_repo, config=IN_PROCESS_CONFIG)
    facility = Path(__file__).resolve().parents[2] / "src/osprey/templates/facilities/example"
    doc = demo_facility_document()
    config = {"control_system": {"type": "virtual_accelerator"}}
    render_simulator_view(
        _view(lifecycle_repo),
        ViewInputs(
            records=FacilityRecords(doc),
            rendered_config=config,
            facility_dir=facility,
            simulated=resolve_simulated(config, FacilityRecords(doc)),
            reported=None,
        ),
    )

    result = CliRunner().invoke(sim_group, ["list", "--repo", str(lifecycle_repo)])

    assert result.exit_code == 0, result.output
    lines = result.output.splitlines()
    still = lines.index("  still  (logbook: no)")
    assert lines[still + 1] == "    Every reading serves without drift, couplings or noise."


def test_list_loads_no_scenario_apply_code(deployment: Path) -> None:
    code = (
        "import sys\n"
        "from click.testing import CliRunner\n"
        "from osprey.cli.sim import sim_group\n"
        f"result = CliRunner().invoke(sim_group, ['list', '--repo', {str(deployment)!r}])\n"
        "assert result.exit_code == 0, result.output\n"
        "print('osprey.simulation.apply' in sys.modules)\n"
    )

    run = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=120, check=False
    )

    assert run.returncode == 0, run.stderr
    assert run.stdout.strip() == "False"


# --- the active set of the instance reported on ----------------------------------------

_STANDIN_BASELINE = "control_system:\n  type: standin\n  connector:\n    standin: {}\n"


@pytest.mark.parametrize(
    ("services", "line"),
    [
        (
            ("virtual_accelerator", "standin"),
            "active scenarios on standin: nominal, sr-broken",
        ),
        (("standin",), None),
    ],
    ids=["two-instances", "one-instance"],
)
def test_status_names_the_active_set_of_the_instance_it_reports_on(
    lifecycle_repo: Path,
    monkeypatch: pytest.MonkeyPatch,
    services: tuple[str, ...],
    line: str | None,
) -> None:
    """With two instances a status is one machine's, so its set is named; with one it is not."""
    from osprey.simulation.apply import apply_scenarios
    from osprey_connectors.factory import ConnectorFactory

    config = _STANDIN_BASELINE + "deployed_services:\n" + "".join(f"  - {s}\n" for s in services)
    write_simulator_view(stub_build(lifecycle_repo, config=config))
    apply_scenarios(lifecycle_repo, ["sr-broken"], target="standin")

    async def create(section: dict, control_target: str | None = None) -> _StatusChannels:
        del section, control_target
        return _StatusChannels({"erf:SIM:SR:STATUS": "ok"})

    monkeypatch.setattr(ConnectorFactory, "create_control_system_connector", create)

    result = _status(lifecycle_repo)

    assert result.exit_code == 0, result.output
    named = [text for text in result.output.splitlines() if text.startswith("active scenarios")]
    assert named == ([line] if line else [])


def _leave_out(view: Path, *names: str) -> None:
    """Mark ``names`` as models the facility declares and this deployment does not run."""
    variables = json.loads((view / "variables.json").read_text(encoding="utf-8"))
    for model in variables["models"]:
        if model["name"] in names:
            model["simulated"] = False
    (view / "variables.json").write_text(json.dumps(variables), encoding="utf-8")
    served = json.loads((view / "simulated_models.json").read_text(encoding="utf-8"))
    served["models"] = [name for name in served["models"] if name not in names]
    (view / "simulated_models.json").write_text(json.dumps(served), encoding="utf-8")


def test_status_lists_the_models_this_deployment_does_not_run(deployment: Path) -> None:
    add_deck_models(_view(deployment))
    _leave_out(_view(deployment), "RING2", "BR")

    result = _status(deployment)

    lines = result.output.splitlines()
    assert result.exit_code == 0, result.output
    assert "SR: ok" in lines
    assert not [line for line in lines if line.startswith(("RING2: ", "BR: "))]
    assert "not run here: BR, RING2 (the behaviour model answers their channels)" in lines


def test_status_names_no_model_left_out_when_every_model_runs(deployment: Path) -> None:
    result = _status(deployment)

    assert result.exit_code == 0, result.output
    assert not [line for line in result.output.splitlines() if line.startswith("not run here")]


# --- what the active set states that has no effect ------------------------------------

_NOT_SIMULATED = "model not simulated"

#: A scenario stating an error on ``LTB`` and one on ``BTS``, which no render here serves.
_LINE_GONE = {
    "name": "line-gone",
    "description": "LTB and BTS magnets are misaligned.",
    "errors": {
        "LTB": {
            "targets": {"LTB:Q1": {"dx": 1.0e-4}},
            "stated": ["devices.LTB/Q1"],
            "inactive": _NOT_SIMULATED,
        },
        "BTS": {
            "targets": {"BTS:Q1": {"dx": 1.0e-4}, "BTS:Q2": {"dx": 1.0e-4}},
            "stated": ["devices.BTS/Q1", "devices.BTS/Q2"],
            "inactive": _NOT_SIMULATED,
        },
    },
}

_NO_EFFECT_LINES = [
    "(line-gone: errors at 2 locations have no effect (model BTS not simulated): "
    "devices.BTS/Q1, devices.BTS/Q2)",
    "(line-gone: errors at 1 location have no effect (model LTB not simulated): devices.LTB/Q1)",
]

_VA_CONTAINER = (
    "control_system:\n  type: virtual_accelerator\n"
    "  connector:\n    virtual_accelerator:\n      host: localhost\n"
)


def _no_effect_lines(output: str) -> list[str]:
    return [line.strip() for line in output.splitlines() if "no effect" in line]


@pytest.mark.parametrize(
    ("config", "target"),
    [
        (IN_PROCESS_CONFIG, "va"),
        (_VA_CONTAINER, "va"),
        (_STANDIN_BASELINE, "standin"),
        (
            _STANDIN_BASELINE + "deployed_services:\n  - virtual_accelerator\n  - standin\n",
            "standin",
        ),
    ],
    ids=["va-in-process", "va-container", "standin", "standin-beside-va"],
)
def test_status_names_what_the_active_set_states_without_effect(
    lifecycle_repo: Path, monkeypatch: pytest.MonkeyPatch, config: str, target: str
) -> None:
    """Every target and venue reports the same lines, from the view and the instance's set."""
    from osprey.simulation.apply import apply_scenarios
    from osprey_connectors.factory import ConnectorFactory

    write_simulator_view(
        stub_build(lifecycle_repo, config=config), scenarios=(NOMINAL, SR_BROKEN, _LINE_GONE)
    )
    apply_scenarios(lifecycle_repo, ["line-gone"], target=target, seed_logbook=False)

    async def create(section: dict, control_target: str | None = None) -> _StatusChannels:
        del section, control_target
        return _StatusChannels({"erf:SIM:SR:STATUS": "ok"})

    # In process the status is the composite's own; every other venue reads a channel.
    if config != IN_PROCESS_CONFIG:
        monkeypatch.setattr(ConnectorFactory, "create_control_system_connector", create)

    result = _status(lifecycle_repo)

    assert result.exit_code == 0, result.output
    assert _no_effect_lines(result.output) == _NO_EFFECT_LINES


def test_status_names_nothing_for_a_set_whose_content_all_applies(deployment: Path) -> None:
    write_simulator_view(deployment / "build", scenarios=(NOMINAL, SR_BROKEN, _LINE_GONE))
    _activate(deployment, "nominal", "sr-broken")

    result = _status(deployment)

    assert "SR: FAILED" in result.output
    assert _no_effect_lines(result.output) == []


def test_list_names_under_an_active_scenario_what_it_states_without_effect(
    deployment: Path,
) -> None:
    write_simulator_view(deployment / "build", scenarios=(NOMINAL, SR_BROKEN, _LINE_GONE))
    _activate(deployment, "nominal", "line-gone")

    result = CliRunner().invoke(sim_group, ["list", "--repo", str(deployment)])

    assert result.exit_code == 0, result.output
    assert result.output.splitlines()[:4] == [
        "* line-gone  (logbook: no)",
        "    LTB and BTS magnets are misaligned.",
        f"    {_NO_EFFECT_LINES[0]}",
        f"    {_NO_EFFECT_LINES[1]}",
    ]
    assert len(_no_effect_lines(result.output)) == 2


@pytest.mark.parametrize(
    ("target", "marked", "no_effect"),
    [("va", "line-gone", _NO_EFFECT_LINES), ("standin", "sr-broken", [])],
)
def test_list_marks_and_reports_the_set_of_the_instance_it_names(
    lifecycle_repo: Path, target: str, marked: str, no_effect: list[str]
) -> None:
    """Two instances holding different sets: ``--target`` picks whose set is marked and read."""
    from osprey.simulation.apply import apply_scenarios

    config = _STANDIN_BASELINE + "deployed_services:\n  - virtual_accelerator\n  - standin\n"
    write_simulator_view(
        stub_build(lifecycle_repo, config=config), scenarios=(NOMINAL, SR_BROKEN, _LINE_GONE)
    )
    apply_scenarios(lifecycle_repo, ["line-gone"], target="va", seed_logbook=False)
    apply_scenarios(lifecycle_repo, ["sr-broken"], target="standin", seed_logbook=False)

    result = CliRunner().invoke(
        sim_group, ["list", "--repo", str(lifecycle_repo), "--target", target]
    )

    assert result.exit_code == 0, result.output
    lines = result.output.splitlines()
    assert lines[0] == f"active set of {target}:"
    assert {line.split()[1] for line in lines if line.startswith("* ")} == {"nominal", marked}
    assert _no_effect_lines(result.output) == no_effect
