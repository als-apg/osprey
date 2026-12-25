"""``rewrite_scenarios`` brings a scenario of OSPREY 2026.11.1 to the current form.

The three scenarios of that release's example facility are rewritten without an
edit by hand and say what they said before. What the tree does not decide
leaves its file as it was, with what the author has to state.
"""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

import pytest
import yaml

from osprey.facility import bundled
from osprey_facility import source_tree
from osprey_facility.build import build_facility
from osprey_facility.records import FacilityRecords
from osprey_facility.scenario_channels import channel_faults
from osprey_facility.scenario_errors import scenario_errors
from osprey_facility.scenario_rewrite import _main, old_form_keys, rewrite_scenarios
from tests._builds import FRAMEWORK_CHECKS
from tests.facility._synthetic_trees import deck_tree, model, write_tree

SCENARIOS = source_tree.path("scenarios")

#: The example facility's scenarios as OSPREY 2026.11.1 shipped them, less their prose;
#: the transfer line it called LINE is LTB in the example facility of today.
BPM_POLARITY = """\
# Bundled with OSPREY: the example facility. Delete this line to make the file yours.
description: BPM 17 reads with an inverted polarity.
faults:
  SR:
    SR:DIAG:BPM:17:POSITION:X:
      polarity: -1
    SR:DIAG:BPM:17:POSITION:Y:
      polarity: -1
logbook:
- entry_id: DEMO-031
  when: {days_ago: 1, time: '11:20:00'}
  author: S. Okafor
  title: Orbit correction feedback won't converge
  text: The correction keeps iterating.
"""
ORM_DUAL = """\
description: Two independent faults live at once.
faults:
  SR:
    SR:DIAG:BPM:17:POSITION:X:
      polarity: -1
    SR:DIAG:BPM:17:POSITION:Y:
      polarity: -1
    SR:MAG:HCM:01:CURRENT:SP:
      cal_factor: 0.5
"""
LINE_STOPPED = """\
description: The transfer-line IOC sim-LTB stops.
stopped_servers:
- sim-LTB
"""


@pytest.fixture(scope="module")
def example(tmp_path_factory: pytest.TempPathFactory) -> Path:
    pytest.importorskip("at")
    root = tmp_path_factory.mktemp("example") / "facility"
    shutil.copytree(Path(bundled.__file__).parents[1] / "templates/facilities/example", root)
    shipped = root / SCENARIOS
    (shipped / "bpm-polarity.yaml").rename(shipped / "shipped-bpm.yaml")
    (shipped / "orm-dual-error.yaml").rename(shipped / "shipped-orm.yaml")
    for name in ("shipped-bpm", "shipped-orm"):
        stated = yaml.safe_load((shipped / f"{name}.yaml").read_text(encoding="utf-8"))
        text = yaml.safe_dump({"errors": stated["errors"]})
        (shipped / f"{name}.yaml").write_text(text, encoding="utf-8")
    (shipped / "bpm-polarity.yaml").write_text(BPM_POLARITY, encoding="utf-8")
    (shipped / "orm-dual-fault.yaml").write_text(ORM_DUAL, encoding="utf-8")
    (shipped / "line-server-stopped.yaml").write_text(LINE_STOPPED, encoding="utf-8")
    return root


def test_the_released_example_scenarios_are_rewritten_and_say_what_they_said(
    example: Path,
) -> None:
    done = rewrite_scenarios(example)

    assert done.problems == {} and done.lost == {}
    assert sorted(done.texts) == [
        f"{SCENARIOS}/{name}.yaml"
        for name in ("bpm-polarity", "line-server-stopped", "orm-dual-fault")
    ]
    assert old_form_keys(example) == {}
    # The lines of an entry that moves whole are the file's own.
    assert (example / SCENARIOS / "bpm-polarity.yaml").read_text(
        encoding="utf-8"
    ) == BPM_POLARITY.replace("faults:\n  SR:\n", "errors:\n  channels:\n")
    document = build_facility(example, project_name="p", extra_checks=FRAMEWORK_CHECKS)
    by_name = {scenario["name"]: scenario for scenario in document["scenarios"]}
    for rewritten, shipped in (
        ("bpm-polarity", "shipped-bpm"),
        ("orm-dual-fault", "shipped-orm"),
    ):
        assert scenario_errors(document, by_name[rewritten]) == scenario_errors(
            document, by_name[shipped]
        )
    records = FacilityRecords(document)
    line = {c for c in records.ids("channel") if records.wiring_model(c) == "LTB"}
    assert line
    assert channel_faults(records, by_name["line-server-stopped"]) == dict.fromkeys(
        line, "unreachable"
    )
    code = document["identity"]["code"]
    (answering,) = done.answering.values()
    assert f"{code}:SIM:LTB:STATUS" in answering and f"{code}:SIM:LTB:HEARTBEAT" in answering


def _tree(tmp_path: Path, scenarios: dict[str, str], tree: dict[str, Any] | None = None) -> Path:
    pytest.importorskip("at")
    texts = {f"{SCENARIOS}/{name}.yaml": text for name, text in scenarios.items()}
    return write_tree(tmp_path / "facility", {**(tree or ring_tree()), **texts})


def ring_tree() -> dict[str, Any]:
    """The synthetic tree with BPM1 wired as a monitor reading."""
    tree = deck_tree()
    model(tree, "SR")["wiring"][2]["engine"] = {"axis": "x"}
    return tree


def _stated(root: Path, name: str) -> Any:
    return yaml.safe_load((root / SCENARIOS / f"{name}.yaml").read_text(encoding="utf-8"))


def _files(root: Path) -> dict[str, bytes]:
    return {str(path): path.read_bytes() for path in sorted(root.rglob("*")) if path.is_file()}


def test_each_fault_goes_where_it_sits(tmp_path: Path) -> None:
    root = _tree(
        tmp_path,
        {
            "all": "faults:\n"
            "  SR:\n"
            "    # The monitor hangs askew.\n"
            "    BPM1:X: {roll: 0.002, offset: 1.0e-4}\n"
            "    QD:SP: 0.5  # a start value\n"
            "    QF:SP: {cal_factor: -0.5}\n"
            "    QD/dx: 5.0e-5\n"
            "    QFA:\n"
            "      dy: 1.0e-5  # measured\n"
            "    lattice: {circumference_error: 1.0e-4}\n"
            "  LINE:\n"
            "    LQ:SP/polarity: -1\n"
        },
    )

    done = rewrite_scenarios(root)

    assert done.problems == {}
    assert _stated(root, "all") == {
        "errors": {
            "channels": {
                "BPM1:X": {"offset": 1.0e-4},
                "QF:SP": {"polarity": -1, "cal_factor": 0.5},
                "LQ:SP": {"polarity": -1},
            },
            "devices": {"SR/BPM1": {"roll": 0.002}},
            "elements": {"SR": {"QD": {"dx": 5.0e-5}, "QFA": {"dy": 1.0e-5}}},
            "places": {"SR": {"circumference_error": 1.0e-4}},
        },
        "overrides": {"QD:SP": 0.5},
    }
    text = (root / SCENARIOS / "all.yaml").read_text(encoding="utf-8")
    assert "dy: 1.0e-5  # measured\n" in text
    assert done.lost == {
        f"{SCENARIOS}/all.yaml": [
            "line 3: # The monitor hangs askew.",
            "line 5: # a start value",
        ]
    }


def test_overrides_the_file_already_states_take_the_start_values(tmp_path: Path) -> None:
    root = _tree(
        tmp_path,
        {
            "more": "overrides:\n  QF:SP: 0.4  # nominal\n\n# The faults.\n"
            "faults: {SR: {QD:SP: -0.5}}\ndescription: More.\n"
        },
    )

    assert rewrite_scenarios(root).problems == {}

    assert (root / SCENARIOS / "more.yaml").read_text(encoding="utf-8") == (
        "overrides:\n  QF:SP: 0.4  # nominal\n  QD:SP: -0.5\n\n# The faults.\ndescription: More.\n"
    )


def test_channel_faults_are_keyed_by_word(tmp_path: Path) -> None:
    root = _tree(
        tmp_path,
        {
            "words": "channel_faults:\n  QD:SP: stuck  # its driver\n  BPM1:X: frozen\n"
            "  QF:SP: stuck\nstopped_servers: [sim-LINE]\n"
        },
    )

    done = rewrite_scenarios(root)

    assert done.problems == {}
    assert (root / SCENARIOS / "words.yaml").read_text(encoding="utf-8") == (
        "channel_faults:\n  stuck:\n    - QD:SP  # its driver\n    - QF:SP\n"
        "  frozen:\n    - BPM1:X\n  unreachable:\n    - LQ:SP\n"
    )


def test_the_texture_server_answers_for_every_channel_no_model_wires(tmp_path: Path) -> None:
    tree = ring_tree()
    tree["records/channels.yaml"] += [{"id": "ROOM:T"}, {"id": "ROOM:P"}]
    root = _tree(tmp_path, {"t": "stopped_servers: [sim-texture]\n"}, tree)

    assert rewrite_scenarios(root).problems == {}

    assert _stated(root, "t") == {"channel_faults": {"unreachable": ["ROOM:P", "ROOM:T"]}}


def test_a_selection_by_model_names_the_place_or_lists_the_readings(tmp_path: Path) -> None:
    tree = ring_tree()
    root = _tree(
        tmp_path / "place",
        {"s": "still:\n- {model: SR}  # the ring\n- LQ:SP\n"},
        tree,
    )
    assert rewrite_scenarios(root).problems == {}
    assert _stated(root, "s") == {"still": [{"place": "SR"}, "LQ:SP"]}

    # A channel at the place that the model does not wire: the place selects more.
    tree = ring_tree()
    tree["records/channels.yaml"].append({"id": "SR:T", "on": {"place": "SR"}})
    root = _tree(tmp_path / "list", {"s": "still: [{model: SR}]\n"}, tree)
    assert rewrite_scenarios(root).problems == {}
    assert _stated(root, "s") == {"still": ["BPM1:X", "QD:SP", "QF:SP"]}


def test_a_start_mark_goes_only_with_a_start_set_to_hold_it(tmp_path: Path) -> None:
    marked = {"on": "start: true\ndescription: On.\n", "off": "start: false\ndescription: Off.\n"}
    root = _tree(tmp_path, marked)

    left = rewrite_scenarios(root, write=False)
    assert list(left.texts) == [f"{SCENARIOS}/off.yaml"]
    (problem,) = left.problems[f"{SCENARIOS}/on.yaml"]
    assert "simulation.default_scenarios" in problem

    done = rewrite_scenarios(root, starts=True)
    assert done.problems == {} and done.started == ["on"]
    assert _stated(root, "on") == {"description": "On."}


@pytest.mark.parametrize(
    ("text", "named", "remedy"),
    [
        ("faults: {SR: {BPM1:X: 0.1}}\n", "faults.SR.BPM1:X", "errors.channels"),
        ("faults: {SR: {LQ:SP: 0.1}}\n", "faults.SR.LQ:SP", "overrides"),
        ("faults: {LINE: {QD:SP: {cal_factor: 0.5}}}\n", "faults.LINE.QD:SP", "errors.channels"),
        ("faults: {SR: {QDX: {dx: 1.0e-5}}}\n", "elements.SR.QDX.dx", "closest: QD"),
        ("faults: {SR: {QD:SP: {gain: 2.0}}}\n", "channels.QD:SP.gain", "cal_factor"),
        ("faults: {BOOSTER: {QD:SP: 0.1}}\n", "faults.BOOSTER", "errors"),
        ("faults: {SR: {nonsense: 1.0}}\n", "faults.SR.nonsense", "errors"),
        (
            "faults: {SR: {QD:SP: {cal_factor: -0.5, cal_offset: 1.0}}}\n",
            "faults.SR.QD:SP",
            "polarity: -1",
        ),
        (
            "faults: {SR: {QD:SP/cal_factor: -0.5, QD:SP/cal_offset: 1.0}}\n",
            "faults.SR.QD:SP",
            "polarity: -1",
        ),
        (
            "faults: {SR: {QD:SP: {cal_offset: 1.0}, QD:SP/cal_factor: -0.5}}\n",
            "faults.SR.QD:SP",
            "polarity: -1",
        ),
        (
            "faults: {SR: {QD:SP/cal_factor: -0.5, QD:SP/polarity: -1}}\n",
            "faults.SR.QD:SP",
            "polarity",
        ),
        (
            "faults: {SR: {BPM1:X: {roll: 0.002}, BPM1:X/roll: 0.003}}\n",
            "faults.SR.BPM1:X/roll",
            "a second time",
        ),
        ("overrides: {QD:SP: 1.0}\nfaults: {SR: {QD:SP: 0.5}}\n", "QD:SP", "one override"),
        ("stopped_servers: [sim-BOOSTER]\n", "sim-BOOSTER", "no model"),
        ("start_on: [va]\n", "start_on", "simulation.default_scenarios"),
        (
            "channel_faults: {QD:SP: stuck}\nstopped_servers: [sim-SR]\n",
            "both reach QD:SP",
            "one word",
        ),
    ],
)
def test_what_the_tree_does_not_decide_leaves_the_file_whole(
    tmp_path: Path, text: str, named: str, remedy: str
) -> None:
    root = _tree(
        tmp_path,
        {
            "open": f"{text}description: Open.\n",
            "sound": "faults: {SR: {BPM1:X: {polarity: -1}}}\n",
        },
    )

    done = rewrite_scenarios(root, starts=True)

    assert (root / SCENARIOS / "open.yaml").read_text(
        encoding="utf-8"
    ) == f"{text}description: Open.\n"
    problems = " ".join(done.problems[f"{SCENARIOS}/open.yaml"])
    assert named in problems and remedy in problems
    assert _stated(root, "sound") == {"errors": {"channels": {"BPM1:X": {"polarity": -1}}}}


def test_one_undecided_entry_keeps_the_decided_ones_of_its_file(tmp_path: Path) -> None:
    text = "faults:\n  SR:\n    QD:SP: {cal_factor: 0.5}\n    BPM1:X: 0.1\n"
    root = _tree(tmp_path, {"mixed": text})
    before = _files(root)

    done = rewrite_scenarios(root)

    assert done.texts == {} and len(done.problems[f"{SCENARIOS}/mixed.yaml"]) == 1
    assert _files(root) == before


def test_a_model_the_deployment_does_not_simulate_is_left_to_its_author(tmp_path: Path) -> None:
    """There a start value and a stopped server did nothing, and their successors would act."""
    root = _tree(
        tmp_path,
        {
            "value": "faults: {LINE: {LQ:SP: 0.5}}\n",
            "server": "stopped_servers: [sim-LINE]\n",
            "error": "faults: {LINE: {LQ:SP: {cal_factor: 0.5}}}\n",
        },
    )

    done = rewrite_scenarios(root, simulated=["SR"])

    assert list(done.texts) == [f"{SCENARIOS}/error.yaml"]
    assert all("simulation.models" in " ".join(lines) for lines in done.problems.values())


def test_no_file_changes_when_one_cannot_be_written(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sound = "faults: {SR: {BPM1:X: {polarity: -1}}}\n"
    root = _tree(tmp_path, {"a": sound, "b": sound})
    before = _files(root)
    write = Path.write_text

    def full(path: Path, *args: Any, **kwargs: Any) -> int:
        if path.parent == root / SCENARIOS and "b.yaml" in path.name:
            raise OSError("no space left on device")
        return write(path, *args, **kwargs)

    monkeypatch.setattr(Path, "write_text", full)
    with pytest.raises(OSError, match="no space left"):
        rewrite_scenarios(root)

    assert _files(root) == before


def test_a_tree_that_does_not_build_keeps_its_scenarios(tmp_path: Path) -> None:
    tree = ring_tree()
    model(tree, "SR")["wiring"][0]["slices"] = [{"element": "NOWHERE"}]
    root = _tree(tmp_path, {"a": "faults: {SR: {BPM1:X: {polarity: -1}}}\n"}, tree)
    before = _files(root)

    done = rewrite_scenarios(root)

    reasons = " ".join(done.problems[f"{SCENARIOS}/a.yaml"])
    assert "`errors`" in reasons and "NOWHERE" in reasons
    assert _files(root) == before


def test_a_mark_the_start_set_already_lists_goes(tmp_path: Path) -> None:
    root = _tree(tmp_path, {"on": "start: true\ndescription: On.\n"})

    done = rewrite_scenarios(root, listed=["on"])

    assert done.problems == {} and done.started == []
    assert _stated(root, "on") == {"description": "On."}


def test_a_file_that_states_nothing_else_is_left_empty(tmp_path: Path) -> None:
    root = _tree(tmp_path, {"on": "# Runs from the start.\nstart: true\n"})

    done = rewrite_scenarios(root, starts=True)

    assert done.problems == {} and done.started == ["on"]
    text = (root / SCENARIOS / "on.yaml").read_text(encoding="utf-8")
    assert text == "# Runs from the start.\n{}\n"


def test_scenarios_that_can_no_longer_be_active_together_are_named(tmp_path: Path) -> None:
    error = "faults: {LINE: {LQ:SP: {cal_factor: 0.5}}}\n"
    root = _tree(
        tmp_path,
        {
            "server": "stopped_servers: [sim-LINE]\n",
            "error": error,
            "same": error,
            "ring": "faults: {SR: {QD:SP: {cal_factor: 0.5}}}\n",
            "value": "overrides: {LQ:SP: 0.5}\n",
            "value-too": "overrides: {LQ:SP: 0.4}\n",
        },
    )

    done = rewrite_scenarios(root)

    assert done.problems == {}
    # `error` and `same`, and the two values, conflicted before.
    assert done.conflicts == {
        ("error", "server"): ["LQ:SP"],
        ("same", "server"): ["LQ:SP"],
        ("server", "value"): ["LQ:SP"],
        ("server", "value-too"): ["LQ:SP"],
    }


def test_a_link_to_nowhere_does_not_stop_the_rewrite(tmp_path: Path) -> None:
    root = _tree(tmp_path, {"a": "faults: {SR: {BPM1:X: {polarity: -1}}}\n"})
    (root / "records" / ".#devices.yaml").symlink_to("someone@host.1234")
    (root / SCENARIOS / ".#a.yaml").symlink_to("someone@host.1234")

    done = rewrite_scenarios(root)

    assert done.problems == {} and list(done.texts) == [f"{SCENARIOS}/a.yaml"]


def test_an_entry_of_an_undecided_nominal_can_still_be_cited(tmp_path: Path) -> None:
    logbook = (
        "logbook:\n- entry_id: LOG-1\n  when: {days_ago: 1, time: '11:20:00'}\n"
        "  author: S. Okafor\n  title: Noted\n  text: Noted.\n"
    )
    session = (
        "sessions:\n- slug: one\n  title: One\n  when: {days_ago: 1, time: '12:00:00'}\n"
        "  parts:\n  - title: One\n    turns:\n    - prompt: What happened?\n"
        "      at_offset_s: 0\n      channels: []\n      logbook_ids: [LOG-1]\n      steps: [{answer: Nothing.}]\n"
    )
    root = _tree(
        tmp_path,
        {
            "nominal": f"faults: {{SR: {{BPM1:X: 0.1}}}}\n{logbook}",
            "cites": f"faults: {{SR: {{BPM1:X: {{polarity: -1}}}}}}\n{session}",
        },
    )

    done = rewrite_scenarios(root)

    assert list(done.problems) == [f"{SCENARIOS}/nominal.yaml"]
    assert list(done.texts) == [f"{SCENARIOS}/cites.yaml"]


def test_a_file_keeps_its_line_ends(tmp_path: Path) -> None:
    root = _tree(tmp_path, {"a": ""})
    path = root / SCENARIOS / "a.yaml"
    path.write_bytes(b"description: A.\r\nfaults:\r\n  SR:\r\n    QD:SP: 0.5\r\n")

    assert rewrite_scenarios(root).problems == {}

    assert path.read_bytes() == b"description: A.\r\noverrides:\r\n  QD:SP: 0.5\r\n"


def test_the_command_says_what_it_did(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    root = _tree(tmp_path, {"a": "stopped_servers: [sim-LINE]\n", "b": "start: true\n"})

    assert _main([str(root)]) == 1

    output = capsys.readouterr().out
    assert f"rewrote {root / SCENARIOS / 'a.yaml'}" in output
    # The tree states no identity, so the code its addresses begin with is not known.
    assert "<code>:SIM:LINE:STATUS" in output
    assert f"not rewritten: {root / SCENARIOS / 'b.yaml'}: `start`" in output
    assert _main([]) == 2
