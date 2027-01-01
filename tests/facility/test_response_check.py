"""The response check ``osprey facility validate`` runs per kept response export.

The tree cases import a fixture tree's exports into a fresh ``facility/``
under the tree's mapping, widen the limits records the build names, and hold
each model's kept ``imported/mml/<model>.response.json`` against the model.
The figure cases build entries by hand, and the spear3 case pins every
block's figures.
"""

from __future__ import annotations

import copy
import io
import json
import math
import shutil
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
import yaml
from click.testing import CliRunner, Result

from osprey.cli.main import cli
from osprey.upgrade.stamp import current_deployment_format, write_deployment_stamp
from osprey_connectors.simulation.engines import record_addresses
from osprey_facility.build import build_facility
from osprey_facility.format_stamp import current_facility_format, write_facility_stamp
from osprey_facility.layers.mml import response_check
from osprey_facility.layers.mml.importer import LAYER_DIR, import_mml
from osprey_facility.layers.mml.mapping import MAPPING_FILE
from osprey_facility.layers.mml.response_check import (
    Block,
    Entry,
    LeftOut,
    ModelCheck,
    banded,
    check_responses,
    compare,
    figures,
    judge,
    report,
)
from osprey_facility.layers.mml.rows import read_rows
from tests._builds import FRAMEWORK_CHECKS
from tests.facility._limits_render import without_limits_findings
from tests.facility._mml_built import WIDENED, widen
from tests.facility.test_mml_layer_seed_once import OUTSIDE

REPO_ROOT = Path(__file__).resolve().parents[2]
FIXTURES = REPO_ROOT / "tests" / "fixtures" / "mml"

#: Each tree's exports, by the stem every file of one export is named after.
TREES: dict[str, tuple[str, ...]] = {
    "spear3": ("spear3.storagering",),
    "nsls2": ("nsls2.storagering", "nsls2.ltb"),
    "synthetic": ("quokka.sr",),
}

SPEAR3_LINE = (
    "response check StorageRing: measured BPMx/HCM median ratio 0.922 (pass at 0.8 to 1.25)"
)
SPEAR3_REVERSED_LINE = (
    "response check StorageRing: reversed columns set aside 3 "
    "(BPMx/HCM 3: 09S-COR1H:CurrSetpt, 09S-COR2H:CurrSetpt, 09S-COR4H:CurrSetpt)"
)
#: The spear3 export states two positions 14 µm past its periodic deck's end; a
#: clean validate places them modulo the deck and prints one line per device
#: before its response-check line.
SPEAR3_WRAPPED_LINES = (
    "facility: place-wrapped: device StorageRing/VG55_AM1 — layer mml states s 234.144"
    " in periodic model StorageRing, outside its deck of length 234.143986; the device"
    " is placed at s 1.35099997e-05; fix: state an s within [0, 234.143986], or drop it",
    "facility: place-wrapped: device StorageRing/VP28_AM1 — layer mml states s 234.144"
    " in periodic model StorageRing, outside its deck of length 234.143986; the device"
    " is placed at s 1.35099997e-05; fix: state an s within [0, 234.143986], or drop it",
)
NSLS2_LINES = [
    "response check LTB: model BPMx/HCM inside band 1.000 (pass at 0.99)",
    "response check StorageRing: model BPMx/HCM inside band 1.000 (pass at 0.99)",
]
SYNTHETIC_LINE = "response check SR: model BPMx/HC inside band 1.000 (pass at 0.99)"

#: The synthetic tree's one setpoint whose nominal lies outside its stated band,
#: with the edge that holds it.
SYNTHETIC_WIDENED: dict[str, tuple[str, float]] = {OUTSIDE: ("max_value", 2.0)}


def _repo(root: Path, tree: str) -> Path:
    """A repo whose ``facility/`` is one fixture tree, imported and building clean.

    Both rows are stamped current, so no format notice precedes the check's lines.
    """
    facility = root / "facility"
    target = facility / MAPPING_FILE
    target.parent.mkdir(parents=True)
    shutil.copyfile(FIXTURES / tree / MAPPING_FILE, target)
    import_mml([FIXTURES / tree / f"{stem}.ao.json" for stem in TREES[tree]], facility)
    widen(facility, WIDENED.get(tree, {}))
    if tree == "synthetic":
        widen(facility, SYNTHETIC_WIDENED)
    (root / "profile.yml").write_text("name: scratch\nproject_name: scratch\n", encoding="utf-8")
    write_deployment_stamp(root, current_deployment_format(), release=None)
    write_facility_stamp(facility, current_facility_format())
    return root


def _facility(repo: Path) -> Path:
    return repo / "facility"


#: The columns of NSLS-II's storage-ring export the check sweeps, the same in
#: every block: one corrector of each of the six positions of a cell, in six
#: cells spread round the ring.
NSLS2_SR_COLUMNS = tuple(range(0, 180, 31))


def _keep_columns(path: Path, columns: tuple[int, ...]) -> None:
    """Cut a kept response export down to ``columns`` of every block."""
    response = json.loads(path.read_text(encoding="utf-8"))
    for block in response["blocks"]:
        actuator = block["actuator"]
        for key in ("device_list", "status", "data"):
            actuator[key] = [actuator[key][column] for column in columns]
        block["actuator_delta"] = [block["actuator_delta"][column] for column in columns]
        block["data"] = [[row[column] for column in columns] for row in block["data"]]
    path.write_text(json.dumps(response), encoding="utf-8")


def _model(document: dict[str, Any], name: str) -> dict[str, Any]:
    model: dict[str, Any] = next(model for model in document["models"] if model["name"] == name)
    return model


def _snapshot(root: Path) -> dict[str, bytes | None]:
    return {
        path.relative_to(root).as_posix(): None if path.is_dir() else path.read_bytes()
        for path in sorted(root.rglob("*"))
    }


def _validate(repo: Path, monkeypatch: pytest.MonkeyPatch) -> Result:
    """Run ``osprey facility validate`` with the profile render left out.

    The response check runs on the facility file, before the render; the
    render of a whole profile is held by the verb's own cases.
    """
    from osprey.cli import build_cmd

    monkeypatch.setattr(build_cmd, "_render_project", lambda *args, **kwargs: None)
    # with no render there is no config.yml; the limits findings read it as empty
    monkeypatch.setattr(build_cmd, "_rendered_config", lambda *args, **kwargs: {})
    return CliRunner().invoke(cli, ["facility", "validate", "--repo", str(repo)])


@pytest.fixture(scope="module")
def spear3(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return _repo(tmp_path_factory.mktemp("spear3"), "spear3")


@pytest.fixture(scope="module")
def nsls2(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The nsls2 tree, its storage ring's export cut to :data:`NSLS2_SR_COLUMNS`.

    The whole export sweeps 180 correctors a block, each by two closed-orbit
    solves of a 3,510-element ring; the LTB's eight are kept whole.
    """
    repo = _repo(tmp_path_factory.mktemp("nsls2"), "nsls2")
    _keep_columns(_facility(repo) / LAYER_DIR / "StorageRing.response.json", NSLS2_SR_COLUMNS)
    return repo


@pytest.fixture(scope="module")
def synthetic(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return _repo(tmp_path_factory.mktemp("synthetic"), "synthetic")


@pytest.fixture(scope="module")
def nsls2_run(nsls2: Path) -> tuple[list[ModelCheck], dict[str, tuple[Block, ...]]]:
    """The nsls2 tree's checks, run once, with the blocks each model's check judged.

    The storage ring sweeps 12 correctors.
    """
    facility = _facility(nsls2)
    document = build_facility(facility, project_name="scratch", extra_checks=FRAMEWORK_CHECKS)
    judged: dict[str, tuple[Block, ...]] = {}

    def recording(
        facility_dir: Path, document: dict[str, Any], model: dict[str, Any]
    ) -> tuple[Block, ...]:
        blocks = compare(facility_dir, document, model)
        judged[str(model["name"])] = blocks
        return blocks

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(response_check, "compare", recording)
        checks = check_responses(facility, document)
    return checks, judged


@pytest.fixture(scope="module")
def nsls2_checks(
    nsls2_run: tuple[list[ModelCheck], dict[str, tuple[Block, ...]]],
) -> list[ModelCheck]:
    return nsls2_run[0]


@pytest.fixture(scope="module")
def spear3_document(spear3: Path) -> dict[str, Any]:
    """The spear3 tree's facility file; no case that reads it changes it."""
    return build_facility(_facility(spear3), project_name="scratch", extra_checks=FRAMEWORK_CHECKS)


@pytest.fixture(scope="module")
def spear3_blocks(spear3: Path, spear3_document: dict[str, Any]) -> tuple[Block, ...]:
    return compare(_facility(spear3), spear3_document, _model(spear3_document, "StorageRing"))


@pytest.fixture(scope="module")
def synthetic_blocks(synthetic: Path) -> tuple[Block, ...]:
    facility = _facility(synthetic)
    document = build_facility(facility, project_name="scratch", extra_checks=FRAMEWORK_CHECKS)
    return compare(facility, document, _model(document, "SR"))


# --- the verb -----------------------------------------------------------------------


def test_a_measured_export_prints_its_wrapped_positions_then_its_lines_and_exits_0(
    spear3: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    before = _snapshot(spear3)

    result = _validate(spear3, monkeypatch)

    assert result.exit_code == 0, result.output
    assert (result.stdout, without_limits_findings(result.stderr)) == (
        "",
        "\n".join((*SPEAR3_WRAPPED_LINES, SPEAR3_LINE, SPEAR3_REVERSED_LINE)) + "\n",
    )
    assert _snapshot(spear3) == before


def test_a_model_derived_export_prints_one_line_and_exits_0(
    synthetic: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The export's one monitor device whose status flag is down is not counted."""
    before = _snapshot(synthetic)

    result = _validate(synthetic, monkeypatch)

    assert result.exit_code == 0, result.output
    assert (result.stdout, without_limits_findings(result.stderr)) == ("", SYNTHETIC_LINE + "\n")
    assert _snapshot(synthetic) == before


#: Each nsls2 model's blocks: whether each is judged, and how many entries it compared.
NSLS2_BLOCKS: dict[str, list[tuple[str, bool, int]]] = {
    "LTB": [
        ("BPMx/HCM", True, 48),
        ("BPMx/VCM", False, 48),
        ("BPMy/HCM", False, 48),
        ("BPMy/VCM", True, 48),
    ],
    "StorageRing": [
        ("BPMx/HCM", True, 1080),
        ("BPMx/VCM", False, 1080),
        ("BPMy/HCM", False, 1080),
        ("BPMy/VCM", True, 1080),
    ],
}


def test_a_model_derived_export_passes_block_by_block(
    nsls2_run: tuple[list[ModelCheck], dict[str, tuple[Block, ...]]],
) -> None:
    """Every judged block of each model's export passes on its own verdict."""
    checks, judged = nsls2_run

    assert [check.line for check in checks] == NSLS2_LINES
    assert all(check.passed for check in checks)
    assert {
        name: [(block.name, block.judged, block.full.compared) for block in blocks]
        for name, blocks in judged.items()
    } == NSLS2_BLOCKS
    assert {
        name: [ModelCheck(name, judge([block])).line for block in blocks if block.judged]
        for name, blocks in judged.items()
    } == {
        name: [
            f"response check {name}: model {block} inside band 1.000 (pass at 0.99)"
            for block, is_judged, _ in blocks
            if is_judged
        ]
        for name, blocks in NSLS2_BLOCKS.items()
    }


def test_every_nsls2_monitor_row_is_wired_so_each_model_prints_one_line(
    nsls2_checks: list[ModelCheck],
) -> None:
    """Every monitor family of both nsls2 exports is wired, so no row is left out."""
    stream = io.StringIO()

    passed = report(nsls2_checks, stream)

    assert passed
    assert stream.getvalue().splitlines() == NSLS2_LINES


def test_one_judged_block_scaled_by_a_tenth_exits_1(
    synthetic: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The first block, scaled; the other judged block still passes, and the line names the first."""
    repo = tmp_path / "synthetic"
    shutil.copytree(synthetic, repo)
    path = _facility(repo) / LAYER_DIR / "SR.response.json"
    response = json.loads(path.read_text(encoding="utf-8"))
    block = response["blocks"][0]
    assert (block["monitor"]["family"], block["actuator"]["family"]) == ("BPMx", "HC")
    assert block["origin"] == "model"
    block["data"] = [[1.10 * value for value in row] for row in block["data"]]
    path.write_text(json.dumps(response), encoding="utf-8")
    before = _snapshot(repo)

    result = _validate(repo, monkeypatch)

    assert result.exit_code == 1, result.output
    assert (result.stdout, without_limits_findings(result.stderr)) == (
        "",
        "response check SR: model BPMx/HC inside band 0.000 (fail at 0.99)\n",
    )
    assert _snapshot(repo) == before


def test_a_tree_without_a_kept_export_checks_nothing(synthetic: Path, tmp_path: Path) -> None:
    repo = tmp_path / "synthetic"
    shutil.copytree(synthetic, repo)
    facility = _facility(repo)
    (facility / LAYER_DIR / "SR.response.json").unlink()

    assert (
        check_responses(
            facility,
            build_facility(facility, project_name="scratch", extra_checks=FRAMEWORK_CHECKS),
        )
        == []
    )


def test_an_unreadable_export_exits_1_without_a_traceback(
    synthetic: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = tmp_path / "synthetic"
    shutil.copytree(synthetic, repo)
    (_facility(repo) / LAYER_DIR / "SR.response.json").write_text("{", encoding="utf-8")

    result = _validate(repo, monkeypatch)

    assert result.exit_code == 1
    assert "The response check cannot run." in result.stderr
    assert "Traceback" not in result.output


def test_a_corrector_record_naming_no_element_stops_the_build_before_the_response_check(
    synthetic: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A setpoint naming no element has no start value to read, so the build stops first."""
    facility = _facility(synthetic)
    document = build_facility(facility, project_name="scratch", extra_checks=FRAMEWORK_CHECKS)
    model = next(model for model in document["models"] if model["name"] == "SR")
    corrector = next(
        block for block in compare(facility, document, model) if block.name == "BPMx/HC"
    )
    address = corrector.entries[0].actuator_address
    repo = tmp_path / "synthetic"
    shutil.copytree(synthetic, repo)
    path = _facility(repo) / LAYER_DIR / "models.yaml"
    models = yaml.safe_load(path.read_text(encoding="utf-8"))
    wiring = next(model for model in models if model["name"] == "SR")["wiring"]
    record = next(record for record in wiring if address in record_addresses(record))
    record.pop("element", None)
    record.pop("slices", None)
    path.write_text(yaml.safe_dump(models, sort_keys=False), encoding="utf-8")

    result = _validate(repo, monkeypatch)

    assert result.exit_code == 1, result.output
    assert any(
        "facility: engine-invalid: wiring " in line
        and f"{address}: no element to read a start value from" in line
        for line in result.stderr.splitlines()
    ), result.stderr
    assert "response check" not in result.stderr
    assert "The response check cannot run." not in result.stderr


# --- the figures on a real export -------------------------------------------------


def test_spear3_holds_its_counts(spear3_blocks: tuple[Block, ...]) -> None:
    """The orbit-response figures of the spear3 export, block by block.

    A cross-plane block's model entries are the deck's coupling at the noise
    level, so an unjudged block counts no sign agreement: its ``agreed`` is
    ``None``. Every other figure is pinned for every block.
    """

    def row(block: Block) -> tuple[Any, ...]:
        full = block.full
        return (
            block.judged,
            full.compared,
            full.passed,
            full.agreed,
            full.checked,
            len(block.reversed_columns),
        )

    table = {block.name: row(block) for block in spear3_blocks}
    assert table == {
        "BPMx/HCM": (True, 3306, 795, 3064, 3231, 3),
        "BPMx/VCM": (False, 3192, 387, None, 11, 0),
        "BPMy/HCM": (False, 3306, 753, None, 0, 0),
        "BPMy/VCM": (True, 3192, 1358, 3007, 3007, 0),
    }
    assert {block.origin for block in spear3_blocks} == {"measured"}
    ratios = {block.name: block.full.median_ratio for block in spear3_blocks}
    assert ratios["BPMx/HCM"] == pytest.approx(0.921625, rel=1e-5)
    assert ratios["BPMy/VCM"] == pytest.approx(0.944868, rel=1e-5)


# --- the bars -----------------------------------------------------------------------


def _block(
    origin: str,
    pairs: list[tuple[float, float]],
    *,
    judged: bool = True,
    columns: int = 1,
    name: str = "BPMx",
) -> Block:
    """A banded block of ``(file, model)`` entries, dealt over ``columns`` columns."""
    entries = tuple(
        Entry(
            monitor_address=f"M{index}",
            actuator_address=f"A{index % columns}",
            monitor_device=index // columns + 1,
            actuator_device=index % columns + 1,
            file_value=file_value,
            model_value=model_value,
        )
        for index, (file_value, model_value) in enumerate(pairs)
    )
    block = Block(name, "HCM", origin, entries, judged)
    floor = response_check.FLOOR_FRACTION * math.sqrt(
        sum(file_value**2 for file_value, _ in pairs) / len(pairs)
    )
    return banded(block, floor)


def _line(*blocks: Block) -> str:
    return ModelCheck("SR", judge(blocks)).line


def test_a_check_that_left_nothing_out_prints_one_line() -> None:
    check = ModelCheck("SR", judge([_block("model", [(1.0, 1.0)] * 4)]))

    assert check.lines == [check.line]


def test_the_left_out_line_counts_each_reason() -> None:
    left_out = LeftOut(unwired=3, no_width=1) + LeftOut(unsolved=1)
    check = ModelCheck("SR", judge([_block("model", [(1.0, 1.0)] * 4)]), left_out)

    assert check.lines == [
        "response check SR: model BPMx/HCM inside band 1.000 (pass at 0.99)",
        "response check SR: left out 5 rows "
        "(3 unwired, 1 no width, 1 unsolved, 0 table calibration)",
    ]


def test_a_failing_model_after_a_passing_one_prints_both_lines_and_fails() -> None:
    """Every model's lines are printed, in order; one failing model fails the report."""
    passing = ModelCheck("LTB", judge([_block("model", [(1.0, 1.0)] * 10)]))
    failing = ModelCheck("SR", judge([_block("model", [(1.0, 2.0)] * 10)]))
    stream = io.StringIO()

    passed = report([passing, failing], stream)

    assert not passed
    assert stream.getvalue().splitlines() == [
        "response check LTB: model BPMx/HCM inside band 1.000 (pass at 0.99)",
        "response check SR: model BPMx/HCM inside band 0.000 (fail at 0.99)",
    ]


def test_an_entry_is_banded_at_five_per_cent_of_itself_or_of_the_floor() -> None:
    block = _block("model", [(1.0, 1.04), (1.0, 1.06), (0.01, 0.012), (0.01, 0.02)])
    floor = 0.1 * math.sqrt((1.0 + 1.0 + 1e-4 + 1e-4) / 4)

    assert [entry.floor for entry in block.entries] == pytest.approx([floor] * 4)
    assert [entry.tolerance for entry in block.entries] == pytest.approx(
        [0.05, 0.05, 0.05 * floor, 0.05 * floor]
    )
    assert [entry.passed for entry in block.entries] == [True, False, True, False]
    assert [entry.above_floor for entry in block.entries] == [True, True, False, False]


def test_a_model_derived_block_needs_ninety_nine_per_cent_inside_the_band() -> None:
    inside = [(1.0, 1.0)] * 99
    assert _line(_block("model", [*inside, (1.0, 2.0)])) == (
        "response check SR: model BPMx/HCM inside band 0.990 (pass at 0.99)"
    )
    assert _line(_block("model", [*inside[:97], (1.0, 2.0), (1.0, 2.0)])) == (
        "response check SR: model BPMx/HCM inside band 0.980 (fail at 0.99)"
    )


def test_a_measured_block_is_read_through_its_median_ratio_and_its_sign() -> None:
    assert _line(_block("measured", [(1.0, 0.9)] * 20)) == (
        "response check SR: measured BPMx/HCM median ratio 0.900 (pass at 0.8 to 1.25)"
    )
    assert _line(_block("measured", [(1.0, 0.79)] * 20)) == (
        "response check SR: measured BPMx/HCM median ratio 0.790 (fail at 0.8 to 1.25)"
    )
    assert _line(_block("measured", [(1.0, 1.26)] * 20)) == (
        "response check SR: measured BPMx/HCM median ratio 1.260 (fail at 0.8 to 1.25)"
    )
    flipped = [(1.0, 1.0)] * 18 + [(1.0, -1.0)] * 2
    assert _line(_block("measured", flipped)) == (
        "response check SR: measured BPMx/HCM sign agreement 0.900 (fail at 0.95)"
    )


def test_a_judged_block_needs_one_entry_above_the_floor() -> None:
    assert _line(_block("model", [(0.0, 0.0)] * 4)) == (
        "response check SR: model BPMx/HCM above floor 0 (fail at 1)"
    )
    assert _line(_block("measured", [(0.0, 0.0)] * 4)) == (
        "response check SR: measured BPMx/HCM above floor 0 (fail at 1)"
    )


def test_a_failing_block_is_named_ahead_of_a_passing_one() -> None:
    good = _block("model", [(1.0, 1.0)] * 10, name="BPMy")
    bad = _block("model", [(1.0, 2.0)] * 10)

    assert _line(good, bad) == "response check SR: model BPMx/HCM inside band 0.000 (fail at 0.99)"
    assert _line(bad, good) == "response check SR: model BPMx/HCM inside band 0.000 (fail at 0.99)"


def test_a_cross_plane_block_is_judged_by_nothing() -> None:
    cross = _block("model", [(1.0, 2.0)] * 10, judged=False)
    good = _block("model", [(1.0, 1.0)] * 10, name="BPMy")

    assert (
        _line(cross, good) == "response check SR: model BPMy/HCM inside band 1.000 (pass at 0.99)"
    )


def test_an_export_no_block_of_which_is_judged_fails() -> None:
    cross = _block("model", [(1.0, 1.0)] * 10, judged=False)

    check = ModelCheck("SR", judge([cross], "model"))

    assert check.line == "response check SR: model - judged blocks 0 (fail at 1)"
    assert not check.passed


def test_an_export_of_no_block_passes() -> None:
    """It states nothing the model could contradict."""
    check = ModelCheck("SR", judge([], "unstated"))

    assert check.line == "response check SR: unstated - judged blocks 0 (pass at 0)"
    assert check.passed


def _with_response(source: Path, target: Path, response: dict[str, Any]) -> Path:
    """A copy of a repo whose kept export holds ``response`` beside its own header."""
    shutil.copytree(source, target)
    path = _facility(target) / LAYER_DIR / "SR.response.json"
    header = json.loads(path.read_text(encoding="utf-8"))
    header.pop("blocks")
    path.write_text(json.dumps(header | response), encoding="utf-8")
    return target


@pytest.mark.parametrize(
    ("response", "line"),
    [
        (
            {"refused": "Error using getrespmat\n  no response file"},
            "response check SR: not checked, the export was refused: "
            "Error using getrespmat no response file",
        ),
        ({"refused": ""}, "response check SR: not checked, the export was refused"),
        ({"blocks": []}, "response check SR: unstated - judged blocks 0 (pass at 0)"),
    ],
)
def test_an_export_that_states_no_response_does_not_fail_validate(
    synthetic: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    response: dict[str, Any],
    line: str,
) -> None:
    """The exporter writes ``refused`` where the machine has no stored response."""
    repo = _with_response(synthetic, tmp_path / "refused", response)

    result = _validate(repo, monkeypatch)

    assert [said for said in result.stderr.splitlines() if "response check" in said] == [line]
    assert result.exit_code == 0, result.output


def test_a_corrector_judged_only_below_the_floor_fails() -> None:
    """Its sizable entries are in the part nothing judges, so nothing vouches for it."""
    good = _block("measured", [(1.0, 1.0), (0.001, 0.001)] * 10, columns=2, name="BPMy")
    cross = _block("measured", [(0.001, 1.0), (1.0, 0.001)] * 10, columns=2, judged=False)

    assert _line(good, cross) == (
        "response check SR: measured BPMx/HCM correctors not judged 1: A1 (fail at 0)"
    )
    assert _line(good) == (
        "response check SR: measured BPMy/HCM median ratio 1.000 (pass at 0.8 to 1.25)"
    )


def test_the_correctors_nothing_judges_are_named_up_to_three() -> None:
    good = _block("model", [(1.0, 1.0)] * 10, name="BPMy")
    cross = _block("model", [(1.0, 1.0)] * 10, columns=5, judged=False)
    cross = replace(
        cross,
        entries=tuple(
            replace(entry, actuator_address=f"D{entry.actuator_device}") for entry in cross.entries
        ),
    )

    assert _line(good, cross) == (
        "response check SR: model BPMx/HCM correctors not judged 5: D1, D2, D3 and 2 more "
        "(fail at 0)"
    )


def test_a_family_that_steers_nothing_is_not_held_to_a_judged_entry() -> None:
    good = _block("model", [(1.0, 1.0)] * 10, name="BPMy")
    strength = replace(
        _block("model", [(1.0, 1.0)] * 10, judged=False), actuator_family="QF", steers=False
    )
    strength = replace(
        strength, entries=tuple(replace(e, actuator_address="Q") for e in strength.entries)
    )

    assert _line(good, strength) == (
        "response check SR: model BPMy/HCM inside band 1.000 (pass at 0.99)"
    )


def test_a_cross_plane_block_counts_no_sign_agreement() -> None:
    """Above-floor entries whose signs all agree count only where the block is judged."""
    pairs = [(1.0, 1.0)] * 10
    cross = _block("measured", pairs, judged=False)
    judged = _block("measured", pairs)

    for weighed in (cross.counts, cross.full, figures(cross.entries, judged=False)):
        assert weighed.checked == 10
        assert weighed.agreed is None
        assert math.isnan(weighed.sign_ratio)
    for weighed in (judged.counts, judged.full, figures(judged.entries)):
        assert weighed.checked == 10
        assert weighed.agreed == weighed.checked
        assert weighed.sign_ratio == 1.0


def test_a_reversed_column_is_set_aside() -> None:
    """Two columns of four entries; every entry of the second runs backwards."""
    pairs = [(1.0, 1.0), (1.0, -1.0)] * 4
    block = _block("measured", pairs, columns=2)

    assert block.reversed_columns == (2,)
    assert block.counts.compared == 4
    assert _line(block) == (
        "response check SR: measured BPMx/HCM median ratio 1.000 (pass at 0.8 to 1.25)"
    )


def test_the_reversed_correctors_of_a_passing_model_are_named(
    synthetic: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The block passes without the column, and the second line says it was left aside."""
    repo = tmp_path / "reversed"
    shutil.copytree(synthetic, repo)
    _reverse_the_fourth_corrector(repo, "BPMx")

    result = _validate(repo, monkeypatch)

    said = [line for line in result.stderr.splitlines() if "response check" in line]
    assert said[1:] == [
        "response check SR: reversed columns set aside 1 (BPMx/HC 1: QK:HC:4:CUR:SP)"
    ]
    assert "(pass at" in said[0]
    assert result.exit_code == 0, result.output


def test_the_reversed_correctors_are_named_up_to_three_per_block() -> None:
    aside = (("BPMx/HC", ("A", "B", "C", "D")), ("BPMy/VC", ("E",)))
    check = ModelCheck("SR", judge([_block("model", [(1.0, 1.0)])]), reversed_columns=aside)

    assert check.lines[1:] == [
        "response check SR: reversed columns set aside 5 "
        "(BPMx/HC 4: A, B, C and 1 more; BPMy/VC 1: E)"
    ]


def test_a_block_whose_every_column_is_reversed_says_so() -> None:
    assert _line(_block("model", [(1.0, -1.0)] * 4)) == (
        "response check SR: model BPMx/HCM columns not reversed 0 of 1 (fail at 1)"
    )


def test_a_column_half_flipped_is_not_reversed() -> None:
    block = _block("measured", [(1.0, 1.0), (1.0, -1.0)], columns=1)

    assert block.reversed_columns == ()
    assert block.counts.sign_ratio == 0.5


# --- the solve ----------------------------------------------------------------------


def test_a_corrector_whose_sweep_has_no_solve_leaves_its_column_out(
    synthetic: Path, synthetic_blocks: tuple[Block, ...], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The first sweep's solve is refused; every other column is still judged."""
    from lume_pyat.exceptions import OrbitSolveError
    from lume_pyat.simulator import PyATSimulator

    original = PyATSimulator.solve
    calls = {"count": 0}

    def solve(self: Any) -> Any:
        calls["count"] += 1
        if calls["count"] == 1:
            raise OrbitSolveError("closed orbit solve raised AtError: lost")
        return original(self)

    monkeypatch.setattr(PyATSimulator, "solve", solve)
    facility = _facility(synthetic)
    document = build_facility(facility, project_name="scratch", extra_checks=FRAMEWORK_CHECKS)

    blocks = compare(facility, document, _model(document, "SR"))

    def measured(block: Block, unsolved: str = "") -> list[tuple[str, str, float]]:
        return [
            (entry.monitor_address, entry.actuator_address, entry.model_value)
            for entry in block.entries
            if entry.actuator_address != unsolved
        ]

    unsolved = synthetic_blocks[0].entries[0].actuator_address
    assert [block.name for block in blocks] == [block.name for block in synthetic_blocks]
    for block, whole in zip(blocks, synthetic_blocks, strict=True):
        assert measured(block) == measured(whole, unsolved), block.name
    assert len(measured(blocks[0])) < len(measured(synthetic_blocks[0]))
    assert ModelCheck("SR", judge(blocks)).line.startswith(
        "response check SR: model BPMx/HC inside band "
    )
    assert sum((block.left_out for block in blocks), LeftOut()) == LeftOut(unsolved=2)


def test_a_model_is_swept_in_one_engine_call(
    synthetic: Path, synthetic_blocks: tuple[Block, ...], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every corrector of the model is stepped in one call of the engine."""
    from osprey.simulation.engines import pyat

    original = pyat.response_matrix
    calls: list[list[str]] = []

    def recording(deck: Any, wiring: Any, settings: Any, correctors: Any, step: Any) -> Any:
        calls.append(list(correctors))
        return original(deck, wiring, settings, correctors, step)

    monkeypatch.setattr(pyat, "response_matrix", recording)
    facility = _facility(synthetic)
    document = build_facility(facility, project_name="scratch", extra_checks=FRAMEWORK_CHECKS)

    blocks = compare(facility, document, _model(document, "SR"))

    def measured(block: Block) -> list[tuple[str, str, float]]:
        return [
            (entry.monitor_address, entry.actuator_address, entry.model_value)
            for entry in block.entries
        ]

    assert len(calls) == 1
    assert len(calls[0]) == len(set(calls[0]))
    assert [measured(block) for block in blocks] == [measured(block) for block in synthetic_blocks]


def test_of_two_correctors_only_the_one_with_no_solve_is_left_out(
    spear3: Path,
    spear3_document: dict[str, Any],
    spear3_blocks: tuple[Block, ...],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A refused step drops its own corrector; the other's response is a clean run's."""
    from lume_pyat.exceptions import OrbitSolveError
    from lume_pyat.simulator import PyATSimulator

    facility = _facility(spear3)
    model = _model(spear3_document, "StorageRing")
    first, second = list(
        dict.fromkeys(entry.actuator_address for entry in spear3_blocks[0].entries)
    )[:2]
    width = 1.5e-4
    wanted = [(first, width, width), (second, width, width)]

    def responses() -> dict[tuple[str, float], dict[str, float] | None]:
        return response_check._responses(
            response_check._engine(model),
            facility / model["deck"],
            list(model["wiring"]),
            model.get("settings"),
            wanted,
        )

    clean = responses()
    original = PyATSimulator.solve
    calls = {"count": 0}

    def solve(self: Any) -> Any:
        calls["count"] += 1
        if calls["count"] == 1:
            raise OrbitSolveError("closed orbit solve raised AtError: lost")
        return original(self)

    monkeypatch.setattr(PyATSimulator, "solve", solve)

    failing = responses()

    assert failing[(first, width)] is None
    assert clean[(first, width)]
    assert failing[(second, width)] == clean[(second, width)]


def test_a_corrector_the_engine_refuses_stays_loud(
    spear3: Path, spear3_document: dict[str, Any]
) -> None:
    """A corrector the model cannot step stops the check; it is never a column left out."""
    facility = _facility(spear3)
    model = _model(spear3_document, "StorageRing")

    with pytest.raises(
        ValueError, match="corrector NOT:A:SETPOINT is not a wired setpoint on an element"
    ):
        response_check._responses(
            response_check._engine(model),
            facility / model["deck"],
            list(model["wiring"]),
            model.get("settings"),
            [("NOT:A:SETPOINT", 1.0e-4, 1.0e-4)],
        )


def test_a_solve_error_the_engine_does_not_declare_stays_loud(
    spear3: Path, spear3_document: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The catch follows what the engine declares; it names no engine type."""
    from lume_pyat.exceptions import OrbitSolveError
    from lume_pyat.simulator import PyATSimulator

    from osprey.simulation.engines import pyat

    original = PyATSimulator.solve
    calls = {"count": 0}

    def solve(self: Any) -> Any:
        calls["count"] += 1
        if calls["count"] == 1:
            raise OrbitSolveError("closed orbit solve raised AtError: lost")
        return original(self)

    monkeypatch.setattr(PyATSimulator, "solve", solve)
    monkeypatch.setattr(pyat, "SOLVE_ERRORS", ())

    with pytest.raises(OrbitSolveError):
        compare(_facility(spear3), spear3_document, _model(spear3_document, "StorageRing"))


def test_a_monitor_with_a_table_calibration_is_left_out_and_counted(synthetic: Path) -> None:
    """The reading is carried into physics by one slope, which only a straight line has."""
    facility = _facility(synthetic)
    document = build_facility(facility, project_name="scratch", extra_checks=FRAMEWORK_CHECKS)
    model = next(model for model in document["models"] if model["name"] == "SR")
    address = "QK:BPMx:1:CUR:RB"
    record = next(record for record in model["wiring"] if address in record_addresses(record))
    record["calibration"] = {
        "curve": {"table": {"grid": [-1000.0, 0.0, 1000.0], "values": [-1.0, 0.0, 1.0]}},
        "inverse": {"table": {"grid": [-1.0, 0.0, 1.0], "values": [-1000.0, 0.0, 1000.0]}},
        "energy_scaling": "none",
    }

    blocks = compare(facility, document, model)

    assert [block.name for block in blocks if block.monitor_family == "BPMx"] == [
        "BPMx/HC",
        "BPMx/VC",
    ]
    assert all(entry.monitor_address != address for block in blocks for entry in block.entries)
    assert sum((block.left_out for block in blocks), LeftOut()) == LeftOut(table_calibration=2)
    assert ModelCheck("SR", judge(blocks), LeftOut(table_calibration=2)).lines[1] == (
        "response check SR: left out 2 rows "
        "(0 unwired, 0 no width, 0 unsolved, 2 table calibration)"
    )


def _with_a_deck_property_block(source: Path, root: Path) -> tuple[Path, int]:
    """A copy of ``source`` whose SR export gains a block swept by the ``BEND`` family.

    Returns:
        The copy and the number of ``BEND`` rows the new block states.
    """
    shutil.copytree(source, root)
    path = _facility(root) / LAYER_DIR / "SR.response.json"
    response = json.loads(path.read_text(encoding="utf-8"))
    block = copy.deepcopy(response["blocks"][0])
    assert (block["monitor"]["family"], block["actuator"]["family"]) == ("BPMx", "HC")
    rows = [list(key) for key in sorted(read_rows(_facility(root))[("SR", "BEND")])]
    n = len(rows)
    assert n > 0
    block["actuator"]["family"] = "BEND"
    block["actuator"]["device_list"] = rows
    block["actuator"]["status"] = [1] * n
    block["actuator"]["data"] = [0.0] * n
    block["actuator_delta"] = 1.0
    block["data"] = [[1.0e-3] * n for _ in block["monitor"]["device_list"]]
    response["blocks"].append(block)
    path.write_text(json.dumps(response), encoding="utf-8")
    return root, n


def test_a_corrector_record_naming_no_element_leaves_its_column_out_as_unwired(
    synthetic: Path, tmp_path: Path
) -> None:
    """A record driving a property of the whole deck is no column the sweep can step."""
    repo, n = _with_a_deck_property_block(synthetic, tmp_path / "synthetic")
    facility = _facility(repo)
    document = build_facility(facility, project_name="scratch", extra_checks=FRAMEWORK_CHECKS)
    model = next(model for model in document["models"] if model["name"] == "SR")
    knobs = [
        record
        for record in model["wiring"]
        if record.get("direction") == "write" and record.get("engine") == {"attribute": "energy"}
    ]
    assert knobs
    assert all("element" not in record and "slices" not in record for record in knobs)
    base_facility = _facility(synthetic)
    base_document = build_facility(
        base_facility, project_name="scratch", extra_checks=FRAMEWORK_CHECKS
    )
    base_model = next(model for model in base_document["models"] if model["name"] == "SR")
    baseline = compare(base_facility, base_document, base_model)

    blocks = compare(facility, document, model)

    assert [block.name for block in blocks] == [block.name for block in baseline] + ["BPMx/BEND"]
    assert blocks[-1].entries == ()
    assert blocks[-1].judged is False
    assert blocks[-1].left_out == LeftOut(unwired=n)
    for block, whole in zip(blocks[:-1], baseline, strict=True):
        assert block.entries == whole.entries, block.name


def test_a_deck_property_corrector_block_exits_0_and_counts_its_rows_unwired(
    synthetic: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo, n = _with_a_deck_property_block(synthetic, tmp_path / "synthetic")

    result = _validate(repo, monkeypatch)

    assert result.exit_code == 0, result.output
    assert (result.stdout, without_limits_findings(result.stderr)) == (
        "",
        SYNTHETIC_LINE
        + "\n"
        + f"response check SR: left out {n} rows "
        + f"({n} unwired, 0 no width, 0 unsolved, 0 table calibration)\n",
    )
    assert "The response check cannot run." not in result.stderr


# -- an engine the bound route lacks ------------------------------------------------


def _bound_route() -> Any:
    from osprey_connectors.simulation.engine_runtime import EngineRoute, parse_inventory

    inventory = parse_inventory(
        {"protocol": 1, "osprey": "1", "connectors": "1", "engines": {}, "registrants": {}}
    )
    return EngineRoute(
        key="engine-image+digest",
        image="engine-image",
        inventory=inventory,
        declared={},
        declared_packages=(),
        mounts=(),
        launcher=lambda route: ["true"],
    )


def test_with_no_route_an_unregistered_engine_is_todays_key_error() -> None:
    """Nothing declared: the check's absent engine stays the bare lookup failure."""
    with pytest.raises(KeyError, match="no-such-engine"):
        response_check._engine({"name": "M", "engine": "no-such-engine"})


def test_while_a_route_is_bound_an_unregistered_engine_is_engine_missing() -> None:
    from osprey_connectors.simulation.engine_runtime import engine_route
    from osprey_facility.errors import FacilityBuildError

    with engine_route(_bound_route()), pytest.raises(FacilityBuildError) as stopped:
        response_check._engine({"name": "M", "engine": "no-such-engine"})

    assert stopped.value.kind == "engine-missing"
    assert stopped.value.record_id == "M"
    assert stopped.value.record_kind == "model"
    assert "no-such-engine" in stopped.value.detail
    assert "engine-image" in stopped.value.detail


def test_a_bound_route_still_finds_a_registered_engine() -> None:
    from osprey_connectors.simulation.engine_runtime import engine_route, lookup_engine

    with engine_route(_bound_route()):
        assert response_check._engine({"name": "M", "engine": "pyat"}) is lookup_engine("pyat")


def _scenario_document(engine: str) -> dict[str, Any]:
    return {
        "channels": [
            {"id": "M:CMD", "role": "setpoint", "value_type": "float"},
            {"id": "M:RB", "role": "readback", "value_type": "float"},
        ],
        "models": [
            {
                "name": "M",
                "engine": engine,
                "wiring": [
                    {"id": "w1", "inputs": [{"address": "M:CMD"}], "element": "E"},
                    {"id": "w2", "reads": [{"address": "M:RB"}], "element": "E"},
                ],
            }
        ],
        "scenarios": [
            {"name": "drift", "errors": {"channels": {"M:CMD": {"offset": 1.0}}}},
            {"name": "creep", "errors": {"channels": {"M:RB": {"offset": 2.0}}}},
        ],
    }


def _kinds(document: dict[str, Any]) -> list[tuple[str, str]]:
    from osprey_facility.scenario_errors import check_scenario_errors

    return [(stop.kind, stop.record_id) for stop in check_scenario_errors(document)]


def test_with_nothing_declared_a_scenario_error_on_an_absent_engine_stops_nothing() -> None:
    """No route bound: the scenario check skips the model and stops nothing."""
    assert _kinds(_scenario_document("no-such-engine")) == []


def test_while_a_route_is_bound_a_scenario_error_on_an_absent_engine_is_engine_missing() -> None:
    """The silent skip becomes one named stop on the model, however many errors name it."""
    from osprey_connectors.simulation.engine_runtime import engine_route

    document = _scenario_document("no-such-engine")
    with engine_route(_bound_route()):
        routed = _kinds(document)

    assert routed == [("engine-missing", "M")]


def test_a_texture_models_scenario_error_is_unchanged_by_a_bound_route() -> None:
    from osprey_connectors.simulation.engine_runtime import engine_route
    from osprey_facility import TEXTURE

    document = _scenario_document(TEXTURE)
    today = _kinds(document)
    with engine_route(_bound_route()):
        routed = _kinds(document)

    assert routed == today
    assert ("engine-missing", "M") not in routed


def test_a_model_naming_no_engine_is_unchanged_by_a_bound_route() -> None:
    from osprey_connectors.simulation.engine_runtime import engine_route

    document = _scenario_document("unused")
    del document["models"][0]["engine"]
    today = _kinds(document)
    with engine_route(_bound_route()):
        routed = _kinds(document)

    assert routed == today


# --- the machine a block is held against --------------------------------------------


def _with_slice_factors(document: dict[str, Any]) -> dict[str, Any]:
    """A copy of ``document`` whose SR model states a magnet's own factor twice.

    One quadrupole gives 2 % more than its design, and both halves of one
    split corrector give 10 % more.
    """
    factored = copy.deepcopy(document)
    writes = [
        record for record in _model(factored, "SR")["wiring"] if record.get("direction") == "write"
    ]
    quadrupole = next(
        record
        for record in writes
        if record.get("engine") == {"attribute": "PolynomB", "index": 1} and "element" in record
    )
    quadrupole["slices"] = [{"element": quadrupole.pop("element"), "factor": 1.02}]
    corrector = next(
        record
        for record in writes
        if (record.get("engine") or {}).get("attribute") == "KickAngle" and record.get("slices")
    )
    for piece in corrector["slices"]:
        piece["factor"] = 1.1
    return factored


def _model_values(block: Block) -> list[tuple[str, str, float]]:
    return [
        (entry.monitor_address, entry.actuator_address, entry.model_value)
        for entry in block.entries
    ]


def test_a_model_derived_block_is_held_against_the_machine_as_designed(
    synthetic: Path, synthetic_blocks: tuple[Block, ...]
) -> None:
    """A block computed from the deck says nothing of what each magnet makes of it."""
    facility = _facility(synthetic)
    document = build_facility(facility, project_name="scratch", extra_checks=FRAMEWORK_CHECKS)
    factored = _with_slice_factors(document)

    blocks = compare(facility, factored, _model(factored, "SR"))

    assert {block.origin for block in blocks} == {"model"}
    assert [_model_values(block) for block in blocks] == [
        _model_values(block) for block in synthetic_blocks
    ]
    assert _line(*blocks) == SYNTHETIC_LINE


def test_a_measured_block_is_held_against_the_machine_as_wired(
    synthetic: Path, synthetic_blocks: tuple[Block, ...], tmp_path: Path
) -> None:
    """Of one export, the measured block takes the factors and the computed ones do not."""
    repo = tmp_path / "synthetic"
    shutil.copytree(synthetic, repo)
    facility = _facility(repo)
    path = facility / LAYER_DIR / "SR.response.json"
    response = json.loads(path.read_text(encoding="utf-8"))
    response["blocks"][0]["origin"] = "measured"
    path.write_text(json.dumps(response), encoding="utf-8")
    document = build_facility(facility, project_name="scratch", extra_checks=FRAMEWORK_CHECKS)
    factored = _with_slice_factors(document)

    plain = compare(facility, document, _model(document, "SR"))
    blocks = compare(facility, factored, _model(factored, "SR"))

    assert [block.origin for block in blocks] == ["measured", "model", "model", "model"]
    assert [_model_values(block) for block in plain] == [
        _model_values(block) for block in synthetic_blocks
    ]
    measured, designed = _model_values(blocks[0]), _model_values(plain[0])
    assert len(measured) == len(designed) > 0
    assert all(
        not math.isclose(wired[2], design[2], rel_tol=1e-4)
        for wired, design in zip(measured, designed, strict=True)
        if abs(design[2]) > blocks[0].entries[0].floor
    )
    assert [_model_values(block) for block in blocks[1:]] == [
        _model_values(block) for block in plain[1:]
    ]


# --- a corrector on a rolled element ------------------------------------------------


def _with_rolled_correctors(
    source: Path, root: Path, *elements: str, roll: float = math.pi / 2, matching: bool = True
) -> Path:
    """A copy of ``source`` whose deck rolls correctors, a quarter turn unless told.

    ``HC_<n>`` elements hold the coils of both corrector families, so a quarter
    turn takes ``HC`` to the vertical plane and ``VC`` to the horizontal one.

    Args:
        source: The repo to copy.
        root: Where the copy goes.
        elements: The start of each rolled element's name.
        roll: The roll, in rad.
        matching: Whether the kept export states what the rolled model
            computes; else it stays the level machine's.
    """
    import at

    shutil.copytree(source, root)
    facility = _facility(root)
    deck = facility / LAYER_DIR / "decks" / "SR.json"
    lattice = at.load_lattice(str(deck))
    for element in lattice:
        if element.FamName.startswith(elements):
            at.tilt_elem(element, roll)
    at.save_lattice(lattice, str(deck))
    measurement = facility / "simulation" / "measurement" / "SR.yaml"
    stated = yaml.safe_load(measurement.read_text(encoding="utf-8"))
    stated["groups"] |= {"hcor": ["HC", "VC"], "vcor": ["HC", "VC"]}
    measurement.write_text(yaml.safe_dump(stated), encoding="utf-8")

    if not matching:
        return root
    path = facility / LAYER_DIR / "SR.response.json"
    response = json.loads(path.read_text(encoding="utf-8"))
    named = {
        (block["monitor"]["family"], block["actuator"]["family"]): block
        for block in response["blocks"]
    }
    for block in _compared(root):
        data = named[(block.monitor_family, block.actuator_family)]["data"]
        for entry in block.entries:
            data[entry.monitor_device - 1][entry.actuator_device - 1] = entry.model_value
    path.write_text(json.dumps(response), encoding="utf-8")
    return root


def _compared(repo: Path) -> tuple[Block, ...]:
    facility = _facility(repo)
    document = build_facility(facility, project_name="scratch", extra_checks=FRAMEWORK_CHECKS)
    return compare(facility, document, _model(document, "SR"))


def _judged_columns(blocks: tuple[Block, ...], *, judged: bool = True) -> dict[str, set[int]]:
    """The columns of each judged, or each unjudged, block, by the block's name."""
    return {
        block.name: {entry.actuator_device for entry in block.entries}
        for block in blocks
        if block.judged is judged
    }


def test_a_rolled_corrector_family_is_judged_in_the_plane_it_steers(
    synthetic: Path, tmp_path: Path
) -> None:
    repo = _with_rolled_correctors(synthetic, tmp_path / "rolled", "HC_")

    blocks = _compared(repo)

    every = {1, 2, 3, 4}
    assert _judged_columns(blocks) == {"BPMx/VC": every, "BPMy/HC": every}
    assert _judged_columns(blocks, judged=False) == {"BPMx/HC": every, "BPMy/VC": every}
    assert ModelCheck("SR", judge(blocks)).passed


def test_one_rolled_corrector_of_a_family_is_judged_apart_from_the_others(
    synthetic: Path, synthetic_blocks: tuple[Block, ...], tmp_path: Path
) -> None:
    """The family's blocks each hold one judged part and one that is not."""
    repo = _with_rolled_correctors(synthetic, tmp_path / "rolled", "HC_4_")

    blocks = _compared(repo)

    assert _judged_columns(blocks) == {
        "BPMx/HC": {1, 2, 3},
        "BPMx/VC": {4},
        "BPMy/HC": {4},
        "BPMy/VC": {1, 2, 3},
    }
    assert _judged_columns(blocks, judged=False) == {
        "BPMx/HC": {4},
        "BPMx/VC": {1, 2, 3},
        "BPMy/HC": {1, 2, 3},
        "BPMy/VC": {4},
    }
    assert sum(len(block.entries) for block in blocks) == sum(
        len(block.entries) for block in synthetic_blocks
    )
    assert ModelCheck("SR", judge(blocks)).passed


@pytest.mark.parametrize("factor", [2.0, -10.0])
def test_a_wrong_response_of_the_one_rolled_corrector_fails(
    synthetic: Path, tmp_path: Path, factor: float
) -> None:
    repo = _with_rolled_correctors(synthetic, tmp_path / "rolled", "HC_4_")
    path = _facility(repo) / LAYER_DIR / "SR.response.json"
    response = json.loads(path.read_text(encoding="utf-8"))
    (block,) = [
        block
        for block in response["blocks"]
        if (block["monitor"]["family"], block["actuator"]["family"]) == ("BPMy", "HC")
    ]
    block["data"] = [
        [*row[:3], factor * row[3]] if isinstance(row[3], float) else row for row in block["data"]
    ]
    path.write_text(json.dumps(response), encoding="utf-8")

    verdict = judge(_compared(repo))

    assert (verdict.block, verdict.passed) == ("BPMy/HC", False)


def test_the_rows_left_out_of_a_block_in_two_parts_are_counted_once(
    synthetic: Path, tmp_path: Path
) -> None:
    repo = _with_rolled_correctors(synthetic, tmp_path / "rolled", "HC_4_")
    path = _facility(repo) / LAYER_DIR / "SR.response.json"
    response = json.loads(path.read_text(encoding="utf-8"))
    for block in response["blocks"]:
        if block["actuator"]["family"] == "HC":
            block["actuator_delta"] = [None, 1.0e-2, 1.0e-2, 1.0e-2]
    path.write_text(json.dumps(response), encoding="utf-8")

    blocks = _compared(repo)

    assert _judged_columns(blocks)["BPMx/HC"] == {2, 3}
    assert _judged_columns(blocks, judged=False)["BPMx/HC"] == {4}
    assert sum((block.left_out for block in blocks), LeftOut()) == LeftOut(no_width=2)


def test_a_judged_part_whose_every_column_is_left_out_fails(
    synthetic: Path, tmp_path: Path
) -> None:
    """The other part's entries, which nothing judges, do not stand in for it."""
    repo = _with_rolled_correctors(synthetic, tmp_path / "rolled", "HC_4_")
    path = _facility(repo) / LAYER_DIR / "SR.response.json"
    response = json.loads(path.read_text(encoding="utf-8"))
    for block in response["blocks"]:
        if block["actuator"]["family"] == "HC":
            block["actuator_delta"] = [1.0e-2, 1.0e-2, 1.0e-2, None]
    path.write_text(json.dumps(response), encoding="utf-8")

    verdict = judge(_compared(repo))

    assert (verdict.block, verdict.figure, verdict.passed) == ("BPMy/HC", "above floor 0", False)


def _keep_blocks(repo: Path, *names: str) -> None:
    """Cut the kept export down to the blocks of these names."""
    path = _facility(repo) / LAYER_DIR / "SR.response.json"
    response = json.loads(path.read_text(encoding="utf-8"))
    response["blocks"] = [
        block
        for block in response["blocks"]
        if f"{block['monitor']['family']}/{block['actuator']['family']}" in names
    ]
    assert len(response["blocks"]) == len(names)
    path.write_text(json.dumps(response), encoding="utf-8")


def test_a_corrector_between_the_planes_is_judged_in_both(synthetic: Path, tmp_path: Path) -> None:
    repo = _with_rolled_correctors(synthetic, tmp_path / "rolled", "HC_4_", roll=math.pi / 4)

    blocks = _compared(repo)

    assert _judged_columns(blocks) == {
        "BPMx/HC": {1, 2, 3, 4},
        "BPMx/VC": {4},
        "BPMy/HC": {4},
        "BPMy/VC": {1, 2, 3, 4},
    }
    assert ModelCheck("SR", judge(blocks)).passed


@pytest.mark.parametrize("roll", [30, 45, 60, 90])
def test_a_deck_that_rolls_a_level_corrector_fails(
    synthetic: Path, tmp_path: Path, roll: int
) -> None:
    repo = _with_rolled_correctors(
        synthetic, tmp_path / "rolled", "HC_4_", roll=math.radians(roll), matching=False
    )

    assert not judge(_compared(repo)).passed


def _reverse_the_fourth_corrector(repo: Path, monitor_family: str) -> None:
    """Turn the sign of HC's fourth column in the kept export's block of ``monitor_family``."""
    path = _facility(repo) / LAYER_DIR / "SR.response.json"
    response = json.loads(path.read_text(encoding="utf-8"))
    for block in response["blocks"]:
        if (block["monitor"]["family"], block["actuator"]["family"]) == (monitor_family, "HC"):
            block["data"] = [
                [*row[:3], -row[3]] if isinstance(row[3], float) else row for row in block["data"]
            ]
    path.write_text(json.dumps(response), encoding="utf-8")


def _corrector(repo: Path, row: int) -> str:
    """The setpoint of one corrector row of HC."""
    (address,) = {
        entry.actuator_address
        for block in _compared(repo)
        if block.actuator_family == "HC"
        for entry in block.entries
        if entry.actuator_device == row
    }
    return address


def test_a_deck_that_rolls_a_corrector_out_of_every_block_of_the_export_fails(
    synthetic: Path, tmp_path: Path
) -> None:
    """The export holds the two blocks of a level machine; the others still pass."""
    repo = _with_rolled_correctors(synthetic, tmp_path / "rolled", "HC_4_", matching=False)
    _keep_blocks(repo, "BPMx/HC", "BPMy/VC")

    assert ModelCheck("SR", judge(_compared(repo))).line == (
        f"response check SR: model BPMx/HC correctors not judged 1: {_corrector(repo, 4)} (fail at 0)"
    )


def test_a_deck_that_rolls_every_corrector_out_of_the_export_fails(
    synthetic: Path, tmp_path: Path
) -> None:
    repo = _with_rolled_correctors(synthetic, tmp_path / "rolled", "HC_", matching=False)
    _keep_blocks(repo, "BPMx/HC", "BPMy/VC")

    assert ModelCheck("SR", judge(_compared(repo), "model")).line == (
        "response check SR: model - judged blocks 0 (fail at 1)"
    )


def test_a_rolled_corrector_the_two_blocks_state_nothing_sizable_of_passes(
    synthetic: Path, tmp_path: Path
) -> None:
    """Both sides agree that it moves no beam in the exported planes."""
    repo = _with_rolled_correctors(synthetic, tmp_path / "rolled", "HC_4_")
    _keep_blocks(repo, "BPMx/HC", "BPMy/VC")

    assert ModelCheck("SR", judge(_compared(repo))).passed


def test_a_rolled_corrector_of_reversed_polarity_is_named_reversed(
    synthetic: Path, tmp_path: Path
) -> None:
    repo = _with_rolled_correctors(synthetic, tmp_path / "rolled", "HC_4_")
    _reverse_the_fourth_corrector(repo, "BPMy")

    assert ModelCheck("SR", judge(_compared(repo))).line == (
        "response check SR: model BPMy/HC columns not reversed 0 of 1 (fail at 1)"
    )
