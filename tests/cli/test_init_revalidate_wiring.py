"""``osprey init --revalidate`` rewrites a facility tree that states wiring one record per address.

A deployment written before facility file ``/6`` states each wired address as a
record of its own, and the build refuses it. The command is the one step that
brings such a deployment forward: it joins the records of one quantity, reports
each device it had to add, and leaves a tree the build takes. Where it cannot
decide a record it changes no file and names every such record at once.
"""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

import pytest
from click.testing import CliRunner

from osprey.cli.init_cmd import init
from osprey_connectors.simulation.engines import wired_channels
from osprey_facility import source_tree
from osprey_facility.build import build_facility
from osprey_facility.errors import FacilityBuildError, RetiredWiringRefused
from osprey_facility.records import FacilityRecords
from osprey_facility.wiring_rewrite import old_form_files
from tests._builds import FRAMEWORK_CHECKS, init_project
from tests.facility._synthetic_trees import READING, SETTING, deck_tree, model, write_tree

pytestmark = [pytest.mark.slow]

MODELS = source_tree.path("models")
CHANNELS = "records/channels.yaml"

#: The synthetic ring's wiring as it was stated before ``/6``, one record per address.
EARLIER: tuple[dict[str, Any], ...] = (
    {
        "address": "QF:SP",
        "slices": [{"element": "QFA"}, {"element": "QFB"}],
        "engine": dict(SETTING),
    },
    {"address": "QD:SP", "element": "QD", "engine": dict(SETTING)},
    {"address": "QD:RB", "element": "QD", "engine": dict(SETTING)},
    {"address": "BPM1:X", "element": "BPM1", "engine": dict(READING)},
    {"address": "LOOSE:SP", "element": "QD", "engine": dict(READING)},
)
LINE: tuple[dict[str, Any], ...] = ({"address": "LQ:SP", "element": "Q1", "engine": dict(SETTING)},)
WRITTEN = {"QF:SP", "QD:SP", "LOOSE:SP", "LQ:SP"}


def _earlier_tree() -> dict[str, Any]:
    tree = deck_tree()
    model(tree, "SR")["wiring"] = [dict(record) for record in EARLIER]
    model(tree, "LINE")["wiring"] = [dict(record) for record in LINE]
    tree[CHANNELS] += [
        {"id": "QD:RB", "on": {"device": "SR/QD"}},
        # On no device and no place: the rewrite has to add one for it.
        {"id": "LOOSE:SP", "role": "setpoint"},
    ]
    return tree


def _plant(tmp_path: Path, tree: dict[str, Any]) -> Path:
    """A hello-world deployment whose facility tree is ``tree``."""
    pytest.importorskip("at")
    repo = init_project(tmp_path, "hello-world", "plant")
    shutil.rmtree(repo / "facility")
    write_tree(repo / "facility", tree)
    return repo


def _revalidate(repo: Path) -> Any:
    return CliRunner().invoke(init, [str(repo), "--revalidate"], catch_exceptions=False)


def _files(root: Path) -> dict[str, bytes]:
    return {
        path.relative_to(root).as_posix(): path.read_bytes()
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }


def _served(document: dict[str, Any], name: str) -> dict[str, dict[str, Any]]:
    """Each address the simulator serves for a model, read from the simulator view's wiring."""
    from osprey.facility.views.simulator import simulator_wiring

    return {
        str(entry["address"]): entry
        for entry in wired_channels(simulator_wiring(FacilityRecords(document), name))
    }


def _slices(record: dict[str, Any]) -> list[tuple[Any, Any]] | None:
    if "slices" not in record:
        return None
    return [(part["element"], part.get("weight", 1)) for part in record["slices"]]


def test_revalidate_brings_a_tree_of_the_earlier_form_to_one_the_build_takes(
    tmp_path: Path,
) -> None:
    repo = _plant(tmp_path, _earlier_tree())
    facility = repo / "facility"
    with pytest.raises(RetiredWiringRefused) as refused:
        build_facility(facility, project_name="plant", extra_checks=FRAMEWORK_CHECKS)
    assert "osprey init --revalidate" in str(refused.value)

    result = _revalidate(repo)

    assert result.exit_code == 0, result.output
    assert old_form_files(facility) == []
    # The device added for the channel no layer placed is named, with what it holds.
    assert "SR/LOOSE:SP holds LOOSE:SP" in result.output
    document = build_facility(facility, project_name="plant", extra_checks=FRAMEWORK_CHECKS)
    assert "SR/LOOSE:SP" in {device["id"] for device in document["devices"]}
    for name, earlier in (("SR", EARLIER), ("LINE", LINE)):
        served = _served(document, name)
        assert sorted(served) == sorted(record["address"] for record in earlier)
        for record in earlier:
            entry = served[record["address"]]
            assert entry["direction"] == ("write" if record["address"] in WRITTEN else "read")
            for key in ("element", "engine", "calibration"):
                assert entry.get(key) == record.get(key), (record["address"], key)
            assert _slices(entry) == _slices(record), record["address"]
    (joined,) = [
        record
        for record in next(m for m in document["models"] if m["name"] == "SR")["wiring"]
        if [entry["address"] for entry in record.get("inputs", ())] == ["QD:SP"]
    ]
    assert [entry["address"] for entry in joined["reads"]] == ["QD:RB"]

    again = _revalidate(repo)

    assert again.exit_code == 0, again.output
    assert "SR/LOOSE:SP holds" not in again.output


def test_revalidate_states_the_setpoint_of_a_record_of_several_inputs(tmp_path: Path) -> None:
    """One record per quantity already, but written before a record stated its own setpoint."""
    tree = deck_tree()
    (record,) = [r for r in model(tree, "SR")["wiring"] if r.get("element") == "QD"]
    record["inputs"] = [{"address": "QD:SP"}, {"address": "QD:TRIM"}]
    tree[CHANNELS].append({"id": "QD:TRIM", "role": "setpoint", "on": {"device": "SR/QD"}})
    repo = _plant(tmp_path, tree)
    facility = repo / "facility"
    with pytest.raises(RetiredWiringRefused) as refused:
        build_facility(facility, project_name="plant", extra_checks=FRAMEWORK_CHECKS)
    assert "without `setpoint`" in str(refused.value)
    assert str(refused.value).splitlines()[-1] == f"osprey init --revalidate {repo}"

    result = _revalidate(repo)

    assert result.exit_code == 0, result.output
    assert "SR/SR/QD/QD.PolynomB[1] states setpoint QD:SP" in result.output
    assert "    setpoint: QD:SP\n" in (facility / MODELS).read_text(encoding="utf-8")
    assert old_form_files(facility) == []
    document = build_facility(facility, project_name="plant", extra_checks=FRAMEWORK_CHECKS)
    own = _served(document, "SR")["QD:SP"]
    assert "mixed" not in own
    assert [entry["address"] for entry in own["inputs"]] == ["QD:SP", "QD:TRIM"]

    again = _revalidate(repo)

    assert again.exit_code == 0, again.output
    assert "states setpoint" not in again.output


def _trimmed_tree() -> dict[str, Any]:
    """The synthetic ring with a trim added to QD's strength and no ``setpoint`` stated."""
    tree = deck_tree()
    (record,) = [r for r in model(tree, "SR")["wiring"] if r.get("element") == "QD"]
    record["inputs"] = [{"address": "QD:SP"}, {"address": "QD:TRIM"}]
    tree[CHANNELS].append({"id": "QD:TRIM", "role": "setpoint", "on": {"device": "SR/QD"}})
    return tree


def test_one_run_states_the_setpoint_of_a_tree_that_also_writes_a_retired_key(
    tmp_path: Path,
) -> None:
    """The tree is read only once its retired behaviour key is renamed; the plan reads it so."""
    tree = _trimmed_tree()
    tree[CHANNELS].append(
        {
            "id": "FREE:SP",
            "role": "setpoint",
            "on": {"device": "SR/QD"},
            "simulation": {"nominal": 0.5},
        }
    )
    repo = _plant(tmp_path, tree)
    facility = repo / "facility"

    result = _revalidate(repo)

    assert result.exit_code == 0, result.output
    assert "SR/SR/QD/QD.PolynomB[1] states setpoint QD:SP" in result.output
    assert "nominal" not in (facility / CHANNELS).read_text(encoding="utf-8")
    assert "    setpoint: QD:SP\n" in (facility / MODELS).read_text(encoding="utf-8")
    build_facility(facility, project_name="plant", extra_checks=FRAMEWORK_CHECKS)


@pytest.mark.parametrize("stated", [3, True], ids=["number", "flag"])
def test_inputs_that_are_no_list_are_left_to_the_build(tmp_path: Path, stated: Any) -> None:
    tree = deck_tree()
    (record,) = [r for r in model(tree, "SR")["wiring"] if r.get("element") == "QD"]
    record["inputs"] = stated
    repo = _plant(tmp_path, tree)
    before = _files(repo / "facility")

    result = _revalidate(repo)

    assert result.exit_code == 0, result.output
    assert _files(repo / "facility") == before
    with pytest.raises(FacilityBuildError) as stopped:
        build_facility(repo / "facility", project_name="plant", extra_checks=FRAMEWORK_CHECKS)
    assert "source-invalid" in str(stopped.value)


def test_revalidate_names_two_records_that_now_have_one_setpoint(tmp_path: Path) -> None:
    """The first input of a record of several inputs is the one input of a later record."""
    tree = deck_tree()
    skew = {"attribute": "PolynomA", "index": 1}
    model(tree, "SR")["wiring"] += [
        {"element": "QFA", "engine": skew, "inputs": [{"address": "S:SP"}, {"address": "S:TRIM"}]},
        {"element": "QFB", "engine": skew, "inputs": [{"address": "S:SP"}]},
    ]
    tree[CHANNELS] += [
        {"id": address, "role": "setpoint", "on": {"device": "SR/QF"}}
        for address in ("S:SP", "S:TRIM")
    ]
    repo = _plant(tmp_path, tree)

    result = _revalidate(repo)

    assert result.exit_code == 0, result.output
    assert "The build will stop with `wiring-conflict` at each of these" in result.output
    assert (
        "wiring SR/SR/QF/QFA.PolynomA[1] — `setpoint` names S:SP, which is the setpoint of "
        "record SR/SR/QF/QFB.PolynomA[1]"
    ) in result.output


def test_revalidate_changes_nothing_where_one_record_cannot_be_decided(tmp_path: Path) -> None:
    tree = _earlier_tree()
    # Two setpoints of one quantity: which one the others add to is the author's call.
    model(tree, "SR")["wiring"].append(
        {"address": "QD2:SP", "element": "QD", "engine": dict(SETTING)}
    )
    tree[CHANNELS].append({"id": "QD2:SP", "role": "setpoint", "on": {"device": "SR/QD"}})
    # One list in both forms.
    model(tree, "LINE")["wiring"].append(
        {"inputs": [{"address": "LQ2:SP"}], "element": "Q1", "engine": {"attribute": "Length"}}
    )
    tree[CHANNELS].append({"id": "LQ2:SP", "role": "setpoint", "on": {"device": "LINE/Q1"}})
    repo = _plant(tmp_path, tree)
    before = _files(repo)

    result = _revalidate(repo)

    assert result.exit_code != 0, result.output
    assert _files(repo) == before
    assert "nothing was changed" in result.output
    # Both problems are named in the one refusal.
    assert "QD:SP, QD2:SP" in result.output, result.output
    assert "model LINE states wiring records in both forms" in result.output, result.output
    assert old_form_files(repo / "facility") == [MODELS]


@pytest.mark.parametrize("retired", ["models.yaml", "classes.yaml"])
def test_a_wiring_problem_stops_every_other_move_of_the_run(tmp_path: Path, retired: str) -> None:
    tree = _earlier_tree()
    model(tree, "SR")["wiring"].append(
        {"address": "QD2:SP", "element": "QD", "engine": dict(SETTING)}
    )
    tree[CHANNELS].append({"id": "QD2:SP", "role": "setpoint", "on": {"device": "SR/QD"}})
    repo = _plant(tmp_path, tree)
    # A file at a path the run moves: the models file itself, or one beside it.
    successor = {"models.yaml": MODELS, "classes.yaml": "vocabulary/classes.yaml"}[retired]
    held = repo / "facility" / successor
    if not held.is_file():
        held.parent.mkdir(parents=True, exist_ok=True)
        held.write_text("[]\n", encoding="utf-8")
    held.rename(repo / "facility" / retired)
    before = _files(repo)

    result = _revalidate(repo)

    assert result.exit_code != 0, result.output
    assert "nothing was changed" in result.output
    assert "QD:SP, QD2:SP" in result.output, result.output
    assert _files(repo) == before


def test_revalidate_moves_a_models_file_and_rewrites_its_wiring_in_one_run(
    tmp_path: Path,
) -> None:
    repo = _plant(tmp_path, _earlier_tree())
    (repo / "facility" / MODELS).rename(repo / "facility" / "models.yaml")

    result = _revalidate(repo)

    assert result.exit_code == 0, result.output
    assert not (repo / "facility" / "models.yaml").exists()
    assert old_form_files(repo / "facility") == []
    document = build_facility(
        repo / "facility", project_name="plant", extra_checks=FRAMEWORK_CHECKS
    )
    assert sorted(_served(document, "SR")) == sorted(record["address"] for record in EARLIER)


FIXES = "provenance/fixes.yaml"
LAYER = source_tree.layer_entry("mml", "models")
#: Two fixes the rewrite joins. The anchor of the first is gone with it, so the
#: channel fix that names it makes the rewrite write every fix out anew.
ANCHORED_FIXES = """\
schema: osprey.facility.fixes/1
fixes:
  - op: add
    kind: wiring
    id: SR/TRIM:SP  # the winding's own channel
    record: {}
    why: &seen Seen on the panel.
  - op: set
    kind: wiring
    id: SR/QD:SP
    fields: {sum: [{address: TRIM:SP}]}
    why: The trim adds.
  - op: add
    kind: channel
    id: SPARE:X
    record: {'on': {device: SR/QD}}
    why: *seen
"""


def test_revalidate_names_a_file_it_wrote_out_anew_and_each_comment_it_did_not_keep(
    tmp_path: Path,
) -> None:
    tree = _earlier_tree()
    sr, *rest = tree[MODELS]
    tree[LAYER], tree[MODELS] = [sr], rest
    tree[CHANNELS].append({"id": "TRIM:SP", "role": "setpoint", "on": {"device": "SR/QD"}})
    repo = _plant(tmp_path, tree)
    (repo / "facility" / FIXES).parent.mkdir(parents=True, exist_ok=True)
    (repo / "facility" / FIXES).write_text(ANCHORED_FIXES, encoding="utf-8")

    result = _revalidate(repo)

    assert result.exit_code == 0, result.output
    assert "were written out anew" in result.output
    # The run read the files back and did not build them: it names the step that does.
    assert "osprey facility validate" in result.output
    assert "The wiring rewrite did not keep these comments" in result.output
    assert f"{FIXES} line 5: # the winding's own channel" in result.output
    build_facility(repo / "facility", project_name="plant", extra_checks=FRAMEWORK_CHECKS)
