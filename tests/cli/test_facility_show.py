"""``osprey facility show``: the facility the repo builds, or one of its records.

The verb builds in memory as ``osprey facility validate`` does and lists what
the build holds: the identity, the records per kind, the models and every view
of the main render. With an ID it prints that record with its provenance and
the fixes applied to it. Under ``--json`` stdout holds one document whose keys
are pinned by the goldens in ``tests/cli/data/json_keysets/``.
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
from osprey.cli import facility_cmd
from osprey.cli.main import cli
from osprey_connectors.workspace import BUILD_DIR_NAME
from tests._builds import init_project
from tests.cli.test_json_keyset_capture import _assert_matches_golden
from tests.facility._appendix_a import CLAIM_IDS

pytestmark = pytest.mark.slow

#: A demo device the authored records place in a sector by span.
DEVICE = "SR/BPM01"

#: A demo channel with a ``unit`` its authored layer states as ``mm``.
CHANNEL = "BR:DIAG:BPM:01:POSITION:X"

#: The channel-finder views, one per ``channel_finder_mode``.
CHANNEL_FINDER_VIEWS = ("in_context", "hierarchical", "middle_layer")


def _show(repo: Path, *args: str) -> Result:
    return CliRunner().invoke(cli, ["facility", "show", "--repo", str(repo), *args])


def _snapshot(root: Path) -> dict[str, bytes | None]:
    """Every path under *root* with its bytes; ``None`` for a directory."""
    return {
        path.relative_to(root).as_posix(): (
            None if path.is_dir() and not path.is_symlink() else path.read_bytes()
        )
        for path in sorted(root.rglob("*"))
    }


class Shown:
    """``show`` on one repo no test edits.

    :meth:`run` is the whole command and :meth:`ask` the command over the facility
    ``run("--json")`` built, so asking for many records builds one facility. Each
    distinct invocation of either runs once and its :class:`Result` is kept.
    """

    def __init__(self, repo: Path) -> None:
        self.repo = repo
        self.before = _snapshot(repo)
        self._ran: dict[tuple[str, ...], Result] = {}
        self._asked: dict[tuple[str, ...], Result] = {}
        self._built: facility_cmd._InMemoryBuild | None = None
        self._document = ""

    def run(self, *args: str) -> Result:
        """``show`` with *args*, the build included."""
        if args not in self._ran:
            real = facility_cmd._build_in_memory

            def build(*a: Any, **kw: Any) -> facility_cmd._InMemoryBuild:
                built = real(*a, **kw)
                if args == ("--json",):
                    self._document = json.dumps(built.document)
                    self._built = built
                return built

            with pytest.MonkeyPatch.context() as patch:
                patch.setattr(facility_cmd, "_build_in_memory", build)
                self._ran[args] = _show(self.repo, *args)
        return self._ran[args]

    def ask(self, *args: str) -> Result:
        """``show`` with *args* over the facility ``run("--json")`` built."""
        overview = self.run("--json")
        assert overview.exit_code == 0, overview.output
        if args not in self._asked:
            with pytest.MonkeyPatch.context() as patch:
                patch.setattr(facility_cmd, "_build_in_memory", lambda *_a, **_kw: self._built)
                self._asked[args] = _show(self.repo, *args)
        return self._asked[args]

    def check_unchanged(self) -> None:
        """No invocation changed the repo, or the facility the later ones were shown."""
        after = _snapshot(self.repo)
        changed = sorted(
            path
            for path in self.before.keys() | after.keys()
            if path not in after or self.before.get(path, "absent") != after[path]
        )
        assert not changed, (
            f"facility show changed the repo it read: {changed}, after these runs on it: "
            f"{[*self._ran, *self._asked]}"
        )
        if self._built is not None:
            assert json.dumps(self._built.document) == self._document


@pytest.fixture(scope="module")
def shown(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Shown]:
    """``show`` on a demo repo as ``osprey init`` leaves it."""
    shown = Shown(init_project(tmp_path_factory.mktemp("ca"), "demo", "demo"))
    yield shown
    shown.check_unchanged()


@pytest.fixture(scope="module")
def shown_edited(shown: Shown, tmp_path_factory: pytest.TempPathFactory) -> Iterator[Shown]:
    """``show`` on a copy of the demo repo holding every edit the cases below look for.

    The edits touch different records, so each shows as it would alone.
    """
    repo = tmp_path_factory.mktemp("ca-edited") / shown.repo.name
    shutil.copytree(shown.repo, repo, symlinks=True)
    _with_other_modes(repo)
    state_unlisted_model(repo)
    _with_fixed_unit(repo)
    _with_shared_name(repo)
    _with_device_named_as_a_place(repo)
    _with_jumper(repo)
    shown = Shown(repo)
    yield shown
    shown.check_unchanged()


def _set_mode(path: Path, mode: str) -> None:
    """Set ``channel_finder_mode`` in a profile or layer."""
    text = path.read_text(encoding="utf-8")
    lines = [line for line in text.splitlines() if not line.startswith("channel_finder_mode:")]
    path.write_text("\n".join([*lines, f"channel_finder_mode: {mode}", ""]), encoding="utf-8")


def _with_other_modes(repo: Path) -> None:
    """A channel-finder mode of its own for the main profile and for each access level."""
    _set_mode(repo / "profile.yml", "hierarchical")
    _set_mode(repo / "tiers" / "readonly.yml", "in_context")
    _set_mode(repo / "tiers" / "readwrite.yml", "middle_layer")


def state_unlisted_model(repo: Path) -> None:
    """State a model the provider does not list, which the render warns about."""
    profile = repo / "profile.yml"
    text, count = re.subn(
        r"^# model: claude-sonnet-5\b.*$",
        "model: claude-unlisted-9",
        profile.read_text(encoding="utf-8"),
        flags=re.M,
    )
    assert count == 1
    profile.write_text(text, encoding="utf-8")


def _append(path: Path, *records: dict[str, object]) -> None:
    with path.open("a", encoding="utf-8") as stream:
        stream.write(yaml.safe_dump(list(records), sort_keys=False))


def _with_fixed_unit(repo: Path) -> None:
    """Fix the unit of :data:`CHANNEL`, which two layers state."""
    facility = repo / repo_layout.entry("facility").path
    imported = facility / "imported" / "mml" / "channels.yaml"
    imported.parent.mkdir(parents=True)
    imported.write_text(yaml.safe_dump([{"id": CHANNEL, "unit": "mm"}]), encoding="utf-8")
    fix = {
        "op": "set",
        "kind": "channel",
        "id": CHANNEL,
        "fields": {"unit": "um"},
        "was": {"unit": {"authored": "mm", "mml": "mm"}},
        "why": "The unit is micrometres.",
    }
    (facility / "provenance" / "fixes.yaml").write_text(
        yaml.safe_dump({"schema": "osprey.facility.fixes/1", "fixes": [fix]}, sort_keys=False),
        encoding="utf-8",
    )


#: A name the rack ``HALL/ROW3/RK08`` and the device ``SR/BPM13-EL`` both carry.
SHARED_NAME = "row 3 readout rack"


def _with_shared_name(repo: Path) -> None:
    """Give a place and a device of the demo's Appendix A records one shared name."""
    facility = repo / repo_layout.entry("facility").path
    for relpath, id_ in (
        ("records/places.yaml", "HALL/ROW3/RK08"),
        ("records/devices.yaml", "SR/BPM13-EL"),
    ):
        path = facility / relpath
        entries = yaml.safe_load(path.read_text(encoding="utf-8"))
        for entry in entries:
            if entry["id"] == id_:
                entry["names"] = [SHARED_NAME]
        path.write_text(yaml.safe_dump(entries, sort_keys=False), encoding="utf-8")


def _with_device_named_as_a_place(repo: Path) -> None:
    """A device whose id is that of the place ``GTL``."""
    _append(
        repo / repo_layout.entry("facility").path / "records" / "devices.yaml",
        {"id": "GTL", "class": "BeamPositionMonitor", "place": "GTL"},
    )


def _with_jumper(repo: Path) -> None:
    """A jumper between two ports of ``SR/QF05-PS``: one claim naming it at both ends."""
    _append(
        repo / repo_layout.entry("facility").path / "records" / "relations.yaml",
        {
            "id": "qf05-ps-jumper",
            "type": "cabled_to",
            "subject": {"device": "SR/QF05-PS", "port": "OUT2"},
            "object": {"device": "SR/QF05-PS", "port": "OUT3"},
            "source": {
                "document": "PS-LIST",
                "version": "C",
                "state": "released",
                "locator": "row 42",
            },
        },
    )


# --- the facility ------------------------------------------------------------------


def test_the_document_matches_its_golden(shown: Shown) -> None:
    result = shown.run("--json")

    assert result.exit_code == 0, result.output
    _assert_matches_golden(json.loads(result.stdout), "facility_show")


def test_a_view_carries_a_reason_exactly_when_it_is_not_written(
    shown: Shown,
) -> None:
    views = json.loads(shown.run("--json").stdout)["views"]

    omitted = [view for view in views if not view["written"]]
    assert omitted, "the demo render omits no view"
    for view in views:
        assert ("reason" in view) is (not view["written"]), view
        assert set(view) == {"name", "path", "written"} | (
            {"reason"} if "reason" in view else set()
        )
    assert all(view["reason"] for view in omitted)


def test_the_demo_lists_its_records_models_and_views(shown: Shown) -> None:
    document = json.loads(shown.run("--json").stdout)

    assert document["identity"]["name"] == "Example Research Facility"
    assert document["counts"]["devices"] > 0
    assert document["counts"]["wiring"]["SR"] > 0
    assert {
        "name": "SR",
        "engine": "pyat",
        "simulated": True,
        "solve": "periodic",
        "periodic": True,
        "deck_format": "pyat",
    } in document["models"]
    paths = {view["name"]: view["path"] for view in document["views"]}
    assert paths["simulator"] == "data/simulator"
    assert paths["graph"] == "data/graph"
    assert paths["limits"] == "data"


def test_the_human_output_names_the_config_it_judged_the_views_against(shown: Shown) -> None:
    result = shown.ask()

    assert result.exit_code == 0, result.output
    assert "views of build/config.yml" in result.stdout
    assert "in_context     data/channel_finder, not written: channel_finder.pipeline_mode" in (
        result.stdout
    )
    assert "graph          data/graph, written" in result.stdout


def test_the_views_are_the_primary_configs_whatever_the_renders_select(
    shown_edited: Shown,
) -> None:
    result = shown_edited.run("--json")

    assert result.exit_code == 0, result.output
    written = {view["name"]: view["written"] for view in json.loads(result.stdout)["views"]}
    assert {name: written[name] for name in CHANNEL_FINDER_VIEWS} == {
        "in_context": False,
        "hierarchical": True,
        "middle_layer": False,
    }


def test_a_render_warning_prints_once_on_stderr(shown_edited: Shown) -> None:
    """A warning the render promotes reaches stderr once, as the build prints it."""
    result = shown_edited.run("--json")
    fragment = "'anthropic' does not list claude-unlisted-9"

    assert result.exit_code == 0, result.output
    assert " ".join(result.stderr.split()).count(fragment) == 1, result.stderr
    assert fragment not in result.stdout


def test_the_repo_is_byte_unchanged(shown: Shown) -> None:
    """No file and no directory changes, and no ``build/`` appears."""
    assert shown.run("--json").exit_code == 0
    assert shown.run(DEVICE).exit_code == 0

    assert _snapshot(shown.repo) == shown.before
    assert not (shown.repo / BUILD_DIR_NAME).exists()


def test_a_build_error_exits_1_with_an_empty_stdout(tmp_path: Path) -> None:
    repo = init_project(tmp_path, "hello-world", "demo")
    fixes = repo / repo_layout.entry("facility").path / "provenance" / "fixes.yaml"
    fixes.parent.mkdir(exist_ok=True)
    fixes.write_text(
        yaml.safe_dump(
            {
                "schema": "osprey.facility.fixes/1",
                "fixes": [{"op": "drop", "kind": "device", "id": "SR/Q9", "why": "gone"}],
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )

    result = _show(repo, "--json")

    assert result.exit_code == 1, result.output
    assert result.stdout == ""
    assert "SR/Q9" in result.stderr


# --- one record --------------------------------------------------------------------


def test_a_record_matches_its_golden(shown: Shown) -> None:
    result = shown.ask("--json", DEVICE)

    assert result.exit_code == 0, result.output
    document = json.loads(result.stdout)
    _assert_matches_golden(document, "facility_show_record")
    (entry,) = document["records"]
    assert entry["kind"] == "device"
    assert entry["record"]["id"] == DEVICE
    assert "provenance" not in entry["record"]
    assert entry["provenance"]["sources"][0]["file"] == "records/devices.yaml"
    assert entry["fixes_applied"] == entry["provenance"]["fixes"]


def test_a_fixed_record_lists_the_fix_applied(shown_edited: Shown) -> None:
    result = shown_edited.ask("--json", CHANNEL)

    assert result.exit_code == 0, result.output
    document = json.loads(result.stdout)
    (entry,) = document["records"]
    assert entry["kind"] == "channel"
    assert entry["fixes_applied"] == [{"op": "set", "why": "The unit is micrometres."}]
    assert entry["record"]["unit"] == "um"


def test_the_human_record_prints_its_provenance(shown: Shown) -> None:
    result = shown.run(DEVICE)

    assert result.exit_code == 0, result.output
    lines = result.stdout.splitlines()
    assert lines[0] == f"device {DEVICE}"
    assert "provenance" in lines
    assert "    file: records/devices.yaml" in lines
    assert lines[-2:] == ["fixes applied", "  none"]


@pytest.mark.parametrize("as_json", [False, True])
def test_an_unknown_id_exits_1(shown_edited: Shown, as_json: bool) -> None:
    result = shown_edited.ask(*(["--json"] if as_json else []), "NO/SUCH")

    assert result.exit_code == 1, result.output
    assert result.stdout == ""
    assert result.stderr.splitlines()[-1] == "facility show: no record NO/SUCH"


@pytest.mark.parametrize("as_json", [False, True])
def test_an_id_naming_a_place_and_a_device_shows_both(shown_edited: Shown, as_json: bool) -> None:
    result = shown_edited.ask(*(["--json"] if as_json else []), "GTL")

    assert result.exit_code == 0, result.output
    if as_json:
        records = json.loads(result.stdout)["records"]
        assert [entry["kind"] for entry in records] == ["place", "device"]
        for entry in records:
            assert entry["record"]["id"] == "GTL"
            assert "provenance" not in entry["record"]
            assert entry["fixes_applied"] == list(entry["provenance"].get("fixes") or [])
        files = [{source["file"] for source in entry["provenance"]["sources"]} for entry in records]
        assert "records/devices.yaml" not in files[0]
        assert "records/devices.yaml" in files[1]
    else:
        lines = result.stdout.splitlines()
        assert lines[0] == "place GTL"
        device_at = lines.index("device GTL")
        assert lines[device_at - 1] == ""
        assert lines.count("") == 1


# --- claims and name lookup --------------------------------------------------------


def test_the_overview_counts_the_claims(shown: Shown) -> None:
    """The demo ships the Appendix A claims, so its overview counts every one."""
    result = shown.run("--json")

    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout)["counts"]["relations"] == len(CLAIM_IDS)


def test_an_id_hit_is_marked_as_an_id_match(shown: Shown) -> None:
    (entry,) = json.loads(shown.ask("--json", DEVICE).stdout)["records"]

    assert entry["match"] == "id"
    assert entry["claims"] == []


@pytest.mark.parametrize("as_json", [False, True])
def test_a_claim_id_shows_the_claim(shown_edited: Shown, as_json: bool) -> None:
    result = shown_edited.ask(*(["--json"] if as_json else []), "bpm13-el-rack")

    assert result.exit_code == 0, result.output
    if as_json:
        (entry,) = json.loads(result.stdout)["records"]
        assert entry["kind"] == "relation"
        assert entry["match"] == "claim"
        assert entry["record"]["id"] == "bpm13-el-rack"
        assert entry["record"]["type"] == "located_in"
        assert entry["record"]["object"] == {"place": "HALL/ROW3/RK08", "unit": 22}
        assert entry["record"]["standing"] == "accepted"
        assert "provenance" not in entry["record"]
        assert "claims" not in entry
    else:
        lines = result.stdout.splitlines()
        assert lines[0] == "relation bpm13-el-rack (match: claim)"
        assert "  type: located_in" in lines
        assert lines[-2:] == ["fixes applied", "  none"]


@pytest.mark.parametrize("as_json", [False, True])
def test_a_scheme_name_finds_the_device(shown_edited: Shown, as_json: bool) -> None:
    result = shown_edited.ask(*(["--json"] if as_json else []), "PS-Q-0301")

    assert result.exit_code == 0, result.output
    if as_json:
        (entry,) = json.loads(result.stdout)["records"]
        assert entry["kind"] == "device"
        assert entry["match"] == "name"
        assert entry["record"]["id"] == "SR/QF05-PS"
        claims = {claim["id"]: claim for claim in entry["claims"]}
        assert claims["qf05-ps-rack-a"]["other"] == "HALL/ROW3/RK07"
        assert claims["qf05-ps-rack-a"]["role"] == "subject"
        assert claims["qf05-ps-rack-a"]["unit"] == 12
        assert claims["qf05-ps-rack-b"]["standing"] == "superseded"
        assert "unit" not in claims["qf05-ps-rack-b"]
    else:
        lines = result.stdout.splitlines()
        assert lines[0] == "device SR/QF05-PS (match: name)"
        assert "claims" in lines
        assert any(line.startswith("  qf05-ps-rack-a ") for line in lines)


@pytest.mark.parametrize("as_json", [False, True])
def test_a_shared_name_prints_both_records(shown_edited: Shown, as_json: bool) -> None:
    result = shown_edited.ask(*(["--json"] if as_json else []), SHARED_NAME)

    assert result.exit_code == 0, result.output
    if as_json:
        records = json.loads(result.stdout)["records"]
        assert [(entry["kind"], entry["record"]["id"], entry["match"]) for entry in records] == [
            ("place", "HALL/ROW3/RK08", "name"),
            ("device", "SR/BPM13-EL", "name"),
        ]
    else:
        lines = result.stdout.splitlines()
        assert lines[0] == "place HALL/ROW3/RK08 (match: name)"
        assert "device SR/BPM13-EL (match: name)" in lines


@pytest.mark.parametrize("as_json", [False, True])
def test_a_device_lists_its_located_in_claim_with_its_unit(
    shown_edited: Shown, as_json: bool
) -> None:
    result = shown_edited.ask(*(["--json"] if as_json else []), "SR/BPM13-EL")

    assert result.exit_code == 0, result.output
    if as_json:
        (entry,) = json.loads(result.stdout)["records"]
        _assert_matches_golden({"records": [entry]}, "facility_show_record")
        located = [claim for claim in entry["claims"] if claim["type"] == "located_in"]
        assert located == [
            {
                "id": "bpm13-el-rack",
                "type": "located_in",
                "other": "HALL/ROW3/RK08",
                "standing": "accepted",
                "role": "subject",
                "unit": 22,
            }
        ]
    else:
        lines = result.stdout.splitlines()
        assert lines[0] == "device SR/BPM13-EL"
        assert "  bpm13-el-rack  located_in HALL/ROW3/RK08, accepted, unit 22" in lines
        assert lines.index("claims") < lines.index("provenance")


def test_a_place_lists_the_claims_it_is_an_end_of(shown_edited: Shown) -> None:
    (entry,) = json.loads(shown_edited.ask("--json", "HALL/ROW3/RK07").stdout)["records"]

    assert entry["match"] == "id"
    assert {
        "id": "qf05-ps-rack-a",
        "type": "located_in",
        "other": "SR/QF05-PS",
        "standing": "accepted",
        "role": "object",
        "unit": 12,
    } in entry["claims"]


def test_a_place_prints_its_object_end_claim_in_the_claims_direction(shown_edited: Shown) -> None:
    """The rack is the object of ``qf05-ps-rack-a``; the row still reads subject first."""
    lines = shown_edited.ask("HALL/ROW3/RK07").stdout.splitlines()

    assert "  qf05-ps-rack-a  SR/QF05-PS located_in (this), accepted, unit 12" in lines


@pytest.mark.parametrize("as_json", [False, True])
def test_a_device_lists_object_end_claims_in_the_claims_direction(
    shown_edited: Shown, as_json: bool
) -> None:
    """``qf05-power`` reads as SR/QF05 powered by SR/QF05-PS, not the other way round."""
    result = shown_edited.ask(*(["--json"] if as_json else []), "SR/QF05-PS")

    assert result.exit_code == 0, result.output
    if as_json:
        (entry,) = json.loads(result.stdout)["records"]
        claims = {claim["id"]: claim for claim in entry["claims"]}
        assert claims["qf05-power"] == {
            "id": "qf05-power",
            "type": "powered_by",
            "other": "SR/QF05",
            "standing": "accepted",
            "role": "object",
        }
        assert claims["qf05-ps-mains"]["role"] == "subject"
        assert claims["qf05-ps-mains"]["other"] == "HALL/PANEL-3A"
    else:
        lines = result.stdout.splitlines()
        assert "  qf05-power  SR/QF05 powered_by (this), accepted" in lines
        assert "  qf05-ps-mains  powered_by HALL/PANEL-3A, accepted" in lines


@pytest.mark.parametrize("as_json", [False, True])
def test_a_claim_naming_the_record_at_both_ends_is_listed_once(
    shown_edited: Shown, as_json: bool
) -> None:
    """A jumper between two ports of one device names it at both ends [CF-9]."""
    result = shown_edited.ask(*(["--json"] if as_json else []), "SR/QF05-PS")

    assert result.exit_code == 0, result.output
    if as_json:
        (entry,) = json.loads(result.stdout)["records"]
        jumpers = [claim for claim in entry["claims"] if claim["id"] == "qf05-ps-jumper"]
        assert jumpers == [
            {
                "id": "qf05-ps-jumper",
                "type": "cabled_to",
                "other": "SR/QF05-PS",
                "standing": "accepted",
                "role": "both",
            }
        ]
    else:
        lines = result.stdout.splitlines()
        assert [line for line in lines if "qf05-ps-jumper" in line] == [
            "  qf05-ps-jumper  (this) cabled_to (this), accepted"
        ]


@pytest.mark.parametrize("as_json", [False, True])
def test_unknown_text_exits_1_with_claims_present(shown_edited: Shown, as_json: bool) -> None:
    result = shown_edited.ask(*(["--json"] if as_json else []), "no such thing")

    assert result.exit_code == 1, result.output
    assert result.stdout == ""
    assert result.stderr.splitlines()[-1] == "facility show: no record no such thing"
