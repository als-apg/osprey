"""``osprey facility import mml``: exports written as the mml layer's sources.

Each repo case copies one initialised hello-world repo, whose
``facility/`` holds that preset's small bundled facility, and imports the
synthetic fixture tree's export under that tree's mapping. The cases on what an
import removes read one import into a demo repo, whose bundled facility has
files of every kind. The list verb's half of the
import's one step is proved in ``tests/facility/test_layer_list.py``.
"""

from __future__ import annotations

import shutil
from dataclasses import dataclass
from pathlib import Path

import pytest
from click.testing import CliRunner, Result

from osprey import repo_layout
from osprey.cli.facility_cmd import KNOWLEDGE_PLACEHOLDER_LINE, _writes, import_group
from osprey.cli.main import cli
from osprey.facility.bundled import classify
from osprey_facility.layers import HEADER
from osprey_facility.layers.mml.importer import LAYER_DIR
from osprey_facility.layers.mml.mapping import MAPPING_FILE
from tests._builds import init_project

REPO_ROOT = Path(__file__).resolve().parents[2]
TREE = REPO_ROOT / "tests" / "fixtures" / "mml" / "synthetic"
EXPORT = TREE / "quokka.sr.ao.json"
EXPORTER = (
    REPO_ROOT
    / "packages"
    / "osprey-facility"
    / "src"
    / "osprey_facility"
    / "layers"
    / "mml"
    / "mml_export.m"
)

TEMPLATE_ROOT = REPO_ROOT / "src" / "osprey" / "templates"
INDEX = "knowledge/index.md"
REMEDY = (
    "move corrections into provenance/fixes.yaml and remove the record sources, "
    "or start a new repo: osprey init <name> --preset demo"
)


@pytest.fixture(scope="module")
def initialised(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A hello-world repo, initialised once for this module and never edited."""
    return init_project(tmp_path_factory.mktemp("hello"), "hello-world", "demo")


@pytest.fixture
def repo(initialised: Path, tmp_path: Path) -> Path:
    """A copy of the initialised repo this test may edit."""
    copy = tmp_path / initialised.name
    shutil.copytree(initialised, copy, symlinks=True)
    return copy


def _import(repo: Path) -> Result:
    return CliRunner().invoke(cli, ["facility", "import", "mml", str(EXPORT), "--repo", str(repo)])


def _facility(repo: Path) -> Path:
    return repo / repo_layout.entry("facility").path


def _snapshot(root: Path) -> dict[str, bytes]:
    return {
        path.relative_to(root).as_posix(): path.read_bytes()
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }


def _authored(facility: Path) -> dict[str, bytes]:
    """Every file outside the layer directory, by its path under ``facility``."""
    return {
        name: data
        for name, data in _snapshot(facility).items()
        if not name.startswith(f"{LAYER_DIR}/")
    }


def _written(result: Result) -> list[str]:
    return [line[6:] for line in result.stdout.splitlines() if line.startswith("wrote ")]


@pytest.fixture
def cleared(repo: Path) -> Path:
    """A fresh repo with the tree's mapping in place, which the import's step keeps."""
    _place_mapping(repo)
    return repo


def _place_mapping(repo: Path) -> None:
    target = _facility(repo) / MAPPING_FILE
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(TREE / MAPPING_FILE, target)


@dataclass(frozen=True)
class DemoImport:
    """One import into a demo repo, which no test edits.

    Attributes:
        repo: The repo after the import.
        bundled: How many bundled files its facility held before.
        before: Every file of the repo before.
        result: What the import printed, and its exit code.
    """

    repo: Path
    bundled: int
    before: dict[str, bytes]
    result: Result


@pytest.fixture(scope="module")
def demo_import(tmp_path_factory: pytest.TempPathFactory) -> DemoImport:
    pytest.importorskip("at")
    repo = init_project(tmp_path_factory.mktemp("ca"), "demo", "demo")
    _place_mapping(repo)
    bundled = len(classify(_facility(repo), TEMPLATE_ROOT).bundled)
    before = _snapshot(repo)
    return DemoImport(repo, bundled, before, _import(repo))


def _refusal(*paths: str, kinds: str) -> list[str]:
    return [
        f"import mml: facility/ holds hand-written {kinds} records, which this import writes:",
        *paths,
        REMEDY,
    ]


def _replaced(count: int, name: str = "hello_world") -> str:
    return f"import mml: replaced the bundled {name} facility ({count} files)"


def _hand_write(path: Path) -> None:
    """A record source with no header line: one a person wrote."""
    assert not path.exists()
    path.write_text("[]\n", encoding="utf-8")


def _drop_header(path: Path) -> None:
    lines = path.read_text(encoding="utf-8").split("\n")
    assert lines[0].startswith("# Bundled with OSPREY")
    path.write_text("\n".join(lines[1:]), encoding="utf-8")


def test_print_exporter_needs_no_repo_and_no_export(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)

    result = CliRunner().invoke(cli, ["facility", "import", "mml", "--print-exporter"])

    assert result.exit_code == 0, result.output
    assert result.stdout == EXPORTER.read_text(encoding="utf-8")
    assert list(tmp_path.iterdir()) == []


def test_every_subcommand_of_the_import_group_states_what_it_writes() -> None:
    assert set(_writes()) == set(import_group.commands)


def test_a_wholly_bundled_facility_is_replaced_in_one_line(demo_import: DemoImport) -> None:
    facility = _facility(demo_import.repo)
    result = demo_import.result

    assert result.exit_code == 0, result.output
    assert result.stderr.splitlines()[0] == _replaced(demo_import.bundled, "example")
    assert result.stderr.count("replaced the bundled") == 1
    kinds = classify(facility, TEMPLATE_ROOT)
    assert (kinds.bundled, kinds.authored) == ((), ())
    assert (facility / MAPPING_FILE).is_file()
    assert (facility / INDEX).is_file()
    before, after = (
        {name: data for name, data in files.items() if not name.startswith("facility/")}
        for files in (demo_import.before, _snapshot(demo_import.repo))
    )
    assert after == before


def test_a_hand_written_record_of_a_kind_the_import_writes_refuses(repo: Path) -> None:
    _drop_header(_facility(repo) / "records" / "channels.yaml")
    before = _snapshot(repo)

    result = _import(repo)

    assert result.exit_code == 1
    assert result.stderr.splitlines() == _refusal("facility/records/channels.yaml", kinds="channel")
    assert result.stdout == ""
    assert _snapshot(repo) == before


def test_each_kind_it_writes_is_named_in_the_order_of_the_table(repo: Path) -> None:
    facility = _facility(repo)
    _drop_header(facility / "limits.yaml")
    _hand_write(facility / "records" / "devices.yaml")
    _drop_header(facility / "records" / "channels.yaml")

    result = _import(repo)

    assert result.exit_code == 1
    assert result.stderr.splitlines()[0] == (
        "import mml: facility/ holds hand-written channel, device and limit records, "
        "which this import writes:"
    )


def test_a_hand_written_record_of_another_kind_survives_the_import(cleared: Path) -> None:
    pytest.importorskip("at")
    facility = _facility(cleared)
    count = len(classify(facility, TEMPLATE_ROOT).bundled)
    places = facility / "records" / "places.yaml"
    _hand_write(places)
    kept = places.read_bytes()

    result = _import(cleared)

    assert result.exit_code == 0, result.output
    assert result.stderr.splitlines()[0] == _replaced(count)
    assert places.read_bytes() == kept
    assert (facility / LAYER_DIR / "channels.yaml").is_file()


def test_a_record_written_by_hand_beside_the_layer_survives_a_reimport(cleared: Path) -> None:
    pytest.importorskip("at")
    facility = _facility(cleared)
    assert _import(cleared).exit_code == 0
    models = facility / "simulation" / "models.yaml"
    models.write_text("- name: CHAIN\n  engine: texture\n", encoding="utf-8")
    channels = facility / "records" / "channels.yaml"
    channels.parent.mkdir(exist_ok=True)
    channels.write_text("- id: CHAIN:REQUEST\n", encoding="utf-8")
    kept = (models.read_bytes(), channels.read_bytes())

    result = _import(cleared)

    assert result.exit_code == 0, result.output
    assert result.stderr == ""
    assert (models.read_bytes(), channels.read_bytes()) == kept


def test_fixes_classes_and_knowledge_never_stop_the_import(cleared: Path) -> None:
    pytest.importorskip("at")
    facility = _facility(cleared)
    (facility / "provenance").mkdir()
    (facility / "provenance" / "fixes.yaml").write_text(
        "schema: osprey.facility.fixes/1\nfixes: []\n", encoding="utf-8"
    )
    (facility / "knowledge").mkdir()
    (facility / "knowledge" / "note.md").write_text("A note.\n", encoding="utf-8")

    result = _import(cleared)

    assert result.exit_code == 0, result.output
    assert (facility / "knowledge" / "note.md").is_file()


def test_the_import_runs_on_a_fresh_repo(demo_import: DemoImport) -> None:
    result = demo_import.result

    assert result.exit_code == 0, result.output
    written = _written(result)
    assert written[0] == f"facility/{INDEX}"
    assert f"facility/{LAYER_DIR}/channels.yaml" in written
    assert "facility/limits.yaml" in written
    assert all((demo_import.repo / path).is_file() for path in written)
    assert result.stdout.count("golden skipped:") == 1


def test_a_second_import_leaves_the_seeded_files_byte_unchanged(cleared: Path) -> None:
    pytest.importorskip("at")
    first = _import(cleared)
    assert first.exit_code == 0, first.output
    assert first.stdout.count("golden skipped:") == 1
    facility = _facility(cleared)
    assert (facility / "simulation" / "behaviours.yaml").is_file()
    seeded = [path for path in _written(first) if not path.startswith(f"facility/{LAYER_DIR}")]
    assert seeded
    before = _authored(facility)

    second = _import(cleared)

    assert second.exit_code == 0, second.output
    assert _authored(facility) == before
    # The importer reports skipped nominals only when it seeds ``simulation/behaviours.yaml``,
    # and the verb prints no seeding line of its own.
    assert "golden skipped:" not in second.stdout
    assert [path for path in _written(second) if path in seeded] == []
    assert _written(second)


def test_an_import_beside_a_fix_file_runs(cleared: Path) -> None:
    pytest.importorskip("at")
    assert _import(cleared).exit_code == 0
    fixes = _facility(cleared) / "provenance" / "fixes.yaml"
    fixes.parent.mkdir(exist_ok=True)
    fixes.write_text("schema: osprey.facility.fixes/1\nfixes: []\n", encoding="utf-8")

    result = _import(cleared)

    assert result.exit_code == 0, result.output
    assert fixes.read_text(encoding="utf-8") == "schema: osprey.facility.fixes/1\nfixes: []\n"


def test_a_limits_file_under_the_layer_header_is_not_refused(cleared: Path) -> None:
    pytest.importorskip("at")
    limits = _facility(cleared) / "limits.yaml"
    limits.write_text(f"{HEADER}\nrecords: []\n", encoding="utf-8")

    result = _import(cleared)

    assert result.exit_code == 0, result.output
    assert limits.read_text(encoding="utf-8") == f"{HEADER}\nrecords: []\n"


@pytest.mark.parametrize("text", ["records: []\n", ""], ids=["no-header", "empty"])
def test_a_limits_file_without_the_layer_header_is_refused_and_named(
    cleared: Path, text: str
) -> None:
    (_facility(cleared) / "limits.yaml").write_text(text, encoding="utf-8")

    result = _import(cleared)

    assert result.exit_code == 1
    assert result.stderr.splitlines() == _refusal("facility/limits.yaml", kinds="limit")
    assert not (_facility(cleared) / LAYER_DIR / "channels.yaml").exists()


def test_a_mapping_that_fails_its_check_stops_before_any_record(cleared: Path) -> None:
    count = len(classify(_facility(cleared), TEMPLATE_ROOT).bundled)
    mapping = _facility(cleared) / MAPPING_FILE
    text = mapping.read_text(encoding="utf-8")
    assert text.count("    name: SR\n") == 1
    mapping.write_text(text.replace("    name: SR\n", "    name: S R\n"), encoding="utf-8")

    result = _import(cleared)

    assert result.exit_code == 1
    lines = result.stderr.splitlines()
    assert lines[0] == _replaced(count)
    assert lines[1] == "models.SR.name: 'S R' is not PN_LOCAL"
    assert lines[-1] == (
        f"{len(lines) - 2} problems in facility/{MAPPING_FILE}; fix each and check again."
    )
    assert result.stdout == f"wrote facility/{INDEX}\n{KNOWLEDGE_PLACEHOLDER_LINE}\n"
    assert sorted(path.name for path in (_facility(cleared) / LAYER_DIR).iterdir()) == [
        "mapping.yaml"
    ]


def test_a_mapping_with_the_wrong_structure_stops_with_its_key(cleared: Path) -> None:
    count = len(classify(_facility(cleared), TEMPLATE_ROOT).bundled)
    mapping = _facility(cleared) / MAPPING_FILE
    mapping.write_text("models: 3\n", encoding="utf-8")

    result = _import(cleared)

    assert result.exit_code == 1
    assert result.exception is None or isinstance(result.exception, SystemExit)
    assert result.stderr.splitlines() == [
        _replaced(count),
        f"✗ facility/{MAPPING_FILE} is not a valid mapping document.",
        "  directions: required key is missing",
    ]
    assert result.stdout == f"wrote facility/{INDEX}\n{KNOWLEDGE_PLACEHOLDER_LINE}\n"
    assert sorted(path.name for path in (_facility(cleared) / LAYER_DIR).iterdir()) == [
        "mapping.yaml"
    ]


def test_a_profile_that_does_not_resolve_stops_the_import(repo: Path) -> None:
    profile = repo / "profile.yml"
    profile.write_text(profile.read_text(encoding="utf-8") + "no_such_key: 1\n", encoding="utf-8")
    before = _snapshot(_facility(repo))

    result = _import(repo)

    assert result.exit_code == 1
    assert result.exception is None or isinstance(result.exception, SystemExit)
    assert "The profile does not resolve." in result.stderr
    assert _snapshot(_facility(repo)) == before


@pytest.mark.parametrize("separator", ["\f", " "], ids=["form-feed", "line-separator"])
def test_a_header_line_that_runs_on_past_the_header_is_refused(
    cleared: Path, separator: str
) -> None:
    limits = _facility(cleared) / "limits.yaml"
    limits.write_text(f"{HEADER}{separator}\nrecords: []\n", encoding="utf-8")

    result = _import(cleared)

    assert result.exit_code == 1
    assert result.stderr.splitlines() == _refusal("facility/limits.yaml", kinds="limit")


def test_the_seeded_readout_scenario_passes_a_second_import_unchanged(cleared: Path) -> None:
    pytest.importorskip("at")
    readout = _facility(cleared) / "simulation" / "scenarios" / "readout.yaml"

    first = _import(cleared)
    assert first.exit_code == 0, first.output
    seeded = readout.read_bytes()
    assert seeded.decode("utf-8").splitlines()[0] == HEADER

    second = _import(cleared)
    assert second.exit_code == 0, second.output
    assert "hand-written" not in second.output
    assert readout.read_bytes() == seeded


def test_the_knowledge_bundle_validates_after_an_import_that_keeps_a_page(tmp_path: Path) -> None:
    """The bundled pages go and the index, which listed them, lists the page that stays."""
    pytest.importorskip("at")
    repo = init_project(tmp_path, "demo", "demo")
    _place_mapping(repo)
    knowledge = _facility(repo) / "knowledge"
    (knowledge / "note.md").write_text(
        "---\ntype: Note\ntitle: A note\ndescription: Kept.\n---\n\nA note.\n", encoding="utf-8"
    )

    assert _import(repo).exit_code == 0

    assert "/note.md" in (knowledge / "index.md").read_text(encoding="utf-8")
    result = CliRunner().invoke(cli, ["knowledge", "validate", str(knowledge)])
    assert result.exit_code == 0, result.output


def test_the_knowledge_bundle_validates_after_an_import_that_leaves_no_page(
    demo_import: DemoImport,
) -> None:
    assert demo_import.result.exit_code == 0

    index = _facility(demo_import.repo) / INDEX
    assert index.read_bytes() == b""
    result = CliRunner().invoke(cli, ["knowledge", "validate", str(index.parent)])
    assert result.exit_code == 0, result.output


def test_the_knowledge_bundle_validates_after_an_import_of_a_tree_with_no_bundled_file(
    repo: Path,
) -> None:
    pytest.importorskip("at")
    facility = _facility(repo)
    shutil.rmtree(facility)
    (facility / MAPPING_FILE).parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(TREE / MAPPING_FILE, facility / MAPPING_FILE)
    knowledge = facility / "knowledge"
    knowledge.mkdir()
    (knowledge / "note.md").write_text(
        "---\ntype: Note\ntitle: A note\ndescription: Kept.\n---\n\nA note.\n", encoding="utf-8"
    )

    imported = _import(repo)

    assert imported.exit_code == 0, imported.output
    assert "replaced the bundled" not in imported.stderr
    assert "/note.md" in (knowledge / "index.md").read_text(encoding="utf-8")
    result = CliRunner().invoke(cli, ["knowledge", "validate", str(knowledge)])
    assert result.exit_code == 0, result.output
