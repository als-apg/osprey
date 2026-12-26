"""``osprey facility import pyaml``: a pyAML configuration written as the pyaml layer's sources.

Each repo case copies one initialised hello-world repo, whose ``facility/`` holds
that preset's bundled facility, and imports a small configuration the test writes
(:mod:`tests.facility._pyaml_configs`). What the layer maps is proved in
``tests/facility/test_pyaml_import.py``; this file proves the verb.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest
from click.testing import CliRunner, Result

from osprey import repo_layout
from osprey.cli.main import cli
from osprey.facility.bundled import classify
from tests._builds import init_project
from tests.facility._pyaml_configs import device, ring, write_configuration

pytest.importorskip("pyaml")

REPO_ROOT = Path(__file__).resolve().parents[2]
TEMPLATE_ROOT = REPO_ROOT / "src" / "osprey" / "templates"
LAYER = "facility/imported/pyaml"


@pytest.fixture(scope="module")
def initialised(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A hello-world repo, initialised once for this module and never edited."""
    return init_project(tmp_path_factory.mktemp("pyaml"), "hello-world", "demo")


@pytest.fixture
def repo(initialised: Path, tmp_path: Path) -> Path:
    """A copy of the initialised repo this test may edit."""
    copy = tmp_path / initialised.name
    shutil.copytree(initialised, copy, symlinks=True)
    return copy


@pytest.fixture
def mappable(tmp_path: Path) -> Path:
    return write_configuration(tmp_path / "config", ring())


@pytest.fixture
def partial(tmp_path: Path) -> Path:
    configuration = ring()
    device(configuration, "QD1")["model"]["crosstalk"] = 0.99
    return write_configuration(tmp_path / "partial", configuration)


def _import(repo: Path, configuration: Path, *flags: str) -> Result:
    return CliRunner().invoke(
        cli, ["facility", "import", "pyaml", str(configuration), *flags, "--repo", str(repo)]
    )


def _snapshot(root: Path) -> dict[str, bytes]:
    return {
        path.relative_to(root).as_posix(): path.read_bytes()
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }


def _written(result: Result) -> list[str]:
    return [line[6:] for line in result.stdout.splitlines() if line.startswith("wrote ")]


def test_a_bundled_facility_is_replaced_and_the_layer_written(repo: Path, mappable: Path) -> None:
    facility = repo / repo_layout.entry("facility").path
    count = len(classify(facility, TEMPLATE_ROOT).bundled)

    result = _import(repo, mappable)

    assert result.exit_code == 0, result.output
    assert result.stderr.splitlines()[0] == (
        f"import pyaml: replaced the bundled hello_world facility ({count} files)"
    )
    assert "could not express: 0" in result.stdout.splitlines()
    layer = [path for path in _written(result) if path.startswith(f"{LAYER}/")]
    assert layer == [
        f"{LAYER}/devices.yaml",
        f"{LAYER}/channels.yaml",
        f"{LAYER}/groups.yaml",
        f"{LAYER}/models.yaml",
        f"{LAYER}/decks/sr.json",
    ]
    assert {"facility/limits.yaml", "facility/identity.yaml"} <= set(_written(result))
    kinds = classify(facility, TEMPLATE_ROOT)
    assert (kinds.bundled, kinds.authored) == ((), ())


def test_an_item_it_cannot_express_stops_it_and_changes_nothing(repo: Path, partial: Path) -> None:
    before = _snapshot(repo)

    result = _import(repo, partial)

    assert result.exit_code == 1
    assert "    QD1: crosstalk 0.99" in result.stdout.splitlines()
    assert result.stderr.splitlines() == [
        "import pyaml: not-expressed: 1 items the facility file cannot hold (crosstalk 1); "
        "nothing was written; --allow-partial imports the rest"
    ]
    assert _snapshot(repo) == before


def test_allow_partial_writes_the_rest(repo: Path, partial: Path) -> None:
    result = _import(repo, partial, "--allow-partial")

    assert result.exit_code == 0, result.output
    assert "    QD1: crosstalk 0.99" in result.stdout.splitlines()
    devices = (repo / LAYER / "devices.yaml").read_text(encoding="utf-8")
    assert "id: QD2" in devices
    assert "id: QD1\n" not in devices


def test_a_hand_written_record_of_a_kind_it_writes_refuses(repo: Path, mappable: Path) -> None:
    (repo / "facility" / "records" / "devices.yaml").write_text("[]\n", encoding="utf-8")
    path = repo / "facility" / "records" / "channels.yaml"
    lines = path.read_text(encoding="utf-8").split("\n")
    assert lines[0].startswith("# Bundled with OSPREY")
    path.write_text("\n".join(lines[1:]), encoding="utf-8")
    before = _snapshot(repo)

    result = _import(repo, mappable)

    assert result.exit_code == 1
    assert result.stderr.splitlines()[0] == (
        "import pyaml: facility/ holds hand-written channel and device records, "
        "which this import writes:"
    )
    assert _snapshot(repo) == before


def test_the_imported_repo_builds(tmp_path: Path, mappable: Path) -> None:
    from tests.cli.test_mml_build_recipes import NO_START_SET, invoke

    repo = init_project(tmp_path, "demo", "demo")
    runner = CliRunner()
    invoke(runner, "facility", "import", "pyaml", str(mappable), "--repo", str(repo))
    invoke(runner, "set", "--repo", str(repo), NO_START_SET)

    invoke(runner, "build", "--repo", str(repo), "--skip-deps", "--skip-lifecycle")
