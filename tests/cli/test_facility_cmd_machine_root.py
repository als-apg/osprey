"""``osprey facility`` on a deployment that mounts its machine from a machine root.

With ``machine: <dir>`` in the profile, the imports write their layer files and
seeds into the machine root, while the deployment's own content directories
(``knowledge/``, ``ariel/``, ``benchmarks/``) stay under ``facility/``: a
bundled page there is replaced like any bundled file, and the knowledge index
is settled there. ``facility validate`` stops on a deployment file that
restates a machine fact.
"""

from __future__ import annotations

import contextlib
import json
import shutil
import subprocess
from pathlib import Path
from typing import Any

import pytest
import yaml
from click.testing import CliRunner, Result

from osprey import repo_layout
from osprey.cli.main import cli
from osprey_facility.roots import DEPLOYMENT_CONTENT_DIRS
from tests._builds import init_project

pytestmark = [pytest.mark.slow]

#: The project name, and the repo's directory name.
PROJECT = "demo"

#: The deployment's facility content root, relative to the repo.
FACILITY = repo_layout.entry("facility").path

#: Where the machine root is mounted, relative to the repo.
MACHINE_DIR = "machine"

#: A knowledge page the machine repository ships for its own use.
MACHINE_KNOWLEDGE = "knowledge/machine-only-note.md"

#: A bundled knowledge page of the demo preset, in the deployment's content root.
BUNDLED_PAGE = "knowledge/devices/bpm.md"

#: The start-set key the demo preset states.
DEFAULT_SCENARIOS_KEY = "simulation.default_scenarios"


def _mounted(parent: Path, preset: str) -> Path:
    """A repo of *preset* whose machine facts sit in a mounted machine root.

    The machine root is a git repository and ships a knowledge page of its
    own; the deployment's ``facility/`` keeps only its content directories.
    """
    repo = init_project(parent, preset, PROJECT)
    facility = repo / FACILITY
    machine = repo / MACHINE_DIR
    machine.mkdir()
    for entry in sorted(facility.iterdir()):
        if entry.name not in DEPLOYMENT_CONTENT_DIRS:
            shutil.move(str(entry), machine / entry.name)
    subprocess.run(["git", "init", "-q", str(machine)], check=True)
    note = machine / MACHINE_KNOWLEDGE
    note.parent.mkdir(parents=True, exist_ok=True)
    note.write_text("# The machine repository's own note\n", encoding="utf-8")
    _edit_profile(repo, machine=MACHINE_DIR)
    return repo


def _edit_profile(repo: Path, **top: Any) -> None:
    profile = repo / "profile.yml"
    data = yaml.safe_load(profile.read_text(encoding="utf-8"))
    data.update(top)
    profile.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")


def _state_config(repo: Path, key: str, value: Any) -> None:
    profile = repo / "profile.yml"
    data = yaml.safe_load(profile.read_text(encoding="utf-8"))
    data.setdefault("config", {})[key] = value
    profile.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")


@pytest.fixture(scope="module")
def initialised(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The mounted hello-world repo, made once for this module and never edited."""
    return _mounted(tmp_path_factory.mktemp("mounted"), "hello-world")


@pytest.fixture
def repo(initialised: Path, tmp_path: Path) -> Path:
    """A fresh copy of the mounted repo, so each test edits its own."""
    copy = tmp_path / PROJECT
    shutil.copytree(initialised, copy, symlinks=True)
    return copy.resolve()


def _snapshot(root: Path) -> dict[str, bytes]:
    return {
        path.relative_to(root).as_posix(): path.read_bytes()
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }


def _directories(root: Path) -> set[str]:
    return {path.relative_to(root).as_posix() for path in root.rglob("*") if path.is_dir()}


def _written(result: Result) -> list[str]:
    return [line[6:] for line in result.stdout.splitlines() if line.startswith("wrote ")]


def _import_list(repo: Path, tmp_path: Path) -> Result:
    listing = tmp_path / "channels.csv"
    listing.write_text("address,device,s,model\nSR:BPM1:X,BPM1,1.5,ring\n", encoding="utf-8")
    return CliRunner().invoke(
        cli, ["facility", "import", "list", str(listing), "--repo", str(repo)]
    )


def _validate(repo: Path) -> Result:
    return CliRunner().invoke(cli, ["facility", "validate", "--repo", str(repo)])


# --- import list --------------------------------------------------------------------


@pytest.fixture(scope="module")
def listed(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Result]:
    """A mounted demo repo after one ``import list``, which no test edits, and what it printed.

    The demo's bundled facility has pages in the content root.
    """
    home = tmp_path_factory.mktemp("listed")
    repo = _mounted(home, "demo")
    assert (repo / FACILITY / BUNDLED_PAGE).is_file()
    return repo, _import_list(repo, home)


def test_import_list_writes_its_layer_under_the_machine_root(listed: tuple[Path, Result]) -> None:
    repo, result = listed

    assert result.exit_code == 0, result.output
    machine = repo / MACHINE_DIR
    assert (machine / "imported" / "list" / "channels.yaml").is_file()
    assert (machine / "imported" / "list" / "devices.yaml").is_file()
    assert not (repo / FACILITY / "imported").exists()
    assert f"{MACHINE_DIR}/imported/list/channels.yaml" in _written(result)


def test_import_list_settles_the_knowledge_bundle_in_the_content_root(
    listed: tuple[Path, Result],
) -> None:
    repo, result = listed

    assert result.exit_code == 0, result.output
    index = repo / FACILITY / "knowledge" / "index.md"
    assert index.is_file()
    assert f"{FACILITY}/knowledge/index.md" in _written(result)
    assert not (repo / MACHINE_DIR / "knowledge" / "index.md").exists()


def test_import_list_replaces_a_bundled_page_in_the_content_root(
    listed: tuple[Path, Result],
) -> None:
    repo, result = listed
    content = repo / FACILITY

    assert result.exit_code == 0, result.output
    assert not (content / BUNDLED_PAGE).exists()
    assert "import list: replaced the bundled example facility" in result.stderr
    # Every bundled file is gone from both roots: only the settled index and
    # the import's own files are left of the deployment's facility.
    assert set(_snapshot(content)) == {"knowledge/index.md"}


def test_import_list_leaves_the_deployments_other_files_untouched(tmp_path: Path) -> None:
    # The demo bundles knowledge pages, so the import removes files beside the deployment's own.
    repo = _mounted(tmp_path, "demo").resolve()
    machine = repo / MACHINE_DIR
    content = repo / FACILITY
    own_page = content / "knowledge" / "our-notes.md"
    own_page.write_text("# Our notes\n\nWritten by the deployment.\n", encoding="utf-8")
    own_machine_file = machine / "README.md"
    own_machine_file.write_text("# The machine repository\n", encoding="utf-8")
    profile = (repo / "profile.yml").read_bytes()
    git = _snapshot(machine / ".git")
    git_dirs = _directories(machine / ".git")
    note = (machine / MACHINE_KNOWLEDGE).read_bytes()

    result = _import_list(repo, tmp_path)

    assert result.exit_code == 0, result.output
    assert not (content / BUNDLED_PAGE).exists()
    assert own_page.read_text(encoding="utf-8") == "# Our notes\n\nWritten by the deployment.\n"
    assert own_machine_file.read_text(encoding="utf-8") == "# The machine repository\n"
    assert (repo / "profile.yml").read_bytes() == profile
    assert _snapshot(machine / ".git") == git
    assert _directories(machine / ".git") == git_dirs
    # The machine's own knowledge directory is not the deployment's content:
    # the import neither classifies nor removes it.
    assert (machine / MACHINE_KNOWLEDGE).read_bytes() == note


# --- validate -----------------------------------------------------------------------


def test_validate_reports_a_deployment_file_that_restates_the_machine(repo: Path) -> None:
    restated = repo / FACILITY / "records" / "channels.yaml"
    restated.parent.mkdir(parents=True)
    restated.write_text("channels: []\n", encoding="utf-8")

    result = _validate(repo)

    assert result.exit_code == 1, result.output
    assert "machine-restated" in result.stderr
    assert "records/channels.yaml" in result.stderr


def test_validate_passes_a_mounted_deployment(tmp_path: Path) -> None:
    repo = _mounted(tmp_path, "demo")
    # The demo preset states a start set, which a mounted machine refuses
    # until the profile cancels it.
    _state_config(repo, DEFAULT_SCENARIOS_KEY, None)

    result = _validate(repo)

    assert result.exit_code == 0, result.output


# --- help ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "command",
    [["validate"], ["import"], ["import", "mml"], ["import", "list"]],
    ids=" ".join,
)
def test_help_says_a_machine_profile_uses_that_root(command: list[str]) -> None:
    result = CliRunner().invoke(cli, ["facility", *command, "--help"])

    assert result.exit_code == 0, result.output
    assert "machine:" in result.stdout
    assert "machine root" in result.stdout


# --- declared engines ---------------------------------------------------------------

#: A distribution the declaration names; no image carries it in these tests.
DISTRIBUTION = "facility-engines"


def _declare(machine: Path) -> Path:
    """Write a declaration of one index package into *machine*; return the file."""
    from osprey_facility.engine_packages import DECLARATION_FILE

    file = machine / DECLARATION_FILE
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_text(
        yaml.safe_dump({"packages": [{"requirement": f"{DISTRIBUTION}==1.0"}]}), encoding="utf-8"
    )
    return file


def _export(tmp_path: Path) -> Path:
    """A file standing for an MML export; no test here reaches the point of reading it."""
    export = tmp_path / "machine.ring.ao.json"
    export.write_text("{}\n", encoding="utf-8")
    return export


def _invoke(repo: Path, verb: str, tmp_path: Path) -> Result:
    args = {
        "validate": ["facility", "validate"],
        "show": ["facility", "show"],
        "import mml": ["facility", "import", "mml", str(_export(tmp_path))],
    }[verb]
    return CliRunner().invoke(cli, [*args, "--repo", str(repo)])


#: The three verbs that reach a declared engine.
ENGINE_VERBS = ["validate", "show", "import mml"]


@pytest.fixture
def no_container(monkeypatch: pytest.MonkeyPatch) -> list[list[str]]:
    """Fail any container runtime call the engine image module makes; record each one."""
    from osprey.deployment import engine_image

    calls: list[list[str]] = []

    def refuse(argv: list[str], *_args: Any, **_kwargs: Any) -> Any:
        calls.append(list(argv))
        raise AssertionError(f"a container call was made: {argv}")

    monkeypatch.setattr(engine_image, "_run", refuse)
    return calls


@pytest.mark.parametrize("verb", ENGINE_VERBS)
def test_a_declared_engine_without_a_recorded_build_refuses(
    repo: Path, tmp_path: Path, verb: str, no_container: list[list[str]]
) -> None:
    from osprey.deployment.engine_image import ENGINE_RECORD_FILE

    _state_config(repo, DEFAULT_SCENARIOS_KEY, None)
    _declare(repo / MACHINE_DIR)
    (repo / "build" / ENGINE_RECORD_FILE).unlink(missing_ok=True)
    before = _snapshot(repo)

    result = _invoke(repo, verb, tmp_path)

    assert result.exit_code == 1, result.output
    assert ENGINE_RECORD_FILE in result.stderr
    assert "osprey build" in result.stderr
    assert no_container == []
    # A refusal changes nothing: the import's replace step never ran.
    assert _snapshot(repo) == before


@pytest.mark.parametrize("verb", ENGINE_VERBS)
def test_a_declaration_changed_since_the_recorded_build_refuses(
    repo: Path, tmp_path: Path, verb: str, no_container: list[list[str]]
) -> None:
    from osprey.deployment.engine_image import ENGINE_RECORD_FILE
    from osprey_facility.engine_packages import DECLARATION_FILE

    _state_config(repo, DEFAULT_SCENARIOS_KEY, None)
    _declare(repo / MACHINE_DIR)
    record = repo / "build" / ENGINE_RECORD_FILE
    record.parent.mkdir(parents=True, exist_ok=True)
    record.write_text(
        json.dumps(
            {
                "source": DECLARATION_FILE,
                "digest": "0" * 64,
                "image": "osprey-demo-va:recorded",
                "engines": {},
                "image_digest_tag": "osprey-demo-va:recorded",
                "solver": None,
            }
        ),
        encoding="utf-8",
    )

    result = _invoke(repo, verb, tmp_path)

    assert result.exit_code == 1, result.output
    assert DECLARATION_FILE in result.stderr
    assert "changed since the last build" in result.stderr
    assert "osprey build" in result.stderr
    assert no_container == []


@pytest.mark.parametrize("verb", ENGINE_VERBS)
def test_a_declared_engine_binds_the_recorded_image(
    repo: Path, tmp_path: Path, verb: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    from osprey.deployment import engine_image

    _state_config(repo, DEFAULT_SCENARIOS_KEY, None)
    _declare(repo / MACHINE_DIR)
    seen: list[dict[str, Any]] = []

    @contextlib.contextmanager
    def bind(repo_root: Path, _build_profile: Any, roots: Any, **kwargs: Any) -> Any:
        seen.append({"repo_root": Path(repo_root), "machine": Path(roots.machine), **kwargs})
        # Refuse after binding is asked for, so no verb writes anything.
        raise engine_image.EngineImageError("the recorded image stands in here", "nothing")
        yield None  # pragma: no cover

    monkeypatch.setattr(engine_image, "bind_declared_engines", bind)

    result = _invoke(repo, verb, tmp_path)

    assert result.exit_code == 1, result.output
    assert "the recorded image stands in here" in result.stderr
    assert len(seen) == 1
    assert seen[0]["use_recorded_image"] is True
    assert seen[0]["project_name"] == PROJECT
    assert seen[0]["repo_root"] == repo
    assert seen[0]["machine"] == repo / MACHINE_DIR


def test_validate_renders_inside_the_bound_engines(
    repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from osprey.cli import build_cmd
    from osprey.deployment import engine_image

    _state_config(repo, DEFAULT_SCENARIOS_KEY, None)
    _declare(repo / MACHINE_DIR)
    bound = object()
    state = {"open": False}
    rendered_with: list[Any] = []

    @contextlib.contextmanager
    def bind(*_args: Any, **_kwargs: Any) -> Any:
        state["open"] = True
        try:
            yield bound
        finally:
            state["open"] = False

    real_render = build_cmd._render_project

    def render(shared: Any, *args: Any, **kwargs: Any) -> Any:
        rendered_with.append((shared.engines, state["open"]))
        return real_render(shared._replace(engines=None), *args, **kwargs)

    monkeypatch.setattr(engine_image, "bind_declared_engines", bind)
    monkeypatch.setattr(build_cmd, "_render_project", render)

    result = _validate(repo)

    assert result.exit_code == 0, result.output
    assert rendered_with == [(bound, True)]
    assert state["open"] is False


@pytest.mark.parametrize("verb", ENGINE_VERBS)
def test_nothing_declared_makes_no_container_call(
    repo: Path, tmp_path: Path, verb: str, no_container: list[list[str]]
) -> None:
    _state_config(repo, DEFAULT_SCENARIOS_KEY, None)

    result = _invoke(repo, verb, tmp_path)

    assert no_container == []
    assert "engine-packages.json" not in result.output
    # The stand-in export is no real one, so only the verbs that read none pass.
    if verb != "import mml":
        assert result.exit_code == 0, result.output


@pytest.mark.parametrize("verb", ENGINE_VERBS)
@pytest.mark.parametrize("where", [".", "facility"], ids=["machine-repo", "facility-dir"])
def test_a_declaration_outside_a_deployment_refuses(
    tmp_path: Path, verb: str, where: str, no_container: list[list[str]]
) -> None:
    from osprey_facility.engine_packages import DECLARATION_FILE

    checkout = tmp_path / "checkout"
    _declare(checkout / where)
    before = _snapshot(checkout)

    result = _invoke(checkout, verb, tmp_path)

    assert result.exit_code == 1, result.output
    assert DECLARATION_FILE in result.stderr
    assert "run inside a deployment directory" in result.stderr
    assert no_container == []
    assert _snapshot(checkout) == before


@pytest.mark.parametrize("verb", ENGINE_VERBS)
def test_no_declaration_outside_a_deployment_keeps_the_repo_not_found_error(
    tmp_path: Path, verb: str
) -> None:
    checkout = tmp_path / "checkout"
    checkout.mkdir()

    result = _invoke(checkout, verb, tmp_path)

    assert result.exit_code == 1, result.output
    assert "No OSPREY deployment repo found" in result.output
    assert "run inside a deployment directory" not in result.output
