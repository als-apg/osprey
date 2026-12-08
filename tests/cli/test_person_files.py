"""Person files: ``users/<name>.yml`` beside a deployment's ``profile.yml``.

A person file is neither a root profile nor a login layer. One predicate,
:func:`person_name`, says a path is one; :func:`person_files` is the host-side
listing of a root's ``users/``; and :func:`resolve_profile_root` refuses a person
file with :class:`PersonFileError`, so every reader of deployments and logins
refuses it too. One test below per caller of the resolver.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import click
import pytest
from click.testing import CliRunner

from osprey.cli.profile_root import (
    PersonFileError,
    ProjectProfileProblem,
    layer_files,
    person_files,
    person_name,
    resolve_profile_root,
    resolve_project_profile,
)
from osprey.utils.workspace import LAYER_DIR_KINDS, LAYER_DIRNAMES, USERS_DIRNAME
from osprey_connectors.errors import BuildProfileError

#: The refusal every reader gives a person file: only the build of the
#: deployment reads one.
REFUSAL = "build the deployment"


def _repo(tmp_path: Path, *files: str) -> Path:
    """A deployment root: ``profile.yml`` plus each named file."""
    root = tmp_path / "deployment"
    root.mkdir(parents=True)
    (root / "profile.yml").write_text("name: deployment\n", encoding="utf-8")
    for rel in files:
        file = root / rel
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text("config: {}\n", encoding="utf-8")
    return root


# --- the layout -------------------------------------------------------------------------


def test_users_is_its_own_directory_and_no_layer_directory() -> None:
    assert USERS_DIRNAME == "users"
    assert USERS_DIRNAME not in LAYER_DIRNAMES
    assert dict(LAYER_DIR_KINDS) == {"tiers": "tier"}


# --- person_name ------------------------------------------------------------------------


def test_a_file_in_users_beside_a_profile_is_a_person_file(tmp_path: Path) -> None:
    root = _repo(tmp_path, "users/alice.yml")

    assert person_name(root / "users" / "alice.yml") == "alice"


def test_without_a_profile_beside_users_it_is_no_person_file(tmp_path: Path) -> None:
    loose = tmp_path / "scratch" / "users" / "alice.yml"
    loose.parent.mkdir(parents=True)
    loose.write_text("config: {}\n", encoding="utf-8")

    assert person_name(loose) is None


@pytest.mark.parametrize(
    "rel", ["profile.yml", "tiers/operator.yml", "users/team/alice.yml", "people/alice.yml"]
)
def test_other_paths_are_no_person_files(tmp_path: Path, rel: str) -> None:
    root = _repo(tmp_path, rel)

    assert person_name(root / rel) is None


# --- person_files -----------------------------------------------------------------------


def test_no_users_directory_lists_nothing(tmp_path: Path) -> None:
    assert person_files(_repo(tmp_path)) == {}


def test_person_files_are_listed_by_name_in_name_order(tmp_path: Path) -> None:
    root = _repo(tmp_path, "users/bob.yml", "users/alice.yml")

    listed = person_files(root)

    assert list(listed) == ["alice", "bob"]
    assert listed["alice"] == root / "users" / "alice.yml"


def test_a_gitkeep_and_other_dotfiles_are_skipped(tmp_path: Path) -> None:
    root = _repo(tmp_path, "users/.gitkeep", "users/.alice.yml.swp", "users/alice.yml")

    assert list(person_files(root)) == ["alice"]


def test_a_users_directory_holding_only_a_gitkeep_lists_nothing(tmp_path: Path) -> None:
    root = _repo(tmp_path, "users/.gitkeep")

    assert person_files(root) == {}


@pytest.mark.parametrize("name", ["notes.txt", "alice.yaml", "README"])
def test_a_file_that_is_not_name_yml_is_refused(tmp_path: Path, name: str) -> None:
    root = _repo(tmp_path, "users/alice.yml", f"users/{name}")

    with pytest.raises(PersonFileError, match=rf"users/{name} is not a person file"):
        person_files(root)


def test_a_subdirectory_is_refused(tmp_path: Path) -> None:
    root = _repo(tmp_path, "users/team/alice.yml")

    with pytest.raises(PersonFileError, match=r"users/team/ is a directory"):
        person_files(root)


def test_layer_files_never_list_a_person_file(tmp_path: Path) -> None:
    root = _repo(tmp_path, "tiers/operator.yml", "users/alice.yml")

    assert [path.relative_to(root).as_posix() for _, path in layer_files(root)] == [
        "tiers/operator.yml"
    ]


# --- every reader refuses a person file -------------------------------------------------


@pytest.fixture
def person(tmp_path: Path) -> Path:
    """``users/alice.yml`` in a deployment that also has a login."""
    root = _repo(tmp_path, "tiers/operator.yml", "users/alice.yml")
    return root / "users" / "alice.yml"


def test_resolve_profile_root_refuses_a_person_file(person: Path) -> None:
    with pytest.raises(PersonFileError) as excinfo:
        resolve_profile_root(person)

    assert isinstance(excinfo.value, BuildProfileError)
    message = str(excinfo.value)
    assert "person file `users/alice.yml`" in message
    assert REFUSAL in message


def test_load_profile_document_refuses_a_person_file(person: Path) -> None:
    from osprey.cli.build_profile_load import load_profile_document

    with pytest.raises(PersonFileError, match=REFUSAL):
        load_profile_document(person)


def test_resolve_profile_document_refuses_a_person_file(person: Path) -> None:
    from osprey.cli.build_profile_merge import resolve_profile_document

    with pytest.raises(PersonFileError, match=REFUSAL):
        resolve_profile_document({"config": {}}, person, warn=False)


def test_set_legal_keys_refuses_a_person_file(person: Path) -> None:
    from osprey.cli.set_cmd import _legal_keys

    with pytest.raises(PersonFileError, match=REFUSAL):
        _legal_keys(person)


def test_preset_update_status_refuses_a_person_file(person: Path) -> None:
    from osprey.cli.build_profile_updates import preset_update_note, preset_update_status

    with pytest.raises(PersonFileError, match=REFUSAL):
        preset_update_status(person)
    with pytest.raises(PersonFileError, match=REFUSAL):
        preset_update_note(person)


def test_validate_layer_key_check_refuses_a_person_file(person: Path) -> None:
    from osprey.cli.validate_cmd import _reject_unknown_layer_keys

    with pytest.raises(PersonFileError, match=REFUSAL):
        _reject_unknown_layer_keys(person)


def test_validate_refuses_a_person_file(person: Path) -> None:
    from osprey.cli.validate_cmd import check_profile_file

    with pytest.raises(click.UsageError, match=REFUSAL):
        check_profile_file(person)


def test_a_project_built_from_a_person_file_does_not_resolve(
    person: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from osprey.cli.templates import manifest

    monkeypatch.setattr(manifest, "manifest_profile_path", lambda _project: person)

    resolved = resolve_project_profile(tmp_path / "build", require_profile_file=True)

    assert resolved.problem is ProjectProfileProblem.ROOT_UNRESOLVABLE
    assert resolved.root is None
    assert isinstance(resolved.root_error, PersonFileError)


def test_a_claim_into_a_project_built_from_a_person_file_is_refused(
    person: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from osprey.cli.scaffold_cmd import ScaffoldClaimError, _project_profile_root
    from osprey.cli.templates import manifest

    monkeypatch.setattr(manifest, "manifest_profile_path", lambda _project: person)

    with pytest.raises(ScaffoldClaimError, match=REFUSAL):
        _project_profile_root(tmp_path / "build")


def test_a_catalog_render_naming_a_person_file_gets_no_render(person: Path) -> None:
    from osprey.deployment.web_terminals.render_images import _resolve_render_profile

    root = person.parent.parent
    with pytest.raises(ValueError, match="not a direct child of the profile.s tiers/ directory"):
        _resolve_render_profile(f"{USERS_DIRNAME}/alice.yml", "alice", root)


def test_the_build_layer_loop_never_reaches_a_person_file(person: Path) -> None:
    """The build renders one project per :func:`layer_files` entry and resolves each."""
    root = person.parent.parent

    for _kind, layer in layer_files(root):
        assert resolve_profile_root(layer)[0] == root.resolve()
    assert person not in [path for _, path in layer_files(root)]


# --- init and reset keep users/ ---------------------------------------------------------


def test_init_force_keeps_the_person_files(tmp_path: Path) -> None:
    from osprey.cli.init_cmd import PRESERVED_BY_FORCE, init

    runner = CliRunner()
    target = tmp_path / "als-exemplar"
    first = runner.invoke(init, [str(target), "--preset", "demo"], catch_exceptions=False)
    assert first.exit_code == 0, first.output
    person = target / "users" / "alice.yml"
    person.parent.mkdir()
    person.write_text("config:\n  kept: true\n", encoding="utf-8")

    result = runner.invoke(
        init, [str(target), "--preset", "demo", "--force"], catch_exceptions=False
    )

    assert result.exit_code == 0, result.output
    assert "users/" in PRESERVED_BY_FORCE
    assert person.read_text(encoding="utf-8") == "config:\n  kept: true\n"


def test_reset_never_plans_to_remove_the_person_files(tmp_path: Path) -> None:
    from osprey.deployment.reset import RuntimeProbe, plan_reset

    root = _repo(tmp_path, "users/alice.yml")
    (root / "var" / "agent_data").mkdir(parents=True)
    (root / "build").mkdir()
    (root / "build" / "config.yml").write_text(
        "project_name: deployment\nbuild_dir: ./build\n", encoding="utf-8"
    )

    plan = plan_reset(root, probe=RuntimeProbe("docker", run=_no_resources))

    users = root / "users"
    assert not any(path == users or users in path.parents for path in plan.paths)


def _no_resources(argv, **_kwargs) -> subprocess.CompletedProcess:
    """A runtime with nothing of this project's on it: empty lists, no inspects."""
    if argv[1:3] in (["image", "inspect"], ["container", "inspect"]):
        return subprocess.CompletedProcess(argv, 1, "", "Error: no such object")
    return subprocess.CompletedProcess(argv, 0, "", "")
