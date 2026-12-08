"""``osprey build`` renders one project and one image context per person file.

The checked-in two-person fixture (alice and bob on the ``readonly`` access level)
is copied under ``tmp_path`` and built for real. A person with ``users/<p>.yml`` gets
``build/<project>-<p>/`` and ``build/.image/<project>-<p>/``, resolved from their
access level's login with their file laid over it; their file reaches their own
image and no other; the deployment's catalog names the render as ``kind: person``;
and a refused person file fails the whole build, leaving the previous ``build/``.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest
import yaml

from osprey.deployment.web_terminals.render_naming import (
    RENDER_KIND_PERSON,
    RENDER_KIND_TIER,
    RENDERS_KEY,
    person_projection,
    render_projection,
)
from osprey.utils.workspace import IMAGE_DIR_NAME
from osprey_connectors.workspace import BUILD_DIR_NAME
from tests._builds import run_build

pytestmark = pytest.mark.slow

FIXTURE = Path(__file__).parent / "fixtures" / "person_layer"
PROJECT = "pl"
LEVEL = "readonly"
MANIFEST = ".osprey-manifest.json"

TIMEZONE_REFUSAL = (
    "users/alice.yml:2: `system.timezone` is set once for the whole deployment, in "
    "profile.yml, not for one person. Remove it from person file `users/alice.yml`; "
    "a person file sets only per-action approval choices "
    "(approval.tools.<tool>: always | skip) and skills."
)


def _deployment(parent: Path, people: dict[str, str] | None = None) -> Path:
    repo = parent / PROJECT
    shutil.copytree(FIXTURE, repo)
    for name, text in (people or {}).items():
        _write_person(repo, name, text)
    return repo


def _write_person(repo: Path, name: str, text: str) -> None:
    users = repo / "users"
    users.mkdir(exist_ok=True)
    (users / f"{name}.yml").write_text(text, encoding="utf-8")


def _build(repo: Path):
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("OSPREY_CANOPY_PAYLOAD_CHECK", "0")
        return run_build(repo)


def _built(repo: Path) -> None:
    result = _build(repo)
    assert result.exit_code == 0, result.output


def _render(repo: Path, name: str) -> Path:
    return repo / BUILD_DIR_NAME / f"{PROJECT}-{name}"


def _image(repo: Path, name: str | None) -> Path:
    project = PROJECT if name is None else f"{PROJECT}-{name}"
    return repo / BUILD_DIR_NAME / IMAGE_DIR_NAME / project


def _config(render: Path) -> dict:
    return yaml.safe_load((render / "config.yml").read_text(encoding="utf-8"))


def _manifest(render: Path) -> dict:
    return json.loads((render / MANIFEST).read_text(encoding="utf-8"))


def _image_hash(repo: Path, name: str | None) -> str:
    return _manifest(_image(repo, name) / BUILD_DIR_NAME)["creation"]["preset_hash"]


def _renders(config: dict) -> dict:
    node: object = config
    for part in RENDERS_KEY.split("."):
        assert isinstance(node, dict), config
        node = node.get(part, {})
    assert isinstance(node, dict)
    return node


def _flat(text: str) -> str:
    return " ".join(text.split())


def _tree(root: Path) -> dict[str, bytes]:
    return {
        path.relative_to(root).as_posix(): path.read_bytes()
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }


@pytest.fixture(scope="module")
def built(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The fixture with a person file for alice only, built once."""
    repo = _deployment(tmp_path_factory.mktemp("person-renders"), {"alice": "skills: []\n"})
    _built(repo)
    return repo


# --- the renders -----------------------------------------------------------


def test_person_with_a_file_gets_a_render_and_an_image_context(built: Path) -> None:
    assert (_render(built, "alice") / "config.yml").is_file()
    assert (_image(built, "alice") / BUILD_DIR_NAME / "config.yml").is_file()


def test_person_without_a_file_gets_no_render(built: Path) -> None:
    assert not _render(built, "bob").exists()
    assert not _image(built, "bob").exists()


def test_access_level_render_still_exists(built: Path) -> None:
    assert (_render(built, LEVEL) / "config.yml").is_file()
    assert (_image(built, LEVEL) / BUILD_DIR_NAME / "config.yml").is_file()


def test_person_render_is_stamped_from_the_access_level_file(built: Path) -> None:
    person = _manifest(_render(built, "alice"))["build_args"]
    tier = _manifest(_render(built, LEVEL))["build_args"]
    assert Path(person["profile_path"]).as_posix().endswith(f"tiers/{LEVEL}.yml")
    assert person["profile_path"] == tier["profile_path"]


# --- the person file reaches its own image only ----------------------------


def test_person_file_is_in_the_person_image_only(built: Path) -> None:
    assert (_image(built, "alice") / "users" / "alice.yml").read_text() == "skills: []\n"
    for other in (None, LEVEL):
        assert not (_image(built, other) / "users").exists(), other


def test_editing_the_person_file_moves_only_the_person_image_hash(tmp_path: Path) -> None:
    repo = _deployment(tmp_path, {"alice": "skills: []\n"})
    _built(repo)
    before = {name: _image_hash(repo, name) for name in (None, LEVEL, "alice")}

    _write_person(repo, "alice", "skills: []\nconfig: {}\n")
    _built(repo)
    after = {name: _image_hash(repo, name) for name in (None, LEVEL, "alice")}

    assert after["alice"] != before["alice"]
    assert after[LEVEL] == before[LEVEL]
    assert after[None] == before[None]


# --- the catalog -----------------------------------------------------------


def test_deployment_catalog_names_the_person_render(built: Path) -> None:
    renders = _renders(_config(built / BUILD_DIR_NAME))
    assert renders["alice"] == {
        "kind": RENDER_KIND_PERSON,
        "project": f"{PROJECT}-alice",
        "project_path": f"{BUILD_DIR_NAME}/{PROJECT}-alice",
        "tier": LEVEL,
    }
    assert renders[LEVEL]["kind"] == RENDER_KIND_TIER
    assert "bob" not in renders


def test_person_projection_copies_the_access_level_knobs(tmp_path: Path) -> None:
    repo = _deployment(tmp_path, {"alice": "skills: []\n"})
    (repo / "tiers" / f"{LEVEL}.yml").write_text(
        "name: Read only\nseed_base: seeds/ro\nextra_mounts:\n  - /data:/data:ro\n",
        encoding="utf-8",
    )
    web_terminals = yaml.safe_load((repo / "profile.yml").read_text())["config"]
    subtree = {
        "enabled": True,
        "users": web_terminals["modules.web_terminals.users"],
        "default_tier": LEVEL,
    }
    projection = person_projection(repo, PROJECT, subtree)
    assert projection == {
        "alice": {
            "kind": RENDER_KIND_PERSON,
            "project": f"{PROJECT}-alice",
            "project_path": f"{BUILD_DIR_NAME}/{PROJECT}-alice",
            "tier": LEVEL,
            "seed_base": "seeds/ro",
            "extra_mounts": ["/data:/data:ro"],
        }
    }
    # The authored view stays tier-only.
    assert set(render_projection(repo, PROJECT)) == {LEVEL}


def test_person_projection_is_empty_without_web_terminals(tmp_path: Path) -> None:
    repo = _deployment(tmp_path, {"alice": "skills: []\n"})
    assert person_projection(repo, PROJECT, {"enabled": False}) == {}


def test_person_projection_is_empty_without_person_files(tmp_path: Path) -> None:
    repo = _deployment(tmp_path)
    assert person_projection(repo, PROJECT, {"enabled": True}) == {}


# --- refusals --------------------------------------------------------------


def test_refused_person_file_fails_the_build_and_keeps_the_previous_build(
    tmp_path: Path,
) -> None:
    repo = _deployment(tmp_path)
    _built(repo)
    previous = _tree(repo / BUILD_DIR_NAME)

    _write_person(repo, "alice", "config:\n  system.timezone: UTC\n")
    result = _build(repo)

    assert result.exit_code != 0, result.output
    assert _flat(TIMEZONE_REFUSAL) in _flat(result.output)
    assert _tree(repo / BUILD_DIR_NAME) == previous


def test_person_off_the_roster_fails_the_build(tmp_path: Path) -> None:
    repo = _deployment(tmp_path, {"alcie": "skills: []\n"})
    result = _build(repo)
    assert result.exit_code != 0, result.output
    assert _flat(
        "users/alcie.yml: 'alcie' is not on the roster (modules.web_terminals.users); "
        "rename it to `users/alice.yml` or delete it."
    ) in _flat(result.output)
    assert not (repo / BUILD_DIR_NAME / "config.yml").exists()
