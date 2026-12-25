"""Every image carries the format stamps, and no facility tree only another host builds.

A container starts with the upgrade gate, over a copy of the repository that
holds neither ``.git`` nor ``.env.variant``. Without its stamp a tree reads as
the oldest format, and without ``.git`` a tree of another repository reads as
this one's. So the staged tree keeps the stamps whatever the ignore files say,
and leaves out each tree the gate only warns about on this host.
"""

from __future__ import annotations

import shutil
from importlib import resources
from pathlib import Path

import pytest

from osprey.cli.build_cmd import (
    _excluding_pattern,
    _image_build_inputs,
    _image_left_out_trees,
    _image_machine_input,
    _prune_ignored_entries,
    _read_ignore_patterns,
    _stage_source_zone,
    _write_image_context_dockerignore,
)
from osprey.upgrade.gate import UpgradeRefused, refuse_pending_upgrade
from osprey.upgrade.stamp import DEPLOYMENT_STAMP, current_deployment_format
from osprey.utils.workspace import IMAGE_DIR_NAME, PROFILE_FILENAME
from osprey_connectors.errors import BuildProfileError
from osprey_connectors.workspace import BUILD_DIR_NAME
from osprey_facility.format_stamp import FORMAT_STAMP_NAME, current_facility_format
from tests._builds import BuiltProject, copy_build, run_build
from tests.fixtures.machine_repository import git_init
from tests.upgrade.stamp_files import write_deployment_stamp_text, write_facility_stamp_text

FACILITY_STAMP = f"facility/{FORMAT_STAMP_NAME}"


def _write(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def _tree(root: Path, *, current: bool) -> Path:
    """A facility tree, stamped ``current`` or with work for the first facility entry."""
    _write(root / "identity.yaml", "code: M\n")
    if current:
        write_facility_stamp_text(root, f"facility: {current_facility_format()}\n")
    else:
        _write(root / "classes.yaml", "classes: {}\n")
    return root


def _overlay(deployment: Path, machine: str) -> None:
    _write(deployment / "profiles" / "lab.yml", f"machine: {machine}\n")


def _select(deployment: Path) -> None:
    _write(deployment / ".env.variant", "OSPREY_PROFILE_VARIANT=lab\n")


@pytest.fixture
def deployment(tmp_path: Path) -> Path:
    """A deployment in its own git repository, current in both rows."""
    root = tmp_path / "deploy"
    _tree(root / "facility", current=True)
    _write(root / PROFILE_FILENAME, "name: demo\n")
    write_deployment_stamp_text(root, f"deployment: {current_deployment_format()}\n")
    _write(root / ".osprey" / "other.txt", "bookkeeping\n")
    git_init(root)
    return root.resolve()


def staged_image(deployment: Path, parent: Path, *, project_ignore: str = "") -> Path:
    """The tree an image of *deployment* receives, at ``parent/image``, outside any git repository.

    Staged and pruned as ``osprey build`` does, around a render that holds the
    ignore file alone: the shipped one followed by *project_ignore*, the lines
    an ``ops/project/.dockerignore`` adds.
    """
    image = parent / "image"
    shipped = resources.files("osprey").joinpath("templates/project/dockerignore").read_text()
    _write(image / BUILD_DIR_NAME / ".dockerignore", shipped + project_ignore)
    _stage_source_zone(
        deployment,
        image,
        build_inputs=_image_build_inputs(deployment),
        machine=_image_machine_input(deployment),
        left_out=_image_left_out_trees(deployment),
    )
    _prune_ignored_entries(image, _write_image_context_dockerignore(image))
    assert not list(image.rglob(".git"))
    assert not (image / ".env.variant").exists()
    return image


def _passes_in_silence(root: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """The gate lets *root* pass and says nothing; a lost stamp shows at least as notices."""
    capsys.readouterr()
    refuse_pending_upgrade(root)
    said = capsys.readouterr()
    assert said.out + said.err == ""


def _assert_same_file(image: Path, deployment: Path, relative: str) -> None:
    assert (image / relative).read_bytes() == (deployment / relative).read_bytes(), relative


# --- the stamps ----------------------------------------------------------------------------


@pytest.mark.parametrize(
    "ignore",
    [
        "",
        ".osprey\n",
        ".osprey/\n",
        ".osprey/*\n",
        "**/.osprey\n",
        ".*\n",
        "**/.*\n",
        "**/.osprey-format\n",
        "**/.osprey*\n!.osprey/other.txt\n",
        f"{DEPLOYMENT_STAMP}\n{FACILITY_STAMP}\n",
    ],
)
def test_the_repos_dockerignore_never_takes_a_stamp_out_of_the_image(
    deployment: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str], ignore: str
) -> None:
    _write(deployment / ".dockerignore", ignore)

    image = staged_image(deployment, tmp_path)

    _assert_same_file(image, deployment, DEPLOYMENT_STAMP)
    _assert_same_file(image, deployment, FACILITY_STAMP)
    _passes_in_silence(image, capsys)


def test_an_excluded_osprey_directory_gives_up_everything_but_its_stamp(
    deployment: Path, tmp_path: Path
) -> None:
    _write(deployment / ".dockerignore", ".osprey\n")

    image = staged_image(deployment, tmp_path)

    assert [path.name for path in (image / ".osprey").iterdir()] == ["format"]


@pytest.mark.parametrize("pattern", ["facility", "facility/identity.yaml", "**/*.yaml"])
def test_a_pattern_naming_a_build_input_is_still_refused(
    deployment: Path, tmp_path: Path, pattern: str
) -> None:
    _write(deployment / ".dockerignore", f"{pattern}\n")

    with pytest.raises(BuildProfileError, match="narrow the pattern"):
        staged_image(deployment, tmp_path)


def test_each_tree_the_image_holds_keeps_its_own_stamp(
    deployment: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A tree of this repository that an overlay names, also where only a link names it."""
    _tree(deployment / "trees" / "b", current=True)
    (deployment / "machines").mkdir()
    (deployment / "machines" / "b").symlink_to("../trees/b")
    _overlay(deployment, "machines/b")
    _write(deployment / ".dockerignore", "**/.osprey*\n")

    image = staged_image(deployment, tmp_path)

    for tree in ("trees/b", "machines/b"):
        _assert_same_file(image, deployment, f"{tree}/{FORMAT_STAMP_NAME}")
    _passes_in_silence(image, capsys)


@pytest.mark.parametrize("ignore", ["machines/c\n", "machines/c\n!docs/keep.md\n"])
def test_an_excluded_tree_leaves_no_lone_stamp(
    deployment: Path, tmp_path: Path, ignore: str
) -> None:
    _tree(deployment / "machines" / "c", current=True)
    _overlay(deployment, "machines/c")
    _write(deployment / ".dockerignore", ignore)

    assert not (staged_image(deployment, tmp_path) / "machines" / "c").exists()


@pytest.mark.parametrize("pattern", [".osprey", ".osprey/", ".osprey-format", ".o*", ".osprey*"])
def test_the_generated_ignore_file_never_takes_a_stamp_out_of_the_image(
    deployment: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str], pattern: str
) -> None:
    """Neither from the staged tree nor when docker reads the file over it."""
    image = staged_image(deployment, tmp_path, project_ignore=f"\n{pattern}\n")

    patterns = _read_ignore_patterns((image / ".dockerignore").read_text(encoding="utf-8"))
    for stamp in (DEPLOYMENT_STAMP, FACILITY_STAMP):
        _assert_same_file(image, deployment, stamp)
        assert _excluding_pattern(stamp, patterns) is None, stamp
    _passes_in_silence(image, capsys)


@pytest.mark.parametrize("lines", ["private/\n!config.yml", "!config.yml\nprivate/"])
@pytest.mark.parametrize("folder", ["private", "docs/private"])
def test_an_excluded_directory_gives_nothing_back(
    deployment: Path, tmp_path: Path, folder: str, lines: str
) -> None:
    """The build spells ``!config.yml`` for every depth; the facility wrote it for the root."""
    _write(deployment / folder / "config.yml", "password: secret\n")
    _write(deployment / folder / "deep" / "config.yml", "password: secret\n")

    image = staged_image(deployment, tmp_path, project_ignore=f"\n{lines}\n")

    assert not (image / folder).exists()


@pytest.mark.parametrize("keep", ["other.txt", "format", "*"])
def test_an_excluded_osprey_directory_gives_back_its_stamp_alone(
    deployment: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str], keep: str
) -> None:
    image = staged_image(deployment, tmp_path, project_ignore=f"\n.osprey/\n!.osprey/{keep}\n")

    assert [path.name for path in (image / ".osprey").iterdir()] == ["format"]
    _passes_in_silence(image, capsys)


@pytest.mark.parametrize("lines", ["machines/\n!*.yaml", "machines/\n!c\n.osprey-format"])
def test_a_tree_the_generated_ignore_file_excludes_goes_whole(
    deployment: Path, tmp_path: Path, lines: str
) -> None:
    """Neither its files without their stamp, nor its stamp without them."""
    _tree(deployment / "machines" / "c", current=True)

    image = staged_image(deployment, tmp_path, project_ignore=f"\n{lines}\n")

    assert not (image / "machines").exists()


def test_the_generated_ignore_file_names_no_stamp_nothing_removes(
    deployment: Path, tmp_path: Path
) -> None:
    text = (staged_image(deployment, tmp_path) / ".dockerignore").read_text(encoding="utf-8")

    assert DEPLOYMENT_STAMP not in text and FORMAT_STAMP_NAME not in text


# --- the trees only another host builds ------------------------------------------------------


def test_a_tree_mounted_as_its_own_repository_is_left_out(
    deployment: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    mount = deployment / "machines" / "older"
    _tree(mount / "facility", current=False)
    _write(mount / "README.md", "the machine\n")
    git_init(mount)
    _overlay(deployment, "machines/older/facility")
    # Where git answers, the gate warns and goes on; without it the same files are refused.
    refuse_pending_upgrade(deployment)
    bare = tmp_path / "bare"
    shutil.copytree(deployment, bare, ignore=shutil.ignore_patterns(".git"))
    with pytest.raises(UpgradeRefused):
        refuse_pending_upgrade(bare)

    image = staged_image(deployment, tmp_path)

    assert not (image / "machines" / "older" / "facility").exists()
    assert (image / "machines" / "older" / "README.md").is_file()
    assert (image / "profiles" / "lab.yml").is_file()
    _passes_in_silence(image, capsys)


@pytest.mark.parametrize("link", ["machines/b", "b"])
def test_a_tree_outside_the_deployment_is_left_out_where_its_link_stands(
    deployment: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str], link: str
) -> None:
    outside = _tree(tmp_path / "machine", current=False)
    git_init(outside)
    (deployment / link).parent.mkdir(exist_ok=True)
    (deployment / link).symlink_to(outside)
    _overlay(deployment, link)

    image = staged_image(deployment, tmp_path)

    assert not (image / link).exists()
    _passes_in_silence(image, capsys)


def test_a_tree_holding_a_base_of_the_profile_keeps_that_base_alone(
    deployment: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Also under a second name, which is the one ``extends:`` spells."""
    shared = _tree(deployment / "shared", current=False)
    _write(shared / "bases" / "site.yml", "name: site\n")
    _write(shared / "bases" / "other.yml", "name: other\n")
    write_facility_stamp_text(shared, "facility: 1\n")
    git_init(shared)
    (deployment / "lnk").symlink_to("shared")
    _write(deployment / PROFILE_FILENAME, "extends: lnk/bases/site.yml\nname: demo\n")
    _overlay(deployment, "shared")

    image = staged_image(deployment, tmp_path)

    for name in ("shared", "lnk"):
        held = [path for path in (image / name).rglob("*") if path.is_file()]
        assert held == [image / name / "bases" / "site.yml"]
    assert _image_build_inputs(image)
    _passes_in_silence(image, capsys)


def test_a_tree_holding_the_profiles_own_machine_keeps_it_whole(
    deployment: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The machine root travels with its stamp, and with what its links reach elsewhere."""
    outer = _tree(deployment / "machines" / "older", current=False)
    git_init(outer)
    inner = _tree(outer / "ring", current=True)
    _write(deployment / "decks" / "lattice.yaml", "lattice: {}\n")
    (inner / "decks").symlink_to("../../../decks")
    _write(deployment / PROFILE_FILENAME, "name: demo\nmachine: machines/older/ring\n")
    _overlay(deployment, "machines/older")

    image = staged_image(deployment, tmp_path)

    kept = image / "machines" / "older"
    assert [path.name for path in kept.iterdir()] == ["ring"]
    assert (kept / "ring" / "decks" / "lattice.yaml").is_file()
    _assert_same_file(image, deployment, f"machines/older/ring/{FORMAT_STAMP_NAME}")
    _passes_in_silence(image, capsys)


def test_a_link_inside_a_build_input_keeps_what_it_reaches(
    deployment: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    older = _tree(deployment / "machines" / "older", current=False)
    git_init(older)
    (deployment / "facility" / "imported").symlink_to("../machines/older")
    _overlay(deployment, "machines/older")

    image = staged_image(deployment, tmp_path)

    assert (image / "facility" / "imported" / "classes.yaml").is_file()
    assert not (image / "machines" / "older").exists()
    _passes_in_silence(image, capsys)


def test_the_tree_of_the_overlay_this_host_builds_travels(
    deployment: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    mount = _tree(deployment / "machines" / "lab", current=True)
    git_init(mount)
    _overlay(deployment, "machines/lab")
    _select(deployment)

    image = staged_image(deployment, tmp_path)

    _assert_same_file(image, deployment, f"machines/lab/{FORMAT_STAMP_NAME}")
    _passes_in_silence(image, capsys)


# --- a real build ----------------------------------------------------------------------------


@pytest.mark.slow
def test_every_context_of_a_build_carries_the_stamps_and_passes_the_gate(
    tmp_path: Path, built_demo: BuiltProject
) -> None:
    repo = copy_build(built_demo.repo, tmp_path)
    older = _tree(repo / "machines" / "older", current=False)
    git_init(older)
    _overlay(repo, "machines/older")
    _write(repo / ".dockerignore", ".osprey\n**/.osprey-format\n")
    shipped = resources.files("osprey").joinpath("templates/project/dockerignore").read_text()
    _write(repo / "ops" / "project" / ".dockerignore", f"{shipped}\n.osprey*\n")

    built = run_build(repo)

    assert built.exit_code == 0, built.output
    contexts = sorted(path for path in (repo / BUILD_DIR_NAME / IMAGE_DIR_NAME).iterdir())
    assert contexts, built.output
    for context in contexts:
        _assert_same_file(context, repo, DEPLOYMENT_STAMP)
        _assert_same_file(context, repo, FACILITY_STAMP)
        assert not (context / "machines" / "older").exists(), context
        container = tmp_path / "container" / context.name
        shutil.copytree(context, container)
        refuse_pending_upgrade(container)
