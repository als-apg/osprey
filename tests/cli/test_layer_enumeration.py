"""One listing of layer files, shared by the build, the hash and the fingerprint.

The build loop renders one project per layer file; the content hash folds
every layer file; the staleness fingerprint digests every layer file by name.
All three read :func:`~osprey.cli.profile_root.layer_files`, so an edit to any
login in ``tiers/`` moves the hash the deploy-side check reads, and nothing the
build renders goes unfingerprinted.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from osprey.cli import build_profile_merge
from osprey.cli.build_cmd import _layer_files
from osprey.cli.build_profile_merge import compute_profile_hash, layer_fold_label
from osprey.cli.profile_root import ProfileKind, layer_files, resolve_profile_root
from osprey.deployment.staleness import MATERIAL_PREFIX, profile_fingerprint
from osprey.deployment.web_terminals.render_naming import RENDER_KIND_TIER
from osprey.utils.workspace import (
    APPS_DIRNAME,
    LAYER_DIR_KINDS,
    LAYER_DIRNAMES,
    TIERS_DIRNAME,
    layer_dir_kind,
)
from osprey_connectors.errors import BuildProfileError
from tests._former_root_layout import FORMER_LOGIN_DIR


def _repo(tmp_path: Path, *layers: str) -> Path:
    """A tiny repo: ``profile.yml`` plus one file per relative layer path."""
    root = tmp_path / "my-profile"
    root.mkdir(parents=True)
    (root / "profile.yml").write_text("name: my-profile\n")
    for layer in layers:
        file = root / layer
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text(f"name: {file.stem}\n")
    return root.resolve()


# ── The helper ──────────────────────────────────────────────────────────────


def test_layer_dirnames_name_every_layer_directory() -> None:
    assert LAYER_DIRNAMES == tuple(LAYER_DIR_KINDS) == (TIERS_DIRNAME,)
    assert APPS_DIRNAME not in LAYER_DIRNAMES


def test_every_layer_directory_is_read_as_a_known_kind() -> None:
    assert {layer_dir_kind(d) for d in LAYER_DIRNAMES} == set(LAYER_DIR_KINDS.values())
    assert layer_dir_kind("profiles") is None


def test_the_render_kind_is_the_one_layer_kind_word() -> None:
    assert {RENDER_KIND_TIER} == set(LAYER_DIR_KINDS.values())


def test_fold_label_refuses_a_path_outside_a_layer_directory(tmp_path: Path) -> None:
    root = _repo(tmp_path, "tiers/readonly.yml")

    assert layer_fold_label(root / "tiers" / "readonly.yml") == "tier"
    with pytest.raises(KeyError):
        layer_fold_label(root / "profile.yml")


def test_a_former_login_directory_is_no_layer_directory(tmp_path: Path) -> None:
    """Its files are no logins: the build lists none, and the login anchors nowhere above it."""
    root = _repo(tmp_path, f"{FORMER_LOGIN_DIR}/operator.yml")

    assert layer_dir_kind(FORMER_LOGIN_DIR) is None
    assert layer_files(root) == _layer_files(root) == []
    assert resolve_profile_root(root / FORMER_LOGIN_DIR / "operator.yml") == (
        root / FORMER_LOGIN_DIR,
        ProfileKind.ROOT,
    )


def test_layer_files_lists_kind_and_path_for_every_layer(tmp_path: Path) -> None:
    root = _repo(
        tmp_path,
        "tiers/readwrite.yml",
        "tiers/admin.yml",
        "apps/logbook/app.yml",
    )

    assert layer_files(root) == [
        (ProfileKind.TIER, root / "tiers" / "admin.yml"),
        (ProfileKind.TIER, root / "tiers" / "readwrite.yml"),
    ]


def test_layer_files_skips_dotfiles_and_nested_trees(tmp_path: Path) -> None:
    root = _repo(tmp_path, "tiers/logbook.yml", "tiers/nested/deep.yml")
    (root / "tiers" / ".DS_Store").write_text("")

    assert layer_files(root) == [(ProfileKind.TIER, root / "tiers" / "logbook.yml")]


def test_layer_files_has_no_suffix_filter(tmp_path: Path) -> None:
    root = _repo(tmp_path, "tiers/readonly.yaml", "tiers/notes.txt")

    assert [path.name for _, path in layer_files(root)] == ["notes.txt", "readonly.yaml"]


def test_layer_files_is_empty_without_layer_directories(tmp_path: Path) -> None:
    assert layer_files(_repo(tmp_path)) == []


# ── Build loop and hash fold agree ──────────────────────────────────────────


def _folded_layers(monkeypatch: pytest.MonkeyPatch, root: Path) -> list[Path]:
    """The layer files the content-hash fold read, in fold order."""
    seen: list[Path] = []
    real = build_profile_merge._fold_source_tree

    def spy(digest, label, source, **kwargs):
        if Path(source).parent.name in LAYER_DIRNAMES:
            seen.append(source)
        return real(digest, label, source, **kwargs)

    monkeypatch.setattr(build_profile_merge, "_fold_source_tree", spy)
    assert compute_profile_hash(root / "profile.yml") is not None
    return seen


def test_build_loop_and_hash_fold_see_the_same_set(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _repo(
        tmp_path,
        "tiers/readonly.yml",
        "tiers/readwrite.yml",
        "tiers/logbook.yml",
        "tiers/knowledge.yml",
    )

    built = [path for _, path in _layer_files(root)]

    assert built == _folded_layers(monkeypatch, root)
    assert len(built) == 4


def test_build_loop_refuses_two_layers_of_one_name(tmp_path: Path) -> None:
    root = _repo(tmp_path, "tiers/readonly.yml", "tiers/readonly.yaml")

    with pytest.raises(BuildProfileError, match="share the name 'readonly'"):
        _layer_files(root)


def test_build_loop_refuses_a_symlinked_layer_from_another_repo(tmp_path: Path) -> None:
    other = _repo(tmp_path / "other", "tiers/logbook.yml")
    root = _repo(tmp_path / "mine")
    (root / "tiers").mkdir()
    (root / "tiers" / "logbook.yml").symlink_to(other / "tiers" / "logbook.yml")

    with pytest.raises(BuildProfileError, match="not a layer over this repo"):
        _layer_files(root)


# ── An edit to one layer moves the hash and the fingerprint ─────────────────


@pytest.mark.parametrize(
    "layer",
    [
        "tiers/logbook.yml",
        "tiers/readonly.yml",
    ],
)
def test_editing_one_layer_moves_hash_and_fingerprint(tmp_path: Path, layer: str) -> None:
    root = _repo(
        tmp_path,
        "tiers/logbook.yml",
        "tiers/readonly.yml",
    )
    profile = root / "profile.yml"

    before_hash = compute_profile_hash(profile)
    before = profile_fingerprint(profile)
    assert before is not None and before_hash == before.profile_hash

    (root / layer).write_text("name: edited\ndescription: changed\n")

    after = profile_fingerprint(profile)
    assert after is not None
    assert compute_profile_hash(profile) != before_hash
    assert after.profile_hash != before.profile_hash

    key = f"{MATERIAL_PREFIX}{layer}"
    assert key in before.key_digests
    assert after.key_digests[key] != before.key_digests[key]
    # Only the edited file's own digest moved among the layer digests.
    others = [
        k
        for k in before.key_digests
        if k.startswith(MATERIAL_PREFIX) and k != key and "/" in k.removeprefix(MATERIAL_PREFIX)
    ]
    for other in others:
        if other.removeprefix(MATERIAL_PREFIX).split("/", 1)[0] in LAYER_DIRNAMES:
            assert after.key_digests[other] == before.key_digests[other]


def test_fingerprint_digests_one_key_per_layer_file(tmp_path: Path) -> None:
    root = _repo(
        tmp_path,
        "tiers/logbook.yml",
        "tiers/readonly.yml",
    )

    fingerprint = profile_fingerprint(root / "profile.yml")

    assert fingerprint is not None
    layer_keys = sorted(
        key.removeprefix(MATERIAL_PREFIX)
        for key in fingerprint.key_digests
        if key.removeprefix(MATERIAL_PREFIX).split("/", 1)[0] in LAYER_DIRNAMES
    )
    assert layer_keys == sorted(f"{path.parent.name}/{path.name}" for _, path in layer_files(root))


def test_adding_a_login_moves_the_hash(tmp_path: Path) -> None:
    root = _repo(tmp_path)
    before = compute_profile_hash(root / "profile.yml")

    (root / "tiers").mkdir()
    (root / "tiers" / "logbook.yml").write_text("name: logbook\n")

    assert compute_profile_hash(root / "profile.yml") != before
