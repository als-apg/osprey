"""``check_drift`` refuses a render made before the login vocabulary.

A profile spelled with the retired roster keys hashes identically to its
``tier`` rewrite, so the fingerprint alone would call a render from an older
release clean while its ``config.yml`` still says the old words. The stamped
``creation.osprey_version`` is what tells the two apart: a render from a
release older than the vocabulary release
(:data:`~osprey.deployment.staleness.LOGIN_VOCABULARY_RELEASE`) is refused
with a sentence naming that release and the remedy.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from packaging.version import Version

from osprey import repo_layout
from osprey.deployment import staleness
from osprey.deployment.staleness import LOGIN_VOCABULARY_RELEASE, DriftState
from osprey_facility import source_tree

PROFILE_YAML = """\
name: Exemplar
provider: anthropic
"""

PRE_VOCABULARY = "2026.6.2"
POST_VOCABULARY = "2099.1.1"


def _write(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def _write_manifest(repo: Path, **creation: object) -> Path:
    """Stamp a build manifest carrying the CURRENT profile fingerprint."""
    from osprey.cli.templates.manifest import get_framework_release_version

    fingerprint = staleness.profile_fingerprint(repo / "profile.yml")
    assert fingerprint is not None, "fixture profile must resolve"
    block: dict[str, object] = {
        "osprey_version": get_framework_release_version(),
        "template": "hello-world",
        "preset_hash": fingerprint.profile_hash,
        staleness.KEY_DIGESTS_MANIFEST_KEY: fingerprint.key_digests,
    }
    block.update(creation)
    manifest = staleness.build_manifest_path(repo)
    _write(
        manifest,
        json.dumps({"schema_version": "1.2.0", "creation": block, "build_args": {}}),
    )
    return manifest


@pytest.fixture
def repo(tmp_path):
    root = tmp_path / "exemplar"
    _write(root / "profile.yml", PROFILE_YAML)
    _write(root / "data" / "channel_databases" / "als.json", '{"channels": []}\n')
    _write(root / "build" / "config.yml", "project: exemplar\nprotected_paths: []\n")
    _write_manifest(root)
    return root


def test_the_vocabulary_release_is_pinned():
    """Raising it would refuse renders by releases that already speak the vocabulary."""
    assert LOGIN_VOCABULARY_RELEASE == "2026.10.0"


def test_fixture_stamps_bracket_the_vocabulary_release():
    floor = Version(LOGIN_VOCABULARY_RELEASE)
    assert Version(PRE_VOCABULARY) < floor <= Version(POST_VOCABULARY)


def test_render_before_the_vocabulary_release_is_refused(repo):
    """Same fingerprint, older release: refused, not CLEAN."""
    _write_manifest(repo, osprey_version=PRE_VOCABULARY)

    report = staleness.check_drift(repo)

    assert report.refuses
    assert report.state is DriftState.UNRESOLVABLE
    assert report.message == (
        f"rendered by osprey {PRE_VOCABULARY} before the login vocabulary; run osprey build"
    )
    assert "--as-built" in report.remedy


def test_refusal_wins_over_a_matching_fingerprint(repo):
    """The old-spelled profile hashes like its rewrite — the hash must not decide."""
    _write_manifest(repo, osprey_version=PRE_VOCABULARY)

    report = staleness.check_drift(repo)

    assert report.stamped_hash == staleness.profile_fingerprint(repo / "profile.yml").profile_hash
    assert report.state is not DriftState.CLEAN


def test_refusal_also_covers_a_drifted_profile(repo):
    _write_manifest(repo, osprey_version=PRE_VOCABULARY)
    _write(repo / "profile.yml", PROFILE_YAML.replace("anthropic", "cborg"))

    report = staleness.check_drift(repo)

    assert report.refuses
    assert "before the login vocabulary" in report.message


def test_the_floor_itself_is_not_refused(repo):
    _write_manifest(repo, osprey_version=LOGIN_VOCABULARY_RELEASE)

    report = staleness.check_drift(repo)

    assert report.state is DriftState.CLEAN


def test_a_later_release_is_clean_with_a_skew_warning(repo):
    _write_manifest(repo, osprey_version=POST_VOCABULARY)

    report = staleness.check_drift(repo)

    assert report.state is DriftState.CLEAN
    assert report.version_skew is not None


def test_the_installed_lineage_counts_as_the_floor(repo, monkeypatch):
    """Between releases the lineage sits behind the floor it already honours.

    A render made by this very checkout stamps its lineage; refusing it would
    make every fresh build unstartable until the release is tagged.
    """
    monkeypatch.setattr(staleness, "_installed_version", lambda: PRE_VOCABULARY)
    _write_manifest(repo, osprey_version=PRE_VOCABULARY)

    report = staleness.check_drift(repo)

    assert report.state is DriftState.CLEAN
    assert report.version_skew is None


def test_a_fresh_build_from_this_checkout_is_clean(repo):
    assert staleness.check_drift(repo).state is DriftState.CLEAN


@pytest.mark.parametrize("stamp", ["unknown", "", "not-a-version", None, 7])
def test_an_uncomparable_stamp_is_not_judged_too_old(repo, stamp):
    """ "Cannot compare" must never read as "too old"; check_drift never raises."""
    _write_manifest(repo, osprey_version=stamp)

    report = staleness.check_drift(repo)

    assert "before the login vocabulary" not in report.message
    assert report.state is DriftState.CLEAN


def test_a_knowledge_page_written_after_the_build_is_drift_until_the_next_build(repo):
    """The facility tree is a build input whatever the profile states, its
    knowledge bundle included: a page written there after the render is a
    refusal that names the tree, and the next build's stamp clears it."""
    facility = repo_layout.entry("facility").path
    _write(repo / facility / source_tree.path("knowledge") / "draft.md", "# Draft\n")

    report = staleness.check_drift(repo)

    assert report.state is DriftState.DRIFT
    assert report.changed_keys == (f"{facility}/",)

    _write_manifest(repo)

    assert staleness.check_drift(repo).state is DriftState.CLEAN


def test_no_build_still_reads_as_no_build(tmp_path):
    assert staleness.check_drift(tmp_path).state is DriftState.NO_BUILD


# ── Per-input digests ────────────────────────────────────────────────


def test_every_folded_input_has_its_own_digest(tmp_path):
    """The drift digests name exactly the inputs the enumeration lists."""
    from osprey.cli.build_profile_document import _read_profile_document
    from osprey.cli.build_profile_merge import (
        ProfileInputRole,
        profile_inputs,
        resolve_profile_document,
    )
    from osprey.cli.variant_selection import VARIANT_SETTING_FILENAME, VARIANT_SETTING_KEY

    repo = tmp_path / "facility"
    _write(repo / "data" / "channels.json", "{}\n")
    _write(repo / "rules" / "safety.md", "rule\n")
    _write(repo / "triggers.yml", "triggers: []\n")
    _write(repo / "tiers" / "readonly.yml", "name: readonly\n")
    _write(repo / "apps" / "logbook.yml", "name: logbook\n")
    _write(repo / "profiles" / "teststand.yml", "# teststand\n")
    _write(repo / VARIANT_SETTING_FILENAME, f"{VARIANT_SETTING_KEY}=teststand\n")
    profile = _write(repo / "profile.yml", PROFILE_YAML + "dispatch:\n  triggers: triggers.yml\n")

    fingerprint = staleness.profile_fingerprint(profile)
    document = resolve_profile_document(_read_profile_document(profile), profile, warn=False)

    assert fingerprint is not None
    named = {
        key
        for key in fingerprint.key_digests
        if key.startswith(staleness.MATERIAL_PREFIX) and key != staleness.MATERIAL_KEY
    }
    assert named == {
        staleness.MATERIAL_PREFIX + entry.key
        for entry in profile_inputs(document)
        if entry.role is not ProfileInputRole.DOCUMENT
    }


# ── The engine declaration ───────────────────────────────────────────


def _declare(repo: Path) -> Path:
    """Declare a path package and a wheel in *repo*'s facility tree; the tree."""
    facility = repo / repo_layout.entry("facility").path
    _write(
        facility / "simulation" / "engines.yaml",
        "packages:\n  - path: engines/foo\n  - wheel: wheels/bar-0.1.0-py3-none-any.whl\n",
    )
    _write(facility / "engines" / "foo" / "pyproject.toml", "[project]\nname = 'foo'\n")
    _write(facility / "engines" / "foo" / "foo.py", "X = 1\n")
    _write(facility / "wheels" / "bar-0.1.0-py3-none-any.whl", "wheel\n")
    return facility


def test_an_unchanged_declaration_is_clean(repo):
    _declare(repo)
    _write_manifest(repo)

    assert staleness.check_drift(repo).state is DriftState.CLEAN


def test_editing_a_declared_source_names_only_that_engine_package(repo):
    facility = _declare(repo)
    _write_manifest(repo)

    _write(facility / "engines" / "foo" / "foo.py", "X = 2\n")
    report = staleness.check_drift(repo)

    assert report.state is DriftState.DRIFT
    assert report.changed_keys == ("engine package engines/foo",)


def test_editing_the_declaration_names_the_engine_declaration(repo):
    facility = _declare(repo)
    _write_manifest(repo)

    _write(
        facility / "simulation" / "engines.yaml",
        "packages:\n  - path: engines/foo\n  - wheel: wheels/bar-0.1.0-py3-none-any.whl\n"
        "  - requirement: baz==1.0\n",
    )
    report = staleness.check_drift(repo)

    assert report.state is DriftState.DRIFT
    assert report.changed_keys == ("the engine declaration (simulation/engines.yaml)",)


def test_adding_a_declaration_names_it_and_the_packages_it_brings(repo):
    _write_manifest(repo)
    facility = repo_layout.entry("facility").path

    _declare(repo)
    report = staleness.check_drift(repo)

    assert report.state is DriftState.DRIFT
    assert set(report.changed_keys) == {
        f"{facility}/",
        "engine package engines/foo",
        "engine package wheels/bar-0.1.0-py3-none-any.whl",
        "the engine declaration (simulation/engines.yaml)",
    }


def test_engine_inputs_are_digested_under_their_labels(repo):
    """Every other input keeps its key; an engine input's label names what it is."""
    from osprey.cli.build_profile_document import _read_profile_document
    from osprey.cli.build_profile_merge import (
        ProfileInputRole,
        profile_inputs,
        resolve_profile_document,
    )

    _declare(repo)
    profile = repo / "profile.yml"
    fingerprint = staleness.profile_fingerprint(profile)
    document = resolve_profile_document(_read_profile_document(profile), profile, warn=False)

    assert fingerprint is not None
    named = {
        key
        for key in fingerprint.key_digests
        if key.startswith(staleness.MATERIAL_PREFIX) and key != staleness.MATERIAL_KEY
    }
    assert named == {
        staleness.MATERIAL_PREFIX
        + (entry.label if entry.role is ProfileInputRole.ENGINE else entry.key)
        for entry in profile_inputs(document)
        if entry.role is not ProfileInputRole.DOCUMENT
    }
    assert {
        staleness.MATERIAL_PREFIX + "engine-declaration",
        staleness.MATERIAL_PREFIX + "engine:engines/foo",
        staleness.MATERIAL_PREFIX + "engine:wheels/bar-0.1.0-py3-none-any.whl",
    } <= named


# ── Person files ─────────────────────────────────────────────────────

PERSON_YAML = "config:\n  claude_code.effort: high\n"


def _deployment_with_tier(root: Path) -> Path:
    """A deployment with one access level; its ``profile.yml``."""
    _write(root / "tiers" / "readonly.yml", "name: readonly\n")
    return _write(root / "profile.yml", PROFILE_YAML)


def test_editing_a_person_file_is_drift_named_by_the_file(repo):
    _write(repo / "users" / "alice.yml", PERSON_YAML)
    _write_manifest(repo)
    assert staleness.check_drift(repo).state is DriftState.CLEAN

    _write(repo / "users" / "alice.yml", "config:\n  claude_code.effort: low\n")
    report = staleness.check_drift(repo)

    assert report.state is DriftState.DRIFT
    assert report.changed_keys == ("users/alice.yml",)


def test_adding_a_person_file_is_drift(repo):
    _write(repo / "users" / "bob.yml", PERSON_YAML)

    report = staleness.check_drift(repo)

    assert report.state is DriftState.DRIFT
    assert "users/bob.yml" in report.changed_keys


def test_a_person_file_moves_the_deployment_hash_and_no_tier_hash(tmp_path):
    from osprey.cli.build_profile_merge import compute_profile_hash

    profile = _deployment_with_tier(tmp_path / "facility")
    tier = profile.parent / "tiers" / "readonly.yml"
    profile_before = compute_profile_hash(profile)
    tier_before = compute_profile_hash(tier)
    assert profile_before is not None and tier_before is not None

    _write(profile.parent / "users" / "alice.yml", PERSON_YAML)

    assert compute_profile_hash(tier) == tier_before
    assert compute_profile_hash(profile) not in (None, profile_before)


def test_a_stray_file_under_users_still_hashes(tmp_path):
    """The hash never refuses; refusing a stray entry is the build's job."""
    from osprey.cli.build_profile_merge import compute_profile_hash

    profile = _deployment_with_tier(tmp_path / "facility")
    before = compute_profile_hash(profile)
    _write(profile.parent / "users" / "README.md", "# who is who\n")

    after = compute_profile_hash(profile)

    assert after is not None
    assert after != before


def test_dot_files_and_an_empty_users_directory_fold_nothing(tmp_path):
    from osprey.cli.build_profile_merge import compute_profile_hash

    profile = _deployment_with_tier(tmp_path / "facility")
    before = compute_profile_hash(profile)
    _write(profile.parent / "users" / ".DS_Store", "junk\n")

    assert compute_profile_hash(profile) == before


def test_person_inputs_are_listed_only_for_the_deployment_profile(tmp_path):
    from osprey.cli.build_profile_document import _read_profile_document
    from osprey.cli.build_profile_merge import (
        ProfileInputRole,
        profile_inputs,
        resolve_profile_document,
    )

    profile = _deployment_with_tier(tmp_path / "facility")
    _write(profile.parent / "users" / "bob.yml", PERSON_YAML)
    _write(profile.parent / "users" / "alice.yml", PERSON_YAML)
    tier = profile.parent / "tiers" / "readonly.yml"

    def people(path: Path) -> list[str]:
        document = resolve_profile_document(_read_profile_document(path), path, warn=False)
        return [
            entry.key for entry in profile_inputs(document) if entry.role is ProfileInputRole.PERSON
        ]

    assert people(profile) == ["users/alice.yml", "users/bob.yml"]
    assert people(tier) == []


def test_a_deployment_without_users_lists_no_person_input(tmp_path):
    from osprey.cli.build_profile_document import _read_profile_document
    from osprey.cli.build_profile_merge import (
        ProfileInputRole,
        profile_inputs,
        resolve_profile_document,
    )

    profile = _deployment_with_tier(tmp_path / "facility")
    document = resolve_profile_document(_read_profile_document(profile), profile, warn=False)

    assert not any(e.role is ProfileInputRole.PERSON for e in profile_inputs(document))


def test_no_image_keeps_the_person_files(tmp_path):
    """``users/`` never reaches an image through the shared input set."""
    from osprey.cli.build_cmd import _image_build_inputs

    profile = _deployment_with_tier(tmp_path / "facility")
    _write(profile.parent / "users" / "alice.yml", PERSON_YAML)

    kept = _image_build_inputs(profile.parent)

    assert Path("tiers/readonly.yml") in kept
    assert not any(path.parts[0] == "users" for path in kept)
