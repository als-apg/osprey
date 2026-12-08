"""A person file resolves as one more layer over its access level's render.

The person's ``config:`` leaves win over the access level and the deployment,
whatever spelling either side uses; ``skills:`` only adds. The merge happens
inside the login render, before the seal, so the access level's guards are
still in force afterwards, and every leaf and field the person sets is sourced
to ``users/<name>.yml``. A resolution with no person is the one it always was.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest
import yaml

from osprey.cli.build_profile_emit import effective_config_subtree
from osprey.cli.build_profile_load import load_person_document
from osprey.cli.build_profile_merge import render_document, resolve_profile_document
from osprey.cli.build_profile_resolve import resolve_build_document
from osprey.cli.build_sources import ConfigProvenance
from osprey_connectors.errors import BuildProfileError

_FIXTURE = Path(__file__).parent / "fixtures" / "person_layer"

_ROOT = {
    "name": "Facility",
    "skills": ["diagnose", "session-report"],
    "config": {
        "modules.web_terminals.enabled": True,
        "web.theme": "plain",
        "web.font": "mono",
    },
}


def _write_yaml(path: Path, document: dict) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(document, sort_keys=False), encoding="utf-8")
    return path


def _repo(tmp_path: Path, tier: dict, person: dict | None = None, root: dict | None = None):
    """A deployment with ``tiers/ops.yml`` and, optionally, ``users/alice.yml``."""
    repo = tmp_path / "repo"
    _write_yaml(repo / "profile.yml", root if root is not None else _ROOT)
    tier_path = _write_yaml(repo / "tiers" / "ops.yml", tier)
    person_path = None if person is None else _write_yaml(repo / "users" / "alice.yml", person)
    return tier_path, person_path


def _resolve(tier_path: Path, person_path: Path | None = None, provenance=None):
    raw = yaml.safe_load(tier_path.read_text(encoding="utf-8"))
    person = None if person_path is None else load_person_document(person_path)
    return resolve_profile_document(
        raw, tier_path, warn=False, person=person, provenance=provenance
    )


def _deployment(tmp_path: Path, person: dict | None = None) -> Path:
    """A copy of the person-layer fixture, with ``users/alice.yml`` when given."""
    root = tmp_path / "deployment"
    shutil.copytree(_FIXTURE, root)
    if person is not None:
        _write_yaml(root / "users" / "alice.yml", person)
    return root


# ── the merge ────────────────────────────────────────────────────────────────


def test_person_config_wins_over_the_access_level_and_the_deployment(tmp_path: Path) -> None:
    tier_path, person_path = _repo(
        tmp_path,
        {"name": "Ops", "config": {"web.theme": "retro"}},
        {"config": {"web.theme": "dark", "web.font": "serif"}},
    )

    config = _resolve(tier_path, person_path).raw["config"]

    assert effective_config_subtree(config, ("web",)) == {"theme": "dark", "font": "serif"}


def test_person_nested_spelling_wins_over_a_dotted_tier_key(tmp_path: Path) -> None:
    tier_path, person_path = _repo(
        tmp_path,
        {"name": "Ops", "config": {"web.theme": "retro"}},
        {"config": {"web": {"theme": "dark"}}},
    )

    config = _resolve(tier_path, person_path).raw["config"]

    assert effective_config_subtree(config, ("web",))["theme"] == "dark"
    assert effective_config_subtree(config, ("web",))["font"] == "mono"


def test_person_dotted_spelling_wins_over_a_nested_tier_key(tmp_path: Path) -> None:
    tier_path, person_path = _repo(
        tmp_path,
        {"name": "Ops", "config": {"web": {"theme": "retro", "size": 12}}},
        {"config": {"web.theme": "dark"}},
    )

    config = _resolve(tier_path, person_path).raw["config"]

    assert effective_config_subtree(config, ("web",)) == {
        "theme": "dark",
        "font": "mono",
        "size": 12,
    }


def test_person_skills_add_to_the_access_level_and_never_take_away(tmp_path: Path) -> None:
    tier_path, person_path = _repo(
        tmp_path,
        {"name": "Ops", "skills": ["write-check"]},
        {"skills": ["session-report", "my-notes"]},
    )

    skills = _resolve(tier_path, person_path).raw["skills"]

    assert skills == ["diagnose", "session-report", "write-check", "my-notes"]


def test_an_empty_person_file_changes_nothing(tmp_path: Path) -> None:
    tier_path, person_path = _repo(
        tmp_path, {"name": "Ops", "config": {"web.theme": "retro"}}, {"config": None}
    )

    with_person = _resolve(tier_path, person_path)
    without = _resolve(tier_path)

    assert json.dumps(with_person.raw, default=str) == json.dumps(without.raw, default=str)


# ── provenance ───────────────────────────────────────────────────────────────


def test_provenance_names_the_person_file_for_what_it_sets(tmp_path: Path) -> None:
    tier_path, person_path = _repo(
        tmp_path,
        {"name": "Ops", "config": {"web.theme": "retro"}},
        {"skills": ["my-notes"], "config": {"web.theme": "dark"}},
    )
    provenance = ConfigProvenance(root=tmp_path / "repo")

    _resolve(tier_path, person_path, provenance=provenance)

    assert provenance.sources("web.theme") == ["users/alice.yml:4"]
    assert provenance.field_source("skills") == "users/alice.yml:1"
    assert provenance.sources("web.font") == ["profile.yml:8"]


# ── the seal and the attachment ──────────────────────────────────────────────


def test_the_seal_is_applied_after_the_person(tmp_path: Path) -> None:
    tier_path, person_path = _repo(tmp_path, {"name": "Ops"}, {"config": {"web.theme": "dark"}})

    with_person = _resolve(tier_path, person_path)
    without = _resolve(tier_path)

    assert with_person.seal == without.seal
    assert with_person.is_layer and with_person.root_dir == without.root_dir
    expected = dict(without.raw)
    expected["config"] = {**without.raw["config"], "web.theme": "dark"}
    assert with_person.raw == expected


def test_render_document_without_a_person_is_unchanged() -> None:
    host = {"name": "Facility", "skills": ["a"], "config": {"web.theme": "plain"}}
    layer = {"name": "Ops", "config": {"web.theme": "retro"}}

    default = render_document(dict(host), dict(layer), "tiers/ops.yml", warn=False)
    explicit = render_document(dict(host), dict(layer), "tiers/ops.yml", warn=False, person=None)

    assert json.dumps(default, sort_keys=False) == json.dumps(explicit, sort_keys=False)


# ── the build entry point ────────────────────────────────────────────────────


def test_build_resolution_without_a_person_is_byte_identical(tmp_path: Path) -> None:
    root = _deployment(tmp_path)
    tier = root / "tiers" / "readonly.yml"

    default = resolve_build_document(tier, None, track_provenance=True)
    explicit = resolve_build_document(tier, None, track_provenance=True, person=None)

    assert json.dumps(default.document.raw, default=str) == json.dumps(
        explicit.document.raw, default=str
    )
    assert default.provenance is not None and explicit.provenance is not None
    assert default.provenance.keys() == explicit.provenance.keys()
    assert default.provenance.fields() == explicit.provenance.fields()


def test_build_resolution_merges_a_person_file_given_by_path(tmp_path: Path) -> None:
    root = _deployment(tmp_path, {"config": {"web.theme": "dark"}, "skills": ["my-notes"]})
    tier = root / "tiers" / "readonly.yml"
    person = root / "users" / "alice.yml"

    loaded = resolve_build_document(tier, None, track_provenance=True, person=person)
    from_document = resolve_build_document(tier, None, person=load_person_document(person))

    assert loaded.document.raw["config"]["web.theme"] == "dark"
    assert "my-notes" in loaded.document.raw["skills"]
    assert from_document.document.raw == loaded.document.raw
    assert loaded.provenance is not None
    assert loaded.provenance.sources("web.theme") == ["users/alice.yml:2"]
    assert loaded.provenance.field_source("skills") == "users/alice.yml:3"


def test_set_edits_still_win_over_the_person(tmp_path: Path) -> None:
    root = _deployment(tmp_path, {"config": {"web.theme": "dark"}})
    tier = root / "tiers" / "readonly.yml"

    loaded = resolve_build_document(
        tier, None, (), ("config.web.theme=light",), person=root / "users" / "alice.yml"
    )

    assert effective_config_subtree(loaded.document.raw["config"], ("web",))["theme"] == "light"


def test_a_person_on_the_deployment_profile_is_refused(tmp_path: Path) -> None:
    root = _deployment(tmp_path, {"config": {"web.theme": "dark"}})

    with pytest.raises(BuildProfileError, match="access level"):
        resolve_build_document(root / "profile.yml", None, person=root / "users" / "alice.yml")


def test_a_person_with_a_preset_is_refused(tmp_path: Path) -> None:
    root = _deployment(tmp_path, {"config": {"web.theme": "dark"}})

    with pytest.raises(BuildProfileError, match="access level"):
        resolve_build_document(None, "hello-world", person=root / "users" / "alice.yml")
