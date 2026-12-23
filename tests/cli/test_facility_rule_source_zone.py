"""The facility description lives in the source zone, not in ``build/``.

``build/`` is documented as 100% disposable — ``rm -rf build`` is a supported
thing to do to a deployment repo. So the one rendered artifact an operator is
expected to rewrite in their own words, the facility description, has to have a
copy somewhere else: the profile's own ``agent/rules/facility.md``, an
instruction piece the build composes into ``build/CLAUDE.md`` in place of the
bundled text.

These tests drive the real commands (``osprey init``, ``osprey build``) rather
than the render helpers, because the round trip is the claim: what init seeds,
what a build carries in, and what survives a wiped ``build/``. Each test that
edits and rebuilds starts from a copy of one hello-world build, the repo
``osprey init`` + ``osprey build`` leave, and runs its own rebuild.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest
import yaml
from click.testing import CliRunner

from osprey import repo_layout
from osprey.cli.init_cmd import init
from tests._builds import copy_build, init_project, strip_machine
from tests._preset_data import packaged_facility_dir
from tests.cli._lifecycle_build import invoke_build

#: The name the built repo's facility goes by.
FIRST_NAME = "First Test Facility"


def _build(repo: Path) -> None:
    result = invoke_build(repo)
    assert result.exit_code == 0, result.output


def _source_rule(repo: Path) -> Path:
    return repo / "agent" / "rules" / "facility.md"


def _legacy_built_rule(repo: Path) -> Path:
    """Where a build from before the pieces placed the description as its own file."""
    return repo / "build" / ".claude" / "rules" / "facility.md"


def _built_text(repo: Path) -> str:
    """The facility description the build composed into ``build/CLAUDE.md``."""
    from osprey.cli.build_persistence import read_pieces_record

    record = read_pieces_record(repo / "build")
    assert record is not None
    (row,) = [r for r in record["pieces"] if r["name"] == "facility"]
    assert row["present"] and row["target"] == "agent/rules/facility.md", row
    claude_md = (repo / "build" / "CLAUDE.md").read_text(encoding="utf-8")
    assert row["body"].strip() in claude_md
    assert not _legacy_built_rule(repo).exists()
    return row["body"]


def _body(text: str) -> str:
    from osprey.cli.templates.claude_code import _FRONTMATTER

    return _FRONTMATTER.sub("", text, count=1)


@pytest.fixture(scope="module")
def built_repo(tmp_path_factory) -> Path:
    """A built hello-world repo whose facility states a name; tests take a ``copy_build``."""
    repo = init_project(tmp_path_factory.mktemp("facility-rule"), "hello-world", "deployment")
    _name_facility(repo, "ftf", FIRST_NAME)
    _build(repo)
    return repo


def _name_facility(repo: Path, code: str, name: str) -> None:
    (repo / repo_layout.entry("facility").path / "identity.yaml").write_text(
        yaml.safe_dump({"code": code, "name": name}), encoding="utf-8"
    )


def test_init_seeds_the_rule_in_the_source_zone(tmp_path):
    """``osprey init`` writes the facility rule where an operator edits it."""
    repo = init_project(tmp_path, "demo", "deployment")
    rule = _source_rule(repo)
    assert rule.is_file(), (
        "osprey init must seed rules/facility.md in the repo; "
        f"repo holds {sorted(p.name for p in repo.iterdir())}"
    )
    text = rule.read_text(encoding="utf-8")
    # The copy names the facility through a placeholder the build fills, so
    # the source zone never holds a name that a facility swap leaves stale.
    assert "{facility_name}" in text
    assert "`facility_description`" in text
    assert _bundled_identity_name() not in text


def _bundled_identity_name() -> str:
    """The display name of the facility the preset names, read from the package."""
    identity = packaged_facility_dir("demo") / "identity.yaml"
    return yaml.safe_load(identity.read_text(encoding="utf-8"))["name"]


def test_a_replaced_facility_leaves_no_stale_identity(tmp_path, built_repo):
    """The rule is untouched by a facility swap; the build and the facts page name the new one."""
    repo = copy_build(built_repo, tmp_path)
    seeded = _source_rule(repo).read_bytes()
    old_name = FIRST_NAME
    assert f"working at {old_name}." in _built_text(repo)

    new_name = "Second Test Facility"
    strip_machine(repo)
    _name_facility(repo, "stf", new_name)
    _build(repo)

    assert _source_rule(repo).read_bytes() == seeded
    source = _source_rule(repo).read_text(encoding="utf-8")
    assert old_name not in source and new_name not in source
    built = _built_text(repo)
    assert old_name not in built
    assert f"working at {new_name}." in built
    facts = (repo / "build" / "data" / "facility_facts.md").read_text(encoding="utf-8")
    assert f"# {new_name}\n" in facts
    assert "`stf`" in facts
    assert old_name not in facts


def test_the_edited_rule_survives_a_wiped_build(tmp_path, built_repo):
    """The operator's text comes back from the source zone after ``rm -rf build``."""
    repo = copy_build(built_repo, tmp_path)

    edited = "# Ring Facility\n\nThe operator wrote this.\n"
    _source_rule(repo).write_text(edited, encoding="utf-8")
    shutil.rmtree(repo / "build")
    _build(repo)

    assert _built_text(repo).strip() == edited.strip()


def test_a_build_only_rule_is_migrated_into_the_source_zone(tmp_path, built_repo):
    """A repo from before the move keeps the text it only had in ``build/``.

    The deployment repos that exist today have no ``rules/`` directory and an
    edited ``build/.claude/rules/facility.md``. ``osprey init --revalidate`` has
    to rescue that file rather than let the next build render over it.
    """
    repo = copy_build(built_repo, tmp_path)

    # The shape of a repo built before the rule moved: no source-zone copy, the
    # library rule selected by its bare name, and the operator's own text in the
    # disposable zone.
    _source_rule(repo).unlink()
    profile = repo / "profile.yml"
    profile.write_text(
        profile.read_text(encoding="utf-8") + "\nrules:\n  - safety\n  - facility\n",
        encoding="utf-8",
    )
    custom = "# Legacy Facility\n\nEdited in build/ years ago.\n"
    _legacy_built_rule(repo).parent.mkdir(parents=True, exist_ok=True)
    _legacy_built_rule(repo).write_text(custom, encoding="utf-8")

    # `osprey init --revalidate` moves it into the profile and deletes the
    # retired list; the build carries it from there.
    revalidated = CliRunner().invoke(init, [str(repo), "--revalidate"])
    assert revalidated.exit_code == 0, revalidated.output
    assert "\nrules:" not in profile.read_text(encoding="utf-8")
    _build(repo)

    assert _body(_source_rule(repo).read_text(encoding="utf-8")) == custom
    assert _built_text(repo).strip() == custom.strip()


def test_the_seeder_reads_nothing_from_a_render():
    """Only ``osprey init`` seeds the description, and there is no render yet; a
    copy left in ``build/`` by an older repo is ``osprey init --revalidate``'s to
    rescue, so the seeder takes no render to read."""
    import inspect

    from osprey.cli.build_persistence import ensure_profile_facility_rule

    assert "build_dir" not in inspect.signature(ensure_profile_facility_rule).parameters
