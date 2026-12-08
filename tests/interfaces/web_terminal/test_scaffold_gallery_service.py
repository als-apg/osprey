"""Tests for ScaffoldGalleryService — bridges BuildArtifactCatalog + TemplateManager for web UI."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest
import yaml

from osprey.agent_runner.build_artifacts.catalog import BuildArtifactCatalog
from osprey.cli.profile_conventions import CONTEXT_RULE_PATH
from osprey.interfaces.web_terminal.scaffold_gallery_service import (
    ScaffoldGalleryService,
)
from osprey.utils.workspace import APPS_DIRNAME, TIERS_DIRNAME
from tests._builds import copy_build

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

SAFE_ARTIFACT = "rules/safety"  # Always available, real content

#: An artifact the tests mark project-owned. An agent is a real rendered
#: artifact of the demo preset, so it carries framework content to diff against.
WRITABLE_ARTIFACT = "agents/channel-finder"


@pytest.fixture(scope="session")
def _baked_repo(built_demo) -> Path:
    """The run's shared build of the demo preset (``tests/_builds.py``).

    Its build zone is the RENDER the gallery service reads: config.yml, the
    manifest and the ``.claude/`` tree. The demo preset because
    the tests assert the channel-finder and data-visualizer agents and the
    diagnose skill, none of which ship with hello-world. Tests get an isolated
    copy via ``project_dir``, never this tree itself.
    """
    return built_demo.repo


def _role_renders(build_zone: Path, names: list[str]) -> set[str]:
    """The build zone's sibling renders, which no gallery path reads.

    The gallery reads one render, ``build/`` itself -- its config.yml, manifest,
    ``.claude/`` and service templates. Every ``build/<name>/`` holding its own
    manifest is a sibling render for another role, which no gallery test reads
    or writes; :func:`copy_build` already leaves out the image context.
    """
    return {name for name in names if (build_zone / name / ".osprey-manifest.json").is_file()}


@pytest.fixture()
def project_dir(_baked_repo, tmp_path):
    """A private copy of the baked render, free for the test to mutate.

    Re-anchored by :func:`copy_build`: a render records absolute paths —
    ``project_root`` in config.yml, ``build_args.profile_path_abs`` in the
    manifest — and a copy that kept them would resolve every path back to the
    shared bake and mutate it.

    The render's ``data/`` (channel databases, graph, simulator; about half of
    what would be copied) is left out as well: no gallery path reads it, and
    copying it was most of each test's setup.
    """
    build_zone = _baked_repo / "build"

    def ignore(src: str, names: list[str]) -> set[str]:
        if Path(src) != build_zone:
            return set()
        return _role_renders(build_zone, names) | ({"data"} & set(names))

    return copy_build(_baked_repo, tmp_path, ignore=ignore) / "build"


@pytest.fixture()
def service(project_dir):
    return ScaffoldGalleryService(project_dir)


def _unreachable_profile(project_dir: Path) -> Path:
    """Remove the profile a render names, leaving the manifest pointing at it.

    What a deployed container looks like: the manifest records the path the
    build machine resolved, and that path does not exist here.

    The SOURCE ZONE goes; the render does not. Under the three-zone layout the
    profile's parent IS the repo root, so deleting the parent — which is what a
    sibling-profile layout allowed — would take the render under test with it.
    """
    manifest = json.loads((project_dir / ".osprey-manifest.json").read_text(encoding="utf-8"))
    profile_path = manifest.get("build_args", {}).get("profile_path_abs")
    assert profile_path, "a render is expected to record the profile it came from"
    repo_root = Path(profile_path).parent
    assert project_dir.parent == repo_root, (
        "this helper assumes the render sits inside the repo whose profile it names"
    )
    Path(profile_path).unlink()
    for source in ("data", TIERS_DIRNAME, APPS_DIRNAME, "triggers.yml"):
        entry = repo_root / source
        if entry.is_dir():
            shutil.rmtree(entry)
        else:
            entry.unlink(missing_ok=True)
    return project_dir


@pytest.fixture()
def detached_project_dir(project_dir, monkeypatch):
    """A project that names no profile at all — a pre-profile manifest.

    The only topology where ownership still belongs in the project's own
    config.yml. Note that this drops ``build_args.profile_path_abs`` as well as
    the profile directory: a project that *names* a profile it cannot reach is
    a different case, and must refuse rather than fall back here (see
    :class:`TestDegradedTopology`).
    """
    monkeypatch.delenv("CLAUDE_CONFIG_DIR", raising=False)
    _unreachable_profile(project_dir)

    manifest_path = project_dir / ".osprey-manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest.get("build_args", {}).pop("profile_path_abs", None)
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return project_dir


@pytest.fixture()
def detached_service(detached_project_dir):
    return ScaffoldGalleryService(detached_project_dir)


@pytest.fixture()
def degraded_project_dir(project_dir, monkeypatch):
    """A project naming a profile that cannot be reached, with no volume."""
    monkeypatch.delenv("CLAUDE_CONFIG_DIR", raising=False)
    return _unreachable_profile(project_dir)


def _profile_root(project_dir: Path) -> Path:
    """The profile directory a render was built from."""
    manifest = json.loads((project_dir / ".osprey-manifest.json").read_text(encoding="utf-8"))
    return Path(manifest["build_args"]["profile_path_abs"]).parent


def _read_config(project_dir: Path) -> dict:
    with open(project_dir / "config.yml", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def _get_user_owned(project_dir: Path) -> list[str]:
    cfg = _read_config(project_dir)
    return cfg.get("scaffold", {}).get("user_owned", [])


def _add_user_owned(project_dir: Path, name: str) -> None:
    """Register *name* in config.yml the way a build would have.

    Ownership an image carries is a name in config.yml with nothing behind it —
    no store record, no claim. The render's own config-owned artifact is a rule,
    which the write gate refuses, so a test about *editing* what you already own
    has to put a writable one there itself rather than borrow that one.
    """
    cfg = _read_config(project_dir)
    scaffold = cfg.setdefault("scaffold", {})
    owned = scaffold.setdefault("user_owned", [])
    if name not in owned:
        owned.append(name)
    with open(project_dir / "config.yml", "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)


# ===========================================================================
# List artifacts
# ===========================================================================


class TestListArtifacts:
    """Tests for ScaffoldGalleryService.list_artifacts()."""

    def test_list_artifacts_only_existing_files(self, service, project_dir):
        """Every returned artifact corresponds to a file that exists on disk."""
        result = service.list_artifacts()
        assert len(result) > 0, "Expected at least some artifacts from osprey build"
        for art in result:
            fpath = project_dir / art["output_path"]
            assert fpath.exists(), f"{art['output_path']} listed but not on disk"

    def test_list_artifacts_status_framework(self, service):
        """An artifact without user-ownership has status 'framework'."""
        result = service.list_artifacts()
        by_name = {a["name"]: a for a in result}
        assert SAFE_ARTIFACT in by_name
        assert by_name[SAFE_ARTIFACT]["status"] == "framework"

    def test_list_artifacts_status_user_owned(self, project_dir):
        """An artifact named in config.yml's scaffold.user_owned shows 'user-owned'."""
        _add_user_owned(project_dir, WRITABLE_ARTIFACT)
        svc = ScaffoldGalleryService(project_dir)
        result = svc.list_artifacts()
        by_name = {a["name"]: a for a in result}
        assert by_name[WRITABLE_ARTIFACT]["status"] == "user-owned"

    def test_list_artifacts_carries_no_write_verdict(self, service):
        """The gallery only reads, so a listed artifact says nothing about writes."""
        for art in service.list_artifacts():
            assert "read_only" not in art

    def test_list_artifacts_categories(self, service):
        """Category is derived from the canonical name prefix."""
        result = service.list_artifacts()
        by_name = {a["name"]: a for a in result}

        # "agents/channel-finder" -> category "agents"
        assert by_name["agents/channel-finder"]["category"] == "agents"
        # "rules/safety" -> category "rules"
        assert by_name["rules/safety"]["category"] == "rules"
        # "claude-md" (no slash) -> category "config"
        assert by_name["claude-md"]["category"] == "config"

    def test_list_artifacts_status_vocabulary(self, service):
        """Every status is one of the two the route's summary counts."""
        statuses = {a["status"] for a in service.list_artifacts()}
        assert statuses <= {"framework", "user-owned"}

    def test_list_artifacts_reads_disk_metadata(self, project_dir):
        """Modifying front-matter on disk is reflected in list_artifacts()."""
        _add_user_owned(project_dir, WRITABLE_ARTIFACT)
        disk_path = project_dir / ".claude" / "agents" / "channel-finder.md"
        disk_path.write_text(
            "---\nsummary: Custom safety summary\n"
            "description: Custom safety description\n---\n# Custom\n",
            encoding="utf-8",
        )

        svc = ScaffoldGalleryService(project_dir)
        result = svc.list_artifacts()
        by_name = {a["name"]: a for a in result}
        assert by_name[WRITABLE_ARTIFACT]["summary"] == "Custom safety summary"
        assert by_name[WRITABLE_ARTIFACT]["description"] == "Custom safety description"

    def test_list_artifacts_excludes_missing_files(self, project_dir):
        """Artifacts not on disk are not returned (filesystem-first)."""
        # Delete a known artifact file from the initialized project
        safety_file = project_dir / ".claude" / "rules" / "safety.md"
        assert safety_file.exists(), "the render is expected to carry the safety rule"
        safety_file.unlink()

        svc = ScaffoldGalleryService(project_dir)
        result = svc.list_artifacts()
        names = {a["name"] for a in result}
        assert SAFE_ARTIFACT not in names


# ===========================================================================
# Content retrieval
# ===========================================================================


class TestGetContent:
    """Tests for get_content and get_framework_content."""

    def test_get_content_user_owned(self, project_dir):
        """For a project-owned artifact, get_content returns the project's version."""
        _add_user_owned(project_dir, WRITABLE_ARTIFACT)
        custom = "# Custom safety rules\nDo not touch anything.\n"
        (project_dir / ".claude" / "agents" / "channel-finder.md").write_text(
            custom, encoding="utf-8"
        )

        svc = ScaffoldGalleryService(project_dir)
        result = svc.get_content(WRITABLE_ARTIFACT)
        assert result["source"] == "user-owned"
        assert result["content"] == custom

    def test_get_content_reads_disk_for_framework_artifacts(self, project_dir):
        """A framework artifact is read off disk, not re-rendered from its template.

        The render resolves env-var placeholders the template still carries, so
        a re-render would show the operator text the agent is not reading. A
        marker written onto the disk copy is present only if the read went
        there.
        """
        art = BuildArtifactCatalog.default().get(SAFE_ARTIFACT)
        disk_path = project_dir / art.output_path
        marker = "# DISK-MARKER-12345\n"
        disk_path.write_text(marker + disk_path.read_text(encoding="utf-8"), encoding="utf-8")

        result = ScaffoldGalleryService(project_dir).get_content(SAFE_ARTIFACT)

        assert result["content"].startswith(marker)
        assert result["source"] == "framework"

    def test_get_content_falls_back_to_render_when_file_missing(self, project_dir):
        """With the disk copy gone, the framework render is what there is to show."""
        art = BuildArtifactCatalog.default().get(SAFE_ARTIFACT)
        (project_dir / art.output_path).unlink()

        result = ScaffoldGalleryService(project_dir).get_content(SAFE_ARTIFACT)

        assert result["source"] == "framework"
        assert result["content"]

    def test_get_framework_content_unknown(self, service):
        """Unknown artifact name raises KeyError."""
        with pytest.raises(KeyError, match="Unknown artifact"):
            service.get_framework_content("nonexistent/artifact")


# ===========================================================================
# Diff
# ===========================================================================


class TestComputeDiff:
    """Tests for compute_diff."""

    def test_compute_diff_identical(self, service, project_dir):
        """A project-owned artifact left as rendered yields has_diff=False."""
        _add_user_owned(project_dir, WRITABLE_ARTIFACT)
        service = ScaffoldGalleryService(project_dir)
        result = service.compute_diff(WRITABLE_ARTIFACT)
        assert result["has_diff"] is False
        assert result["additions"] == 0
        assert result["deletions"] == 0

    def test_compute_diff_with_changes(self, project_dir):
        """A project-owned artifact that was edited diffs with additions and deletions."""
        _add_user_owned(project_dir, WRITABLE_ARTIFACT)
        (project_dir / ".claude" / "agents" / "channel-finder.md").write_text(
            "# Completely replaced content\n", encoding="utf-8"
        )

        svc = ScaffoldGalleryService(project_dir)
        result = svc.compute_diff(WRITABLE_ARTIFACT)
        assert result["has_diff"] is True
        assert result["additions"] == 1
        assert result["deletions"] > 0
        assert "\n+# Completely replaced content" in result["unified_diff"]

    def test_compute_diff_not_owned(self, service):
        """Diff on a non-owned artifact raises FileNotFoundError."""
        with pytest.raises(FileNotFoundError, match="not user-owned"):
            service.compute_diff(SAFE_ARTIFACT)


# ===========================================================================
# Description extraction
# ===========================================================================


class TestDescriptionExtraction:
    """Tests for two-tier summary/description extraction from front matter."""

    @pytest.mark.parametrize(
        ("name", "summary", "description_fragment"),
        [
            (
                "agents/data-visualizer",
                "Creates plots, charts, dashboards, and compiles LaTeX reports",
                "Creates data visualizations",
            ),
            (
                "rules/safety",
                "Safety boundaries, channel write safety, and data integrity",
                "tool confinement",
            ),
            # A skill is a directory; its card reads the front matter of SKILL.md.
            (
                "skills/diagnose",
                "Investigate OSPREY infrastructure and agent failures",
                None,
            ),
        ],
    )
    def test_front_matter_summary_and_description(
        self, service, name, summary, description_fragment
    ):
        """Markdown front matter supplies both card fields, not the registry."""
        art = {a["name"]: a for a in service.list_artifacts()}[name]
        assert art["summary"] == summary
        if description_fragment is not None:
            assert description_fragment in art["description"]
            assert art["summary"] != art["description"]

    def test_hook_has_summary_from_front_matter(self, service):
        """Hook artifact summary comes from docstring YAML front matter."""
        result = service.list_artifacts()
        by_name = {a["name"]: a for a in result}
        art = by_name["hooks/limits"]
        assert art["summary"] == ("Validates channel write values against the limits database")

    def test_config_falls_back_to_registry(self, service):
        """Config artifacts (JSON templates) fall back to registry description."""
        registry = BuildArtifactCatalog.default()
        reg_art = registry.get("claude-md")
        result = service.list_artifacts()
        by_name = {a["name"]: a for a in result}
        art = by_name["claude-md"]
        # No front matter in JSON templates -> falls back to registry
        assert art["summary"] == reg_art.description


# ===========================================================================
# Untracked file detection
# ===========================================================================


class TestScanUntracked:
    """Tests for scan_untracked — detecting files active in Claude Code but not managed."""

    def test_scan_untracked_finds_orphaned_files(self, service, project_dir):
        """A .md file in .claude/agents/ not in the registry is reported as untracked.

        The stand-in for "an ordinary hand-written file" is an agent rather
        than a rule: ``.claude/rules/**`` is in the protected set, and a
        reserved artifact is deliberately never offered for adoption.
        """
        orphan = project_dir / ".claude" / "agents" / "my-custom-agent.md"
        orphan.parent.mkdir(parents=True, exist_ok=True)
        orphan.write_text("# My Custom Agent\nDo something special.\n", encoding="utf-8")

        by_name = {u["canonical_name"]: u for u in service.scan_untracked()}
        entry = by_name["agents/my-custom-agent"]
        assert entry["category"] == "agents"
        assert entry["preview"] == "# My Custom Agent\nDo something special.\n"

    def test_scan_untracked_excludes_user_owned(self, project_dir):
        """Custom files already in user_owned are NOT reported as untracked."""
        orphan = project_dir / ".claude" / "agents" / "already-claimed.md"
        orphan.parent.mkdir(parents=True, exist_ok=True)
        orphan.write_text("# Already Claimed\n", encoding="utf-8")

        _add_user_owned(project_dir, "agents/already-claimed")

        svc = ScaffoldGalleryService(project_dir)
        result = svc.scan_untracked()
        names = [u["canonical_name"] for u in result]
        assert "agents/already-claimed" not in names

    def test_scan_untracked_empty_when_no_orphans(self, service):
        """Returns empty list when all files are tracked."""
        result = service.scan_untracked()
        assert result == []

    def test_scan_untracked_skips_reserved_paths(self, service, project_dir):
        """A file in a reserved subtree is never offered; a plain one still is.

        A reserved artifact is owned by the build profile, not an orphan, so
        listing it as untracked would misname what it is.
        """
        reserved = project_dir / ".claude" / "rules" / "hand-written.md"
        reserved.parent.mkdir(parents=True, exist_ok=True)
        reserved.write_text("# Hand written\n", encoding="utf-8")
        plain = project_dir / ".claude" / "agents" / "plain-untracked.md"
        plain.parent.mkdir(parents=True, exist_ok=True)
        plain.write_text("# Plain\n", encoding="utf-8")

        names = [u["canonical_name"] for u in service.scan_untracked()]
        assert "rules/hand-written" not in names
        assert "agents/plain-untracked" in names

    def test_scan_untracked_skips_seeded_skills(self, service, project_dir):
        """Seeded per-user skills land inside the scan zone and must stay invisible.

        Since the seeding retarget they are written to ``build/.claude/skills``,
        which ``scan_untracked`` walks — without the protected-set skip every
        seeded skill would surface as an orphan the operator is invited to delete.
        """
        seeded = project_dir / ".claude" / "skills" / "seeded-skill" / "SKILL.md"
        seeded.parent.mkdir(parents=True, exist_ok=True)
        seeded.write_text("# Seeded skill\n", encoding="utf-8")

        names = [u["canonical_name"] for u in service.scan_untracked()]
        assert [n for n in names if n.startswith("skills/")] == []


class TestSeededContextRule:
    """The context web-terminal seeding writes shows as what it is.

    Not an orphan, and not hidden: one card naming the profile files it comes
    from, whose content the panel can show.
    """

    @pytest.fixture()
    def seeded(self, project_dir) -> Path:
        rule = project_dir / CONTEXT_RULE_PATH
        rule.parent.mkdir(parents=True, exist_ok=True)
        rule.write_text("# Web Terminal Context\n\nBeam is on.\n", encoding="utf-8")
        return rule

    @pytest.mark.usefixtures("seeded")
    def test_it_is_listed_once_and_not_untracked(self, service):
        cards = [a for a in service.list_artifacts() if a["output_path"] == CONTEXT_RULE_PATH]
        assert len(cards) == 1
        card = cards[0]
        assert card["name"] == "rules/web-terminal-context"
        assert card["status"] != "user-owned"
        assert "agent/context/base.md" in card["description"]
        assert "extra.md" in card["description"]
        assert "rules/web-terminal-context" not in [
            u["canonical_name"] for u in service.scan_untracked()
        ]

    @pytest.mark.usefixtures("seeded")
    def test_its_content_is_readable(self, service):
        content = service.get_content("rules/web-terminal-context")
        assert content["content"] == "# Web Terminal Context\n\nBeam is on.\n"

    def test_no_card_when_nothing_was_seeded(self, service):
        assert not [a for a in service.list_artifacts() if a["output_path"] == CONTEXT_RULE_PATH]


class TestCustomArtifacts:
    """Tests for custom user artifacts appearing in list_artifacts and get_content."""

    def test_list_artifacts_includes_custom(self, project_dir):
        """A custom file named in scaffold.user_owned appears in list_artifacts."""
        orphan = project_dir / ".claude" / "agents" / "custom.md"
        orphan.parent.mkdir(parents=True, exist_ok=True)
        orphan.write_text("---\nsummary: My custom rule\n---\n# Custom\n", encoding="utf-8")

        _add_user_owned(project_dir, "agents/custom")

        svc = ScaffoldGalleryService(project_dir)
        result = svc.list_artifacts()
        by_name = {a["name"]: a for a in result}
        assert "agents/custom" in by_name
        art = by_name["agents/custom"]
        assert art["status"] == "user-owned"
        assert art["custom"] is True
        assert art["category"] == "agents"
        assert art["summary"] == "My custom rule"

    def test_get_content_custom_artifact(self, project_dir):
        """get_content works for custom files named in scaffold.user_owned."""
        orphan = project_dir / ".claude" / "agents" / "readable.md"
        orphan.parent.mkdir(parents=True, exist_ok=True)
        content = "# Readable Custom Rule\nContent here.\n"
        orphan.write_text(content, encoding="utf-8")

        _add_user_owned(project_dir, "agents/readable")

        svc = ScaffoldGalleryService(project_dir)
        result = svc.get_content("agents/readable")
        assert result["source"] == "user-owned"
        assert result["content"] == content

    def test_get_content_unknown_artifact_raises(self, service):
        """get_content for a completely unknown name raises KeyError."""
        with pytest.raises(KeyError, match="Unknown artifact"):
            service.get_content("rules/totally-unknown")


class TestProfileSuppliedArtifacts:
    """What the build profile supplies is owned, and its copy is what is read."""

    def test_a_profile_artifact_is_owned_and_read_from_the_profile(self, project_dir):
        profile_agents = _profile_root(project_dir) / "agent" / "agents"
        profile_agents.mkdir(parents=True, exist_ok=True)
        body = "# From the profile\n"
        (profile_agents / "channel-finder.md").write_text(body, encoding="utf-8")

        svc = ScaffoldGalleryService(project_dir)
        by_name = {a["name"]: a for a in svc.list_artifacts()}

        assert by_name[WRITABLE_ARTIFACT]["status"] == "user-owned"
        content = svc.get_content(WRITABLE_ARTIFACT)
        assert content["source"] == "user-owned"
        assert content["content"] == body

    def test_without_a_reachable_profile_only_the_config_owns(self, detached_project_dir):
        svc = ScaffoldGalleryService(detached_project_dir)
        by_name = {a["name"]: a for a in svc.list_artifacts()}

        assert by_name[WRITABLE_ARTIFACT]["status"] == "framework"

        _add_user_owned(detached_project_dir, WRITABLE_ARTIFACT)
        by_name = {
            a["name"]: a for a in ScaffoldGalleryService(detached_project_dir).list_artifacts()
        }
        assert by_name[WRITABLE_ARTIFACT]["status"] == "user-owned"


class TestScanUntrackedJudgesTheResolvedFile:
    """The untracked list judges the path an entry resolves to.

    A lexical filter and a resolved-path check disagree on exactly one entry: a
    link at an unreserved name onto a reserved file. That file belongs to the
    build profile, so it is not an orphan to list.
    """

    def test_an_entry_linked_onto_a_reserved_file_is_not_listed(self, service, project_dir):
        link = project_dir / ".claude" / "agents" / "linked.md"
        link.parent.mkdir(parents=True, exist_ok=True)
        link.symlink_to(Path("..") / "rules" / "safety.md")

        listed = {entry["canonical_name"] for entry in service.scan_untracked()}

        assert "agents/linked" not in listed, "a link onto a reserved file is not an orphan"

    def test_a_link_onto_an_ordinary_file_is_still_listed(self, service, project_dir):
        """A link is not itself the problem — only where it lands."""
        target = project_dir / ".claude" / "agents" / "target.md"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("# Target\n", encoding="utf-8")
        (project_dir / ".claude" / "agents" / "linked-ok.md").symlink_to(Path("target.md"))

        listed = {entry["canonical_name"] for entry in service.scan_untracked()}

        assert "agents/linked-ok" in listed


# ===========================================================================
# CLAUDE.md render
# ===========================================================================


def _record_render(project_dir: Path, template: str) -> None:
    """Stamp ``creation.claude_md_template`` into the render's manifest.

    The key is the one ``generate_manifest`` writes for a non-default tier,
    and the only thing the gallery reads to choose which render ``CLAUDE.md``
    is.
    """
    manifest_path = project_dir / ".osprey-manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest.setdefault("creation", {})["claude_md_template"] = template
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")


class TestInstructionsRender:
    """The gallery names and renders the render the deployment records."""

    @pytest.fixture()
    def render_service(self, project_dir):
        _record_render(project_dir, "CLAUDE.logbook.md.j2")
        return ScaffoldGalleryService(project_dir)

    def test_list_names_the_recorded_render(self, render_service):
        by_name = {a["name"]: a for a in render_service.list_artifacts()}
        art = by_name["claude-md-logbook"]
        catalog_art = BuildArtifactCatalog.default().get("claude-md-logbook")
        assert catalog_art is not None
        assert art["output_path"] == "CLAUDE.md"
        assert art["category"] == "config"
        assert art["description"] == catalog_art.description
        assert "claude-md" not in by_name

    def test_framework_content_renders_the_recorded_render(self, render_service):
        content = render_service.get_framework_content("claude-md-logbook")
        assert "Logbook Research Assistant" in content

    def test_an_unstamped_render_lists_the_default_tier(self, service):
        names = {a["name"] for a in service.list_artifacts()}
        assert "claude-md" in names
        assert "claude-md-logbook" not in names
