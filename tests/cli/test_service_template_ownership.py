"""Tests for the unified services/ ownership regime.

Service compose templates under ``<project>/services/`` are catalog-managed
directory artifacts, refreshed from the framework by every build unless the
project owns them. Ownership is recorded as ``services/<name>`` in config.yml's
``scaffold.user_owned``, exactly like the Claude Code artifacts — but the build
derives it, by scanning what the profile's ``services/`` convention directory
copied in. ``osprey scaffold claim services/<name>`` is how a service gets
there: it moves the directory out of the project and into the profile.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml
from click.testing import CliRunner

from osprey.agent_runner.build_artifacts.catalog import BuildArtifactCatalog
from osprey.agent_runner.build_artifacts.ownership import update_config_add_user_owned

_SERVICE_ARTIFACTS = [
    "services/postgresql",
    "services/event_dispatcher",
    "services/dispatch_worker",
    "services/bluesky",
    "services/bluesky_web",
    "services/virtual_accelerator",
    "services/mongodb",
    "services/archiver_recorder",
    "services/qmd",
    "services/agent_record",
]


class TestCatalogServiceEntries:
    """The catalog registers every packaged service template as a directory artifact."""

    @pytest.mark.parametrize("name", _SERVICE_ARTIFACTS)
    def test_service_artifact_registered(self, name):
        art = BuildArtifactCatalog.default().get(name)
        assert art is not None, f"Missing catalog entry: {name}"
        assert art.is_directory
        assert art.template_root == "services"
        assert art.output_path == name

    def test_no_unregistered_service_templates(self):
        """Every packaged service template directory has a catalog entry."""
        services_root = (
            Path(__file__).parent.parent.parent / "src" / "osprey" / "templates" / "services"
        )
        registered = {
            a.template_path
            for a in BuildArtifactCatalog.default().all_artifacts()
            if a.template_root == "services"
        }
        on_disk = {d.name for d in services_root.iterdir() if d.is_dir()}
        assert on_disk == registered

    def test_claude_artifacts_still_default_root(self):
        art = BuildArtifactCatalog.default().get("claude-md")
        assert art.template_root == "claude_code"
        assert not art.is_directory


class TestBuildRefreshHonorsClaims:
    """_copy_service_templates refreshes unclaimed services, skips claimed ones."""

    def _write_config(self, project_path: Path, config: dict) -> None:
        (project_path / "config.yml").write_text(yaml.dump(config), encoding="utf-8")

    def _project(self, tmp_path: Path, *, user_owned: list[str] | None = None) -> Path:
        project_path = tmp_path / "project"
        project_path.mkdir()
        config = {
            "deployed_services": ["postgresql"],
            "services": {"postgresql": {"path": "./services/postgresql"}},
        }
        if user_owned:
            config["scaffold"] = {"user_owned": user_owned}
        self._write_config(project_path, config)
        return project_path

    def test_unclaimed_service_is_refreshed(self, tmp_path: Path) -> None:
        from osprey.cli.build_cmd import _copy_service_templates

        project_path = self._project(tmp_path)
        stale = project_path / "services" / "postgresql" / "docker-compose.yml.j2"
        stale.parent.mkdir(parents=True)
        stale.write_text("# locally edited\n", encoding="utf-8")

        count = _copy_service_templates(project_path)

        # postgresql, and the two templates every project carries: agent_record
        # and archive_job.
        assert count == 3
        assert "locally edited" not in stale.read_text(encoding="utf-8")

    def test_claimed_service_is_left_untouched(self, tmp_path: Path) -> None:
        from osprey.cli.build_cmd import _copy_service_templates

        project_path = self._project(tmp_path, user_owned=["services/postgresql"])
        claimed = project_path / "services" / "postgresql" / "docker-compose.yml.j2"
        claimed.parent.mkdir(parents=True)
        claimed.write_text("# locally edited\n", encoding="utf-8")

        count = _copy_service_templates(project_path)

        # Only the two templates every project carries: agent_record and archive_job.
        assert count == 2
        assert claimed.read_text(encoding="utf-8") == "# locally edited\n"

    def test_claim_of_one_service_does_not_shield_another(self, tmp_path: Path) -> None:
        from osprey.cli.build_cmd import _copy_service_templates

        project_path = self._project(tmp_path, user_owned=["services/mongodb"])
        edited = project_path / "services" / "postgresql" / "docker-compose.yml.j2"
        edited.parent.mkdir(parents=True)
        edited.write_text("# locally edited\n", encoding="utf-8")

        count = _copy_service_templates(project_path)

        # postgresql, and the two templates every project carries: agent_record
        # and archive_job.
        assert count == 3
        assert "locally edited" not in edited.read_text(encoding="utf-8")


class TestInjectorsHonorClaims:
    """The feature injectors (_inject_bluesky et al.) skip claimed services."""

    def test_inject_bluesky_skips_claimed_template(self, tmp_path: Path) -> None:
        from osprey.cli.build_injectors import _inject_bluesky
        from osprey.cli.build_profile import BlueskyConfig

        project_path = tmp_path / "project"
        project_path.mkdir()
        (project_path / "config.yml").write_text(
            yaml.dump({"scaffold": {"user_owned": ["services/bluesky"]}}),
            encoding="utf-8",
        )
        claimed = project_path / "services" / "bluesky" / "docker-compose.yml.j2"
        claimed.parent.mkdir(parents=True)
        claimed.write_text("# locally edited\n", encoding="utf-8")

        _inject_bluesky(BlueskyConfig(), project_path)

        # Template untouched; config registration still happens.
        assert claimed.read_text(encoding="utf-8") == "# locally edited\n"
        config = yaml.safe_load((project_path / "config.yml").read_text(encoding="utf-8"))
        assert "bluesky" in config["services"]
        assert "bluesky" in config["deployed_services"]


class TestProfileServiceTemplateResolution:
    """_inject_profile_services resolves ``osprey.<name>`` to the bundled template.

    A profile may declare a service whose template is the framework's own
    (``template: osprey.mongodb``) rather than a directory shipped in the
    profile — the same form ``_copy_service_templates`` and
    ``BuildProfile.validate`` already accept.
    """

    def _project(self, tmp_path: Path) -> Path:
        project_path = tmp_path / "project"
        project_path.mkdir()
        (project_path / "config.yml").write_text("project_name: test\n", encoding="utf-8")
        return project_path

    def test_bundled_prefix_resolves_to_package_template(self, tmp_path: Path) -> None:
        from osprey.cli.build_injectors import _inject_profile_services
        from osprey.cli.build_profile import ServiceDef

        project_path = self._project(tmp_path)
        profile_dir = tmp_path / "profile"
        profile_dir.mkdir()

        count = _inject_profile_services(
            profile_dir,
            project_path,
            {"mongodb": ServiceDef(template="osprey.mongodb")},
        )

        assert count == 1
        compose = project_path / "services" / "mongodb" / "docker-compose.yml.j2"
        assert compose.is_file(), "bundled template was not copied into the project"
        config = yaml.safe_load((project_path / "config.yml").read_text(encoding="utf-8"))
        assert config["services"]["mongodb"]["path"] == "./services/mongodb"
        assert "mongodb" in config["deployed_services"]

    def test_profile_relative_template_still_resolves(self, tmp_path: Path) -> None:
        from osprey.cli.build_injectors import _inject_profile_services
        from osprey.cli.build_profile import ServiceDef

        project_path = self._project(tmp_path)
        profile_dir = tmp_path / "profile"
        (profile_dir / "svc" / "typesense").mkdir(parents=True)
        (profile_dir / "svc" / "typesense" / "docker-compose.yml.j2").write_text(
            "# facility template\n", encoding="utf-8"
        )

        count = _inject_profile_services(
            profile_dir,
            project_path,
            {"typesense": ServiceDef(template="svc/typesense", config={"port": 8108})},
        )

        assert count == 1
        copied = project_path / "services" / "typesense" / "docker-compose.yml.j2"
        assert copied.read_text(encoding="utf-8") == "# facility template\n"
        config = yaml.safe_load((project_path / "config.yml").read_text(encoding="utf-8"))
        assert config["services"]["typesense"]["port"] == 8108

    def test_unknown_bundled_template_raises(self, tmp_path: Path) -> None:
        """An unknown ``osprey.<name>`` stops the build; no service is half-injected."""
        from osprey.cli.build_injectors import _inject_profile_services
        from osprey.cli.build_profile import ServiceDef
        from osprey_connectors.errors import BuildProfileError

        project_path = self._project(tmp_path)
        profile_dir = tmp_path / "profile"
        profile_dir.mkdir()

        with pytest.raises(BuildProfileError, match=r"'nope'.*'osprey\.no_such_service'"):
            _inject_profile_services(
                profile_dir,
                project_path,
                {"nope": ServiceDef(template="osprey.no_such_service")},
            )

        assert not (project_path / "services" / "nope").exists()
        config = yaml.safe_load((project_path / "config.yml").read_text(encoding="utf-8"))
        assert "nope" not in (config.get("services") or {})
        assert "nope" not in (config.get("deployed_services") or [])

    @pytest.mark.parametrize(
        ("make_dir", "message"),
        [
            (False, r"'nope' template dir not found: .*svc[/\\]nope"),
            (True, r"'nope' template dir missing docker-compose\.yml\.j2"),
        ],
        ids=["dir-not-found", "compose-template-missing"],
    )
    def test_unresolvable_profile_template_raises(
        self, tmp_path: Path, make_dir: bool, message: str
    ) -> None:
        """A profile-local template with no compose template stops the build."""
        from osprey.cli.build_injectors import _inject_profile_services
        from osprey.cli.build_profile import ServiceDef
        from osprey_connectors.errors import BuildProfileError

        project_path = self._project(tmp_path)
        profile_dir = tmp_path / "profile"
        profile_dir.mkdir()
        if make_dir:
            (profile_dir / "svc" / "nope").mkdir(parents=True)

        with pytest.raises(BuildProfileError, match=message):
            _inject_profile_services(
                profile_dir,
                project_path,
                {"nope": ServiceDef(template="svc/nope")},
            )

        assert not (project_path / "services" / "nope").exists()
        config = yaml.safe_load((project_path / "config.yml").read_text(encoding="utf-8"))
        assert "nope" not in (config.get("services") or {})

    def test_claimed_bundled_service_is_left_untouched(self, tmp_path: Path) -> None:
        from osprey.cli.build_injectors import _inject_profile_services
        from osprey.cli.build_profile import ServiceDef

        project_path = tmp_path / "project"
        project_path.mkdir()
        (project_path / "config.yml").write_text(
            yaml.dump({"scaffold": {"user_owned": ["services/mongodb"]}}),
            encoding="utf-8",
        )
        claimed = project_path / "services" / "mongodb" / "docker-compose.yml.j2"
        claimed.parent.mkdir(parents=True)
        claimed.write_text("# locally edited\n", encoding="utf-8")
        profile_dir = tmp_path / "profile"
        profile_dir.mkdir()

        count = _inject_profile_services(
            profile_dir,
            project_path,
            {"mongodb": ServiceDef(template="osprey.mongodb")},
        )

        # Template untouched; config registration still happens.
        assert count == 1
        assert claimed.read_text(encoding="utf-8") == "# locally edited\n"
        config = yaml.safe_load((project_path / "config.yml").read_text(encoding="utf-8"))
        assert "mongodb" in config["services"]
        assert "mongodb" in config["deployed_services"]


class TestScaffoldCliDirectoryArtifacts:
    """scaffold claim/diff work on directory (service) artifacts.

    Claiming a service moves ``<project>/services/<name>/`` into the profile's
    ``services/`` convention directory, as a whole directory. It does NOT
    materialize the packaged template into the project, and it does NOT write
    ``scaffold.user_owned`` — the build's convention scan registers what it
    copied. Both of those were real capabilities of the previous claim and were
    removed deliberately; ``test_claim_of_a_catalog_only_service_refuses`` pins
    the first, and the ownership assertions here pin the second.
    """

    def _project(self, tmp_path: Path) -> tuple[Path, Path]:
        """A deployment repo's build zone, and the profile at the repo root.

        The profile is what makes a claim possible at all: a build zone with no
        profile above it has nowhere to claim into, and the command says so
        rather than editing the build. In a three-zone repo the profile root IS
        the repo root, so the second return value is also what ``--repo`` names.
        """
        import json

        from osprey.cli.templates.manifest import MANIFEST_FILENAME

        profile_path = tmp_path / "demo-repo"
        project_path = profile_path / "build"
        project_path.mkdir(parents=True)
        (profile_path / "profile.yml").write_text("name: test\n", encoding="utf-8")
        (project_path / "config.yml").write_text("project_name: test\n", encoding="utf-8")
        (project_path / MANIFEST_FILENAME).write_text(
            json.dumps(
                {
                    "schema_version": "1.0",
                    "build_args": {"profile_path_abs": str(profile_path / "profile.yml")},
                }
            ),
            encoding="utf-8",
        )
        return project_path, profile_path

    def _seed_service(self, project_path: Path, name: str = "postgresql") -> Path:
        """Copy the packaged service template into the project, as a build does."""
        import shutil

        from osprey.cli.build_profile_presets import bundled_services_dir

        destination = project_path / "services" / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(bundled_services_dir() / name, destination)
        return destination

    def test_claim_moves_the_directory_into_the_profile(self, tmp_path: Path):
        from osprey.cli.scaffold_cmd import claim

        project_path, profile_path = self._project(tmp_path)
        existing = project_path / "services" / "postgresql" / "docker-compose.yml.j2"
        existing.parent.mkdir(parents=True)
        existing.write_text("# mine\n", encoding="utf-8")
        (existing.parent / "nested" / "deep").mkdir(parents=True)
        (existing.parent / "nested" / "deep" / "extra.conf").write_text("x\n", encoding="utf-8")

        result = CliRunner().invoke(
            claim, ["services/postgresql", "--repo", str(project_path.parent)]
        )

        assert result.exit_code == 0, result.output
        moved = profile_path / "ops" / "services" / "postgresql"
        assert moved.is_dir()
        assert (moved / "docker-compose.yml.j2").read_text(encoding="utf-8") == "# mine\n"
        # A service moves as a unit: everything below it comes too.
        assert (moved / "nested" / "deep" / "extra.conf").is_file()
        assert not (project_path / "services" / "postgresql").exists()

    def test_claim_writes_no_ownership_into_the_project(self, tmp_path: Path):
        """Registration belongs to the build's convention scan, not to a claim."""
        from osprey.cli.scaffold_cmd import claim

        project_path, _ = self._project(tmp_path)
        self._seed_service(project_path)

        result = CliRunner().invoke(
            claim, ["services/postgresql", "--repo", str(project_path.parent)]
        )

        assert result.exit_code == 0, result.output
        config = yaml.safe_load((project_path / "config.yml").read_text(encoding="utf-8"))
        assert "scaffold" not in config

    def test_claim_of_a_catalog_only_service_refuses(self, tmp_path: Path):
        """Claim moves what exists; it does not materialize a packaged template.

        ``services/mongodb`` is a real catalog artifact with a packaged
        template, so a claim that materialized it would copy it into the
        project and mark it owned. That affordance is deliberately absent:
        under the profile model an artifact the project does not have is
        authored in the profile, and a claim that invented one would put a
        second copy of the framework's template somewhere nothing reconciles.
        """
        from osprey.cli.scaffold_cmd import claim

        project_path, profile_path = self._project(tmp_path)

        result = CliRunner().invoke(claim, ["services/mongodb", "--repo", str(project_path.parent)])

        assert result.exit_code != 0
        assert "Nothing to claim" in result.output
        assert not (project_path / "services" / "mongodb").exists()
        assert not (profile_path / "services" / "mongodb").exists()

    def test_diff_reports_local_edits_per_file(self, tmp_path: Path):
        from osprey.cli.scaffold_cmd import diff

        project_path, _ = self._project(tmp_path)
        service = self._seed_service(project_path)
        update_config_add_user_owned(project_path, "services/postgresql")

        target = service / "docker-compose.yml.j2"
        target.write_text(target.read_text(encoding="utf-8") + "# local tweak\n", encoding="utf-8")

        result = CliRunner().invoke(
            diff, ["services/postgresql", "--repo", str(project_path.parent)]
        )
        assert result.exit_code == 0, result.output
        assert "# local tweak" in result.output
        assert "services/postgresql/docker-compose.yml.j2" in result.output

    def test_diff_clean_for_an_unedited_service(self, tmp_path: Path):
        from osprey.cli.scaffold_cmd import diff

        project_path, _ = self._project(tmp_path)
        self._seed_service(project_path)
        update_config_add_user_owned(project_path, "services/postgresql")

        result = CliRunner().invoke(
            diff, ["services/postgresql", "--repo", str(project_path.parent)]
        )
        assert result.exit_code == 0, result.output
        # Collapse the console's line wrapping: the phrase may break mid-sentence.
        assert "no differences" in " ".join(result.output.split())


class TestClaimedServiceDrift:
    """A recorded claim reports drift when the framework's template changes.

    The claim records the framework hash of the artifact; the drift check
    recomputes it with the same function. For a service directory that is the
    tree digest of the packaged template, so an edited or added file in the
    framework's copy is drift, exactly as for a claimed Claude Code file.
    """

    def _claim(self, tmp_path: Path, name: str, source: Path, relative: str):
        import json
        import shutil
        from types import SimpleNamespace

        import jinja2

        from osprey.agent_runner.build_artifacts.ownership import update_manifest_add_user_owned
        from osprey.build.manifest import MANIFEST_FILENAME

        templates = tmp_path / "templates"
        copy = templates / relative
        copy.parent.mkdir(parents=True, exist_ok=True)
        if source.is_dir():
            shutil.copytree(source, copy)
        else:
            shutil.copy2(source, copy)
        env = jinja2.Environment(loader=jinja2.FileSystemLoader(str(templates)))
        project = tmp_path / "project"
        project.mkdir()
        (project / MANIFEST_FILENAME).write_text(json.dumps({}), encoding="utf-8")
        update_manifest_add_user_owned(
            project, SimpleNamespace(template_root=templates, jinja_env=env), {}, name
        )
        return templates, env, project, copy

    def _claim_postgresql(self, tmp_path: Path):
        from osprey.cli.templates.manager import TemplateManager

        source = TemplateManager().template_root / "services" / "postgresql"
        return self._claim(tmp_path, "services/postgresql", source, "services/postgresql")

    def test_unchanged_service_template_reports_no_drift(self, tmp_path: Path):
        from osprey.cli.templates.claude_code import check_user_owned_drift

        templates, env, project, _ = self._claim_postgresql(tmp_path)

        assert check_user_owned_drift(templates, env, project, {}) == []

    def test_changed_service_template_reports_drift(self, tmp_path: Path):
        from osprey.cli.templates.claude_code import check_user_owned_drift

        templates, env, project, copy = self._claim_postgresql(tmp_path)
        compose = copy / "docker-compose.yml.j2"
        compose.write_text(
            compose.read_text(encoding="utf-8") + "# framework change\n", encoding="utf-8"
        )

        assert check_user_owned_drift(templates, env, project, {}) == ["services/postgresql"]

    def test_added_file_in_service_template_reports_drift(self, tmp_path: Path):
        from osprey.cli.templates.claude_code import check_user_owned_drift

        templates, env, project, copy = self._claim_postgresql(tmp_path)
        (copy / "20-extra.sh").write_text("echo extra\n", encoding="utf-8")

        assert check_user_owned_drift(templates, env, project, {}) == ["services/postgresql"]

    def test_claimed_claude_code_file_still_reports_drift(self, tmp_path: Path):
        from osprey.cli.templates.claude_code import check_user_owned_drift
        from osprey.cli.templates.manager import TemplateManager

        relative = "claude_code/claude/rules/error-handling.md"
        source = TemplateManager().template_root / relative
        templates, env, project, copy = self._claim(
            tmp_path, "rules/error-handling", source, relative
        )

        assert check_user_owned_drift(templates, env, project, {}) == []

        copy.write_text(copy.read_text(encoding="utf-8") + "\nframework change\n", encoding="utf-8")

        assert check_user_owned_drift(templates, env, project, {}) == ["rules/error-handling"]
