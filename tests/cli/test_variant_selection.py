"""Tests for the host-local overlay-variant setting.

Covers the four resolution outcomes (`.env.variant` absent, named-and-resolved,
named-with-no-variants-in-repo, named-unknown), the non-fatal git-tracked probe
and its three answers (tracked, untracked, could not check), and the two
containment properties the design rests on: the setting file is not a member of
the env chain, and the `.gitignore` `osprey init` authors already covers it.

`TestBuildIntegration` is the other half: the same repo, built twice with two
different settings, must produce the two renders the overlays describe — which
is the whole point of the feature and the only test that proves the setting
reaches `osprey build` at all.
"""

from __future__ import annotations

import contextlib
import json
import logging
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml
from click.testing import CliRunner, Result

from osprey.cli import variant_selection as variant_selection_module
from osprey.cli.build_profile import compute_profile_hash, resolve_build_document
from osprey.cli.init_cmd import _repo_gitignore
from osprey.cli.profile_conventions import unknown_root_entries
from osprey.cli.repo_resolver import PROFILE_FILENAME
from osprey.cli.validate_cmd import validate
from osprey.cli.variant_selection import (
    VARIANT_DIRNAME,
    VARIANT_SETTING_FILENAME,
    VARIANT_SETTING_KEY,
    VariantSelection,
    active_variant_overlay,
    known_variants,
    read_variant_setting,
    resolve_variant_selection,
    variant_setting_path,
)
from osprey.deployment import staleness
from osprey.deployment.staleness import DriftState, check_drift, profile_fingerprint
from osprey.utils.workspace import TIERS_DIRNAME
from osprey_connectors.dotenv import ENV_CHAIN_FILENAMES
from osprey_connectors.errors import BuildProfileError
from tests._builds import Restorable, strip_machine
from tests._scoped_stdlib import no_child_process, scoped
from tests.cli._lifecycle_build import invoke_build_in, rendered_config, stub_build
from tests.fixtures.lifecycle_repo import (
    EXEMPLAR_DIRNAME,
    build_exemplar_repo,
    preserved_environ,
)

#: How long git is given to answer the tracked probe here. The probe's own
#: ceiling is sized for one build on an idle host; under the parallel sweep a
#: starved host can take longer than that just to start git, which turns an
#: "untracked" answer into "could not check" and fails a test for the host.
_GIT_ANSWERS_WITHIN_S = 120.0


@pytest.fixture(autouse=True)
def _git_answers_on_a_loaded_host(monkeypatch: pytest.MonkeyPatch) -> None:
    """Every probe in this module waits :data:`_GIT_ANSWERS_WITHIN_S` for git."""
    monkeypatch.setattr(variant_selection_module, "_GIT_PROBE_TIMEOUT_S", _GIT_ANSWERS_WITHIN_S)


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    """A deployment repo root with a tracked ``profile.yml`` and nothing else."""
    (tmp_path / "profile.yml").write_text("name: demo\n", encoding="utf-8")
    return tmp_path


def write_setting(repo: Path, text: str) -> Path:
    path = repo / VARIANT_SETTING_FILENAME
    path.write_text(text, encoding="utf-8")
    return path


def define_variants(repo: Path, *names: str) -> None:
    root = repo / VARIANT_DIRNAME
    root.mkdir(exist_ok=True)
    for name in names:
        (root / f"{name}.yml").write_text(f"# {name}\n", encoding="utf-8")


#: The tests whose subject is the real git probe; only they start git, serially.
_REAL_GIT_GROUP = "real-git-probe"


@pytest.fixture(autouse=True)
def _git_answers_untracked(
    request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch
) -> list[list[str]]:
    """Answer the git-tracked probe "untracked" outside the real-git group.

    Returns the argument list of every probe the stand-in answered.
    """
    calls: list[list[str]] = []
    marker = request.node.get_closest_marker("xdist_group")
    if marker is not None:
        group = marker.args[0] if marker.args else marker.kwargs.get("name")
        if group == _REAL_GIT_GROUP:
            return calls

    def fake(args: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        calls.append(list(args))
        return subprocess.CompletedProcess(args, 1, "", "")

    scoped(monkeypatch, "osprey.cli.variant_selection", "subprocess", run=fake)
    return calls


class TestReadSetting:
    """``read_variant_setting`` — what the file says, in env-file syntax."""

    def test_absent_file_is_no_variant(self, repo: Path) -> None:
        assert read_variant_setting(repo) is None

    @pytest.mark.parametrize(
        ("content", "expected"),
        [
            pytest.param(f"{VARIANT_SETTING_KEY}=teststand\n", "teststand", id="reads-the-key"),
            # Comments, an ``export`` prefix, and quoted values, like any ``.env``.
            pytest.param(
                f'# which overlay this host builds\nexport {VARIANT_SETTING_KEY}="control-room"\n',
                "control-room",
                id="env-file-syntax-is-honored",
            ),
            pytest.param(
                f"SOMETHING_ELSE=1\n{VARIANT_SETTING_KEY}=teststand\n",
                "teststand",
                id="other-keys-are-ignored",
            ),
            pytest.param("# nothing selected yet\n", None, id="file-without-the-key-is-no-variant"),
            # An emptied setting means "build the tracked profile", not a variant named ''.
            pytest.param(f"{VARIANT_SETTING_KEY}=\n", None, id="empty-value-is-no-variant"),
        ],
    )
    def test_reads_what_the_file_says(self, repo: Path, content: str, expected: str | None) -> None:
        write_setting(repo, content)
        assert read_variant_setting(repo) == expected

    def test_setting_path_is_at_the_repo_root(self, repo: Path) -> None:
        assert variant_setting_path(repo) == repo / VARIANT_SETTING_FILENAME


class TestKnownVariants:
    """``known_variants`` — the ``profiles/*.yml`` set, and only that."""

    def test_no_directory_is_no_variants(self, repo: Path) -> None:
        assert known_variants(repo) == []

    def test_sorted_stems(self, repo: Path) -> None:
        define_variants(repo, "teststand", "control-room")
        assert known_variants(repo) == ["control-room", "teststand"]

    def test_non_yml_entries_are_not_variants(self, repo: Path) -> None:
        define_variants(repo, "teststand")
        (repo / VARIANT_DIRNAME / "README.md").write_text("notes\n", encoding="utf-8")
        (repo / VARIANT_DIRNAME / "nested").mkdir()
        assert known_variants(repo) == ["teststand"]


class TestResolution:
    """``resolve_variant_selection`` — the four outcomes."""

    def test_no_setting_selects_nothing(self, repo: Path) -> None:
        define_variants(repo, "teststand")
        selection = resolve_variant_selection(repo)
        assert selection == VariantSelection(name=None, path=None)
        assert not selection.selected

    def test_named_variant_resolves_to_its_overlay(self, repo: Path) -> None:
        define_variants(repo, "teststand", "control-room")
        write_setting(repo, f"{VARIANT_SETTING_KEY}=teststand\n")

        selection = resolve_variant_selection(repo)

        assert selection.name == "teststand"
        assert selection.path == repo / VARIANT_DIRNAME / "teststand.yml"
        assert selection.path is not None and selection.path.is_file()
        assert selection.selected
        assert selection.notices == ()

    def test_unknown_variant_raises_listing_the_known_ones(self, repo: Path) -> None:
        define_variants(repo, "teststand", "control-room")
        write_setting(repo, f"{VARIANT_SETTING_KEY}=staging\n")

        with pytest.raises(BuildProfileError) as excinfo:
            resolve_variant_selection(repo)

        message = str(excinfo.value)
        assert "staging" in message
        assert "teststand" in message
        assert "control-room" in message
        assert VARIANT_SETTING_KEY in message

    def test_setting_without_variants_in_repo_is_a_notice_not_an_error(
        self, repo: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        """The repo dropped its variants; the tracked profile still builds."""
        write_setting(repo, f"{VARIANT_SETTING_KEY}=teststand\n")

        with caplog.at_level(logging.WARNING):
            selection = resolve_variant_selection(repo)

        assert selection.name == "teststand"
        assert selection.path is None
        assert not selection.selected
        assert len(selection.notices) == 1
        assert "defines no variants" in selection.notices[0]
        assert "defines no variants" in caplog.text

    def test_empty_variants_directory_is_the_same_notice(self, repo: Path) -> None:
        (repo / VARIANT_DIRNAME).mkdir()
        write_setting(repo, f"{VARIANT_SETTING_KEY}=teststand\n")

        selection = resolve_variant_selection(repo)

        assert selection.path is None
        assert selection.notices and "defines no variants" in selection.notices[0]

    def test_a_traversing_name_is_refused_as_unknown(self, repo: Path) -> None:
        """Membership is checked against the known set, so a path cannot escape."""
        define_variants(repo, "teststand")
        # The file is there, so only the membership check can refuse it.
        (repo / "outside.yml").write_text("name: outside\n", encoding="utf-8")
        write_setting(repo, f"{VARIANT_SETTING_KEY}=../outside\n")

        with pytest.raises(BuildProfileError) as refused:
            resolve_variant_selection(repo)

        # The unknown-variant refusal: the name asked for, and the known set it is not in.
        assert "'../outside'" in str(refused.value)
        assert "teststand" in str(refused.value)

    def test_the_overlay_tests_start_no_git(
        self, repo: Path, _git_answers_untracked: list[list[str]]
    ) -> None:
        """Outside the real-git group the probe is answered without a child process."""
        define_variants(repo, "teststand")
        write_setting(repo, f"{VARIANT_SETTING_KEY}=teststand\n")

        with no_child_process() as started:
            selection = resolve_variant_selection(repo)

        assert started == []
        assert len(_git_answers_untracked) == 1
        assert _git_answers_untracked[0][:2] == ["git", "ls-files"]
        assert selection.notices == ()


_UNCHECKED = f"could not check whether {VARIANT_SETTING_FILENAME} is tracked by git:"


class TestGitTrackedProbe:
    """The committed-by-accident warning — loud, and never fatal."""

    @pytest.mark.xdist_group(_REAL_GIT_GROUP)
    def test_untracked_setting_is_silent(self, repo: Path) -> None:
        """Git answers "not tracked" (exit 1) inside a real repository."""
        define_variants(repo, "teststand")
        write_setting(repo, f"{VARIANT_SETTING_KEY}=teststand\n")
        _git_init_and_track(repo, VARIANT_SETTING_FILENAME, track=False)

        assert resolve_variant_selection(repo).notices == ()

    @pytest.mark.xdist_group(_REAL_GIT_GROUP)
    def test_no_repository_is_silent(self, repo: Path) -> None:
        """A repo root no git repository encloses has nothing to commit by accident."""
        if any((ancestor / ".git").exists() for ancestor in (repo, *repo.resolve().parents)):
            pytest.skip("a git repository encloses the temp directory")
        define_variants(repo, "teststand")
        write_setting(repo, f"{VARIANT_SETTING_KEY}=teststand\n")

        assert resolve_variant_selection(repo).notices == ()

    @pytest.mark.xdist_group(_REAL_GIT_GROUP)
    def test_tracked_setting_warns_and_still_resolves(
        self, repo: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        define_variants(repo, "teststand")
        write_setting(repo, f"{VARIANT_SETTING_KEY}=teststand\n")
        _git_init_and_track(repo, VARIANT_SETTING_FILENAME)

        with caplog.at_level(logging.WARNING):
            selection = resolve_variant_selection(repo)

        assert selection.selected
        assert len(selection.notices) == 1
        notice = selection.notices[0]
        if notice.startswith("could not check"):
            assert notice in caplog.text
        else:
            assert "tracked by git" in notice
            assert "git rm --cached" in notice
            assert "tracked by git" in caplog.text

    def test_a_missing_git_names_itself(self, repo: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """No git on the host is reported as unchecked, and never fails a build."""
        define_variants(repo, "teststand")
        write_setting(repo, f"{VARIANT_SETTING_KEY}=teststand\n")

        def explode(*args: object, **kwargs: object) -> None:
            raise FileNotFoundError("git")

        scoped(monkeypatch, "osprey.cli.variant_selection", "subprocess", run=explode)

        selection = resolve_variant_selection(repo)

        assert selection.selected
        assert len(selection.notices) == 1
        assert selection.notices[0].startswith(_UNCHECKED)
        assert "git" in selection.notices[0].removeprefix(_UNCHECKED)

    def test_a_git_that_times_out_names_itself(
        self, repo: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        define_variants(repo, "teststand")
        write_setting(repo, f"{VARIANT_SETTING_KEY}=teststand\n")

        def hang(cmd: list[str], **kwargs: object) -> None:
            raise subprocess.TimeoutExpired(cmd, _GIT_ANSWERS_WITHIN_S)

        scoped(monkeypatch, "osprey.cli.variant_selection", "subprocess", run=hang)

        selection = resolve_variant_selection(repo)

        assert selection.selected
        assert len(selection.notices) == 1
        assert selection.notices[0].startswith(_UNCHECKED)
        assert f"{_GIT_ANSWERS_WITHIN_S:g} s" in selection.notices[0]

    def test_an_unexpected_git_exit_inside_a_repo_names_itself(
        self, repo: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        define_variants(repo, "teststand")
        write_setting(repo, f"{VARIANT_SETTING_KEY}=teststand\n")
        (repo / ".git").mkdir()

        def fail(args: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
            return subprocess.CompletedProcess(args, 128, "", "fatal: boom\n")

        scoped(monkeypatch, "osprey.cli.variant_selection", "subprocess", run=fail)

        selection = resolve_variant_selection(repo)

        assert selection.selected
        assert len(selection.notices) == 1
        assert selection.notices[0].startswith(_UNCHECKED)
        assert "git exited 128: fatal: boom" in selection.notices[0]


class TestContainment:
    """The two properties that keep the setting out of everything else."""

    def test_setting_file_is_not_in_the_env_chain(self) -> None:
        """It picks a profile layer; it is not a variable a deployment reads."""
        assert VARIANT_SETTING_FILENAME not in ENV_CHAIN_FILENAMES

    def test_init_gitignore_covers_and_documents_the_setting(self) -> None:
        gitignore = _repo_gitignore()
        assert "/.env*" in gitignore
        assert VARIANT_SETTING_FILENAME in gitignore
        assert VARIANT_SETTING_KEY in gitignore
        assert f"!/{VARIANT_SETTING_FILENAME}" not in gitignore


#: Two overlays that differ in one visible key each, so a render can be told
#: apart from the other by reading `build/config.yml` alone.
#: The second also adds a service, which only the deployment may carry.
TESTSTAND_OVERLAY = """\
config:
  system.timezone: America/Los_Angeles
  web.theme: dark
"""

CONTROL_ROOM_OVERLAY = """\
config:
  system.timezone: Etc/UTC
  web.theme: light
services:
  archive_extra:
    template: osprey.archive
"""


#: A variant that arms a service, the shape a write-armed host variant takes.
SERVICE_OVERLAY = TESTSTAND_OVERLAY + "services:\n  archive_extra:\n    template: osprey.archive\n"


def _write_variant(repo: Path, name: str, body: str) -> None:
    root = repo / VARIANT_DIRNAME
    root.mkdir(exist_ok=True)
    (root / f"{name}.yml").write_text(body, encoding="utf-8")


class TestBuildIntegration:
    """``osprey build`` renders what THIS host's setting selects."""

    @staticmethod
    def _select(repo: Path, host: str) -> Result:
        """Build *repo* with *host* selected."""
        write_setting(repo, f"{VARIANT_SETTING_KEY}={host}\n")
        with preserved_environ():
            built = invoke_build_in(repo)
        assert built.exit_code == 0, built.output
        return built

    @pytest.fixture(scope="class")
    def _built_for_teststand(self, tmp_path_factory: pytest.TempPathFactory) -> Restorable:
        """The exemplar repo with two host variants, built once with ``teststand`` selected.

        It holds no machine: an overlay lays over the profile, never over that.
        """

        def make(parent: Path) -> tuple[Path, Result]:
            repo = build_exemplar_repo(parent / EXEMPLAR_DIRNAME)
            strip_machine(repo)
            _write_variant(repo, "teststand", TESTSTAND_OVERLAY)
            _write_variant(repo, "control-room", CONTROL_ROOM_OVERLAY)
            return repo, self._select(repo, "teststand")

        return Restorable(tmp_path_factory.mktemp("variants"), make)

    @pytest.fixture(scope="class")
    def _built_for_control_room(
        self, _built_for_teststand: Restorable, tmp_path_factory: pytest.TempPathFactory
    ) -> Restorable:
        """A copy of the ``teststand`` build, built again with ``control-room`` selected."""

        def make(parent: Path) -> tuple[Path, Result]:
            repo = parent / EXEMPLAR_DIRNAME
            shutil.copytree(_built_for_teststand.restore(), repo, symlinks=True)
            return repo, self._select(repo, "control-room")

        return Restorable(tmp_path_factory.mktemp("variants"), make)

    @pytest.fixture
    def variant_repo(self, _built_for_teststand: Restorable) -> Path:
        """That build, put back as it was made for each test."""
        return _built_for_teststand.restore()

    @pytest.fixture
    def control_room_repo(self, _built_for_control_room: Restorable) -> Path:
        """The same repo, built over that with ``control-room`` selected."""
        return _built_for_control_room.restore()

    def test_two_settings_from_one_repo_produce_the_two_renders(
        self, variant_repo: Path, control_room_repo: Path
    ) -> None:
        """The feature, end to end: same source, two hosts, two builds."""
        teststand = rendered_config(variant_repo)
        control_room = rendered_config(control_room_repo)

        assert teststand["system"]["timezone"] == "America/Los_Angeles"
        assert teststand["web"]["theme"] == "dark"
        assert control_room["system"]["timezone"] == "Etc/UTC"
        assert control_room["web"]["theme"] == "light"

    def test_no_setting_builds_the_tracked_profile(self, variant_repo: Path) -> None:
        """Variants in the repo change nothing until a host selects one."""
        variant_setting_path(variant_repo).unlink()

        result = invoke_build_in(variant_repo)

        assert result.exit_code == 0, result.output
        config = rendered_config(variant_repo)
        assert config["web"]["theme"] == "light"
        assert config["system"]["timezone"] != "America/Los_Angeles"

    def test_the_overlay_only_overrides_what_it_names(self, variant_repo: Path) -> None:
        """A layer, not a replacement: the tracked profile still supplies the rest.

        ``control_system.type`` is the un-named key here — the overlay says
        nothing about it, so it stays whatever the tracked profile baselined,
        which for the exemplar is the live stand-in."""
        config = rendered_config(variant_repo)
        assert config["control_system"]["type"] == "virtual_accelerator"
        assert config["project_name"] == variant_repo.name

    def test_the_selected_variant_is_named_in_the_build_output(
        self, _built_for_teststand: Restorable
    ) -> None:
        """An operator reading a render must be told which host shape it is."""
        _built_for_teststand.restore()

        assert "host variant teststand" in _built_for_teststand.made.output

    def test_an_unknown_variant_stops_the_build(
        self, variant_repo: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        """And leaves the previous ``build/`` alone, like every other refusal."""
        before = rendered_config(variant_repo)

        write_setting(variant_repo, f"{VARIANT_SETTING_KEY}=staging\n")
        with caplog.at_level(logging.ERROR):
            result = invoke_build_in(variant_repo)

        assert result.exit_code != 0
        # The refusal reaches the operator through the build's error channel,
        # naming both the variant asked for and the ones that would work.
        assert "staging" in caplog.text
        assert "teststand" in caplog.text
        assert rendered_config(variant_repo) == before

    def test_a_real_build_stamps_a_fingerprint_that_covers_its_variant(
        self, variant_repo: Path
    ) -> None:
        """Stamp side and check side agree, and both see the overlay.

        The end of the finding this test exists for: the build's own manifest,
        not a stubbed one, must read CLEAN right after it is written and stale
        as soon as the overlay it rendered from moves.
        """
        assert check_drift(variant_repo).state is DriftState.CLEAN

        _write_variant(
            variant_repo,
            "teststand",
            TESTSTAND_OVERLAY.replace("America/Los_Angeles", "America/New_York"),
        )

        assert check_drift(variant_repo).state is DriftState.DRIFT

    def test_switching_hosts_makes_the_existing_build_stale(self, variant_repo: Path) -> None:
        """Otherwise ``osprey up`` starts the other host's render without a word."""
        write_setting(variant_repo, f"{VARIANT_SETTING_KEY}=control-room\n")

        assert check_drift(variant_repo).state is DriftState.DRIFT

    def test_the_variants_directory_is_not_an_unrecognized_entry(self, variant_repo: Path) -> None:
        """``profiles/`` is SOURCE material, so no build warns about it."""
        assert unknown_root_entries(variant_repo) == []

    def test_a_variant_reaches_the_renders_too(self, variant_repo: Path) -> None:
        """A render ships in the same stack, so it is built for the same host."""
        renders = sorted((variant_repo / TIERS_DIRNAME).glob("*.yml"))
        if not renders:
            pytest.skip("the exemplar repo carries no layers")
        rendered = variant_repo / "build" / f"{variant_repo.name}-{renders[0].stem}"
        config = yaml.safe_load((rendered / "config.yml").read_text(encoding="utf-8"))
        assert config["system"]["timezone"] == "America/Los_Angeles"

    def test_a_variant_that_adds_a_service_overlays_the_deployment_not_the_layers(
        self, control_room_repo: Path
    ) -> None:
        """A variant's ``services:`` is the deployment's, never a login's.

        The overlay lays over ``profile.yml``; each login render sees it
        through that root and is then attached, so it runs no service of its
        own. Before, the overlay was merged into each layer FILE, and every
        login was refused for a ``services:`` key it never spelled.
        """
        layers = sorted((control_room_repo / TIERS_DIRNAME).glob("*.yml"))
        assert layers, "the exemplar repo carries logins"
        # The deployment runs the variant's service ...
        assert "archive_extra" in (control_room_repo / "build" / "config.yml").read_text()
        for layer in layers:
            rendered = control_room_repo / "build" / f"{control_room_repo.name}-{layer.stem}"
            text = (rendered / "config.yml").read_text(encoding="utf-8")
            # ... each render sees the variant through its root ...
            assert yaml.safe_load(text)["system"]["timezone"] == "Etc/UTC", layer.name
            # ... and stays attached: the variant's service is not its own.
            assert "archive_extra" not in text, layer.name


def _overlay(repo: Path, name: str) -> Path:
    return repo / VARIANT_DIRNAME / f"{name}.yml"


class TestActiveOverlay:
    """``active_variant_overlay`` — the quiet reading the fingerprint uses."""

    def test_no_setting_selects_nothing(self, repo: Path) -> None:
        define_variants(repo, "teststand")
        assert active_variant_overlay(repo) is None

    def test_the_selected_overlay(self, repo: Path) -> None:
        define_variants(repo, "teststand", "control-room")
        write_setting(repo, f"{VARIANT_SETTING_KEY}=teststand\n")
        assert active_variant_overlay(repo) == _overlay(repo, "teststand")

    def test_an_unhonorable_name_is_quiet_rather_than_fatal(self, repo: Path) -> None:
        """The build refuses on it; the fingerprint must still be computable."""
        define_variants(repo, "teststand")
        write_setting(repo, f"{VARIANT_SETTING_KEY}=staging\n")
        assert active_variant_overlay(repo) is None

    def test_a_directory_that_is_not_a_repo_selects_nothing(self, tmp_path: Path) -> None:
        assert active_variant_overlay(tmp_path / TIERS_DIRNAME) is None


class TestFingerprintFollowsTheVariant:
    """The drift fingerprint covers the overlay THIS host builds.

    Without this, the overlay is the one build input nothing hashes: an operator
    edits ``profiles/teststand.yml``, or points ``.env.variant`` at another
    host's overlay, and every staleness check still says the render is current.
    """

    def _hash(self, repo: Path) -> str | None:
        return compute_profile_hash(repo / PROFILE_FILENAME)

    def test_variants_alone_do_not_move_the_hash(self, repo: Path) -> None:
        """Nothing selected, nothing folded — no repo is invalidated by the feature."""
        before = self._hash(repo)
        define_variants(repo, "teststand", "control-room")
        assert self._hash(repo) == before

    def test_selecting_a_variant_moves_the_hash(self, repo: Path) -> None:
        define_variants(repo, "teststand")
        before = self._hash(repo)
        write_setting(repo, f"{VARIANT_SETTING_KEY}=teststand\n")
        assert self._hash(repo) != before

    def test_editing_the_selected_overlay_moves_the_hash(self, repo: Path) -> None:
        define_variants(repo, "teststand", "control-room")
        write_setting(repo, f"{VARIANT_SETTING_KEY}=teststand\n")
        before = self._hash(repo)

        _overlay(repo, "teststand").write_text("config:\n  web.theme: dark\n", encoding="utf-8")

        assert self._hash(repo) != before

    def test_editing_an_unselected_overlay_does_not(self, repo: Path) -> None:
        """Another host's overlay is not an input to this host's render."""
        define_variants(repo, "teststand", "control-room")
        write_setting(repo, f"{VARIANT_SETTING_KEY}=teststand\n")
        before = self._hash(repo)

        _overlay(repo, "control-room").write_text("config:\n  web.theme: dark\n", encoding="utf-8")

        assert self._hash(repo) == before

    def test_switching_between_identical_overlays_moves_the_hash(self, repo: Path) -> None:
        """The SELECTION is part of the fingerprint, not only the bytes it names."""
        define_variants(repo, "teststand")
        (repo / VARIANT_DIRNAME / "control-room.yml").write_text("# teststand\n", encoding="utf-8")
        assert (
            _overlay(repo, "teststand").read_bytes() == _overlay(repo, "control-room").read_bytes()
        )
        write_setting(repo, f"{VARIANT_SETTING_KEY}=teststand\n")
        before = self._hash(repo)

        write_setting(repo, f"{VARIANT_SETTING_KEY}=control-room\n")

        assert self._hash(repo) != before

    def test_an_unhonorable_name_hashes_as_the_tracked_profile(self, repo: Path) -> None:
        """A name the repo cannot honor is a refusal at build time, not a hash."""
        define_variants(repo, "teststand")
        before = self._hash(repo)
        write_setting(repo, f"{VARIANT_SETTING_KEY}=staging\n")
        assert self._hash(repo) == before

    def test_the_selected_overlay_is_named_in_the_key_digests(self, repo: Path) -> None:
        """So a refusal can point at the file the operator edited."""
        define_variants(repo, "teststand", "control-room")
        write_setting(repo, f"{VARIANT_SETTING_KEY}=teststand\n")

        fingerprint = profile_fingerprint(repo / PROFILE_FILENAME)

        assert fingerprint is not None
        keys = set(fingerprint.key_digests)
        assert f"{staleness.MATERIAL_PREFIX}{VARIANT_DIRNAME}/teststand.yml" in keys
        assert f"{staleness.MATERIAL_PREFIX}{VARIANT_DIRNAME}/control-room.yml" not in keys


def _stamp_build(repo: Path) -> Path:
    """A ``build/`` stamped exactly as a build of *repo* would stamp it now.

    Both halves of the provenance the drift check reads: the fingerprint itself
    and the per-key digests that name what moved. Written from the same
    functions the build calls, which is the property under test — a stamp side
    that computed the fingerprint differently from the check side would report
    every build as drifted, or none.
    """
    build_dir = stub_build(repo)
    fingerprint = profile_fingerprint(repo / PROFILE_FILENAME)
    assert fingerprint is not None
    manifest_path = build_dir / ".osprey-manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["creation"][staleness.KEY_DIGESTS_MANIFEST_KEY] = fingerprint.key_digests
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    return build_dir


class TestVariantDrift:
    """``osprey up``'s gate, over a repo that builds a host overlay."""

    @pytest.fixture
    def variant_repo(self, repo: Path) -> Path:
        define_variants(repo, "teststand", "control-room")
        write_setting(repo, f"{VARIANT_SETTING_KEY}=teststand\n")
        return repo

    def test_a_stamped_variant_build_is_clean(self, variant_repo: Path) -> None:
        _stamp_build(variant_repo)
        assert check_drift(variant_repo).state is DriftState.CLEAN

    def test_editing_the_selected_overlay_is_drift(self, variant_repo: Path) -> None:
        _stamp_build(variant_repo)

        _overlay(variant_repo, "teststand").write_text(
            "config:\n  web.theme: dark\n", encoding="utf-8"
        )

        report = check_drift(variant_repo)
        assert report.state is DriftState.DRIFT
        # And the refusal names the file that moved, not "files the profile
        # points at" — the operator is one directory away from the fix.
        assert f"{VARIANT_DIRNAME}/teststand.yml" in report.changed_keys

    def test_switching_the_setting_is_drift(self, variant_repo: Path) -> None:
        """``build/`` holds the other host's render until it is rebuilt."""
        _stamp_build(variant_repo)

        write_setting(variant_repo, f"{VARIANT_SETTING_KEY}=control-room\n")

        assert check_drift(variant_repo).state is DriftState.DRIFT

    def test_dropping_the_setting_is_drift(self, variant_repo: Path) -> None:
        _stamp_build(variant_repo)

        variant_setting_path(variant_repo).unlink()

        assert check_drift(variant_repo).state is DriftState.DRIFT

    def test_editing_an_unselected_overlay_is_not_drift(self, variant_repo: Path) -> None:
        """No host builds it here, so it cannot make this build stale."""
        _stamp_build(variant_repo)

        _overlay(variant_repo, "control-room").write_text(
            "config:\n  web.theme: dark\n", encoding="utf-8"
        )

        assert check_drift(variant_repo).state is DriftState.CLEAN

    def test_a_repo_without_variants_is_unaffected(self, repo: Path) -> None:
        """The no-variant path is byte-for-byte the behaviour it always had."""
        _stamp_build(repo)
        assert check_drift(repo).state is DriftState.CLEAN

        (repo / PROFILE_FILENAME).write_text("name: renamed\n", encoding="utf-8")

        assert check_drift(repo).state is DriftState.DRIFT


class TestVariantOverlaysTheDeployment:
    """A host variant lays over ``profile.yml``; a tier or app sees it through
    that root and is judged only on what its own file spells."""

    @pytest.fixture
    def armed_repo(self, lifecycle_repo: Path) -> Path:
        _write_variant(lifecycle_repo, "armed", SERVICE_OVERLAY)
        write_setting(lifecycle_repo, f"{VARIANT_SETTING_KEY}=armed\n")
        return lifecycle_repo

    @pytest.mark.parametrize("layer", ["tiers/readonly.yml", "tiers/logbook.yml"])
    def test_a_layer_resolves_attached_over_the_varied_root(
        self, armed_repo: Path, layer: str
    ) -> None:
        overlay = _overlay(armed_repo, "armed")

        root = resolve_build_document(armed_repo / PROFILE_FILENAME, None, (overlay,))
        resolved = resolve_build_document(armed_repo / layer, None, (overlay,))

        assert "archive_extra" in root.profile.services
        assert resolved.profile.services == {}
        assert resolved.profile.deploy_services is False

    def test_a_layer_spelling_services_itself_is_still_refused(self, armed_repo: Path) -> None:
        tier = armed_repo / TIERS_DIRNAME / "readonly.yml"
        tier.write_text(
            tier.read_text(encoding="utf-8") + "services:\n  mine:\n    template: osprey.archive\n",
            encoding="utf-8",
        )

        with pytest.raises(BuildProfileError, match="tiers/readonly.yml spells 'services'"):
            resolve_build_document(tier, None, (_overlay(armed_repo, "armed"),))

    def test_a_shared_logins_own_model_outranks_a_variants(self, lifecycle_repo: Path) -> None:
        """The variant reaches a login as host facts; the login's ``model:`` still wins."""
        _write_variant(lifecycle_repo, "armed", SERVICE_OVERLAY + "model: claude-sonnet-5\n")
        app = lifecycle_repo / "tiers" / "logbook.yml"
        app.write_text(app.read_text(encoding="utf-8") + "\nmodel: claude-haiku-4-5\n")
        overlay = _overlay(lifecycle_repo, "armed")

        root = resolve_build_document(lifecycle_repo / PROFILE_FILENAME, None, (overlay,))
        resolved = resolve_build_document(app, None, (overlay,))

        assert root.profile.model == "claude-sonnet-5"
        assert resolved.profile.model == "claude-haiku-4-5"

    def test_a_tier_default_model_is_refused_naming_the_tier(self, armed_repo: Path) -> None:
        tier = armed_repo / TIERS_DIRNAME / "readonly.yml"
        document = yaml.safe_load(tier.read_text(encoding="utf-8"))
        document.setdefault("config", {})["claude_code.default_model"] = "claude-sonnet-5"
        tier.write_text(yaml.safe_dump(document), encoding="utf-8")

        with pytest.raises(BuildProfileError, match=r"Remove it from tiers/readonly\.yml\."):
            resolve_build_document(tier, None, (_overlay(armed_repo, "armed"),))

    def test_selecting_a_variant_moves_a_layers_fingerprint(self, lifecycle_repo: Path) -> None:
        """The render is built over the varied root, so its stamp must see the variant."""
        tier = lifecycle_repo / TIERS_DIRNAME / "readonly.yml"
        _write_variant(lifecycle_repo, "armed", SERVICE_OVERLAY)
        before = compute_profile_hash(tier)

        write_setting(lifecycle_repo, f"{VARIANT_SETTING_KEY}=armed\n")

        assert compute_profile_hash(tier) != before


def _run_validate(runner: CliRunner, repo: Path):
    """Run ``osprey validate`` from *repo*, zero-argument, as an operator would."""
    with contextlib.chdir(repo):
        return runner.invoke(validate, [])


class TestValidateHonorsTheVariant:
    """``osprey validate`` judges the document the build renders, not another.

    Validation that resolved the tracked profile while the build merged an
    overlay would pass on a repo whose real render is broken — and the operator
    would learn it from ``osprey build``, the verb they ran validate to stay
    ahead of.
    """

    def test_the_merged_document_is_what_is_judged(
        self, runner: CliRunner, lifecycle_repo: Path
    ) -> None:
        _write_variant(lifecycle_repo, "teststand", "name: demo-teststand\n")
        write_setting(lifecycle_repo, f"{VARIANT_SETTING_KEY}=teststand\n")

        result = _run_validate(runner, lifecycle_repo)

        assert result.exit_code == 0, result.output
        # The reported name comes from the overlay, so the overlay was merged.
        assert "demo-teststand" in result.output

    def test_the_variant_is_named_the_way_the_build_names_it(
        self, runner: CliRunner, lifecycle_repo: Path
    ) -> None:
        _write_variant(lifecycle_repo, "teststand", TESTSTAND_OVERLAY)
        write_setting(lifecycle_repo, f"{VARIANT_SETTING_KEY}=teststand\n")

        result = _run_validate(runner, lifecycle_repo)

        assert result.exit_code == 0, result.output
        assert f"host variant teststand ({VARIANT_DIRNAME}/teststand.yml" in result.output

    def test_no_setting_judges_the_tracked_profile_silently(
        self, runner: CliRunner, lifecycle_repo: Path
    ) -> None:
        _write_variant(lifecycle_repo, "teststand", "name: demo-teststand\n")

        result = _run_validate(runner, lifecycle_repo)

        assert result.exit_code == 0, result.output
        assert "demo-teststand" not in result.output
        assert "host variant" not in result.output

    def test_an_unknown_variant_is_refused(self, runner: CliRunner, lifecycle_repo: Path) -> None:
        """The same refusal the build gives, at the verb that exists to find it first."""
        _write_variant(lifecycle_repo, "teststand", TESTSTAND_OVERLAY)
        write_setting(lifecycle_repo, f"{VARIANT_SETTING_KEY}=staging\n")

        result = _run_validate(runner, lifecycle_repo)

        assert result.exit_code != 0
        assert "'staging'" in result.output

    def test_the_merged_roster_is_what_is_linted(
        self, runner: CliRunner, lifecycle_repo: Path
    ) -> None:
        """Roster keys that only mean something under the variant's auth method
        are judged on the merged document. The exemplar's tracked roster is
        under ``password``; the overlay arms ``oidc``, which is the one method
        that reads ``oidc_subject`` — so a card carrying both ``access: any``
        and a subject draws its advisory only once the variant is selected."""
        profile = lifecycle_repo / PROFILE_FILENAME
        text = profile.read_text(encoding="utf-8")
        marker = '        display_name: "Control Room (Alice)"\n'
        assert text.count(marker) == 1
        text = text.replace(
            marker, marker + "        access: any\n        oidc_subject: alice@example.org\n"
        )
        profile.write_text(text, encoding="utf-8")
        _write_variant(
            lifecycle_repo,
            "sso",
            "config:\n"
            "  modules.web_terminals:\n"
            "    auth:\n"
            "      method: oidc\n"
            "      allow_insecure_http: true\n"
            "      oidc:\n"
            "        issuer: https://idp.example.org\n",
        )

        tracked = _run_validate(runner, lifecycle_repo)
        write_setting(lifecycle_repo, f"{VARIANT_SETTING_KEY}=sso\n")
        merged = _run_validate(runner, lifecycle_repo)

        assert tracked.exit_code == 0, tracked.output
        assert merged.exit_code == 0, merged.output
        assert "sets access 'any'" not in tracked.output
        assert "sets access 'any'" in merged.output
        assert "'alice'" in merged.output

    @pytest.mark.parametrize("layer", ["tiers/readonly.yml", "tiers/logbook.yml"])
    def test_a_layer_is_judged_over_the_varied_deployment(
        self, runner: CliRunner, lifecycle_repo: Path, layer: str
    ) -> None:
        """A login named directly is judged the way the build renders it:
        over its root with the host variant laid on that root. A variant that
        adds a service is the deployment's, so the layer is not refused for it.
        """
        _write_variant(lifecycle_repo, "armed", SERVICE_OVERLAY)
        write_setting(lifecycle_repo, f"{VARIANT_SETTING_KEY}=armed\n")

        with contextlib.chdir(lifecycle_repo):
            result = runner.invoke(validate, [str(lifecycle_repo / layer)])

        assert result.exit_code == 0, result.output
        assert f"host variant armed ({VARIANT_DIRNAME}/armed.yml" in result.output


def _git_init_and_track(repo: Path, relative: str, *, track: bool = True) -> None:
    """Make ``repo`` a throwaway git repo with ``relative`` tracked (or not), or skip."""
    env = {
        "GIT_CONFIG_GLOBAL": str(repo / ".gitconfig-none"),
        "GIT_CONFIG_SYSTEM": str(repo / ".gitconfig-none"),
        "PATH": "/usr/bin:/bin:/usr/local/bin",
        "HOME": str(repo),
    }
    try:
        steps: list[tuple[str, ...]] = [("init", "--quiet")]
        if track:
            steps.append(("add", "--force", "--", relative))
        for args in steps:
            subprocess.run(
                ["git", *args], cwd=repo, env=env, capture_output=True, check=True, timeout=30
            )
    except (OSError, subprocess.SubprocessError) as exc:
        pytest.skip(f"git unavailable: {exc}")
