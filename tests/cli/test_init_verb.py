"""``osprey init`` — the one path a deployment repo comes into existence by.

The gold-standard repo these tests measure against is the hand-authored
exemplar (``tests/fixtures/lifecycle_repo.py``). Exemplar-first: it was written
by hand, and ``init`` is made to reproduce it.

What "reproduce" can mean is deliberately scoped, because the exemplar pins two
different kinds of thing:

* The files ``init`` AUTHORS — the anchored three-zone ``.gitignore``, the
  README explaining the zones, the ``ops/ci-extra.yml`` include point — are
  compared BYTE FOR BYTE. Those are the repo's own shell, and the exemplar is
  their specification.
* The ``facility/`` and ``web/`` trees are compared on SHAPE alone — ~2 MB
  of packaged bundle against the exemplar's ~20 hand-authored files, which
  exist to pin paths rather than content. Every path the exemplar names must
  be present.
* The files ``init`` RENDERS from packaged material — ``profile.yml``,
  ``the retired layer directory*.yml``, ``.env.example`` — are compared BYTE FOR BYTE too.
  That is the full TR-4 contract: the packaged prose is the exemplar's, down
  to where it wraps, so a preset edit that drifts from the specification
  fails here rather than shipping.
* ``triggers.yml`` is copied from the package rather than rendered, and the
  exemplar reads that same file, so the one thing there is to prove about it
  — that the copy comes through unchanged — is proved where the copy is
  made, in ``test_source_zone_materialization.py``.
"""

from __future__ import annotations

import io
import re
import stat
import subprocess
import sys
from pathlib import Path

import click
import pytest
import yaml
from click.testing import CliRunner
from rich.console import Console

from osprey.cli.init_cmd import (
    _ALREADY_A_REPO,
    _PRESERVED_PROSE,
    CI_EMITTED_PATHS,
    FACILITY_RULE_DIR,
    PRESERVED_BY_FORCE,
    REPO_VERIFY_PATH,
    WRITE_ONCE_DIRS,
    WRITE_ONCE_FILES,
    _settings_row,
    _source_zone_prose,
    _surviving_project_resources,
    init,
)
from osprey.cli.main import cli
from osprey.cli.phase_reporter import PhaseReporter
from osprey.cli.profile_conventions import unknown_root_entries
from osprey.cli.styles import osprey_theme
from osprey.repo_layout import display_path
from osprey.utils.workspace import APPS_DIRNAME, TIERS_DIRNAME
from osprey_connectors.dotenv import parse_dotenv_file
from tests._scoped_stdlib import scoped
from tests.cli._reporters import installed
from tests.fixtures.lifecycle_repo import (
    EXEMPLAR_DIRNAME,
    exemplar_source_files,
)

#: The exemplar's display name — what ``init`` derives from the directory it
#: was given (``als-exemplar`` → ``Als Exemplar``). Spelled out here rather than
#: re-derived, so this file states what the emission should produce instead of
#: reproducing the rule and agreeing with itself either way.
EXEMPLAR_NAME = "Als Exemplar"

#: Files ``init`` authors itself, and therefore the ones the exemplar specifies
#: down to the byte.
AUTHORED_FILES = (".gitignore", "README.md", "ops/ci-extra.yml")


pytestmark = pytest.mark.usefixtures("container_runtime_is_up")


@pytest.fixture(autouse=True)
def _no_harvested_secrets(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep the developer's own exported API keys out of every repo these tests make.

    ``init`` seeds ``.env`` from ``os.environ`` by design, so without this a run
    on a machine with ``ANTHROPIC_API_KEY`` exported writes a real key into
    ``tmp_path`` — and the tests that assert ``.env`` is absent would pass or
    fail depending on whose laptop they run on. The seeding itself is tested
    explicitly, by putting a fake key back.
    """
    from osprey.cli.templates.scaffolding import provider_api_key_entries

    for entry in provider_api_key_entries():
        monkeypatch.delenv(entry["var"], raising=False)


@pytest.fixture(autouse=True)
def _git_identity(monkeypatch: pytest.MonkeyPatch) -> None:
    """Give ``git commit`` an identity, for machines and CI images that have none.

    ``init`` degrades to a note rather than failing when the commit cannot be
    made, which is right for an operator and useless for a test that wants to
    know the commit happened.
    """
    monkeypatch.setenv("GIT_AUTHOR_NAME", "OSPREY")
    monkeypatch.setenv("GIT_AUTHOR_EMAIL", "osprey@example.org")
    monkeypatch.setenv("GIT_COMMITTER_NAME", "OSPREY")
    monkeypatch.setenv("GIT_COMMITTER_EMAIL", "osprey@example.org")


@pytest.fixture(autouse=True)
def _no_repository_above_the_base_temp(
    monkeypatch: pytest.MonkeyPatch, tmp_path_factory: pytest.TempPathFactory
) -> None:
    """Keep the checkout that hosts the run's base temp from enclosing every target.

    ``init`` leaves git alone when a repository already covers the target, and
    finds one by walking up for ``.git`` itself, which ``GIT_CEILING_DIRECTORIES``
    does not reach. A base temp inside a checkout would turn every test here
    into the enclosing-repository case. The real walk still runs; only a
    repository above the base temp is ignored, so one a test makes under
    ``tmp_path`` is still found.
    """
    import osprey.cli.init_cmd as init_cmd

    base = tmp_path_factory.getbasetemp().resolve()
    walk = init_cmd._enclosing_git_dir

    def within_the_base_temp(target: Path) -> Path | None:
        found = walk(target)
        if found is None or not found.resolve().is_relative_to(base):
            return None
        return found

    monkeypatch.setattr(init_cmd, "_enclosing_git_dir", within_the_base_temp)


def run_init(runner: CliRunner, *args: str):
    """Invoke ``osprey init`` and return the result, with tracebacks preserved."""
    return runner.invoke(init, list(args), catch_exceptions=False)


def init_exemplar(runner: CliRunner, target: Path, *extra: str):
    """The canonical invocation — the whole command line the exemplar corresponds to.

    Nothing is set beyond the preset: the deployment's ``project_name`` is
    proposed from the directory and recorded in ``profile.yml``.
    """
    return run_init(runner, str(target), "--preset", "demo", *extra)


def git(repo: Path, *args: str) -> str:
    """Run git in ``repo`` and return its stdout."""
    return subprocess.run(
        ["git", *args], cwd=repo, capture_output=True, text=True, check=True, timeout=60
    ).stdout


# ---------------------------------------------------------------------------
# The emitted shape
# ---------------------------------------------------------------------------


@pytest.fixture
def exemplar_repo(runner: CliRunner, tmp_path: Path) -> Path:
    """A repo ``osprey init`` made, at the exemplar's name and directory."""
    target = tmp_path / EXEMPLAR_DIRNAME
    result = init_exemplar(runner, target)
    assert result.exit_code == 0, result.output
    return target


@pytest.mark.parametrize("name", AUTHORED_FILES)
def test_authored_files_match_the_exemplar_byte_for_byte(exemplar_repo: Path, name: str) -> None:
    assert (
        exemplar_repo.joinpath(name).read_text(encoding="utf-8")
        == (exemplar_source_files(with_ci=False, with_apps=True)[name])
    )


#: The questions the README's last section answers, one heading each.
COMMON_QUESTION_HEADINGS = (
    "### Adding an MCP server of your own",
    "### Adding a panel of your own",
    "### Mounting an extra directory into a web terminal",
)

#: Placeholder syntax the answers QUOTE rather than fill in. Every one of these
#: is a literal brace inside the README's own f-string, and the f-string is the
#: reason they are worth an assertion: an undoubled brace is not a typo that
#: renders oddly, it is a ``KeyError`` on the operator's first ``init``.
QUOTED_PLACEHOLDERS = ("{label", "{current_python_env}", "{project_root}")


def test_the_readme_answers_the_common_questions(exemplar_repo: Path) -> None:
    """The three things an operator goes looking for after their first build.

    Asserted on the emitted file rather than on the builder's source, because
    what is under test is what the operator reads: the section survives the
    f-string, braces and all.
    """
    readme = exemplar_repo.joinpath("README.md").read_text(encoding="utf-8")

    assert "## Common questions" in readme
    assert [heading for heading in COMMON_QUESTION_HEADINGS if heading not in readme] == []
    assert [literal for literal in QUOTED_PLACEHOLDERS if literal not in readme] == []


def test_every_source_path_the_exemplar_names_is_emitted(exemplar_repo: Path) -> None:
    """Shape, not bytes: the exemplar's data tree pins paths, not the whole bundle."""
    missing = sorted(
        relative
        for relative in exemplar_source_files(with_ci=False, with_apps=True)
        if not exemplar_repo.joinpath(relative).exists()
    )
    assert missing == []


# ---------------------------------------------------------------------------
# TR-4 / SC-8
# ---------------------------------------------------------------------------
#
# Both tests below are the whole requirement, asserted in full. The prose they
# police — `profile.yml`, `the retired layer directory*.yml`, `.env.example` and `triggers.yml` —
# is none of it init's own: it comes from the bundled preset's comments, the
# header `build_profile_emit` renders, the project env template and the bundled
# trigger file, so any of those can reintroduce a retired verb.

#: Strings naming a retired command. Any of them in an artifact a fresh
#: deployment ships is an instruction to its operator to run something
#: that does not exist.
RETIRED_VERB_STRINGS = (
    "osprey deploy ",
    "osprey build <",
    "config set-control-system",
    "set-epics-gateway",
    "claude regen",
    "profile try",
)

#: How an emitted artifact spells a verb of the ``profile`` group.
#:
#: The group has live verbs, so the group literal cannot sit in the tuple
#: above. It is a live-command check instead, which trades one axis for
#: another: it does not refuse the group outright, and in exchange it refuses
#: any verb the group does not actually answer to — including one retired or
#: renamed later, the day it goes rather than whenever someone remembers to add
#: its string.
#: The pattern reads lowercase verbs only, so an uppercase spelling or an
#: ``osprey profile --flag`` mention is not matched and not judged.
PROFILE_VERB_MENTION = re.compile(r"osprey profile ([a-z][a-z0-9-]*)")


def _live_profile_verbs() -> frozenset[str]:
    """Every subcommand ``osprey profile`` currently answers to."""
    from osprey.cli.profile_cmd import profile

    return frozenset(profile.commands)


def _emitted_source_files(repo: Path) -> list[Path]:
    """Text files a fresh repo ships, minus the verbatim-copied ``data/`` tree.

    ``data/`` is facility content that a build only ever reads; it is copied
    byte for byte from the bundle and carries no command prose (checked — it
    has zero retired-verb hits today). Excluding it keeps this criterion about
    the artifacts init actually renders.
    """
    return [
        path
        for path in sorted(repo.rglob("*"))
        if path.is_file()
        and ".git" not in path.parts
        and "data" not in path.relative_to(repo).parts[:1]
    ]


def test_no_emitted_artifact_names_a_retired_verb(exemplar_repo: Path) -> None:
    """SC-8: nothing a fresh deployment ships may tell its operator to run a dead verb."""
    offenders = [
        f"{path.relative_to(exemplar_repo)}: {verb!r}"
        for path in _emitted_source_files(exemplar_repo)
        for verb in RETIRED_VERB_STRINGS
        if verb in path.read_text(encoding="utf-8", errors="ignore")
    ]
    assert offenders == []


def test_every_profile_verb_an_emitted_artifact_names_exists(exemplar_repo: Path) -> None:
    """The same rule for the ``profile`` group, checked against the live group."""
    live = _live_profile_verbs()
    offenders = sorted(
        {
            f"{path.relative_to(exemplar_repo)}: 'osprey profile {verb}'"
            for path in _emitted_source_files(exemplar_repo)
            for verb in PROFILE_VERB_MENTION.findall(
                path.read_text(encoding="utf-8", errors="ignore")
            )
            if verb not in live
        }
    )
    assert offenders == []


#: Every file init RENDERS rather than authors or copies verbatim — the whole
#: set the prose rewrite has to reach. All seven are listed because this tuple
#: is the only thing that gates them: a file left out here is a file whose
#: emitter could drift from the exemplar forever without anything going red.
#: One entry per login file, so a newly shipped layer is byte-checked
#: from its first release rather than whenever someone remembers to add it.
RENDERED_FILES = (
    "profile.yml",
    f"{TIERS_DIRNAME}/readonly.yml",
    f"{TIERS_DIRNAME}/readwrite.yml",
    f"{TIERS_DIRNAME}/admin.yml",
    f"{TIERS_DIRNAME}/logbook.yml",
    f"{TIERS_DIRNAME}/knowledge.yml",
    f"{TIERS_DIRNAME}/channel-finder.yml",
    ".env.example",
)


def test_rendered_files_match_the_exemplar_byte_for_byte(exemplar_repo: Path) -> None:
    """TR-4 in full: init emits the exemplar, down to the byte, for what it renders."""
    expected = exemplar_source_files(with_ci=False, with_apps=True)
    differing = [
        name
        for name in RENDERED_FILES
        if exemplar_repo.joinpath(name).read_text(encoding="utf-8") != expected[name]
    ]
    assert differing == []


def test_the_preset_lists_one_application_and_init_copies_it(exemplar_repo: Path) -> None:
    """``demo`` turns ``panel-builder`` on, so init copies that application and no other."""
    assert [path.name for path in (exemplar_repo / APPS_DIRNAME).iterdir()] == ["panel-builder"]
    assert (exemplar_repo / APPS_DIRNAME / "panel-builder" / "app.yml").is_file()


def test_source_lives_at_the_repo_root(exemplar_repo: Path) -> None:
    """No ``profile/`` nesting: the repo root IS the profile root."""
    assert (exemplar_repo / "profile.yml").is_file()
    assert not (exemplar_repo / "profile").exists()


def test_state_zone_is_created_empty(exemplar_repo: Path) -> None:
    """``var/`` exists and holds nothing — not even a ``.gitkeep``.

    A marker file would be git-ignored along with the directory, and would be
    the one thing ``osprey reset``'s wipe had to work around.
    """
    assert not (exemplar_repo / "var" / "audit").exists()
    for relative in ("var/agent_data",):
        state_dir = exemplar_repo / relative
        assert state_dir.is_dir()
        assert list(state_dir.iterdir()) == []


def test_build_zone_is_not_created(exemplar_repo: Path) -> None:
    """``build/`` appears on the first build. Nothing derived exists before one."""
    assert not (exemplar_repo / "build").exists()


def test_no_unknown_root_entries(exemplar_repo: Path) -> None:
    """SC-9: a freshly init'ed repo builds without a single layout warning."""
    assert unknown_root_entries(exemplar_repo) == []


def test_emitted_profile_resolves(exemplar_repo: Path) -> None:
    """The profile the loader gets back is the one that was written.

    This is what makes ``image_source``'s single home a fact rather than a
    convention: a profile stating it in both places is rejected by the parser,
    so a resolving profile has exactly one.
    """
    from osprey.cli.build_profile import resolve_build_profile

    resolved, profile_dir = resolve_build_profile(exemplar_repo / "profile.yml", None)
    resolved.validate(profile_dir)
    assert resolved.name == EXEMPLAR_NAME
    assert profile_dir == exemplar_repo


def test_render_catalog_stores_only_each_renders_source(exemplar_repo: Path) -> None:
    """The profile names no render: each tier and app file is its own source.

    ``osprey build`` derives every render's ``project``/``project_path`` from
    the files in ``tiers/`` and from ``project_name``, and writes them into
    ``build/config.yml``, so a catalog in the profile would be a second home
    for one fact. The roster names a tier per person and the logins it shares,
    and every name it uses has its file.
    """
    profile = yaml.safe_load((exemplar_repo / "profile.yml").read_text(encoding="utf-8"))
    web_terminals = profile["config"]["modules.web_terminals"]

    assert "renders" not in web_terminals
    assert sorted(p.stem for p in (exemplar_repo / TIERS_DIRNAME).iterdir()) == [
        "admin",
        "channel-finder",
        "knowledge",
        "logbook",
        "readonly",
        "readwrite",
    ]
    tiers = {web_terminals["default_tier"], *(user["tier"] for user in web_terminals["users"])}
    for tier in tiers:
        assert (exemplar_repo / TIERS_DIRNAME / f"{tier}.yml").is_file(), tier
    assert web_terminals["shared"] == ["logbook", "knowledge", "channel-finder"]
    for app in web_terminals["shared"]:
        assert (exemplar_repo / TIERS_DIRNAME / f"{app}.yml").is_file(), app


def test_init_records_the_folder_name_as_project_name(exemplar_repo: Path) -> None:
    profile = yaml.safe_load((exemplar_repo / "profile.yml").read_text(encoding="utf-8"))
    assert profile["project_name"] == EXEMPLAR_DIRNAME
    assert profile["name"] == "Als Exemplar"


def test_init_proposes_the_compose_spelling_of_the_folder(
    runner: CliRunner, tmp_path: Path
) -> None:
    target = tmp_path / "My.Facility Repo"

    result = run_init(runner, str(target), "--preset", "hello-world", "--no-git")

    assert result.exit_code == 0, result.output
    profile = yaml.safe_load((target / "profile.yml").read_text(encoding="utf-8"))
    assert profile["project_name"] == "myfacilityrepo"


def test_init_takes_a_stated_project_name(runner: CliRunner, tmp_path: Path) -> None:
    target = tmp_path / "checkout"

    result = run_init(
        runner, str(target), "--preset", "hello-world", "--no-git", "--set", "project_name=demo"
    )

    assert result.exit_code == 0, result.output
    profile = yaml.safe_load((target / "profile.yml").read_text(encoding="utf-8"))
    assert profile["project_name"] == "demo"


def test_init_refuses_a_stated_name_compose_would_rewrite(
    runner: CliRunner, tmp_path: Path
) -> None:
    target = tmp_path / "checkout"

    result = runner.invoke(
        init, [str(target), "--preset", "hello-world", "--no-git", "--set", "project_name=My.Demo"]
    )

    assert result.exit_code != 0
    assert "project_name: mydemo" in result.output
    assert not target.exists()


def test_the_profile_names_no_data_tree(exemplar_repo: Path) -> None:
    profile = yaml.safe_load((exemplar_repo / "profile.yml").read_text(encoding="utf-8"))
    assert "data" not in profile
    assert profile["provenance"]["preset"] == "demo"


# ---------------------------------------------------------------------------
# git
# ---------------------------------------------------------------------------


def test_git_status_is_clean_from_birth(exemplar_repo: Path) -> None:
    """SC-1: the anchored .gitignore plus the initial commit leave nothing to report."""
    assert git(exemplar_repo, "status", "--porcelain") == ""
    assert git(exemplar_repo, "log", "--oneline").strip().endswith("Initial deployment")
    assert git(exemplar_repo, "rev-parse", "--abbrev-ref", "HEAD").strip() == "main"


def test_generated_zones_are_ignored_not_merely_absent(exemplar_repo: Path) -> None:
    """The zones are ignored by pattern, so a build's output never dirties git."""
    (exemplar_repo / "build").mkdir()
    (exemplar_repo / "build" / "config.yml").write_text("rendered\n", encoding="utf-8")
    (exemplar_repo / "var" / "agent_data" / "memory.json").write_text("{}\n", encoding="utf-8")
    (exemplar_repo / ".env").write_text("ANTHROPIC_API_KEY=x\n", encoding="utf-8")

    assert git(exemplar_repo, "status", "--porcelain") == ""


def test_no_git_skips_the_repository(runner: CliRunner, tmp_path: Path) -> None:
    target = tmp_path / EXEMPLAR_DIRNAME
    result = init_exemplar(runner, target, "--no-git")

    assert result.exit_code == 0, result.output
    assert not (target / ".git").exists()
    assert "--no-git" in result.output


def test_enclosing_git_repository_is_left_alone(runner: CliRunner, tmp_path: Path) -> None:
    """The clone-your-empty-repository-first workflow: git is already the operator's."""
    subprocess.run(["git", "init", "--quiet", str(tmp_path)], check=True, timeout=60)
    target = tmp_path / EXEMPLAR_DIRNAME

    result = init_exemplar(runner, target)

    assert result.exit_code == 0, result.output
    assert not (target / ".git").exists()
    assert "left it alone" in result.output
    # Nothing was committed into somebody else's history — the enclosing repo
    # still has no HEAD at all.
    no_head = subprocess.run(
        ["git", "rev-parse", "--verify", "HEAD"], cwd=tmp_path, capture_output=True, timeout=60
    )
    assert no_head.returncode != 0


def test_a_machine_without_git_still_gets_a_complete_repo(
    runner: CliRunner, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """git is a nicety here, not a dependency: every failure degrades to a note.

    The deployment is complete without a commit — the source zone is on disk
    and buildable — so a machine with no git on PATH, or a git with no
    configured identity, must not turn a successful materialization into a
    failed command. Simulated at the ``subprocess.run`` boundary, since the
    alternative is a test that only runs on machines that happen to lack git.
    """

    def no_git(*args: object, **kwargs: object):
        raise FileNotFoundError(2, "No such file or directory: 'git'")

    scoped(monkeypatch, "osprey.cli.init_cmd", "subprocess", run=no_git)
    target = tmp_path / EXEMPLAR_DIRNAME

    result = init_exemplar(runner, target)

    assert result.exit_code == 0, result.output
    assert "No git found" in result.output
    assert (target / "profile.yml").is_file()
    assert not (target / ".git").exists()


def test_a_git_that_fails_mid_sequence_degrades_to_a_note(
    runner: CliRunner, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The commit is the step most likely to fail in the wild — no user.email set."""
    real_run = subprocess.run

    def failing_commit(args, **kwargs: object):
        if isinstance(args, list) and "commit" in args:
            return subprocess.CompletedProcess(args, 128, "", "Author identity unknown\n")
        return real_run(args, **kwargs)

    scoped(monkeypatch, "osprey.cli.init_cmd", "subprocess", run=failing_commit)
    target = tmp_path / EXEMPLAR_DIRNAME

    result = init_exemplar(runner, target)

    assert result.exit_code == 0, result.output
    assert "nothing is committed yet" in result.output
    # `git init` still ran, so the operator can commit once they set an identity.
    assert (target / ".git").is_dir()


def test_in_place_into_an_empty_clone(
    runner: CliRunner, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No DIR: the deployment is written into the directory the operator stands in."""
    target = tmp_path / "cloned-empty"
    target.mkdir()
    subprocess.run(["git", "init", "--quiet", str(target)], check=True, timeout=60)
    monkeypatch.chdir(target)

    result = run_init(runner, "--preset", "demo")

    assert result.exit_code == 0, result.output
    assert (target / "profile.yml").is_file()
    assert (target / "var" / "agent_data").is_dir()
    # The clone's own git is left alone — the operator commits when ready.
    assert "left it alone" in result.output


def test_in_place_refuses_a_directory_that_is_not_empty(
    runner: CliRunner, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "notes.txt").write_text("mine\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)

    result = run_init(runner, "--preset", "demo")

    assert result.exit_code == 2
    assert "not empty" in result.output
    assert not (tmp_path / "profile.yml").exists()


# ---------------------------------------------------------------------------
# Where a repo may and may not be created
# ---------------------------------------------------------------------------


def test_refuses_to_nest_inside_another_deployment(exemplar_repo: Path, runner: CliRunner) -> None:
    """One repo is exactly one deployment; a nested one is discovered by accident."""
    result = init_exemplar(runner, exemplar_repo / "nested")

    assert result.exit_code == 2
    assert "inside another one" in result.output
    assert str(exemplar_repo) in result.output
    assert not (exemplar_repo / "nested").exists()


def test_refuses_to_nest_inside_a_repo_whose_zone_is_held_aside(
    exemplar_repo: Path, runner: CliRunner
) -> None:
    """A repo mid-replacement is still one repo, and still may not be nested in.

    It reaches the guard as a FAILED lookup — there is no profile.yml up there
    for the moment — so a uniform "not found means nothing above us" would build
    a second deployment inside a facility's interrupted one, at the moment they
    are least able to notice.
    """
    from osprey.cli.repo_resolver import HELD_SOURCE_ZONE_DIRNAME

    stash = exemplar_repo / HELD_SOURCE_ZONE_DIRNAME
    stash.mkdir()
    (exemplar_repo / "profile.yml").rename(stash / "profile.yml")

    result = init_exemplar(runner, exemplar_repo / "nested")

    assert result.exit_code == 2
    assert "inside another one" in result.output
    assert str(exemplar_repo) in result.output
    # …and it says why the parent looks empty, or the refusal reads as wrong.
    assert "held aside" in result.output
    assert not (exemplar_repo / "nested").exists()
    # The guard refuses; it does not repair. Nothing moved.
    assert (stash / "profile.yml").is_file()


def test_refuses_an_existing_directory_that_is_someone_elses(
    runner: CliRunner, tmp_path: Path
) -> None:
    target = tmp_path / "not-ours"
    target.mkdir()
    (target / "thesis.tex").write_text("\\documentclass{article}\n", encoding="utf-8")

    result = init_exemplar(runner, target)

    assert result.exit_code == 2
    assert "not an OSPREY deployment repo" in result.output
    assert (target / "thesis.tex").is_file()
    assert not (target / "profile.yml").exists()


def test_refuses_an_existing_deployment_without_force(
    exemplar_repo: Path, runner: CliRunner
) -> None:
    result = init_exemplar(runner, exemplar_repo)

    assert result.exit_code == 2
    assert "--force" in result.output


#: Content written into each survivor before the re-materialization, and looked
#: for afterwards. Distinctive so that a file re-created with fresh content
#: reads as destroyed rather than as preserved.
SENTINEL = "kept-across-force\n"


def _seed_survivor(repo: Path, entry: str) -> Path:
    """Put :data:`SENTINEL` where ``entry`` lives; return the file to check.

    A directory entry gets a file inside it — ``var/`` surviving means the
    agent's memory surviving, not the empty directory being re-created. ``.git``
    is a directory too, and its own contents are git's, so it gets the same
    treatment rather than being special-cased into a weaker assertion.

    A seeded directory (:data:`~osprey.cli.init_cmd.WRITE_ONCE_DIRS`) is a
    profile convention directory, holding one directory per server, so its
    sentinel goes a level deeper: a bare file directly inside it is not merely
    an unrealistic survivor but an invalid repo, and the re-materialization
    under test would refuse it before it ever got to preserving anything. The
    rules directory is a convention directory too, of the shape that holds one
    ``.md`` per rule, so its sentinel is a markdown file for the same reason.
    """
    relative = f"{entry.rstrip('/')}/sentinel.txt" if entry.endswith("/") else entry
    if entry == ".git":
        relative = ".git/sentinel.txt"
    if entry.rstrip("/") in WRITE_ONCE_DIRS:
        relative = f"{entry.rstrip('/')}/sentinel/sentinel.txt"
    if entry.rstrip("/") == display_path(FACILITY_RULE_DIR):
        relative = f"{entry.rstrip('/')}/sentinel.md"
    survivor = repo / relative
    survivor.parent.mkdir(parents=True, exist_ok=True)
    survivor.write_text(SENTINEL, encoding="utf-8")
    return survivor


def test_every_file_a_rendered_repo_ships_is_in_a_named_category(
    runner: CliRunner, tmp_path: Path
) -> None:
    """No file `init` writes may sit outside the named categories.

    This is the structural guard behind the ``--force`` promise, and it is the
    test that would have caught the defect that produced it: the CI pair was in
    NO category — neither replaced nor write-once — while the prose filed it
    under "safe", so threading ``--force`` into the emission looked harmless.

    Run against a repo with deploy coordinates so the CI pair is actually on
    disk; the fixture repo has no ``deploy:`` block and would not exercise it.
    """
    from osprey.cli.profile_cmd import MATERIALIZED_SOURCE_ENTRIES

    target = tmp_path / "categorised"
    assert (
        run_init(runner, str(target), "--preset", "hello-world", *DEPLOY_COORDINATES).exit_code == 0
    )

    from osprey.cli.build_persistence import FACILITY_RULE_RELPATH

    # The facility description is a category of its own (FACILITY_RULE_DIR):
    # rendered from the framework template, never replaced. Only that one file;
    # anything else init put in the rules directory would be uncategorised.
    assert FACILITY_RULE_RELPATH.parent.as_posix() == display_path(FACILITY_RULE_DIR)
    top_level = {
        *MATERIALIZED_SOURCE_ENTRIES,
        *WRITE_ONCE_FILES,
        *WRITE_ONCE_DIRS,
        FACILITY_RULE_RELPATH.as_posix(),
        ".env",
    }
    uncategorised = []
    for path in sorted(target.rglob("*")):
        if not path.is_file():
            continue
        relative = path.relative_to(target)
        # `.git` is git's own, and `var/` is created empty — neither is content
        # this command writes, so neither is a category's to claim.
        if relative.parts[0] in {".git", "var"}:
            continue
        if relative.as_posix() in CI_EMITTED_PATHS or any(
            relative.as_posix() == entry.rstrip("/")
            or relative.as_posix().startswith(entry.rstrip("/") + "/")
            for entry in top_level
        ):
            continue
        uncategorised.append(relative.as_posix())

    assert uncategorised == []


@pytest.mark.usefixtures("runner")
def test_ci_emitted_paths_match_the_scaffolding_engine() -> None:
    """The CI category's paths are the engine's, spelled locally to keep TR-2.

    ``deploy_scaffold`` drags the build-profile chain in with it, so the paths
    cannot be imported at module scope. Cross-checked here instead, which is
    where a rename of either would otherwise go unnoticed until an operator
    found an un-preserved pipeline.
    """
    from osprey.cli.deploy_scaffold import CI_OUTPUT_NAMES

    assert set(CI_EMITTED_PATHS) == {*CI_OUTPUT_NAMES.values(), "/".join(REPO_VERIFY_PATH)}


def test_force_replaces_the_source_zone_and_nothing_else(
    exemplar_repo: Path, runner: CliRunner
) -> None:
    """Re-materializing costs source edits. It can never cost anything else.

    Driven off :data:`~osprey.cli.init_cmd.PRESERVED_BY_FORCE`, which is itself
    DERIVED from the tables driving the writes — so the promise an operator
    reads, the code implementing it, and this proof are one object rather than
    three that agree today. A new write-once file joins all three at once.
    """
    survivors = {entry: _seed_survivor(exemplar_repo, entry) for entry in PRESERVED_BY_FORCE}
    # The source zone, which --force is entitled to replace. The marker has to
    # be a string the emitted profile's own prose cannot contain, or the
    # assertion below reads a re-materialized file as the operator's edit.
    replaced_marker = "REPLACED-BY-FORCE-MARKER"
    (exemplar_repo / "profile.yml").write_text(f"name: {replaced_marker}\n", encoding="utf-8")
    (exemplar_repo / "facility" / "stale.json").write_text("{}\n", encoding="utf-8")

    result = init_exemplar(runner, exemplar_repo, "--force")

    assert result.exit_code == 0, result.output
    # `.env` is held to survival-of-content rather than byte-identity: the
    # profile's `env.defaults` seeding is append-only (missing keys join the
    # file; nothing present is ever rewritten), so a re-init may grow the file
    # — what it can never do is cost the operator a line they wrote.
    destroyed = sorted(
        entry
        for entry, survivor in survivors.items()
        if not survivor.is_file()
        or (
            SENTINEL not in survivor.read_text(encoding="utf-8")
            if entry == ".env"
            else survivor.read_text(encoding="utf-8") != SENTINEL
        )
    )
    assert destroyed == []
    # …and the source zone really was re-materialized, so the test cannot pass
    # by the command having done nothing at all.
    assert not (exemplar_repo / "facility" / "stale.json").exists()
    assert replaced_marker not in (exemplar_repo / "profile.yml").read_text(encoding="utf-8")


def test_force_keeps_operator_content_beside_the_entries_it_replaces(
    exemplar_repo: Path, runner: CliRunner
) -> None:
    """Under ``agent/`` and ``ops/`` only the preset's own entries are replaced."""
    from osprey.cli.profile_cmd import MATERIALIZED_SOURCE_ENTRIES

    replaced = ("agent/context", "agent/watchdogs", "agent/code_review")
    assert set(replaced) <= set(MATERIALIZED_SOURCE_ENTRIES)
    kept = (
        "agent/rules/operator.md",
        "agent/skills/operator-skill/SKILL.md",
        "ops/osprey.service",
        "ops/services/worker/Dockerfile",
        "ops/project/notes.md",
    )
    for rel in (*kept, *(f"{entry}/operator-note.md" for entry in replaced)):
        path = exemplar_repo / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(SENTINEL, encoding="utf-8")

    result = init_exemplar(runner, exemplar_repo, "--force")

    assert result.exit_code == 0, result.output
    for rel in kept:
        assert (exemplar_repo / rel).read_text(encoding="utf-8") == SENTINEL, rel
    for entry in replaced:
        assert not (exemplar_repo / entry / "operator-note.md").exists(), entry


def test_the_preserve_promise_an_operator_reads_names_the_seeded_directory(
    runner: CliRunner,
) -> None:
    """`mcp_servers/` is only write-once if every promise about it says so.

    The survival test above proves the behaviour; this proves the operator is
    told. Both derive from :data:`~osprey.cli.init_cmd.PRESERVED_BY_FORCE`, so
    the point being pinned is that the seeded directory really did reach it and
    therefore reaches the two help strings and the already-a-repo refusal —
    which is the whole reason it is splatted in rather than listed by hand.
    """
    assert "mcp_servers/" in _PRESERVED_PROSE

    option_help = {
        param.name: param.help for param in init.params if isinstance(param, click.Option)
    }
    assert "mcp_servers/" in option_help["force"]
    assert "mcp_servers/" in option_help["reset"]

    # …and survives Click's own rendering, where the prose is rewrapped to the
    # terminal: an operator who runs `--help` is told, not just a param object.
    rendered = runner.invoke(init, ["--help"])
    assert rendered.exit_code == 0, rendered.output
    assert "mcp_servers/" in rendered.output


def test_the_zone_row_names_a_seeded_directory_only_when_one_was_seeded() -> None:
    """The README's SOURCE row describes THIS repo, not the seeding table.

    A repo that received ``mcp_servers/`` names it, between the materialized
    entries it follows on disk and the repo shell that follows it. One that
    received nothing — every app template that ships no server package — must
    read exactly as it did before the category existed, or the README sends an
    operator looking for a directory that was never written.
    """
    from osprey.cli.profile_cmd import MATERIALIZED_SOURCE_ENTRIES

    entries = [item.strip("`") for item in _source_zone_prose(("mcp_servers",)).split(", ")]

    assert entries.index("mcp_servers/") == len(MATERIALIZED_SOURCE_ENTRIES)
    assert entries.index("mcp_servers/") < entries.index(next(iter(WRITE_ONCE_FILES)))
    assert "mcp_servers" not in _source_zone_prose()


def test_the_settings_row_lists_the_source_entries_in_table_order() -> None:
    """The README's "Your settings" cell: the replaced source entries but OSPREY's record."""
    assert _settings_row() == (
        "`profile.yml`, `providers.yml`, `facility/`, `web/`, `tiers/`, `apps/`, `triggers.yml`, "
        "`agent/context/`, `agent/watchdogs/`, `agent/code_review/`"
    )
    assert _settings_row(("agent/mcp_servers",), True).endswith(
        "`agent/code_review/`, `agent/mcp_servers/`, `agent/rules/`"
    )
    assert _settings_row(
        (), True, frozenset({"tiers/", "apps/", "agent/watchdogs/", "agent/code_review/"})
    ) == (
        "`profile.yml`, `providers.yml`, `facility/`, `web/`, `triggers.yml`, `agent/context/`, "
        "`agent/rules/`"
    )


def test_the_zone_sentence_leaves_out_what_the_repo_lacks() -> None:
    """The "In full" sentence drops an absent replaced entry or CI file, never a write-once one."""
    entries = _source_zone_prose((), False, frozenset({"apps/", ".gitlab-ci.yml"})).split(", ")

    assert "`apps/`" not in entries
    assert "`.gitlab-ci.yml`" not in entries
    assert entries[:4] == ["`profile.yml`", "`providers.yml`", "`facility/`", "`web/`"]
    assert [f"`{name}`" for name in WRITE_ONCE_FILES] == entries[-len(WRITE_ONCE_FILES) - 1 : -1]
    assert entries[-1] == f"`{CI_EMITTED_PATHS[-1]}`"


@pytest.mark.parametrize(
    ("preset", "with_ci"), [("hello-world", False), ("demo", False), ("hello-world", True)]
)
def test_the_readme_names_only_entries_the_repo_has(
    runner: CliRunner, tmp_path: Path, preset: str, with_ci: bool
) -> None:
    """Every entry the README's settings row and zone sentence name exists under the target."""
    target = tmp_path / "named"
    coordinates = DEPLOY_COORDINATES if with_ci else ()
    assert (
        run_init(runner, str(target), "--preset", preset, *coordinates, "--no-git").exit_code == 0
    )
    readme = (target / "README.md").read_text(encoding="utf-8")

    (row,) = re.findall(r"^\| Your settings \| (.+?) \| yes \| yes \|$", readme, re.MULTILINE)
    (sentence,) = re.findall(r"^In full, the first row is: (.+)\.$", readme, re.MULTILINE)
    named = [name.strip("`") for name in (*row.split(", "), *sentence.split(", "))]

    assert {"profile.yml", "providers.yml", "facility/"} <= set(named)
    assert [name for name in named if not (target / name.rstrip("/")).exists()] == []
    if with_ci:
        assert {*CI_EMITTED_PATHS} <= set(named)


def test_the_already_a_repo_message_lists_the_replaced_entries_in_table_order() -> None:
    assert (
        "which replaces profile.yml, facility/, web/, tiers/, apps/, triggers.yml, "
        "agent/context/, .env.example, agent/watchdogs/ and agent/code_review/, losing any "
        "edit to them, "
        "and rewrites .osprey/ except .osprey/format, which it keeps byte for byte. "
        "In providers.yml the entries OSPREY ships are reset"
    ) in _ALREADY_A_REPO


def test_the_force_help_lists_the_replaced_entries_in_table_order() -> None:
    option_help = {
        param.name: param.help for param in init.params if isinstance(param, click.Option)
    }
    assert option_help["force"].startswith(
        "Re-materialize the source zone of an existing deployment repo, discarding edits to "
        "profile.yml, facility/, web/, tiers/, apps/, triggers.yml, agent/context/, "
        ".env.example, agent/watchdogs/, and agent/code_review/, and rewriting .osprey/ except "
        ".osprey/format, which it keeps byte for byte. In providers.yml the entries "
        "OSPREY ships are reset"
    )


def test_force_never_regenerates_a_hand_written_pipeline(runner: CliRunner, tmp_path: Path) -> None:
    """The CI files are `osprey scaffold ci`'s to regenerate, and it has its own --force.

    Exercised with deploy coordinates present, so the emission path actually
    runs — the survival test above covers a repo whose profile declares none,
    where there is nothing to emit and nothing to overwrite.
    """
    target = tmp_path / "ci-deployment"
    assert (
        run_init(runner, str(target), "--preset", "hello-world", *DEPLOY_COORDINATES).exit_code == 0
    )

    hand_written = target / ".gitlab-ci.yml"
    hand_written.write_text("# mine, no marker\nbuild-it: {}\n", encoding="utf-8")

    result = run_init(
        runner, str(target), "--preset", "hello-world", *DEPLOY_COORDINATES, "--force"
    )

    assert result.exit_code == 0, result.output
    assert hand_written.read_text(encoding="utf-8") == "# mine, no marker\nbuild-it: {}\n"
    assert "not written" in result.output
    # The remedy names the verb that OWNS regeneration. Pointing an operator
    # who just ran `init --force` back at --force would send them round a loop
    # that cannot terminate, since this command never forces a CI file.
    assert "osprey scaffold ci --force" in result.output


def test_the_force_help_names_every_entry_it_replaces(runner: CliRunner) -> None:
    """The other half of the promise: what --force DOES replace, named in full.

    Read from the materializer's own tuple, so a sixth entry added there without
    a matching word in the help text is caught here rather than by an operator
    losing a file the flag never warned them about.
    """
    from osprey.cli.profile_cmd import MATERIALIZED_SOURCE_ENTRIES

    help_text = runner.invoke(init, ["--help"], catch_exceptions=False).output
    unmentioned = sorted(name for name in MATERIALIZED_SOURCE_ENTRIES if name not in help_text)
    assert unmentioned == []


def test_an_empty_directory_needs_no_force(runner: CliRunner, tmp_path: Path) -> None:
    target = tmp_path / EXEMPLAR_DIRNAME
    target.mkdir()

    result = init_exemplar(runner, target)

    assert result.exit_code == 0, result.output
    assert (target / "profile.yml").is_file()


def test_a_failed_run_leaves_no_directory_behind(runner: CliRunner, tmp_path: Path) -> None:
    """A retry must not be refused because the first attempt half-created the target."""
    target = tmp_path / "doomed"

    result = run_init(runner, str(target), "--preset", "no-such-preset")

    assert result.exit_code != 0
    assert not target.exists()


# ---------------------------------------------------------------------------
# Secrets
# ---------------------------------------------------------------------------


def test_env_is_seeded_from_the_shell(
    runner: CliRunner, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-not-a-real-key")
    target = tmp_path / EXEMPLAR_DIRNAME

    result = init_exemplar(runner, target)

    assert result.exit_code == 0, result.output
    env_text = (target / ".env").read_text(encoding="utf-8")
    assert "ANTHROPIC_API_KEY=sk-ant-not-a-real-key" in env_text
    # The banner names the verb that ran, so a reader can account for the value.
    assert "`osprey init`" in env_text
    assert stat.S_IMODE((target / ".env").stat().st_mode) == 0o600


def test_a_shell_with_no_keys_writes_an_env_that_sets_nothing(
    exemplar_repo: Path,
) -> None:
    """With nothing exported, ``.env`` holds its header alone: the preset
    declares no ``env.defaults``, and its demo login passwords are on the
    roster entries, so ``init`` writes none of them into any env file. The
    file is still there, because a start refuses a project without one."""
    assert parse_dotenv_file(exemplar_repo / ".env") == {}
    assert stat.S_IMODE((exemplar_repo / ".env").stat().st_mode) == 0o600
    for name in (".env.example", ".env.shared"):
        assert "OSPREY_AUTH_PW_" not in (exemplar_repo / name).read_text(encoding="utf-8")
    profile = (exemplar_repo / "profile.yml").read_text(encoding="utf-8")
    assert "        password: alice\n" in profile
    assert "OSPREY_AUTH_PW_ALICE:" not in profile
    assert (exemplar_repo / ".env.example").is_file()


def test_unused_exported_keys_are_reported_not_dropped_silently(
    runner: CliRunner, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-openai-not-a-real-key")

    result = init_exemplar(runner, tmp_path / EXEMPLAR_DIRNAME)

    assert result.exit_code == 0, result.output
    assert "OPENAI_API_KEY" in result.output
    assert "Left out" in result.output
    # The shell origin is the load-bearing half: it is why they are seeing this
    # at all, and without it the omission is unaccountable.
    assert "Your shell exports them" in result.output


# ---------------------------------------------------------------------------
# The report, and the terminal it shares with the live region
# ---------------------------------------------------------------------------
#
# On a terminal the reporter mounts a live region that owns the cursor, so the
# report is written through the reporter's console rather than straight at
# stdout -- a raw write would land inside the region instead of above it. That
# is a change to WHERE the bytes go, and the contract is that off a terminal it
# changes nothing whatsoever.


#: Exactly what ``_report`` writes for the exemplar, in the order it writes it.
#: A golden rather than a handful of substrings, because every failure worth
#: catching here is one a substring assertion sails past: a line re-wrapped at
#: the console's width, a swallowed blank, a reordering, a lost trailing
#: newline. The trailing blank line is real -- the git note is written with a
#: leading newline, which is what separates it from the entry list.
#:
#: One row per layer directory, naming its files.
EXEMPLAR_REPORT = f"""\
✓ Created {EXEMPLAR_DIRNAME}

  profile.yml   your assistant's settings; edit this
  facility/     channel lists and facility docs; edit these
  web/          the screens and pages the web panels show
  tiers/        the logins of your assistant: admin, channel-finder, knowledge, logbook, readonly, readwrite
  .env          empty; copy .env.example and add your API key
  .env.shared   settings shared by every host; your .env wins
  README.md     what everything here does

  Started a git repo and made the first commit.
"""


def test_the_report_off_a_terminal_is_byte_for_byte_what_it_always_was(
    runner: CliRunner, tmp_path: Path
) -> None:
    result = init_exemplar(runner, tmp_path / EXEMPLAR_DIRNAME)

    assert result.exit_code == 0, result.output
    assert EXEMPLAR_REPORT in result.stdout


def test_a_report_line_past_the_console_width_is_not_wrapped(
    runner: CliRunner, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Rich wraps at 80 columns by default; ``click.echo`` never wrapped at all.

    The skipped-keys note is the report's longest line and the one an operator
    is most likely to copy a name out of, so it is the one this pins. Folding it
    would not be cosmetic: it would put half a variable name on each of two
    lines.
    """
    for name in ("OPENAI_API_KEY", "GOOGLE_API_KEY", "CBORG_API_KEY"):
        monkeypatch.setenv(name, "not-a-real-key")

    result = init_exemplar(runner, tmp_path / EXEMPLAR_DIRNAME)

    note = (
        "  Left out OPENAI_API_KEY, GOOGLE_API_KEY, CBORG_API_KEY. Your shell exports "
        "them, but this assistant uses a different provider."
    )
    assert result.exit_code == 0, result.output
    assert len(note) > 80
    assert f"\n{note}\n" in result.stdout


def test_the_report_is_written_through_the_reporters_console(
    runner: CliRunner, tmp_path: Path
) -> None:
    """The routing itself, asserted where it is visible.

    Byte parity off a terminal is what the two tests above pin, and it is a
    property ``click.echo`` also has -- so on its own it cannot tell the report
    is going through the reporter at all. Installing a reporter whose console
    records separates the two: the report lands in the recording console, and
    the process's own stdout never sees it.
    """
    buffer = io.StringIO()
    recorder = Console(file=buffer, width=200, theme=osprey_theme)

    class Recording(PhaseReporter):
        def out(self) -> Console:
            return recorder

    # Installed before the verb runs, so `lifecycle_reporter` reuses it rather
    # than installing one of its own. Nothing is mounted and no thread starts:
    # this is the plain reporter with its console swapped.
    with installed(Recording(color=False)):
        result = init_exemplar(runner, tmp_path / EXEMPLAR_DIRNAME)

    assert result.exit_code == 0, result.output
    assert EXEMPLAR_REPORT in buffer.getvalue()
    assert "Created" not in result.stdout


# ---------------------------------------------------------------------------
# Baked --set edits, presets, CI
# ---------------------------------------------------------------------------


def test_set_pairs_are_baked_into_the_emitted_profile(runner: CliRunner, tmp_path: Path) -> None:
    target = tmp_path / EXEMPLAR_DIRNAME
    result = init_exemplar(runner, target, "--set", "model=claude-sonnet-5")

    assert result.exit_code == 0, result.output
    profile = yaml.safe_load((target / "profile.yml").read_text(encoding="utf-8"))
    assert profile["model"] == "claude-sonnet-5"


def test_list_presets_needs_no_target(runner: CliRunner) -> None:
    result = run_init(runner, "--list-presets")

    assert result.exit_code == 0
    assert "demo" in result.output


def test_missing_preset_points_at_the_list(runner: CliRunner, tmp_path: Path) -> None:
    result = run_init(runner, str(tmp_path / "nowhere"))

    assert result.exit_code == 2
    assert "--list-presets" in result.output


#: Deploy coordinates as the command line states them, ready to splice into an
#: ``osprey init`` invocation. A preset ships the ``deploy:`` block commented
#: out, so a test that needs the CI pair on disk has to state the block itself;
#: ``--set`` is the one way in, and each pair edits the key it names.
DEPLOY_COORDINATES = (
    "--set",
    "deploy.ci=gitlab",
    "--set",
    "deploy.image_source=local",
    "--set",
    "deploy.host.name=appsdev2",
    "--set",
    "deploy.host.fqdn=appsdev2.example.org",
    "--set",
    "deploy.host.user=operator",
    "--set",
    "deploy.host.project_path=/home/operator/deployments/als-exemplar",
)


def test_ci_pipeline_and_health_check_are_emitted_together(
    runner: CliRunner, tmp_path: Path
) -> None:
    """A pipeline that invokes a health check that was never written is worse than neither."""
    target = tmp_path / "ci-deployment"

    result = run_init(runner, str(target), "--preset", "hello-world", *DEPLOY_COORDINATES)

    assert result.exit_code == 0, result.output
    assert (target / ".gitlab-ci.yml").is_file()
    verify = target / "ops" / "scripts" / "verify.sh"
    assert verify.is_file()
    assert stat.S_IMODE(verify.stat().st_mode) & stat.S_IXUSR
    assert unknown_root_entries(target) == []


def test_no_deploy_block_emits_no_pipeline(exemplar_repo: Path) -> None:
    """Presets ship the deploy block commented out; a repo from one is complete without it."""
    assert not (exemplar_repo / ".gitlab-ci.yml").exists()
    assert not (exemplar_repo / "ops" / "scripts").exists()


# ---------------------------------------------------------------------------
# --up
# ---------------------------------------------------------------------------


def test_up_flags_require_up(runner: CliRunner, tmp_path: Path) -> None:
    result = run_init(runner, str(tmp_path / "demo"), "--preset", "hello-world", "-d")

    assert result.exit_code == 2
    assert "--up" in result.output


def test_the_chain_refuses_a_flag_the_target_verb_does_not_declare() -> None:
    """A renamed flag on ``up`` must break the chain loudly, not fall back quietly.

    Judged on the flag NAME, independently of whether the operator passed it:
    a guard that only fired on a set flag would stay silent through the run
    that introduced the rename and then, later, start a deployment in the wrong
    mode for whoever first passed ``--dev``.
    """
    from osprey.cli.init_cmd import _forwarded

    @click.command("up")
    @click.option("-d", "--detach", "detached", is_flag=True)
    def renamed_dev(detached: bool) -> None:  # no --dev, and no --repo
        """Stands in for an `up` that renamed --dev out from under the chain."""

    with pytest.raises(click.ClickException) as refusal:
        _forwarded(renamed_dev, Path("/repo"), {"detached": False, "dev": False})

    assert "dev" in str(refusal.value)
    # A verb declaring no --repo is fine — the chain runs from inside the repo.
    assert _forwarded(renamed_dev, Path("/repo"), {"detached": True}) == {"detached": True}


def test_the_chain_finds_both_verbs_on_the_group() -> None:
    """``--up`` chains ``build`` then ``up`` through the CLI group, by name.

    The lookup is the whole mechanism, so the lookup is what is asserted.
    Checking it indirectly through a run would make the outcome depend on a
    full render succeeding, which is the acceptance walk's question rather
    than a unit test's.
    """
    import click as _click

    ctx = _click.Context(cli)
    assert cli.get_command(ctx, "build") is not None
    assert cli.get_command(ctx, "up") is not None


def test_up_reports_a_missing_verb_rather_than_failing_obscurely(
    monkeypatch: pytest.MonkeyPatch, runner: CliRunner, tmp_path: Path
) -> None:
    """A verb the chain cannot find is named, not a traceback.

    Driven by hiding one of the two verbs, because they both exist now. The
    repo is still created — that part succeeded — and the operator is told
    which verb is missing.
    """
    from osprey.cli.main import LazyGroup

    real = LazyGroup.get_command
    monkeypatch.setattr(
        LazyGroup,
        "get_command",
        lambda self, ctx, name: None if name == "up" else real(self, ctx, name),
    )

    target = tmp_path / "chained"
    result = runner.invoke(
        cli,
        ["init", str(target), "--preset", "hello-world", "--up", "-d"],
        catch_exceptions=False,
    )

    assert (target / "profile.yml").is_file()
    assert result.exit_code != 0
    assert "--up cannot" in result.output
    assert "osprey up" in result.output


# ---------------------------------------------------------------------------
# Registration
# ---------------------------------------------------------------------------


def test_init_is_registered_on_the_cli(runner: CliRunner) -> None:
    result = runner.invoke(cli, ["--help"], catch_exceptions=False)

    assert result.exit_code == 0
    assert "init" in result.output


@pytest.mark.usefixtures("runner")
def test_init_carries_no_repo_flag() -> None:
    """``init`` CREATES repos, so it is repo-free: there is none to point at."""
    from osprey.cli.repo_resolver import is_repo_free

    assert is_repo_free("osprey init")
    assert "--repo" not in {param.opts[0] for param in init.params if param.opts}


def test_importing_the_module_stays_off_the_heavy_chain() -> None:
    """TR-2: ``osprey --help`` must not pay for the build-profile import chain.

    Measured by importing the module in a fresh interpreter and asking which
    other modules came with it, rather than by grepping the source for import
    statements — the latter passes for a module that pulls the chain in
    transitively.
    """
    probe = (
        "import sys, osprey.cli.init_cmd;"
        "print(any(name.startswith('osprey.cli.build_profile') for name in sys.modules),"
        "'osprey.cli.profile_cmd' in sys.modules)"
    )
    completed = subprocess.run(
        [sys.executable, "-c", probe], capture_output=True, text=True, check=True, timeout=120
    )
    assert completed.stdout.split() == ["False", "False"]


def _completed_reset(repo_root, **kw):  # noqa: ARG001 - the repo position reset_for_reinit is called at
    """A reset that ran and removed what it planned, without a runtime."""
    from osprey.deployment.reset import ResetOutcome

    return ResetOutcome.COMPLETED


class TestResetFlag:
    """``--reset`` — starting over on a name that has been used before.

    ``rm -rf <repo>`` removes a deployment's directory but not its containers or
    its data volumes, which are keyed on the project name and outlive any number
    of re-creations. Re-creating the repo under the same name therefore inherits
    the previous deployment's stores, whose credentials the new ``.env`` does not
    have. ``--reset`` is the way to say "that deployment is gone, take its
    runtime state with it", in the one command that would otherwise walk
    straight into that.

    ``_completed_reset`` below is the shared stub: a reset that ran and
    removed what it planned, without touching a runtime.

    Delegated to ``reset_for_reinit`` (imported at call time, so these patch
    it on its own module) rather than reimplemented: it runs the same
    label-scoped plan, foreign-checkout refusal, and one-resource-at-a-time
    removals as ``reset_deployment``, reported as phase steps instead of as
    the standalone verb's confirmation document. By the time this runs the
    repo has been written out, so that machinery has the repo root it needs.
    """

    def test_it_discards_the_previous_deployments_runtime_state(
        self, runner, tmp_path, monkeypatch
    ):
        from osprey.deployment.reset import ResetOutcome

        calls: list[dict] = []
        monkeypatch.setattr(
            "osprey.deployment.reset.reset_for_reinit",
            lambda repo_root, **kw: (
                calls.append({"repo_root": Path(repo_root), **kw}) or ResetOutcome.COMPLETED
            ),
        )

        result = runner.invoke(
            cli,
            ["init", str(tmp_path / "demo"), "--preset", "hello-world", "--no-git", "--reset"],
        )

        assert result.exit_code == 0, result.output
        assert len(calls) == 1, "expected exactly one reset of the target repo"
        assert calls[0]["repo_root"] == tmp_path / "demo"

    def _refuse(self, monkeypatch, tmp_path, resources=2):
        """Make the chained reset meet another checkout's resources.

        The other checkout is a directory that really exists, because that is
        the branch an operator in a worktree hits and the only one whose remedy
        can name a repo to go and reset.
        """
        from osprey.deployment.compose_generator import REPO_ID_LABEL
        from osprey.deployment.reset import Resource, _foreign_refusal

        other = tmp_path / "other-checkout" / "demo"
        other.mkdir(parents=True)
        foreign = [
            Resource(
                "container",
                f"demo-svc-{index}",
                {
                    REPO_ID_LABEL: "cafebabe1234",
                    "com.docker.compose.project.working_dir": str(other),
                },
            )
            for index in range(resources)
        ]
        error = _foreign_refusal("demo", "0123456789ab", foreign)

        def _raise(repo_root, **kw):  # noqa: ARG001 - the repo position reset_for_reinit is called at
            raise error

        monkeypatch.setattr("osprey.deployment.reset.reset_for_reinit", _raise)
        return other

    def test_another_checkouts_resources_are_refused_not_crashed_into(
        self, runner, tmp_path, monkeypatch
    ):
        """The regression: `osprey reset` has always caught this and rendered it,
        and this path never did, so the same deliberate guard came out of `init`
        as a Python traceback. A traceback is how the CLI says "this is a bug in
        OSPREY", and nothing here is a bug: nothing was touched, on purpose."""
        self._refuse(monkeypatch, tmp_path)

        result = runner.invoke(
            cli,
            ["init", str(tmp_path / "demo"), "--preset", "hello-world", "--no-git", "--reset"],
        )

        assert result.exit_code != 0
        assert result.exception is None or isinstance(result.exception, SystemExit), (
            f"the refusal escaped as an exception: {result.exception!r}"
        )
        assert "Traceback" not in result.output

    def test_the_refusal_leads_with_what_happened_and_where(self, runner, tmp_path, monkeypatch):
        """Conclusion, path, way out. All of it above the evidence, because an
        operator who has to read thirty lines of hashes to reach the sentence
        that explains the refusal does not reach it."""
        other = self._refuse(monkeypatch, tmp_path)

        result = runner.invoke(
            cli,
            ["init", str(tmp_path / "demo"), "--preset", "hello-world", "--no-git", "--reset"],
        )

        flowed = " ".join(result.output.split())
        assert "--reset will not remove containers and volumes" in flowed
        assert str(other) in flowed
        assert f"osprey reset --repo {other}" in flowed

    def test_the_refusal_offers_the_way_out_that_destroys_nothing(
        self, runner, tmp_path, monkeypatch
    ):
        """`osprey reset` knows one way out: go and wipe the other deployment.
        Whoever typed `init` asked to CREATE something, and giving this copy its
        own name leaves the other one alone. `reset` cannot offer that, so it is
        this verb's to add."""
        self._refuse(monkeypatch, tmp_path)

        result = runner.invoke(
            cli,
            ["init", str(tmp_path / "demo"), "--preset", "hello-world", "--no-git", "--reset"],
        )

        flowed = " ".join(result.output.split())
        assert "deploy this copy under a name of its own" in flowed
        assert "osprey init demo-2" in flowed

    def test_the_evidence_waits_for_verbose(self, runner, tmp_path, monkeypatch):
        """Every resource, one line each, is what buried the explanation. It is
        still there for whoever wants it, and the refusal says so."""
        self._refuse(monkeypatch, tmp_path, resources=2)

        quiet = runner.invoke(
            cli,
            ["init", str(tmp_path / "a"), "--preset", "hello-world", "--no-git", "--reset"],
        )
        loud = runner.invoke(
            cli,
            [
                "--verbose",
                "init",
                str(tmp_path / "b"),
                "--preset",
                "hello-world",
                "--no-git",
                "--reset",
            ],
        )

        assert "container demo-svc-0" not in quiet.output
        assert "--verbose to list all 2 of them" in " ".join(quiet.output.split())
        assert "container demo-svc-0" in loud.output

    def test_it_says_what_is_on_disk_afterwards(self, runner, tmp_path, monkeypatch):
        """The scaffold was written before the reset ran, so "nothing happened"
        would be false. What did not happen is the build and the start."""
        self._refuse(monkeypatch, tmp_path)

        result = runner.invoke(
            cli,
            ["init", str(tmp_path / "demo"), "--preset", "hello-world", "--no-git", "--reset"],
        )

        flowed = " ".join(result.output.split())
        assert "demo/ was created" in flowed
        assert "Nothing was built and nothing was started" in flowed
        assert (tmp_path / "demo" / "profile.yml").is_file()

    def test_it_runs_after_the_repo_exists(self, runner, tmp_path, monkeypatch):
        """``reset_for_reinit`` reads the repo it is pointed at, so order matters.

        Called before the repo is written it would be handed a directory with no
        profile.yml, and would resolve the project name from a repo not yet there.
        """
        from osprey.deployment.reset import ResetOutcome

        seen: list[bool] = []
        monkeypatch.setattr(
            "osprey.deployment.reset.reset_for_reinit",
            lambda repo_root, **kw: (
                seen.append((Path(repo_root) / "profile.yml").is_file()) or ResetOutcome.COMPLETED
            ),
        )

        result = runner.invoke(
            cli,
            ["init", str(tmp_path / "demo"), "--preset", "hello-world", "--no-git", "--reset"],
        )

        assert result.exit_code == 0, result.output
        assert seen == [True]

    def test_it_refuses_when_the_sweep_left_this_projects_resources_behind(
        self, runner, tmp_path, monkeypatch
    ):
        """A reset that could not prove ownership must not report a clean start.

        ``osprey reset`` only removes what carries this checkout's repo-id
        label, so resources from a deployment that predates that label survive
        it — correctly, since it cannot prove they are this repo's. Continuing
        anyway walks into the stale-volume refusal 40 seconds later, whose
        remedy is `osprey reset`: the exact thing that just declined. Naming the
        real cause here is the difference between a dead end and a fix.
        """
        monkeypatch.setattr("osprey.deployment.reset.reset_for_reinit", _completed_reset)
        monkeypatch.setattr(
            "osprey.cli.init_cmd._surviving_project_resources",
            lambda runtime, project: ["container old-thing", "volume old-thing_data"],
        )

        result = runner.invoke(
            cli,
            ["init", str(tmp_path / "demo"), "--preset", "hello-world", "--no-git", "--reset"],
        )

        assert result.exit_code != 0
        assert "old-thing" in result.output
        assert "com.osprey.repo-id" in result.output

    def test_the_remedy_names_the_runtime_this_host_actually_resolves(
        self, runner, tmp_path, monkeypatch
    ):
        """The commands to paste have to be runnable on the host reading them.

        The probe two lines above already resolved the runtime binary; the
        remedy printed ``docker`` regardless, so a podman host was handed three
        commands it has no binary for.
        """
        monkeypatch.setattr("osprey.deployment.reset.reset_for_reinit", _completed_reset)
        monkeypatch.setattr(
            "osprey.cli.init_cmd._surviving_project_resources",
            lambda runtime, project: ["container old-thing"],
        )
        monkeypatch.setattr(
            "osprey.deployment.runtime_helper.get_runtime_command",
            lambda _config: ["podman"],
        )

        result = runner.invoke(
            cli,
            ["init", str(tmp_path / "demo"), "--preset", "hello-world", "--no-git", "--reset"],
        )

        # The report is wrapped to the terminal width, so compare on one line.
        printed = " ".join(result.output.split())

        assert result.exit_code != 0
        assert "podman ps -aq" in printed
        assert "podman volume ls -q" in printed
        assert "xargs podman rm -f" in printed
        assert "docker " not in printed.replace("com.docker.compose.project", "")

    def test_it_proceeds_when_the_sweep_was_complete(self, runner, tmp_path, monkeypatch):
        monkeypatch.setattr("osprey.deployment.reset.reset_for_reinit", _completed_reset)
        monkeypatch.setattr(
            "osprey.cli.init_cmd._surviving_project_resources", lambda runtime, project: []
        )

        result = runner.invoke(
            cli,
            ["init", str(tmp_path / "demo"), "--preset", "hello-world", "--no-git", "--reset"],
        )

        assert result.exit_code == 0, result.output

    def test_it_re_materializes_the_source_zone_without_force(
        self, exemplar_repo, runner, monkeypatch
    ):
        """``--reset`` on a used name is the whole command — no ``--force`` beside it.

        The flag's promise is "start over on this name", and a source zone left
        standing from the last deployment is not a start over: an edit made to
        the old ``profile.yml``, or a file an older preset wrote, would carry
        into the new deployment silently. Implying ``--force`` is also what
        makes the flag work AT ALL on the case it exists for — without it a used
        name is refused by the repo-root check before ``--reset`` is ever
        reached, and the refusal names the wrong problem.

        What ``--force`` never touches, ``--reset`` never touches either:
        ``PRESERVED_BY_FORCE`` is one table and this path goes through the same
        code. The provider keys in ``.env`` are the ones that matter here — the
        reason to converge a repo in place rather than delete and re-create it.
        """
        monkeypatch.setattr("osprey.deployment.reset.reset_for_reinit", _completed_reset)
        stale_marker = "STALE-FROM-THE-LAST-DEPLOYMENT"
        (exemplar_repo / "profile.yml").write_text(f"name: {stale_marker}\n", encoding="utf-8")
        (exemplar_repo / "facility" / "orphan.json").write_text("{}\n", encoding="utf-8")
        env = exemplar_repo / ".env"
        env.write_text("MY_PROVIDER_KEY=keepme\n", encoding="utf-8")

        result = init_exemplar(runner, exemplar_repo, "--reset")

        assert result.exit_code == 0, result.output
        assert stale_marker not in (exemplar_repo / "profile.yml").read_text(encoding="utf-8")
        assert not (exemplar_repo / "facility" / "orphan.json").exists()
        assert "MY_PROVIDER_KEY=keepme" in env.read_text(encoding="utf-8")

    def test_init_reset_sweeps_the_recorded_project_with_the_recorded_runtime(
        self, exemplar_repo, runner, monkeypatch, caplog
    ):
        """The sweep reads the record before the reset deletes it.

        The last start recorded which project it drove and on which runtime;
        the survivor probe and its remedy act on those, not on what the shell
        or the profile would decide now.
        """
        from osprey.deployment import reset as reset_mod
        from osprey.deployment.deployment_record import (
            DEPLOYMENT_RECORD_RELPATH,
            DeploymentRecord,
            read_deployment_record,
            write_deployment_record,
        )

        monkeypatch.setenv("CONTAINER_RUNTIME", "docker")
        record = DeploymentRecord("podman", "earlier-name")
        write_deployment_record(exemplar_repo, record)
        monkeypatch.setattr(
            "osprey.deployment.reset.reset_for_reinit",
            lambda repo_root, **kw: (
                (repo_root / DEPLOYMENT_RECORD_RELPATH).unlink(missing_ok=True),
                _completed_reset(repo_root),
            )[1],
        )
        swept: list[tuple[str, str]] = []

        class _Probe:
            def __init__(self, runtime, **_kw):
                self.runtime = runtime

            def containers_for_project(self, project):
                swept.append((self.runtime, project))
                return [reset_mod.Resource("container", f"{project}-old")]

            def volumes_for_project(self, _project):
                return []

        monkeypatch.setattr(reset_mod, "RuntimeProbe", _Probe)
        # The sweep itself is under test; the host it lists is the probe above.
        monkeypatch.setattr(
            "osprey.cli.init_cmd._surviving_project_resources", _surviving_project_resources
        )

        result = init_exemplar(runner, exemplar_repo, "--reset")

        printed = " ".join(caplog.text.split())
        assert read_deployment_record(exemplar_repo) is None
        assert swept == [(record.runtime, record.compose_project)]
        assert result.exit_code != 0
        assert (
            f"{record.runtime} ps -aq --filter "
            f"label=com.docker.compose.project={record.compose_project}"
        ) in printed

    def test_the_refusal_on_a_used_name_offers_the_flag(self, exemplar_repo, runner):
        """The wall an operator hits is where they must learn the way through it.

        Without ``--reset`` named here, the only advertised way past a used name
        is ``--force``, which leaves the previous deployment's containers and
        volumes in place — and the stale-store refusal that follows sends them
        to ``osprey reset``, a verb that wants the repo they were told to
        re-create.
        """
        result = init_exemplar(runner, exemplar_repo)

        assert result.exit_code == 2
        assert "--reset" in result.output

    def test_without_the_flag_nothing_is_reset(self, runner, tmp_path, monkeypatch):
        """The default must never destroy a volume — that is what the flag is for."""
        calls: list = []
        monkeypatch.setattr(
            "osprey.deployment.reset.reset_for_reinit",
            lambda repo_root, **kw: calls.append(repo_root) or _completed_reset(repo_root),
        )

        result = runner.invoke(
            cli, ["init", str(tmp_path / "demo"), "--preset", "hello-world", "--no-git"]
        )

        assert result.exit_code == 0, result.output
        assert calls == []


class TestContainerRuntimePreflight:
    """`--reset` and `--up` are checked against a reachable runtime FIRST.

    Both flags need a container runtime for certain — `--reset` reads the
    containers and volumes the previous deployment owns to know what to remove,
    `--up` starts them — and neither can be satisfied without one. Asking after
    the repo is materialized, git-initialized and committed is how a foreseeable
    precondition turns into wreckage: the operator is left with a directory to
    delete, and (since git objects are written read-only) an `rm -r` that stops
    to ask about every one of them.

    So the check moves to the front, next to the other refusals, and the
    contract these tests pin is "nothing was created". The probe inside
    `reset_for_reinit` stays where it is — the runtime can go down between the
    two — but by then it is a guard, not the first news.
    """

    @staticmethod
    def _runtime_down(monkeypatch, message="Docker Desktop is not running.\n\nTo fix this:\n1. x"):
        monkeypatch.setattr(
            "osprey.deployment.runtime_helper.verify_runtime_is_running",
            lambda config=None, **_: (False, message),
        )

    def test_reset_refuses_before_creating_anything(self, runner, tmp_path, monkeypatch):
        self._runtime_down(monkeypatch)
        target = tmp_path / "demo"

        result = runner.invoke(
            cli, ["init", str(target), "--preset", "hello-world", "--no-git", "--reset"]
        )

        assert result.exit_code != 0
        assert not target.exists(), "the repo was created by a run that could not finish"
        assert "Docker Desktop is not running." in result.output

    def test_up_refuses_before_creating_anything(self, runner, tmp_path, monkeypatch):
        self._runtime_down(monkeypatch)
        target = tmp_path / "demo"

        result = runner.invoke(
            cli, ["init", str(target), "--preset", "hello-world", "--no-git", "--up", "-d"]
        )

        assert result.exit_code != 0
        assert not target.exists()

    def test_the_refusal_names_the_flag_that_needed_the_runtime(
        self, runner, tmp_path, monkeypatch
    ):
        """Otherwise the operator reads a Docker complaint out of a verb whose
        job is writing files, with nothing connecting the two."""
        self._runtime_down(monkeypatch)

        result = runner.invoke(
            cli, ["init", str(tmp_path / "demo"), "--preset", "hello-world", "--no-git", "--reset"]
        )

        assert "--reset" in result.output
        assert "Nothing was created" in result.output

    def test_it_escapes_as_a_refusal_not_a_traceback(self, runner, tmp_path, monkeypatch):
        self._runtime_down(monkeypatch)

        result = runner.invoke(
            cli, ["init", str(tmp_path / "demo"), "--preset", "hello-world", "--no-git", "--reset"]
        )

        assert result.exception is None or isinstance(result.exception, SystemExit), (
            f"the refusal escaped as an exception: {result.exception!r}"
        )

    def test_a_plain_init_never_asks_about_the_runtime(self, runner, tmp_path, monkeypatch):
        """An init that neither resets nor starts anything writes files and
        stops. Making it depend on a running Docker would be a precondition it
        has no use for — and would take `osprey init` away from anyone
        preparing a deployment repo on a machine that does not run containers.
        """
        asked: list[object] = []
        monkeypatch.setattr(
            "osprey.deployment.runtime_helper.verify_runtime_is_running",
            lambda config=None, **_: (asked.append(config), (False, "should not be consulted"))[1],
        )
        target = tmp_path / "demo"

        result = runner.invoke(cli, ["init", str(target), "--preset", "hello-world", "--no-git"])

        assert result.exit_code == 0, result.output
        assert asked == []
        assert (target / "profile.yml").is_file()


class TestSetShorthandMistakenForAFlag:
    """`--provider cborg` is a natural guess, and it is not an option.

    The profile's own shorthands are spelled `--set provider=cborg`, and Click
    answers an unknown option by naming whichever one it has that is closest by
    edit distance — a different flag taking a different argument, so the
    operator's first contact with the verb would be a suggestion that does not
    work either. These four keys are the ones `--set` documents, so they are
    the ones worth catching by name.
    """

    @staticmethod
    def _flat(output: str) -> str:
        """One line, so an assertion is not a hostage to where Rich wrapped."""
        return " ".join(output.split())

    @pytest.mark.parametrize(
        ("flag", "value", "key"),
        [
            ("--provider", "cborg", "provider"),
            ("--model", "haiku", "model"),
            ("--connector", "epics", "connector"),
            ("--channel-finder-mode", "hybrid", "channel_finder_mode"),
        ],
    )
    def test_it_names_the_set_spelling_that_works(self, runner, tmp_path, flag, value, key):
        target = tmp_path / "demo"

        result = runner.invoke(
            cli, ["init", str(target), "--preset", "hello-world", "--no-git", flag, value]
        )

        assert result.exit_code == 2, result.output
        assert f"--set {key}={value}" in self._flat(result.output)
        assert not target.exists()

    def test_the_refused_flags_are_the_documented_shorthands(self):
        """The local copy against the definition it was copied from.

        `init_cmd` declares these as options at decoration time and may not
        import the build-profile chain to get them (TR-2, pinned by
        `test_importing_the_module_stays_off_the_heavy_chain`), so the list is
        spelled out there. This is what stops the copy from drifting: a
        shorthand added to `--set` and not to the guard fails here instead of
        quietly going back to Click's nearest-flag guess.
        """
        from osprey.cli.build_profile_resolve import SHORTHAND_OVERRIDE_KEYS
        from osprey.cli.init_cmd import _SHORTHAND_FLAG_KEYS

        assert set(_SHORTHAND_FLAG_KEYS) == set(SHORTHAND_OVERRIDE_KEYS)

    def test_the_real_spelling_still_works(self, runner, tmp_path):
        """The guard is about the flag form; the documented one is untouched."""
        target = tmp_path / "demo"

        result = runner.invoke(
            cli,
            [
                "init",
                str(target),
                "--preset",
                "hello-world",
                "--no-git",
                "--set",
                "model=claude-haiku-4-5",
            ],
        )

        assert result.exit_code == 0, result.output
        assert yaml.safe_load((target / "profile.yml").read_text())["model"] == "claude-haiku-4-5"
