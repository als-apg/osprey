"""``osprey set`` — the one sanctioned CLI write into ``profile.yml``.

The verb has one job and a short list of ways it must refuse. What is pinned
here is what makes it trustworthy as the *only* writer:

- the write lands in the repo's ``profile.yml``, in place, with the surrounding
  comments intact — a profile is a hand-edited document, and a writer that
  reflows it is one an operator stops using;
- ``build/config.yml`` is never touched, however the key is spelled: a setting
  that reached only the render would be undone by the next build;
- a command line that cannot be honored in full changes nothing at all, so a
  typo in the third pair cannot leave the first two applied;
- the shorthands absorbed from the retired ``config set-*`` commands land as
  the same literal dotted keys a hand-editor would write;
- standing outside a deployment repo, and writing ``extends``, are refusals.
"""

from __future__ import annotations

import difflib
import json
import shutil
from pathlib import Path

import pytest
from click.testing import CliRunner

from osprey.cli.build_profile import resolve_build_profile
from osprey.cli.set_cmd import set as set_command
from osprey.deployment import staleness
from tests._builds import init_project
from tests.apps._contract import CONTRACT
from tests.cli._lifecycle_build import invoke_build, rendered_config


def _profile_text(repo: Path) -> str:
    return (repo / "profile.yml").read_text(encoding="utf-8")


def _comment_lines(text: str) -> list[str]:
    """Every comment in the document, stripped of the indentation around it."""
    return [line.strip() for line in text.splitlines() if line.lstrip().startswith("#")]


def _invoke(runner: CliRunner, repo: Path, *args: str):
    """Run ``osprey set`` with ``--repo`` rather than a chdir.

    The flag substitutes the directory the walk starts from, so it exercises
    the same resolution an operator standing in the repo gets — without the
    process-global working-directory change an in-process runner would leak
    into every test after it.
    """
    return runner.invoke(set_command, ["--repo", str(repo), *args], catch_exceptions=False)


def _stamp_build(repo: Path) -> Path:
    """Stamp a build manifest carrying the profile's CURRENT fingerprint.

    Enough of a ``build/`` for the drift check to have something to compare
    against: a set that changes a key then reads as drift, which is exactly
    what the hint after the write has to say.
    """
    from osprey.cli.templates.manifest import get_framework_release_version

    fingerprint = staleness.profile_fingerprint(repo / "profile.yml")
    assert fingerprint is not None, "exemplar profile must resolve"
    manifest = staleness.build_manifest_path(repo)
    manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest.write_text(
        json.dumps(
            {
                "schema_version": "1.2.0",
                "creation": {
                    "osprey_version": get_framework_release_version(),
                    "template": "demo",
                    "preset_hash": fingerprint.profile_hash,
                    staleness.KEY_DIGESTS_MANIFEST_KEY: fingerprint.key_digests,
                },
                "build_args": {},
            }
        ),
        encoding="utf-8",
    )
    # The rendered config beside it carries the protected-path list every real
    # build writes; without it the verdict is that, not drift.
    (manifest.parent / "config.yml").write_text("protected_paths: []\n", encoding="utf-8")
    return manifest


# --- the write itself -------------------------------------------------------


def test_top_level_key_written_in_place_with_comments_intact(runner, lifecycle_repo):
    """A shorthand key is replaced where it sits, comments and all."""
    before = _profile_text(lifecycle_repo)
    assert "\nprovider: anthropic\n" in before

    result = _invoke(runner, lifecycle_repo, "provider=cborg")

    assert result.exit_code == 0, result.output
    after = _profile_text(lifecycle_repo)
    assert "\nprovider: cborg\n" in after
    assert "\nprovider: anthropic\n" not in after
    # The block comment above the key.
    assert "# Which model answers." in after
    # Every other line of prose survives the round trip. Counted rather than
    # sampled: a writer that drops the file's comments would still pass any
    # handful of spot checks on the ones near the key it touched.
    assert _comment_lines(after) == _comment_lines(before)


def test_project_name_is_renamed_in_place(runner, lifecycle_repo):
    """``osprey set project_name=`` is how a deployment is renamed."""
    result = _invoke(runner, lifecycle_repo, "project_name=als-renamed")

    assert result.exit_code == 0, result.output
    assert "Not a profile key" not in result.output
    after = _profile_text(lifecycle_repo)
    assert "\nproject_name: als-renamed\n" in after
    assert "\nproject_name: als-exemplar\n" not in after


def test_one_key_produces_a_one_line_diff(runner, lifecycle_repo):
    """The write touches the key's line and nothing else in the document.

    profile.yml is tracked in git, so the diff a set produces is what a
    facility reviews. A round-trip writer that re-indents the file's block
    sequences keeps every comment and still turns a one-word change into an
    80-line diff — comment preservation alone does not cover this, which is
    why the property pinned here is the diff itself.
    """
    before = _profile_text(lifecycle_repo).splitlines()

    result = _invoke(runner, lifecycle_repo, "provider=cborg")

    assert result.exit_code == 0, result.output
    after = _profile_text(lifecycle_repo).splitlines()
    changed = [
        line
        for line in difflib.unified_diff(before, after, lineterm="", n=0)
        if line[:1] in "+-" and not line.startswith(("+++", "---"))
    ]
    # Asserted by shape rather than against the exemplar's exact wording: what
    # must hold is "one line out, one line in", whatever that line says.
    assert len(changed) == 2, "\n".join(changed)
    removed, added = changed
    assert removed.startswith("-provider: ")
    assert added.startswith("+provider: cborg")
    # A trailing comment rides along on the same line it started on.
    assert removed.partition("#")[2] == added.partition("#")[2]


# --- the model is a model id ---------------------------------------------------


@pytest.mark.parametrize("word", ["haiku", "sonnet", "opus"])
def test_a_bare_alias_word_is_refused_naming_the_served_ids(runner, lifecycle_repo, word):
    """Claude Code's alias names are not model ids; nothing is written."""
    before = _profile_text(lifecycle_repo)

    result = runner.invoke(set_command, ["--repo", str(lifecycle_repo), f"model={word}"])

    assert result.exit_code != 0
    assert f"`model={word}` is not a model id" in result.output
    assert "claude-sonnet-5" in result.output
    assert _profile_text(lifecycle_repo) == before


def test_a_served_id_is_written_without_a_note(runner, lifecycle_repo):
    result = _invoke(runner, lifecycle_repo, "model=claude-opus-5")

    assert result.exit_code == 0, result.output
    assert "model: claude-opus-5" in _profile_text(lifecycle_repo)
    assert "served list" not in result.output


def test_an_unserved_id_is_written_with_a_note(runner, lifecycle_repo):
    """The build trusts the gateway with an id the catalog does not list; so does set."""
    result = _invoke(runner, lifecycle_repo, "model=claude-opus-4-8-preview")

    assert result.exit_code == 0, result.output
    assert "model: claude-opus-4-8-preview" in _profile_text(lifecycle_repo)
    assert "not in provider 'anthropic''s served list" in result.output


def test_the_model_is_judged_against_the_provider_set_beside_it(runner, lifecycle_repo):
    result = _invoke(runner, lifecycle_repo, "provider=cborg", "model=claude-opus-5-5")

    assert result.exit_code == 0, result.output
    assert "not in provider 'cborg''s served list" in result.output


# --- an agent pin is a model id for an agent ------------------------------------

_PIN = "config.claude_code.agent_models"


def test_an_agent_pin_spelled_as_an_alias_word_is_refused(runner, lifecycle_repo):
    before = _profile_text(lifecycle_repo)

    result = runner.invoke(
        set_command, ["--repo", str(lifecycle_repo), f"{_PIN}.logbook-search=sonnet"]
    )

    assert result.exit_code != 0
    assert f"`{_PIN}.logbook-search=sonnet` is not a model id" in result.output
    assert "claude-sonnet-5" in result.output
    assert _profile_text(lifecycle_repo) == before


def test_an_agent_pin_mapping_is_checked_entry_by_entry(runner, lifecycle_repo):
    before = _profile_text(lifecycle_repo)

    result = runner.invoke(
        set_command, ["--repo", str(lifecycle_repo), f"{_PIN}={{logbook-search: opus}}"]
    )

    assert result.exit_code != 0
    assert f"`{_PIN}.logbook-search=opus` is not a model id" in result.output
    assert _profile_text(lifecycle_repo) == before


def test_an_agent_pin_naming_no_agent_is_refused_with_the_agent_names(runner, lifecycle_repo):
    before = _profile_text(lifecycle_repo)

    result = runner.invoke(
        set_command,
        ["--repo", str(lifecycle_repo), f"{_PIN}.chanel-finder=claude-haiku-4-5"],
    )

    assert result.exit_code != 0
    assert "claude_code.agent_models.chanel-finder: no agent is called" in result.output
    assert "channel-finder" in result.output
    assert _profile_text(lifecycle_repo) == before


def test_a_served_agent_pin_is_written_without_a_note(runner, lifecycle_repo):
    result = _invoke(runner, lifecycle_repo, f"{_PIN}.logbook-search=claude-haiku-4-5")

    assert result.exit_code == 0, result.output
    assert "claude_code.agent_models.logbook-search: claude-haiku-4-5" in (
        _profile_text(lifecycle_repo)
    )
    assert "served list" not in result.output


def test_an_unserved_agent_pin_is_written_with_a_note(runner, lifecycle_repo):
    result = _invoke(runner, lifecycle_repo, f"{_PIN}.logbook-search=claude-opus-4-8-preview")

    assert result.exit_code == 0, result.output
    assert "claude_code.agent_models.logbook-search: claude-opus-4-8-preview" in (
        _profile_text(lifecycle_repo)
    )
    assert "claude-opus-4-8-preview is not in provider 'anthropic''s served list" in (result.output)


def test_a_pin_the_deployment_agent_file_overrides_is_refused(runner, lifecycle_repo):
    agents = lifecycle_repo / "agent" / "agents"
    agents.mkdir(exist_ok=True)
    (agents / "site-helper.md").write_text(
        "---\nname: site-helper\ndescription: Site questions.\nmodel: claude-sonnet-5\n---\n",
        encoding="utf-8",
    )
    before = _profile_text(lifecycle_repo)

    result = runner.invoke(
        set_command, ["--repo", str(lifecycle_repo), f"{_PIN}.site-helper=claude-haiku-4-5"]
    )

    assert result.exit_code != 0
    assert "claude-haiku-4-5 is not what agent/agents/site-helper.md runs (claude-sonnet-5)" in (
        result.output
    )
    assert _profile_text(lifecycle_repo) == before


def test_a_pin_on_an_applications_agent_is_written(runner, lifecycle_repo):
    app_dir = lifecycle_repo / "apps" / "knob"
    (app_dir / "agents").mkdir(parents=True)
    (app_dir / "app.yml").write_text(
        f"contract: {CONTRACT}\nname: knob\nagents: [knob-helper]\n", encoding="utf-8"
    )
    (app_dir / "agents" / "knob-helper.md").write_text(
        "---\nname: knob-helper\ndescription: Knob questions.\ntools: Read\n"
        "delegation: Delegate knob questions.\n---\n",
        encoding="utf-8",
    )
    with (lifecycle_repo / "profile.yml").open("a", encoding="utf-8") as profile:
        profile.write("\napps:\n  knob: {}\n")

    result = _invoke(runner, lifecycle_repo, f"{_PIN}.knob-helper=claude-haiku-4-5")

    assert result.exit_code == 0, result.output
    assert "claude_code.agent_models.knob-helper: claude-haiku-4-5" in (
        _profile_text(lifecycle_repo)
    )


def test_dotted_config_key_replaces_the_literal_entry(runner, lifecycle_repo):
    """``config.`` keys address the profile's dotted entries, not a subtree."""
    result = _invoke(runner, lifecycle_repo, "config.control_system.type=epics")

    assert result.exit_code == 0, result.output
    after = _profile_text(lifecycle_repo)
    assert "control_system.type: epics" in after
    assert "control_system.type: virtual_accelerator" not in after
    # The rest of the config: block is untouched — including the nested
    # web-terminals module a whole-subtree write would have flattened away.
    assert "claude_code.servers.health.enabled: true" in after
    assert "modules.web_terminals:" in after
    assert "- name: alice" in after


def test_multiple_pairs_all_written(runner, lifecycle_repo):
    result = _invoke(
        runner,
        lifecycle_repo,
        "provider=cborg",
        "channel_finder_mode=in_context",
        "config.system.timezone=UTC",
    )

    assert result.exit_code == 0, result.output
    after = _profile_text(lifecycle_repo)
    assert "provider: cborg" in after
    assert "channel_finder_mode: in_context" in after
    assert "system.timezone: UTC" in after


def test_values_are_read_as_yaml(runner, lifecycle_repo):
    """Booleans and numbers land as themselves, not as quoted strings."""
    result = _invoke(
        runner,
        lifecycle_repo,
        "config.ariel.vocabulary.canonical_to_shorthand=true",
        "config.web.panels.events.health_timeout=30",
    )

    assert result.exit_code == 0, result.output
    after = _profile_text(lifecycle_repo)
    assert "ariel.vocabulary.canonical_to_shorthand: true" in after
    assert "web.panels.events.health_timeout: 30" in after


def test_build_config_is_never_touched(runner, lifecycle_repo):
    """Goal 6: the generated config.yml is not what `set` edits."""
    rendered = lifecycle_repo / "build" / "config.yml"
    rendered.parent.mkdir(parents=True, exist_ok=True)
    rendered.write_text(
        "control_system:\n  type: virtual_accelerator\n  connector:\n    virtual_accelerator:\n      serving: in_process\n",
        encoding="utf-8",
    )

    result = _invoke(runner, lifecycle_repo, "connector=epics")

    assert result.exit_code == 0, result.output
    assert (
        rendered.read_text(encoding="utf-8")
        == "control_system:\n  type: virtual_accelerator\n  connector:\n    virtual_accelerator:\n      serving: in_process\n"
    )


# --- shorthand keys ---------------------------------------------------------


def test_connector_shorthand_writes_the_control_system_key(runner, lifecycle_repo):
    """`connector=` writes the control-system key into the PROFILE, not the render."""
    result = _invoke(runner, lifecycle_repo, "connector=virtual_accelerator")

    assert result.exit_code == 0, result.output
    assert "control_system.type: virtual_accelerator" in _profile_text(lifecycle_repo)
    # Reported under the key it actually wrote, so the fold is visible.
    assert "config.control_system.type" in result.output


@pytest.mark.parametrize(
    ("pair", "message"),
    [
        ("connector=epcis", "Unknown connector"),
        # The same refusal materialization makes: a repo profile inherits nothing.
        ("extends=../other/profile.yml", "Cannot override 'extends'"),
        ("model", "KEY=VALUE"),
    ],
    ids=["unknown-connector", "extends", "pair-without-equals"],
)
def test_a_refused_pair_writes_nothing(runner, lifecycle_repo, pair, message):
    before = _profile_text(lifecycle_repo)

    result = _invoke(runner, lifecycle_repo, pair)

    assert result.exit_code != 0
    assert message in result.stderr
    assert _profile_text(lifecycle_repo) == before


def test_the_retired_gateway_shorthand_is_refused_and_writes_nothing(runner, lifecycle_repo):
    """`epics_gateway=` named a facility out of a table core no longer ships.

    A refusal rather than a pass-through: the key is not a profile key, so
    letting it land would write a line the next `osprey build` refuses, under
    a name that reads like it did something.
    """
    before = _profile_text(lifecycle_repo)

    result = _invoke(runner, lifecycle_repo, "epics_gateway=als")

    assert result.exit_code != 0
    assert "epics_gateway" in result.stderr
    # The refusal names the keys that do the job, spelled the way `set` takes them.
    assert "control_system.connector.epics.gateways.read_only.address" in result.stderr
    assert _profile_text(lifecycle_repo) == before


def test_no_facility_gateway_addresses_are_shipped():
    """Core carries no table of named facilities' gateway hostnames."""
    import osprey.templates as templates_pkg

    # A stale ``__pycache__`` from a checkout that still had the table leaves the
    # directory behind with no source in it; the guard is about shipped source.
    data_dir = Path(templates_pkg.__file__).parent / "data"
    assert not data_dir.exists() or not any(data_dir.rglob("*.py")), sorted(data_dir.rglob("*.py"))


# --- unrecognized keys ------------------------------------------------------


def test_a_key_the_schema_does_not_know_is_written_but_called_out(runner, lifecycle_repo):
    """The profile schema is closed, so this key breaks the next build.

    Learning that from `osprey build` — which reports it against ``profile.yml``
    — leaves the operator looking for a hand edit they never made. The warning
    names it here, at the command that wrote it, and still reports the write
    honestly: the value IS in the file.
    """
    result = _invoke(runner, lifecycle_repo, "modle=sonnet")

    assert result.exit_code == 0, result.output
    assert "modle: sonnet" in _profile_text(lifecycle_repo)
    # On stderr, like every warning: a caller piping the write report somewhere
    # still sees this on the terminal.
    assert "Not a profile key: modle" in result.stderr
    assert "Not a profile key" not in result.stdout


def test_recognized_and_config_prefixed_keys_are_never_called_out(runner, lifecycle_repo):
    """The rendered config's key space is open — only the profile's is closed.

    Paired with the test above so a warning that fired on everything (or on
    nothing) cannot read as a pass in either direction.
    """
    result = _invoke(
        runner,
        lifecycle_repo,
        "model=claude-sonnet-5",
        "config.system.timezone=UTC",
        "channel_finder_mode=hierarchical",
    )

    assert result.exit_code == 0, result.output
    assert "Not a profile key" not in result.output


def test_the_connector_shorthand_is_expanded_before_the_key_is_judged(runner, lifecycle_repo):
    """`connector` is a CLI-only spelling that never reaches the profile.

    It is not a schema key, so judging the raw command line rather than the
    expansion would warn about the one key this command exists to expand.
    """
    result = _invoke(runner, lifecycle_repo, "connector=virtual_accelerator")

    assert result.exit_code == 0, result.output
    assert "Not a profile key" not in result.output


# --- refusals ---------------------------------------------------------------


def test_outside_a_repo_is_refused(runner, tmp_path, monkeypatch):
    """No profile.yml at or above cwd — the walk fails, and nothing is written."""
    elsewhere = tmp_path / "not-a-repo"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)

    result = runner.invoke(set_command, ["model=claude-sonnet-5"], catch_exceptions=False)

    assert result.exit_code != 0
    assert "No OSPREY deployment repo found" in result.stderr
    assert "profile.yml" in result.stderr


def test_one_bad_pair_writes_none_of_them(runner, lifecycle_repo):
    """All-or-nothing: the merge fails before the document is rewritten."""
    before = _profile_text(lifecycle_repo)

    result = _invoke(runner, lifecycle_repo, "model=claude-sonnet-5", "connector=nonsense")

    assert result.exit_code != 0
    assert _profile_text(lifecycle_repo) == before


def test_no_pairs_is_a_usage_error(runner, lifecycle_repo):
    result = _invoke(runner, lifecycle_repo)

    assert result.exit_code != 0
    assert "Nothing to set" in result.stderr


# --- discovery and the drift hint -------------------------------------------


def test_resolves_the_repo_from_a_subdirectory(runner, lifecycle_repo, monkeypatch):
    """The walk-up rule: any subdirectory is inside the deployment."""
    monkeypatch.chdir(lifecycle_repo / "facility" / "knowledge")

    result = runner.invoke(set_command, ["model=claude-opus-5"], catch_exceptions=False)

    assert result.exit_code == 0, result.output
    assert "model: claude-opus-5" in _profile_text(lifecycle_repo)


def test_drift_hint_reports_no_build(runner, lifecycle_repo):
    """A repo that has never been built says so rather than claiming sync."""
    result = _invoke(runner, lifecycle_repo, "model=claude-sonnet-5")

    assert result.exit_code == 0, result.output
    assert "build: none" in result.output


def test_drift_hint_reports_the_build_this_edit_invalidated(runner, lifecycle_repo):
    _stamp_build(lifecycle_repo)

    result = _invoke(runner, lifecycle_repo, "model=claude-sonnet-5")

    assert result.exit_code == 0, result.output
    assert "OUT OF DATE" in result.output


def test_written_keys_are_reported(runner, lifecycle_repo):
    result = _invoke(runner, lifecycle_repo, "model=claude-sonnet-5", "config.system.timezone=UTC")

    assert result.exit_code == 0, result.output
    assert str(lifecycle_repo / "profile.yml") in result.output
    assert "model" in result.output
    assert "config.system.timezone" in result.output


# --- the verb is reachable --------------------------------------------------


def test_registered_on_the_top_level_cli():
    """`osprey set` resolves through the lazy group and is listed in --help."""
    from click import Context

    from osprey.cli.main import cli

    with Context(cli) as ctx:
        assert cli.get_command(ctx, "set") is set_command
        assert "set" in cli.list_commands(ctx)


# --- the honesty rule, at the verbs that own it ------------------------------
#
# The write verb is `osprey set`, which is deliberately unguarded — profile.yml
# is a document, and the build is where a profile's claims are judged — so a
# virtual accelerator paired with the mock archiver is refused at BUILD time,
# not at write time: set the pairing, and the next `osprey build`
# refuses it. The pure predicate is pinned in
# packages/osprey-connectors/tests/osprey_connectors_tests/test_honesty_rule.py; what this class pins is the two-verb
# OPERATOR path — an `osprey set` that walks into the pairing is caught by the
# very next build, with the profile-level fix in the message.


def _honesty_repo(tmp_path: Path, name: str = "honesty") -> Path:
    """A minimal buildable repo whose only archive is the mock.

    Written by hand rather than materialized from a preset: every shipped
    preset that runs a control system also declares a real archive, and this
    suite's subject is what happens when a session switches a connector onto a
    deployment that has none. The posture floor still applies, so the mock is
    spelled rather than left unset — an unstated ``archiver.type`` is refused
    before the pairing rule is ever reached.
    """
    repo = tmp_path / name
    repo.mkdir()
    (repo / "profile.yml").write_text(
        "name: Honesty Table\n"
        f"project_name: {name}\n"
        "provider: cborg\n"
        "model: claude-haiku-4-5\n"
        "channel_finder_mode: in_context\n"
        # A tool the write switch governs is put to a human whatever
        # `approval.*` says, so the build requires the hook that asks; naming
        # hooks replaces the bundle's list, so the kill switch and the Write
        # gate are named beside it.
        "hooks:\n"
        "  - writes-check\n"
        "  - approval\n"
        "  - memory-guard\n"
        "config:\n"
        "  control_system.type: epics\n"
        "  archiver.type: mock_archiver\n"
        "  approval.enabled: false\n"
        "  approval.default_policy: always\n"
        "  hooks.debug: false\n"
        "  system.timezone: UTC\n"
        # The ARIEL server is on by framework default and dials this store.
        "  services.postgresql.path: ./services/postgresql\n"
        "  deployed_services: [postgresql]\n",
        encoding="utf-8",
    )
    # The facility and web sources `osprey init` lays down beside the profile.
    # The limits validator reads `channel_limits.json` out of the facility and
    # the Reach Contract refuses a render whose source zone is not there, so the
    # packaged trees are copied whole rather than stubbed.
    from tests._preset_data import bundle_source_root

    shutil.copytree(bundle_source_root(), repo, dirs_exist_ok=True)
    (repo / "facility" / "knowledge").mkdir(parents=True, exist_ok=True)
    return repo


class TestASetPairingIsJudgedAtTheNextBuild:
    def test_va_onto_the_mock_archiver_is_refused(self, runner, tmp_path, caplog):
        repo = _honesty_repo(tmp_path)
        wrote = _invoke(
            runner, repo, "connector=virtual_accelerator", "config.archiver.type=mock_archiver"
        )
        assert wrote.exit_code == 0, wrote.output

        result = invoke_build(repo)

        assert result.exit_code != 0
        # The refusal reaches the operator through the logger, and the Rich
        # handler wraps rendered lines — read the records, which carry the
        # message whole (the repo-wide CliRunner convention).
        assert "mock_archiver" in caplog.text

    def test_va_with_only_the_shipped_mock_archive_is_refused(self, runner, tmp_path, caplog):
        """The pairing is judged on the value, not on who typed it.

        The repo already carries ``archiver.type: mock_archiver`` — the posture
        floor requires the key to be stated — so this session sets only the
        connector. A refusal that depended on the archiver having been written
        in the same session would let the same unsafe pairing through whenever
        the mock came from the profile instead.
        """
        repo = _honesty_repo(tmp_path)
        assert _invoke(runner, repo, "connector=virtual_accelerator").exit_code == 0

        result = invoke_build(repo)

        assert result.exit_code != 0
        assert "archiver.type" in caplog.text
        # A clean report, not a crash.
        assert "Traceback" not in result.output

    def test_the_refusal_names_the_profile_level_fix(self, runner, tmp_path, caplog):
        """The build is the one site that can talk in profile keys, so it must."""
        repo = _honesty_repo(tmp_path)
        assert _invoke(runner, repo, "connector=virtual_accelerator").exit_code == 0

        result = invoke_build(repo)

        assert result.exit_code != 0
        assert "va_archiver" in caplog.text
        assert "mongodb_archiver" in caplog.text

    def test_va_onto_a_real_archive_is_accepted(self, runner, lifecycle_repo):
        """The exemplar pairs the VA with its `va_archiver:` store — legal.

        Resolved rather than built: resolution is where a build judges the
        pairing, and the set leaves the exemplar the VA deployment it was.
        """
        assert _invoke(runner, lifecycle_repo, "connector=virtual_accelerator").exit_code == 0

        profile, _dir = resolve_build_profile(lifecycle_repo / "profile.yml", None)

        assert profile.config["control_system.type"] == "virtual_accelerator"
        assert profile.va_archiver is not None

    def test_an_honest_pairing_with_the_mock_archiver_builds(self, runner, tmp_path):
        """Two machines whose history the mock does not invent.

        A real machine with no archive attached yet is a real facility state.
        The simulator in process has no recorder, so its synthesized archive
        lies about nothing.
        """
        repo = init_project(tmp_path, "hello-world", "honest")
        serving = "control_system.connector.virtual_accelerator.serving"
        profile = repo / "profile.yml"
        lines = _profile_text(repo).splitlines(keepends=True)
        kept = [line for line in lines if not line.startswith(f"  {serving}:")]
        assert len(kept) == len(lines) - 1
        profile.write_text("".join(kept), encoding="utf-8")

        for pairs in (
            ["connector=epics"],
            ["connector=virtual_accelerator", f"config.{serving}=in_process"],
        ):
            wrote = _invoke(runner, repo, *pairs)
            assert wrote.exit_code == 0, wrote.output
            result = invoke_build(repo)
            assert result.exit_code == 0, (pairs, result.output)
            assert rendered_config(repo)["archiver"]["type"] == "mock_archiver", pairs

    def test_a_case_wrong_spelling_is_refused_at_set_and_writes_nothing(self, runner, tmp_path):
        """`Virtual_Accelerator` must not slip past the honesty rule as an
        unknown type: the shorthand refuses it at write time, with the
        case-corrected suggestion, and the profile is left untouched."""
        repo = _honesty_repo(tmp_path)
        before = _profile_text(repo)

        result = _invoke(runner, repo, "connector=Virtual_Accelerator")

        assert result.exit_code != 0
        assert "virtual_accelerator" in result.output
        assert _profile_text(repo) == before
