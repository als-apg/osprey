"""The profile-is-the-source-of-truth roundtrip, driven through the real CLI.

This is the executable contract for the feature's cross-cutting requirement:

    After ``init`` -> ``build`` -> edit the source zone -> ``build``, the render
    reflects EVERY edit and holds no facility-authored state the source cannot
    regenerate.

Everything else here exists to make that sentence checkable end to end, so the
suite is organized as one scripted roundtrip plus the semantics that hang off
it:

1. **Every edit reaches the render** (the :func:`roundtrip` fixture and
   :class:`TestEveryEditReachesTheProject`) — ``osprey init`` a deployment repo,
   build it, then edit one artifact in *every* convention category plus
   ``triggers.yml``, a layer, and the repo ``.env``; rebuild and assert
   each edit landed, and that the rebuild never wrote back into the source.
2. **Nothing unregenerable accumulates** (:class:`TestNoUnregenerableFacilityState`)
   — the render carries no secrets surface at all, the mirror refuses a
   build-owned path, and deleting ``build/`` outright loses nothing the source
   zone owns. The render carries no ``.env`` at all, so there is no merge of the
   profile's ``.env`` into a copy inside the render and no rules governing one;
   that contract is asserted directly, as the *absence* of a secrets surface.
3. **The render stack** — a ``tiers/<name>.yml`` delta anchored at its root,
   what it inherits (convention artifacts, a shadow of a framework render, the
   built-in selection, ownership), its inherited secrets, root-edit staleness,
   and the ways a tier file or a render reference fails.
4. **Standalone builds** — a directory holding one ``profile.yml`` IS a
   deployment repo: it renders into its own ``build/`` and materializes nothing
   beside itself.

Cost control: ``osprey build`` is the slow step, so the scripted roundtrip runs
once per module (``--skip-deps --skip-lifecycle``, which keeps it network-free)
and the read-only assertions share it. Tests that mutate take a copy.

Environment: ``osprey init`` seeds the repo ``.env`` from the shell's exported
provider keys, so every invocation here runs under
:func:`_sanitized_provider_env` — the developer's real keys must not reach a
fixture, and the sentinel value below is what the assertions track through the
pipeline.
"""

from __future__ import annotations

import logging
import os
import shutil
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from unittest.mock import patch

import click
import pytest
import yaml
from click.testing import CliRunner, Result

from osprey.cli.build_cmd import build
from osprey.cli.build_persistence import read_pieces_record
from osprey.cli.init_cmd import init
from osprey.cli.templates.person_text import PERSON_TEXT_IMPORT, person_text_file
from osprey.models.provider_registry import PROVIDER_API_KEYS
from osprey.utils.workspace import TIERS_DIRNAME
from osprey_connectors.dotenv import parse_dotenv_file

# The provider key value the whole suite tracks. `hello-world` selects the
# anthropic provider, so this is the one key `osprey init` seeds.
PROVIDER_VAR = "ANTHROPIC_API_KEY"
PROFILE_KEY_VALUE = "sk-profile-owned-value"

# A secret the operator adds to the profile `.env` by hand — the plain case of
# "a value set in the profile reaches every project built from it".
ARCHIVER_VAR = "FACILITY_ARCHIVER_URL"
ARCHIVER_VALUE = "http://archiver.facility.example:17668"

PRESET = "hello-world"

#: The deployment repo `osprey init` creates. Its root IS the source zone the
#: roundtrip edits, and `build/` inside it is the render it asserts on — one
#: directory, not the two sibling trees the legacy shape had.
REPO_DIRNAME = "facility-repo"

# The roster user whose per-user web-terminal context the roundtrip exercises.
# `hello-world` ships no web_terminals block, so the profile edit turns one on:
# the per-user convention category is roster-derived, and with an empty roster
# the build skips it entirely (which is the render case, asserted separately).
ROSTER_USER = "opsuser"


# ---------------------------------------------------------------------------
# Harness
# ---------------------------------------------------------------------------


@contextmanager
def _sanitized_provider_env() -> Iterator[None]:
    """Run with every provider API key cleared and ours exported.

    ``osprey init`` seeds the repo ``.env`` from ``os.environ``
    (FR-1), and the CLI bulk-loads ``.env`` files back into ``os.environ``
    elsewhere, so an unsanitized run would both leak the developer's real keys
    into a fixture and make the seeded set depend on whose machine ran the
    suite. ``monkeypatch`` is not used because the module-scoped fixture below
    is set up before pytest's function-scoped environment guards exist.
    """
    with patch.dict(os.environ):
        for var in PROVIDER_API_KEYS.values():
            if var:
                os.environ.pop(var, None)
        os.environ[PROVIDER_VAR] = PROFILE_KEY_VALUE
        yield


def _invoke(cli: click.Command, args: list[str]) -> Result:
    """Invoke a CLI command in-process under a sanitized environment."""
    with _sanitized_provider_env():
        return CliRunner().invoke(cli, args)


def _assert_ok(result: Result, what: str) -> None:
    if result.exit_code != 0:
        raise AssertionError(f"{what} failed (exit {result.exit_code}):\n{result.output}")


def _init(repo: Path, *extra: str) -> Result:
    """Materialize the deployment repo at *repo*."""
    return _invoke(init, [str(repo), "--preset", PRESET, "--no-git", *extra])


def _build(repo: Path, *extra: str) -> Result:
    """Re-render *repo*'s build zone.

    There is no ``--force``: a build wipes and re-renders ``build/`` every time,
    which is what makes the second half of this roundtrip a plain rebuild rather
    than an overwrite with a preserve-list.
    """
    return _invoke(
        build,
        ["--repo", str(repo), "--skip-deps", "--skip-lifecycle", *extra],
    )


def _write(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def _profile_yaml(profile_path: Path) -> dict:
    return yaml.safe_load(profile_path.read_text(encoding="utf-8"))


def _config_yaml(project_dir: Path) -> dict:
    return yaml.safe_load((project_dir / "config.yml").read_text(encoding="utf-8"))


def _pieces(project_dir: Path) -> dict[str, dict]:
    """The instruction pieces the render places, by name, from its pieces record."""
    record = read_pieces_record(project_dir)
    assert record is not None, f"{project_dir} has no pieces record"
    return {row["name"]: row for row in record["pieces"] if row["present"]}


def _composed(project_dir: Path, name: str) -> str:
    """The text of piece *name* as the render's ``CLAUDE.md`` carries it."""
    body = _pieces(project_dir)[name]["body"]
    assert body.strip(), name
    assert body.strip() in (project_dir / "CLAUDE.md").read_text(encoding="utf-8"), name
    return body


def _own_text(project_dir: Path, login: str) -> str:
    """*login*'s own text as the render holds it: in its own file, which ``CLAUDE.md`` imports.

    The pieces record names the piece and keeps none of its text; every login
    of the render reads the record.
    """
    row = _pieces(project_dir)[f"person-{login}"]
    assert not row["body"].strip() and row["source"] is None, login
    text = person_text_file(project_dir, login).read_text(encoding="utf-8")
    assert text.strip(), login
    claude_md = (project_dir / "CLAUDE.md").read_text(encoding="utf-8")
    assert PERSON_TEXT_IMPORT in claude_md.splitlines(), login
    assert text.strip() not in claude_md, login
    return text


def _person_render(trip: Roundtrip) -> Path:
    """The roster person's own render, beside the root's under ``build/``."""
    return trip.project_dir / f"{REPO_DIRNAME}-{ROSTER_USER}"


def _user_owned(project_dir: Path) -> set[str]:
    scaffold = _config_yaml(project_dir).get("scaffold") or {}
    return set(scaffold.get("user_owned") or [])


# ---------------------------------------------------------------------------
# The profile edits — one artifact per convention category
# ---------------------------------------------------------------------------

# ``output-styles/control-operator.md`` deliberately collides with a
# framework-rendered style: a profile file must WIN over the framework render.
SHADOWED = "output-styles/control-operator"
SHADOWED_BODY = "# Facility operator style\n\nThis text is the profile's, not the framework's.\n"

# ``agent/rules/safety.md`` replaces the body of a bundled instruction piece
# (``safety`` is always placed): the deployment's text must WIN in ``CLAUDE.md``.
SAFETY_PIECE_BODY = "# Facility safety rule\n\nThis text is the profile's, not the framework's.\n"
OPS_PIECE_BODY = "# Ops rule\n\nThe facility's own operating rule.\n"

#: The roster person's own text: the piece ``person-<user>``, composed into that
#: person's render alone. It needs the person file beside it.
PERSON_TEXT_REL = f"agent/context/{ROSTER_USER}/extra.md"
PERSON_FILE_REL = f"users/{ROSTER_USER}.yml"
PERSON_TEXT_BODY = "# Ops user context\n\nThe ops user reads the vacuum log first.\n"

#: ``(profile-relative source, body)`` for the deployment's instruction pieces:
#: no file lands for them; the build composes each into ``CLAUDE.md``.
PIECE_EDITS: tuple[tuple[str, str], ...] = (
    ("agent/rules/safety.md", SAFETY_PIECE_BODY),
    ("agent/rules/facility-ops.md", OPS_PIECE_BODY),
)

#: ``(profile-relative source, project-relative destination, body)`` for one
#: artifact in every convention category. Directory-shaped categories name a
#: file inside the directory that is copied as a unit.
CONVENTION_EDITS: tuple[tuple[str, str, str], ...] = (
    (
        "agent/output-styles/control-operator.md",
        ".claude/output-styles/control-operator.md",
        SHADOWED_BODY,
    ),
    ("agent/skills/orbit-check/SKILL.md", ".claude/skills/orbit-check/SKILL.md", "# Orbit check\n"),
    ("agent/agents/orbit-writer.md", ".claude/agents/orbit-writer.md", "# Orbit writer agent\n"),
    ("agent/commands/osprey/scan.md", ".claude/commands/osprey/scan.md", "# Scan command\n"),
    ("agent/output-styles/terse.md", ".claude/output-styles/terse.md", "# Terse style\n"),
    (
        "agent/hooks/facility_probe.py",
        ".claude/hooks/facility_probe.py",
        "#!/usr/bin/env python3\n",
    ),
    (
        "agent/mcp_servers/facility_rpc/server.py",
        "_mcp_servers/facility_rpc/server.py",
        "# rpc server\n",
    ),
    (
        "ops/services/facility_gw/docker-compose.yml",
        "services/facility_gw/docker-compose.yml",
        "services: {}\n",
    ),
    ("ops/project/docs/runbook.md", "docs/runbook.md", "# Facility runbook\n"),
)

#: ``scaffold.user_owned`` names the edits above must produce. Ownership follows
#: the DESTINATION, so the three landing outside ``.claude/`` and outside
#: ``services/`` (per-user context, the MCP server, the mirrored doc) are not
#: ownable and are absent by design.
EXPECTED_OWNED = {
    SHADOWED,
    "skills/orbit-check",
    "agents/orbit-writer",
    "commands/osprey/scan",
    "output-styles/terse",
    "hooks/facility_probe.py",
    "services/facility_gw",
}

#: ``(list field, entry)`` naming each list-selected edit above in profile.yml.
#: The hook is not among them: its declaration wires and copies it.
NAMED_ARTIFACTS: tuple[tuple[str, str], ...] = (
    ("skills", "skills/orbit-check"),
    ("agents", "agents/orbit-writer"),
    ("output_styles", "output-styles/terse"),
    ("output_styles", SHADOWED),
)

RENDER_NAME = "reader"

#: A tier adds by name and subtracts nothing, and it is attached by its kind:
#: the resolver turns its web-terminal module off, so the file spells neither.
LAYER_DELTA = """\
name: Facility Reader
"""

TRIGGERS_BODY = """\
dispatcher:
  max_concurrent_runs: 1
triggers:
  facility_alarm:
    type: webhook
    prompt: Investigate the facility alarm.
"""

# The render carries no secrets surface at all: the repo root's `.env` is the
# deployment's whole secret store, and a build writes no copy of it into the
# render. The roundtrip asserts that as an absence — the render holds no
# env-shaped file but the value-free `.env.example`.


def _apply_profile_edits(profile_dir: Path) -> None:
    """Make every edit the roundtrip's contract is stated over.

    Convention artifacts, ``triggers.yml`` + the ``dispatch:`` key that names
    it, a layer, a roster so the per-user context category has
    something to derive from, and two ``.env`` values: the seeded provider key
    (whose value must beat a later hand edit in the project) and a new facility
    secret.
    """
    for source_rel, _dest_rel, body in CONVENTION_EDITS:
        _write(profile_dir / source_rel, body)
    for source_rel, body in PIECE_EDITS:
        _write(profile_dir / source_rel, body)
    _write(profile_dir / PERSON_TEXT_REL, PERSON_TEXT_BODY)
    _write(profile_dir / PERSON_FILE_REL, "skills: []\n")

    _write(profile_dir / "triggers.yml", TRIGGERS_BODY)
    _write(profile_dir / TIERS_DIRNAME / f"{RENDER_NAME}.yml", LAYER_DELTA)

    raw = _profile_yaml(profile_dir / "profile.yml")
    # The profile's own skills, agents and output styles render where a list
    # names them, its rules everywhere, and its hook wherever a declaration
    # wires it.
    for field_name, entry in NAMED_ARTIFACTS:
        listed = raw.setdefault(field_name, [])
        # The deployment's own style takes the place of OSPREY's in the list.
        if entry == SHADOWED and Path(SHADOWED).name in listed:
            listed.remove(Path(SHADOWED).name)
        listed.append(entry)
    raw["dispatch"] = {"triggers": "triggers.yml"}
    config = raw.setdefault("config", {})
    config["claude_code.hooks.SessionStart"] = ["hooks/facility_probe.py"]
    config["modules.web_terminals.enabled"] = True
    config["modules.web_terminals.users"] = [ROSTER_USER]
    # Every terminal runs a tier's render; the roster's one person lands on the
    # tier the edits write at tiers/reader.yml.
    config["modules.web_terminals.default_tier"] = RENDER_NAME
    # The values a roster cannot be deployed without, and which `osprey build`
    # therefore refuses a profile for: the per-user web port family's base,
    # which has no registry default because it is facility-chosen, and the
    # registry every terminal image is named under in registry mode.
    config["modules.web_terminals.web_base_port"] = 20100
    config["registry.url"] = "registry.example.org/demo"
    (profile_dir / "profile.yml").write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")

    # Written as an operator would: the profile `.env` is a file they own.
    (profile_dir / ".env").write_text(
        f"{PROVIDER_VAR}={PROFILE_KEY_VALUE}\n{ARCHIVER_VAR}={ARCHIVER_VALUE}\n",
        encoding="utf-8",
    )


# ---------------------------------------------------------------------------
# The scripted roundtrip
# ---------------------------------------------------------------------------


@dataclass
class Roundtrip:
    """One completed ``init -> build -> edit -> build`` cycle."""

    base: Path
    profile_dir: Path
    project_dir: Path
    #: The shadowed style as the framework rendered it, captured from the
    #: FIRST build — the text a render excluding the profile's shadow must get back.
    framework_shadowed: str = ""
    #: The ``safety`` piece's text as the FIRST build composed it.
    framework_safety_piece: str = ""
    #: The instruction pieces present before any profile edit.
    baseline_pieces: set[str] = field(default_factory=set)

    @property
    def profile_path(self) -> Path:
        return self.profile_dir / "profile.yml"

    def repo_env(self) -> dict[str, str]:
        """The deployment's ``.env`` — at the repo root, beside profile.yml.

        The only one. It is what an operator edits, what every compose
        invocation is pointed at, and what ``osprey up`` mints into. The render
        receives no copy of it.
        """
        return parse_dotenv_file(self.profile_dir / ".env")


@pytest.fixture(scope="module")
def roundtrip(tmp_path_factory: pytest.TempPathFactory) -> Roundtrip:
    """Run the whole scripted roundtrip once; read-only tests share it."""
    base = tmp_path_factory.mktemp("roundtrip")
    profile_dir = base / REPO_DIRNAME
    project_dir = profile_dir / "build"

    _assert_ok(_init(profile_dir), "osprey init")

    result = _build(profile_dir)
    _assert_ok(result, "first osprey build")

    trip = Roundtrip(base=base, profile_dir=profile_dir, project_dir=project_dir)
    trip.framework_shadowed = (project_dir / ".claude" / f"{SHADOWED}.md").read_text(
        encoding="utf-8"
    )
    pieces = _pieces(project_dir)
    trip.framework_safety_piece = pieces["safety"]["body"]
    trip.baseline_pieces = set(pieces)

    _apply_profile_edits(profile_dir)

    _assert_ok(_build(profile_dir), "second osprey build")
    return trip


@pytest.fixture
def workspace(roundtrip: Roundtrip, tmp_path: Path) -> Roundtrip:
    """A private copy of the completed roundtrip, for tests that mutate."""
    base = tmp_path / "copy"
    shutil.copytree(roundtrip.base, base, symlinks=True)
    return Roundtrip(
        base=base,
        profile_dir=base / REPO_DIRNAME,
        project_dir=base / REPO_DIRNAME / "build",
        framework_shadowed=roundtrip.framework_shadowed,
        framework_safety_piece=roundtrip.framework_safety_piece,
        baseline_pieces=set(roundtrip.baseline_pieces),
    )


# ---------------------------------------------------------------------------
# 1. Every edit reaches the render
# ---------------------------------------------------------------------------


class TestEveryEditReachesTheProject:
    """The source zone's edits, and nothing but them, reach the render."""

    @pytest.mark.parametrize(
        ("source_rel", "dest_rel", "body"),
        CONVENTION_EDITS,
        ids=[edit[0] for edit in CONVENTION_EDITS],
    )
    def test_convention_artifact_lands_at_its_destination(
        self, roundtrip: Roundtrip, source_rel: str, dest_rel: str, body: str
    ) -> None:
        landed = roundtrip.project_dir / dest_rel
        assert landed.is_file(), f"{source_rel} did not reach {dest_rel}"
        assert landed.read_text(encoding="utf-8") == body

    @pytest.mark.parametrize(
        ("source_rel", "body"), PIECE_EDITS, ids=[edit[0] for edit in PIECE_EDITS]
    )
    def test_instruction_piece_is_composed_into_claude_md(
        self, roundtrip: Roundtrip, source_rel: str, body: str
    ) -> None:
        """An ``agent/rules/<name>.md`` lands as no file: ``CLAUDE.md`` carries it."""
        name = Path(source_rel).stem
        assert _pieces(roundtrip.project_dir)[name]["target"] == source_rel
        assert _composed(roundtrip.project_dir, name).strip() == body.strip()
        assert not (roundtrip.project_dir / ".claude" / "rules").exists()

    def test_profile_file_wins_over_the_framework_render_it_shadows(
        self, roundtrip: Roundtrip
    ) -> None:
        """The profile's style collides with a framework-rendered one, and its
        ``safety`` piece with the bundled one."""
        rendered = (roundtrip.project_dir / ".claude" / f"{SHADOWED}.md").read_text(
            encoding="utf-8"
        )
        assert rendered == SHADOWED_BODY
        assert rendered != roundtrip.framework_shadowed
        claude_md = (roundtrip.project_dir / "CLAUDE.md").read_text(encoding="utf-8")
        assert SAFETY_PIECE_BODY.strip() in claude_md
        assert roundtrip.framework_safety_piece.strip() not in claude_md

    def test_shadowing_artifacts_are_registered_as_user_owned(self, roundtrip: Roundtrip) -> None:
        """Ownership derives from the destination, uniformly across classes.

        Registration is what makes the next render skip the file and prune
        leave it alone, so it is the durable half of "the profile wins".
        """
        owned = _user_owned(roundtrip.project_dir)
        assert EXPECTED_OWNED <= owned
        # A piece is the deployment's by being in agent/rules/; no copy is owned.
        assert not {name for name in owned if name.startswith("rules/")}

    def test_categories_landing_outside_the_ownership_system_are_not_registered(
        self, roundtrip: Roundtrip
    ) -> None:
        """Landing and being *owned* are different things.

        Per-user text is a piece of the person's render, MCP servers register
        through ``claude_code.servers``, and a mirror file outside ``.claude/``
        has no render that could contest it — so all three arrive without
        entering the ownership system.
        """
        assert _own_text(_person_render(roundtrip), ROSTER_USER).strip() == (
            PERSON_TEXT_BODY.strip()
        )
        for path in (
            "_mcp_servers/facility_rpc/server.py",
            "docs/runbook.md",
        ):
            assert (roundtrip.project_dir / path).is_file(), f"{path} never landed"

        owned = _user_owned(roundtrip.project_dir)
        assert not {name for name in owned if name.startswith("agent/context/")}
        assert not {name for name in owned if name.startswith("context/")}
        assert not {name for name in owned if name.startswith("_mcp_servers/")}
        assert "docs/runbook.md" not in owned

    def test_shadowing_a_framework_artifact_is_announced(
        self, workspace: Roundtrip, caplog: pytest.LogCaptureFixture
    ) -> None:
        """Silently replacing a framework artifact is how an operator loses
        track of which version is running, so every shadow says so.

        At DEBUG: disposition row 35 puts the per-artifact notice below the
        default view, where the render it belongs to already narrates. ``-v``
        is where an operator reads the full list, and this is that reader.
        """
        with caplog.at_level(logging.DEBUG):
            _assert_ok(
                _build(workspace.profile_dir),
                "rebuild for the shadow notice",
            )
        assert f"profile overrides framework output style '{SHADOWED}'" in caplog.text

    def test_triggers_come_from_the_profile(self, roundtrip: Roundtrip) -> None:
        """FR-3: the profile owns ``triggers.yml``; the build copies it in."""
        shipped = yaml.safe_load(
            (roundtrip.project_dir / "triggers.yml").read_text(encoding="utf-8")
        )
        assert "facility_alarm" in shipped["triggers"]

    def test_the_repos_env_holds_the_value_the_edits_wrote(self, roundtrip: Roundtrip) -> None:
        """The repo's own `.env` is the deployment's secret store, and it sits
        beside profile.yml rather than inside the render — which is what makes
        `rm -rf build/` safe to run."""
        assert roundtrip.repo_env()[ARCHIVER_VAR] == ARCHIVER_VALUE

    def test_a_rebuild_never_touches_the_source(self, roundtrip: Roundtrip) -> None:
        """A build replaces the render and reads the source. The source zone is
        replaced only by ``osprey init --force``."""
        for source_rel, _dest, body in CONVENTION_EDITS:
            assert (roundtrip.profile_dir / source_rel).read_text(encoding="utf-8") == body
        for source_rel, body in PIECE_EDITS:
            assert (roundtrip.profile_dir / source_rel).read_text(encoding="utf-8") == body
        assert parse_dotenv_file(roundtrip.profile_dir / ".env")[ARCHIVER_VAR] == ARCHIVER_VALUE


# ---------------------------------------------------------------------------
# 2. Nothing unregenerable accumulates
# ---------------------------------------------------------------------------


class TestNoUnregenerableFacilityState:
    """What the source zone cannot reproduce must not be in the render."""

    def test_the_render_carries_no_secrets_surface_at_all(self, roundtrip: Roundtrip) -> None:
        """The render holds ``.env.example`` and nothing else env-shaped.

        This is the strongest form of "the profile can reproduce the render":
        unregenerable facility state cannot be *dropped* from a file that was
        never written. The build used to derive a project ``.env`` from the
        profile's, which meant a per-key rule deciding what survived a rebuild
        and a second copy of every secret sitting inside the disposable zone.

        ``.env.example`` stays because it carries no values — it is the
        documented list of what the repo's own ``.env`` may hold.
        """
        env_files = {p.name for p in roundtrip.project_dir.glob(".env*")}
        assert env_files == {".env.example"}
        # And the secrets are exactly one level up, where nothing wipes them.
        assert roundtrip.repo_env()[PROVIDER_VAR] == PROFILE_KEY_VALUE

    def test_the_project_mirror_refuses_a_build_owned_path(
        self, workspace: Roundtrip, caplog: pytest.LogCaptureFixture
    ) -> None:
        """The mirror is the escape hatch for files the build does not own.

        Letting it write one the build DOES own would put two writers on the
        same artifact; the refusal names the channel that carries the change
        instead, which is the only way an operator finds it.
        """
        _write(workspace.profile_dir / "ops" / "project" / "config.yml", "control_system: {}\n")
        with caplog.at_level(logging.ERROR):
            result = _build(workspace.profile_dir)
        assert result.exit_code != 0
        assert "config.yml" in caplog.text
        assert "`config:` block" in caplog.text

    def test_deleting_the_project_loses_nothing_the_profile_owns(
        self, workspace: Roundtrip
    ) -> None:
        """The direct measure of regenerability: rebuild from nothing but the profile."""
        shutil.rmtree(workspace.project_dir)
        _assert_ok(_build(workspace.profile_dir), "rebuild after delete")

        for _source_rel, dest_rel, body in CONVENTION_EDITS:
            rebuilt = workspace.project_dir / dest_rel
            assert rebuilt.is_file(), f"{dest_rel} did not come back"
            assert rebuilt.read_text(encoding="utf-8") == body
        for source_rel, body in PIECE_EDITS:
            assert _composed(workspace.project_dir, Path(source_rel).stem).strip() == body.strip()
        person = _own_text(_person_render(workspace), ROSTER_USER)
        assert person.strip() == PERSON_TEXT_BODY.strip()
        assert (workspace.project_dir / "triggers.yml").is_file()

        # The `.env` is not in the render at all, so deleting the render cannot
        # touch it — which is the strongest form of this contract point.
        env = parse_dotenv_file(workspace.profile_dir / ".env")
        assert env[ARCHIVER_VAR] == ARCHIVER_VALUE
        assert env[PROVIDER_VAR] == PROFILE_KEY_VALUE
        assert EXPECTED_OWNED <= _user_owned(workspace.project_dir)


# ---------------------------------------------------------------------------
# 3. The render stack
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def render_project(roundtrip: Roundtrip) -> Path:
    """Render the delta the scripted edits wrote at ``tiers/reader.yml``.

    Nothing is added to the profile here: the delta is one of the roundtrip's
    own edits, so what this renders is the same profile every other test reads.
    """
    project = roundtrip.profile_dir / "build" / f"{REPO_DIRNAME}-{RENDER_NAME}"
    assert project.is_dir(), (
        f"the roundtrip's build should have rendered {project.name} from the "
        f"delta at {TIERS_DIRNAME}/{RENDER_NAME}.yml; build/ holds "
        f"{sorted(p.name for p in (roundtrip.profile_dir / 'build').iterdir())}"
    )
    return project


class TestRenderStack:
    """Contract point 3 — a tier anchors at the root and inherits it whole."""

    def test_delta_inherits_the_roots_convention_artifacts(self, render_project: Path) -> None:
        assert (render_project / ".claude" / "agents" / "orbit-writer.md").is_file()
        assert (render_project / ".claude" / "skills" / "orbit-check" / "SKILL.md").is_file()

    def test_delta_anchors_data_at_the_profile_root(self, render_project: Path) -> None:
        """``data:`` resolves against the root, never against the retired layer directory."""
        assert (render_project / "data" / "channel_limits.json").is_file()

    def test_a_render_carries_no_secrets_of_its_own(
        self, render_project: Path, roundtrip: Roundtrip
    ) -> None:
        """A render project is a container build context sitting inside
        ``build/``, and ``build/`` is documented as safe to ``rm -rf``. Copying
        the repo's secrets into it would put the facility's keys somewhere that
        promise makes disposable — so the render gets none, and reads the
        repo's own ``.env`` at deploy time like every other service.
        """
        assert not (render_project / ".env").exists()
        # The keys are still exactly where they belong, one level up.
        assert roundtrip.repo_env()[PROVIDER_VAR] == PROFILE_KEY_VALUE

    def test_a_tier_inherits_the_roots_own_convention_artifact(
        self, render_project: Path, roundtrip: Roundtrip
    ) -> None:
        for project in (roundtrip.project_dir, render_project):
            assert _composed(project, "facility-ops").strip() == OPS_PIECE_BODY.strip()

    def test_a_tier_inherits_the_roots_builtin_selection(
        self, render_project: Path, roundtrip: Roundtrip
    ) -> None:
        """The root's built-in library artifacts reach every tier render."""
        assert "timezone" in roundtrip.baseline_pieces, "fixture drift: no built-in rule"
        _composed(render_project, "timezone")

    def test_a_tier_inherits_the_roots_shadow_of_a_framework_render(
        self, render_project: Path, roundtrip: Roundtrip
    ) -> None:
        """The profile's shadows win in a tier render exactly as they do at the
        root: a tier cannot get the framework's style or safety text back."""
        shadowed = render_project / ".claude" / f"{SHADOWED}.md"
        assert shadowed.read_text(encoding="utf-8") == SHADOWED_BODY
        assert shadowed.read_text(encoding="utf-8") != roundtrip.framework_shadowed
        assert _composed(render_project, "safety").strip() == SAFETY_PIECE_BODY.strip()

    def test_render_ownership_covers_every_inherited_artifact(self, render_project: Path) -> None:
        owned = _user_owned(render_project)
        assert SHADOWED in owned
        assert "agents/orbit-writer" in owned
        assert not {name for name in owned if name.startswith("rules/")}

    def test_render_build_skips_per_user_context(
        self, render_project: Path, roundtrip: Roundtrip
    ) -> None:
        """A person's text is built into that person's render alone: the tier
        render the person runs on and the root render carry none of it."""
        piece = f"person-{ROSTER_USER}"
        _own_text(_person_render(roundtrip), ROSTER_USER)
        for project in (roundtrip.project_dir, render_project):
            assert piece not in _pieces(project), project.name
            claude_md = (project / "CLAUDE.md").read_text(encoding="utf-8")
            assert PERSON_TEXT_BODY.strip() not in claude_md, project.name
            assert PERSON_TEXT_IMPORT not in claude_md.splitlines(), project.name
            assert not person_text_file(project, ROSTER_USER).exists(), project.name

    @pytest.mark.usefixtures("workspace")
    def test_a_root_edit_moves_the_repos_one_drift_verdict(self, tmp_path: Path) -> None:
        """One repo, one drift verdict, renders folded into it.

        Editing the root has to register as drift, and it registers in exactly
        one place: ``build/.osprey-manifest.json``. A render carries its
        own manifest for what runs inside its container, but deliberately no
        per-key digests — the repo's fingerprint already folds every delta in,
        and a second set nothing consults would be a second hash mechanism.

        Built fresh rather than taken from the shared ``workspace`` copy, so
        the edit lands on a repo no other test reads.
        """
        from osprey.deployment.staleness import DriftState, check_drift

        repo = tmp_path / "drift-probe"
        _assert_ok(_init(repo), "osprey init")
        _assert_ok(_build(repo), "osprey build")
        assert check_drift(repo).state is DriftState.CLEAN

        profile = repo / "profile.yml"
        profile.write_text(
            profile.read_text(encoding="utf-8") + "\ndeploy_services: false\n", encoding="utf-8"
        )

        report = check_drift(repo)
        assert report.state is DriftState.DRIFT, report.message


class TestRenderReferenceErrors:
    """Contract point 3, error half — every unusable reference is actionable."""

    def test_extends_inside_renders_is_rejected(
        self, workspace: Roundtrip, caplog: pytest.LogCaptureFixture
    ) -> None:
        _write(
            workspace.profile_dir / TIERS_DIRNAME / "bad.yml",
            f"name: Bad\nextends: {PRESET}\n",
        )
        with caplog.at_level(logging.ERROR):
            result = _build(workspace.profile_dir)
        assert result.exit_code != 0
        assert "extends" in caplog.text
        assert f"{TIERS_DIRNAME}/" in caplog.text

    def test_exclude_inside_a_tier_is_rejected(
        self, workspace: Roundtrip, caplog: pytest.LogCaptureFixture
    ) -> None:
        """A tier adds by name; subtracting is the root profile's own lists."""
        _write(
            workspace.profile_dir / TIERS_DIRNAME / "bad.yml",
            "name: Bad\nexclude:\n  skills:\n    - skills/orbit-check\n",
        )
        with caplog.at_level(logging.ERROR):
            result = _build(workspace.profile_dir)
        assert result.exit_code != 0
        assert "a tier adds by name" in caplog.text

    def test_a_renders_file_without_a_root_is_rejected(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        """A ``tiers/`` directory with no ``profile.yml`` above it is not a
        deployment repo: the deltas in it have nothing to merge over, so there
        is nothing to render and the refusal has to say which piece is missing.
        """
        _write(tmp_path / TIERS_DIRNAME / "lonely.yml", "name: Lonely\n")
        with caplog.at_level(logging.ERROR):
            result = _build(tmp_path)
        assert result.exit_code != 0

    def test_a_catalog_entry_naming_a_missing_delta_is_rejected(self, workspace: Roundtrip) -> None:
        """A render the config names whose tier file is gone cannot be built:
        the refusal names the missing file rather than sending the operator
        through a build."""
        from osprey.deployment.web_terminals.render_images import verify_renders

        with pytest.raises(ValueError, match=r"tiers/ghost\.yml does not exist"):
            verify_renders(
                _catalog_config("ghost", workspace.base),
                _resolved_users("ghost"),
                workspace.profile_dir,
            )


def _catalog_config(render_name: str, base: Path) -> dict:
    """A deploy config whose roster serves, and whose render projection names, the tier ``render_name``."""
    return {
        "modules": {
            "web_terminals": {
                "users": [{"name": "a", "index": 0, "tier": render_name}],
                "renders": {
                    render_name: {
                        "kind": "tier",
                        "project": f"{REPO_DIRNAME}-{render_name}",
                        # Must not exist: the tier file is only resolved for a
                        # render whose project directory is absent.
                        "project_path": str(base / "unrendered-render"),
                    }
                },
            }
        }
    }


def _resolved_users(render_name: str) -> list[dict]:
    project = f"{REPO_DIRNAME}-{render_name}"
    return [
        {
            "name": ROSTER_USER,
            "render": render_name,
            "project": project,
            "image": f"{project}:local",
        }
    ]


# ---------------------------------------------------------------------------
# 4. Bare temp-file profiles stay standalone
# ---------------------------------------------------------------------------


BARE_PROFILE = """\
name: Bare
provider: anthropic
model: claude-haiku-4-5
channel_finder_mode: hierarchical
config:
  control_system.type: virtual_accelerator
  control_system.connector.virtual_accelerator.serving: in_process
  archiver.type: mock_archiver
  approval.enabled: false
  approval.default_policy: always
  hooks.debug: false
"""


def test_a_minimal_profile_directory_builds_standalone(tmp_path: Path) -> None:
    """A directory holding one ``profile.yml`` IS a deployment repo.

    Root discovery's narrow trigger: only a file inside the retired layer directory beside a
    ``profile.yml`` is a delta. Everything else — including a hand-written
    scratch profile like this one — is simply the source zone of the repo it
    sits in, and needs no ``.env`` to render.

    The tree ``data:`` names is empty here. It is required (nothing falls back
    to a packaged tree), but a scratch profile that ships no channel databases
    still builds — the key has to be answered, not filled. The ``config:``
    block spells the posture floor for the same reason: those keys have no
    silent default any more, so the smallest profile that builds is the one
    that states them.
    """
    repo = tmp_path / "scratch"
    _write(repo / "profile.yml", "project_name: scratch\n" + BARE_PROFILE)
    (repo / "data").mkdir(parents=True, exist_ok=True)

    _assert_ok(_build(repo), "minimal repo build")

    assert (repo / "build" / "config.yml").is_file()
    # The render lands INSIDE the repo. Nothing is materialized beside it.
    assert sorted(p.name for p in tmp_path.iterdir()) == ["scratch"]
    assert "build" in {p.name for p in repo.iterdir()}
