"""Tests for the web-terminal ``seed`` step (osprey.deployment.web_terminals.seeding).

The container runtime is entirely mocked: ``seeding.subprocess.run`` is patched to
record every emitted argv (and its stdin ``input``) instead of touching a real
docker/podman daemon, and ``seeding.get_runtime_command``/``seeding.runtime_env``
are pinned to fixed values. The emitted container scripts are also run through a
real shell against ``tmp_path`` stand-ins. No real container is ever created,
execed into, or removed by these tests.
"""

from __future__ import annotations

import os
import re
import subprocess

import pytest
import yaml

from osprey.deployment.web_terminals import seeding
from osprey.deployment.web_terminals.roster import RENDER_CATALOG_REQUIRED
from tests._renders import tier_render
from tests._scoped_stdlib import scoped

_PROJECT = "demo-project"


def _config(users, *, registry=None, web_terminals_extra=None):
    """Minimal-but-complete facility config exercising every field seed_user_containers reads.

    Every roster runs the default tier ``assistant`` (project ``<_PROJECT>-assistant``)
    unless told otherwise. ``registry`` and ``web_terminals_extra`` (merged into
    ``modules.web_terminals``, e.g. ``renders``/``default_tier``/``image_source``) let
    render-resolution tests build on top of this without duplicating the whole config
    shape; extra ``renders`` join the default one.
    """
    web_terminals: dict = {
        "enabled": True,
        "users": users,
        "default_tier": "assistant",
        "renders": {"assistant": tier_render("assistant", f"{_PROJECT}-assistant")},
    }
    extra = dict(web_terminals_extra or {})
    web_terminals["renders"].update(extra.pop("renders", {}))
    web_terminals.update(extra)
    config = {
        "project_name": _PROJECT,
        "facility": {"prefix": "dls"},
        "system": {"timezone": "UTC"},
        "modules": {"web_terminals": web_terminals},
    }
    if registry is not None:
        config["registry"] = registry
    return config


def _write_config(tmp_path, config):
    path = tmp_path / "config.yml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    return path


class _ReadySet(set):
    """A plain ``set`` of "ready" container names, plus a ``.failing`` sibling set.

    Subclassing (rather than returning a 4-tuple) keeps every existing
    ``ready.add(container)`` call site working unchanged for tests that only
    care about the not-ready/ready distinction; tests exercising the
    systemic-failure path additionally reach into ``ready.failing``.
    """

    def __init__(self) -> None:
        super().__init__()
        self.failing: set[str] = set()
        self.owner: str = "1000:1000"
        self.runtime_uid: str | None = None


_FAKE_STDERR = b"boom: chown: unknown user dispatch"


@pytest.fixture
def fake_runtime(monkeypatch):
    """Patch subprocess.run + get_runtime_command/runtime_env; return recorded calls.

    ``ready`` is a mutable ``_ReadySet`` of container names ``inspect`` should
    report as existing; tests populate it before calling
    seed_user_containers/seed_web_terminals to control which users' containers
    are "ready". ``ready.failing`` additionally marks containers whose exec
    calls should fail (``check=True`` raises ``CalledProcessError`` with
    ``_FAKE_STDERR``, mimicking a real non-zero exec exit). Returns
    ``(calls, inputs, ready)``: ``calls`` records every emitted argv in order,
    ``inputs`` records the matching ``input=`` payload (``None`` for the
    ``inspect`` calls, which have none).
    """
    calls: list[list[str]] = []
    inputs: list[bytes | None] = []
    ready = _ReadySet()
    # Captured BEFORE the patch below: the owner branch runs the real emitted
    # script through a real shell when ``ready.runtime_uid`` is set, and
    # ``subprocess.run`` is by then this very fake.
    real_run = subprocess.run

    def _fake_run(
        argv,
        capture_output=True,  # noqa: ARG001 - subprocess.run's keywords
        text=False,  # noqa: ARG001 - subprocess.run's keywords
        env=None,  # noqa: ARG001 - subprocess.run's keywords
        check=False,
        input=None,
    ):
        calls.append(list(argv))
        inputs.append(input)
        if argv[1] == "inspect":
            name = argv[-1]
            rc = 0 if name in ready else 1
            return subprocess.CompletedProcess(argv, returncode=rc, stdout="", stderr="")
        if argv[1] == "exec" and "id -u" in argv[-1]:
            # Owner query: [runtime, "exec", container, "sh", "-c", <id script>],
            # deliberately WITHOUT -u 0 so it reports the image's configured user.
            container = argv[2]
            if container in ready.failing:
                if check:
                    raise subprocess.CalledProcessError(
                        1, argv, output="", stderr=_FAKE_STDERR.decode()
                    )
                return subprocess.CompletedProcess(argv, returncode=1, stdout="", stderr="")
            if ready.runtime_uid is not None:
                # The image declares OSPREY_RUNTIME_UID. Rather than stubbing
                # what the container "would" answer, run the REAL emitted
                # script through a real shell with that variable in the env, so
                # what is under test is the script's own precedence.
                real = real_run(
                    ["sh", "-c", argv[-1]],
                    capture_output=True,
                    text=True,
                    env={
                        "PATH": os.environ.get("PATH", ""),
                        "OSPREY_RUNTIME_UID": ready.runtime_uid,
                    },
                )
                return subprocess.CompletedProcess(
                    argv, returncode=real.returncode, stdout=real.stdout, stderr=real.stderr
                )
            return subprocess.CompletedProcess(
                argv, returncode=0, stdout=f"{ready.owner}\n", stderr=""
            )
        container = argv[5] if len(argv) > 5 else None
        if container in ready.failing:
            if check:
                raise subprocess.CalledProcessError(1, argv, output=b"", stderr=_FAKE_STDERR)
            return subprocess.CompletedProcess(argv, returncode=1, stdout=b"", stderr=_FAKE_STDERR)
        return subprocess.CompletedProcess(argv, returncode=0, stdout=b"", stderr=b"")

    scoped(monkeypatch, seeding, "subprocess", run=_fake_run)
    monkeypatch.setattr(seeding, "get_runtime_command", lambda config=None: ["docker", "compose"])
    monkeypatch.setattr(seeding, "runtime_env", lambda config, base_env=None, **kw: {"FAKE": "env"})
    return calls, inputs, ready


def _reconcile_calls(calls):
    """Filter recorded argvs down to the reconcile exec calls.

    argv layout: [runtime, "exec", "-u", "0", "-i", container, "sh", "-c", script,
    "sh", owner, context rule, skills dir].
    """
    return [c for c in calls if len(c) >= 9 and c[8] == seeding._RECONCILE_SH]


def _render_zone(project=f"{_PROJECT}-assistant"):
    return f"/app/{project}/build"


# =============================================================================
# what the reconcile does in a container
# =============================================================================


def test_reconcile_writes_nothing_into_the_container(tmp_path, monkeypatch, fake_runtime):
    """The instructions are built into ``CLAUDE.md``: no text is piped in, and
    a ``base.md`` or ``extra.md`` beside the build is never read."""
    calls, inputs, ready = fake_runtime
    monkeypatch.chdir(tmp_path)
    overlay = tmp_path / "build" / "docker" / "web-terminal-context"
    (overlay / "alice").mkdir(parents=True)
    (overlay / "base.md").write_text("BASE\n", encoding="utf-8")
    (overlay / "alice" / "extra.md").write_text("EXTRA\n", encoding="utf-8")
    container = f"{_PROJECT}-web-alice"
    ready.add(container)

    seeding.seed_user_containers(_config(["alice"]))

    (argv,) = _reconcile_calls(calls)
    assert argv[0] == "docker"
    assert argv[1:6] == ["exec", "-u", "0", "-i", container]
    assert inputs[calls.index(argv)] is None
    assert "cat >" not in argv[8]
    assert all(b"BASE" not in (i or b"") and b"EXTRA" not in (i or b"") for i in inputs)


def test_reconcile_targets_the_project_a_launch_loads(tmp_path, monkeypatch, fake_runtime):
    """The retired rule is removed where a ``--setting-sources project`` launch
    would read it: the render zone's ``.claude/rules/``; skills beside it."""
    calls, inputs, ready = fake_runtime
    monkeypatch.chdir(tmp_path)
    ready.add(f"{_PROJECT}-web-alice")

    seeding.seed_user_containers(_config(["alice"]))

    (argv,) = _reconcile_calls(calls)
    assert argv[11] == f"{_render_zone()}/.claude/rules/web-terminal-context.md"
    assert argv[11] == f"{_render_zone()}/{seeding.CONTEXT_RULE_RELPATH.as_posix()}"
    assert argv[12] == f"{_render_zone()}/.claude/skills"


def test_reconcile_removes_the_retired_user_scope_file(tmp_path, monkeypatch, fake_runtime):
    """Older seeds wrote ``$CLAUDE_CONFIG_DIR/CLAUDE.md``; it is removed."""
    calls, inputs, ready = fake_runtime
    monkeypatch.chdir(tmp_path)
    ready.add(f"{_PROJECT}-web-alice")

    seeding.seed_user_containers(_config(["alice"]))

    (argv,) = _reconcile_calls(calls)
    assert "rm -f /data/claude-config/CLAUDE.md\n" in argv[8]


def _run_reconcile(rule, skills):
    """Run the emitted script through a real shell, ownership lines aside.

    ``chown`` to another user needs root, and ``/data/claude-config`` is the
    container's, so those lines are dropped; what is left is the clean-up.
    """
    script = "\n".join(
        line
        for line in seeding._RECONCILE_SH.splitlines()
        if "chown" not in line and "/data/claude-config" not in line
    )
    result = subprocess.run(
        ["sh", "-c", script, "sh", "0:0", str(rule), str(skills)],
        capture_output=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr


def test_reconcile_script_removes_the_rule_and_seeded_skills_in_a_real_shell(tmp_path):
    """A running container keeps nothing an earlier seed wrote.

    The context rule goes (its text is in ``CLAUDE.md`` now, and would be read
    twice), and so does every skill directory carrying the seed's sentinel. A
    skill without the sentinel — the build's own, or one placed by hand —
    survives.
    """
    rule = tmp_path / "build" / ".claude" / "rules" / "web-terminal-context.md"
    rule.parent.mkdir(parents=True)
    rule.write_text("BASE\nEXTRA\n", encoding="utf-8")
    skills = tmp_path / "build" / ".claude" / "skills"
    (skills / "seeded").mkdir(parents=True)
    (skills / "seeded" / "SKILL.md").write_text("x", encoding="utf-8")
    (skills / "seeded" / ".deploy-managed").touch()
    (skills / "built").mkdir()
    (skills / "built" / "SKILL.md").write_text("y", encoding="utf-8")

    _run_reconcile(rule, skills)

    assert not rule.exists()
    assert not (skills / "seeded").exists()
    assert (skills / "built" / "SKILL.md").read_text(encoding="utf-8") == "y"


def test_reconcile_script_is_idempotent_on_a_clean_container(tmp_path):
    """Nothing to remove — no rule file, no skills directory, or an empty one."""
    rule = tmp_path / "build" / ".claude" / "rules" / "web-terminal-context.md"
    skills = tmp_path / "build" / ".claude" / "skills"

    _run_reconcile(rule, skills)
    skills.mkdir(parents=True)
    _run_reconcile(rule, skills)

    assert not rule.exists()
    assert skills.is_dir()


def test_a_build_without_web_terminals_carries_no_web_terminal_context(tmp_path):
    """The shared base text reaches web-terminal logins only: a plain build's
    project instructions hold none of it, and no copy of it is installed."""
    from importlib.resources import files

    from osprey.cli.templates.manager import TemplateManager
    from tests._preset_data import create_project_as_built

    project_dir = create_project_as_built(
        TemplateManager(),
        project_name="plain",
        output_dir=tmp_path,
        data_bundle="demo",
        context={"channel_finder_mode": "hierarchical"},
    )
    base = (
        files("osprey.templates")
        .joinpath("claude_code/web-terminal-context/base.md")
        .read_text(encoding="utf-8")
    )
    marker = base.splitlines()[0]
    assert marker.strip(), "base.md opens with a heading to look for"

    assert not (project_dir / "docker" / "web-terminal-context").exists()

    assert not (project_dir / seeding.CONTEXT_RULE_RELPATH).exists()
    instructions = [project_dir / "CLAUDE.md", *(project_dir / ".claude").rglob("*.md")]
    for path in instructions:
        assert base not in path.read_text(encoding="utf-8"), path
        assert marker not in path.read_text(encoding="utf-8"), path


def test_reconcile_hands_the_whole_volume_to_the_runtime_user(tmp_path, monkeypatch, fake_runtime):
    """The volume chown is recursive and comes first.

    A claude-config volume that outlived a root-running image keeps root-owned
    ``projects/`` / ``session-env/`` / ``sessions/`` under an osprey-owned top
    directory; a non-recursive chown leaves every SessionStart hook failing
    with EACCES and no transcript persisting.
    """
    calls, inputs, ready = fake_runtime
    monkeypatch.chdir(tmp_path)
    ready.add(f"{_PROJECT}-web-alice")

    seeding.seed_user_containers(_config(["alice"]))

    (argv,) = _reconcile_calls(calls)
    script = argv[8]
    assert 'chown -R "$owner" /data/claude-config\n' in script
    assert script.index('chown -R "$owner" /data/claude-config') < script.index('rm -f "$2"')
    # $0, then $1 = the queried owner the recursive chown applies.
    assert argv[9:11] == ["sh", "1000:1000"]


def test_no_base_md_is_needed(tmp_path, monkeypatch, fake_runtime):
    """Nothing is read from the overlay tree, so a build without one reconciles."""
    calls, inputs, ready = fake_runtime
    monkeypatch.chdir(tmp_path)
    ready.add(f"{_PROJECT}-web-alice")

    seeding.seed_user_containers(_config(["alice"]))

    assert len(_reconcile_calls(calls)) == 1


# =============================================================================
# render resolution
# =============================================================================


def test_no_catalog_config_raises_before_touching_runtime(tmp_path, monkeypatch, fake_runtime):
    """A roster with no render catalog names no project, so seeding refuses
    before any container is inspected."""
    calls, inputs, ready = fake_runtime
    monkeypatch.chdir(tmp_path)
    ready.add(f"{_PROJECT}-web-alice")
    config = _config(["alice"])
    del config["modules"]["web_terminals"]["renders"]
    del config["modules"]["web_terminals"]["default_tier"]

    with pytest.raises(ValueError, match=re.escape(RENDER_CATALOG_REQUIRED)):
        seeding.seed_user_containers(config)

    assert calls == []


def test_non_default_tier_targets_its_own_project(tmp_path, monkeypatch, fake_runtime):
    """A non-default tier's ``container_project_dir`` drives the targets."""
    calls, inputs, ready = fake_runtime
    monkeypatch.chdir(tmp_path)
    ready.add(f"{_PROJECT}-web-alice")

    config = _config(
        [{"name": "alice", "index": 0, "tier": "beamline-ops"}],
        registry={"url": "registry.example.org"},
        web_terminals_extra={
            "renders": {"beamline-ops": tier_render("beamline-ops", "beamline-ops-app")},
        },
    )

    seeding.seed_user_containers(config)

    (argv,) = _reconcile_calls(calls)
    assert argv[12] == f"{_render_zone('beamline-ops-app')}/.claude/skills"


def test_default_tier_targets_follow_its_project(tmp_path, monkeypatch, fake_runtime):
    calls, inputs, ready = fake_runtime
    monkeypatch.chdir(tmp_path)
    ready.add(f"{_PROJECT}-web-alice")

    config = _config(
        [{"name": "alice", "index": 0}],
        registry={"url": "registry.example.org"},
        web_terminals_extra={
            "default_tier": "ops",
            "renders": {"ops": tier_render("ops", "ops-app")},
        },
    )

    seeding.seed_user_containers(config)

    (argv,) = _reconcile_calls(calls)
    assert argv[11] == f"{_render_zone('ops-app')}/.claude/rules/web-terminal-context.md"


def test_unresolvable_render_raises_before_touching_runtime(tmp_path, monkeypatch, fake_runtime):
    calls, inputs, ready = fake_runtime
    monkeypatch.chdir(tmp_path)
    ready.add(f"{_PROJECT}-web-alice")

    with pytest.raises(ValueError, match="missing"):
        seeding.seed_user_containers(_config([{"name": "alice", "index": 0, "tier": "missing"}]))

    assert calls == []


# =============================================================================
# tolerance / hard-error semantics
# =============================================================================


def test_container_not_ready_is_skipped_others_still_seeded(tmp_path, monkeypatch, fake_runtime):
    calls, inputs, ready = fake_runtime
    monkeypatch.chdir(tmp_path)
    ready.add(f"{_PROJECT}-web-bob")  # alice not ready, bob is

    seeding.seed_user_containers(_config(["alice", "bob"]))  # must not raise

    assert {c[5] for c in _reconcile_calls(calls)} == {f"{_PROJECT}-web-bob"}


def test_disabled_web_terminals_is_a_noop(tmp_path, monkeypatch, fake_runtime):
    calls, inputs, ready = fake_runtime
    monkeypatch.chdir(tmp_path)
    config = _config(["alice"])
    config["modules"]["web_terminals"]["enabled"] = False

    seeding.seed_user_containers(config)

    assert calls == []


def test_empty_roster_is_a_noop(tmp_path, monkeypatch, fake_runtime):
    calls, inputs, ready = fake_runtime
    monkeypatch.chdir(tmp_path)

    seeding.seed_user_containers(_config([]))

    assert calls == []


def test_object_form_users_are_seeded_by_name(tmp_path, monkeypatch, fake_runtime):
    calls, inputs, ready = fake_runtime
    monkeypatch.chdir(tmp_path)
    container = f"{_PROJECT}-web-bob"
    ready.add(container)

    seeding.seed_user_containers(_config([{"name": "bob", "index": 3}]))

    (argv,) = _reconcile_calls(calls)
    assert argv[5] == container


def test_seed_web_terminals_loads_config_and_delegates(tmp_path, monkeypatch, fake_runtime):
    calls, inputs, ready = fake_runtime
    monkeypatch.chdir(tmp_path)
    container = f"{_PROJECT}-web-alice"
    ready.add(container)

    seeding.seed_web_terminals(_write_config(tmp_path, _config(["alice"])))

    (argv,) = _reconcile_calls(calls)
    assert argv[5] == container


def test_all_ready_containers_failing_raises_systemic_error(
    tmp_path, monkeypatch, fake_runtime, caplog
):
    calls, inputs, ready = fake_runtime
    monkeypatch.chdir(tmp_path)
    for name in ("alice", "bob"):
        ready.add(f"{_PROJECT}-web-{name}")
        ready.failing.add(f"{_PROJECT}-web-{name}")

    with caplog.at_level("WARNING", logger="deployment.web_terminals.seeding"):
        with pytest.raises(RuntimeError, match="Seeding failed for all 2 ready"):
            seeding.seed_user_containers(_config(["alice", "bob"]))

    # Each per-user warning surfaces the container's stderr, not just "exit status 1".
    assert caplog.text.count(_FAKE_STDERR.decode()) == 2


def test_one_of_two_ready_failing_does_not_raise(tmp_path, monkeypatch, fake_runtime, caplog):
    calls, inputs, ready = fake_runtime
    monkeypatch.chdir(tmp_path)
    ready.add(f"{_PROJECT}-web-alice")
    ready.add(f"{_PROJECT}-web-bob")
    ready.failing.add(f"{_PROJECT}-web-alice")  # bob still succeeds

    with caplog.at_level("DEBUG", logger="deployment.web_terminals.seeding"):
        seeding.seed_user_containers(_config(["alice", "bob"]))  # must not raise

    assert "seeded bob" in caplog.text
    assert "seeded alice" not in caplog.text
    assert _FAKE_STDERR.decode() in caplog.text


def test_all_containers_not_ready_does_not_raise(tmp_path, monkeypatch, fake_runtime):
    """Zero *ready* (attempted) containers is not a systemic failure — just an empty run."""
    calls, inputs, ready = fake_runtime
    monkeypatch.chdir(tmp_path)

    seeding.seed_user_containers(_config(["alice", "bob"]))  # must not raise

    assert _reconcile_calls(calls) == []


# =============================================================================
# optional single-user targeting
# =============================================================================


def test_seed_web_terminals_with_user_seeds_only_that_user(tmp_path, monkeypatch, fake_runtime):
    calls, inputs, ready = fake_runtime
    monkeypatch.chdir(tmp_path)
    ready.add(f"{_PROJECT}-web-alice")
    ready.add(f"{_PROJECT}-web-bob")

    seeding.seed_web_terminals(_write_config(tmp_path, _config(["alice", "bob"])), "alice")

    assert {c[5] for c in _reconcile_calls(calls)} == {f"{_PROJECT}-web-alice"}


def test_seed_web_terminals_unknown_user_raises_value_error(tmp_path, monkeypatch, fake_runtime):
    calls, inputs, ready = fake_runtime
    monkeypatch.chdir(tmp_path)

    with pytest.raises(ValueError, match="carol.*not present"):
        seeding.seed_web_terminals(_write_config(tmp_path, _config(["alice"])), "carol")

    assert calls == []  # nothing touched — not even the ready check


def test_seed_web_terminals_no_user_seeds_all(tmp_path, monkeypatch, fake_runtime):
    calls, inputs, ready = fake_runtime
    monkeypatch.chdir(tmp_path)
    ready.add(f"{_PROJECT}-web-alice")
    ready.add(f"{_PROJECT}-web-bob")

    seeding.seed_web_terminals(_write_config(tmp_path, _config(["alice", "bob"])), None)

    assert {c[5] for c in _reconcile_calls(calls)} == {
        f"{_PROJECT}-web-alice",
        f"{_PROJECT}-web-bob",
    }


# =============================================================================
# ownership follows the container's runtime user
# =============================================================================


def _owner_query_calls(calls):
    """Filter recorded argvs down to the runtime-user queries (id -u based)."""
    return [c for c in calls if c[1] == "exec" and "id -u" in c[-1]]


def test_seed_chowns_to_container_runtime_user(tmp_path, monkeypatch, fake_runtime):
    """The chown owner is queried per container, not hardcoded to any username."""
    calls, inputs, ready = fake_runtime
    monkeypatch.chdir(tmp_path)
    ready.add(f"{_PROJECT}-web-alice")
    ready.owner = "1234:5678"

    seeding.seed_user_containers(_config(["alice"]))

    owner_queries = _owner_query_calls(calls)
    assert len(owner_queries) == 1
    # The query must run as the image's configured user — no -u override.
    assert "-u" not in owner_queries[0]

    (argv,) = _reconcile_calls(calls)
    assert argv[9:11] == ["sh", "1234:5678"]
    assert '"$owner"' in argv[8]


def _run_owner_query(**env):
    """Run the REAL emitted owner-query script through a real shell."""
    result = subprocess.run(
        ["sh", "-c", seeding._OWNER_QUERY_SH],
        capture_output=True,
        text=True,
        env={"PATH": os.environ.get("PATH", ""), **env},
        timeout=60,
    )
    assert result.returncode == 0, result.stderr
    return result.stdout.strip()


def test_owner_query_prefers_the_images_declared_runtime_uid():
    assert _run_owner_query(OSPREY_RUNTIME_UID="4242:4243") == "4242:4243"


def test_owner_query_completes_a_bare_uid_with_the_current_group():
    gid = subprocess.run(
        ["id", "-g"], capture_output=True, text=True, check=True, timeout=60
    ).stdout.strip()
    assert _run_owner_query(OSPREY_RUNTIME_UID="4242") == f"4242:{gid}"


def test_owner_query_falls_back_to_id_when_the_image_declares_nothing():
    uid = subprocess.run(
        ["id", "-u"], capture_output=True, text=True, check=True, timeout=60
    ).stdout.strip()
    gid = subprocess.run(
        ["id", "-g"], capture_output=True, text=True, check=True, timeout=60
    ).stdout.strip()
    assert _run_owner_query() == f"{uid}:{gid}"
    # An image that exports it EMPTY must fall back too, not chown to ":gid".
    assert _run_owner_query(OSPREY_RUNTIME_UID="") == f"{uid}:{gid}"


def test_runtime_uid_in_the_container_becomes_the_seed_owner(tmp_path, monkeypatch, fake_runtime):
    """End to end: the container's OSPREY_RUNTIME_UID is what the volume is chowned to."""
    calls, inputs, ready = fake_runtime
    monkeypatch.chdir(tmp_path)
    ready.add(f"{_PROJECT}-web-alice")
    ready.owner = "1000:1000"  # what `id` would have said — must NOT win
    ready.runtime_uid = "7000:7001"

    seeding.seed_user_containers(_config(["alice"]))

    (argv,) = _reconcile_calls(calls)
    assert argv[9:11] == ["sh", "7000:7001"]


def test_seed_scripts_never_hardcode_a_username(tmp_path, monkeypatch, fake_runtime):
    calls, inputs, ready = fake_runtime
    monkeypatch.chdir(tmp_path)
    ready.add(f"{_PROJECT}-web-alice")

    seeding.seed_user_containers(_config(["alice"]))

    for call in calls:
        for arg in call:
            assert "dispatch:dispatch" not in arg


def test_seed_owner_query_garbage_fails_that_user_only(tmp_path, monkeypatch, fake_runtime):
    """A non-uid:gid owner answer (e.g. an image printing a banner) must not reach chown."""
    calls, inputs, ready = fake_runtime
    monkeypatch.chdir(tmp_path)
    ready.add(f"{_PROJECT}-web-alice")
    ready.add(f"{_PROJECT}-web-bob")
    ready.owner = "welcome to the container\n1000:1000"

    with pytest.raises(RuntimeError, match="Seeding failed for all 2"):
        seeding.seed_user_containers(_config(["alice", "bob"]))

    assert _reconcile_calls(calls) == []  # chown never attempted with garbage
