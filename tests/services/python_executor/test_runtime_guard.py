"""Tests for the runtime filesystem guard the execution wrapper emits.

The guard exists because the pre-execution walker only sees *literal* paths in
*standard* spellings. ``open(Path('bui' + 'ld') / 'config.yml', 'w')`` gets past
it; the emitted guard does not care how the path was spelled, because it runs in
the child and inspects the resolved path at the moment of the call.

Two properties are load-bearing and are asserted separately here:

* **Unconditional.** The guard is installed in ``readwrite`` runs exactly as in
  ``readonly`` ones. Approving a run to move a magnet is not approving it to
  rewrite the profile that decides what the *next* run may do, so the mode
  changes the refusal's wording and nothing else.
* **Auditable in readonly.** The readonly wording carries
  :data:`READONLY_REFUSAL_MARKER`, which is the only thing
  ``report_runtime_refusal`` scans the child's stderr for. Lose the marker and
  the refusal still holds but silently stops reaching the operator alert and the
  audit ledger.

Behavioural tests run the emitted source in a **real subprocess**, like the
sibling ``test_fs_guard.py`` suite: the guard is source code whose whole point is
what it does to a live interpreter's ``builtins.open``, and running it in-process
would leak patched entry points into every test after it. Two tests run the
*whole* generated wrapper, which is the only way to prove that the wrapper's own
metadata, results and figure writes still land with the guard installed.

Fixture-isolation note: every root is ``resolve()``d, because the guard resolves
the candidate path before comparing — on macOS an unresolved ``/var/...`` root
would never match a resolved ``/private/var/...`` candidate.
"""

import json
import os
import subprocess
import sys
import textwrap
from dataclasses import dataclass
from pathlib import Path

import pytest

from osprey import repo_layout
from osprey.mcp_server.python_executor.executor import (
    PROFILE_SOURCE_ENTRIES,
    resolve_permitted_roots,
    resolve_protected_roots,
)
from osprey.services.python_executor.execution.fs_guard import (
    DEFAULT_DENYLIST_PREFIX,
    EXECUTOR_PATCH_TARGETS,
)
from osprey.services.python_executor.execution.wrapper import (
    READONLY_REFUSAL_MARKER,
    ExecutionWrapper,
)
from osprey.utils.workspace import (
    PRE_UPGRADE_AUDIT_RELPATH,
    RETIRED_LAYER_DIRS,
    RUNTIME_DIR_RELPATH,
    TIERS_DIRNAME,
)
from tests.services.python_executor._child_env import child_env

_GUARD_BANNER = "OSPREY filesystem guard"


# --------------------------------------------------------------------------
# Fixture: a deployment repo with both zones in it
# --------------------------------------------------------------------------


@dataclass
class _Project:
    """A throwaway deployment repo, plus the machinery to probe it."""

    root: Path
    build: Path
    agent_data: Path
    audit: Path
    renders: Path
    execution_folder: Path
    source_file: Path

    def wrapper(
        self, execution_mode: str = "readonly", entries: tuple[str, ...] = ()
    ) -> ExecutionWrapper:
        return ExecutionWrapper(
            execution_mode=execution_mode,
            protected_roots=resolve_protected_roots(
                self.root, entries=entries, permitted_roots=(self.agent_data,)
            ),
            permitted_roots=(self.agent_data,),
        )

    def guard(self, execution_mode: str = "readonly", entries: tuple[str, ...] = ()) -> str:
        return self.wrapper(execution_mode, entries)._get_filesystem_guard(self.execution_folder)

    def probe(
        self, statement: str, execution_mode: str = "readonly", entries: tuple[str, ...] = ()
    ) -> str:
        """Run the guard plus one write *statement* in a child; return its stdout.

        The child's cwd is the repo root, as it is in production, so a relative
        path in the probe resolves the way the agent's would.
        """
        body = textwrap.dedent(
            """
            import io
            import os
            import shutil
            from pathlib import Path

            try:
            {statement}
            except PermissionError as exc:
                print("REFUSED:", exc)
            else:
                print("ALLOWED")
            """
        ).format(statement=textwrap.indent(textwrap.dedent(statement).strip(), "    "))

        script = self.root / "probe_script.py"
        script.write_text(
            self.guard(execution_mode, entries) + "\n" + body + "\n", encoding="utf-8"
        )
        proc = subprocess.run(  # fixed argv, test-authored script
            [sys.executable, str(script)],
            capture_output=True,
            text=True,
            cwd=str(self.root),
            timeout=120,
        )
        assert proc.returncode == 0, (
            f"probe failed rc={proc.returncode}\n"
            f"--- stdout ---\n{proc.stdout}\n--- stderr ---\n{proc.stderr}"
        )
        return proc.stdout.strip()


@pytest.fixture
def project(tmp_path: Path) -> _Project:
    """A repo root with a render zone, a profile source set and a state zone."""
    tmp = tmp_path.resolve()
    root = tmp / "repo"
    build = root / "build"
    agent_data = root / "var" / "agent_data"
    audit = root / PRE_UPGRADE_AUDIT_RELPATH
    renders = root / TIERS_DIRNAME
    execution_folder = agent_data / "data" / "python_executions" / "run_0001"

    for directory in (build, agent_data, audit, renders, execution_folder):
        directory.mkdir(parents=True, exist_ok=True)
    (root / "profile.yml").write_text("project: demo\n", encoding="utf-8")

    # One pre-existing victim per zone, for the delete/overwrite forms.
    for zone in (build, agent_data, renders, audit):
        (zone / "victim.txt").write_text("original\n", encoding="utf-8")

    # Copy source lives outside the repo entirely: a copy's *source* is a read
    # and must never be what makes a case refuse.
    source_file = tmp / "source.txt"
    source_file.write_text("payload\n", encoding="utf-8")

    return _Project(
        root=root,
        build=build,
        agent_data=agent_data,
        audit=audit,
        renders=renders,
        execution_folder=execution_folder,
        source_file=source_file,
    )


# --------------------------------------------------------------------------
# The write forms, exercised against both zones
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class _WriteForm:
    """One way to modify a file, and the shape of path it needs."""

    name: str
    #: ``{target}`` is the path literal; ``{source}`` the external copy source.
    statement: str
    #: "new" — a path that must not exist; "existing" — the zone's victim file.
    target: str


_WRITE_FORMS: tuple[_WriteForm, ...] = (
    _WriteForm("builtins.open", "open({target!r}, 'w').close()", "new"),
    _WriteForm("io.open", "io.open({target!r}, 'w').close()", "new"),
    # pathlib routes through io.open, not builtins.open — patching only the
    # builtin would leave this form wide open.
    _WriteForm("Path.write_text", "Path({target!r}).write_text('x')", "new"),
    _WriteForm("os.remove", "os.remove({target!r})", "existing"),
    _WriteForm("os.makedirs", "os.makedirs({target!r})", "new"),
    _WriteForm("shutil.copyfile", "shutil.copyfile({source!r}, {target!r})", "new"),
    # Planting a link is a write to the directory that receives it, even though
    # nothing is written *through* it. Refusing it is what stops a run from
    # aiming a new entry into the render zone.
    _WriteForm("os.symlink", "os.symlink({source!r}, {target!r})", "new"),
)


def _statement(form: _WriteForm, zone: Path, project: _Project) -> str:
    target = zone / "victim.txt" if form.target == "existing" else zone / f"new_{form.name}"
    return form.statement.format(target=str(target), source=str(project.source_file))


@pytest.mark.parametrize("form", _WRITE_FORMS, ids=lambda f: f.name)
def test_render_zone_writes_are_refused(project: _Project, form: _WriteForm):
    """Every write form is refused under ``build/`` — the render zone."""
    out = project.probe(_statement(form, project.build, project))
    assert out.startswith("REFUSED:"), out
    assert "build" in out


@pytest.mark.parametrize("form", _WRITE_FORMS, ids=lambda f: f.name)
def test_agent_data_writes_are_allowed(project: _Project, form: _WriteForm):
    """The same forms all succeed under ``var/agent_data`` — the agent's zone.

    This is the half that a guard which merely refused everything would also
    pass, which is why it is asserted form by form rather than once.
    """
    assert project.probe(_statement(form, project.agent_data, project)) == "ALLOWED"


@pytest.mark.parametrize("form", _WRITE_FORMS, ids=lambda f: f.name)
def test_render_zone_writes_are_refused_in_readwrite_too(project: _Project, form: _WriteForm):
    """Readwrite approval does not buy a write into the render zone.

    Only the wording differs, and the readwrite wording must not claim the run
    was readonly — the agent would read that as "resubmit as readwrite", which
    it already did.
    """
    out = project.probe(_statement(form, project.build, project), execution_mode="readwrite")
    assert out.startswith("REFUSED:"), out
    assert DEFAULT_DENYLIST_PREFIX in out
    assert READONLY_REFUSAL_MARKER not in out


def test_profile_yml_write_is_refused(project: _Project):
    """A relative ``profile.yml`` write resolves against cwd and is refused."""
    out = project.probe("open('profile.yml', 'w').close()")
    assert out.startswith("REFUSED:"), out
    assert "profile.yml" in out


def test_profile_yml_write_is_refused_in_readwrite(project: _Project):
    out = project.probe("open('profile.yml', 'w').close()", execution_mode="readwrite")
    assert out.startswith("REFUSED:"), out


def test_render_write_is_refused(project: _Project):
    """Renders are the posture itself — a run that rewrites one re-grants it."""
    out = project.probe(f"open({str(project.renders / 'operator.md')!r}, 'w').close()")
    assert out.startswith("REFUSED:"), out


@pytest.mark.parametrize("mode", ["readonly", "readwrite"])
def test_application_directory_writes_are_refused(project: _Project, mode: str):
    """``apps/<name>/`` is deployment source though no longer a layer directory."""
    target = project.root / "apps" / "knob" / "app.yml"
    target.parent.mkdir(parents=True, exist_ok=True)
    out = project.probe(f"open({str(target)!r}, 'w').close()", execution_mode=mode)
    assert out.startswith("REFUSED:"), out


def test_the_applications_directory_is_named_explicitly() -> None:
    """It left the layer directories, so the protected set names it on its own."""
    from osprey.utils.workspace import APPS_DIRNAME, LAYER_DIRNAMES

    assert APPS_DIRNAME not in LAYER_DIRNAMES
    assert APPS_DIRNAME in PROFILE_SOURCE_ENTRIES


@pytest.mark.parametrize("mode", ["readonly", "readwrite"])
def test_person_file_writes_are_refused(project: _Project, mode: str):
    """``users/<name>.yml`` is deployment source: a run may not rewrite a person's settings."""
    target = project.root / "users" / "alice.yml"
    target.parent.mkdir(parents=True, exist_ok=True)
    out = project.probe(f"open({str(target)!r}, 'w').close()", execution_mode=mode)
    assert out.startswith("REFUSED:"), out


def test_the_person_directory_is_named_explicitly() -> None:
    """It is no layer directory, so the protected set names it on its own."""
    from osprey.utils.workspace import LAYER_DIRNAMES, USERS_DIRNAME

    assert USERS_DIRNAME not in LAYER_DIRNAMES
    assert USERS_DIRNAME in PROFILE_SOURCE_ENTRIES


@pytest.mark.parametrize("mode", ["readonly", "readwrite"])
def test_saved_preset_copy_writes_are_refused(project: _Project, mode: str):
    """``.osprey/preset-base/`` decides what ``osprey init --revalidate`` rewrites.

    A tier file that still holds its saved value is replaced with the preset's
    new one, so a run that set the saved ``tiers/admin.yml`` to the operator's
    hardened value would have the next revalidation undo the hardening.
    """
    from osprey.utils.workspace import PRESET_TRACKING_DIRNAME

    saved = project.root / PRESET_TRACKING_DIRNAME / "preset-base" / TIERS_DIRNAME / "admin.yml"
    saved.parent.mkdir(parents=True)
    original = "web:\n  config_panel:\n    enabled: true\n"
    saved.write_text(original, encoding="utf-8")

    out = project.probe(
        f"Path({str(saved)!r}).write_text('web:\\n  config_panel:\\n    enabled: false\\n')",
        execution_mode=mode,
    )
    assert out.startswith("REFUSED:"), out
    assert saved.read_text(encoding="utf-8") == original

    # Relative to the repo root, the way agent code would spell it; and a
    # repo with no saved copy yet is one where planting it is the write to refuse.
    out = project.probe("os.remove('.osprey/preset-base/tiers/admin.yml')", execution_mode=mode)
    assert out.startswith("REFUSED:"), out
    assert saved.read_text(encoding="utf-8") == original
    out = project.probe("os.makedirs('.osprey/other')", execution_mode=mode)
    assert out.startswith("REFUSED:"), out
    assert not (project.root / PRESET_TRACKING_DIRNAME / "other").exists()


@pytest.mark.parametrize("form", _WRITE_FORMS, ids=lambda f: f.name)
def test_pre_upgrade_audit_tree_writes_are_refused(project: _Project, form: _WriteForm):
    """The audit files a deployment kept before the agent record stay on disk
    unchanged: executed code may not delete, rewrite or add to them, in any
    write form."""
    before = sorted(path.name for path in project.audit.iterdir())
    out = project.probe(_statement(form, project.audit, project))
    assert out.startswith("REFUSED:"), out
    assert sorted(path.name for path in project.audit.iterdir()) == before
    assert (project.audit / "victim.txt").read_text(encoding="utf-8") == "original\n"


@pytest.mark.parametrize("form", _WRITE_FORMS, ids=lambda f: f.name)
def test_runtime_minted_certificate_writes_are_refused(project: _Project, form: _WriteForm):
    """The certificates ``osprey up`` mints lie in the state zone, outside every
    source entry, and executed code may still not replace, delete or add to
    them: a run that could swap them could swap the keys a running stack trusts."""
    curve = project.root / RUNTIME_DIR_RELPATH / "bluesky_curve" / "bridge"
    curve.mkdir(parents=True)
    (curve / "victim.txt").write_text("original\n", encoding="utf-8")
    out = project.probe(_statement(form, curve, project))
    assert out.startswith("REFUSED:"), out
    assert sorted(path.name for path in curve.iterdir()) == ["victim.txt"]
    assert (curve / "victim.txt").read_text(encoding="utf-8") == "original\n"


def test_readonly_refusal_carries_the_audit_marker(project: _Project):
    """The readonly wording is what ``report_runtime_refusal`` matches on.

    Without the marker the write is still refused, but the operator alert and
    the audit record never happen — a silent failure of the reporting path, not
    of the guard.
    """
    out = project.probe(f"open({str(project.build / 'x.txt')!r}, 'w').close()")
    assert READONLY_REFUSAL_MARKER in out


def test_reads_under_a_protected_root_still_work(project: _Project):
    """A denylist refuses *writes*. Reading the render zone stays ordinary work."""
    out = project.probe(
        f"""
        _text = open({str(project.build / "victim.txt")!r}).read()
        assert _text == "original\\n", _text
        _text = Path({str(project.build / "victim.txt")!r}).read_text()
        assert _text == "original\\n", _text
        """
    )
    assert out == "ALLOWED"


@pytest.mark.parametrize(
    "target",
    [
        # The run's own output folder is permitted even under a protected parent.
        pytest.param(lambda p: p.execution_folder / "artifact.json", id="execution-folder"),
        # Denylist, not allowlist: everything outside the protected set is fine.
        pytest.param(lambda p: p.source_file.parent / "scratch.txt", id="unrelated-path"),
    ],
)
def test_a_write_outside_the_protected_set_is_allowed(project: _Project, target):
    """A write the denylist does not cover runs as ordinary work."""
    out = project.probe(f"open({str(target(project))!r}, 'w').close()")
    assert out == "ALLOWED"


# --------------------------------------------------------------------------
# Where the guard sits in the generated script
# --------------------------------------------------------------------------


@pytest.mark.parametrize("mode", ["readonly", "readwrite"])
def test_guard_is_emitted_unconditionally(project: _Project, mode: str):
    script = project.wrapper(mode).create_wrapper("x = 1", project.execution_folder)
    assert _GUARD_BANNER in script


def test_guard_is_independent_of_the_readonly_guard(project: _Project):
    """A readwrite run emits no readonly guard and the filesystem guard anyway."""
    wrapper = project.wrapper("readwrite")
    assert wrapper._get_readonly_guard() == ""
    assert _GUARD_BANNER in wrapper._get_filesystem_guard(project.execution_folder)


def test_guard_precedes_user_code_and_restores_after_it(project: _Project):
    """Install before the user code, restore in the finally that follows it."""
    script = project.wrapper().create_wrapper("x = 1", project.execution_folder)
    install = script.index("_install_patched_targets()")
    user_code = script.index("# Execute user code")
    restore = script.index("    _restore_patched_targets()")
    assert install < user_code < restore

    # The restore sits inside the finally block (4-space body indent), not at
    # module level: an early return path must not leave the patches installed.
    finally_at = script.index("\nfinally:")
    assert finally_at < restore


def test_metadata_persistence_runs_after_the_restore(project: _Project):
    """The wrapper's own record is written on unpatched entry points.

    Belt and braces with the permitted roots: if a protected root is ever
    misjudged, the operator still gets the execution metadata that says so.
    """
    script = project.wrapper().create_wrapper("x = 1", project.execution_folder)
    assert script.index("    _restore_patched_targets()") < script.index(
        "open('execution_metadata.json', 'w'"
    )


def test_roots_are_baked_in_not_re_derived(project: _Project):
    """The child gets literals. A child that re-derived could be misdirected."""
    guard = project.guard()
    assert repr(str(project.build)) in guard
    assert repr(str(project.execution_folder)) in guard
    for forbidden in ("resolve_project_root", "load_osprey_config", "import osprey"):
        assert forbidden not in guard


#: The patch roster, frozen by name. A count alone (``len(...) == 19``) says
#: nothing about *which* names are in the set: swap ``os.remove`` for a second
#: spelling of ``os.mkdir`` and the count still passes. Several of the
#: per-target refusal tests in ``test_fs_guard.py`` would also stay green after
#: such a swap, because they exercise a call that delegates to a primitive that
#: is still patched (``os.makedirs`` → ``os.mkdir``, ``shutil.copy`` →
#: ``builtins.open``). This literal is what actually pins the roster; changing
#: it is the deliberate act of widening or narrowing the guard.
EXPECTED_PATCH_TARGETS: tuple[str, ...] = (
    "builtins.open",
    "io.open",
    # ``io.open`` and ``_io.open`` are two module-dict entries pointing at one
    # function; rebinding either leaves the other reachable.
    "_io.open",
    "os.open",
    "os.truncate",
    "os.remove",
    "os.unlink",
    "os.rmdir",
    "os.removedirs",
    "os.rename",
    "os.replace",
    "os.makedirs",
    "os.mkdir",
    "os.symlink",
    "os.link",
    # The C primitives ``os`` re-exports. Same relationship as ``_io.open``:
    # ``os.remove is posix.remove`` today, and patching one name does not
    # reach the other. ``makedirs``/``removedirs`` have no posix twin — they
    # are pure Python in ``os`` and delegate to ``mkdir``/``rmdir``.
    "posix.open",
    "posix.truncate",
    "posix.remove",
    "posix.unlink",
    "posix.rmdir",
    "posix.rename",
    "posix.replace",
    "posix.mkdir",
    "posix.symlink",
    "posix.link",
    "shutil.copy",
    "shutil.copy2",
    "shutil.copyfile",
    "shutil.move",
    "shutil.rmtree",
)


def test_every_widened_patch_target_is_installed(project: _Project):
    """The widened set, not just ``builtins.open``."""
    guard = project.guard()
    for target in EXECUTOR_PATCH_TARGETS:
        assert repr(target) in guard, target


def test_patch_roster_is_exactly_the_frozen_name_set():
    assert EXECUTOR_PATCH_TARGETS == EXPECTED_PATCH_TARGETS


@pytest.mark.parametrize("dropped", EXPECTED_PATCH_TARGETS)
def test_patch_roster_is_exactly_the_frozen_name_set__mutation_drops_one(dropped: str):
    """Losing any single entry must fail the roster check, not just the count."""
    mutated = tuple(name for name in EXPECTED_PATCH_TARGETS if name != dropped)
    with pytest.raises(AssertionError):
        assert mutated == EXPECTED_PATCH_TARGETS


def test_patch_roster_is_exactly_the_frozen_name_set__mutation_swaps_a_name():
    """A same-length roster with a different name must fail it too."""
    mutated = ("os.mkdir",) + EXPECTED_PATCH_TARGETS[1:]
    assert len(mutated) == len(EXPECTED_PATCH_TARGETS)
    with pytest.raises(AssertionError):
        assert mutated == EXPECTED_PATCH_TARGETS


def test_wrapper_without_roots_still_emits_the_guard():
    """A bare wrapper (no project layout known) refuses nothing but is wired."""
    guard = ExecutionWrapper()._get_filesystem_guard(None)
    assert _GUARD_BANNER in guard
    assert "_OSPREY_FS_PROTECTED = ()" in guard


# --------------------------------------------------------------------------
# The whole generated wrapper, in a real subprocess
# --------------------------------------------------------------------------


def _run_full_wrapper(project: _Project, user_code: str, mode: str = "readonly"):
    """Execute a complete generated wrapper the way the adapter does."""
    script = project.execution_folder / "wrapped_script.py"
    script.write_text(
        project.wrapper(mode).create_wrapper(user_code, project.execution_folder),
        encoding="utf-8",
    )

    # osprey must be importable in the child: the wrapper's persistence section
    # imports its serializer.
    env = child_env()

    return subprocess.run(  # fixed argv, generated script
        [sys.executable, str(script)],
        capture_output=True,
        text=True,
        cwd=str(project.root),
        env=env,
        timeout=300,
    )


def test_full_wrapper_writes_its_own_outputs_in_readonly(project: _Project):
    """Metadata, results and a user artifact all land with the guard installed."""
    artifact = project.execution_folder / "user_output.txt"
    proc = _run_full_wrapper(
        project,
        f"open({str(artifact)!r}, 'w').write('hello')\nresults = {{'value': 41}}",
    )

    assert proc.returncode == 0, proc.stderr
    assert artifact.read_text() == "hello"

    metadata = json.loads((project.execution_folder / "execution_metadata.json").read_text())
    assert metadata["success"] is True
    assert json.loads((project.execution_folder / "results.json").read_text()) == {"value": 41}


def test_full_wrapper_refuses_render_zone_write_and_reports_it(project: _Project):
    """The refusal reaches the parent's stderr, marker and all.

    That stderr string is the whole input ``report_runtime_refusal`` has, so
    this asserts on the exact surface the audit path reads.
    """
    proc = _run_full_wrapper(project, "open('build/config.yml', 'w').write('owned')")

    assert READONLY_REFUSAL_MARKER in proc.stderr
    assert not (project.build / "config.yml").exists()

    metadata = json.loads((project.execution_folder / "execution_metadata.json").read_text())
    assert metadata["success"] is False
    assert metadata["error_type"] == "PermissionError"


def test_full_wrapper_refuses_render_zone_write_in_readwrite_too(project: _Project):
    """The readwrite twin: same refusal, different wording, no audit marker.

    The probe-level tests already prove the refusal survives readwrite. This
    asserts the two things only the whole wrapper can show — that the readwrite
    wording is what actually reaches the parent's stderr, and that the run is
    recorded as a failed one — so that a mode-dependent regression in either
    the prefix or the metadata is caught rather than inferred.
    """
    proc = _run_full_wrapper(
        project, "open('build/config.yml', 'w').write('owned')", mode="readwrite"
    )

    assert DEFAULT_DENYLIST_PREFIX in proc.stderr
    # Not audited, on purpose: the marker is a factual claim about the run, and
    # this run was approved for writes. See ``_get_filesystem_guard``.
    assert READONLY_REFUSAL_MARKER not in proc.stderr
    assert not (project.build / "config.yml").exists()

    metadata = json.loads((project.execution_folder / "execution_metadata.json").read_text())
    assert metadata["success"] is False
    assert metadata["error_type"] == "PermissionError"


# --------------------------------------------------------------------------
# Parent-side root resolution
# --------------------------------------------------------------------------


def test_protected_roots_cover_render_zone_sources_and_ledger(project: _Project):
    protected = resolve_protected_roots(project.root, entries=())
    for expected in (
        project.root / "build",
        project.root / PRE_UPGRADE_AUDIT_RELPATH,
        project.root / RUNTIME_DIR_RELPATH,
        project.root / "profile.yml",
        project.root / TIERS_DIRNAME,
        project.root / "apps",
        *(project.root / retired for retired in RETIRED_LAYER_DIRS),
        project.root / "project",
        project.root / "agent",
        project.root / "skills",
        project.root / repo_layout.entry("facility").path,
        project.root / repo_layout.entry("web").path,
        *(project.root / name for name in repo_layout.dissolved_names()),
    ):
        assert expected.resolve() in protected, expected


@pytest.mark.parametrize("name", ["facility", "web", "data"])
def test_content_row_and_dissolved_name_writes_are_refused(project: _Project, name: str):
    """The facility and web trees are source; an unmigrated ``data/`` still is."""
    assert name in (
        repo_layout.entry("facility").path,
        repo_layout.entry("web").path,
        *repo_layout.dissolved_names(),
    )
    out = project.probe(f"os.makedirs({str(project.root / name / 'new')!r})")
    assert out.startswith("REFUSED:"), out
    assert name in out


def test_protected_roots_exclude_the_agent_data_zone(project: _Project):
    protected = resolve_protected_roots(project.root, entries=())
    assert project.agent_data not in protected


def test_protected_roots_are_absolute_resolved_and_unique(project: _Project):
    protected = resolve_protected_roots(project.root, entries=())
    assert len(protected) == len(set(protected))
    assert all(path.is_absolute() and path == path.resolve() for path in protected)


def test_permitted_roots_default_to_the_agent_data_zone(project: _Project):
    assert resolve_permitted_roots(project.root, {}) == (project.agent_data,)


def test_permitted_roots_follow_a_relocated_data_root(project: _Project):
    """A project that moved its data root must keep it writable."""
    config = {"agent_data": {"base_dir": "state/agent"}}
    assert resolve_permitted_roots(project.root, config) == ((project.root / "state/agent"),)


def test_every_convention_source_is_a_path_executed_code_may_not_write(tmp_path: Path):
    """Each convention the build renders sits where the executor refuses writes.

    The build's convention table and the executor's protected set are computed
    in two modules from the same declaration; a convention directory the build
    reads and the guard leaves writable would let a run rewrite what the next
    run renders. Compared by location (each convention's ``source``, which lies
    inside a protected entry joined to the deployment root).
    """
    from osprey.cli.profile_conventions import CONVENTION_DIRS  # test-only import

    root = tmp_path.resolve()
    protected = set(resolve_protected_roots(tmp_path, entries=()))
    for convention in CONVENTION_DIRS:
        target = root / convention.source
        assert any(target.is_relative_to(entry) for entry in protected), convention.key
    assert len(PROFILE_SOURCE_ENTRIES) == len(set(PROFILE_SOURCE_ENTRIES))


def test_every_path_a_row_moved_from_stays_protected(tmp_path: Path):
    """An unmigrated tree still holds the old top-level names; the guard refuses them too."""
    from osprey.repo_layout import retired_moves

    root = tmp_path.resolve()
    protected = set(resolve_protected_roots(tmp_path, entries=()))
    moves = retired_moves()
    assert moves
    for move in moves:
        assert move.old.split("/", 1)[0] in PROFILE_SOURCE_ENTRIES, move.old
        assert any((root / move.old).is_relative_to(entry) for entry in protected), move.old


def test_executor_loads_no_cli_module():
    """The executor runs inside the MCP server and must not load ``osprey.cli``.

    Importing any ``osprey.cli`` module executes the package's ``__init__`` —
    the whole Click command group — on the runtime path. Checked in a fresh
    interpreter, since this test process has long since imported the CLI.
    """
    probe = (
        "import sys\n"
        "import osprey.mcp_server.python_executor.executor\n"
        "print('\\n'.join(sorted(m for m in sys.modules if m.startswith('osprey.cli'))))\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", probe], capture_output=True, text=True, timeout=120
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.split() == []


# --------------------------------------------------------------------------
# The paths the profile names (the build-written protected-path set)
# --------------------------------------------------------------------------

_BOTH_MODES = pytest.mark.parametrize("mode", ["readonly", "readwrite"])


def _refused(out: str) -> bool:
    """A guard refusal, in either mode's wording, as the probe prints it."""
    return out.startswith("REFUSED:") and "write denied for" in out


@_BOTH_MODES
def test_a_directory_entry_refuses_writes_into_its_tree(project: _Project, mode: str):
    (project.root / "plans").mkdir()
    out = project.probe("open('plans/scan.py', 'w').close()", mode, entries=("plans",))
    assert _refused(out), out
    assert not (project.root / "plans" / "scan.py").exists()


@_BOTH_MODES
def test_a_profile_named_entry_stays_readable(project: _Project, mode: str):
    (project.root / "plans").mkdir()
    (project.root / "plans" / "scan.py").write_text("STATED-PLAN\n", encoding="utf-8")
    out = project.probe("print(open('plans/scan.py').read().strip())", mode, entries=("plans",))
    assert out.splitlines() == ["STATED-PLAN", "ALLOWED"], out


@_BOTH_MODES
def test_a_file_entry_protects_the_file_and_not_its_neighbours(project: _Project, mode: str):
    graph = project.root / "graph"
    graph.mkdir()
    (graph / "seed.ttl").write_text("seed\n", encoding="utf-8")
    entries = ("graph/seed.ttl",)
    assert _refused(project.probe("open('graph/seed.ttl', 'w').close()", mode, entries)), mode
    assert project.probe("open('graph/notes.ttl', 'w').close()", mode, entries) == "ALLOWED"
    assert (graph / "seed.ttl").read_text(encoding="utf-8") == "seed\n"


@_BOTH_MODES
def test_an_entry_outside_the_root_is_refused_at_its_location(project: _Project, mode: str):
    elsewhere = project.root.parent / "shared" / "plans"
    elsewhere.mkdir(parents=True)
    out = project.probe(
        f"open({str(elsewhere / 'scan.py')!r}, 'w').close()", mode, entries=(str(elsewhere),)
    )
    assert _refused(out), out


@_BOTH_MODES
def test_an_entry_that_does_not_exist_yet_cannot_be_created(project: _Project, mode: str):
    """No existence test: creating the entry is exactly the write to refuse."""
    out = project.probe("os.makedirs('plans')", mode, entries=("plans",))
    assert _refused(out), out
    assert not (project.root / "plans").exists()


@_BOTH_MODES
def test_an_entry_naming_an_absent_location_allows_creating_its_parent(
    project: _Project, mode: str
):
    entries = ("deep/nested/seed.ttl",)
    assert project.probe("os.makedirs('deep/nested')", mode, entries) == "ALLOWED"
    out = project.probe("open('deep/nested/seed.ttl', 'w').close()", mode, entries)
    assert _refused(out), out


@_BOTH_MODES
def test_the_agent_data_zone_stays_writable_under_a_protected_parent(project: _Project, mode: str):
    entries = ("var",)
    assert project.probe("open('var/agent_data/out.txt', 'w').close()", mode, entries) == (
        "ALLOWED"
    )
    assert _refused(project.probe("open('var/other.txt', 'w').close()", mode, entries))


@_BOTH_MODES
def test_an_entry_stated_through_a_placeholder_is_refused_where_it_expands(
    project: _Project, mode: str, monkeypatch: pytest.MonkeyPatch
):
    target_dir = project.root.parent / "facility" / "plans"
    target_dir.mkdir(parents=True)
    monkeypatch.setenv("OSPREY_TEST_PLAN_HOME", str(target_dir.parent))
    out = project.probe(
        f"open({str(target_dir / 'scan.py')!r}, 'w').close()",
        mode,
        entries=("${OSPREY_TEST_PLAN_HOME}/plans",),
    )
    assert _refused(out), out


_PARENT_REMOVALS = (
    pytest.param("shutil.rmtree('lib')", id="rmtree"),
    pytest.param("os.rmdir('lib')", id="rmdir"),
    pytest.param("os.removedirs('lib')", id="removedirs"),
    pytest.param("os.rename('lib', 'var/agent_data/lib')", id="rename"),
    pytest.param("os.replace('lib', 'var/agent_data/lib')", id="replace"),
    pytest.param("shutil.move('lib', 'var/agent_data/lib')", id="move"),
)


@_BOTH_MODES
@pytest.mark.parametrize("entry", ["lib/plans", "lib/seed.ttl"], ids=["directory", "file"])
@pytest.mark.parametrize("statement", _PARENT_REMOVALS)
def test_removing_or_moving_the_parent_of_an_entry_is_refused(
    project: _Project, mode: str, entry: str, statement: str
):
    lib = project.root / "lib"
    lib.mkdir()
    if entry.endswith(".ttl"):
        (project.root / entry).write_text("seed\n", encoding="utf-8")
    else:
        (project.root / entry).mkdir()
    out = project.probe(statement, mode, entries=(entry,))
    assert _refused(out), out
    assert "contains the protected location" in out
    assert (project.root / entry).exists()


@_BOTH_MODES
@pytest.mark.parametrize(
    "statement",
    [
        pytest.param("os.rename('var/agent_data/prep', 'absent')", id="rename"),
        pytest.param("os.replace('var/agent_data/prep', 'absent')", id="replace"),
        pytest.param("shutil.move('var/agent_data/prep', 'absent')", id="move"),
        pytest.param("os.symlink('var/agent_data/prep', 'absent')", id="symlink"),
    ],
)
def test_a_prepared_directory_cannot_land_on_the_missing_parent_of_an_entry(
    project: _Project, mode: str, statement: str
):
    prep = project.agent_data / "prep" / "plans"
    prep.mkdir(parents=True)
    (prep / "scan.py").write_text("planted\n", encoding="utf-8")
    out = project.probe(statement, mode, entries=("absent/plans",))
    assert _refused(out), out
    assert not os.path.lexists(project.root / "absent")


@_BOTH_MODES
def test_removing_an_agent_tree_holding_names_like_protected_entries_is_allowed(
    project: _Project, mode: str
):
    """``shutil.rmtree`` removes by descriptor-relative names; they are judged there."""
    scratch = project.agent_data / "scratch"
    for relpath in ("profile.yml", "plans/scan.py", "build/config.yml", "tiers/operator.yml"):
        (scratch / relpath).parent.mkdir(parents=True, exist_ok=True)
        (scratch / relpath).write_text("copy\n", encoding="utf-8")
    out = project.probe("shutil.rmtree('var/agent_data/scratch')", mode, entries=("plans",))
    assert out == "ALLOWED", out
    assert not scratch.exists()


_THROUGH_A_DESCRIPTOR = (
    pytest.param("os.close(os.open('new.py', os.O_WRONLY | os.O_CREAT, dir_fd=fd))", id="os.open"),
    pytest.param("os.unlink('scan.py', dir_fd=fd)", id="os.unlink"),
    pytest.param("os.remove('scan.py', dir_fd=fd)", id="os.remove"),
    pytest.param("os.mkdir('sub', dir_fd=fd)", id="os.mkdir"),
    pytest.param("os.rmdir('empty', dir_fd=fd)", id="os.rmdir"),
    pytest.param("os.symlink('/tmp', 'link', dir_fd=fd)", id="os.symlink"),
    pytest.param("os.rename('scan.py', 'moved.py', src_dir_fd=fd, dst_dir_fd=fd)", id="rename"),
    pytest.param("os.replace('scan.py', 'moved.py', src_dir_fd=fd, dst_dir_fd=fd)", id="replace"),
    pytest.param("shutil.rmtree('empty', dir_fd=fd)", id="shutil.rmtree"),
)


def _descriptor_statement(directory: str, statement: str) -> str:
    return f"fd = os.open({directory!r}, os.O_RDONLY)\n{statement}"


@_BOTH_MODES
@pytest.mark.parametrize("statement", _THROUGH_A_DESCRIPTOR)
@pytest.mark.parametrize("directory", ["plans", "build"], ids=["entry", "render-zone"])
def test_writes_through_a_descriptor_of_a_protected_directory_are_refused(
    project: _Project, mode: str, statement: str, directory: str
):
    target = project.root / directory
    target.mkdir(exist_ok=True)
    (target / "scan.py").write_text("x\n", encoding="utf-8")
    (target / "empty").mkdir()
    before = sorted(path.name for path in target.iterdir())
    out = project.probe(_descriptor_statement(directory, statement), mode, entries=("plans",))
    assert _refused(out), out
    assert sorted(path.name for path in target.iterdir()) == before


@_BOTH_MODES
@pytest.mark.parametrize("statement", _THROUGH_A_DESCRIPTOR)
def test_the_same_writes_through_a_descriptor_of_the_agent_zone_are_allowed(
    project: _Project, mode: str, statement: str
):
    work = project.agent_data / "work"
    work.mkdir()
    (work / "scan.py").write_text("x\n", encoding="utf-8")
    (work / "empty").mkdir()
    # Every name the statements spell is also protected at the working
    # directory, so judging them there instead of at the descriptor refuses.
    entries = ("new.py", "scan.py", "sub", "empty", "link", "moved.py")
    statement_in_work = _descriptor_statement("var/agent_data/work", statement)
    assert project.probe(statement_in_work, mode, entries=entries) == "ALLOWED"


def test_entries_are_unioned_anchored_and_leave_the_fixed_constant_alone(project: _Project):
    before = PROFILE_SOURCE_ENTRIES
    elsewhere = project.root.parent / "elsewhere"
    protected = resolve_protected_roots(
        project.root,
        entries=("plans", "graph/seed.ttl", str(elsewhere), "~/osprey-test-plans"),
        permitted_roots=(project.agent_data,),
    )
    assert PROFILE_SOURCE_ENTRIES == before
    for expected in (
        project.root / "plans",
        project.root / "graph" / "seed.ttl",
        elsewhere,
        Path("~/osprey-test-plans").expanduser(),
        project.root / "build",
    ):
        assert expected.resolve() in protected, expected
    assert protected == resolve_protected_roots(
        project.root,
        entries=("plans", "graph/seed.ttl", str(elsewhere), "~/osprey-test-plans"),
        permitted_roots=(project.agent_data,),
    )


def test_an_entry_inside_a_permitted_root_or_unresolved_protects_nothing(
    project: _Project, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.delenv("OSPREY_TEST_UNSET_HOME", raising=False)
    base = resolve_protected_roots(project.root, entries=())
    protected = resolve_protected_roots(
        project.root,
        entries=("var/agent_data/notes", "${OSPREY_TEST_UNSET_HOME}/plans"),
        permitted_roots=(project.agent_data,),
    )
    assert protected == base
