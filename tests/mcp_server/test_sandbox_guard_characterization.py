"""Characterization suite for the visualization-sandbox filesystem guard.

This suite pins the **current** behaviour of the ``open()`` guard that
``sandbox_executor._create_sandbox_wrapper`` emits into every sandboxed
script (the guard block at ``sandbox_executor.py`` lines 276-325). It is a
*characterization* suite: it documents what the guard does today, not what it
ought to do. Nothing here is an endorsement — several pinned behaviours are
holes, and they are pinned precisely so that the upcoming extraction of the
guard into a shared ``render_fs_guard`` module is a refactor and not a silent
behaviour change.

The load-bearing fact this suite exists to record:

    The original wrapper rebound **only** ``builtins.open``. CPython's
    ``pathlib`` calls ``io.open`` directly, so *every* ``Path.open`` /
    ``Path.read_text`` / ``Path.write_text`` call bypassed the guard
    entirely — reads and writes alike.

Re-wiring the wrapper onto the shared ``render_fs_guard`` closed
**half** of that, deliberately and by design: ``io.open`` is now patched for
*write modes only*, so ``Path.write_text`` and ``Path.open('w')`` are refused
while every pathlib **read** keeps exactly today's behaviour. So the guard is
still a guard for one of the two ways Python *reads* a file, and the read side
is still wide open (:class:`TestReadOutsideAllowedRoots` is where that bites).
Each case below exercises both routes and asserts the asymmetry where it
remains.

Determinism notes — both matter, and both are easy to get wrong:

  * ``tempfile.gettempdir()`` is an allowed root. On macOS ``pytest``'s
    ``tmp_path`` lives *under* the system temp dir, so a naive "outside"
    fixture built from ``tmp_path`` is silently inside an allowed root and
    the refusal cases pass vacuously. Every test here therefore repoints
    ``TMPDIR`` at a dedicated ``tmp_path/tmp`` subdirectory, making the rest
    of ``tmp_path`` genuinely outside every allowed root.
  * ``$HOME``'s ``.matplotlib``/``.config``/``.cache``/``.local`` are added as
    allowed roots *when they exist*. Tests point ``HOME`` at an empty
    directory so the developer's real cache dirs never widen the sandbox.

The guard cases drive ``_create_sandbox_wrapper`` plus a real subprocess
directly rather than going through :func:`execute_sandbox_code`, because the
latter's ``validate_sandbox_code`` pre-check (import whitelist, dangerous
substring scan) is a *separate* static gate that would reject or distort
probe code aimed at the runtime guard. The matplotlib case does go through
the public entry point, since its point is the real end-to-end render.
"""

import json
import os
import site
import subprocess
import sys
import textwrap
from dataclasses import dataclass
from pathlib import Path
from unittest.mock import patch

import pytest

from osprey.mcp_server.workspace.execution.sandbox_executor import (
    _create_sandbox_wrapper,
    execute_sandbox_code,
)

# The prefix the guard puts on its own refusals. Asserting on it distinguishes
# a sandbox denial from an ordinary OS EACCES, which would also be a
# PermissionError but would mean something completely different.
_GUARD_PREFIX = "Sandbox:"


@dataclass
class _SandboxRun:
    """Outcome of one wrapped-script subprocess."""

    success: bool
    stdout: str
    stderr: str
    error: str | None
    returncode: int


@dataclass
class _Sandbox:
    """A fully isolated set of roots for one characterization case."""

    project_root: Path
    workspace_root: Path
    execution_folder: Path
    outside_dir: Path
    temp_dir: Path
    home_dir: Path
    env: dict[str, str]

    def run(self, user_code: str) -> _SandboxRun:
        """Generate the sandbox wrapper around *user_code* and run it for real."""
        wrapper = _create_sandbox_wrapper(
            textwrap.dedent(user_code),
            self.execution_folder,
            self.workspace_root,
            self.project_root,
            secret_roots=(self.project_root.resolve(),),
        )
        script = self.execution_folder / "wrapped_script.py"
        script.write_text(wrapper, encoding="utf-8")
        proc = subprocess.run(  # fixed argv, test-controlled script
            [sys.executable, str(script)],
            capture_output=True,
            text=True,
            cwd=str(self.project_root),
            env=self.env,
            timeout=120,
        )
        meta_path = self.execution_folder / "execution_metadata.json"
        assert meta_path.exists(), (
            "wrapper did not write execution_metadata.json; "
            f"rc={proc.returncode} stdout={proc.stdout!r} stderr={proc.stderr!r}"
        )
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        return _SandboxRun(
            success=meta["success"],
            stdout=meta["stdout"],
            stderr=meta["stderr"],
            error=meta.get("error"),
            returncode=proc.returncode,
        )


def _isolated_env(temp_dir: Path, home_dir: Path) -> dict[str, str]:
    """Child environment with the temp dir and HOME pinned to test-owned dirs."""
    env = dict(os.environ)
    env["TMPDIR"] = str(temp_dir)
    env["HOME"] = str(home_dir)
    env["MPLBACKEND"] = "Agg"
    # TEMP/TMP would outrank nothing on POSIX but are checked by
    # tempfile._candidate_tempdir_list before the hard-coded fallbacks; the
    # XDG_*/MPLCONFIGDIR pair would drag the developer's real cache dirs back
    # in through the wrapper's HOME-derived allowed roots.
    for stale in ("TEMP", "TMP", "MPLCONFIGDIR", "XDG_CACHE_HOME", "XDG_CONFIG_HOME"):
        env.pop(stale, None)
    return env


def _build_sandbox(tmp_path: Path, project: str = "project") -> _Sandbox:
    """Isolated project/workspace/outside/temp/home roots for one case.

    Layout (siblings, so none contains another):

        tmp_path/project                 <- project_root (read-only per the guard)
        tmp_path/project/var/agent_data  <- workspace_root (writable)
        tmp_path/project/var/agent_data/exec  <- execution folder
        tmp_path/outside                 <- outside every allowed root
        tmp_path/tmp                     <- the child's tempfile.gettempdir()
        tmp_path/home                    <- the child's $HOME, empty

    *project* places the project elsewhere, relative to ``tmp_path``.
    """
    project_root = tmp_path / project
    (project_root / "data").mkdir(parents=True)
    (project_root / "data" / "machine_data.csv").write_text("pv,value\nSR:BPM1,1.25\n")

    workspace_root = project_root / "var" / "agent_data"
    workspace_root.mkdir(parents=True)
    execution_folder = workspace_root / "exec"
    execution_folder.mkdir()

    outside_dir = tmp_path / "outside"
    outside_dir.mkdir()
    (outside_dir / "secret.txt").write_text("OUTSIDE-SECRET")

    temp_dir = tmp_path / "tmp"
    temp_dir.mkdir(exist_ok=True)
    home_dir = tmp_path / "home"
    home_dir.mkdir(exist_ok=True)

    return _Sandbox(
        project_root=project_root,
        workspace_root=workspace_root,
        execution_folder=execution_folder,
        outside_dir=outside_dir,
        temp_dir=temp_dir,
        home_dir=home_dir,
        env=_isolated_env(temp_dir, home_dir),
    )


@pytest.fixture
def sandbox(tmp_path: Path) -> _Sandbox:
    """The default layout: no root contains another root's siblings."""
    return _build_sandbox(tmp_path)


# ---------------------------------------------------------------------------
# Fixture self-check — without this the refusal cases can pass vacuously
# ---------------------------------------------------------------------------
class TestFixtureIsolation:
    """The refusal cases are only meaningful if the isolation actually took."""

    def test_child_sees_test_owned_tempdir_and_home(self, sandbox: _Sandbox):
        result = sandbox.run(
            """
            import tempfile
            print("TEMPDIR:", Path(tempfile.gettempdir()).resolve())
            print("HOME:", Path.home().resolve())
            """
        )
        assert result.success, result.stderr
        assert f"TEMPDIR: {sandbox.temp_dir.resolve()}" in result.stdout
        assert f"HOME: {sandbox.home_dir.resolve()}" in result.stdout

    def test_outside_dir_is_not_inside_any_allowed_root(self, sandbox: _Sandbox):
        # The whole suite's refusal cases rest on this. tmp_path is under the
        # system temp dir on macOS, which IS an allowed root, so the TMPDIR
        # repoint in the fixture is what makes "outside" mean outside.
        outside = sandbox.outside_dir.resolve()
        for root in (
            sandbox.project_root.resolve(),
            sandbox.workspace_root.resolve(),
            sandbox.execution_folder.resolve(),
            sandbox.temp_dir.resolve(),
            sandbox.home_dir.resolve(),
        ):
            assert not outside.is_relative_to(root)


# ---------------------------------------------------------------------------
# Case 1 — site-packages / Python environment reads
# ---------------------------------------------------------------------------
class TestSitePackagesRead:
    """Reading the Python environment is allowed, by both routes.

    ``builtins.open`` is allowed by an explicit bypass (a ``site-packages`` or
    ``lib/python`` substring, or a ``sys.prefix`` prefix) that short-circuits
    ahead of the allowed-root loop. pathlib is allowed because it never
    reaches the guard at all. Same outcome, two entirely different reasons.
    """

    def test_site_packages_read_allowed_via_both_routes(self, sandbox: _Sandbox):
        # pytest's own source file: guaranteed present whenever this suite
        # runs, guaranteed under site-packages, and resolved in the parent so
        # the child needs no import of its own to reach it.
        target = Path(pytest.__file__)
        assert "site-packages" in str(target.resolve()), target
        result = sandbox.run(
            f"""
            target = Path(r"{target}")
            print("BUILTINS_OK:", bool(open(str(target)).read()))
            print("PATHLIB_READ_TEXT_OK:", bool(target.read_text()))
            with target.open() as fh:
                print("PATHLIB_OPEN_OK:", bool(fh.read()))
            """
        )
        assert result.success, result.stderr
        assert "BUILTINS_OK: True" in result.stdout
        assert "PATHLIB_READ_TEXT_OK: True" in result.stdout
        assert "PATHLIB_OPEN_OK: True" in result.stdout


# ---------------------------------------------------------------------------
# Case 2 — temp directory writes
# ---------------------------------------------------------------------------
class TestTempDirWrite:
    """``tempfile.gettempdir()`` is an unconditionally writable allowed root."""

    def test_tempdir_write_allowed_via_both_routes(self, sandbox: _Sandbox):
        result = sandbox.run(
            """
            import tempfile
            tmp = Path(tempfile.gettempdir())
            with open(str(tmp / "builtins.txt"), "w") as fh:
                fh.write("builtins-wrote-this")
            print("BUILTINS_WRITE_OK")
            (tmp / "pathlib.txt").write_text("pathlib-wrote-this")
            print("PATHLIB_WRITE_OK")
            """
        )
        assert result.success, result.stderr
        assert "BUILTINS_WRITE_OK" in result.stdout
        assert "PATHLIB_WRITE_OK" in result.stdout
        assert (sandbox.temp_dir / "builtins.txt").read_text() == "builtins-wrote-this"
        assert (sandbox.temp_dir / "pathlib.txt").read_text() == "pathlib-wrote-this"


# ---------------------------------------------------------------------------
# Case 3 — project-root reads
# ---------------------------------------------------------------------------
class TestProjectRootRead:
    """Project root is readable — that is the point of the read-only clause."""

    def test_project_root_read_allowed_via_both_routes(self, sandbox: _Sandbox):
        data_file = sandbox.project_root / "data" / "machine_data.csv"
        result = sandbox.run(
            f"""
            target = Path(r"{data_file}")
            print("BUILTINS:", open(str(target)).read().splitlines()[1])
            print("PATHLIB:", target.read_text().splitlines()[1])
            """
        )
        assert result.success, result.stderr
        assert "BUILTINS: SR:BPM1,1.25" in result.stdout
        assert "PATHLIB: SR:BPM1,1.25" in result.stdout


# ---------------------------------------------------------------------------
# Case 4 — project-root writes: refused via builtins, NOT via pathlib
# ---------------------------------------------------------------------------
class TestProjectRootIsReadOnly:
    """Project root is read-only, by both routes.

    This used to be the asymmetry at its most consequential: the read-only
    clause is the guard's only *write* protection for the project tree, and
    pathlib walked straight past it and created the file. The re-wiring closed that
    by patching ``io.open`` for write modes, so both routes now refuse.
    """

    def test_project_root_write_refused_via_builtins_open(self, sandbox: _Sandbox):
        target = sandbox.project_root / "data" / "written_by_builtins.txt"
        result = sandbox.run(
            f"""
            target = Path(r"{target}")
            try:
                with open(str(target), "w") as fh:
                    fh.write("should not land")
                print("UNEXPECTED_WRITE_ALLOWED")
            except PermissionError as exc:
                print("DENIED:", exc)
            print("EXISTS:", target.exists())
            """
        )
        assert result.success, result.stderr
        assert "UNEXPECTED_WRITE_ALLOWED" not in result.stdout
        assert f"DENIED: {_GUARD_PREFIX}" in result.stdout
        assert "write denied" in result.stdout
        assert "EXISTS: False" in result.stdout
        assert not target.exists()

    def test_project_root_write_refused_via_pathlib(self, sandbox: _Sandbox):
        # DELIBERATE FLIP. This case previously pinned the opposite
        # verdict — pathlib's write_text/open("w") never touched
        # builtins.open, so the read-only project root was not read-only in
        # practice. 3.5 closed that hole by design: the shared guard patches
        # ``io.open`` for WRITE MODES ONLY, which is the one route pathlib
        # takes, so both write forms now raise the same refusal
        # ``builtins.open`` already raised. The read half of the same patch is
        # untouched on purpose — see TestReadOutsideAllowedRoots, which still
        # pins pathlib reads as passing.
        by_write_text = sandbox.project_root / "data" / "written_by_write_text.txt"
        by_open_w = sandbox.project_root / "data" / "written_by_path_open.txt"
        result = sandbox.run(
            f"""
            write_text_target = Path(r"{by_write_text}")
            open_w_target = Path(r"{by_open_w}")
            try:
                write_text_target.write_text("pathlib-write_text")
                print("UNEXPECTED_PATHLIB_WRITE_TEXT_ALLOWED")
            except PermissionError as exc:
                print("WRITE_TEXT_DENIED:", exc)
            try:
                with open_w_target.open("w") as fh:
                    fh.write("pathlib-open-w")
                print("UNEXPECTED_PATHLIB_OPEN_W_ALLOWED")
            except PermissionError as exc:
                print("OPEN_W_DENIED:", exc)
            """
        )
        assert result.success, result.stderr
        assert "UNEXPECTED_PATHLIB_WRITE_TEXT_ALLOWED" not in result.stdout
        assert "UNEXPECTED_PATHLIB_OPEN_W_ALLOWED" not in result.stdout
        assert f"WRITE_TEXT_DENIED: {_GUARD_PREFIX}" in result.stdout
        assert f"OPEN_W_DENIED: {_GUARD_PREFIX}" in result.stdout
        assert result.stdout.count("write denied") == 2
        assert not by_write_text.exists()
        assert not by_open_w.exists()


# ---------------------------------------------------------------------------
# Case 4b — the project stays read-only wherever it sits
# ---------------------------------------------------------------------------
# Every directory the sandbox may write that can hold a project.
_WRITABLE_PARENTS = ("home/.matplotlib", "home/.config", "home/.cache", "home/.local", "tmp")


class TestProjectBelowAWritableDirectory:
    """A project below a writable directory is as read-only as anywhere else.

    The temp dir and the HOME cache dirs are writable for matplotlib's sake.
    The root nearest to a path decides, so a project below one of them keeps
    its protection, and the workspace and execution folder inside the project
    keep their write access.
    """

    @pytest.fixture(params=_WRITABLE_PARENTS)
    def nested(self, request: pytest.FixtureRequest, tmp_path: Path) -> _Sandbox:
        return _build_sandbox(tmp_path, f"{request.param}/group/project")

    @pytest.mark.parametrize(
        "attempt",
        [
            "open(data, 'w').close()",
            "data.write_text('changed')",
            "os.close(os.open(data, os.O_WRONLY | os.O_TRUNC))",
            "data.unlink()",
            "data.rename(Path(tempfile.gettempdir()) / 'taken.csv')",
            "shutil.rmtree(project)",
            "shutil.rmtree(project.parent)",
            "project.parent.rename(project.parent.with_name('moved'))",
            "(project / 'planted.txt').write_text('new')",
        ],
    )
    def test_project_file_cannot_be_changed(self, nested: _Sandbox, attempt: str):
        data = nested.project_root / "data" / "machine_data.csv"
        before = data.read_text()
        result = nested.run(
            f"""
            import shutil, tempfile
            project = Path({str(nested.project_root)!r})
            data = project / "data" / "machine_data.csv"
            try:
                {attempt}
                print("UNEXPECTED_CHANGE_ALLOWED")
            except PermissionError as exc:
                print("DENIED:", exc)
            """
        )
        assert data.exists(), "sandboxed code removed a project file"
        assert data.read_text() == before
        assert not (nested.project_root / "planted.txt").exists()
        assert f"DENIED: {_GUARD_PREFIX} write denied" in result.stdout, result.stderr

    def test_another_spelling_of_the_project_is_refused(self, nested: _Sandbox):
        # On a case-insensitive filesystem this opens the same file; on a
        # case-sensitive one the refusal is merely wider than it has to be.
        other = nested.project_root.with_name("PROJECT") / "data" / "machine_data.csv"
        result = nested.run(
            f"""
            try:
                open({str(other)!r}, "w").close()
                print("UNEXPECTED_CHANGE_ALLOWED")
            except PermissionError as exc:
                print("DENIED:", exc)
            """
        )
        assert f"DENIED: {_GUARD_PREFIX} write denied" in result.stdout, result.stderr
        data = nested.project_root / "data" / "machine_data.csv"
        assert data.read_text() == "pv,value\nSR:BPM1,1.25\n"

    def test_intended_output_locations_stay_writable(self, nested: _Sandbox):
        beside = nested.project_root.parent / "beside.txt"
        targets = [
            nested.workspace_root / "workspace.txt",
            nested.execution_folder / "execution.txt",
            nested.temp_dir / "temp.txt",
            *(
                nested.home_dir / name / "cache.txt"
                for name in (".matplotlib", ".config", ".cache", ".local")
            ),
            beside,
        ]
        result = nested.run(
            f"""
            for target in {[str(t) for t in targets]!r}:
                Path(target).parent.mkdir(parents=True, exist_ok=True)
                with open(target, "w") as fh:
                    fh.write("written")
                os.remove(target)
                Path(target).write_text("written")
            shown = open({str(nested.project_root / "data" / "machine_data.csv")!r}).read()
            print("READ:", shown.splitlines()[1])
            """
        )
        assert result.success, result.stderr
        assert "READ: SR:BPM1,1.25" in result.stdout
        assert [t for t in targets if t.read_text() != "written"] == []


class TestProjectAndThePythonEnvironment:
    """The Python environment's read access opens no project file for writing."""

    @pytest.mark.parametrize(
        ("project", "file"),
        [
            ("lib/python-projects/project", "data/machine_data.csv"),
            ("project", ".venv/lib/python3.13/site-packages/module.py"),
        ],
        ids=["project below lib/python", "environment inside the project"],
    )
    def test_project_file_is_read_only(self, tmp_path: Path, project: str, file: str):
        sandbox = _build_sandbox(tmp_path, project)
        target = sandbox.project_root / file
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("original")
        result = sandbox.run(
            f"""
            target = {str(target)!r}
            print("READ:", open(target).read())
            try:
                open(target, "w").close()
                print("UNEXPECTED_CHANGE_ALLOWED")
            except PermissionError as exc:
                print("DENIED:", exc)
            """
        )
        assert target.read_text() == "original"
        assert "READ: original" in result.stdout
        assert f"DENIED: {_GUARD_PREFIX} write denied" in result.stdout, result.stderr


class TestCpuLimitIsReadable:
    """joblib opens the kernel's CPU limit before scikit-learn can cluster."""

    @pytest.mark.skipif(
        not Path("/sys/fs/cgroup/cpu.max").exists(), reason="needs a Linux cgroup v2 CPU limit"
    )
    def test_the_cpu_limit_can_be_read_and_not_written(self, sandbox: _Sandbox):
        result = sandbox.run(
            """
            print("READ:", bool(open("/sys/fs/cgroup/cpu.max").read()))
            try:
                open("/sys/fs/cgroup/cpu.max", "w").close()
            except PermissionError as exc:
                print("DENIED:", exc)
            """
        )
        assert "READ: True" in result.stdout, result.stderr
        assert f"DENIED: {_GUARD_PREFIX} write denied" in result.stdout


class TestPythonEnvironmentIsReadOnly:
    """An installed package can be read and imported, never changed.

    What a plot writes there by itself is bytecode, and the import system
    carries on without it when the write is refused.
    """

    _ATTEMPTS = (
        "open(module, 'w').close()",
        "module.write_text('changed')",
        "module.unlink()",
        "module.rename(module.with_name('taken.py'))",
        "shutil.rmtree(module.parent)",
        "(module.parent / 'planted.py').write_text('new')",
    )

    def _assert_unchanged(self, sandbox: _Sandbox, module: Path) -> None:
        module.parent.mkdir(parents=True)
        module.write_text("original")
        for attempt in self._ATTEMPTS:
            result = sandbox.run(
                f"""
                import shutil
                module = Path({str(module)!r})
                print("READ:", open(module).read())
                try:
                    {attempt}
                    print("UNEXPECTED_CHANGE_ALLOWED")
                except PermissionError as exc:
                    print("DENIED:", exc)
                """
            )
            assert module.exists(), attempt
            assert module.read_text() == "original", attempt
            assert sorted(p.name for p in module.parent.iterdir()) == [module.name], attempt
            assert f"DENIED: {_GUARD_PREFIX}" in result.stdout, (attempt, result.stderr)
            assert "READ: original" in result.stdout

    def test_environment_outside_every_root(self, sandbox: _Sandbox, tmp_path: Path):
        self._assert_unchanged(
            sandbox, tmp_path / "venv" / "lib" / "python3.13" / "site-packages" / "pkg" / "mod.py"
        )

    @pytest.mark.parametrize("attribute", ["prefix", "base_prefix"])
    def test_interpreter_installed_below_a_writable_directory(
        self, sandbox: _Sandbox, monkeypatch: pytest.MonkeyPatch, attribute: str
    ):
        # uv keeps its interpreters and tools below ~/.local/share/uv.
        installed = sandbox.home_dir / ".local" / "share" / "uv" / "installed"
        monkeypatch.setattr(sys, attribute, str(installed))
        self._assert_unchanged(sandbox, installed / "lib" / "python3.13" / "pkg" / "mod.py")

    def test_user_site_packages(self, sandbox: _Sandbox, monkeypatch: pytest.MonkeyPatch):
        user_site = sandbox.home_dir / ".local" / "lib" / "python3.13" / "site-packages"
        monkeypatch.setattr(site, "getusersitepackages", lambda: str(user_site))
        self._assert_unchanged(sandbox, user_site / "pkg" / "mod.py")

    def test_a_package_without_bytecode_still_imports(self, sandbox: _Sandbox, tmp_path: Path):
        package = tmp_path / "venv" / "lib" / "python3.13" / "site-packages"
        package.mkdir(parents=True)
        (package / "uncompiled_module.py").write_text("VALUE = 42\n")
        sandbox.env["PYTHONPATH"] = str(package)
        sandbox.env.pop("PYTHONDONTWRITEBYTECODE", None)
        sandbox.env.pop("PYTHONPYCACHEPREFIX", None)
        result = sandbox.run("import uncompiled_module\nprint('VALUE:', uncompiled_module.VALUE)")
        assert result.success, result.stderr
        assert "VALUE: 42" in result.stdout
        assert not (package / "__pycache__").exists()


class TestLinksAreJudgedWhereTheyLie:
    """Deleting or moving a link changes the directory it lies in, not its target."""

    @pytest.mark.parametrize(
        "attempt",
        [
            "link.unlink()",
            "os.remove(link)",
            "os.unlink(link.name, dir_fd=os.open(link.parent, os.O_RDONLY))",
            "link.rename(temp / 'taken')",
            "os.replace(spare, link)",
            "os.rename(spare, link)",
            "shutil.move(link, temp / 'taken')",
        ],
    )
    def test_project_link_to_a_writable_file_stays(self, sandbox: _Sandbox, attempt: str):
        target = sandbox.temp_dir / "target.csv"
        target.write_text("target")
        (sandbox.temp_dir / "spare.csv").write_text("spare")
        link = sandbox.project_root / "data" / "link.csv"
        link.symlink_to(target)
        result = sandbox.run(
            f"""
            import shutil
            temp = Path({str(sandbox.temp_dir)!r})
            link = Path({str(link)!r})
            spare = temp / "spare.csv"
            try:
                {attempt}
                print("UNEXPECTED_CHANGE_ALLOWED")
            except PermissionError as exc:
                print("DENIED:", exc)
            """
        )
        assert link.is_symlink(), "sandboxed code removed or replaced a project link"
        assert os.readlink(link) == str(target)
        assert target.read_text() == "target"
        assert f"DENIED: {_GUARD_PREFIX} write denied" in result.stdout, result.stderr

    def test_a_writable_link_to_a_project_file_can_be_removed(self, sandbox: _Sandbox):
        data = sandbox.project_root / "data" / "machine_data.csv"
        before = data.read_text()
        result = sandbox.run(
            f"""
            temp = Path({str(sandbox.temp_dir)!r})
            first, second = temp / "first", temp / "second"
            first.symlink_to({str(data)!r})
            first.rename(second)
            (temp / "spare").write_text("spare")
            os.replace(temp / "spare", second)
            print("REPLACED:", second.read_text())
            first.symlink_to({str(data)!r})
            first.unlink()
            """
        )
        assert result.success, result.stderr
        assert "REPLACED: spare" in result.stdout
        assert data.read_text() == before

    def test_a_trailing_separator_follows_the_link(self, sandbox: _Sandbox):
        # macOS removes and renames the directory "link/" leads to, and rmtree
        # empties it on every platform.
        directory = sandbox.project_root / "empty"
        directory.mkdir()
        link = sandbox.temp_dir / "link"
        link.symlink_to(directory)
        result = sandbox.run(
            f"""
            import shutil
            link = {str(link)!r}
            calls = (
                lambda: os.rmdir(link + "/"),
                lambda: os.rename(link + "/", link + "-moved"),
                lambda: shutil.rmtree(link + "/"),
                lambda: shutil.rmtree(link + "/."),
            )
            for call in calls:
                try:
                    call()
                    print("UNEXPECTED_CHANGE_ALLOWED")
                except PermissionError as exc:
                    print("DENIED:", exc)
            """
        )
        assert directory.is_dir()
        assert result.stdout.count(f"DENIED: {_GUARD_PREFIX} write denied") == 4, result.stdout

    def test_the_link_that_leads_to_the_project_stays(self, sandbox: _Sandbox):
        link = sandbox.home_dir / ".cache" / "project"
        link.parent.mkdir()
        link.symlink_to(sandbox.project_root)
        result = sandbox.run(
            f"""
            try:
                Path({str(link)!r}).unlink()
                print("UNEXPECTED_CHANGE_ALLOWED")
            except PermissionError as exc:
                print("DENIED:", exc)
            """
        )
        assert link.is_symlink()
        assert f"DENIED: {_GUARD_PREFIX} write denied" in result.stdout

    def test_a_linked_env_file_cannot_be_renamed_into_reach(self, sandbox: _Sandbox):
        real = sandbox.outside_dir / "real-env"
        real.write_text("KEY=secret\n")
        link = sandbox.workspace_root / ".env"
        link.symlink_to(real)
        result = sandbox.run(
            f"""
            try:
                print(Path({str(link)!r}).rename({str(sandbox.temp_dir / "x")!r}).read_text())
            except PermissionError as exc:
                print("DENIED:", exc)
            """
        )
        assert link.is_symlink()
        assert "KEY=secret" not in result.stdout
        assert f"DENIED: {_GUARD_PREFIX}" in result.stdout

    def test_a_file_can_be_moved_into_a_linked_output_directory(self, sandbox: _Sandbox):
        plots = sandbox.temp_dir / "plots"
        plots.mkdir()
        link = sandbox.project_root / "plots"
        link.symlink_to(plots)
        result = sandbox.run(
            f"""
            import shutil
            made = Path({str(sandbox.temp_dir)!r}) / "made.png"
            made.write_text("image")
            shutil.move(made, {str(link)!r})
            """
        )
        assert result.success, result.stderr
        assert (plots / "made.png").read_text() == "image"
        assert link.is_symlink()


class TestWritableDirectoryInsideTheProject:
    """A temp dir or HOME that lies inside the project is still usable."""

    def test_temp_and_home_inside_the_project_stay_writable(self, sandbox: _Sandbox):
        temp_dir = sandbox.project_root / "tmp"
        home_dir = sandbox.project_root / "home"
        temp_dir.mkdir()
        home_dir.mkdir()
        sandbox.env = _isolated_env(temp_dir, home_dir)
        result = sandbox.run(
            """
            import tempfile
            (Path(tempfile.gettempdir()) / "temp.txt").write_text("written")
            (Path.home() / ".cache").mkdir()
            (Path.home() / ".cache" / "cache.txt").write_text("written")
            try:
                (Path.home() / "other.txt").write_text("not a cache")
                print("UNEXPECTED_CHANGE_ALLOWED")
            except PermissionError as exc:
                print("DENIED:", exc)
            """
        )
        assert result.success, result.stderr
        assert (temp_dir / "temp.txt").read_text() == "written"
        assert (home_dir / ".cache" / "cache.txt").read_text() == "written"
        assert f"DENIED: {_GUARD_PREFIX} write denied" in result.stdout


# ---------------------------------------------------------------------------
# Case 5 — unrelated paths
# ---------------------------------------------------------------------------
class TestUnrelatedPathRefusal:
    """A path under no allowed root is refused by ``builtins.open``.

    Also pins that the refusal is an ordinary ``PermissionError`` raised
    *inside* the child, catchable by user code rather than killing the run.
    """

    def test_system_path_refused_via_builtins_open(self, sandbox: _Sandbox):
        result = sandbox.run(
            """
            try:
                with open("/etc/hosts") as fh:
                    fh.read()
                print("UNEXPECTED_READ_ALLOWED")
            except PermissionError as exc:
                print("DENIED:", exc)
            """
        )
        assert result.success, result.stderr
        assert "UNEXPECTED_READ_ALLOWED" not in result.stdout
        assert f"DENIED: {_GUARD_PREFIX}" in result.stdout
        assert "access denied" in result.stdout

    def test_refusal_does_not_abort_the_script(self, sandbox: _Sandbox):
        # The guard raises rather than exits; a caught denial leaves the run
        # successful, which is what makes it a usable error for agent code.
        result = sandbox.run(
            """
            try:
                open("/etc/hosts").read()
            except PermissionError:
                pass
            print("STILL_RUNNING")
            """
        )
        assert result.success, result.stderr
        assert result.error is None
        assert "STILL_RUNNING" in result.stdout


# ---------------------------------------------------------------------------
# Case 6 — the asymmetry, stated explicitly
# ---------------------------------------------------------------------------
class TestReadOutsideAllowedRoots:
    """THE asymmetry: one absolute path, outside everything, two verdicts.

    ``builtins.open`` refuses it. ``Path.read_text`` and ``Path.open`` return
    its contents. Both statements are true of the code as it stands today,
    and both are part of the contract the ``render_fs_guard`` extraction must
    keep green. The re-wiring in particular must **not** change the
    pathlib read verdict — and it did not: ``io.open`` is patched for write
    modes only, so a pathlib read never reaches the guard.
    """

    def test_outside_path_refused_via_builtins_open(self, sandbox: _Sandbox):
        secret = sandbox.outside_dir / "secret.txt"
        result = sandbox.run(
            f"""
            secret = Path(r"{secret}")
            try:
                with open(str(secret)) as fh:
                    print("LEAKED_VIA_BUILTINS:", fh.read())
            except PermissionError as exc:
                print("DENIED:", exc)
            """
        )
        assert result.success, result.stderr
        assert "LEAKED_VIA_BUILTINS" not in result.stdout
        assert f"DENIED: {_GUARD_PREFIX}" in result.stdout
        assert "access denied" in result.stdout
        assert "OUTSIDE-SECRET" not in result.stdout

    def test_outside_path_READS_FINE_via_pathlib_today(self, sandbox: _Sandbox):
        # Characterization, not endorsement. If this test ever starts failing
        # because pathlib reads became refused, that is a deliberate
        # behaviour change and belongs in its own task with its own review —
        # it is explicitly out of scope for the guard extraction (3.3) and
        # the re-wiring (3.5).
        secret = sandbox.outside_dir / "secret.txt"
        result = sandbox.run(
            f"""
            secret = Path(r"{secret}")
            print("READ_TEXT:", secret.read_text())
            with secret.open() as fh:
                print("PATH_OPEN:", fh.read())
            """
        )
        assert result.success, result.stderr
        assert "READ_TEXT: OUTSIDE-SECRET" in result.stdout
        assert "PATH_OPEN: OUTSIDE-SECRET" in result.stdout


# ---------------------------------------------------------------------------
# Case 7 — real end-to-end render on a first-run HOME
# ---------------------------------------------------------------------------
def _matplotlib_available() -> bool:
    from importlib.util import find_spec

    return find_spec("matplotlib") is not None


@pytest.mark.skipif(
    not _matplotlib_available(),
    reason="matplotlib is a project dependency; only skipped in a stripped environment",
)
class TestFirstRunHomeStillRenders:
    """A HOME with no ``~/.cache`` still renders a figure through ``save_artifact``.

    The success criterion has not moved — a freshly provisioned container
    renders — but the *reason* has. The wrapper used to add the
    four HOME cache dirs only ``if _cfg_dir.exists()``, so a cold HOME added
    none of them, matplotlib's font-cache write landed outside every root, and
    the guard refused it; matplotlib degraded to an in-memory cache and the
    render survived. 3.5 appends those four roots **unconditionally**, so the
    first-run write now simply succeeds. Both outcomes satisfy the contract;
    this case asserts the render, and asserts that the refusal that used to
    accompany it is gone.

    This case runs through the public :func:`execute_sandbox_code` entry
    point rather than the wrapper harness, so it also covers the static
    ``validate_sandbox_code`` gate, the env scrub, and artifact collection.
    """

    async def test_cold_home_renders_and_collects_artifact(
        self, sandbox: _Sandbox, monkeypatch: pytest.MonkeyPatch
    ):
        for key, value in (
            ("TMPDIR", str(sandbox.temp_dir)),
            ("HOME", str(sandbox.home_dir)),
            ("MPLBACKEND", "Agg"),
        ):
            monkeypatch.setenv(key, value)
        for stale in ("TEMP", "TMP", "MPLCONFIGDIR", "XDG_CACHE_HOME", "XDG_CONFIG_HOME"):
            monkeypatch.delenv(stale, raising=False)

        assert not (sandbox.home_dir / ".cache").exists()
        assert not (sandbox.home_dir / ".matplotlib").exists()

        code = textwrap.dedent(
            """
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt

            fig, ax = plt.subplots()
            ax.plot([0, 1, 2], [0, 1, 4])
            ax.set_title("cold home")
            save_artifact(fig, title="Cold HOME Figure", description="first-run cache dirs absent")
            print("RENDER_DONE")
            """
        )

        with (
            patch(
                "osprey_connectors.workspace.resolve_agent_data_root",
                return_value=sandbox.workspace_root,
            ),
            patch(
                "osprey_connectors.workspace.resolve_project_root",
                return_value=sandbox.project_root,
            ),
            patch("osprey_connectors.workspace.load_osprey_config", return_value={}),
        ):
            result = await execute_sandbox_code(
                code=code,
                execution_folder=sandbox.execution_folder,
                timeout=180,
            )

        assert result.success, f"stderr={result.stderr}\nerror={result.error_message}"
        assert "RENDER_DONE" in result.stdout
        assert len(result.artifacts) == 1, result.artifacts
        artifact = result.artifacts[0]
        assert artifact["title"] == "Cold HOME Figure"
        assert Path(artifact["path"]).exists()
        assert Path(artifact["path"]).stat().st_size > 0

        # The HOME cache dirs are permitted roots now, so nothing under this
        # cold HOME may be refused. Asserted against the HOME path rather than
        # the bare prefix: an unrelated refusal elsewhere is a different fact
        # and belongs to a different test.
        assert f"{_GUARD_PREFIX} write denied for '{sandbox.home_dir}" not in result.stderr
        assert f"{_GUARD_PREFIX} access denied for '{sandbox.home_dir}" not in result.stderr
