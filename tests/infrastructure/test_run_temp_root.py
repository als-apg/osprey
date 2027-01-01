"""A run of this suite owns its temporary root; nothing else on the host touches it.

``tests/conftest.py``, through the harness's ``_run_temp.py``, gives every run a
fresh ``osprey-tests-*`` directory of its own as pytest's base temporary
directory, outside the shared ``pytest-of-<user>`` that any pytest on the host
numbers and prunes. Two runs
on one temporary root therefore never delete each other's trees, an xdist
run's workers live under their controller's root, and the run removes its root
itself once it passed. A root a red or killed run left behind is removed by a
later run, once nothing in it has changed for ``OSPREY_TEST_ROOT_KEEP_DAYS``.

The proofs run nested pytests of the probe below under the repository's own
conftest. The probe runs only when ``OSPREY_RUN_TEMP_PROBE`` names a directory:
it writes its base temporary directory to ``<dir>/root-<pid>``, then, when
``OSPREY_RUN_TEMP_PROBE_HOLD`` is ``1``, waits for ``<dir>/release``, and when
``OSPREY_RUN_TEMP_PROBE_FAIL`` is ``1``, fails.

Each package's suite carries its own ``_run_temp.py``, since none can import
another's. The rules for removing earlier roots are asked of every one of them.
"""

from __future__ import annotations

import importlib
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

from tests._nested_pytest import STALL_SECONDS, NestedRun, outer_run_free_env, run_nested_pytest

_REPO_ROOT = Path(__file__).resolve().parents[2]

_PROBE_KEY = "OSPREY_RUN_TEMP_PROBE"
_HOLD_KEY = "OSPREY_RUN_TEMP_PROBE_HOLD"
_FAIL_KEY = "OSPREY_RUN_TEMP_PROBE_FAIL"

_PROBE_NODE = f"{Path(__file__).relative_to(_REPO_ROOT)}::test_probe_records_its_temporary_root"

#: How long the outer test waits for a held run to record its root.
_RECORD_WAIT_SECONDS = STALL_SECONDS

_KEEP_DAYS_KEY = "OSPREY_TEST_ROOT_KEEP_DAYS"

#: The packages whose suites carry a ``_run_temp.py`` of their own.
_SUITES = ("connectors", "facility", "panels", "pyorbit", "dt4acc")


def test_probe_records_its_temporary_root(tmp_path_factory: pytest.TempPathFactory) -> None:
    probe = os.environ.get(_PROBE_KEY)
    if not probe:
        pytest.skip(f"runs only inside a nested run that sets {_PROBE_KEY}")
    probe_dir = Path(probe)
    # Written whole, then renamed: the outer test polls for this file, and a plain
    # write_text shows it empty for a moment, which reads back as Path(".").
    pending = probe_dir / f"pending-{os.getpid()}"
    pending.write_text(str(tmp_path_factory.getbasetemp()))
    os.replace(pending, probe_dir / f"root-{os.getpid()}")
    if os.environ.get(_HOLD_KEY) == "1":
        deadline = time.monotonic() + STALL_SECONDS
        while not (probe_dir / "release").exists():
            assert time.monotonic() < deadline, "the holding run was never released"
            time.sleep(0.1)
    fails_on_purpose = os.environ.get(_FAIL_KEY) == "1"
    assert not fails_on_purpose, "the probe fails on purpose"


def _run_probe(
    probe_dir: Path,
    *,
    temproot: Path,
    extra_env: dict[str, str] | None = None,
    extra_args: tuple[str, ...] = (),
    stall_seconds: float = STALL_SECONDS,
) -> NestedRun:
    probe_dir.mkdir(parents=True, exist_ok=True)
    env = outer_run_free_env(also_drop=(_PROBE_KEY, _KEEP_DAYS_KEY))
    env[_PROBE_KEY] = str(probe_dir)
    env.update(extra_env or {})
    return run_nested_pytest(
        [
            sys.executable,
            "-m",
            "pytest",
            "-p",
            "no:cacheprovider",
            "-q",
            "--color=no",
            *extra_args,
            _PROBE_NODE,
        ],
        cwd=_REPO_ROOT,
        env=env,
        stall_seconds=stall_seconds,
        temproot=temproot,
    )


def _recorded_roots(probe_dir: Path) -> list[Path]:
    return [Path(p.read_text()) for p in sorted(probe_dir.glob("root-*"))]


def _output(result: NestedRun) -> str:
    return result.stdout + result.stderr


def _assert_outside_the_numbered_root(root: Path) -> None:
    assert not any(part.startswith("pytest-of-") for part in root.parts), root
    assert root.name.startswith("osprey-tests-"), root


def _age(path: Path, days: float) -> None:
    then = time.time() - days * 86400
    os.utime(path, (then, then), follow_symlinks=False)


def _earlier_root(temproot: Path, name: str, *, days: float, prefix: str = "osprey-tests-") -> Path:
    """A root an earlier run left, last changed *days* ago, laid out as an xdist run's."""
    root = temproot / f"{prefix}{name}"
    worker = root / "popen-gw0"
    (worker / "test_red0").mkdir(parents=True)
    (worker / "test_red0" / "left.txt").write_text("left")
    _age(worker, days)
    _age(root, days)
    return root


def test_two_runs_on_one_temproot_never_touch_each_other(tmp_path: Path) -> None:
    temproot = tmp_path / "temproot"
    temproot.mkdir()
    probe_a = tmp_path / "a"
    probe_b = tmp_path / "b"

    with ThreadPoolExecutor(max_workers=1) as pool:
        held = pool.submit(
            _run_probe,
            probe_a,
            temproot=temproot,
            extra_env={_HOLD_KEY: "1"},
            stall_seconds=2 * STALL_SECONDS,
        )
        try:
            deadline = time.monotonic() + _RECORD_WAIT_SECONDS
            while not _recorded_roots(probe_a):
                assert not held.done(), _output(held.result())
                assert time.monotonic() < deadline, "the held run never recorded its root"
                time.sleep(0.1)
            [root_a] = _recorded_roots(probe_a)

            run_b = _run_probe(probe_b, temproot=temproot)
            assert run_b.returncode == 0, _output(run_b)
            [root_b] = _recorded_roots(probe_b)

            assert root_b != root_a
            assert not root_b.exists(), "a green run removes its own root"
            assert root_a.is_dir(), "the other run's root was touched"
        finally:
            (probe_a / "release").write_text("")
        run_a = held.result()

    assert run_a.returncode == 0, _output(run_a)
    assert not root_a.exists()
    _assert_outside_the_numbered_root(root_a)
    _assert_outside_the_numbered_root(root_b)


def test_an_xdist_run_puts_its_workers_under_its_root(tmp_path: Path) -> None:
    temproot = tmp_path / "temproot"
    temproot.mkdir()
    probe = tmp_path / "probe"

    result = _run_probe(probe, temproot=temproot, extra_args=("-n", "2"))

    assert result.returncode == 0, _output(result)
    worker_roots = _recorded_roots(probe)
    assert worker_roots, _output(result)
    run_roots = {root.parent for root in worker_roots}
    assert len(run_roots) == 1, worker_roots
    [run_root] = run_roots
    for root in worker_roots:
        assert re.fullmatch(r"popen-gw\d+", root.name), root
    assert run_root.parent == temproot.resolve()
    _assert_outside_the_numbered_root(run_root)
    assert not run_root.exists(), "the controller removes its root, workers included"


def test_a_given_basetemp_is_honoured_and_kept(tmp_path: Path) -> None:
    temproot = tmp_path / "temproot"
    temproot.mkdir()
    earlier = _earlier_root(temproot, "earlier", days=30)
    given = tmp_path / "given"
    probe = tmp_path / "probe"

    result = _run_probe(probe, temproot=temproot, extra_args=("--basetemp", str(given)))

    assert result.returncode == 0, _output(result)
    assert _recorded_roots(probe) == [given.resolve()]
    assert given.is_dir()
    assert "temporary files kept at" not in _output(result)
    assert earlier.is_dir(), "a run given its place removes nothing"


def test_a_red_run_keeps_its_root_and_names_it(tmp_path: Path) -> None:
    temproot = tmp_path / "temproot"
    temproot.mkdir()
    probe = tmp_path / "probe"

    result = _run_probe(probe, temproot=temproot, extra_env={_FAIL_KEY: "1"})

    assert result.returncode == 1, _output(result)
    [root] = _recorded_roots(probe)
    assert root.is_dir()
    assert f"temporary files kept at {root}" in result.stdout, _output(result)
    _assert_outside_the_numbered_root(root)


def test_a_run_removes_old_roots_and_says_so(tmp_path: Path) -> None:
    temproot = tmp_path / "temproot"
    temproot.mkdir()
    old = [_earlier_root(temproot, name, days=4) for name in ("a", "b")]
    young = _earlier_root(temproot, "young", days=2)

    result = _run_probe(tmp_path / "probe", temproot=temproot, extra_args=("-n", "2"))

    assert result.returncode == 0, _output(result)
    assert not any(root.exists() for root in old)
    assert young.is_dir()
    line = "removed 2 temporary roots of earlier runs, unchanged for 3 days"
    assert result.stdout.count(line) == 1, _output(result)


def test_a_run_that_removes_no_root_says_nothing(tmp_path: Path) -> None:
    temproot = tmp_path / "temproot"
    temproot.mkdir()
    old = _earlier_root(temproot, "old", days=400)

    result = _run_probe(tmp_path / "probe", temproot=temproot, extra_env={_KEEP_DAYS_KEY: "0"})

    assert result.returncode == 0, _output(result)
    assert old.is_dir()
    assert "of earlier runs" not in _output(result)


def test_a_bound_that_is_no_number_of_days_stops_the_run(tmp_path: Path) -> None:
    temproot = tmp_path / "temproot"
    temproot.mkdir()

    result = _run_probe(tmp_path / "probe", temproot=temproot, extra_env={_KEEP_DAYS_KEY: "a week"})

    assert result.returncode == pytest.ExitCode.USAGE_ERROR, _output(result)
    assert _KEEP_DAYS_KEY in _output(result)
    assert not list(temproot.iterdir())


# --- what counts as an earlier run's root, asked of every suite's copy ----------


@pytest.fixture(params=_SUITES)
def run_temp(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    monkeypatch.delenv(_KEEP_DAYS_KEY, raising=False)
    return importlib.import_module(f"osprey_{request.param}_tests._harness._run_temp")


def test_only_a_root_past_the_bound_is_removed(run_temp: ModuleType, tmp_path: Path) -> None:
    old = _earlier_root(tmp_path, "old", days=3.1)
    young = _earlier_root(tmp_path, "young", days=2.9)

    assert run_temp.prune(tmp_path, run_temp.keep_days()) == 1

    assert not old.exists()
    assert young.is_dir()


@pytest.mark.parametrize("touched", [".", "popen-gw0"], ids=["serial", "xdist"])
def test_a_live_runs_root_is_kept(run_temp: ModuleType, tmp_path: Path, touched: str) -> None:
    """A serial run makes its directories in the root, a worker in ``popen-gwN``."""
    live = _earlier_root(tmp_path, "live", days=30)
    before = {path: path.stat().st_mtime for path in (live, live / "popen-gw0")}
    (live / touched / "test_now0").mkdir()
    changed = {path for path, mtime in before.items() if path.stat().st_mtime != mtime}
    assert changed == {live / touched}

    assert run_temp.prune(tmp_path, 3) == 0

    assert (live / touched / "test_now0").is_dir()


def test_a_bound_of_zero_keeps_every_root(
    run_temp: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    old = _earlier_root(tmp_path, "old", days=400)
    monkeypatch.setenv(_KEEP_DAYS_KEY, "0")

    assert run_temp.prune(tmp_path, run_temp.keep_days()) == 0

    assert old.is_dir()


@pytest.mark.parametrize("value", ["", "-1", "nan", "3d"])
def test_a_bound_that_is_no_number_of_days_is_refused(
    run_temp: ModuleType, monkeypatch: pytest.MonkeyPatch, value: str
) -> None:
    monkeypatch.setenv(_KEEP_DAYS_KEY, value)
    with pytest.raises(pytest.UsageError, match=_KEEP_DAYS_KEY):
        run_temp.keep_days()


def test_a_worker_removes_nothing(
    run_temp: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    old = _earlier_root(tmp_path, "old", days=30)
    monkeypatch.setenv("PYTEST_DEBUG_TEMPROOT", str(tmp_path))
    worker = SimpleNamespace(
        option=SimpleNamespace(basetemp=None),
        workerinput={"workerid": "gw0"},
        stash=pytest.Stash(),
        pluginmanager=pytest.PytestPluginManager(),
    )

    run_temp.claim(worker)

    assert list(tmp_path.iterdir()) == [old]


def test_only_a_directory_with_the_prefix_is_removed(run_temp: ModuleType, tmp_path: Path) -> None:
    temproot = tmp_path / "temproot"
    temproot.mkdir()
    other = _earlier_root(temproot, "other", days=30, prefix="someone-elses-osprey-tests-")
    file = temproot / "osprey-tests-file"
    file.write_text("")
    _age(file, 30)
    target = _earlier_root(tmp_path, "target", days=30)
    link = temproot / "osprey-tests-link"
    link.symlink_to(target, target_is_directory=True)
    _age(link, 30)

    assert run_temp.prune(temproot, 3) == 0

    assert other.is_dir()
    assert file.is_file()
    assert link.is_symlink()
    assert (target / "popen-gw0" / "test_red0" / "left.txt").is_file()


def test_a_write_protected_root_is_removed_and_its_links_are_not_followed(
    run_temp: ModuleType, tmp_path: Path
) -> None:
    temproot = tmp_path / "temproot"
    temproot.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "keep.txt").write_text("keep")
    outside.chmod(0o500)
    root = _earlier_root(temproot, "old", days=30)
    red = root / "popen-gw0" / "test_red0"
    (red / "link").symlink_to(outside, target_is_directory=True)
    (red / "unreadable").mkdir()
    (red / "unreadable" / "file").write_text("")
    (red / "unreadable").chmod(0o000)
    for folder in (red, red.parent, root):
        folder.chmod(0o500)
    _age(red.parent, 30)
    _age(root, 30)

    try:
        assert run_temp.prune(temproot, 3) == 1

        assert not root.exists()
        assert (outside / "keep.txt").is_file()
        assert outside.stat().st_mode & 0o777 == 0o500
    finally:
        outside.chmod(0o700)


def test_a_temproot_that_cannot_be_read_is_no_error(run_temp: ModuleType, tmp_path: Path) -> None:
    assert run_temp.prune(tmp_path / "absent", 3) == 0
