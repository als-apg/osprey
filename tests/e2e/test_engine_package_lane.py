"""The container lane for a machine's declared engine packages.

Runs ``scripts/va/engine_package_check.sh`` end to end and fails on any
non-zero exit. The script scaffolds a deployment mounting the fixture engine
machine (a compiled kernel, its engine plug-in, and the full-hook engine
declared beside them), then proves, in order:

  build:    ``osprey build --dev`` builds the engine image and records it.
  rebuild:  a second build binds the same engine image id: nothing recompiled.
  serve:    ``osprey up -d --dev`` serves the fixture model; a corrector write
            moves a downstream monitor readback.
  parity:   the full-hook engine builds and renders, in the image, the same
            facility and view files it does in process.
  matrix:   ``model_response_matrix`` answers through the host SDK and the
            python executor's tool, the same matrix both ways.
  bundled:  ``OSPREY_VA_IMAGE=<bundled-only image> osprey up`` is refused.
  carried:  a pin moving a carried distribution is refused naming both versions.
  young:    a pin younger than seven days, served by the lane's own PEP 700
            index as the site package index, is refused naming the rule.
  release:  a release-path build (no lock, no dev wheel, the framework served
            as a pinned release from the lane index) installs and serves.
  pyorbit:  a second machine, the pyorbit fixture, declares PyORBIT3 by path
            (fetched at its pinned commit, a repository of its own at the
            release tag) and the pyorbit engine by wheel. It builds with
            PyORBIT3 compiled at the tag's version; served, a corrector write
            moves a downstream BPM and a cavity-phase write a downstream BPM
            phase; an unknown element and a refused response kind stop with
            the same lines in the image as in process; and the time from one
            write to the Gate-A model's most upstream writable element to the
            republish of its last BPM is reported, never failed on.
  dt4acc:   a third machine, the dt4acc fixture, declares the dt4acc engine by
            wheel and the ``dt4acc-lib`` pre-release by an exact pin. It builds
            with both installed and pyAT unmoved; served, with its readings
            still, a corrector write of the response matrix's step moves every
            monitor by the matrix column fetched through the host SDK, within
            1 % of the column's largest entry.

The lane fails, never skips: a missing container runtime is a failure, and
every case the script cannot run is a FATAL. One stack at a time holds the
lane's fixed ports, so the run takes the lane's own lock. A host shared with
other container stacks (another session's e2e run) serialises those through
its own host-wide e2e lock, which the caller takes around this test; CI
runners run one job each and need none.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

from tests.e2e._deploy_support import RUNTIME, host_stack_lock

# The lane deploys with placeholder keys and calls no model.
pytestmark = [pytest.mark.slow]

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT = REPO_ROOT / "scripts" / "va" / "engine_package_check.sh"

#: The compose project the script deploys; deploy-e2e's engine-lane cleanup step names it.
PROJECT_NAME = "engine-lane"

#: The lane's fixed ports are host-wide; one run holds them at a time.
LOCK = Path(tempfile.gettempdir()) / "osprey-engine-package-lane.lock"

#: A cold run compiles the VA image's native wheels, the engine kernel and PyORBIT3,
#: and builds the dt4acc machine's image.
TIMEOUT_S = 3 * 60 * 60


def test_the_engine_package_lane_passes(tmp_path: Path) -> None:
    if shutil.which(RUNTIME) is None:
        pytest.fail(f"the engine-package lane needs a container runtime; {RUNTIME} is not on PATH")
    env = dict(os.environ)
    env.setdefault("VENV_PY", sys.executable)
    env["ENGINE_LANE_WORKDIR"] = str(tmp_path / "lane")
    log = tmp_path / "lane.log"
    # Through tee, so CI running with `-s` shows each case as it finishes; without it pytest
    # captures the same output and shows it on failure.
    with (
        host_stack_lock(LOCK),
        subprocess.Popen(["tee", str(log)], stdin=subprocess.PIPE) as tee,
    ):
        done = subprocess.run(
            ["bash", str(SCRIPT)],
            cwd=REPO_ROOT,
            env=env,
            stdout=tee.stdin,
            stderr=subprocess.STDOUT,
            timeout=TIMEOUT_S,
            check=False,
        )
    output = log.read_text(encoding="utf-8", errors="replace")
    assert done.returncode == 0, f"the engine-package lane failed (rc={done.returncode})\n{output}"
    assert "PASS: engine-package lane" in output, output
    if "pyorbit" in env.get("ENGINE_LANE_CASES", "pyorbit").split():
        # The pyorbit case's proof lines, so a run that skipped them cannot pass.
        assert "== 10b pyorbit: a corrector write moves a downstream BPM" in output, output
        assert "TIMING: gate-A write to " in output, output
    if "dt4acc" in env.get("ENGINE_LANE_CASES", "dt4acc").split():
        # The dt4acc case's proof lines, so a run that skipped them cannot pass.
        assert "== 11a dt4acc: built " in output, output
        assert (
            "== 11b dt4acc: a corrector write moves every monitor by the response matrix" in output
        ), output
