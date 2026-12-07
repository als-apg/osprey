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

pytestmark = [pytest.mark.slow]

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT = REPO_ROOT / "scripts" / "va" / "engine_package_check.sh"

#: The compose project the script deploys; deploy-e2e's engine-lane cleanup step names it.
PROJECT_NAME = "engine-lane"

#: The lane's fixed ports are host-wide; one run holds them at a time.
LOCK = Path(tempfile.gettempdir()) / "osprey-engine-package-lane.lock"

#: A cold run compiles the VA image's native wheels and the engine kernel.
TIMEOUT_S = 3 * 60 * 60


def test_the_engine_package_lane_passes(tmp_path: Path) -> None:
    if shutil.which(RUNTIME) is None:
        pytest.fail(f"the engine-package lane needs a container runtime; {RUNTIME} is not on PATH")
    env = dict(os.environ)
    env.setdefault("VENV_PY", sys.executable)
    env["ENGINE_LANE_WORKDIR"] = str(tmp_path / "lane")
    with host_stack_lock(LOCK):
        done = subprocess.run(
            ["bash", str(SCRIPT)],
            cwd=REPO_ROOT,
            env=env,
            capture_output=True,
            text=True,
            timeout=TIMEOUT_S,
            check=False,
        )
    output = f"--- stdout ---\n{done.stdout}\n--- stderr ---\n{done.stderr}"
    assert done.returncode == 0, f"the engine-package lane failed (rc={done.returncode})\n{output}"
    assert "PASS: engine-package lane" in done.stdout, output
