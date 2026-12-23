"""The CANOPY sidecar's captures directory: where screen captures are kept.

The agent tools (FRONT) keep each capture of a screen record as files under
``CANOPY_CAPTURES_DIR``. The directory sits under the user's agent-data root,
beside the drafts and push directories, so a capture path the agent is handed
is one the logbook tools can attach.

The two children here are a Python process that sleeps; nothing needs CANOPY
installed.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest
import yaml

from osprey.integrations.canopy import (
    CAPTURES_SUBPATH,
    CONDITIONAL_FRONT_CANOPY_VARS,
    EXPECTED_FRONT_CANOPY_VARS,
    PERSONAL_SUBPATH,
    PUSH_SUBPATH,
)
from osprey.integrations.canopy.sidecar import CanopySidecar
from osprey_connectors import control_context, posture_store
from osprey_connectors.identity import AUDIT_IDENTITY_ENV

_SLEEP = [sys.executable, "-S", "-c", "import time; time.sleep(120)"]


class _Sleeping(CanopySidecar):
    """A sidecar whose two children only sleep."""

    def _front_command(self, _fd):
        return list(_SLEEP)

    def _data_command(self, _fd):
        return list(_SLEEP)


@pytest.fixture
def make_sidecar(tmp_path, monkeypatch):
    """Build sidecars for named users under one deployment in ``tmp_path``."""
    for name in list(os.environ):
        if name.startswith(("CANOPY_", "OSPREY_CANOPY_", "OSPREY_CONTROL_TARGET")):
            monkeypatch.delenv(name)
    for name in (
        posture_store.CONTROL_CONTEXT_TREE_ENV_VAR,
        posture_store.CONTROL_OWNER_ENV_VAR,
        posture_store.LAUNCH_POSTURE_ENV_VAR,
    ):
        monkeypatch.delenv(name, raising=False)
    config = tmp_path / "config.yml"
    config.write_text(yaml.safe_dump({}), encoding="utf-8")
    state_dir = tmp_path / "control_target"
    state_dir.mkdir()
    payload = tmp_path / "canopy_payload"
    (payload / "viewer").mkdir(parents=True)
    (payload / "viewer" / "index.html").write_text("<html></html>", encoding="utf-8")
    monkeypatch.setenv("OSPREY_CONFIG", str(config))
    monkeypatch.setenv(posture_store.CONTROL_CONTEXT_DIR_ENV_VAR, str(state_dir))
    monkeypatch.setenv(AUDIT_IDENTITY_ENV, "test-operator")
    monkeypatch.chdir(tmp_path)
    control_context.invalidate_cache()
    built: list[CanopySidecar] = []

    def make(user: str = "alice") -> CanopySidecar:
        sidecar = _Sleeping(tmp_path / "agent-data" / user, "", None, payload_dir=payload)
        built.append(sidecar)
        return sidecar

    yield make
    for sidecar in built:
        sidecar.stop()
    control_context.invalidate_cache()


def test_the_captures_subpath_is_a_sibling_of_drafts_and_push():
    assert CAPTURES_SUBPATH == ("canopy", "captures")
    assert CAPTURES_SUBPATH[:-1] == PERSONAL_SUBPATH[:-1] == PUSH_SUBPATH[:-1]


def test_the_captures_name_is_always_rendered():
    assert "CANOPY_CAPTURES_DIR" in EXPECTED_FRONT_CANOPY_VARS
    assert "CANOPY_CAPTURES_DIR" not in CONDITIONAL_FRONT_CANOPY_VARS


def test_the_launch_environment_names_the_captures_directory(make_sidecar):
    sidecar = make_sidecar()
    sidecar.spawn()
    env = sidecar.front_env()
    assert env["CANOPY_CAPTURES_DIR"] == str(sidecar.captures_dir)


def test_the_captures_directory_resolves_under_the_shared_root(make_sidecar, tmp_path):
    sidecar = make_sidecar()
    sidecar.spawn()
    shared_root = (tmp_path / "agent-data" / "alice").resolve()
    captures = Path(sidecar.front_env()["CANOPY_CAPTURES_DIR"]).resolve()
    assert captures == shared_root.joinpath(*CAPTURES_SUBPATH)
    assert captures.is_relative_to(shared_root)
    drafts = Path(sidecar.front_env()["CANOPY_DRAFTS_DIR"]).resolve()
    push = Path(sidecar.front_env()["CANOPY_PUSH_DIR"]).resolve()
    assert captures.parent == drafts.parent == push.parent


def test_spawn_makes_the_captures_directory(make_sidecar):
    sidecar = make_sidecar()
    assert not sidecar.captures_dir.exists()
    sidecar.spawn()
    assert sidecar.captures_dir.is_dir()


def test_a_captures_directory_that_cannot_be_made_does_not_stop_the_start(
    make_sidecar, tmp_path, caplog
):
    sidecar = make_sidecar()
    # A file where the canopy directory belongs: no directory can be made under it.
    root = tmp_path / "agent-data" / "alice"
    root.mkdir(parents=True)
    (root / "canopy").write_text("", encoding="utf-8")
    sidecar.spawn()
    assert sidecar.front_env()["CANOPY_CAPTURES_DIR"] == str(sidecar.captures_dir)
    assert any("capture" in record.getMessage() for record in caplog.records)


def test_two_users_have_their_own_captures_directories(make_sidecar):
    alice, bob = make_sidecar("alice"), make_sidecar("bob")
    alice.spawn()
    bob.spawn()
    for name, leaf in (
        ("CANOPY_DRAFTS_DIR", "drafts"),
        ("CANOPY_PUSH_DIR", "push"),
        ("CANOPY_CAPTURES_DIR", "captures"),
    ):
        mine, theirs = (side.front_env()[name] for side in (alice, bob))
        assert mine != theirs
        assert mine.endswith(f"alice/canopy/{leaf}") and theirs.endswith(f"bob/canopy/{leaf}")
