"""The deployment one backend runs in: its config, control tree, readers and states."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml
from machine_state_app import server
from machine_state_app.live import LiveReadError
from machine_state_app.past import PastReadError
from machine_state_app.store import STATE_DIRS_ENV

from osprey_connectors.posture_store import CONTROL_CONTEXT_TREE_ENV_VAR, CONTROL_TREE_MARKER_NAME
from tests.apps.machine_state._backend import DEFAULT_REAL, NOW, THEN, Configure, Reader
from tests.hooks import conftest as hooks

hook_runner = hooks.hook_runner
_throwaway_repo = hooks._throwaway_repo


@pytest.fixture
def configure(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Configure:
    """Writes the deployment's config with the given ``control_system`` section."""
    path = tmp_path / "config.yml"
    monkeypatch.setenv("CONFIG_FILE", str(path))
    return lambda section: (
        path.write_text(yaml.safe_dump({"control_system": section}), encoding="utf-8") and None
    )


@pytest.fixture
def tree(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, configure: Configure) -> Path:
    """The control tree the container holds, on a deployment whose default is the real machine."""
    configure(DEFAULT_REAL)
    root = tmp_path / "control-tree"
    root.mkdir()
    (root / CONTROL_TREE_MARKER_NAME).write_text("provisioned\n", encoding="utf-8")
    monkeypatch.setenv(CONTROL_CONTEXT_TREE_ENV_VAR, str(root))
    return root


@pytest.fixture
def live(monkeypatch: pytest.MonkeyPatch) -> Reader:
    reader = Reader(NOW, LiveReadError)
    monkeypatch.setattr(server, "LiveReader", lambda: reader)
    return reader


@pytest.fixture
def past(monkeypatch: pytest.MonkeyPatch) -> Reader:
    reader = Reader(THEN, PastReadError)
    monkeypatch.setattr(server, "PastReader", lambda: reader)
    return reader


@pytest.fixture
def states(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """The container's state directory."""
    directory = tmp_path / "states"
    directory.mkdir()
    monkeypatch.setenv(STATE_DIRS_ENV, str(directory))
    return directory


@pytest.fixture
def container(tree: Path, live: Reader, past: Reader, states: Path) -> Path:
    """The control tree, once all a backend is given is in place.

    A fixture that starts one asks for this, since the order of the marks does not
    make it come first.
    """
    del live, past, states
    return tree
