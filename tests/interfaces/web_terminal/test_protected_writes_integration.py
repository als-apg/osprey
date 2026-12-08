"""Every protected-write refusal leaves one durable record in one shared shape.

The individual gates are each pinned by their own suite. What is *not* pinned
anywhere else is the property that spans them: a refused write produces a
record an operator reads with the same query, whichever writer produced it.
The web terminal itself writes nothing to the render, so the writer the agent
can still reach is the ``setup_patch`` MCP tool; the protected set it consults
is the one :func:`~osprey.interfaces.web_terminal.ownership.reserved_write_channel`
answers, pinned here against a real render.

* **The refusal is durable and singular.** One ``audit`` entry per refused
  attempt in the agent record, carrying every envelope field. Not two entries
  (a retry counted twice would misreport how hard something pushed), and not
  zero (a refusal nobody can find afterwards is an error message, not an audit
  trail).
* **The refusal is visible while it happens.** ``setup_patch`` runs in the MCP
  child, which reaches the panel over HTTP with the panel token. It is tested
  at the seam its own suite uses -- the ``notify_agent_activity_async`` call --
  rather than by standing up a second server.
"""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import pytest
import yaml

from osprey.audit.envelope import (
    POSTURE_SOURCE_SPAWN,
    AuditEnvelope,
)
from osprey.audit.protected import POSTURE_SOURCE_ENV_VAR, PROTECTED_SURFACES
from osprey.cli.profile_conventions import RESERVED_PATH_CHANNELS
from osprey.cli.templates.manager import TemplateManager
from tests._preset_data import create_project_as_built

SETUP_MOD = "osprey.mcp_server.workspace.tools.setup"

#: Fields every protected-write record carries, whichever writer produced it.
#: The point of the shared writer is that one ``jq`` expression reads every
#: surface's refusal alike, which only holds while no
#: surface omits a field or invents one of its own. Derived from the envelope
#: rather than restated, so a field added there arrives here as a failure to
#: look at rather than as silence.
AUDIT_RECORD_FIELDS = {"ts", *AuditEnvelope.REQUIRED_FIELDS, "detail"}

#: The phrase ``setup_patch`` opens its activity-feed line with, so one search
#: over the operator's feed finds every refused config write.
CONFIG_FEED_PHRASE = "BLOCKED a protected config key"

# ── Fixtures ─────────────────────────────────────────────────────────


@pytest.fixture(scope="module")
def _baked_project(tmp_path_factory) -> Path:
    """One real render, shared by the module; tests get a private copy.

    Rendering is expensive enough that one per test dominates the suite, and
    nothing here needs a pristine tree -- the per-test copy carries any
    edits a case makes.
    """
    manager = TemplateManager()
    project_dir = create_project_as_built(
        manager,
        project_name="protected-writes",
        output_dir=tmp_path_factory.mktemp("protected-writes-bake"),
        data_bundle="demo",
        context={"channel_finder_mode": "hierarchical"},
    )
    manager.regenerate_claude_code(project_dir)
    return project_dir


@pytest.fixture
def project_dir(_baked_project, tmp_path) -> Path:
    """A private copy of the render, with its absolute self-references re-anchored.

    A render records the path it was built at (``project_root`` in config.yml,
    the manifest's build args). Copying the bytes without rewriting those would
    point every resolution back at the shared bake and let one test's writes
    reach another's tree.
    """
    import shutil

    copy = tmp_path / "project"
    shutil.copytree(_baked_project, copy, symlinks=True)
    old, new = str(_baked_project).encode(), str(copy).encode()
    for path in copy.rglob("*"):
        if path.is_symlink() or not path.is_file():
            continue
        data = path.read_bytes()
        if old in data:
            path.write_bytes(data.replace(old, new))
    return copy


# ── Readers ──────────────────────────────────────────────────────────


def audit_records(recorded_entries, surface: str | None = None) -> list[dict]:
    """Protected-write audit bodies the test recorded, oldest first *within a surface*.

    Every protected surface counts. Ordering holds inside one surface, which is where the append-per-attempt
    assertions live; across surfaces the records are grouped by surface, because
    a second-resolution timestamp cannot order two refusals filed in the same
    second by different writers.
    """
    wanted = (surface,) if surface is not None else PROTECTED_SURFACES
    entries = sorted(recorded_entries("audit"), key=lambda entry: entry.ts)
    bodies = [dict(e.body) for e in entries if e.body["surface"] in wanted]
    return sorted(bodies, key=lambda body: wanted.index(body["surface"]))


class TestTheGateIsDiscriminating:
    """The protected set is a fence, not a wall: what it leaves open stays open."""

    def test_a_knowledge_page_is_still_writable(self, project_dir):
        """The knowledge bundle is the one directory of the facility tree left open."""
        from osprey.interfaces.web_terminal.ownership import reserved_write_channel

        assert reserved_write_channel(project_dir, "data/facility/knowledge/x.md") is None
        assert reserved_write_channel(project_dir, "data/facility/knowledge") is None

        for authored in ("data/facility/limits.yaml", "data/facility"):
            channel = reserved_write_channel(project_dir, authored)
            assert channel is not None and "`facility/`" in channel

    def test_the_graph_views_are_refused(self, project_dir):
        """The graph view and its index are build output, derived from the facility tree."""
        from osprey.interfaces.web_terminal.ownership import reserved_write_channel

        for view in ("data/graph/facility.ttl", "data/channel_databases/graph.duckdb"):
            channel = reserved_write_channel(project_dir, view)
            assert channel is not None and "`facility/`" in channel

    def test_a_knowledge_page_linked_into_the_facility_tree_is_refused(self, project_dir):
        """The opening is for the file the bytes land in, not the name spelled."""
        from osprey.interfaces.web_terminal.ownership import reserved_write_channel

        knowledge = project_dir / "data" / "facility" / "knowledge"
        knowledge.mkdir(parents=True, exist_ok=True)
        (knowledge / "alias.md").symlink_to("../limits.yaml")

        channel = reserved_write_channel(project_dir, "data/facility/knowledge/alias.md")

        assert channel is not None and "`facility/`" in channel


# ── setup_patch: the one surface that publishes out-of-process ───────


@pytest.fixture
def mcp_render(tmp_path):
    """A minimal render carrying both patchable files.

    Mirrors ``tests/mcp_server/test_setup_patch_protected.py``: the tool
    resolves its project root as the config file's parent, so pinning
    ``resolve_config_path`` is the whole setup.
    """
    (tmp_path / "config.yml").write_text(
        yaml.dump(
            {
                "control_system": {
                    "type": "virtual_accelerator",
                    "connector": {"virtual_accelerator": {"serving": "in_process"}},
                    "writes_enabled": False,
                }
            }
        )
    )
    (tmp_path / ".mcp.json").write_text(
        json.dumps({"mcpServers": {"demo": {"command": "python"}}}, indent=2) + "\n"
    )
    with patch(f"{SETUP_MOD}.resolve_config_path", return_value=tmp_path / "config.yml"):
        yield tmp_path


class TestSetupPatchSurface:
    """The MCP child cannot stamp the ring in-process, so it notifies instead.

    Tested at the notify seam rather than against a live server: what belongs
    to this suite is that the refusal reaches the *same* feed with the *same*
    phrase and leaves the *same* record shape, not the transport that carries
    it there -- which its own suite already pins end to end.
    """

    @pytest.mark.usefixtures("mcp_render")
    async def test_refusal_records_and_notifies_with_the_shared_phrase(self, recorded_entries):
        from osprey.mcp_server.workspace.tools.setup import setup_patch
        from tests.mcp_server.conftest import assert_raises_error, get_tool_fn

        fn = get_tool_fn(setup_patch)
        with (
            patch(f"{SETUP_MOD}.notify_agent_activity_async") as notify,
            assert_raises_error(error_type="protected_key"),
        ):
            await fn(file="config.yml", key_path="control_system.writes_enabled", value=True)

        (record,) = audit_records(recorded_entries)
        assert set(record) == AUDIT_RECORD_FIELDS
        assert record["surface"] == "setup_patch"
        assert record["subject"] == "control_system.writes_enabled"
        assert "target=config.yml" in record["detail"]
        assert RESERVED_PATH_CHANNELS["config.yml"] in record["detail"]
        assert record["reason"] == "protected_key"

        notify.assert_called_once()
        assert notify.call_args.args[:2] == ("setup_patch", "config")
        detail = notify.call_args.kwargs["detail"]
        assert detail.startswith(CONFIG_FEED_PHRASE), detail
        assert "config.yml: control_system.writes_enabled" in detail

    @pytest.mark.usefixtures("mcp_render")
    async def test_the_mcp_surface_keeps_the_posture_ladder(self, monkeypatch, recorded_entries):
        """The counterpart to the HTTP surfaces: this tool *is* a session child.

        ``setup_patch`` runs in the MCP child a Web Terminal session spawned,
        so the marker that session stamped is the true answer -- a per-surface
        constant inside the funnel would have to overwrite it with something
        this process cannot know.
        """
        from osprey.mcp_server.workspace.tools.setup import setup_patch
        from tests.mcp_server.conftest import assert_raises_error, get_tool_fn

        monkeypatch.setenv(POSTURE_SOURCE_ENV_VAR, POSTURE_SOURCE_SPAWN)

        fn = get_tool_fn(setup_patch)
        with (
            patch(f"{SETUP_MOD}.notify_agent_activity_async"),
            assert_raises_error(error_type="protected_key"),
        ):
            await fn(file="config.yml", key_path="control_system.writes_enabled", value=True)

        (record,) = audit_records(recorded_entries)
        assert record["posture_source"] == POSTURE_SOURCE_SPAWN
