"""Tests for the facility_description MCP tool.

Verifies that the tool returns the facility description the build recorded
(the ``facility`` row of the instruction-pieces record at the render root) and
the build's data/facility_facts.md, each null where it is absent, and the
not-found envelope only when both are absent.
"""

import json

import pytest
import yaml

from osprey.cli.build_persistence import (
    FACILITY_RULE_RELPATH,
    PIECES_RECORD_SCHEMA,
    write_pieces_record,
)
from tests.mcp_server.conftest import assert_raises_error, extract_response_dict

FACILITY_TARGET = str(FACILITY_RULE_RELPATH)


def _write_record(project_root, body, *, present=True, name="facility"):
    """Write a pieces record holding one row, as the build writes it."""
    write_pieces_record(
        project_root,
        {
            "schema": PIECES_RECORD_SCHEMA,
            "login": "test",
            "person": None,
            "web_terminal_base": False,
            "pieces": [
                {
                    "name": name,
                    "present": present,
                    "body": body if present else "",
                    "target": FACILITY_TARGET,
                }
            ],
        },
    )


@pytest.fixture
def facility_config(tmp_path):
    """Create minimal config.yml and a pieces record holding the facility row."""
    config = tmp_path / "config.yml"
    config.write_text(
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

    _write_record(
        tmp_path,
        "# Facility Description\n\n"
        "## Facility Identity\n\n"
        "- **Name:** Advanced Light Source\n"
        "- **Type:** Synchrotron light source\n",
    )
    return tmp_path


FACTS_PAGE_TEXT = (
    "schema: osprey.facility.facility_facts/2\n\n# Example Facility\n\n- Code: `example`\n"
)


def _write_facts_page(project_root):
    data_dir = project_root / "data"
    data_dir.mkdir()
    (data_dir / "facility_facts.md").write_text(FACTS_PAGE_TEXT, encoding="utf-8")


@pytest.fixture
def missing_facility_config(tmp_path):
    """Create config.yml but no pieces record."""
    config = tmp_path / "config.yml"
    config.write_text(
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
    return tmp_path


class TestFacilityDescription:
    """Tests for the facility_description tool."""

    @pytest.mark.asyncio
    async def test_success(self, facility_config, monkeypatch):
        """File exists -> returns content."""
        monkeypatch.chdir(facility_config)
        monkeypatch.delenv("OSPREY_CONFIG", raising=False)

        from osprey.mcp_server.workspace.tools.facility_description import facility_description
        from tests.mcp_server.conftest import get_tool_fn

        fn = get_tool_fn(facility_description)
        result = extract_response_dict(await fn())

        assert "error" not in result
        assert "facility_description" in result
        assert "Advanced Light Source" in result["facility_description"]
        assert result["generated"] is None
        assert result["source"] == {
            "facility_description": FACILITY_TARGET,
            "generated": "data/facility_facts.md",
        }

    @pytest.mark.asyncio
    async def test_both_pages(self, facility_config, monkeypatch):
        """Both files exist -> returns the hand-written text and the facts page."""
        _write_facts_page(facility_config)
        monkeypatch.chdir(facility_config)
        monkeypatch.delenv("OSPREY_CONFIG", raising=False)

        from osprey.mcp_server.workspace.tools.facility_description import facility_description
        from tests.mcp_server.conftest import get_tool_fn

        fn = get_tool_fn(facility_description)
        result = extract_response_dict(await fn())

        assert "Advanced Light Source" in result["facility_description"]
        assert result["generated"] == FACTS_PAGE_TEXT
        assert result["source"]["generated"] == "data/facility_facts.md"

    @pytest.mark.asyncio
    async def test_generated_without_hand_written_page(self, missing_facility_config, monkeypatch):
        """Only the facts page exists -> null description beside the facts text."""
        _write_facts_page(missing_facility_config)
        monkeypatch.chdir(missing_facility_config)
        monkeypatch.delenv("OSPREY_CONFIG", raising=False)

        from osprey.mcp_server.workspace.tools.facility_description import facility_description
        from tests.mcp_server.conftest import get_tool_fn

        fn = get_tool_fn(facility_description)
        result = extract_response_dict(await fn())

        assert "error" not in result
        assert result == {
            "facility_description": None,
            "generated": FACTS_PAGE_TEXT,
            "source": {"facility_description": None, "generated": "data/facility_facts.md"},
        }

    @pytest.mark.asyncio
    async def test_not_found(self, missing_facility_config, monkeypatch):
        """Both files missing -> error envelope."""
        monkeypatch.chdir(missing_facility_config)
        monkeypatch.delenv("OSPREY_CONFIG", raising=False)

        from osprey.mcp_server.workspace.tools.facility_description import facility_description
        from tests.mcp_server.conftest import get_tool_fn

        fn = get_tool_fn(facility_description)
        with assert_raises_error(error_type="not_found") as _exc_ctx:
            await fn()
        result = _exc_ctx["envelope"]
        assert "facility description" in result["error_message"]
        assert "data/facility_facts.md" in result["error_message"]
        assert any(FACILITY_TARGET in hint for hint in result["suggestions"])
        assert not any(".claude/rules" in hint for hint in result["suggestions"])

    @pytest.mark.asyncio
    async def test_utf8_content(self, tmp_path, monkeypatch):
        """Handles UTF-8 special characters correctly."""
        config = tmp_path / "config.yml"
        config.write_text(
            yaml.dump(
                {
                    "control_system": {
                        "type": "virtual_accelerator",
                        "connector": {"virtual_accelerator": {"serving": "in_process"}},
                    }
                }
            )
        )

        _write_record(
            tmp_path,
            "# Facility\n\n"
            "- Beam energy: 6 GeV\n"
            "- Emittance: \u03b5 = 3.5 nm\u00b7rad\n"
            "- Circumference: 2\u03c0R \u2248 780 m\n",
        )

        monkeypatch.chdir(tmp_path)
        monkeypatch.delenv("OSPREY_CONFIG", raising=False)

        from osprey.mcp_server.workspace.tools.facility_description import facility_description
        from tests.mcp_server.conftest import get_tool_fn

        fn = get_tool_fn(facility_description)
        result = json.loads(await fn())

        assert "error" not in result
        assert "\u03b5" in result["facility_description"]
        assert "\u03c0" in result["facility_description"]

    @pytest.mark.asyncio
    async def test_absent_piece_reads_as_none(self, missing_facility_config, monkeypatch):
        """A record whose facility row is not present for this login gives null."""
        _write_record(missing_facility_config, "unused", present=False)
        _write_facts_page(missing_facility_config)
        monkeypatch.chdir(missing_facility_config)
        monkeypatch.delenv("OSPREY_CONFIG", raising=False)

        from osprey.mcp_server.workspace.tools.facility_description import facility_description
        from tests.mcp_server.conftest import get_tool_fn

        result = extract_response_dict(await get_tool_fn(facility_description)())
        assert result["facility_description"] is None
        assert result["source"]["facility_description"] is None

    @pytest.mark.asyncio
    async def test_a_stray_rules_file_is_not_read(self, missing_facility_config, monkeypatch):
        """A file at the retired ``.claude/rules/facility.md`` is not the description.

        The build writes no such file; the record is the one source, so a
        leftover from an older build never shadows what the build placed.
        """
        stray = missing_facility_config / ".claude" / "rules" / "facility.md"
        stray.parent.mkdir(parents=True)
        stray.write_text("# Stale\n", encoding="utf-8")
        _write_facts_page(missing_facility_config)
        monkeypatch.chdir(missing_facility_config)
        monkeypatch.delenv("OSPREY_CONFIG", raising=False)

        from osprey.mcp_server.workspace.tools.facility_description import facility_description
        from tests.mcp_server.conftest import get_tool_fn

        result = extract_response_dict(await get_tool_fn(facility_description)())
        assert result["facility_description"] is None
