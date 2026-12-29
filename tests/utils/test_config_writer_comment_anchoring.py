"""Section comments must stay anchored when config mutations append entries.

ruamel.yaml attaches a comment block that sits between two sections to the
deepest last node of the PRECEDING section. A plain append to that section's
list or mapping therefore lands *after* the comment — splitting a list in two
around a section banner, or emitting new service blocks below the header of
the next section. These tests pin the corrected behavior: appended entries
render inside their section and the trailing comment block stays at the
section boundary.
"""

from __future__ import annotations

from io import StringIO

from ruamel.yaml import YAML
from ruamel.yaml.comments import CommentedSeq

from osprey.utils.config_writer import (
    anchored_append,
    anchored_put,
    config_add_to_list,
    config_update_fields,
)

SAMPLE = """\
claude_code:
  default_model: claude-haiku-4-5
  timeout: 300

# ============================================================
# WEB PANEL CONFIGURATION
# ============================================================
# Prose about panels.

web:
  panels:
    ariel:
      enabled: true
    # trailing panel docs

services:
  postgresql:
    path: ./services/postgresql
  qmd:
    path: ./services/qmd
    port: 10060         # Host port

# Services to deploy with `osprey up`
deployed_services:
  - postgresql
  - qmd

# ============================================================
# SAFETY CONTROLS
# ============================================================
approval:
  enabled: true
"""
# NOTE: list items are indented under their key, which is what the shared
# writer emits (`_yaml.indent(sequence=4, offset=2)`) and how every config this
# framework generates is written. Matching it here keeps the full-text
# comparison below about the helpers under test rather than about
# re-indentation, which is round-trip behavior they do not control.


def _write_sample(tmp_path):
    path = tmp_path / "config.yml"
    path.write_text(SAMPLE, encoding="utf-8")
    return path


def _line_no(text: str, needle: str) -> int:
    for i, line in enumerate(text.splitlines()):
        if needle in line:
            return i
    raise AssertionError(f"{needle!r} not found in:\n{text}")


def _load(path):
    yaml = YAML(typ="safe")
    return yaml.load(path)


# ---------------------------------------------------------------------------
# Node-level helpers
# ---------------------------------------------------------------------------


class TestAnchoredAppend:
    def test_appended_items_render_before_section_banner(self, tmp_path):
        path = _write_sample(tmp_path)
        yaml = YAML()
        config = yaml.load(path.read_text(encoding="utf-8"))

        anchored_append(config["deployed_services"], "virtual_accelerator")
        anchored_append(config["deployed_services"], "bluesky")

        yaml.dump(config, path)
        text = path.read_text(encoding="utf-8")

        assert _line_no(text, "- bluesky") < _line_no(text, "# SAFETY CONTROLS")
        assert _line_no(text, "- virtual_accelerator") < _line_no(text, "- bluesky")
        assert _load(path)["deployed_services"] == [
            "postgresql",
            "qmd",
            "virtual_accelerator",
            "bluesky",
        ]

    def test_plain_list_still_appends(self):
        lst = ["a"]
        anchored_append(lst, "b")
        assert lst == ["a", "b"]


class TestAnchoredPut:
    def test_new_service_block_renders_inside_section(self, tmp_path):
        path = _write_sample(tmp_path)
        yaml = YAML()
        config = yaml.load(path.read_text(encoding="utf-8"))

        anchored_put(
            config["services"],
            "virtual_accelerator",
            {"path": "./services/virtual_accelerator", "port": 5064},
        )

        yaml.dump(config, path)
        text = path.read_text(encoding="utf-8")

        # New block sits under services:, before the deployed_services comment.
        assert _line_no(text, "virtual_accelerator:") < _line_no(text, "# Services to deploy")
        # The inline comment on the previous last entry survives in place.
        assert "port: 10060         # Host port" in text
        assert _load(path)["services"]["virtual_accelerator"] == {
            "path": "./services/virtual_accelerator",
            "port": 5064,
        }

    def test_split_keeps_blank_line_before_moved_comment(self, tmp_path):
        path = _write_sample(tmp_path)
        yaml = YAML()
        config = yaml.load(path.read_text(encoding="utf-8"))

        anchored_put(config["services"], "va", {"port": 5064})

        yaml.dump(config, path)
        lines = path.read_text(encoding="utf-8").splitlines()

        comment_line = _line_no("\n".join(lines), "# Services to deploy")
        assert lines[comment_line - 1].strip() == ""

    def test_existing_key_update_leaves_layout_untouched(self, tmp_path):
        path = _write_sample(tmp_path)
        yaml = YAML()
        config = yaml.load(path.read_text(encoding="utf-8"))

        anchored_put(config["services"], "postgresql", {"path": "./services/postgresql"})

        yaml.dump(config, path)
        text = path.read_text(encoding="utf-8")

        assert _line_no(text, "# Services to deploy") < _line_no(text, "deployed_services:")
        assert "virtual_accelerator" not in text

    def test_nested_panel_addition_stays_inside_panels(self, tmp_path):
        path = _write_sample(tmp_path)
        yaml = YAML()
        config = yaml.load(path.read_text(encoding="utf-8"))

        anchored_put(
            config["web"]["panels"],
            "events",
            {"url": "http://localhost:8020", "path": "/dashboard"},
        )

        yaml.dump(config, path)
        text = path.read_text(encoding="utf-8")

        assert _line_no(text, "events:") < _line_no(text, "# trailing panel docs")
        assert _line_no(text, "# trailing panel docs") < _line_no(text, "services:")


# ---------------------------------------------------------------------------
# File-level mutators
# ---------------------------------------------------------------------------


class TestConfigUpdateFields:
    def test_new_nested_key_renders_before_next_banner(self, tmp_path):
        path = _write_sample(tmp_path)

        config_update_fields(path, {"claude_code.servers.bluesky.enabled": True})

        text = path.read_text(encoding="utf-8")
        assert _line_no(text, "servers:") < _line_no(text, "# WEB PANEL CONFIGURATION")
        assert _load(path)["claude_code"]["servers"]["bluesky"]["enabled"] is True

    def test_new_root_key_still_appends_at_tail(self, tmp_path):
        # Top-level appends are intentional tail appends (the template
        # documents appended sections at the file tail, below their banner).
        path = _write_sample(tmp_path)

        config_update_fields(path, {"facility.prefix": "ca"})

        text = path.read_text(encoding="utf-8")
        assert _line_no(text, "# SAFETY CONTROLS") < _line_no(text, "facility:")
        assert text.rstrip().endswith("prefix: ca")

    def test_existing_scalar_update_is_layout_neutral(self, tmp_path):
        path = _write_sample(tmp_path)
        before = path.read_text(encoding="utf-8")

        config_update_fields(path, {"claude_code.default_model": "claude-sonnet-5"})

        after = path.read_text(encoding="utf-8")
        assert after.replace("claude-sonnet-5", "claude-haiku-4-5") == before

    def test_scalar_update_keeps_header_section_and_inline_comments(self, tmp_path):
        path = tmp_path / "config.yml"
        path.write_text(
            "# Header comment\n"
            "project_name: test  # inline comment\n"
            "\n"
            "# Section comment\n"
            "control_system:\n"
            "  type: virtual_accelerator  # type comment\n"
            "  port: 5064\n",
            encoding="utf-8",
        )

        config_update_fields(path, {"control_system.type": "epics"})

        text = path.read_text(encoding="utf-8")
        for comment in ("# Header comment", "# inline comment", "# Section comment"):
            assert comment in text
        assert "type: epics" in text and "# type comment" in text
        assert "virtual_accelerator" not in text


class TestConfigAddToList:
    def test_appended_item_renders_before_section_banner(self, tmp_path):
        path = _write_sample(tmp_path)

        config_add_to_list(path, ["deployed_services"], "virtual_accelerator")

        text = path.read_text(encoding="utf-8")
        assert _line_no(text, "- virtual_accelerator") < _line_no(text, "# SAFETY CONTROLS")


class TestConfigDeleteField:
    """``config_delete_field`` — the inverse of one update, comments kept."""

    _DOC = (
        "# Header comment\n"
        "web:\n"
        "  panels:\n"
        "    events:  # inherited fragment\n"
        "      path: /custom-route\n"
        "    okf:\n"
        "      enabled: true  # keep me\n"
        "# Footer comment\n"
    )

    def test_removes_the_leaf_and_keeps_every_other_line(self, tmp_path):
        from osprey.utils.config_writer import config_delete_field, config_read

        path = tmp_path / "config.yml"
        path.write_text(self._DOC, encoding="utf-8")

        assert config_delete_field(path, "web.panels.events") is True

        text = path.read_text(encoding="utf-8")
        assert config_read(path) == {"web": {"panels": {"okf": {"enabled": True}}}}
        assert "# Header comment" in text and "# Footer comment" in text
        assert "# keep me" in text

    def test_missing_key_is_a_no_op(self, tmp_path):
        from osprey.utils.config_writer import config_delete_field

        path = tmp_path / "config.yml"
        path.write_text(self._DOC, encoding="utf-8")

        assert config_delete_field(path, "web.panels.bluesky") is False
        assert config_delete_field(path, "nothing.here") is False
        assert path.read_text(encoding="utf-8") == self._DOC


def test_a_put_one_line_list_keeps_the_comment_below_it():
    yaml = YAML()
    doc = yaml.load("config:\n  a: 1\n\n# What the next block is for.\nnext: 2\n")
    names = CommentedSeq(["b"])
    names.fa.set_flow_style()

    anchored_put(doc["config"], "names", names)

    out = StringIO()
    yaml.dump(doc, out)
    assert out.getvalue() == (
        "config:\n  a: 1\n  names: [b]\n\n# What the next block is for.\nnext: 2\n"
    )


def test_a_one_line_list_already_last_gives_up_the_comment_below_it():
    yaml = YAML()
    doc = yaml.load("config:\n  a: [1]  # one\n\n# What the next block is for.\nnext: 2\n")

    anchored_put(doc["config"], "b", 2)

    out = StringIO()
    yaml.dump(doc, out)
    assert out.getvalue() == (
        "config:\n  a: [1]  # one\n  b: 2\n\n# What the next block is for.\nnext: 2\n"
    )
