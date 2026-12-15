"""A per-tool policy for a governed tool is refused at the single parse point.

The write switch's slider (off / asked / allowed) decides whether a governed
write asks, so ``approval.tools.<tool>`` for one of those tools is read for no
answer. The parse point refuses it, naming the slider and
``osprey init --revalidate``, which drops it; every other tool keeps its
policy. The governed set is the framework's, plus the tools the same
document's own ``mcp_servers`` hand to both write hooks.
"""

from __future__ import annotations

import textwrap
from pathlib import Path

import pytest
import yaml

from osprey.cli import build_profile_document as doc
from osprey.cli.build_profile_document import (
    _parse_profile_document,
    governed_policy_tools,
    refuse_retired_approval_policies,
)
from osprey.cli.build_profile_resolve import resolve_build_document
from osprey.registry.mcp import governed_write_tools, resolve_servers
from osprey_connectors.errors import BuildProfileError

_REMEDY = "Run `osprey init --revalidate` to drop it."


def _parse(text: str, source: str = "profile.yml"):
    return _parse_profile_document(textwrap.dedent(text), source)


def _refusal(text: str, source: str = "profile.yml") -> str:
    with pytest.raises(BuildProfileError) as caught:
        _parse(text, source)
    return str(caught.value)


# ── The set ─────────────────────────────────────────────────────────────────


def test_the_framework_set_is_the_registry_producers() -> None:
    servers = resolve_servers(
        {"servers": {name: {"enabled": True} for name in ("bluesky", "phoebus", "ariel")}},
        {"event_dispatcher_wired": True, "phoebus_agent_access": "read_write"},
    )
    shorts = {tool.rsplit("__", 1)[-1] for tool in governed_write_tools(servers)}
    assert shorts == set(governed_policy_tools({}))
    assert {"channel_write", "execute", "execute_file", "pyaml_measure"} <= shorts
    assert {"queue_add", "queue_start"} <= shorts
    for kept in ("entry_create", "setup_patch", "manual_fire", "phoebus_drive", "queue_stop"):
        assert kept not in shorts


# ── The refusal ─────────────────────────────────────────────────────────────


def test_a_governed_policy_is_refused_naming_the_slider_and_the_fix() -> None:
    message = _refusal("config:\n  approval.tools.channel_write: always\n")

    assert message.startswith("profile.yml: ")
    assert "`approval.tools.channel_write` is retired" in message
    assert "slider" in message
    assert message.endswith(_REMEDY)


def test_a_profile_with_a_governed_policy_does_not_build(tmp_path: Path) -> None:
    (tmp_path / "data").mkdir()
    path = tmp_path / "profile.yml"
    path.write_text(
        "name: Child\nextends: demo\nconfig:\n  approval.tools.channel_write: always\n",
        encoding="utf-8",
    )
    with pytest.raises(BuildProfileError, match="approval.tools.channel_write"):
        resolve_build_document(path, None, (), ())


def test_both_shipped_presets_build() -> None:
    for preset in ("hello-world", "demo"):
        resolve_build_document(None, preset, (), ())


# ── Spellings ───────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "text",
    [
        "config:\n  approval.tools.channel_write: always\n  approval.tools.entry_create: always\n",
        "config:\n  approval.tools:\n    channel_write: always\n    entry_create: always\n",
        "config:\n  approval:\n    tools:\n      channel_write: always\n      entry_create: always\n",
        "config:\n  approval:\n    tools.channel_write: always\n    tools.entry_create: always\n",
    ],
    ids=["dotted", "mixed", "nested", "inner-dotted"],
)
def test_every_spelling_is_refused(text: str) -> None:
    message = _refusal(text)
    assert "`approval.tools.channel_write`" in message
    assert message.endswith(_REMEDY)


def test_a_document_with_no_governed_policy_is_untouched() -> None:
    text = """\
        config:
          approval.enabled: false
          approval.default_policy: always
          approval.tools.entry_create: always
          approval.tools.setup_patch: always
          approval.tools.manual_fire: always
          approval.tools.phoebus_drive: always
        """
    raw = _parse(text)
    assert raw == yaml.safe_load(textwrap.dedent(text))


def test_a_tier_file_is_refused_by_the_framework_set(tmp_path: Path) -> None:
    tier = tmp_path / "tiers" / "operators.yml"
    tier.parent.mkdir()
    tier.write_text(
        "config:\n  approval.tools.pyaml_measure: skip\n  approval.tools.entry_create: skip\n",
        encoding="utf-8",
    )
    with pytest.raises(BuildProfileError, match="approval.tools.pyaml_measure"):
        doc._read_profile_document(tier)


# ── A facility's own write tools ────────────────────────────────────────────

_FACILITY = """\
    mcp_servers:
      plc:
        command: python3
        args: [-m, plc]
{extra}
    config:
      approval.tools.set_output: always
      approval.tools.read_input: skip
    """


def _facility(extra: str) -> str:
    return _FACILITY.format(extra=textwrap.indent(textwrap.dedent(extra), " " * 8).rstrip())


def test_a_policy_for_a_declared_write_tool_is_refused() -> None:
    message = _refusal(_facility("writes: [set_output]\n"))
    assert "`approval.tools.set_output`" in message
    assert message.endswith(_REMEDY)


def test_a_server_that_declares_no_writes_keeps_its_policies() -> None:
    raw = _parse(_facility("hooks:\n  pre_tool_use: [approval]\n"))
    assert raw["config"] == {
        "approval.tools.set_output": "always",
        "approval.tools.read_input": "skip",
    }


def test_another_documents_server_does_not_govern_this_one() -> None:
    """Only the same raw document's servers count; a tier declares none."""
    raw = _parse("config:\n  approval.tools.set_output: always\n")
    assert raw["config"] == {"approval.tools.set_output": "always"}


def test_the_refusal_alone_passes_a_document_without_config() -> None:
    raw = {"name": "x", "mcp_servers": {"plc": {"writes": ["set_output"]}}}
    refuse_retired_approval_policies(raw, "x.yml")
    assert raw == {"name": "x", "mcp_servers": {"plc": {"writes": ["set_output"]}}}
