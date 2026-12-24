"""The entries that retire the write-posture keys and the governed approval policies.

``writes-enabled-to-writes`` rewrites a document to the posture the build used
to read from its retired keys, never to a weaker one, and leaves what it cannot
decide byte for byte; ``writes-enabled-to-writes-by-hand`` names each place
left. ``drop-governed-approval-policies`` deletes the policies the profile
reader refuses and no other. What an entry leaves is still refused by that
reader, so nothing is read more openly than it was written.
"""

from __future__ import annotations

import textwrap
from pathlib import Path
from typing import Any

import pytest
import yaml

from osprey.cli.build_profile_document import (
    governed_policy_tools,
    refuse_retired_approval_policies,
    refuse_retired_write_keys,
    retired_write_answer,
)
from osprey.upgrade.stamp import DEPLOYMENT_ENTRIES
from osprey.utils.config_writer import config_update_fields
from osprey_connectors.errors import BuildProfileError
from osprey_connectors.types import tier_writes
from osprey_facility.ledger import load_entry_function
from tests.cli.test_retired_write_keys import CASES
from tests.upgrade.entry_steps import apply_step, write_files

plan_writes = load_entry_function(
    DEPLOYMENT_ENTRIES / "009-writes-enabled-to-writes" / "step.py", "plan"
)
plan_policies = load_entry_function(
    DEPLOYMENT_ENTRIES / "010-drop-governed-approval-policies" / "step.py", "plan"
)
remaining = load_entry_function(
    DEPLOYMENT_ENTRIES / "023-writes-enabled-to-writes-by-hand" / "check.py", "remaining"
)

_PREVIOUS_TIERS = sorted(
    (Path(__file__).resolve().parents[1] / "fixtures" / "previous_release_repo").glob("*/*.yml")
)


def _write(root: Path, files: dict[str, str]) -> Path:
    return write_files(root, {rel: textwrap.dedent(text) for rel, text in files.items()})


def _raw(path: Path) -> dict[str, Any]:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def _posture(config: dict[str, Any], scratch: Path) -> str:
    """The write ceiling of the render the build writes from *config*."""
    target = scratch / "render.yml"
    target.write_text("{}\n", encoding="utf-8")
    config_update_fields(target, config)
    return tier_writes(_raw(target).get("control_system"))


# ── The posture ──────────────────────────────────────────────────────────────


@pytest.mark.parametrize("flow", [False, True], ids=["block", "flow"])
@pytest.mark.parametrize(("config", "expected"), [c[1:] for c in CASES], ids=[c[0] for c in CASES])
def test_a_rewritten_document_holds_the_posture_its_retired_keys_gave(
    config: dict[str, Any], expected: str, flow: bool, tmp_path: Path
) -> None:
    text = yaml.safe_dump({"name": "x", "config": config}, default_flow_style=flow, sort_keys=False)
    root = _write(tmp_path / "repo", {"profile.yml": text})

    changed = apply_step(plan_writes, root)

    raw = _raw(root / "profile.yml")
    if changed:
        refuse_retired_write_keys(raw, "profile.yml")
        assert _posture(raw["config"], tmp_path) == expected
        assert remaining(root) == []
    else:
        # Left for a person: untouched, still refused, and each key named with the answer.
        assert (root / "profile.yml").read_text(encoding="utf-8") == text
        with pytest.raises(BuildProfileError):
            refuse_retired_write_keys(raw, "profile.yml")
        sentences = remaining(root)
        assert sentences
        assert all(f"`control_system.writes: {expected}`" in line for line in sentences)


def test_only_a_block_that_would_be_empty_leaves_a_case_of_the_table(tmp_path: Path) -> None:
    left = []
    for name, config, _expected in CASES:
        root = _write(
            tmp_path / name, {"profile.yml": yaml.safe_dump({"config": config}, sort_keys=False)}
        )
        if not plan_writes(root):
            left.append(name)
            assert any("the block it leaves empty" in line for line in remaining(root)), name
    assert left == [
        "type-true-nested",
        "flat-true-type-false-nested",
        "flat-false-type-false-nested",
        "mixed-spelling-flat-dotted-type-nested",
        "dotted-type-mapping-armed-under-flat-false",
        "dotted-type-mapping-unarmed-under-flat-false",
        "dotted-type-in-connector-value-armed",
    ]


@pytest.mark.parametrize("source", _PREVIOUS_TIERS, ids=lambda path: path.stem)
def test_a_shipped_login_file_is_rewritten_with_nothing_left(source: Path, tmp_path: Path) -> None:
    text = source.read_text(encoding="utf-8")
    answer = retired_write_answer(yaml.safe_load(text)["config"])
    root = tmp_path / "repo"
    path = root / "tiers" / source.name
    path.parent.mkdir(parents=True)
    path.write_text(text, encoding="utf-8")

    assert apply_step(plan_writes, root) == [f"tiers/{source.name}"]

    assert "writes_enabled" not in path.read_text(encoding="utf-8")
    assert _raw(path)["config"]["control_system.writes"] == answer
    assert remaining(root) == []


def test_a_login_file_that_said_false_under_an_armed_profile_says_never(tmp_path: Path) -> None:
    """Dropped instead, the login would inherit the profile's ``allowed``."""
    root = _write(
        tmp_path,
        {
            "profile.yml": "config:\n  control_system.writes_enabled: true\n",
            "tiers/readonly.yml": "config:\n  control_system.writes_enabled: false\n",
        },
    )
    apply_step(plan_writes, root)
    assert _raw(root / "profile.yml")["config"] == {"control_system.writes": "allowed"}
    assert _raw(root / "tiers/readonly.yml")["config"] == {"control_system.writes": "never"}


def test_a_silent_document_is_not_given_the_key(tmp_path: Path) -> None:
    _write(
        tmp_path,
        {
            "profile.yml": "config:\n  control_system.type: epics\n",
            "tiers/silent.yml": "name: x\n",
        },
    )
    assert plan_writes(tmp_path) == {}
    assert remaining(tmp_path) == []


@pytest.mark.parametrize(
    "roster",
    [
        "config:\n  modules.web_terminals.shared: [logbook]\n",
        "config:\n  modules:\n    web_terminals:\n      shared:\n        - name: logbook\n",
        "extends: base.yml\n",
    ],
    ids=["dotted", "nested", "from-a-base"],
)
def test_a_shared_login_is_never_whatever_it_spelled(roster: str, tmp_path: Path) -> None:
    armed = "config:\n  control_system.writes_enabled: true\n"
    root = _write(
        tmp_path,
        {
            "profile.yml": roster,
            "base.yml": "config:\n  modules.web_terminals.shared: [logbook]\n",
            "tiers/logbook.yml": armed,
            "tiers/operators.yml": armed,
        },
    )
    apply_step(plan_writes, root)
    assert _raw(root / "tiers/logbook.yml")["config"] == {"control_system.writes": "never"}
    assert _raw(root / "tiers/operators.yml")["config"] == {"control_system.writes": "allowed"}


# ── What is left ─────────────────────────────────────────────────────────────


def test_a_document_in_another_repository_or_behind_a_link_is_left_and_named(
    tmp_path: Path,
) -> None:
    armed = "config:\n  control_system.writes_enabled: true\n"
    root = _write(
        tmp_path / "repo",
        {"profile.yml": "extends: machine/base.yml\n", "machine/base.yml": armed},
    )
    (root / "machine" / ".git").mkdir()
    _write(tmp_path, {"elsewhere.yml": armed})
    (root / "tiers").mkdir()
    (root / "tiers" / "linked.yml").symlink_to(tmp_path / "elsewhere.yml")

    assert plan_writes(root) == {}

    named = remaining(root)
    assert [line.split("`")[1] for line in named] == ["tiers/linked.yml", "machine/base.yml"]


def test_a_key_reached_through_an_alias_is_left_and_named(tmp_path: Path) -> None:
    root = _write(
        tmp_path,
        {
            "profile.yml": """\
                x-machine: &machine {writes_enabled: true, timeout_s: 3.0}
                config:
                  control_system:
                    connector:
                      epics:
                        <<: *machine
                """
        },
    )
    assert plan_writes(root) == {}
    assert len(remaining(root)) == 1


@pytest.mark.parametrize("stated", ["never", "asked", "false"])
@pytest.mark.parametrize(
    "document",
    [
        """\
        x: &m {writes: STATED}
        config:
          control_system:
            <<: *m
            writes_enabled: true
        """,
        """\
        x: &m {writes: STATED}
        config:
          control_system:
            <<: *m
            connector:
              epics: {writes_enabled: true, timeout_s: 3.0}
        """,
        """\
        x: &m {control_system.writes: STATED}
        config:
          <<: *m
          control_system.writes_enabled: true
        """,
        """\
        x: &m {control_system: {writes: STATED}}
        config:
          <<: *m
          control_system.connector.epics.writes_enabled: true
        """,
    ],
    ids=["section", "section-per-type", "config-dotted", "config-nested"],
)
def test_a_ceiling_from_a_merge_key_is_never_overridden(
    document: str, stated: str, tmp_path: Path
) -> None:
    """The document states a lower ceiling than its retired keys: only a person may choose."""
    root = _write(tmp_path, {"profile.yml": document.replace("STATED", stated)})
    text = (root / "profile.yml").read_text(encoding="utf-8")
    with pytest.raises(BuildProfileError):
        refuse_retired_write_keys(_raw(root / "profile.yml"), "profile.yml")

    assert plan_writes(root) == {}

    assert (root / "profile.yml").read_text(encoding="utf-8") == text
    (sentence,) = remaining(root)
    assert "`control_system.writes` does not" in sentence
    assert "write `control_system.writes: allowed`" not in sentence


@pytest.mark.parametrize(("armed", "ceiling"), [("true", "allowed"), ("false", "never")])
def test_a_merged_ceiling_that_agrees_stays_the_only_one(
    armed: str, ceiling: str, tmp_path: Path
) -> None:
    root = _write(
        tmp_path / "repo",
        {
            "profile.yml": f"""\
                x: &m {{writes: {ceiling}}}
                config:
                  control_system:
                    <<: *m
                    writes_enabled: {armed}
                """
        },
    )
    apply_step(plan_writes, root)
    raw = _raw(root / "profile.yml")
    refuse_retired_write_keys(raw, "profile.yml")
    assert raw["config"] == {"control_system": {"writes": ceiling}}
    assert remaining(root) == []


def test_the_word_inside_a_value_is_neither_rewritten_nor_named(tmp_path: Path) -> None:
    root = _write(
        tmp_path,
        {
            "profile.yml": """\
                config:
                  agent.note: |
                    # writes_enabled: true
                    is the old spelling
                  agent.hint: "# writes_enabled"
                """
        },
    )
    assert plan_writes(root) == {}
    assert remaining(root) == []


def test_a_crlf_document_keeps_its_line_ends(tmp_path: Path) -> None:
    (tmp_path / "profile.yml").write_bytes(
        b"config:\r\n  control_system:\r\n    type: epics\r\n    connector:\r\n      va:\r\n"
        b"        writes_enabled: true\r\n        port: 1\r\n"
    )
    assert plan_writes(tmp_path) == {
        "profile.yml": b"config:\r\n  control_system:\r\n    writes: allowed\r\n"
        b"    type: epics\r\n    connector:\r\n      va:\r\n        port: 1\r\n"
    }


# ── The governed approval policies ───────────────────────────────────────────


@pytest.mark.parametrize("tool", sorted(governed_policy_tools({})))
def test_every_policy_the_profile_reader_refuses_is_dropped(tool: str, tmp_path: Path) -> None:
    kept = ("entry_create", "setup_patch", "manual_fire", "phoebus_drive", "queue_stop")
    policies = {f"approval.tools.{name}": "always" for name in (tool, *kept)}
    root = _write(
        tmp_path,
        {"tiers/operators.yml": yaml.safe_dump({"config": policies}, sort_keys=False)},
    )
    apply_step(plan_policies, root)
    raw = _raw(root / "tiers/operators.yml")
    refuse_retired_approval_policies(raw, "operators.yml")
    assert raw["config"] == {f"approval.tools.{name}": "always" for name in kept}


def test_the_tools_a_documents_own_servers_declare_are_dropped_from_it_alone(
    tmp_path: Path,
) -> None:
    policies = dict.fromkeys(("set_output", "arm", "clear_fault", "read_input", "look"), "always")
    profile = {
        "mcp_servers": {
            "plc": {
                "command": "python3",
                "writes": ["set_output"],
                "permissions": {"ask": ["mcp__plc__arm"], "allow": ["clear_fault", "read_input"]},
            },
            "viewer": {"command": "python3", "permissions": {"ask": ["look"]}},
        },
        "config": {"approval": {"tools": policies}},
    }
    login = {"config": {"approval.tools.set_output": "always"}}
    root = _write(
        tmp_path,
        {
            "profile.yml": yaml.safe_dump(profile, sort_keys=False),
            "tiers/operators.yml": yaml.safe_dump(login),
        },
    )
    assert apply_step(plan_policies, root) == ["profile.yml"]
    raw = _raw(root / "profile.yml")
    refuse_retired_approval_policies(raw, "profile.yml")
    assert raw["config"] == {"approval": {"tools": {"read_input": "always", "look": "always"}}}


@pytest.mark.parametrize(
    ("config", "after"),
    [
        ("{approval: {tools: {execute: always}}}", {}),
        (
            "{web.terminal: true, approval.tools.execute: always, approval.tools.queue_add: skip}",
            {"web.terminal": True},
        ),
        ("\n  approval:\n    tools:\n      execute: always\n", {}),
        (
            "\n  approval:\n    enabled: true\n    tools.execute: always\n",
            {"approval": {"enabled": True}},
        ),
    ],
)
def test_a_mapping_the_drop_empties_goes_too(config: str, after: dict, tmp_path: Path) -> None:
    (tmp_path / "profile.yml").write_text(f"config: {config}\n", encoding="utf-8")
    apply_step(plan_policies, tmp_path)
    assert _raw(tmp_path / "profile.yml") == {"config": after}


def test_an_edited_comment_above_a_commented_example_is_named(tmp_path: Path) -> None:
    text = (
        "config:\n"
        "  # Our simulator posture. Uncomment to arm writes here while\n"
        "  # the live machine stays read-only.\n"
        "  # control_system.connector.virtual_accelerator.writes_enabled: true\n"
        "  #\n"
        "  # control_system.connector.epics.writes_enabled: false\n"
        "  control_system.writes_enabled: false\n"
        "  # control_system.writes_enabled: true\n"
    )
    root = _write(tmp_path, {"profile.yml": text})
    apply_step(plan_writes, root)
    assert (root / "profile.yml").read_text(encoding="utf-8") == (
        "config:\n"
        "  # Our simulator posture. Uncomment to arm writes here while\n"
        "  # the live machine stays read-only.\n"
        "  # control_system.connector.virtual_accelerator.writes_enabled: true\n"
        "  #\n"
        "  # control_system.connector.epics.writes_enabled: false\n"
        "  control_system.writes: never\n"
    )
    assert remaining(root) == [
        "`profile.yml` line 4 is a commented example of the retired `writes_enabled`; delete it, "
        "and reword the comment right above it, `# the live machine stays read-only.`, for "
        "`control_system.writes` or delete that too",
        "`profile.yml` line 6 is a commented example of the retired `writes_enabled`; delete it, "
        "and reword the comment above it, `# the live machine stays read-only.`, for "
        "`control_system.writes` or delete that too",
    ]
    assert plan_writes(root) == {}


def test_a_commented_example_with_no_prose_above_it_goes(tmp_path: Path) -> None:
    text = (
        "config:\n"
        "  # control_system.connector.epics.timeout_s: 5.0\n"
        "  # control_system.connector.epics.writes_enabled: true\n"
        "  #\n"
        "  # writes_enabled: true\n"
        "  control_system.writes: never\n"
    )
    root = _write(tmp_path, {"profile.yml": text})
    apply_step(plan_writes, root)
    assert "writes_enabled" not in (root / "profile.yml").read_text(encoding="utf-8")
    assert remaining(root) == []
