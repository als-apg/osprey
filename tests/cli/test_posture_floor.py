"""The posture floor: the six keys a build refuses to guess at.

Two halves, and they check different things.

The **unit** half exercises :func:`~osprey.cli.build_posture_check.missing_posture_errors`
directly over hand-written rendered configs. It is where the conditional rules
live: which keys a controls-less deployment is asked for, which a profile that
never selected the approval hook is asked for, and what counts as "stated".

The **CLI** half runs the real ``osprey init`` + ``osprey build``, because the
floor is only worth anything if it is wired into the gate a build actually
passes through. The builds pass ``--skip-deps``: the gate reads the rendered
config, which the project venv does not change, and the venv install has its
own tests. Each preset is built once and cached for the
module; the refusals then take one built hello-world repo, delete a single
required line from its ``profile.yml``, and rebuild — so the assertion is on the
message the CLI prints, not on a function called in isolation.

Running it::

    uv run --extra dev pytest tests/cli/test_posture_floor.py -q

The CLI half is marked ``slow``. Each build is seconds, not minutes: the
presets that carry a virtual accelerator do the most work, and every cell is
built at most once per module.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest
import yaml

from osprey.cli.build_posture_check import (
    APPROVAL_HOOK,
    GUARDED_TOOLS,
    PROFILE_FILENAME,
    REQUIRED_ALWAYS,
    REQUIRED_WITH_APPROVAL_HOOK,
    REQUIRED_WITH_CONTROLS,
    STAGE1_TOOLS,
    approval_enabled_fault,
    ask_capable,
    check_approval_enabled,
    check_approval_hook_selected,
    effective_policy,
    missing_posture_errors,
)
from osprey_facility.errors import FacilityBuildError
from tests.cli._lifecycle_build import rendered_config

#: The presets the feature converts, and the ones the floor has to leave alone.
PRESETS: tuple[str, ...] = (
    "hello-world",
    "demo",
)

#: Deployment directory name for every built cell. Becomes ``project_name``.
PROJECT_NAME = "osprey-posture"

#: The complete key set the floor can require, in the order it reports them.
#: The config-key manifest's ``required`` column is a superset of this set;
#: these six are the ones the build gate itself enforces, and a change here
#: without a matching change there would leave the two disagreeing about what
#: a deployment must state.
FLOOR_KEYS: tuple[str, ...] = tuple(
    key for key, _ in (*REQUIRED_WITH_CONTROLS, *REQUIRED_WITH_APPROVAL_HOOK, *REQUIRED_ALWAYS)
)


# ─────────────────────────────────────────────────────────────────────────────
# Rendered-config fakes for the unit half
# ─────────────────────────────────────────────────────────────────────────────


def _rendered(**overrides: Any) -> dict[str, Any]:
    """A rendered config that states every floor key, with *overrides* applied.

    The baseline says yes to everything, so a test that removes one key is
    testing exactly that key. ``claude_code.servers`` is left unset, which is
    the shape of a render that never overrode the registry: the controls server
    is on by its own default.

    Args:
        overrides: Top-level sections to replace wholesale.

    Returns:
        A fresh mapping in the shape ``yaml.safe_load`` produces.
    """
    document: dict[str, Any] = {
        "control_system": {
            "type": "virtual_accelerator",
            "connector": {"virtual_accelerator": {"serving": "in_process"}},
        },
        "archiver": {"type": "mock_archiver"},
        "approval": {"enabled": True, "default_policy": "always"},
        "claude_code": {},
        "hooks": {"debug": False},
    }
    document.update(overrides)
    return document


def _named_keys(errors: list[str]) -> list[str]:
    """The dotted key each refusal line opens with.

    Args:
        errors: Lines from :func:`missing_posture_errors`.

    Returns:
        One key per line, in the order the lines came.
    """
    return [line.split(" ", 1)[0] for line in errors]


# ─────────────────────────────────────────────────────────────────────────────
# The floor's key set
# ─────────────────────────────────────────────────────────────────────────────


class TestFloorKeySet:
    """What the floor can ask for, and nothing else."""

    def test_the_floor_is_exactly_five_keys(self) -> None:
        """The set is pinned: these five are the ones the build gate enforces,

        out of the larger ``required`` set the manifest marks.
        """
        assert FLOOR_KEYS == (
            "control_system.type",
            "archiver.type",
            "approval.enabled",
            "approval.default_policy",
            "hooks.debug",
        )

    def test_a_render_that_states_everything_is_not_refused(self) -> None:
        """The floor is a gate, so a complete render passes it silently."""
        assert missing_posture_errors(_rendered(), [APPROVAL_HOOK]) == []

    def test_every_refusal_names_its_key_and_the_file_to_edit(self) -> None:
        """A line an operator can act on: the dotted key, then ``profile.yml``."""
        errors = missing_posture_errors({}, [APPROVAL_HOOK])
        assert _named_keys(errors) == list(FLOOR_KEYS)
        for key, line in zip(FLOOR_KEYS, errors, strict=True):
            assert line.startswith(f"{key} ")
            assert PROFILE_FILENAME in line
            assert f"config: {key}:" in line


# ─────────────────────────────────────────────────────────────────────────────
# What makes a key required
# ─────────────────────────────────────────────────────────────────────────────


class TestControlsGate:
    """``control_system.type`` and ``archiver.type`` follow the controls server."""

    def test_controls_on_by_registry_default_requires_both(self) -> None:
        """A render that says nothing about servers still runs the controls one."""
        errors = missing_posture_errors(_rendered(control_system={}, archiver={}), [APPROVAL_HOOK])
        assert _named_keys(errors) == ["control_system.type", "archiver.type"]

    def test_controls_switched_off_requires_neither(self) -> None:
        """A deployment with no controls server has no type to state."""
        rendered = _rendered(
            control_system={},
            archiver={},
            claude_code={"servers": {"controls": {"enabled": False}}},
        )
        assert missing_posture_errors(rendered, [APPROVAL_HOOK]) == []

    def test_controls_switched_on_explicitly_requires_both(self) -> None:
        """An explicit ``enabled: true`` is read the same as the default."""
        rendered = _rendered(
            control_system={},
            archiver={},
            claude_code={"servers": {"controls": {"enabled": True}}},
        )
        assert _named_keys(missing_posture_errors(rendered, [])) == [
            "control_system.type",
            "archiver.type",
        ]


class TestApprovalHookGate:
    """The approval pair follows the profile's hook selection, not the render."""

    def test_hook_selected_requires_both_leaves(self) -> None:
        assert _named_keys(missing_posture_errors(_rendered(approval={}), [APPROVAL_HOOK])) == [
            "approval.enabled",
            "approval.default_policy",
        ]

    def test_hook_not_selected_requires_neither(self) -> None:
        """A profile with no approval hook has no approval posture to state."""
        assert missing_posture_errors(_rendered(approval={}), ["error-guidance", "limits"]) == []

    def test_one_leaf_stated_still_names_the_other(self) -> None:
        """Half an answer is not one: the missing leaf is named on its own."""
        rendered = _rendered(approval={"enabled": True})
        assert _named_keys(missing_posture_errors(rendered, [APPROVAL_HOOK])) == [
            "approval.default_policy"
        ]


class TestUnconditionalKeys:
    """Hook debugging is asked of every deployment."""

    def test_required_with_no_controls_and_no_approval_hook(self) -> None:
        rendered = {"claude_code": {"servers": {"controls": {"enabled": False}}}}
        assert _named_keys(missing_posture_errors(rendered, [])) == ["hooks.debug"]

    def test_false_is_an_answer(self) -> None:
        """The floor asks to be told, not to be told ``true``."""
        rendered = _rendered(
            claude_code={"servers": {"controls": {"enabled": False}}},
            hooks={"debug": False},
        )
        assert missing_posture_errors(rendered, [APPROVAL_HOOK]) == []


class TestWhatCountsAsStated:
    """Silence has more than one spelling, and they all read as silence."""

    @pytest.mark.parametrize(
        ("hooks_section", "why"),
        [
            ({}, "the block exists but carries no leaf"),
            ({"debug": None}, "the leaf exists but carries no value"),
            (None, "the block itself is null"),
            ("yes", "the block is not a mapping at all"),
        ],
    )
    def test_hooks_debug_unstated(self, hooks_section: Any, why: str) -> None:
        errors = missing_posture_errors(_rendered(hooks=hooks_section), [])
        assert _named_keys(errors) == ["hooks.debug"], why

    def test_a_nested_key_is_read_through_its_parents(self) -> None:
        """``hooks.debug`` needs its parent block, not just a leaf of that name."""
        rendered = _rendered()
        del rendered["hooks"]
        rendered["debug"] = False
        assert _named_keys(missing_posture_errors(rendered, [])) == ["hooks.debug"]

    @pytest.mark.parametrize("blank", ["", "   "])
    def test_a_blank_string_leaf_is_unstated(self, blank: str) -> None:
        """An emptied-but-quoted value is the same silence as a missing one."""
        rendered = _rendered(control_system={"type": blank})
        assert "control_system.type" in _named_keys(missing_posture_errors(rendered, []))


# ─────────────────────────────────────────────────────────────────────────────
# The guarded tools' approval policies
# ─────────────────────────────────────────────────────────────────────────────


def _approval(**tools: str) -> dict[str, Any]:
    """An ``approval`` section prompting for writes, with per-tool *tools*."""
    return {
        "enabled": True,
        "default_policy": "always",
        "tools": {"channel_write": "always", **tools},
    }


class TestEffectivePolicy:
    """A tool's own entry, else the deployment's default."""

    def test_the_guarded_tools(self) -> None:
        assert GUARDED_TOOLS == ("execute", "execute_file", "pyaml_measure", "pyaml_apply")

    def test_the_stage1_tools(self) -> None:
        assert STAGE1_TOOLS == ("channel_write", "queue_start", "queue_add", "phoebus_drive")

    def test_a_tool_entry_wins_over_the_default(self) -> None:
        rendered = _rendered(approval=_approval(execute="selective"))
        assert effective_policy(rendered, "execute") == "selective"

    def test_an_unlisted_tool_takes_the_default(self) -> None:
        rendered = _rendered(approval={**_approval(), "default_policy": "skip"})
        assert effective_policy(rendered, "pyaml_measure") == "skip"


class TestAskCapable:
    """Whether a policy-keeping tool's call is put to a human, read from the render alone.

    Governed tools ask whatever ``approval.*`` says; that half is in
    ``test_governed_tools.py``. ``phoebus_drive`` stands in for the tools that
    keep their policy.
    """

    def test_enabled_and_a_prompting_policy_is_ask_capable(self) -> None:
        assert ask_capable(_rendered(approval=_approval()), "phoebus_drive")

    def test_approval_disabled_is_not_ask_capable(self) -> None:
        rendered = _rendered(approval={**_approval(), "enabled": False})
        assert not ask_capable(rendered, "phoebus_drive")

    def test_a_refuse_policy_is_ask_capable(self) -> None:
        # Fail-closed: a refused call the hook should have denied still finds
        # no approval record at run time, so the server refuses it too.
        rendered = _rendered(approval=_approval(phoebus_drive="refuse"))
        assert ask_capable(rendered, "phoebus_drive")

    def test_a_skip_policy_is_not_ask_capable(self) -> None:
        rendered = _rendered(approval=_approval(phoebus_drive="skip"))
        assert not ask_capable(rendered, "phoebus_drive")

    def test_a_selective_policy_is_ask_capable(self) -> None:
        rendered = _rendered(approval=_approval(phoebus_drive="selective"))
        assert ask_capable(rendered, "phoebus_drive")

    def test_an_absent_approval_block_asks(self) -> None:
        """The hook reads an unstated switch as on and an unstated policy as ``always``."""
        rendered = _rendered()
        del rendered["approval"]
        assert ask_capable(rendered, "phoebus_drive")

    @pytest.mark.parametrize("enabled", [None, "", 0, "false", "no", 1])
    def test_a_non_bool_switch_is_not_ask_capable(self, enabled: Any) -> None:
        """A switch that is not true or false asks nobody; the hook and executor refuse it."""
        rendered = _rendered(approval={**_approval(), "enabled": enabled})
        assert ask_capable(rendered, "phoebus_drive") is False

    @pytest.mark.parametrize("section", [None, "disabled"], ids=["bare", "string"])
    def test_a_section_that_is_not_a_mapping_is_not_ask_capable(self, section: Any) -> None:
        assert ask_capable(_rendered(approval=section), "phoebus_drive") is False


class TestApprovalEnabled:
    """The approval switch is true, false or unstated; any other value stops the build."""

    @pytest.mark.parametrize("enabled", [True, False])
    def test_a_bool_passes(self, enabled: bool) -> None:
        check_approval_enabled(_rendered(approval={**_approval(), "enabled": enabled}))

    def test_an_unstated_switch_passes(self) -> None:
        approval = _approval()
        del approval["enabled"]
        check_approval_enabled(_rendered(approval=approval))
        rendered = _rendered()
        del rendered["approval"]
        check_approval_enabled(rendered)

    @pytest.mark.parametrize("enabled", [None, "", "false", "true", 0, 1])
    def test_any_other_value_stops_naming_the_key(self, enabled: Any) -> None:
        rendered = _rendered(approval={**_approval(), "enabled": enabled})
        with pytest.raises(FacilityBuildError) as stop:
            check_approval_enabled(rendered)
        assert stop.value.kind == "profile-invalid"
        assert stop.value.record_id == "approval.enabled"
        message = stop.value.format_message()
        assert "profile.yml" in message
        assert "set approval.enabled to true or false" in message

    @pytest.mark.parametrize("enabled", [None, "", "false", "true", 0, 1])
    def test_the_fault_sentence(self, enabled: Any) -> None:
        rendered = _rendered(approval={**_approval(), "enabled": enabled})
        assert approval_enabled_fault(rendered) == (
            f"approval.enabled is {enabled!r}, not true or false; "
            "set approval.enabled to true or false in profile.yml and rebuild"
        )

    @pytest.mark.parametrize("enabled", [True, False])
    def test_a_bool_switch_has_no_fault(self, enabled: bool) -> None:
        assert (
            approval_enabled_fault(_rendered(approval={**_approval(), "enabled": enabled})) is None
        )

    def test_an_unstated_switch_has_no_fault(self) -> None:
        approval = _approval()
        del approval["enabled"]
        assert approval_enabled_fault(_rendered(approval=approval)) is None
        rendered = _rendered()
        del rendered["approval"]
        assert approval_enabled_fault(rendered) is None

    @pytest.mark.parametrize("section", [None, "false", ["enabled"]])
    def test_a_section_that_is_not_a_mapping_is_a_fault(self, section: Any) -> None:
        """A bare ``approval:`` line reads as ``None``, never as an unstated switch."""
        assert approval_enabled_fault(_rendered(approval=section)) == (
            f"approval is {section!r}, not a mapping; "
            "set approval.enabled to true or false in profile.yml and rebuild"
        )


#: No server that serves a governed tool, on top of the registry defaults, so a
#: test of a policy-keeping tool is not answered by a governed one first.
_NO_GOVERNED_SERVERS: dict[str, dict[str, bool]] = {
    "controls": {"enabled": False},
    "python": {"enabled": False},
}


class TestApprovalHookSelected:
    """A render that puts a tool to a human selects the hook that asks.

    The governed half, facility tools included, is in ``test_governed_tools.py``.
    """

    def test_the_hook_selected_passes(self) -> None:
        check_approval_hook_selected(_rendered(approval=_approval()), [APPROVAL_HOOK])

    def test_approval_disabled_without_the_hook_stops(self) -> None:
        """``approval.*`` has no say over a governed tool, so off is no way out."""
        rendered = _rendered(approval={**_approval(), "enabled": False})
        with pytest.raises(FacilityBuildError) as stop:
            check_approval_hook_selected(rendered, ["error-guidance"])
        assert "governed tool `execute`" in stop.value.format_message()

    def test_approval_disabled_with_no_governed_tool_served_passes(self) -> None:
        rendered = _rendered(
            approval={**_approval(), "enabled": False},
            claude_code={"servers": _NO_GOVERNED_SERVERS},
        )
        check_approval_hook_selected(rendered, ["error-guidance"])

    def test_every_guarded_tool_skipped_without_the_hook_stops(self) -> None:
        """A ``skip`` policy on a governed tool is no way out either."""
        rendered = _rendered(
            approval=_approval(
                channel_write="skip",
                execute="skip",
                execute_file="skip",
                pyaml_measure="skip",
                pyaml_apply="skip",
            )
        )
        with pytest.raises(FacilityBuildError):
            check_approval_hook_selected(rendered, ["error-guidance"])

    def test_every_tool_skipped_with_no_governed_tool_served_passes(self) -> None:
        skipped = dict.fromkeys((*GUARDED_TOOLS, *STAGE1_TOOLS), "skip")
        rendered = _rendered(
            approval=_approval(**skipped), claude_code={"servers": _NO_GOVERNED_SERVERS}
        )
        check_approval_hook_selected(rendered, ["error-guidance"])

    def test_an_asking_tool_without_the_hook_stops(self) -> None:
        rendered = _rendered(approval=_approval(execute="selective"))
        with pytest.raises(FacilityBuildError) as stop:
            check_approval_hook_selected(rendered, ["error-guidance"])
        assert stop.value.kind == "profile-invalid"
        assert stop.value.record_id == "approval.enabled"
        message = stop.value.format_message()
        assert "governed tool `execute` is put to a human by the write switch" in message
        assert "add `approval` to `hooks:` in profile.yml" in message
        assert "approval.enabled: false" not in message

    @pytest.mark.parametrize(
        ("server", "named"),
        [("controls", "channel_write"), ("bluesky", "queue_start")],
    )
    def test_a_governed_stage1_tool_on_an_enabled_server_stops(
        self, server: str, named: str
    ) -> None:
        skipped = dict.fromkeys((*GUARDED_TOOLS, *STAGE1_TOOLS), "skip")
        rendered = _rendered(
            approval=_approval(**skipped),
            claude_code={"servers": {**_NO_GOVERNED_SERVERS, server: {"enabled": True}}},
        )
        with pytest.raises(FacilityBuildError) as stop:
            check_approval_hook_selected(rendered, ["error-guidance"])
        assert f"governed tool `{named}` is put to a human by the write switch" in (
            stop.value.format_message()
        )
        check_approval_hook_selected(rendered, [APPROVAL_HOOK])

    def test_an_asking_policy_tool_on_an_enabled_server_stops(self) -> None:
        skipped = dict.fromkeys((*GUARDED_TOOLS, *STAGE1_TOOLS), "skip")
        rendered = _rendered(
            approval=_approval(**{**skipped, "phoebus_drive": "always"}),
            claude_code={"servers": {**_NO_GOVERNED_SERVERS, "phoebus": {"enabled": True}}},
        )
        with pytest.raises(FacilityBuildError) as stop:
            check_approval_hook_selected(rendered, ["error-guidance"])
        assert (
            "guarded tool `phoebus_drive` is put to a human under `approval.tools.phoebus_drive`"
        ) in stop.value.format_message()
        check_approval_hook_selected(rendered, [APPROVAL_HOOK])

    def test_a_refused_tool_on_an_enabled_server_stops_and_says_refused(self) -> None:
        skipped = dict.fromkeys((*GUARDED_TOOLS, *STAGE1_TOOLS), "skip")
        rendered = _rendered(
            approval=_approval(**{**skipped, "phoebus_drive": "refuse"}),
            claude_code={"servers": {**_NO_GOVERNED_SERVERS, "phoebus": {"enabled": True}}},
        )
        with pytest.raises(FacilityBuildError) as stop:
            check_approval_hook_selected(rendered, ["error-guidance"])
        assert (
            "guarded tool `phoebus_drive` is refused under `approval.tools.phoebus_drive`"
        ) in stop.value.format_message()

    @pytest.mark.parametrize(
        ("tool", "server"),
        [
            ("channel_write", "controls"),
            ("queue_start", "bluesky"),
            ("queue_add", "bluesky"),
            ("phoebus_drive", "phoebus"),
        ],
    )
    def test_an_asking_stage1_tool_on_a_disabled_server_passes(
        self, tool: str, server: str
    ) -> None:
        skipped = dict.fromkeys((*GUARDED_TOOLS, *STAGE1_TOOLS), "skip")
        rendered = _rendered(
            approval=_approval(**{**skipped, tool: "always"}),
            claude_code={"servers": {**_NO_GOVERNED_SERVERS, server: {"enabled": False}}},
        )
        check_approval_hook_selected(rendered, ["error-guidance"])

    def test_a_guarded_tool_is_named_before_a_stage1_tool(self) -> None:
        rendered = _rendered(approval=_approval(execute="always"))
        with pytest.raises(FacilityBuildError) as stop:
            check_approval_hook_selected(rendered, [])
        assert "governed tool `execute`" in stop.value.format_message()

    def test_an_unserved_guarded_tool_still_stops_by_its_policy(self) -> None:
        """Off the governed set a guarded tool is read as before, served or not."""
        rendered = _rendered(claude_code={"servers": _NO_GOVERNED_SERVERS})
        del rendered["approval"]
        with pytest.raises(FacilityBuildError) as stop:
            check_approval_hook_selected(rendered, [])
        assert "under `approval.default_policy`" in stop.value.format_message()


# ─────────────────────────────────────────────────────────────────────────────
# The CLI half
# ─────────────────────────────────────────────────────────────────────────────


def _run_cli(
    args: list[str], cwd: Path, env: Mapping[str, str] | None = None
) -> subprocess.CompletedProcess[str]:
    """Run one ``osprey`` command under the running interpreter.

    Invoked as ``[sys.executable, "-m", "osprey", …]`` rather than a bare
    ``osprey``: PATH may resolve to a different install whose presets diverge
    from the tree under test.

    Args:
        args: Arguments after ``osprey``.
        cwd: Working directory for the command.
        env: Additions to the environment the command runs under.

    The run is waited on until the command exits, with no wall-clock budget: a
    whole ``init`` or ``build`` ends on its own however slowly a loaded host runs
    it, and the per-test timeout is the hang breaker.

    Returns:
        The completed process, output captured, a non-zero exit not raised.
    """
    return subprocess.run(
        [sys.executable, "-m", "osprey", *args],
        cwd=cwd,
        env={**os.environ, **(env or {})},
        capture_output=True,
        text=True,
        check=False,
    )


def _output(result: subprocess.CompletedProcess[str]) -> str:
    """Everything a CLI run wrote, for an assertion or a failure message."""
    return f"{result.stdout}\n{result.stderr}"


@pytest.fixture(scope="module")
def built_preset(tmp_path_factory: pytest.TempPathFactory) -> Any:
    """Build a preset once per module and hand back its repo.

    Args:
        tmp_path_factory: Pytest's session-scoped directory factory.

    Returns:
        A callable taking a preset name and returning the built repo directory.
        Each preset is initialised and built at most once; a failure of either
        verb fails the calling test with the CLI's own output.
    """
    built: dict[str, Path] = {}
    # Made now, not on the first build, so it goes when the module ends.
    root = tmp_path_factory.mktemp("posture")

    def _build(preset: str) -> Path:
        if preset in built:
            return built[preset]
        workspace = root / preset
        workspace.mkdir()
        init = _run_cli(["init", PROJECT_NAME, "--preset", preset, "--no-git"], workspace)
        assert init.returncode == 0, f"osprey init {preset} failed:\n{_output(init)}"
        repo = workspace / PROJECT_NAME
        build = _run_cli(["build", "--skip-deps"], repo)
        assert build.returncode == 0, f"osprey build ({preset}) failed:\n{_output(build)}"
        built[preset] = repo
        return repo

    return _build


@pytest.mark.slow
@pytest.mark.parametrize("preset", PRESETS)
def test_each_preset_builds_green(preset: str, built_preset: Any) -> None:
    """Every shipped preset already states the posture its surfaces read.

    The floor is a gate over keys the presets carry, so this is the assertion
    that adding it regressed nothing: ``osprey init`` then ``osprey build``,
    end to end, with no ``--set`` and no edit. The fixture fails with the CLI's
    own output if either verb refuses.
    """
    repo = built_preset(preset)
    rendered = rendered_config(repo)
    assert missing_posture_errors(rendered, _selected_hooks(repo)) == []


def _selected_hooks(repo: Path) -> list[str]:
    """The ``hooks:`` list a built repo's profile selects.

    Read from the emitted profile rather than the preset, because the profile
    is what the build resolves; a render's selection is merged into it before
    the gate sees it.

    Args:
        repo: A built deployment repo.

    Returns:
        The hook names, or an empty list when the profile selects none.
    """
    profile = yaml.safe_load((repo / PROFILE_FILENAME).read_text()) or {}
    return list(profile.get("hooks") or [])


@pytest.mark.slow
@pytest.mark.parametrize("key", FLOOR_KEYS)
def test_removing_a_required_key_is_refused_naming_it(
    key: str, built_preset: Any, tmp_path: Path
) -> None:
    """A built repo, one line deleted from its profile, refuses to rebuild.

    hello-world is the base because it is the only preset whose surfaces read
    all six: it runs the controls server and selects the approval hook. The
    edit is the deletion of exactly one dotted ``config:`` line, which is what
    an operator trimming a profile does, and the rebuild has to name that key
    and the file it belongs in. The refusal comes before any install, so the
    rebuild installs nothing.
    """
    source = built_preset("hello-world")
    repo = tmp_path / PROJECT_NAME
    shutil.copytree(source, repo)

    profile = repo / PROFILE_FILENAME
    lines = profile.read_text().splitlines(keepends=True)
    kept = [line for line in lines if not line.startswith(f"  {key}:")]
    assert len(kept) == len(lines) - 1, f"expected exactly one `  {key}:` line in {profile}"
    profile.write_text("".join(kept))

    result = _run_cli(["build", "--skip-deps"], repo)
    output = _output(result)
    assert result.returncode != 0, f"build should have refused a profile with no {key}:\n{output}"
    assert f"{key} is not stated" in output
    assert PROFILE_FILENAME in output
