"""One 2026.11 deployment, edited by hand until it holds every ported spelling.

:func:`lay` edits the unpacked ``demo-2026.11.0`` snapshot in place, the way a
facility would have: files of its own, and lines changed in the files ``osprey
init`` wrote. Afterwards every automatic and every guided entry of both ledgers
has work, except the parts of an entry that rule another one out: a ``data:``
line naming another repository, for one, leaves nothing for the regroup to move.
``stopped_servers`` is the one spelling only 2026.11.1 accepted.

:data:`ANSWERS` holds, for each guided entry, the edit its guide asks for.
"""

from __future__ import annotations

import re
import shutil
from collections.abc import Callable
from pathlib import Path

#: Every file the facility added, relative to the deployment root.
_ADDED: dict[str, str] = {
    # --- deployment root ---------------------------------------------------------
    # The same rule at the old and at the new path, with different text.
    "rules/shift-notes.md": "# Shift notes\n\nWrite one at every handover.\n",
    "agent/rules/shift-notes.md": "# Shift notes\n\nWrite one a day.\n",
    # Content of data/ no table names.
    "data/site-notes.txt": "Keys to the rack room are at the front desk.\n",
    "osprey.service": "[Service]\nExecStart=/usr/bin/true\n",
    "scripts/osprey-boot-hook.sh": "#!/bin/sh\nexec true\n",
    ".gitlab-ci.yml": (
        "job:\n  script:\n    - sh scripts/osprey-boot-hook.sh\n    - ls data/facility\n"
    ),
    "skills/diagnose/SKILL.md": (
        "---\nname: diagnose\ndescription: Find the cause of a vacuum fault.\n---\n\n"
        "Start with the vacuum interlocks.\n"
    ),
    "mcp_servers/site/__init__.py": "",
    "mcp_servers/site/__main__.py": "raise SystemExit(0)\n",
    # --- login files ---------------------------------------------------------------
    # Only at the retired path: the login moves, then its keys are rewritten.
    "personas/operator.yml": (  # retired-spelling
        "name: Operator\n"
        "config:\n"
        "  # Operators rehearse first.\n"
        "  control_system.type: virtual_accelerator\n"
        "  control_system.writes_enabled: true\n"
    ),
    # At both paths; the one the facility means still has the retired key.
    "personas/readonly.yml": (  # retired-spelling
        "name: Look only\nconfig:\n  control_system.writes_enabled: false\n"
    ),
    "profiles/night.yml": (
        "name: Night\n"
        "virtual_accelerator:\n"
        "  standin: true\n"
        "  live_standin: false\n"
        "config:\n"
        "  pv_directory:\n"
        "    alarm_state:\n"
        "      replay_file: demo:example-alarms\n"
        "  channel_directory:\n"
        "    alarm_state: {}\n"
    ),
    # --- one person's own text -------------------------------------------------------
    "users/alice.yml": "# Alice's own settings\nskills: []\n",
    "users/bob.yml": "# Bob's own settings\nskills: []\n",
    "web-terminal-context/alice.md": "Alice reads currents in milliamperes.\n",
    "web-terminal-context/bob.md": "Bob reads currents in amperes.\n",
    "web-terminal-context/bob/extra.md": "Bob reads currents in milliamperes.\n",
    # --- a render that kept its own rule files -------------------------------------------
    "build/config.yml": (
        "project_name: demo\n"
        "scaffold:\n"
        "  user_owned:\n"
        "    - rules/beam-check\n"
        "    - rules/shift-notes\n"
    ),
    "build/.osprey-manifest.json": '{"creation": {"osprey_version": "2026.11.0"}}\n',
    "build/.claude/rules/beam-check.md": "# Beam check\n\nAnnounce every dump.\n",
    "build/.claude/rules/shift-notes.md": "# Shift notes\n\nThe copy of the last build.\n",
    # --- applications ----------------------------------------------------------------
    "apps/shift-plan/app.yml": "name: shift-plan\nskills: [shift-plan]\n",
    "apps/shift-plan/skills/shift-plan/SKILL.md": (
        "---\nname: shift-plan\ndescription: Read the shift plan.\n---\n\nAsk for the week.\n"
    ),
    "apps/trim-view/app.yml": (
        "name: trim-view\n"
        "containers:\n"
        "  trim-view:\n"
        "    image: ghcr.io/example/trim-view:1.0\n"
        "    fragment: compose/trim-view/\n"
        "    health: /health\n"
        "panel:\n"
        "  id: trim-view\n"
        "  label: Trim view\n"
        "  container: trim-view\n"
        "  entry: /\n"
        "  roster_grant: {}\n"
    ),
    "apps/trim-view/compose/trim-view/docker-compose.yml.j2": (
        "services:\n  {{ service_key }}:\n    image: {{ service.image }}\n"
    ),
    "apps/orbit-bump/app.yml": "name: orbit-bump\n",
    # --- the facility tree --------------------------------------------------------------
    # At the new path beside the old one, which holds the scenario the snapshot has.
    "data/facility/simulation/scenarios/orm-dual-fault.yaml": "description: A draft.\n",
    "data/facility/simulation/behaviours.yaml": ("SR:DIAG:DCCT:01:CURRENT:RB:\n  nominal: 1.0\n"),
    "data/facility/scenarios/corrector-stuck.yaml": (
        "description: A corrector takes writes and does nothing.\n"
        "channel_faults:\n"
        "  SR:MAG:HCM:01:CURRENT:SP: stuck  # takes the write\n"
    ),
    "data/facility/scenarios/corrector-jammed.yaml": (
        "description: A word nobody ported.\nchannel_faults:\n  SR:MAG:HCM:02:CURRENT:SP: jammed\n"
    ),
    "data/facility/scenarios/long-ring.yaml": (
        "description: The ring is longer than its survey.\n"
        "faults:\n"
        "  SR:\n"
        "    lattice:\n"
        "      circumference_error: 0.0001\n"
    ),
    "data/facility/scenarios/line-server-stopped.yaml": (
        "description: One simulated server stops.\nstopped_servers: [sim-BTS]\n"
    ),
    "data/facility/scenarios/quiet-ring.yaml": (
        "description: The monitors stand still.\nstill:\n  - {model: SR, engine_role: monitor}\n"
    ),
    "data/facility/scenarios/warm-morning.yaml": "description: A warm start.\nstart: true\n",
}

#: The channel whose first value the behaviours file states under both names.
_CHANNEL_BOTH_WAYS = "BR:DIAG:BPM:01:POSITION:X"


def _swap(path: Path, old: str, new: str) -> None:
    """Replace the one place ``path`` says ``old``."""
    text = path.read_text(encoding="utf-8")
    assert text.count(old) == 1, f"{path.name} says {old!r} {text.count(old)} times"
    path.write_text(text.replace(old, new), encoding="utf-8")


def lay(repo: Path) -> None:
    """Edit the unpacked ``demo-2026.11.0`` snapshot at ``repo`` by hand."""
    for rel, text in _ADDED.items():
        path = repo / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")

    profile = repo / "profile.yml"
    _swap(
        profile,
        "  control_system.writes: asked\n",
        "  control_system.writes_enabled: true\n"
        "  control_system.connector.epics.writes_enabled: false\n"
        "  control_system.connector.virtual_accelerator.serving: served\n"
        "  control_system.write_tools: [mcp__site__push]\n"
        "  approval.tools.channel_write: always\n"
        "  web.bar_items:\n"
        "    header: [clock]\n",
    )
    _swap(
        profile,
        "    default_tier: readonly",
        "    default_persona: readonly",  # retired-spelling
    )
    _swap(
        profile,
        "        index: 0\n        tier: readwrite\n",
        "        index: 0\n        persona: operator\n",  # retired-spelling
    )
    _swap(
        profile,
        "        index: 1\n        tier: readonly\n",
        "        index: 1\n        persona: readonly\n        tier: readwrite\n",  # retired-spelling
    )
    _swap(profile, "        - type: shared\n", "        - type: apps\n")
    _swap(profile, "  - diagnose        #", "  - skills/diagnose  #")
    _swap(profile, "  - okf             #", "  - lattice\n  - okf             #")
    _swap(
        profile,
        "\nservices:\n  archive:\n",
        "\napps:\n"
        "  shift-plan:\n"
        "    shown: true\n"
        "  trim-view:\n"
        "    shown: [host, roster]\n"
        "    panel_hidden: true\n"
        "  orbit-bump:\n"
        "    shown: true\n"
        "\nmcp_servers:\n"
        "  site:\n"
        '    command: "{current_python_env}"\n'
        "    args: [-m, site]\n"
        "    env:\n"
        '      PYTHONPATH: "{project_root}/build/_mcp_servers"\n'
        "\nservices:\n  archive:\n",
    )

    _swap(
        repo / "tiers/admin.yml",
        "  control_system.writes: allowed\n",
        "  control_system.writes: allowed\n"
        "  control_system.type: epics\n"
        "  control_system.target_switch.start: va\n"
        "  control_system.target_switch.drain_timeout_s: 5\n"
        "  web.ui_mode: expert\n",
    )
    _swap(
        repo / "tiers/readwrite.yml",
        "  control_system.writes: asked\n",
        "  control_system.writes: asked\n  control_system.writes_enabled: true\n",
    )

    _swap(
        repo / "data/facility/seeds.yaml",
        f"{_CHANNEL_BOTH_WAYS}:\n  nominal: 0.0\n",
        f"{_CHANNEL_BOTH_WAYS}:\n  nominal: 0.0\n  start: 0.1\n",
    )


# --- the answers ---------------------------------------------------------------------


def _regroup_root(repo: Path) -> None:
    (repo / "rules/shift-notes.md").replace(repo / "agent/rules/shift-notes.md")
    (repo / "rules").rmdir()
    (repo / "data/site-notes.txt").replace(repo / "facility/site-notes.txt")
    shutil.rmtree(repo / "data")


def _login_at_both_paths(repo: Path) -> None:
    old = repo / "personas"  # retired-spelling
    (old / "readonly.yml").replace(repo / "tiers/readonly.yml")
    old.rmdir()


def _roster(repo: Path) -> None:
    _swap(repo / "profile.yml", "        persona: readonly\n", "")  # retired-spelling


def _writes(repo: Path) -> None:
    _swap(repo / "tiers/readwrite.yml", "  control_system.writes_enabled: true\n", "")


def _standin(repo: Path) -> None:
    _swap(repo / "profiles/night.yml", "  live_standin: false\n", "")


def _apps(repo: Path) -> None:
    _swap(
        repo / "profile.yml",
        "    panel_hidden: true\n",
        "    panel_hidden:\n      host: true\n",
    )


def _rule_files(repo: Path) -> None:
    (repo / "build/.claude/rules/shift-notes.md").unlink()


def _person_text(repo: Path) -> None:
    (repo / "agent/context/bob.md").replace(repo / "agent/context/bob/extra.md")


def _login_start(repo: Path) -> None:
    _swap(repo / "tiers/admin.yml", "  control_system.type: epics\n", "")


def _channel_directory(repo: Path) -> None:
    night = repo / "profiles/night.yml"
    _swap(night, "  channel_directory:\n    alarm_state: {}\n", "")
    _swap(night, "  pv_directory:\n", "  channel_directory:\n")


def _pipeline(repo: Path) -> None:
    pipeline = repo / ".gitlab-ci.yml"
    _swap(pipeline, "sh scripts/", "sh ops/scripts/")
    _swap(pipeline, "ls data/facility", "ls facility")


def _write_tools(repo: Path) -> None:
    profile = repo / "profile.yml"
    _swap(profile, "  control_system.write_tools: [mcp__site__push]\n", "")
    _swap(profile, "    args: [-m, site]\n", "    args: [-m, site]\n    writes: [push]\n")


def _deployment_settings(repo: Path) -> None:
    _swap(repo / "tiers/admin.yml", "  control_system.target_switch.drain_timeout_s: 5\n", "")


def _skill_name(repo: Path) -> None:
    skill = (repo / "agent/skills/diagnose").rename(repo / "agent/skills/demo-diagnose")
    _swap(skill / "SKILL.md", "name: diagnose\n", "name: demo-diagnose\n")
    _swap(
        repo / "profile.yml",
        "  - skills/diagnose  #",
        "  - skills/demo-diagnose\n  - diagnose  #",
    )


def published_passwords(repo: Path) -> None:
    """The three passwords the demo publishes on purpose go to the roster."""
    profile = repo / "profile.yml"
    for name in ("alice", "bob", "carol"):
        _swap(profile, f"    OSPREY_AUTH_PW_{name.upper()}: {name}\n", "")
        _swap(
            profile,
            f"      - name: {name}\n        index:",
            f"      - name: {name}\n        password: {name}\n        index:",
        )
    text = profile.read_text(encoding="utf-8")
    text, count = re.subn(r"(?m)^  defaults:\n(?!    )", "", text)
    assert count == 1
    profile.write_text(text, encoding="utf-8")


def _orbit_bump(repo: Path) -> None:
    shutil.rmtree(repo / "apps/orbit-bump")
    profile = repo / "profile.yml"
    text = profile.read_text(encoding="utf-8")
    text, count = re.subn(r"(?m)^  orbit-bump:\n(?:    .*\n)+", "", text)
    assert count == 1
    profile.write_text(text, encoding="utf-8")


def _app_contract(repo: Path) -> None:
    for name in ("shift-plan", "trim-view"):
        manifest = repo / "apps" / name / "app.yml"
        manifest.write_text("contract: 1\n" + manifest.read_text(encoding="utf-8"))


def _regroup_facility(repo: Path) -> None:
    old = repo / "facility/scenarios"
    (old / "orm-dual-fault.yaml").replace(
        repo / "facility/simulation/scenarios/orm-dual-fault.yaml"
    )
    old.rmdir()


def _behaviours_file(repo: Path) -> None:
    simulation = repo / "facility/simulation"
    (simulation / "seeds.yaml").replace(simulation / "behaviours.yaml")


def _behaviours_keys(repo: Path) -> None:
    _swap(
        repo / "facility/simulation/behaviours.yaml",
        f"{_CHANNEL_BOTH_WAYS}:\n  nominal: 0.0\n  start: 0.1\n",
        f"{_CHANNEL_BOTH_WAYS}:\n  start: 0.1\n",
    )


def _scenario(name: str, old: str, new: str) -> Callable[[Path], None]:
    def answer(repo: Path) -> None:
        _swap(repo / f"facility/simulation/scenarios/{name}.yaml", old, new)

    return answer


def stopped_example_line(repo: Path) -> None:
    """The scenario 2026.11.1 shipped lists the groups of the line's devices.

    The example facility states no place for them, so no place selects them.
    """
    _swap(
        repo / "facility/simulation/scenarios/line-server-stopped.yaml",
        "stopped_servers:\n- sim-LINE\n",
        "channel_faults:\n  unreachable:\n"
        + "".join(f"  - {{group: LINE/{name}}}\n" for name in ("BPM", "HCM", "VCM", "QF", "QD")),
    )


def _start_set(repo: Path) -> None:
    _swap(
        repo / "profile.yml", "rf-thermal, demo-history]", "rf-thermal, demo-history, warm-morning]"
    )
    _scenario("warm-morning", "start: true\n", "")(repo)


#: The guided entries as the report names them, in the order their stops come,
#: each with the edit its guide asks for.
ANSWERS: dict[str, Callable[[Path], None]] = {
    "004-regroup-deployment-root-by-hand": _regroup_root,
    "007-personas-dir-to-tiers-by-hand": _login_at_both_paths,  # retired-spelling
    "022-roster-keys-to-tier-by-hand": _roster,
    "023-writes-enabled-to-writes-by-hand": _writes,
    "024-live-standin-to-standin-by-hand": _standin,
    "025-app-lines-to-shown-by-hand": _apps,
    "026-rule-files-to-agent-rules-by-hand": _rule_files,
    "027-person-text-to-folder-by-hand": _person_text,
    "028-tier-type-to-start-by-hand": _login_start,
    "029-channel-directory-keys-by-hand": _channel_directory,
    "030-regroup-pipeline-and-foreign-data": _pipeline,
    "031-write-tools-to-server-writes": _write_tools,
    "032-target-switch-keys-to-profile": _deployment_settings,
    "033-rule-required-skill-rename": _skill_name,
    "034-published-password-defaults": published_passwords,
    "035-orbit-bump-app-removed": _orbit_bump,
    "036-app-contract-number": _app_contract,
    "003-regroup-facility-tree-by-hand": _regroup_facility,
    "006-behaviours-file-by-hand": _behaviours_file,
    "010-behaviours-keys-by-hand": _behaviours_keys,
    "011-channel-faults-by-word-by-hand": _scenario(
        "corrector-jammed",
        "  SR:MAG:HCM:02:CURRENT:SP: jammed\n",
        "  stuck: [SR:MAG:HCM:02:CURRENT:SP]\n",
    ),
    "012-scenario-errors-by-location": _scenario(
        "long-ring",
        "faults:\n  SR:\n    lattice:\n      circumference_error: 0.0001\n",
        "errors:\n  places:\n    SR: {circumference_error: 0.0001}\n",
    ),
    "013-stopped-servers": _scenario(
        "line-server-stopped",
        "stopped_servers: [sim-BTS]\n",
        "channel_faults:\n  unreachable:\n    - {place: BTS}\n",
    ),
    "014-scenario-selection-place-or-group": _scenario("quiet-ring", "{model: SR", "{place: SR"),
    "015-scenario-start-set": _start_set,
}
