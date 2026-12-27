"""One 2026.11 deployment, edited by hand to give the shipped entries work.

:func:`lay` edits the unpacked ``demo-2026.11.0`` snapshot in place, the way a
facility would have: files of its own, and lines changed in the files ``osprey
init`` wrote. Afterwards every guided entry of both ledgers has work, and every
automatic one but the three that other edits rule out: the behaviours file, which
stands at both its paths, the untouched block of ``amsc-i2``, which this
deployment uses, and the endings of the health channels, which two files state
together. An entry can hold more spellings than this deployment does; the
examples in its folder show each. ``stopped_servers`` and a second address under
``also`` are the two spellings only 2026.11.1 accepted.

A host may build ``profile.yml`` alone or with one overlay of ``profiles/``.
Alone it runs the simulator in its container; ``laptop`` runs it in process, and
``control-room`` points the plan lane at the facility's own machine and pulls the
images of the web terminals.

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
        "exclude:\n"
        "  skills: [demo-ui]\n"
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
    # Runs the simulator without containers.
    "profiles/laptop.yml": (
        "name: Laptop\n"
        "config:\n"
        "  control_system.connector.virtual_accelerator.serving: in_process\n"
        "  pv_directory:\n"
        "    display:\n"
        '      ioc_health_suffixes: {uptime: ":UP"}\n'
    ),
    # Runs plans on the facility's own machine.
    "profiles/control-room.yml": (
        "name: Control room\n"
        "virtual_accelerator: null\n"
        "config:\n"
        "  control_system.type: epics\n"
        "  services.bluesky.env: [EPICS_CA_NAME_SERVERS]\n"
        "  modules.web_terminals.image_source: registry\n"
    ),
    # A plan that moves a channel and says it writes nothing.
    "plans/nudge.py": (
        '"""Moves one corrector to a value."""\n\n'
        "import bluesky.plan_stubs as bps\n"
        "from pydantic import BaseModel\n\n"
        "from osprey.services.bluesky_bridge.plan_fields import MovableChannel\n\n"
        "PLAN_METADATA = {\n"
        '    "name": "nudge",\n'
        '    "description": "Move one corrector to a value.",\n'
        '    "writes": False,\n'
        "}\n\n\n"
        "class PARAMS(BaseModel):\n"
        "    corrector: MovableChannel\n"
        "    value: float\n\n\n"
        "def build_plan(devices, params):\n"
        "    yield from bps.open_run()\n"
        "    yield from bps.mv(devices[params.corrector], params.value)\n"
        "    yield from bps.close_run()\n"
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
    "data/facility/scenarios/pump-trip.yaml": (
        "description: An ion pump trips.\n"
        # limits.yaml locks this setpoint.
        "faults:\n  SR:\n    SR:VAC:ION-PUMP:01:VOLTAGE:SP: 0.0\n"
    ),
    "data/facility/scenarios/line-server-stopped.yaml": (
        "description: One simulated server stops.\n"
        # Unreachable and stuck at once, which only a person can put right.
        "stopped_servers: [sim-BTS]\nchannel_faults:\n  BTS:MAG:HCM:01:CURRENT:SP: stuck\n"
    ),
    "data/facility/scenarios/quiet-ring.yaml": (
        "description: The horizontal plane stands still.\nstart: false\n"
        "still:\n  - {model: SR, plane: x}\n"
    ),
    "data/facility/scenarios/warm-morning.yaml": "description: A warm start.\nstart: true\n",
}

#: The channel whose first value the behaviours file states under both names.
_CHANNEL_BOTH_WAYS = "BR:DIAG:BPM:01:POSITION:X"

#: The login ``profile.yml`` takes out of the shared ones and gives to a person.
#: It hides the application :data:`HIDDEN_APP`.
EXCLUDED_LOGIN = "channel-finder"
HIDDEN_APP = "shift-plan"

#: A channel a model computes, and the behaviour that gives it a value as well.
_WIRED_CHANNEL = "SR:DIAG:BPM:02:POSITION:X"
_CORRECTOR_SHARE = "  linear: {SR:MAG:HCM:01:CURRENT:RB: 0.02}\n"

#: The setpoint that sets one quantity together with ``SR:MAG:QF:01:CURRENT:SP``.
TRIM_SUPPLY = "SR:MAG:QF:01:TRIM:SP"

#: The sum signal of one monitor over the turns of a turn-by-turn measurement.
TURN_SUM = "SR:DIAG:BPM:01:TBT:SUM"

#: A readback in the rack room that shows the current of ``SR:MAG:QF:02:CURRENT:SP``
#: and states half its weight.
SHUNT = "SR:MAG:QF:02:CURRENT:SHUNT"
_QF02_GRADIENT = """\
    engine:
      attribute: PolynomB
      index: 1
    calibration:
      curve:
        linear:
          gain: 0.005942244485748658
          offset: 0.0
      energy_scaling: brho
"""

#: The second address of a corrector's readback.
_RACK = "SR:MAG:HCM:07:CURRENT:RACK"

#: A text channel, and a first text longer than an EPICS string.
_MESSAGE = "SR:OPS:MESSAGE"
_MESSAGE_TEXT = "User beam at 500 mA, top-up every 30 seconds"

#: What both supplies set.
_QF01_GRADIENT = """\
    element: QF01
    engine:
      attribute: PolynomB
      index: 1
    calibration:
      curve:
        linear:
          gain: 0.006006155556990854
          offset: 0.0
      energy_scaling: brho
"""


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
        "  # As slow as the machine.\n"
        "  control_system.connector.virtual_accelerator.response_delay_ms: 25\n"
        "  control_system.connector.live_standin.response_delay_ms: 25\n"
        "  control_system.write_tools: [mcp__site__push]\n"
        "  approval.tools.channel_write: always\n"
        "  # The Phoebus console of the control room.\n"
        "  claude_code.servers.phoebus.enabled: true\n"
        "  phoebus.port: 7979\n"
        "  approval.tools.phoebus_open_panel: always\n"
        "  web.bar_items:\n"
        "    header: [clock]\n"
        "  # Every login gets the shell, the one of the dispatched runs too.\n"
        "  web.terminal: true\n"
        '  images.tag: "2026.11"\n'
        "  registry.url: registry.example.org/demo\n",
    )
    _swap(
        profile,
        "      replay_file: demo:example-alarms\n",
        "      replay_file: demo:example-alarms\n"
        "    display:\n"
        '      ioc_health_suffixes: {heartbeat: ":HB"}\n',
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
    # An exclusion reaches the list of shared logins only under its own dotted key.
    shared = (
        "    shared:\n"
        "      - logbook          # Logbook Research: search and synthesise the logbook\n"
        "      - knowledge        # Facility Knowledge: how the machine is built\n"
        "      - channel-finder   # Channel Finder: channel addresses from the hierarchy\n"
    )
    _swap(
        profile,
        shared,
        "  modules.web_terminals.shared:\n    - logbook\n    - knowledge\n    - channel-finder\n",
    )
    _swap(
        profile,
        "\nservices:\n  archive:\n",
        "\nexclude:\n"
        "  config:\n"
        f"    modules.web_terminals.shared: [{EXCLUDED_LOGIN}]\n"
        "\nservices:\n  archive:\n",
    )
    _swap(
        profile,
        '        display_name: "Deployment Admin (Carol)"\n',
        '        display_name: "Deployment Admin (Carol)"\n'
        f"      - name: dana\n        index: 3\n        tier: {EXCLUDED_LOGIN}\n",
    )
    _swap(
        repo / f"tiers/{EXCLUDED_LOGIN}.yml",
        "\nprovenance:\n",
        f"\napps:\n  {HIDDEN_APP}:\n    shown: false\n\nprovenance:\n",
    )
    _swap(profile, "\nprovider: anthropic\n", "\nprovider: amsc-i2\nmodel: claude-sonnet\n")
    _swap(
        profile,
        "  tiled_enabled: true      # also runs the Tiled data catalog\n",
        "  tiled_enabled: true      # also runs the Tiled data catalog\n"
        "  live_max_rows_per_run: 50000\n"
        "  plan_dir: plans\n",
    )
    _swap(profile, "        - type: shared\n", "        - type: apps\n")
    _swap(profile, "  - diagnose        #", "  - skills/diagnose  #")
    _swap(profile, "  - okf             #", "  - lattice\n  - okf             #")
    _swap(
        profile,
        "\nservices:\n  archive:\n",
        "\napps:\n"
        f"  {HIDDEN_APP}:\n"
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
    _swap(
        repo / "data/facility/seeds.yaml",
        f"{_WIRED_CHANNEL}:\n",
        f"{_WIRED_CHANNEL}:\n{_CORRECTOR_SHARE}",
    )
    # An earlier import created the file.
    _swap(
        repo / "data/facility/limits.yaml",
        "# Bundled with OSPREY: the example facility. Delete this line to make the file yours.\n",
        "# Seeded once by the mml import; edit this file by hand.\n",
    )
    # A trim supply on a magnet that has a main supply.
    _swap(
        repo / "data/facility/records/channels.yaml",
        "- id: SR:MAG:QF:01:CURRENT:SP\n",
        f"- id: {TRIM_SUPPLY}\n"
        "  role: setpoint\n"
        "  'on':\n"
        "    device: SR/QF01\n"
        "  unit: A\n"
        "  description: Trim supply of quadrupole QF01.\n"
        "- id: SR:MAG:QF:01:CURRENT:SP\n",
    )
    models = repo / "data/facility/models.yaml"
    main = f"  - address: SR:MAG:QF:01:CURRENT:SP\n{_QF01_GRADIENT}"
    _swap(models, main, f"{main}  - address: {TRIM_SUPPLY}\n{_QF01_GRADIENT}")
    _lay_channels_of_the_models(repo)


def _lay_channels_of_the_models(repo: Path) -> None:
    """A turn-by-turn signal, a readback elsewhere, a second address and a text channel."""
    models = repo / "data/facility/models.yaml"
    head = "  deck: decks/SR.json\n  settings:\n    pyat:\n      solve: periodic\n"
    _swap(
        models,
        f"{head}  wiring:\n",
        f"{head}      turn_by_turn: {{injection_element: INJ}}\n"
        "  wiring:\n"
        f"  - address: {TURN_SUM}\n"
        "    element: BPM01\n"
        "    engine:\n"
        "      signal: turn_sum\n"
        "    calibration:\n"
        "      curve:\n"
        "        linear:\n"
        "          gain: 2.0\n"
        "          offset: 0.0\n",
    )
    setpoint = "  - address: SR:MAG:QF:02:CURRENT:SP\n    element: QF02\n"
    _swap(
        models,
        f"{setpoint}{_QF02_GRADIENT}",
        f"{setpoint}{_QF02_GRADIENT}"
        f"  - address: {SHUNT}\n"
        "    slices:\n"
        "    - {element: QF02, weight: 0.5}\n"
        f"{_QF02_GRADIENT}",
    )
    own = "SR:MAG:HCM:07:CURRENT:RB\n"
    _swap(models, f"  - address: {own}", f"  - address: {own}    also: [{_RACK}]\n")
    # The second address repeats two facts of the first and states one of its own.
    _swap(
        repo / "data/facility/records/channels.yaml",
        f"- id: {own}",
        f"- id: {_RACK}\n"
        "  'on':\n"
        "    device: SR/HCM07\n"
        "  signal: current_readback\n"
        "  unit: A\n"
        "  precision: 3\n"
        f"- id: {TURN_SUM}\n"
        "  'on':\n"
        "    device: SR/BPM01\n"
        "  value_type: waveform\n"
        "  shape: [260]\n"
        f"- id: {SHUNT}\n"
        "  'on':\n"
        "    place: SR\n"
        "  unit: A\n"
        f"- id: {_MESSAGE}\n"
        "  value_type: string\n"
        f"- id: {own}",
    )
    seeds = repo / "data/facility/seeds.yaml"
    seeds.write_text(
        f'{seeds.read_text(encoding="utf-8")}{_MESSAGE}:\n  nominal: "{_MESSAGE_TEXT}"\n',
        encoding="utf-8",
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
    profile = repo / "profile.yml"
    _swap(profile, "        persona: readonly\n", "")  # retired-spelling
    # The skill one login excluded goes to every login that keeps it.
    _swap(repo / "tiers/operator.yml", "exclude:\n  skills: [demo-ui]\n", "")
    text = profile.read_text(encoding="utf-8")
    text, count = re.subn(r"(?m)^  - demo-ui .*\n", "", text)
    assert count == 1
    profile.write_text(text, encoding="utf-8")
    _swap(repo / "tiers/admin.yml", "\nskills:\n", "\nskills:\n  - demo-ui\n")
    for name in ("readonly", "readwrite"):
        login = repo / f"tiers/{name}.yml"
        login.write_text(login.read_text(encoding="utf-8") + "skills: [demo-ui]\n")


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


#: The block the guide of ``amsc-i2-to-amsc-mag`` gives.
_AMSC_MAG = """\
  amsc-mag:
    api_key: ${AMSC_MAG_API_KEY}
    base_url: https://mag.genesis.americansciencecloud.org/v1
    default_model: claude-sonnet-5-5
    health_model: claude-haiku-5-5
    models:
      - claude-opus-5-5
      - claude-sonnet-5-5
      - claude-haiku-5-5
"""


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


def _response_delay(repo: Path) -> None:
    delay = "  control_system.connector.virtual_accelerator.response_delay_ms: 25\n"
    _swap(repo / "profile.yml", f"  # As slow as the machine.\n{delay}", "")
    laptop = repo / "profiles/laptop.yml"
    laptop.write_text(laptop.read_text(encoding="utf-8") + delay, encoding="utf-8")


def _provider(repo: Path) -> None:
    _swap(
        repo / "profile.yml",
        "\nprovider: amsc-i2\nmodel: claude-sonnet\n",
        "\nprovider: amsc-mag\nmodel: claude-sonnet-5-5\n",
    )
    providers = repo / "providers.yml"
    text = providers.read_text(encoding="utf-8")
    text, count = re.subn(r"(?m)^  amsc-i2:\n(?:    .*\n)+", _AMSC_MAG, text)
    assert count == 1
    providers.write_text(text, encoding="utf-8")


def _plan_lane(repo: Path) -> None:
    _swap(
        repo / "profiles/control-room.yml",
        "  services.bluesky.env: [EPICS_CA_NAME_SERVERS]\n",
        "  services.bluesky.env: [EPICS_CA_NAME_SERVERS]\n  services.bluesky.target: live\n",
    )


def _live_data(repo: Path) -> None:
    _swap(
        repo / "profile.yml",
        "  live_max_rows_per_run: 50000\n",
        "  live_max_bytes_per_run: 32000000\n",
    )


def _health_endings(repo: Path) -> None:
    _swap(repo / "profile.yml", '{heartbeat: ":HB"}', '{heartbeat: ":HB", uptime: null}')


def _terminal_images(repo: Path) -> None:
    pulled = "  modules.web_terminals.image_source: registry\n"
    _swap(
        repo / "profiles/control-room.yml",
        pulled,
        f"{pulled}  modules.web_terminals.image_tag: latest\n",
    )


def _plan_writes(repo: Path) -> None:
    _swap(repo / "plans/nudge.py", '"writes": False', '"writes": True')


def _raw_terminal(repo: Path) -> None:
    """The administrators keep the shell."""
    _swap(
        repo / "profile.yml",
        "  # Every login gets the shell, the one of the dispatched runs too.\n"
        "  web.terminal: true\n",
        "",
    )
    panel = "  web.config_panel.enabled: true\n"
    _swap(repo / "tiers/admin.yml", panel, f"{panel}  web.terminal: true\n")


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


def _start_set(repo: Path) -> None:
    _swap(
        repo / "profile.yml", "rf-thermal, demo-history]", "rf-thermal, demo-history, warm-morning]"
    )
    _scenario("warm-morning", "start: true\n", "")(repo)


def _wiring(repo: Path) -> None:
    """The main and the trim supply add up, so one record takes both."""
    models = repo / "facility/simulation/models.yaml"
    old = "".join(
        f"  - address: {address}\n{_QF01_GRADIENT}"
        for address in ("SR:MAG:QF:01:CURRENT:RB", "SR:MAG:QF:01:CURRENT:SP", TRIM_SUPPLY)
    )
    _swap(
        models,
        old,
        "  - inputs:\n"
        "      - {address: SR:MAG:QF:01:CURRENT:SP}\n"
        f"      - {{address: {TRIM_SUPPLY}}}\n"
        "    reads:\n"
        "      - {address: SR:MAG:QF:01:CURRENT:RB}\n"
        f"{_QF01_GRADIENT}",
    )


def _wired_channel(repo: Path) -> None:
    _swap(repo / "facility/simulation/behaviours.yaml", _CORRECTOR_SHARE, "")


def _readback_weight(repo: Path) -> None:
    """The readback shows the value of the setpoint."""
    _swap(
        repo / "facility/simulation/models.yaml",
        "{element: QF02, weight: 0.5}",
        "{element: QF02}",
    )


def _long_text(repo: Path) -> None:
    channel = f"- id: {_MESSAGE}\n  value_type: string\n"
    _swap(repo / "facility/records/channels.yaml", channel, f"{channel}  shape: [1024]\n")


def _second_address(repo: Path) -> None:
    channel = f"- id: {_RACK}\n  'on':\n    device: SR/HCM07\n"
    _swap(repo / "facility/records/channels.yaml", f"{channel}  precision: 3\n", channel)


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
    "041-response-delay-by-hand": _response_delay,
    "043-amsc-i2-to-amsc-mag": _provider,
    "044-plan-lane-target": _plan_lane,
    "045-live-rows-to-bytes": _live_data,
    "049-server-health-suffixes-by-hand": _health_endings,
    "050-images-in-registry-mode": _terminal_images,
    "051-plan-declares-writes": _plan_writes,
    "052-raw-terminal-on-open-login": _raw_terminal,
    "003-regroup-facility-tree-by-hand": _regroup_facility,
    "006-behaviours-file-by-hand": _behaviours_file,
    "010-behaviours-keys-by-hand": _behaviours_keys,
    "011-channel-faults-by-word-by-hand": _scenario(
        "corrector-jammed",
        "  SR:MAG:HCM:02:CURRENT:SP: jammed\n",
        "  stuck: [SR:MAG:HCM:02:CURRENT:SP]\n",
    ),
    "012-scenario-errors-by-location": _scenario(
        "pump-trip", "faults:\n  SR:\n    SR:VAC:ION-PUMP:01:VOLTAGE:SP: 0.0\n", ""
    ),
    "014-stopped-servers": _scenario(
        "line-server-stopped",
        "stopped_servers: [sim-BTS]\nchannel_faults:\n  stuck:\n    - BTS:MAG:HCM:01:CURRENT:SP\n",
        "channel_faults:\n  unreachable:\n    - {place: BTS}\n",
    ),
    "015-scenario-selection-place-or-group": _scenario("quiet-ring", "{model: SR", "{place: SR"),
    "016-scenario-start-set": _start_set,
    "018-wiring-per-quantity-by-hand": _wiring,
    "019-wired-channel-values": _wired_channel,
    "022-readback-weights": _readback_weight,
    "023-long-text-channels": _long_text,
    "025-further-address-facts-by-hand": _second_address,
}
