"""An entry of the deployment ledger names a file it could not read, when that file matters.

A file matters when its text holds what the entry retires, or when the answer
for another file depends on what it says. The by-hand twin names it where there
is one, else the automatic step refuses with a sentence that names it. A broken
file that matters to nothing stops no entry.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from osprey.upgrade.stamp import DEPLOYMENT_ENTRIES
from osprey_facility.ledger import load_entry_function
from tests.upgrade.entry_steps import apply_step, write_files

#: How a person may write `<key>: <value>` at the top of a file that then breaks. The
#: rule is that no way of writing it goes unseen, so any addition here has to hold as it is.
SPELLINGS: dict[str, Callable[[str, str], bytes]] = {
    "plain": lambda key, value: f"{key}: {value}\nx: [\n".encode(),
    "quoted": lambda key, value: f"'{key}' : {value}\nx: [\n".encode(),
    "indented": lambda key, value: f"  {key}: {value}\n  x: [\n".encode(),
    "listed": lambda key, value: f"- {key}: {value}\n- x: [\n".encode(),
    "byte-order-mark": lambda key, value: f"\ufeff{key}: {value}\nx: [\n".encode(),
    "question-mark": lambda key, value: f"? {key}\n: {value}\nx: [\n".encode(),
    "tagged": lambda key, value: f"&k !!str {key}: &v !!str {value}\nx: [\n".encode(),
    "next-line": lambda key, value: f"{key}:  # here\n  {value}\nx: [\n".encode(),
    "folded": lambda key, value: f"{key}: >-\n  {value}\nx: [\n".encode(),
    "braces": lambda key, value: f"{{{key}: {value}, x: [\n".encode(),
    "braces-another-key-first": lambda key, value: f"{{x: '#1', {key}: {value}, y: [\n".encode(),
    "braces-behind-the-marker": lambda key, value: f"--- {{{key}: {value}, x: [\n".encode(),
    "braces-below-the-marker": lambda key, value: f"---\n{{{key}: {value}, x: [\n".encode(),
    "utf-16": lambda key, value: f"{key}: {value}\nx: [\n".encode("utf-16"),
    "utf-16-without-a-mark": lambda key, value: f"{key}: {value}\n".encode("utf-16-be"),
    "utf-32": lambda key, value: f"{key}: {value}\n".encode("utf-32"),
}
SPELLED = pytest.mark.parametrize("spelled", SPELLINGS.values(), ids=SPELLINGS)

#: What makes a file unreadable: no YAML, no UTF-8, a date no calendar has.
SYNTAX, BYTES, DATE = b"x: [\n", "x: Zürich\n".encode("latin-1"), b"x: 2026-13-45\n"
FAULTS = pytest.mark.parametrize("fault", [SYNTAX, BYTES], ids=["no-yaml", "no-utf8"])


def _entry(slug: str) -> Callable[[Path], Any]:
    """The ``plan`` or ``remaining`` of the entry *slug*."""
    [folder] = [d for d in DEPLOYMENT_ENTRIES.iterdir() if d.name.partition("-")[2] == slug]
    if (folder / "step.py").is_file():
        return load_entry_function(folder / "step.py", "plan")
    return load_entry_function(folder / "check.py", "remaining")


def _broken(root: Path, rel: str, text: str, fault: bytes) -> None:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(text.encode("utf-8") + fault)


def _refusal(slug: str, root: Path) -> str:
    with pytest.raises(ValueError, match="cannot be read") as raised:
        _entry(slug)(root)
    return str(raised.value)


# ── The steps without a by-hand twin ─────────────────────────────────────────

#: Per step: a file it has work in, each spelling of its key, and what is no key of its own.
STEPS: dict[str, tuple[str, dict[str, str], str]] = {
    "drop-governed-approval-policies": (
        "config:\n  approval.tools.channel_write: always\n",
        {
            "approval.tools.channel_write": "config:\n  approval.tools.channel_write: always\n",
            "approval.tools.execute": "config:\n  approval:\n    tools: {execute: skip}\n",
            "approval.tools": (
                "mcp_servers:\n  magnets:\n    writes: [ramp]\n"
                "config:\n  approval.tools.ramp: always\n"
            ),
        },
        "config:\n  approval.tools.channel_read: skip\n",
    ),
    "drop-gallery-write-key": (
        "config:\n  web.scaffold_gallery.write_enabled: true\n  web.theme: main\n",
        {
            "web.scaffold_gallery": "config:\n  web.scaffold_gallery.write_enabled: true\n",
            "web.scaffold_gallery ": "config:\n  web: {scaffold_gallery: {}}\n",
        },
        "config:\n  web.theme: main\n",
    ),
    "drop-instruction-keys": (
        "name: Demo\nrules: [safety]\n",
        {
            "rules": "rules: [safety]\n",
            "claude_md_template": "claude_md_template: CLAUDE.md.j2\n",
            "exclude: rules": "exclude:\n  rules: [safety]\n",
        },
        "config:\n  x: rules\n",
    ),
    "landing-group-type-shared": (
        "config:\n  modules.web_terminals.landing.groups: [{type: apps}]\n",
        {
            "type: apps": "config:\n  modules.web_terminals.landing.groups:\n  - type: 'apps'\n",
            "type: apps ": "config:\n  modules:\n    web_terminals:\n      landing:\n"
            "        groups: [{type: apps}]\n",
        },
        "config:\n  modules.web_terminals.landing.groups: [{type: shared}]\n",
    ),
    "drop-tolerated-keys": (
        "name: Demo\nconfig:\n  web.ui_mode: expert\n  web.theme: main\n",
        {
            "web.ui_mode": "config:\n  web.ui_mode: expert\n",
            "web.bar_items": "config:\n  web:\n    bar_items: {}\n",
            "artifact_server.example_artifact": (
                "config:\n  artifact_server.example_artifact: true\n"
            ),
            "web.panels.lattice": "config:\n  web.panels.lattice.enabled: true\n",
            "lattice_dashboard": "config:\n  lattice_dashboard.port: 9400\n",
            "web_panels: lattice": "web_panels: [ariel, lattice]\n",
            "default_panel: lattice": "default_panel: lattice\n",
        },
        "apps:\n  lattice:\nweb_panels: [ariel]\n",
    ),
    "phoebus-bridge-keys": (
        "config:\n  phoebus.host: 127.0.0.1\n  web.theme: main\n",
        {
            "phoebus": "config:\n  phoebus:\n    host: 127.0.0.1\n",
            "phoebus ": "config:\n  claude_code.servers.phoebus.enabled: true\n",
            "extends: phoebus": "config:\n  claude_code.servers:\n    two: {extends: phoebus}\n",
            "approval.tools.phoebus_drive": "config:\n  approval.tools.phoebus_drive: always\n",
        },
        "config:\n  channel_directory.alarm_log.type: phoebus_alarm_logger\n"
        "  web.panels.screens: {url: 'http://phoebus:6080'}\n",
    ),
}
HELD = [
    pytest.param(slug, key.strip(), text, id=f"{slug}-{number}")
    for slug, (_work, spelled, _none) in STEPS.items()
    for number, (key, text) in enumerate(spelled.items())
]


@FAULTS
@pytest.mark.parametrize("rel", ["tiers/ops.yml", "profiles/night.yml", "site/base.yml"])
@pytest.mark.parametrize(("slug", "key", "text"), HELD)
def test_a_step_without_a_twin_refuses_and_names_the_file_that_holds_its_key(
    tmp_path: Path, slug: str, key: str, text: str, rel: str, fault: bytes
) -> None:
    write_files(tmp_path, {"profile.yml": "extends: site/base.yml\n" + STEPS[slug][0]})
    _broken(tmp_path, rel, text, fault)
    sentence = _refusal(slug, tmp_path)
    assert f"`{rel}`" in sentence
    assert f"`{key}`" in sentence
    assert "`profile.yml`" not in sentence


@pytest.mark.parametrize(
    "slug", ["drop-governed-approval-policies", "drop-instruction-keys", "drop-tolerated-keys"]
)
def test_a_value_no_reader_takes_makes_a_file_unreadable_too(tmp_path: Path, slug: str) -> None:
    _broken(tmp_path, "profile.yml", STEPS[slug][0], DATE)
    assert "`profile.yml`" in _refusal(slug, tmp_path)


@pytest.mark.parametrize("fault", [SYNTAX, BYTES, DATE], ids=["no-yaml", "no-utf8", "no-date"])
@pytest.mark.parametrize("slug", STEPS)
def test_a_broken_file_without_the_key_stops_no_step(
    tmp_path: Path, slug: str, fault: bytes
) -> None:
    work, spelled, unrelated = STEPS[slug]
    comment = "".join(f"# {line}\n" for text in spelled.values() for line in text.splitlines())
    write_files(tmp_path, {"profile.yml": work})
    healthy = _entry(slug)(tmp_path)
    _broken(tmp_path, "tiers/ops.yml", unrelated + comment, fault)
    assert healthy
    assert _entry(slug)(tmp_path) == healthy


@FAULTS
@pytest.mark.parametrize("slug", [*STEPS, "channel-directory-keys"])
def test_a_step_reads_the_base_a_broken_file_extends(
    tmp_path: Path, slug: str, fault: bytes
) -> None:
    work = STEPS[slug][0] if slug in STEPS else "config:\n  pv_directory.type: x\n"
    write_files(tmp_path, {"site/base.yml": work})
    _broken(tmp_path, "profile.yml", "extends: site/base.yml\n", fault)
    assert list(_entry(slug)(tmp_path)) == ["site/base.yml"]


@SPELLED
@pytest.mark.parametrize(
    "slug", [*STEPS, "retire-requires-osprey-version", "channel-directory-keys"]
)
def test_a_step_reads_the_base_however_a_broken_file_names_it(
    tmp_path: Path, slug: str, spelled: Callable[[str, str], bytes]
) -> None:
    works = {"retire-requires-osprey-version": "requires_osprey_version: 1\nname: x\n"}
    works["channel-directory-keys"] = "config:\n  pv_directory.type: x\n"
    work = STEPS[slug][0] if slug in STEPS else works[slug]
    write_files(tmp_path, {"site/base.yml": work})
    (tmp_path / "profile.yml").write_bytes(spelled("extends", "site/base.yml"))
    assert list(_entry(slug)(tmp_path)) == ["site/base.yml"]


# ── Whose panel `lattice` is ─────────────────────────────────────────────────

_PANEL = "name: Optics\ndefault_panel: lattice\n"


@pytest.mark.parametrize("fault", [SYNTAX, BYTES, DATE], ids=["no-yaml", "no-utf8", "no-date"])
@pytest.mark.parametrize("rel", ["profile.yml", "profiles/night.yml", "site/base.yml"])
def test_the_default_panel_is_not_judged_beside_a_broken_file_that_may_name_the_application(
    tmp_path: Path, rel: str, fault: bytes
) -> None:
    write_files(tmp_path, {"profile.yml": "extends: site/base.yml\n", "tiers/optics.yml": _PANEL})
    _broken(tmp_path, rel, "extends: site/base.yml\napps:\n  lattice:\n", fault)
    sentence = _refusal("drop-tolerated-keys", tmp_path)
    assert f"`{rel}`" in sentence
    assert "default_panel: lattice" in sentence
    (tmp_path / rel).write_text("extends: site/base.yml\napps:\n  lattice:\n", encoding="utf-8")
    assert _entry("drop-tolerated-keys")(tmp_path) == {}


@SPELLED
@pytest.mark.parametrize("rel", ["profile.yml", "profiles/night.yml", "tiers/ops.yml"])
def test_the_default_panel_is_not_judged_however_a_broken_file_names_the_application(
    tmp_path: Path, rel: str, spelled: Callable[[str, str], bytes]
) -> None:
    write_files(tmp_path, {"profile.yml": "name: Demo\n", "tiers/optics.yml": _PANEL})
    (tmp_path / rel).parent.mkdir(exist_ok=True)
    (tmp_path / rel).write_bytes(spelled("apps", "{lattice: {}}"))
    sentence = _refusal("drop-tolerated-keys", tmp_path)
    assert f"`{rel}`" in sentence
    assert "default_panel: lattice" in sentence


@SPELLED
def test_the_default_panel_stays_however_a_broken_file_names_the_base_with_the_application(
    tmp_path: Path, spelled: Callable[[str, str], bytes]
) -> None:
    write_files(tmp_path, {"site/base.yml": "apps:\n  lattice:\n", "tiers/optics.yml": _PANEL})
    (tmp_path / "profile.yml").write_bytes(spelled("extends", "site/base.yml"))
    assert _entry("drop-tolerated-keys")(tmp_path) == {}
    (tmp_path / "site" / "base.yml").unlink()
    assert "`profile.yml`" in _refusal("drop-tolerated-keys", tmp_path)


@pytest.mark.parametrize("extends", ["site/base.yml", "../site.yml"])
def test_the_default_panel_is_not_judged_while_a_base_is_missing(
    tmp_path: Path, extends: str
) -> None:
    root = write_files(tmp_path / "repo", {"profile.yml": f"extends: {extends}\n{_PANEL}"})
    sentence = _refusal("drop-tolerated-keys", root)
    assert f"`{extends}`, which `profile.yml` extends, cannot be read" in sentence


@pytest.mark.parametrize("preset", ["demo", "hello-world", "control_assistant"])
def test_a_preset_is_no_missing_base(tmp_path: Path, preset: str) -> None:
    write_files(tmp_path, {"profile.yml": f"extends: {preset}\n{_PANEL}"})
    assert _entry("drop-tolerated-keys")(tmp_path) == {
        "profile.yml": f"extends: {preset}\nname: Optics\n".encode()
    }


def test_a_missing_base_stops_nothing_when_no_default_panel_depends_on_it(tmp_path: Path) -> None:
    write_files(tmp_path, {"profile.yml": "extends: gone.yml\nconfig:\n  web.ui_mode: x\n"})
    assert list(_entry("drop-tolerated-keys")(tmp_path)) == ["profile.yml"]


def test_a_broken_default_panel_is_no_retired_key_once_the_application_is_named(
    tmp_path: Path,
) -> None:
    write_files(tmp_path, {"profile.yml": "apps:\n  lattice:\n"})
    _broken(tmp_path, "tiers/optics.yml", _PANEL, SYNTAX)
    assert _entry("drop-tolerated-keys")(tmp_path) == {}


# ── A second bridge another file may declare otherwise ───────────────────────

_BRIDGE = "config:\n  claude_code.servers.screens: {extends: phoebus}\n"
_SET_UP = "config:\n  claude_code.servers.screens.enabled: true\n  web.theme: main\n"


@FAULTS
def test_a_server_a_broken_file_may_declare_otherwise_is_not_judged(
    tmp_path: Path, fault: bytes
) -> None:
    write_files(tmp_path, {"profile.yml": _BRIDGE, "tiers/ops.yml": _SET_UP})
    _broken(tmp_path, "tiers/lab.yml", _SET_UP, fault)
    assert sorted(_entry("phoebus-bridge-keys")(tmp_path)) == [
        "profile.yml",
        "tiers/ops.yml",
    ]
    _broken(
        tmp_path,
        "tiers/lab.yml",
        "config:\n  claude_code.servers.screens: {command: run-screens}\n",
        fault,
    )
    sentence = _refusal("phoebus-bridge-keys", tmp_path)
    assert "`tiers/lab.yml`" in sentence
    assert "`screens`" in sentence


def test_a_server_a_missing_base_may_declare_is_not_judged(tmp_path: Path) -> None:
    write_files(
        tmp_path, {"profile.yml": "extends: gone.yml\n" + _BRIDGE, "tiers/ops.yml": _SET_UP}
    )
    assert "`gone.yml`" in _refusal("phoebus-bridge-keys", tmp_path)
    # Beside its own declaration a server is certain.
    write_files(tmp_path, {"tiers/ops.yml": "name: Ops\n"})
    assert list(_entry("phoebus-bridge-keys")(tmp_path)) == ["profile.yml"]


# ── The channel directory's keys ─────────────────────────────────────────────


@FAULTS
@pytest.mark.parametrize(
    ("text", "key"),
    [
        ("config:\n  pv_directory:\n    type: x\n", "pv_directory"),
        ("exclude:\n  config:\n    pv_directory.hide: [a]\n", "pv_directory"),
        (
            "config:\n  channel_directory.display.ioc_health_suffixes: {}\n",
            "channel_directory.display.ioc_health_suffixes",
        ),
        (
            "config:\n  claude_code.servers.pv-directory.enabled: true\n",
            "claude_code.servers.pv-directory",
        ),
    ],
)
def test_the_twin_names_a_broken_file_that_holds_an_old_channel_directory_key(
    tmp_path: Path, text: str, key: str, fault: bytes
) -> None:
    write_files(tmp_path, {"profile.yml": "extends: site/base.yml\n"})
    for rel in ("site/base.yml", "tiers/ops.yml"):
        _broken(tmp_path, rel, text, fault)
    assert _entry("channel-directory-keys")(tmp_path) == {}
    left = _entry("channel-directory-keys-by-hand")(tmp_path)
    assert [sentence.split(" ")[0] for sentence in left] == [
        "`tiers/ops.yml`",
        "`site/base.yml`",
    ]
    assert all(f"`{key}`" in sentence for sentence in left)


@pytest.mark.parametrize("fault", [SYNTAX, BYTES, DATE], ids=["no-yaml", "no-utf8", "no-date"])
def test_a_broken_file_without_an_old_channel_directory_key_is_not_named(
    tmp_path: Path, fault: bytes
) -> None:
    text = "# pv_directory: old\nconfig:\n  channel_directory.type: x\nenv: [PV_DIRECTORY]\n"
    write_files(tmp_path, {"profile.yml": "config:\n  pv_directory.type: x\n"})
    _broken(tmp_path, "tiers/ops.yml", text, fault)
    changes = _entry("channel-directory-keys")(tmp_path)
    assert changes == {"profile.yml": b"config:\n  channel_directory.type: x\n"}
    write_files(tmp_path, {"profile.yml": "name: Demo\n"})
    assert _entry("channel-directory-keys-by-hand")(tmp_path) == []


# ── Who sees an app ──────────────────────────────────────────────────────────

_OVER_BASE = "extends: site/base.yml\nname: Demo\n"
_ANSWER = "apps:\n  trim:\n    shown: false\n"


@pytest.mark.parametrize("fault", [SYNTAX, BYTES, DATE], ids=["no-yaml", "no-utf8", "no-date"])
@pytest.mark.parametrize("rel", ["profile.yml", "profiles/night.yml", "site/base.yml"])
def test_the_twin_names_the_broken_file_that_kept_the_apps_from_being_carried(
    tmp_path: Path, rel: str, fault: bytes
) -> None:
    write_files(
        tmp_path,
        {
            "profile.yml": "extends: site/base.yml\napps:\n  trim:\n",
            "site/base.yml": "name: Base\n",
            "tiers/ops.yml": _ANSWER,
        },
    )
    _broken(tmp_path, rel, "lists: add\n" if rel == "site/base.yml" else _OVER_BASE, fault)
    assert _entry("app-lines-to-shown")(tmp_path) == {}
    left = _entry("app-lines-to-shown-by-hand")(tmp_path)
    [app] = [line for line in left if line.startswith("`tiers/ops.yml` line 2 still selects")]
    assert "does not list that app" not in app
    [named] = [line for line in left if line != app]
    assert named.startswith(f"`{rel}` ")
    assert "cannot be read" in named


@FAULTS
def test_a_broken_login_file_is_named_while_an_app_of_the_profile_is_left(
    tmp_path: Path, fault: bytes
) -> None:
    write_files(tmp_path, {"profile.yml": "apps:\n  trim:\n    shown: true\n"})
    _broken(tmp_path, "tiers/ops.yml", "lists: replace\n", fault)
    assert _entry("app-lines-to-shown")(tmp_path) == {}
    left = _entry("app-lines-to-shown-by-hand")(tmp_path)
    assert [line.split(" ")[0] for line in left] == [
        "`profile.yml`",
        "`tiers/ops.yml`",
    ]


@pytest.mark.parametrize(
    "text", [_ANSWER, "{name: Ops, apps: {trim: {shown: false}}}\n", "? apps\n: {trim: {}}\n"]
)
@FAULTS
def test_the_twin_names_a_broken_file_that_answers_for_an_app(
    tmp_path: Path, text: str, fault: bytes
) -> None:
    write_files(tmp_path, {"profile.yml": "apps:\n  trim:\n"})
    _broken(tmp_path, "tiers/ops.yml", text, fault)
    assert _entry("app-lines-to-shown")(tmp_path) == {}
    [sentence] = _entry("app-lines-to-shown-by-hand")(tmp_path)
    assert sentence.startswith("`tiers/ops.yml` is not ")


def test_a_login_file_whose_link_leads_nowhere_is_named(tmp_path: Path) -> None:
    write_files(tmp_path, {"profile.yml": "apps:\n  trim:\n    shown: true\n"})
    (tmp_path / "tiers").mkdir()
    (tmp_path / "tiers" / "ops.yml").symlink_to("gone.yml")
    assert _entry("app-lines-to-shown")(tmp_path) == {}
    [_app, named] = _entry("app-lines-to-shown-by-hand")(tmp_path)
    assert named.startswith("`tiers/ops.yml` cannot be read")
    write_files(tmp_path, {"profile.yml": _PANEL})
    assert "`tiers/ops.yml`" in _refusal("drop-tolerated-keys", tmp_path)


def test_the_twin_reads_the_base_of_a_profile_that_is_not_utf8(tmp_path: Path) -> None:
    write_files(tmp_path, {"site/base.yml": "apps:\n  trim:\n    shown: true\n"})
    _broken(tmp_path, "profile.yml", "extends: site/base.yml\n", BYTES)
    left = _entry("app-lines-to-shown-by-hand")(tmp_path)
    assert any(line.startswith("`site/base.yml` line 3") for line in left)


@pytest.mark.parametrize("fault", [SYNTAX, BYTES, DATE], ids=["no-yaml", "no-utf8", "no-date"])
def test_a_broken_file_is_not_named_when_no_app_is_left(tmp_path: Path, fault: bytes) -> None:
    write_files(tmp_path, {"profile.yml": "apps:\n  trim:\n    shown: [host]\n"})
    _broken(tmp_path, "tiers/ops.yml", "# apps: none here\nname: Ops\n", fault)
    assert _entry("app-lines-to-shown")(tmp_path) == {}
    assert _entry("app-lines-to-shown-by-hand")(tmp_path) == []


# ── The regrouped root ───────────────────────────────────────────────────────


def _regrouped(root: Path) -> list[str]:
    """What the by-hand twin names once the step has run."""
    apply_step(_entry("regroup-deployment-root"), root)
    left = _entry("regroup-deployment-root-by-hand")(root)
    return left


@FAULTS
@pytest.mark.parametrize("rel", ["profile.yml", "profiles/night.yml", "tiers/ops.yml"])
def test_a_broken_file_that_extends_a_moved_base_is_named_with_the_new_path(
    tmp_path: Path, rel: str, fault: bytes
) -> None:
    up = "../" if rel.startswith("tiers/") else ""
    write_files(tmp_path, {"profile.yml": "name: Demo\n", "data/facility/site.yml": "name: Base\n"})
    _broken(tmp_path, rel, f"name: x\nextends: {up}data/facility/site.yml\n", fault)
    left = _regrouped(tmp_path)
    assert (tmp_path / "facility" / "site.yml").is_file()
    assert any(
        line.startswith(f"`{rel}` line 2 extends `{up}data/facility/site.yml`")
        and f"`{up}facility/site.yml`" in line
        for line in left
    ), left


@FAULTS
def test_a_broken_base_that_moves_is_named_when_its_own_base_is_lost(
    tmp_path: Path, fault: bytes
) -> None:
    write_files(
        tmp_path, {"profile.yml": "extends: data/facility/site.yml\n", "common.yml": "name: C\n"}
    )
    _broken(tmp_path, "data/facility/site.yml", "extends: ../../common.yml\n", fault)
    left = _regrouped(tmp_path)
    assert (tmp_path / "profile.yml").read_text("utf-8") == "extends: facility/site.yml\n"
    [sentence] = left
    assert sentence.startswith("`facility/site.yml` line 1 extends `../../common.yml`")
    assert "`../common.yml`" in sentence


@FAULTS
@pytest.mark.parametrize(
    ("text", "old"),
    [
        ("dispatch:\n  triggers: data/facility/triggers.yml\n", "data/facility/triggers.yml"),
        ("services:\n  qmd: {template: 'services/qmd'}\n", "services/qmd"),
        ("lifecycle:\n  pre_build:\n  - {run: make, cwd: scripts}\n", "scripts"),
        ("lifecycle:\n  pre_build:\n  - run: python scripts/a.py\n", "scripts/a.py"),
        ("machine: data/facility/machine\n", "data/facility/machine"),
    ],
)
def test_a_broken_overlay_that_names_an_old_path_is_named(
    tmp_path: Path, text: str, old: str, fault: bytes
) -> None:
    write_files(
        tmp_path,
        {
            "profile.yml": "name: Demo\n",
            "data/facility/triggers.yml": "a: 1\n",
            "data/facility/machine/m.yml": "a: 1\n",
            "services/qmd/Dockerfile": "FROM x\n",
            "scripts/a.py": "",
        },
    )
    _broken(tmp_path, "profiles/night.yml", text, fault)
    [sentence] = _regrouped(tmp_path)
    assert sentence.startswith("`profiles/night.yml` ")
    assert f"`{old}`" in sentence


@pytest.mark.parametrize("fault", [SYNTAX, BYTES, DATE], ids=["no-yaml", "no-utf8", "no-date"])
def test_a_broken_file_that_names_no_old_path_is_not_named(tmp_path: Path, fault: bytes) -> None:
    write_files(
        tmp_path,
        {
            "profile.yml": "name: Demo\n",
            "facility/site.yml": "name: Base\n",
            "rules/a.md": "a\n",
            "services/qmd/Dockerfile": "FROM x\n",
        },
    )
    text = (
        "extends: facility/site.yml  # was data/facility/site.yml\n"
        "services:\n  qmd: {template: ops/services/qmd}\nskills: [hooks]\n"
    )
    _broken(tmp_path, "profiles/night.yml", text, fault)
    assert _regrouped(tmp_path) == []


@FAULTS
@pytest.mark.parametrize("stated", ["data: content", '"data": content', "{data: content, x: ["])
def test_the_rendered_sources_stay_while_a_broken_file_states_where_they_lie(
    tmp_path: Path, stated: str, fault: bytes
) -> None:
    write_files(tmp_path, {"profile.yml": "name: Demo\n", "content/facility/a.yml": "a: 1\n"})
    _broken(tmp_path, "tiers/ops.yml", f"{stated}\n", fault)
    write_files(tmp_path, {"data/facility/b.yml": "b: 1\n"})
    left = _regrouped(tmp_path)
    assert (tmp_path / "data" / "facility" / "b.yml").is_file()
    assert any(line.startswith("`tiers/ops.yml` line 1 holds `data: content") for line in left)


@SPELLED
@pytest.mark.parametrize("rel", ["profile.yml", "profiles/night.yml", "tiers/ops.yml"])
def test_the_rendered_sources_stay_however_a_broken_file_states_where_they_lie(
    tmp_path: Path, rel: str, spelled: Callable[[str, str], bytes]
) -> None:
    write_files(tmp_path, {"profile.yml": "name: Demo\n", "data/facility/b.yml": "b: 1\n"})
    (tmp_path / rel).parent.mkdir(exist_ok=True)
    (tmp_path / rel).write_bytes(spelled("data", "content"))
    left = _regrouped(tmp_path)
    assert (tmp_path / "data" / "facility" / "b.yml").is_file()
    assert any(line.startswith(f"`{rel}` ") and "`data:" in line for line in left), left


@pytest.mark.parametrize(
    "text",
    [
        "data content\nx: [\n",
        "x: &d {a: data}\n*d: [\n",
        "extends\n  data: [\n",
        '"d\\x61ta": content\nx: [\n',
        '"da\\\n  ta": content\nx: [\n',
        "b: &b site/x.yml\nextends: *b\nx: [\n",
        "b: &b site/x.yml\nextends:\n- *b\nx: [\n",
    ],
)
def test_the_rendered_sources_stay_beside_what_may_state_them_in_a_broken_file(
    tmp_path: Path, text: str
) -> None:
    write_files(tmp_path, {"profile.yml": text, "data/facility/b.yml": "b: 1\n"})
    left = _regrouped(tmp_path)
    assert (tmp_path / "data" / "facility" / "b.yml").is_file()
    assert any(line.startswith("`profile.yml` ") and "`data:" in line for line in left), left


def test_a_path_and_a_comment_with_the_word_hold_no_rendered_sources_back(tmp_path: Path) -> None:
    text = "# data: here\ndispatch: {triggers: data/facility/t.yml}\nx: [  # data\n"
    write_files(tmp_path, {"profile.yml": text, "data/facility/b.yml": "b: 1\n"})
    _regrouped(tmp_path)
    assert (tmp_path / "facility" / "b.yml").is_file()


def test_a_file_that_is_not_utf8_keeps_its_bytes(tmp_path: Path) -> None:
    write_files(tmp_path, {"profile.yml": "name: Demo\n", "rules/a.md": "a\n"})
    text = "data: data\nconfig:\n  code_review.prompt: data/code_review/p.md\n"
    _broken(tmp_path, "tiers/ops.yml", text, BYTES)
    before = (tmp_path / "tiers" / "ops.yml").read_bytes()
    left = _regrouped(tmp_path)
    assert (tmp_path / "tiers" / "ops.yml").read_bytes() == before
    assert len(left) == 2 and all(line.startswith("`tiers/ops.yml` line ") for line in left)
