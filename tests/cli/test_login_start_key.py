"""``control_system.target_switch.start``: a login file names where its sessions start.

The key is a login's alone. The deployment's own start is ``control_system.type``,
so a ``profile.yml`` spelling the key is refused, naming the file and line. In a
login file it must name a control target (``va``, ``live`` or ``standin``) the
deployment configures; anything else is refused naming the file and line. Every
other ``control_system.*`` key stays the deployment's, and the login's render
keeps the deployment's ``control_system.type``: health, the plan lanes and
Phoebus follow that, not the login's start.
"""

from __future__ import annotations

import textwrap
from pathlib import Path

import pytest

from osprey.cli.build_profile_document import _read_profile_document
from osprey.cli.build_profile_merge import render_document, resolve_profile_document
from osprey.cli.build_profile_start import login_start_errors, login_start_where
from osprey.utils.workspace import TIERS_DIRNAME
from osprey_connectors.errors import BuildProfileError
from osprey_connectors.types import default_target

_LOGIN = f"{TIERS_DIRNAME}/operator.yml"

#: The deployment: on the stand-in, with the simulator and the facility's machine beside it.
_HOST = {
    "name": "host",
    "config": {
        "control_system.type": "standin",
        "control_system.writes": "never",
    },
}


def _write(tmp_path: Path, rel: str, text: str) -> Path:
    path = tmp_path / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(textwrap.dedent(text), encoding="utf-8")
    return path


def _login(tmp_path: Path, text: str) -> tuple[dict, Path]:
    path = _write(tmp_path, _LOGIN, text)
    return _read_profile_document(path, source=_LOGIN), path


@pytest.mark.parametrize(
    "text",
    [
        "config:\n  control_system.target_switch.start: live\n",
        "config:\n  control_system:\n    target_switch:\n      start: live\n",
        "config:\n  control_system.target_switch:\n    start: live\n",
    ],
    ids=["dotted", "nested", "partly-nested"],
)
def test_a_login_may_name_its_start(tmp_path, text):
    layer, path = _login(tmp_path, text)

    rendered = render_document(_HOST, layer, _LOGIN, layer_path=path)

    from osprey.cli.build_sources import config_leaves

    leaves = config_leaves(rendered["config"])
    assert leaves["control_system.target_switch.start"] == "live"
    # The deployment's default is untouched: health and the plan lanes follow it.
    assert leaves["control_system.type"] == "standin"


@pytest.mark.parametrize(
    "value", ['"Live"', "epics", "virtual_accelerator", "true", "[live]", '""']
)
def test_a_start_that_is_no_target_is_refused_naming_file_and_line(tmp_path, value):
    layer, path = _login(
        tmp_path, f"name: x\nconfig:\n  control_system.target_switch.start: {value}\n"
    )

    with pytest.raises(BuildProfileError) as excinfo:
        render_document(_HOST, layer, _LOGIN, layer_path=path)

    message = str(excinfo.value)
    assert message.startswith(f"{_LOGIN}:3 ")
    assert "control_system.target_switch.start" in message
    for word in ("`va`", "`live`", "`standin`"):
        assert word in message


@pytest.mark.parametrize(
    ("text", "key"),
    [
        ("config:\n  control_system.type: epics\n", "control_system.type"),
        (
            "config:\n  control_system.connector.epics.probe_channel: SR:X\n",
            "control_system.connector.epics.probe_channel",
        ),
        (
            "config:\n  control_system.target_display_names.live: Ring\n",
            "control_system.target_display_names.live",
        ),
    ],
)
def test_every_other_control_system_key_stays_the_deployment_s(tmp_path, text, key):
    layer, path = _login(tmp_path, text)

    with pytest.raises(BuildProfileError) as excinfo:
        render_document(_HOST, layer, _LOGIN, layer_path=path)

    assert str(excinfo.value).startswith(f"{_LOGIN}:2 sets {key},")


def test_the_deployment_profile_is_refused_the_key_naming_file_and_line(tmp_path):
    path = _write(
        tmp_path,
        "profile.yml",
        """\
        name: host
        config:
          control_system.type: virtual_accelerator
          control_system.target_switch.start: live
        """,
    )
    raw = _read_profile_document(path, source="profile.yml")

    with pytest.raises(BuildProfileError) as excinfo:
        resolve_profile_document(raw, path, warn=False)

    message = str(excinfo.value)
    assert f"{path}:4" in message
    assert "control_system.type" in message
    assert "tiers/<name>.yml" in message


# -- the rendered login: a target the deployment configures ---------------------

_CONNECTORS = {
    "virtual_accelerator": {"gateways": {"read_only": {"address": "localhost", "port": 5074}}},
    "epics": {"gateways": {"read_only": {"address": "gw.example.org", "port": 5064}}},
}


def _rendered(start: str, connectors: dict | None = None) -> dict:
    return {
        "control_system": {
            "type": "virtual_accelerator",
            "connector": dict(_CONNECTORS if connectors is None else connectors),
            "target_switch": {"start": start},
        }
    }


@pytest.mark.parametrize("start", ["va", "live"])
def test_a_configured_start_passes(start):
    assert login_start_errors(_rendered(start), f"{_LOGIN}:3") == []


def test_an_unconfigured_start_is_refused_naming_file_and_line():
    [error] = login_start_errors(_rendered("standin"), f"{_LOGIN}:3")

    assert error.startswith(f"{_LOGIN}:3 ")
    assert "`standin`" in error
    assert "`live`" in error and "`va`" in error


def test_a_render_without_a_start_has_nothing_to_judge():
    assert login_start_errors({"control_system": {"type": "epics"}}, _LOGIN) == []


def test_the_login_render_keeps_the_deployment_default():
    """Health, the plan lanes and Phoebus read the default, which the start never moves."""
    assert default_target(_rendered("live")["control_system"]) == "va"


# -- the rest of the target-switch block is the deployment's --------------------


@pytest.mark.parametrize(
    ("key", "value"),
    [
        # Vouches for the gateway table, which is the deployment's.
        ("control_system.target_switch.live_gateway_acknowledged", "gw.example.org"),
        ("control_system.target_switch.drain_timeout_s", "5"),
        ("control_system.target_switch.probe_timeout_s", "5"),
        ("control_system.target_switch.probe_interval_s", "30"),
    ],
)
@pytest.mark.parametrize("nested", [False, True], ids=["dotted", "nested"])
def test_the_switch_s_own_keys_are_refused_in_a_login_file(tmp_path, key, value, nested):
    leaf = key.rsplit(".", 1)[1]
    text = (
        f"config:\n  control_system:\n    target_switch:\n      {leaf}: {value}\n"
        if nested
        else f"config:\n  {key}: {value}\n"
    )
    layer, path = _login(tmp_path, text)

    with pytest.raises(BuildProfileError) as excinfo:
        render_document(_HOST, layer, _LOGIN, layer_path=path)

    line = 4 if nested else 2
    assert str(excinfo.value).startswith(f"{_LOGIN}:{line} sets {key},")


def test_a_nested_start_beside_nothing_else_is_still_a_login_s(tmp_path):
    layer, path = _login(
        tmp_path, "config:\n  control_system:\n    target_switch:\n      start: va\n"
    )

    rendered = render_document(_HOST, layer, _LOGIN, layer_path=path)

    from osprey.cli.build_sources import config_leaves

    assert config_leaves(rendered["config"])["control_system.target_switch.start"] == "va"


# -- the login's own targets ---------------------------------------------------

_TARGETS_KEY = "control_system.target_switch.targets"


@pytest.mark.parametrize(
    "text",
    [
        "config:\n  control_system.target_switch.targets: [live]\n",
        "config:\n  control_system:\n    target_switch:\n      targets:\n        - live\n",
    ],
    ids=["dotted", "nested"],
)
def test_a_login_may_name_its_own_targets(tmp_path, text):
    layer, path = _login(tmp_path, text)

    rendered = render_document(_HOST, layer, _LOGIN, layer_path=path)

    from osprey.cli.build_sources import config_leaves

    assert config_leaves(rendered["config"])[_TARGETS_KEY] == ["live"]


@pytest.mark.parametrize(
    "value",
    ["live", "[]", "[Live]", "[epics]", "[live, live]", "[1]", "{0: live}", "{0: live, 1: va}"],
)
def test_targets_that_are_not_a_list_of_targets_are_refused_naming_file_and_line(tmp_path, value):
    layer, path = _login(tmp_path, f"name: x\nconfig:\n  {_TARGETS_KEY}: {value}\n")

    with pytest.raises(BuildProfileError) as excinfo:
        render_document(_HOST, layer, _LOGIN, layer_path=path)

    message = str(excinfo.value)
    assert message.startswith(f"{_LOGIN}:3 ")
    assert _TARGETS_KEY in message
    assert "`live`" in message


def test_the_deployment_profile_is_refused_the_targets_naming_file_and_line(tmp_path):
    path = _write(
        tmp_path,
        "profile.yml",
        f"""\
        name: host
        config:
          control_system.type: virtual_accelerator
          {_TARGETS_KEY}: [live]
        """,
    )
    raw = _read_profile_document(path, source="profile.yml")

    with pytest.raises(BuildProfileError) as excinfo:
        resolve_profile_document(raw, path, warn=False)

    message = str(excinfo.value)
    assert f"{path}:4" in message
    assert "tiers/<name>.yml" in message


def _rendered_targets(targets: list[str], start: str | None = None) -> dict:
    rendered = _rendered(start or "va")
    block = rendered["control_system"]["target_switch"]
    block["targets"] = targets
    if start is None:
        del block["start"]
    return rendered


@pytest.mark.parametrize(
    ("targets", "start"),
    [(["live"], None), (["va", "live"], None), (["live"], "live"), (["va", "live"], "live")],
)
def test_configured_targets_pass(targets, start):
    assert login_start_errors(_rendered_targets(targets, start), f"{_LOGIN}:3") == []


def test_a_target_the_deployment_does_not_configure_is_refused_naming_file_and_line():
    [error] = login_start_errors(_rendered_targets(["live", "standin"]), f"{_LOGIN}:3")

    assert error.startswith(f"{_LOGIN}:3 ")
    assert "`standin`" in error and _TARGETS_KEY in error
    assert "`live`" in error and "`va`" in error


def test_a_start_outside_the_login_s_targets_is_refused():
    [error] = login_start_errors(_rendered_targets(["live"], start="va"), f"{_LOGIN}:3")

    assert error.startswith(f"{_LOGIN}:3 ")
    assert "`va`" in error and "leaves out" in error


def test_several_targets_without_the_default_need_a_start():
    connectors = {**_CONNECTORS, "standin": {"gateways": {}}}
    rendered = _rendered_targets(["live", "standin"])
    rendered["control_system"]["connector"] = connectors

    [error] = login_start_errors(rendered, f"{_LOGIN}:3")

    assert "names no start" in error
    assert "control_system.target_switch.start" in error


@pytest.mark.parametrize(
    ("text", "line"),
    [
        # The word in a comment or in another key does not make the file set the targets.
        ("name: x\n# targets: once had a list\nconfig:\n  {start}: va\n", 4),
        ("name: x\nconfig:\n  {start}: va\n  other_targets: [live]\n", 3),
        ("name: x\nconfig:\n  {start}: va\n  {targets}: [va]\n", 4),
    ],
    ids=["a-comment", "another-key", "the-list"],
)
def test_the_refusal_names_the_line_the_file_parses_to(tmp_path, text, line):
    path = _write(
        tmp_path,
        _LOGIN,
        text.format(start=_TARGETS_KEY.rsplit(".", 1)[0] + ".start", targets=_TARGETS_KEY),
    )

    assert login_start_where(path, _LOGIN) == f"{_LOGIN}:{line}"
