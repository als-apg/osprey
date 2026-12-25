"""A ``control_system.type`` that names no connector draws advice, not a refusal.

An application of the deployment may register the name when it loads, which
``osprey validate`` and ``osprey build`` cannot see. Both print one warning
that lists the names the connector registry holds. A dotted path and an unset
type draw none.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
import yaml
from click.testing import CliRunner

from osprey.cli.build_profile_deploy import (
    deploy_aware_config_warnings,
    unknown_control_system_type_warnings,
)
from osprey.cli.main import cli
from osprey_connectors.control_system import ControlSystemConnector
from osprey_connectors.factory import ConnectorFactory, register_builtin_connectors
from tests._builds import init_project, run_build

OPENING = "control_system.type is "


def _config(connector_type: Any) -> dict[str, Any]:
    return {"control_system": {"type": connector_type}}


def _builtin_names() -> list[str]:
    register_builtin_connectors()
    return ConnectorFactory.list_control_systems()


@pytest.mark.parametrize("name", ["epcis", "mock", "live_standin", "EPICS"])
def test_an_unknown_name_warns_with_the_known_names(name: str) -> None:
    (warning,) = unknown_control_system_type_warnings(_config(name))

    assert warning.startswith(f"{OPENING}{name!r}")
    assert "fine if an application of this deployment registers it" in warning
    listed = warning.rsplit(": ", 1)[1].rstrip(".").split(", ")
    assert listed == sorted(_builtin_names())


def test_the_dotted_spelling_warns_the_same() -> None:
    assert unknown_control_system_type_warnings(
        {"control_system.type": "epcis"}
    ) == unknown_control_system_type_warnings(_config("epcis"))


@pytest.mark.parametrize("name", _builtin_names())
def test_a_known_name_draws_no_warning(name: str) -> None:
    assert unknown_control_system_type_warnings(_config(name)) == []


def test_a_registered_name_is_known(monkeypatch: pytest.MonkeyPatch) -> None:
    """The names are the registry's own, so a registered one joins them."""
    registered: dict[str, type[ControlSystemConnector]] = {
        **ConnectorFactory._control_system_connectors,
        "site_connector": ControlSystemConnector,
    }
    monkeypatch.setattr(ConnectorFactory, "_control_system_connectors", registered)

    assert unknown_control_system_type_warnings(_config("site_connector")) == []
    (warning,) = unknown_control_system_type_warnings(_config("epcis"))
    assert "site_connector" in warning


def test_a_dotted_path_draws_no_warning() -> None:
    assert unknown_control_system_type_warnings(_config("mypackage.site.SiteConnector")) == []


@pytest.mark.parametrize(
    "config", [{}, {"control_system": {}}, _config(None), _config(""), {"control_system": None}]
)
def test_an_unset_type_draws_no_warning(config: dict[str, Any]) -> None:
    assert unknown_control_system_type_warnings(config) == []


def test_an_environment_reference_draws_no_warning() -> None:
    assert unknown_control_system_type_warnings(_config("${CONTROL_SYSTEM}")) == []


def test_the_warnings_both_commands_print_carry_it_once() -> None:
    warnings = deploy_aware_config_warnings(None, _config("epcis"), groups=())

    assert len([w for w in warnings if w.startswith(OPENING)]) == 1


def test_no_optional_driver_is_imported_to_learn_the_names() -> None:
    """A host without any control-system driver gets the same list.

    Both lists come from a fresh interpreter: this one's registry also holds
    what any other test registered in it.
    """
    without_drivers = (
        "import sys\n"
        "drivers = ('epics', 'p4p', 'tango', 'asyncua', 'doocs4py', 'pymongo')\n"
        "sys.modules.update(dict.fromkeys(drivers))\n"  # None makes `import` raise
    )
    code = (
        "from osprey.cli.build_profile_deploy import unknown_control_system_type_warnings as w\n"
        "print(*w({'control_system': {'type': 'epcis'}}))\n"
    )
    printed = []
    for prelude in ("", without_drivers):
        result = subprocess.run(
            [sys.executable, "-c", prelude + code], capture_output=True, text=True, timeout=120
        )
        assert result.returncode == 0, result.stderr
        printed.append(result.stdout)

    assert OPENING in printed[0] and "epics" in printed[0]
    assert printed[1] == printed[0]


@pytest.mark.slow
def test_validate_and_build_say_the_same_once(tmp_path: Path) -> None:
    repo = init_project(tmp_path, "demo", "demo")
    profile = repo / "profile.yml"
    data = yaml.safe_load(profile.read_text(encoding="utf-8"))
    data.setdefault("config", {})["control_system.type"] = "site_connector"
    profile.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    (expected,) = unknown_control_system_type_warnings(_config("site_connector"))

    validated = CliRunner().invoke(cli, ["validate", "--repo", str(repo)])
    built = run_build(repo)

    for result in (validated, built):
        assert result.exit_code == 0, result.output
        said = " ".join(result.output.split())
        assert said.count(f"⚠ {expected}") == 1
        assert said.count(OPENING) == 1
