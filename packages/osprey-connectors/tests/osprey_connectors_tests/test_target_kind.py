"""One target kind, read from the deployment's configuration.

``live`` is ``real`` and ``va`` is ``virtual``. ``standin`` is ``rehearsal``
where the configuration shows the endpoint to be the deployment's own stand-in
(a stand-in port stated under ``services:``, every gateway of the stand-in's
block dialled on loopback at that port), and ``real`` otherwise. Every reader that holds the config asks
:func:`target_kind`; the directory, alarm and archive specs carry its answer.
"""

from __future__ import annotations

from typing import Any

import pytest

from osprey_connectors.service_targets import service_targets
from osprey_connectors.types import TARGET_LIVE, TARGET_STANDIN, TARGET_VA, target_kind

PORT = 5094


def _config(
    *, standin_port: int | None = PORT, host: str = "localhost", port: int = PORT
) -> dict[str, Any]:
    config: dict[str, Any] = {
        "control_system": {
            "type": "virtual_accelerator",
            "connector": {
                "virtual_accelerator": {"serving": "container"},
                "epics": {"gateways": {"read_only": {"address": "gw.facility", "port": 5064}}},
                "live_standin": {"gateways": {"read_only": {"address": host, "port": port}}},
            },
        },
        "channel_directory": {
            "type": "facility_directory",
            "alarm_state": {"type": "facility_alarms"},
        },
    }
    if standin_port is not None:
        config["services"] = {"live_standin": {"port": standin_port}}
    return config


def test_live_is_real_and_va_is_virtual() -> None:
    config = _config()
    assert target_kind(config, TARGET_LIVE) == "real"
    assert target_kind(config, TARGET_VA) == "virtual"


def test_the_deployments_own_standin_is_rehearsal() -> None:
    assert target_kind(_config(), TARGET_STANDIN) == "rehearsal"


def _split() -> dict[str, Any]:
    config = _config()
    gateways = config["control_system"]["connector"]["live_standin"]["gateways"]
    gateways["write_access"] = {"address": "localhost", "port": 5099}
    return config


def _portless() -> dict[str, Any]:
    config = _config()
    config["control_system"]["connector"]["live_standin"]["gateways"]["read_only"].pop("port")
    return config


@pytest.mark.parametrize(
    "config",
    [
        _config(standin_port=None),
        _config(port=5064),
        _config(host="gw.facility"),
        _split(),
        _portless(),
    ],
    ids=["no-standin-built", "other-port", "not-loopback", "rows-disagree", "no-port"],
)
def test_a_standin_the_config_does_not_vouch_for_counts_as_real(config: dict[str, Any]) -> None:
    assert target_kind(config, TARGET_STANDIN) == "real"


@pytest.mark.parametrize("config", [None, {}, "nope", {"control_system": 3}])
def test_an_unreadable_config_never_raises(config: object) -> None:
    assert target_kind(config, TARGET_STANDIN) in (None, "real")


def test_an_unknown_target_has_no_kind() -> None:
    assert target_kind(_config(), "nope") is None


@pytest.mark.parametrize(
    ("config", "rehearsal"),
    [(_config(), True), (_config(port=5064), False)],
    ids=["own-standin", "standin-on-another-endpoint"],
)
def test_the_directory_and_alarm_specs_carry_the_same_kind(
    config: dict[str, Any], rehearsal: bool
) -> None:
    table = service_targets(config)
    for row in ("directory", "alarm_state"):
        spec = table[row][TARGET_STANDIN]
        assert spec is not None
        assert spec.rehearsal is rehearsal, row
        live = table[row][TARGET_LIVE]
        assert live is not None
        assert live.rehearsal is False
