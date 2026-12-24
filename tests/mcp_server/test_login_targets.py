"""A login's own targets: the machines it may be on, and "no control target" outside them.

``control_system.target_switch.targets`` in a login file names the only
targets that login may be on. The switch gate refuses any other; a login whose
record still sits outside the list (its start refused, or not answered yet) has
no control target, and every path that would build a connector for it refuses
with the start's reason instead of falling back to the deployment default.
Those paths are driven through their entry points in
``test_login_no_target_paths.py`` and, for the window in which the record is
ahead of the serving child, ``tests/integration/test_login_targets_pair.py``.

The build's checks of the key are pinned in ``tests/cli/test_login_start_key.py``.
"""

from __future__ import annotations

import pytest

from osprey.mcp_server.control_system import login_start, target_banner, target_state
from osprey.mcp_server.control_system import target_eligibility as te
from osprey_connectors import control_context
from osprey_connectors.control_context import ControlContext
from tests.mcp_server._report_root import state_root as state_root

_CONNECTORS = {
    "virtual_accelerator": {"gateways": {"read_only": {"address": "localhost", "port": 5074}}},
    "standin": {"gateways": {"read_only": {"address": "127.0.0.1", "port": 5094}}},
    "epics": {"gateways": {"read_only": {"address": "gw.example.org", "port": 5064}}},
}


def _config(targets: object = None, *, start: str | None = None) -> dict:
    """A rendered config defaulting to the simulator, with the login's own keys when given."""
    section: dict = {"type": "virtual_accelerator", "connector": dict(_CONNECTORS)}
    block: dict = {}
    if targets is not None:
        block["targets"] = targets
    if start is not None:
        block["start"] = start
    if block:
        section["target_switch"] = block
    return {"control_system": section}


def _refused(target: str, reason: str, detail: str) -> dict:
    return {
        "request_id": "r1",
        "target": target,
        "status": control_context.SWITCH_REFUSED,
        "reason": reason,
        "detail": detail,
    }


def _requests() -> list[dict]:
    paths = sorted(target_state.state_dir().glob(target_state.REQUEST_FILE_GLOB))
    return [body for body in (target_state.read_file(path) for path in paths) if body]


@pytest.fixture(autouse=True)
def _forget_the_parsed_record():
    control_context.invalidate_cache()
    yield
    control_context.invalidate_cache()


# -- the key ------------------------------------------------------------------


@pytest.mark.parametrize(
    ("config", "expected"),
    [
        (_config(), None),
        (_config(["live"]), ("live",)),
        (_config([" live ", "va", "live"]), ("live", "va")),
        ({"control_system.target_switch.targets": ["standin"]}, ("standin",)),
        # A malformed value permits no target, never every target.
        (_config("live"), ()),
        (_config([1]), ()),
        (None, None),
    ],
    ids=["unstated", "one", "padded-and-repeated", "dotted", "a-string", "not-words", "unreadable"],
)
def test_the_targets_are_read_from_the_render(config, expected):
    assert login_start.login_targets(config) == expected


@pytest.mark.parametrize(
    ("config", "expected"),
    [
        # A one-entry list leaving the default out is the start by itself.
        (_config(["live"]), "live"),
        # The default is in the list: the login starts at home.
        (_config(["va"]), None),
        (_config(["live", "va"]), None),
        # A stated start wins.
        (_config(["live", "standin"], start="standin"), "standin"),
        # Two targets without the default and no start: no guess.
        (_config(["live", "standin"]), None),
    ],
    ids=["implied", "home-only", "home-listed", "stated", "ambiguous"],
)
def test_the_effective_start(config, expected):
    assert login_start.effective_start(config) == expected


# -- the switch gate -----------------------------------------------------------


@pytest.mark.parametrize("direction", [te.DIRECTION_AWAY, te.DIRECTION_BACK])
def test_the_gate_refuses_a_target_outside_the_login_s_own(direction):
    verdict = te.evaluate_eligibility(_config(["live"]), "va", direction=direction)

    assert not verdict.eligible
    assert verdict.reason == login_start.REASON_NOT_LOGIN_TARGET
    assert "`live`" in verdict.detail and "`va`" in verdict.detail


def test_the_gate_does_not_judge_a_login_without_a_list():
    verdict = te.evaluate_eligibility(_config(), "va", direction=te.DIRECTION_BACK)

    assert verdict.reason != login_start.REASON_NOT_LOGIN_TARGET


# -- no control target -----------------------------------------------------------


def test_a_login_on_its_own_target_has_one():
    record = ControlContext(target="live", generation=1)

    assert login_start.no_control_target(_config(["live"]), record) is None


def test_a_login_without_a_list_always_has_one():
    assert login_start.no_control_target(_config(), ControlContext("va", 0)) is None


def test_a_refused_start_leaves_the_login_without_a_target_and_names_why():
    record = ControlContext(
        target="va",
        generation=0,
        last_switch=_refused("live", "target_unreachable", "The live gateway did not answer."),
    )

    none = login_start.no_control_target(_config(["live"]), record)

    assert none is not None
    assert (none.on, none.start, none.reason) == ("va", "live", "target_unreachable")
    assert "no control target" in none.sentence
    assert "target_unreachable" in none.sentence
    assert "The live gateway did not answer." in none.sentence
    assert "Nothing falls back" in none.sentence
    body = none.as_dict()
    assert body["reason"] == login_start.REASON_NO_CONTROL_TARGET
    assert body["start_refused"] == "target_unreachable"
    assert body["targets"] == ["live"]


def test_an_unanswered_start_says_so():
    none = login_start.no_control_target(_config(["live"]), ControlContext("va", 0))

    assert none is not None and none.reason is None
    assert "has not been answered yet" in none.sentence


def test_a_refusal_of_another_target_is_not_the_start_s():
    record = ControlContext("va", 0, last_switch=_refused("standin", "tier_never", "x"))

    none = login_start.no_control_target(_config(["live"]), record)

    assert none is not None and none.reason is None


def test_no_record_is_the_default_target():
    assert login_start.no_control_target(_config(["live"]), None) is not None
    assert login_start.no_control_target(_config(["va", "live"]), None) is None


def test_a_stamped_process_is_judged_by_its_stamp():
    assert login_start.no_control_target_at(_config(["live"]), "live", None) is None
    none = login_start.no_control_target_at(_config(["live"]), "va", None)
    assert none is not None and none.on == "va"


# -- the start is asked again while the login has no target -----------------------


def test_an_off_list_record_asks_for_the_start_at_any_generation():
    record = ControlContext(target="va", generation=4)

    request_id = login_start.request_login_start(record, _config(["live"]))

    assert request_id is not None
    assert [body["target"] for body in _requests()] == ["live"]


def test_a_switched_record_on_a_listed_target_asks_for_nothing():
    record = ControlContext(target="va", generation=4)

    assert login_start.request_login_start(record, _config(["live", "va"], start="live")) is None
    assert _requests() == []


# -- every reader refuses instead of falling back -----------------------------------


def _record_refusing_live(monkeypatch) -> None:
    record = ControlContext(
        "va", 0, last_switch=_refused("live", "operator_ack_missing", "No gateway ack.")
    )
    monkeypatch.setattr(control_context, "read_record", lambda *a, **k: record)


def test_a_script_is_refused_rather_than_routed_to_the_default(monkeypatch):
    import osprey.runtime as runtime

    _record_refusing_live(monkeypatch)
    monkeypatch.setattr(
        runtime, "_control_system_section", lambda: _config(["live"])["control_system"]
    )
    monkeypatch.setattr(runtime, "_stamped_target", lambda: None)
    monkeypatch.setattr(runtime, "_current_target_record", control_context.read_record)

    with pytest.raises(runtime.NoControlTargetError, match="operator_ack_missing"):
        runtime._refuse_without_a_target()


def test_baseline_pinned_tools_say_the_login_has_no_target(monkeypatch):
    _record_refusing_live(monkeypatch)
    monkeypatch.setattr(target_banner, "load_osprey_config", lambda: _config(["live"]))
    monkeypatch.setattr(target_banner, "resolve_control_target", lambda baseline: "va")

    situation = target_banner.resolve_target_situation()

    assert situation.switched
    refusal = target_banner.baseline_refusal("The plan lane", "Starting a plan", situation)
    assert refusal is not None
    message, _ = refusal
    assert message.startswith("Starting a plan is refused. The plan lane is not available")
    assert "no control target" in message and "operator_ack_missing" in message


def test_the_roster_offers_only_the_login_s_own_targets():
    from osprey.mcp_server.control_system.tools import control_target

    rows = control_target.target_rows(_config(["live"]), control_target="va", baseline="va")

    assert list(rows) == ["live"]


# -- an unreadable config does not lift a record on no target ----------------------


def _on_no_target() -> ControlContext:
    return ControlContext(
        target=None,
        generation=1,
        no_target=control_context.NoTarget(targets=("live",), start="live"),
    )


def test_the_record_answers_no_target_whatever_the_config(monkeypatch):
    record = _on_no_target()
    monkeypatch.setattr(control_context, "read_record", lambda *a, **k: record)

    def _unreadable():
        raise OSError("config.yml: permission denied")

    monkeypatch.setattr(target_banner, "load_osprey_config", _unreadable)

    for config in (None, "not a mapping", {}):
        stated = login_start.no_control_target(config, record)
        assert stated is not None and stated.targets == ("live",)
    assert target_banner._no_target(None) is not None
