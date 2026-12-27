"""The limits of a channel: the name they are looked up under, and the verdict on them.

EPICS spells one record several ways, so its writes are held to the entry of the
record whichever spelling the caller or the limits file uses, while the name that
is authorized and sent stays the caller's. On every other protocol a name ending
in ``.VAL`` is a channel of its own.
"""

from __future__ import annotations

import json
import sys
import time
import uuid
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from osprey_connectors import control_context
from osprey_connectors import write_authorization as wa
from osprey_connectors.control_system._base import WriteOutcome
from osprey_connectors.control_system._limits_validator import (
    ChannelLimitsConfig,
    LimitsValidator,
    mapping_config_lookup,
)
from osprey_connectors.errors import ChannelLimitsViolationError, RefusalReason
from osprey_connectors.factory import ConnectorFactory, register_builtin_connectors
from osprey_connectors.simulation.view import SCHEMAS
from osprey_connectors.v2.limits import LimitsVerdict, limits_verdicts
from osprey_connectors.write_authorization import (
    Approver,
    ChannelRange,
    Grant,
    _issue_grant,
    start_lease,
)
from osprey_connectors_tests._epics_fakes import (
    FakeAioca,
    FakeChannel,
    ca_connector,
    ca_reading,
    fake_p4p_module,
    install_fake_aioca,
    writes_enabled,  # noqa: F401 - fixture, used by name
)
from osprey_connectors_tests._fake_connector import FakeConnector
from osprey_connectors_tests._harness._control_context_fixtures import FIXTURE_IDENTITY
from osprey_connectors_tests._opcua_plant import NAMESPACE, SETPOINT, Plant
from osprey_connectors_tests._write_fakes import ARMED_TARGET, arm_switch


def _validator(mode: str = "exclusive", **entries: dict[str, Any]) -> LimitsValidator:
    """A validator over *entries*, each writable unless it says otherwise."""
    raw: dict[str, Any] = {name: {"writable": True, **entry} for name, entry in entries.items()}
    limits = {
        name: ChannelLimitsConfig(
            channel_address=name, **{k: v for k, v in entry.items() if k != "confirm"}
        )
        for name, entry in raw.items()
    }
    return LimitsValidator(limits, {"mode": mode}, raw)


def _epics(validator: LimitsValidator) -> tuple[Any, FakeAioca]:
    aioca = FakeAioca(default=FakeChannel(ca_reading(1.0)))
    return ca_connector(aioca=aioca, limits_validator=validator), aioca


def _sent(aioca: FakeAioca) -> list[tuple[str, Any]]:
    return [(name, value) for name, value, _ in aioca.puts]


@pytest.mark.usefixtures("writes_enabled")
class TestOneRecordOnEpics:
    """``X``, ``X.VAL`` and ``ca://X`` are one record, so one entry limits them all."""

    @pytest.mark.parametrize(
        ("listed", "written"),
        [
            ("X", "X.VAL"),
            ("X.VAL", "X"),
            ("X", "ca://X.VAL"),
            ("ca://X", "X"),
            (" X ", "X"),
            ("X.VAL", "X.VAL"),
        ],
    )
    @pytest.mark.parametrize("mode", ["optional", "exclusive"])
    async def test_a_write_is_held_to_the_records_limits(self, mode, listed, written):
        connector, aioca = _epics(_validator(mode, **{listed: {"max_value": 10.0}}))

        with pytest.raises(ChannelLimitsViolationError) as caught:
            await connector.write_channel(written, 50.0)
        assert caught.value.violation_type == "MAX_EXCEEDED"
        assert aioca.puts == []

        await connector.write_channel(written, 5.0)
        assert _sent(aioca) == [(written.removeprefix("ca://"), 5.0)]

    @pytest.mark.parametrize("field", ["X.DRVH", "X.DESC"])
    async def test_another_field_is_its_own_channel(self, field):
        optional, aioca = _epics(_validator("optional", X={"max_value": 10.0}))
        await optional.write_channel(field, 50.0)
        assert _sent(aioca) == [(field, 50.0)]

        exclusive, _ = _epics(_validator(X={"max_value": 10.0}))
        with pytest.raises(ChannelLimitsViolationError) as caught:
            await exclusive.write_channel(field, 5.0)
        assert caught.value.violation_type == "UNLISTED_CHANNEL"

    @pytest.mark.parametrize("batch", [False, True])
    async def test_the_records_step_is_measured_on_the_name_written(self, batch):
        connector, aioca = _epics(_validator(X={"max_value": 10.0, "max_step": 2.0}))

        async def write(value: float) -> Any:
            if batch:
                return (await connector.write_multiple_channels([("X.VAL", value)]))[0]
            return await connector.write_channel("X.VAL", value)

        if batch:
            assert "MAX_STEP_EXCEEDED" in (await write(9.0)).error_message
        else:
            with pytest.raises(ChannelLimitsViolationError, match="Step size"):
                await write(9.0)
        assert aioca.puts == []

        await write(2.0)
        assert _sent(aioca) == [("X.VAL", 2.0)]
        assert {name for call, name, _ in aioca.calls if call == "caget"} == {"X.VAL"}

    @pytest.mark.parametrize("batch", [False, True])
    async def test_the_records_confirm_policy_is_followed(self, batch):
        connector, _ = _epics(_validator(X={"max_value": 10.0, "confirm": False}))
        if batch:
            (result,) = await connector.write_multiple_channels([("X.VAL", 1.0)])
        else:
            result = await connector.write_channel("X.VAL", 1.0)
        assert (result.channel_address, result.outcome) == ("X.VAL", WriteOutcome.UNREQUESTED)

    @pytest.mark.parametrize("written", ["X", "X.VAL"])
    @pytest.mark.parametrize("batch", [False, True])
    async def test_two_entries_for_one_record_refuse_its_writes(self, batch, written):
        connector, aioca = _epics(
            _validator(
                "optional",
                X={"max_value": 10.0},
                **{"X.VAL": {"max_value": 99.0}, "OTHER": {"max_value": 10.0}},
            )
        )
        if batch:
            (result,) = await connector.write_multiple_channels([(written, 1.0)])
        else:
            result = await connector.write_channel(written, 1.0)

        assert (result.outcome, result.refusal_reason) == (
            WriteOutcome.REFUSED,
            RefusalReason.VALIDATION_ERROR,
        )
        assert "'X'" in result.error_message and "'X.VAL'" in result.error_message
        assert aioca.puts == []

        await connector.write_channel("OTHER", 1.0)
        assert _sent(aioca) == [("OTHER", 1.0)]

    async def test_a_batch_naming_one_record_twice_is_refused_whole(self):
        connector, aioca = _epics(_validator(X={"max_value": 10.0, "max_step": 1.0}))
        results = await connector.write_multiple_channels([("X", 0.0), ("X.VAL", 2.0)])
        assert [r.refusal_reason for r in results] == [RefusalReason.VALIDATION_ERROR] * 2
        assert aioca.puts == []


@pytest.mark.usefixtures("writes_enabled")
class TestAnAuthorizedBatch:
    """The authorization, the send and the result keep the caller's name."""

    @pytest.fixture(autouse=True)
    def _approved(self, writes_enabled, monkeypatch):  # noqa: ARG002, F811 - armed first
        record = control_context.read_record()
        assert record is not None and isinstance(record.switch_epoch, int)
        now = time.time_ns()
        grant = Grant(
            id=uuid.uuid4().hex,
            owner=FIXTURE_IDENTITY,
            holder=FIXTURE_IDENTITY,
            target=ARMED_TARGET,
            switch_epoch=record.switch_epoch,
            channels={"X.VAL": ChannelRange(0.0, 100.0)},
            steps=5,
            issued_at_ns=now,
            expires_at_ns=now + 3600 * 10**9,
            lease_s=60.0,
            approver=Approver(identity="alice", surface="chip", at_ns=now),
            label="run-1",
            revoked=None,
        )
        _issue_grant(grant)
        start_lease(grant.id)
        monkeypatch.setenv(wa.AUTHORIZATION_ENV_VAR, grant.id)

    async def test_it_lands_inside_the_records_limits_and_is_refused_above(self):
        connector, aioca = _epics(_validator("optional", X={"max_value": 10.0}))

        (landed,) = await connector.write_multiple_channels([("X.VAL", 1.0)])
        assert (landed.channel_address, landed.outcome) == ("X.VAL", WriteOutcome.CONFIRMED)
        assert _sent(aioca) == [("X.VAL", 1.0)]

        (refused,) = await connector.write_multiple_channels([("X.VAL", 50.0)])
        assert refused.refusal_reason is RefusalReason.LIMITS
        assert _sent(aioca) == [("X.VAL", 1.0)]

    async def test_the_records_other_name_is_not_authorized(self):
        connector, aioca = _epics(_validator("optional", X={"max_value": 10.0}))
        (refused,) = await connector.write_multiple_channels([("X", 1.0)])
        assert refused.verdict_reason == "auth_channel"
        assert aioca.puts == []


@pytest.mark.usefixtures("writes_enabled")
class TestOtherProtocols:
    @pytest.mark.parametrize("batch", [False, True])
    async def test_a_val_suffix_names_another_channel(self, batch):
        connector = FakeConnector()
        await connector.connect({})
        connector._limits_validator = _validator(Y={"max_value": 10.0})

        if batch:
            (result,) = await connector.write_multiple_channels([("Y.VAL", 1.0)])
            assert "UNLISTED_CHANNEL" in result.error_message
        else:
            with pytest.raises(ChannelLimitsViolationError) as caught:
                await connector.write_channel("Y.VAL", 1.0)
            assert caught.value.violation_type == "UNLISTED_CHANNEL"
        assert connector._state == {}


# ---------------------------------------------------------------------------
# The verdict, held against the write it speaks for
# ---------------------------------------------------------------------------

EXCLUSIVE = {"enabled": True, "mode": "exclusive"}
OPTIONAL = {"enabled": True, "mode": "optional"}
OFF = {"enabled": False, "mode": "exclusive"}
TEN = {"min_value": 0.0, "max_value": 10.0, "writable": True}


def _config(
    root: Path,
    limits_checking: object,
    entries: object = None,
    *,
    section: dict[str, Any] | None = None,
    block: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """A deployment's configuration, and the limits file *entries* beside it.

    *entries* is the file's content, a string for one that is not JSON, and
    ``None`` for a deployment that names no file.
    """
    checking = limits_checking
    if entries is not None:
        assert isinstance(limits_checking, dict)
        checking = {**limits_checking, "database_path": "limits.json"}
        text = entries if isinstance(entries, str) else json.dumps(entries)
        (root / "limits.json").write_text(text, encoding="utf-8")
    section = section or {"type": "virtual_accelerator"}
    return {
        "control_system": {
            "writes": "allowed",
            "limits_checking": checking,
            "connector": {section["type"]: block or {}},
            **section,
        }
    }


def _verdict(root: Path, config: object, channel: str, target: str = "va") -> LimitsVerdict:
    verdicts = limits_verdicts(
        [channel], target=target, config=config, config_path=root / "config.yml"
    )
    assert list(verdicts) == [channel]
    return verdicts[channel]


async def _connected(monkeypatch, root: Path, config: dict[str, Any], target: str = "va") -> Any:
    """The connector this configuration builds for *target*, its writes allowed."""
    arm_switch(monkeypatch, root / "armed-data", target)
    lookup = mapping_config_lookup(config)
    monkeypatch.setattr(
        "osprey_connectors.config.get_config_value",
        lambda key, default=None, _config_path=None: lookup(key, default),
    )
    monkeypatch.setattr(
        "osprey_connectors.config.default_config_path", lambda: str(root / "config.yml")
    )
    register_builtin_connectors()
    return await ConnectorFactory.create_control_system_connector(
        config["control_system"], control_target=target
    )


async def _written(connector: Any, channel: str, value: object) -> bool:
    """Whether a real write goes out."""
    try:
        result = await connector.write_channel(channel, value)
    except (ChannelLimitsViolationError, ValueError):
        return False
    return result.outcome is not WriteOutcome.REFUSED


async def _allowed(verdict: LimitsVerdict, connector: Any, channel: str, value: Any) -> bool:
    """Whether *verdict* lets *value* through, as a caller would read it."""
    if verdict.reason is not None:
        return False
    if verdict.numeric and not isinstance(value, float):
        return False
    if verdict.low is not None and value < verdict.low:
        return False
    if verdict.high is not None and value > verdict.high:
        return False
    if verdict.largest_step is None:
        return True
    held = (await connector.read_channel(channel)).value
    return abs(value - held) <= verdict.largest_step


async def _agree(verdict: LimitsVerdict, connector: Any, channel: str) -> None:
    for value in (1.0, -5.0, 5.0, 10.0, 50.0):
        expected = await _allowed(verdict, connector, channel, value)
        assert await _written(connector, channel, value) is expected, value


#: Limits checking, the limits file, the channel written, the state told.
CASES = {
    "listed": (EXCLUSIVE, {"X": TEN}, "X", "known"),
    "one-sided-high": (EXCLUSIVE, {"X": {"max_value": 10.0, "writable": True}}, "X", "known"),
    "one-sided-low": (OPTIONAL, {"X": {"min_value": 0.0, "writable": True}}, "X", "known"),
    "stepped": (EXCLUSIVE, {"X": {**TEN, "max_step": 4.0}}, "X", "known"),
    "step-alone": (EXCLUSIVE, {"X": {"max_step": 4.0, "writable": True}}, "X", "known"),
    "no-number": (EXCLUSIVE, {"X": {"writable": True}}, "X", "known"),
    "not-writable": (OPTIONAL, {"X": {**TEN, "writable": False}}, "X", "known"),
    "unlisted-exclusive": (EXCLUSIVE, {"X": TEN}, "Z", "refused"),
    "unlisted-optional": (OPTIONAL, {"X": TEN}, "Z", "none"),
    "unlisted-no-mode": ({"enabled": True}, {"X": TEN}, "Z", "refused"),
    "optional-no-file": (OPTIONAL, None, "X", "none"),
    "exclusive-no-file": (EXCLUSIVE, None, "X", "unreadable"),
    "off-no-file": (OFF, None, "X", "none"),
    "no-limits-checking": ({}, None, "X", "none"),
    "file-not-json": (OPTIONAL, "{", "X", "unreadable"),
    "file-one-bad-entry": (OPTIONAL, {"X": TEN, "Z": {"max_value": 1.0}}, "X", "unreadable"),
    "checking-not-readable": ({"enabled": "true"}, None, "X", "unreadable"),
    "checking-no-block": ("on", None, "X", "unreadable"),
}

#: The same on EPICS, where one record has several spellings.
EPICS_CASES = {
    "val-of-listed": (OPTIONAL, {"X": TEN}, "X.VAL", "known"),
    "listed-as-val": (EXCLUSIVE, {"X.VAL": TEN}, "X", "known"),
    "scheme": (OPTIONAL, {"X": TEN}, "ca://X.VAL", "known"),
    "padded": (OPTIONAL, {"X": TEN}, " X ", "known"),
    "both-spellings": (OPTIONAL, {"X": TEN, "X.VAL": TEN}, "X", "refused"),
    "both-spellings-val": (EXCLUSIVE, {"X": TEN, "X.VAL": TEN}, "X.VAL", "refused"),
    "other-field": (OPTIONAL, {"X": TEN}, "X.DRVH", "none"),
    "other-field-exclusive": (EXCLUSIVE, {"X": TEN}, "X.DRVH", "refused"),
    "pva": (OPTIONAL, {"IMG:X": TEN}, "IMG:X", "refused"),
    "pva-scheme": (OFF, None, "ca://IMG:X", "refused"),
    "pva-and-file-unreadable": (EXCLUSIVE, "{", "IMG:X", "refused"),
}


class TestTheVerdictIsTheWrite:
    @pytest.mark.parametrize(
        ("checking", "entries", "channel", "state"),
        [*CASES.values(), *EPICS_CASES.values()],
        ids=[*CASES, *EPICS_CASES],
    )
    async def test_on_epics(self, monkeypatch, tmp_path, checking, entries, channel, state):
        config = _config(tmp_path, checking, entries, block={"pva_channels": ["IMG:*"]})
        aioca = install_fake_aioca(monkeypatch)
        aioca.default = FakeChannel(ca_reading(1.0))
        p4p = fake_p4p_module()
        monkeypatch.setitem(sys.modules, "p4p", p4p)
        monkeypatch.setitem(sys.modules, "p4p.client", p4p.client)
        monkeypatch.setitem(sys.modules, "p4p.client.thread", p4p.client.thread)

        verdict = _verdict(tmp_path, config, channel)
        assert verdict.state == state
        connector = await _connected(monkeypatch, tmp_path, config)
        try:
            await _agree(verdict, connector, channel)
        finally:
            await connector.disconnect()

    @pytest.mark.parametrize(
        ("checking", "entries", "channel", "state"),
        [
            *CASES.values(),
            (EXCLUSIVE, {"X": TEN}, "X.VAL", "refused"),
            (OPTIONAL, {"X": TEN}, "X.VAL", "none"),
            (EXCLUSIVE, {"X": TEN, "X.VAL": {**TEN, "max_value": 5.0}}, "X.VAL", "known"),
        ],
        ids=[*CASES, "val-exclusive", "val-optional", "val-listed"],
    )
    async def test_on_the_simulator_in_process(
        self, monkeypatch, tmp_path, checking, entries, channel, state
    ):
        config = _config(
            tmp_path,
            checking,
            entries,
            block={"serving": "in_process", "simulator_view": str(_view(tmp_path))},
        )
        verdict = _verdict(tmp_path, config, channel)
        assert verdict.state == state
        connector = await _connected(monkeypatch, tmp_path, config)
        try:
            await _agree(verdict, connector, channel)
        finally:
            await connector.disconnect()

    async def test_on_opc_ua(self, monkeypatch, tmp_path):
        """Index and URI are told apart by a session alone, so the verdict refuses there."""
        plant = Plant()
        await plant.start()
        by_index = f"ns={plant.index};s=Q1.Setpoint"
        try:
            for listed, channel, checking, state in (
                (SETPOINT, SETPOINT, EXCLUSIVE, "known"),
                (by_index, by_index, OPTIONAL, "known"),
                (by_index, f" ns=0{plant.index};s=Q1.Setpoint", OPTIONAL, "known"),
                (f"nsu={NAMESPACE};s=Q1.Current", SETPOINT, EXCLUSIVE, "refused"),
                (f"nsu={NAMESPACE};s=Q1.Current", SETPOINT, OPTIONAL, "none"),
                (f"ns={plant.index + 1};s=Q1.Setpoint", by_index, OPTIONAL, "none"),
                (SETPOINT, "Q1.Setpoint", OPTIONAL, "refused"),
                (SETPOINT, by_index, OPTIONAL, "unreadable"),
                (by_index, SETPOINT, OPTIONAL, "unreadable"),
            ):
                config = _config(
                    tmp_path,
                    checking,
                    {listed: TEN},
                    section={"type": "opcua"},
                    block=plant.block(),
                )
                verdict = _verdict(tmp_path, config, channel, "live")
                assert verdict.state == state, (listed, channel)
                if state == "unreadable":
                    assert listed in (verdict.reason or "")
                    continue
                connector = await _connected(monkeypatch, tmp_path, config, "live")
                try:
                    await _agree(verdict, connector, channel)
                finally:
                    await connector.disconnect()
        finally:
            await plant.stop()


def _view(root: Path) -> Path:
    """A simulator view that serves ``X``, ``X.VAL`` and ``Z`` as three setpoints."""
    channels = ["X", "X.VAL", "Z"]
    documents: dict[str, dict[str, Any]] = {
        "simulated_models.json": {"models": ["texture"]},
        "addresses.json": {"channels": channels, "status": []},
        "variables.json": {
            "code": "SIM",
            "models": [
                {
                    "name": "texture",
                    "engine": "texture",
                    "simulated": True,
                    "settings": {},
                    "deck": None,
                    "wiring": [],
                }
            ],
            "channels": [
                {
                    "address": address,
                    "role": "setpoint",
                    "pair": address,
                    "value_type": "float",
                    "unit": None,
                    "description": None,
                    "writable": True,
                    "value_range": None,
                    "owner": "texture",
                    "on": None,
                }
                for address in channels
            ],
        },
        "behaviours.json": {"behaviours": {address: {"start": 1.0} for address in channels}},
        "scenarios.json": {"scenarios": [{"name": "nominal"}]},
    }
    directory = root / "data" / "simulator"
    directory.mkdir(parents=True)
    for name, document in documents.items():
        (directory / name).write_text(json.dumps({"schema": SCHEMAS[name], **document}))
    (root / "config.yml").write_text(json.dumps({"project_root": str(root)}))
    return directory


class TestWhatTheVerdictTells:
    def test_the_entry_as_the_file_states_it(self, tmp_path):
        config = _config(tmp_path, EXCLUSIVE, {"X": {"max_value": 10, "writable": True}})
        assert _verdict(tmp_path, config, "X") == LimitsVerdict(
            state="known", high=10.0, writable=True
        )

    @pytest.mark.parametrize(
        ("entry", "numeric"),
        [
            ({}, False),
            ({"min_value": 0.0}, True),
            ({"max_value": 0.0}, True),
            ({"max_step": 1.0}, True),
        ],
    )
    def test_a_channel_without_a_numeric_limit_is_not_a_number(self, tmp_path, entry, numeric):
        config = _config(tmp_path, EXCLUSIVE, {"X": {"writable": True, **entry}})
        assert _verdict(tmp_path, config, "X").numeric is numeric

    def test_a_channel_marked_not_writable_keeps_its_limits(self, tmp_path):
        config = _config(tmp_path, OPTIONAL, {"X": {**TEN, "writable": False}})
        verdict = _verdict(tmp_path, config, "X")
        assert (verdict.low, verdict.high, verdict.writable) == (0.0, 10.0, False)
        assert "not writable" in (verdict.reason or "")

    def test_a_refusal_names_the_key_that_answered(self, tmp_path):
        config = _config(tmp_path, OPTIONAL, {"X": TEN}, block={"limits_checking": EXCLUSIVE})
        key = "control_system.connector.virtual_accelerator.limits_checking.mode"
        assert key in (_verdict(tmp_path, config, "Z").reason or "")

    def test_two_entries_for_one_record_are_both_named(self, tmp_path):
        config = _config(tmp_path, OPTIONAL, {"X": TEN, "X.VAL": TEN})
        reason = _verdict(tmp_path, config, "X").reason or ""
        assert "'X'" in reason and "'X.VAL'" in reason

    @pytest.mark.parametrize("limit", ["NaN", "1" + "0" * 400])
    def test_a_limit_that_is_no_number_is_unreadable(self, tmp_path, limit):
        config = _config(tmp_path, OPTIONAL, f'{{"X": {{"max_value": {limit}, "writable": true}}}}')
        verdict = _verdict(tmp_path, config, "X")
        assert verdict.state == "unreadable"
        assert "'X'" in (verdict.reason or "")

    def test_each_target_is_judged_by_its_own_mode(self, tmp_path):
        config = _config(tmp_path, EXCLUSIVE, {"X": TEN}, section={"type": "epics"})
        config["control_system"]["connector"]["virtual_accelerator"] = {"limits_checking": OPTIONAL}
        assert _verdict(tmp_path, config, "Z", "live").state == "refused"
        assert _verdict(tmp_path, config, "Z", "va").state == "none"

    def test_only_the_configuration_given_is_read(self, monkeypatch, tmp_path):
        def refuse(*_args, **_kwargs):
            raise AssertionError("the process-wide configuration was read")

        monkeypatch.setattr("osprey_connectors.config.get_config_value", refuse)
        monkeypatch.setattr("osprey_connectors.config.default_config_path", refuse)
        monkeypatch.setenv("CONFIG_FILE", str(tmp_path / "elsewhere" / "config.yml"))
        config = _config(tmp_path, EXCLUSIVE, {"X": TEN})
        assert _verdict(tmp_path, config, "X").high == 10.0

    def test_every_channel_asked_has_an_answer_from_one_read(self, monkeypatch, tmp_path):
        reads = []
        load = LimitsValidator._load_limits_database
        monkeypatch.setattr(
            LimitsValidator, "_load_limits_database", lambda path: reads.append(path) or load(path)
        )
        config = _config(tmp_path, OPTIONAL, {"X": TEN})
        verdicts = limits_verdicts(
            iter(["X", "X.VAL", "Z"]),
            target="va",
            config=config,
            config_path=tmp_path / "config.yml",
        )
        assert [(name, v.state) for name, v in verdicts.items()] == [
            ("X", "known"),
            ("X.VAL", "known"),
            ("Z", "none"),
        ]
        assert len(reads) == 1

    @pytest.mark.parametrize(
        "fields",
        [
            {"state": "known"},
            {"state": "known", "writable": False},
            {"state": "none", "reason": "no"},
            {"state": "none", "high": 1.0},
            {"state": "refused"},
            {"state": "unreadable", "writable": True, "reason": "no"},
        ],
    )
    def test_a_verdict_that_contradicts_itself_is_refused(self, fields):
        with pytest.raises(ValidationError):
            LimitsVerdict(**fields)


class TestWithoutAWriteToCompare:
    """Where the verdict is stricter than the write, or no connector is built to make one."""

    @pytest.mark.parametrize(
        ("entries", "channel", "state", "allows"),
        [
            ({"X": TEN}, "X", "known", True),
            ({"X": TEN}, "X.VAL", "known", True),
            ({"X": {**TEN, "writable": False}}, "X", "known", False),
            ({"X": TEN}, "Z", "none", True),
            ("{", "X", "unreadable", False),
        ],
    )
    def test_a_limits_file_binds_with_checking_off(self, tmp_path, entries, channel, state, allows):
        verdict = _verdict(tmp_path, _config(tmp_path, OFF, entries), channel)
        assert (verdict.state, verdict.reason is None) == (state, allows)
        if state == "known":
            assert verdict.high == 10.0

    def test_a_configured_file_that_is_missing_is_unreadable_with_checking_off(self, tmp_path):
        config = _config(tmp_path, OFF, {"X": TEN})
        (tmp_path / "limits.json").unlink()
        verdict = _verdict(tmp_path, config, "X")
        assert verdict.state == "unreadable"
        assert "limits.json" in (verdict.reason or "")

    @pytest.mark.parametrize("config", [None, "text", object(), {"control_system": ["epics"]}])
    def test_a_configuration_that_cannot_be_read(self, tmp_path, config):
        assert _verdict(tmp_path, config, "X").state == "unreadable"

    @pytest.mark.parametrize(
        ("section", "target"),
        [
            ({"type": "epics"}, "nowhere"),
            ({"type": "virtual_accelerator"}, "live"),
            ({"type": "epics", "connector": None}, "live"),
            ({"type": "epics", "connector": {"epics": []}}, "live"),
            ({"type": "epics", "connector": {"epics": {"pva_channels": 5}}}, "live"),
        ],
    )
    def test_a_target_no_connector_is_built_for_is_refused(self, tmp_path, section, target):
        config = _config(tmp_path, OPTIONAL, {"X": TEN}, section=section)
        verdict = _verdict(tmp_path, config, "X", target)
        assert verdict.state == "refused" and verdict.reason

    @pytest.mark.parametrize(
        ("listed", "channel", "state"),
        [
            (["X"], "X", "known"),
            (["X"], "Z", "none"),
            (["X"], "X.VAL", "unreadable"),
            (["X", "X.VAL"], "X", "unreadable"),
            (["ns=2;s=A"], "nsu=urn:a;s=A", "unreadable"),
            (["ns=2;s=A"], "ns=3;s=A", "none"),
            (["X"], "IMG:X", "refused"),
        ],
    )
    def test_a_connector_class_of_the_facilitys_own(self, tmp_path, listed, channel, state):
        """It may extend any of ours, so an entry it may find under another name is not passed by."""
        config = _config(
            tmp_path,
            OPTIONAL,
            dict.fromkeys(listed, TEN),
            section={"type": "facility.SiteConnector"},
            block={"pva_channels": "IMG:*"},
        )
        assert _verdict(tmp_path, config, channel, "live").state == state
