"""The kinds of put a view states: a field address, a text, an array.

A view may serve the address of a record's field beside the record, a channel
that carries labels or free text, and a channel that carries an array. A put
of each kind is held for its own channel and gets its own verdict, as the view
states the channel: a field put never changes the record's value, a text is
taken only where it is a label or the channel is text, an array only whole.
A rebuild of the models drops every held value and serves the start value
again.

The served half, real clients against a real server, is
``tests/va/test_put_kinds_live.py``.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import pytest
from lume.exceptions import ReadOnlyError

from osprey_connectors.simulation.composite import Composite, WriteRefusedError
from osprey_connectors.simulation.view import SCHEMAS

RECORD = "ZZPK:M:SP"
#: Two field addresses of :data:`RECORD`: a number and a text.
FIELD_NUMBER = f"{RECORD}.HIGH"
FIELD_TEXT = f"{RECORD}.DESC"
#: A field address the view states as not writable.
FIELD_READ_ONLY = f"{RECORD}.RTYP"
MODE = "ZZPK:M:MODE"
TEXT = "ZZPK:M:NOTE"
#: A short text channel no seed states: it starts as the empty text.
BLANK = "ZZPK:M:BLANK"
#: A text channel the view states long: a character array of LONG_SIZE elements.
LONG_TEXT = "ZZPK:M:LONGNOTE"
WAVE = "ZZPK:M:WAVE"

LABELS = ["IDLE", "RUN", "FAULT"]
WAVE_SIZE = 6
LONG_SIZE = 120
#: The bytes of text a short channel holds, stated here and not read from the
#: code under test: a string record or field holds 40, the last the terminator.
SHORT_TEXT_BYTES = 39
#: The longest text a short channel holds, and the shortest it refuses.
FITS_SHORT = "s" * SHORT_TEXT_BYTES
OVER_SHORT = "s" * (SHORT_TEXT_BYTES + 1)

#: The scenario whose activation rebuilds the models.
REBUILD = "zz-pk-rebuild"

#: Every channel's start value, as the seeds state it.
START: dict[str, Any] = {
    RECORD: 2.5,
    FIELD_NUMBER: 9.0,
    FIELD_TEXT: "a setpoint",
    FIELD_READ_ONLY: "ao",
    MODE: "RUN",
    TEXT: "start",
    BLANK: "",
    LONG_TEXT: "a start text longer than a short text channel holds",
    WAVE: [0.5 * index for index in range(WAVE_SIZE)],
}


def _channel(address: str, *, writable: bool = True, **fields: Any) -> dict[str, Any]:
    return {
        "address": address,
        "role": "setpoint",
        "pair": None,
        "value_type": fields.pop("value_type", "float"),
        "unit": None,
        "description": None,
        "writable": writable,
        "value_range": fields.pop("value_range", None),
        "owner": "texture",
        "on": None,
        **fields,
    }


def write_view(root: Path) -> Path:
    """A view of texture channels, one per kind of put; returns the view directory."""
    channels = [
        _channel(RECORD, value_range=[-10.0, 10.0]),
        _channel(FIELD_NUMBER),
        _channel(FIELD_TEXT, value_type="string"),
        _channel(FIELD_READ_ONLY, value_type="string", writable=False),
        _channel(MODE, value_type="enum", options=LABELS),
        _channel(TEXT, value_type="string"),
        _channel(BLANK, value_type="string"),
        _channel(LONG_TEXT, value_type="string", shape=[LONG_SIZE]),
        _channel(WAVE, value_type="waveform", shape=[WAVE_SIZE]),
    ]
    documents = {
        "simulated_models.json": {"models": ["texture"]},
        "addresses.json": {
            "channels": sorted(channel["address"] for channel in channels),
            "status": [],
        },
        "variables.json": {
            "code": "ZZPK",
            "models": [
                {
                    "name": "texture",
                    "engine": "texture",
                    "simulated": True,
                    "deck": None,
                    "settings": {},
                    "wiring": [],
                }
            ],
            "channels": sorted(channels, key=lambda channel: channel["address"]),
        },
        "behaviours.json": {
            "behaviours": {name: {"start": value} for name, value in START.items() if name != BLANK}
        },
        "scenarios.json": {"scenarios": [{"name": "nominal"}, {"name": REBUILD}]},
    }
    view = root / "data" / "simulator"
    view.mkdir(parents=True)
    for name, document in documents.items():
        (view / name).write_text(
            json.dumps({"schema": SCHEMAS[name], **document}), encoding="utf-8"
        )
    return view


def activate(state_dir: Path, *names: str) -> None:
    """Write the active set, moving the file's modification time forward."""
    path = state_dir / "active_scenarios"
    before = path.stat().st_mtime_ns if path.exists() else 0
    path.write_text("".join(f"{name}\n" for name in ("nominal", *names)), encoding="utf-8")
    stamp = max(before + 1_000_000, path.stat().st_mtime_ns)
    os.utime(path, ns=(stamp, stamp))


@pytest.fixture
def state_dir(tmp_path: Path) -> Path:
    state = tmp_path / "state"
    state.mkdir()
    activate(state)
    return state


@pytest.fixture
def composite(tmp_path: Path, state_dir: Path) -> Composite:
    return Composite(write_view(tmp_path), state_dir=state_dir, model_log=False)


def _held(composite: Composite) -> dict[str, Any]:
    return composite.held(list(START))


def test_every_channel_starts_at_its_seed(composite: Composite) -> None:
    assert _held(composite) == START


class TestAFieldPut:
    def test_a_number_field_holds_its_own_value_and_leaves_the_record(
        self, composite: Composite
    ) -> None:
        composite.set({FIELD_NUMBER: 7.5})

        assert _held(composite) == {**START, FIELD_NUMBER: 7.5}

    def test_a_text_field_holds_its_own_value_and_leaves_the_record(
        self, composite: Composite
    ) -> None:
        composite.set({FIELD_TEXT: "main supply"})

        assert _held(composite) == {**START, FIELD_TEXT: "main supply"}

    def test_a_record_put_leaves_its_fields(self, composite: Composite) -> None:
        composite.set({RECORD: 4.0})

        assert _held(composite) == {**START, RECORD: 4.0}

    def test_a_field_takes_a_value_outside_the_records_band(self, composite: Composite) -> None:
        composite.set({FIELD_NUMBER: 50.0})

        assert composite.held([FIELD_NUMBER, RECORD]) == {FIELD_NUMBER: 50.0, RECORD: START[RECORD]}

    def test_a_text_for_a_number_field_is_refused(self, composite: Composite) -> None:
        with pytest.raises(WriteRefusedError, match="not a valid float") as refused:
            composite.set({FIELD_NUMBER: "high"})

        assert refused.value.address == FIELD_NUMBER
        assert _held(composite) == START

    def test_a_put_to_a_field_the_view_states_not_writable_is_refused(
        self, composite: Composite
    ) -> None:
        with pytest.raises(ReadOnlyError):
            composite.set({FIELD_READ_ONLY: "ai"})

        assert _held(composite) == START

    def test_a_field_the_view_does_not_serve_is_refused(self, composite: Composite) -> None:
        with pytest.raises(WriteRefusedError, match="not supported") as refused:
            composite.set({f"{RECORD}.LOW": 1.0})

        assert refused.value.address == f"{RECORD}.LOW"
        assert _held(composite) == START


class TestATextPut:
    def test_a_label_is_held_on_an_enumerated_channel(self, composite: Composite) -> None:
        composite.set({MODE: "FAULT"})

        assert _held(composite) == {**START, MODE: "FAULT"}

    def test_an_index_is_held_as_its_label(self, composite: Composite) -> None:
        composite.set({MODE: 0})

        assert composite.held([MODE]) == {MODE: "IDLE"}

    def test_a_text_that_is_no_label_is_refused(self, composite: Composite) -> None:
        with pytest.raises(WriteRefusedError, match="label not in") as refused:
            composite.set({MODE: "run"})

        assert refused.value.address == MODE
        assert _held(composite) == START

    def test_a_text_is_held_on_a_text_channel(self, composite: Composite) -> None:
        composite.set({TEXT: "0.1 second"})

        assert _held(composite) == {**START, TEXT: "0.1 second"}

    def test_an_empty_text_is_held(self, composite: Composite) -> None:
        composite.set({TEXT: ""})

        assert composite.held([TEXT]) == {TEXT: ""}

    def test_a_short_text_channel_holds_a_text_that_just_fits(self, composite: Composite) -> None:
        composite.set({TEXT: FITS_SHORT})

        assert _held(composite) == {**START, TEXT: FITS_SHORT}

    def test_a_text_too_long_for_a_short_channel_is_refused_whole(
        self, composite: Composite
    ) -> None:
        with pytest.raises(WriteRefusedError, match="at most 39 bytes for a short text") as refused:
            composite.set({TEXT: OVER_SHORT})

        assert refused.value.address == TEXT
        assert _held(composite) == START

    def test_the_length_of_a_text_is_counted_in_bytes(self, composite: Composite) -> None:
        # 20 two-byte characters are 40 bytes: one more than a short channel holds.
        with pytest.raises(WriteRefusedError, match="got 40"):
            composite.set({TEXT: "\u00e9" * 20})

        assert _held(composite) == START

    def test_a_long_text_channel_holds_what_a_short_one_refuses(self, composite: Composite) -> None:
        composite.set({LONG_TEXT: OVER_SHORT})

        assert _held(composite) == {**START, LONG_TEXT: OVER_SHORT}

    def test_a_long_text_channel_holds_one_byte_less_than_its_length(
        self, composite: Composite
    ) -> None:
        composite.set({LONG_TEXT: "t" * (LONG_SIZE - 1)})
        with pytest.raises(WriteRefusedError, match="at most 119 bytes") as refused:
            composite.set({LONG_TEXT: "u" * LONG_SIZE})

        assert refused.value.address == LONG_TEXT
        assert composite.held([LONG_TEXT]) == {LONG_TEXT: "t" * (LONG_SIZE - 1)}

    def test_a_number_for_a_text_channel_is_refused(self, composite: Composite) -> None:
        with pytest.raises(WriteRefusedError, match="expected a str") as refused:
            composite.set({TEXT: 3.0})

        assert refused.value.address == TEXT
        assert _held(composite) == START


class TestAnArrayPut:
    def test_an_array_is_held_whole(self, composite: Composite) -> None:
        wave = [1.0, -2.0, 3.5, 0.0, 1e-9, 6.0]

        composite.set({WAVE: wave})

        assert _held(composite) == {**START, WAVE: wave}

    def test_an_array_of_another_length_is_refused(self, composite: Composite) -> None:
        with pytest.raises(WriteRefusedError, match="expected 6 values") as refused:
            composite.set({WAVE: [1.0, 2.0]})

        assert refused.value.address == WAVE
        assert _held(composite) == START

    def test_an_array_with_an_element_that_is_no_finite_number_is_refused(
        self, composite: Composite
    ) -> None:
        with pytest.raises(WriteRefusedError, match="finite numbers only"):
            composite.set({WAVE: [1.0, 2.0, float("nan"), 4.0, 5.0, 6.0]})

        assert _held(composite) == START

    def test_a_number_for_an_array_channel_is_refused(self, composite: Composite) -> None:
        with pytest.raises(WriteRefusedError, match="expected a numeric list"):
            composite.set({WAVE: 1.0})

        assert _held(composite) == START


class TestOwnVerdicts:
    def test_a_refused_put_of_one_kind_leaves_the_puts_before_it(
        self, composite: Composite
    ) -> None:
        composite.set({FIELD_NUMBER: 7.5})
        composite.set({MODE: "IDLE"})
        with pytest.raises(WriteRefusedError):
            composite.set({WAVE: [1.0]})
        composite.set({TEXT: "after"})

        assert _held(composite) == {**START, FIELD_NUMBER: 7.5, MODE: "IDLE", TEXT: "after"}

    def test_one_refused_value_refuses_its_whole_batch(self, composite: Composite) -> None:
        with pytest.raises(WriteRefusedError) as refused:
            composite.set({FIELD_NUMBER: 7.5, MODE: "nope", TEXT: "x"})

        assert refused.value.address == MODE
        assert _held(composite) == START


class TestARebuild:
    @pytest.mark.parametrize(
        ("address", "value"),
        [
            pytest.param(FIELD_NUMBER, 7.5, id="number-field"),
            pytest.param(FIELD_TEXT, "main supply", id="text-field"),
            pytest.param(MODE, "FAULT", id="label"),
            pytest.param(TEXT, "0.1 second", id="text"),
            pytest.param(WAVE, [6.0, 5.0, 4.0, 3.0, 2.0, 1.0], id="array"),
        ],
    )
    def test_a_rebuild_drops_the_held_value_and_serves_the_start_value(
        self, composite: Composite, state_dir: Path, address: str, value: Any
    ) -> None:
        composite.set({address: value})
        assert composite.held([address]) == {address: value}

        activate(state_dir, REBUILD)

        assert _held(composite) == START
        activate(state_dir)
        assert _held(composite) == START

    def test_a_value_put_after_a_rebuild_is_held_again(
        self, composite: Composite, state_dir: Path
    ) -> None:
        composite.set({FIELD_NUMBER: 7.5})
        activate(state_dir, REBUILD)

        composite.set({FIELD_NUMBER: 8.5})

        assert _held(composite) == {**START, FIELD_NUMBER: 8.5}


def test_a_start_text_too_long_for_its_channel_fails_the_view(
    tmp_path: Path, state_dir: Path
) -> None:
    view = write_view(tmp_path)
    seeds = json.loads((view / "behaviours.json").read_text(encoding="utf-8"))
    seeds["behaviours"][TEXT] = {"start": OVER_SHORT}
    (view / "behaviours.json").write_text(json.dumps(seeds), encoding="utf-8")

    with pytest.raises(ValueError, match="at most 39 bytes for a short text"):
        Composite(view, state_dir=state_dir, model_log=False)
