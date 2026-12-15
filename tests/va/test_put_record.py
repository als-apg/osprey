"""The put record, without a server.

The record is taken at the entry of the driver's ``write`` and closed with the
verdict of the put's pass. Here the driver's ``write`` is a stand-in that does
what the stock one does with a put -- refuse it, or hand it on through the
runner's enqueue -- so every case runs where the Channel Access server library
does not load. The served half, real clients against a real server, is
``tests/va/test_put_record_live.py``.
"""

from __future__ import annotations

import json
import math
import struct
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from osprey.services.virtual_accelerator.serving import put_record
from osprey.services.virtual_accelerator.serving.put_record import (
    ACCEPTED,
    INDEX_OUT_OF_RANGE,
    READ_ONLY,
    REFUSED,
    PutRecord,
    PutRecorder,
    decode_value,
    encode_value,
    read_put_record,
)
from osprey.services.virtual_accelerator.serving.step_clock import StepClock
from tests.va._collection import assert_module_collected
from tests.va.test_runner_emitted_post import serving  # noqa: F401 - the fixture

#: Floor for this module's own test count.
MIN_COLLECTED_TESTS = 20

SETPOINT = "ZZPR:M:SP"
READING = "ZZPR:M:RB"
MODE = "ZZPR:T:MODE"
WAVE = "ZZPR:T:WAVE"
MARKER = "ZZPR:T:MARK"
FLOAT = {"type": "float", "count": 1}


class _Clock:
    """A clock that moves one second per reading."""

    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        self.now += 1.0
        return self.now


class _Driver:
    """What the stock driver's ``write`` does with a put, and no server.

    A read-only name and an index that names no state are refused with
    ``False``; any other put is clamped into ``band`` and handed on through
    ``enqueue``. The handed-on puts wait in ``queued`` until :meth:`serve`
    completes them, as a pass does.
    """

    def __init__(self, recorder: PutRecorder | None, band: tuple[float, float] = (-10.0, 10.0)):
        self.recorder = recorder
        self.band = band
        self.queued: list[tuple[dict[str, Any], Callable[[str | None], None] | None]] = []
        self.completed: list[tuple[str, str | None]] = []

    def enqueue(self, values: dict[str, Any], done: Callable[[str | None], None] | None) -> None:
        if self.recorder is not None:
            done = self.recorder.enqueue(values, done)
        self.queued.append((values, done))

    def _write(self, reason: str, value: Any) -> bool:
        if reason == READING:
            return False
        if reason == MODE:
            if not 0 <= value < 3:
                return False
            value = ("IDLE", "RUN", "FAULT")[value]
        elif isinstance(value, float):
            value = min(max(value, self.band[0]), self.band[1])
        self.enqueue(
            {reason: {"value": value, "ts": 0.0}},
            lambda error: self.completed.append((reason, error)),
        )
        return True

    def write(self, reason: str, value: Any) -> bool:
        if self.recorder is None:
            return self._write(reason, value)
        result: bool = self.recorder.write(
            reason,
            value,
            write=self._write,
            native_type=FLOAT,
            cause=lambda name, _value: READ_ONLY if name == READING else INDEX_OUT_OF_RANGE,
        )
        return result

    def serve(self, error: str | None = None) -> None:
        """Complete the oldest handed-on put with ``error``."""
        _, done = self.queued.pop(0)
        if done is not None:
            done(error)


@pytest.fixture
def path(tmp_path: Path) -> Path:
    return tmp_path / "puts.jsonl"


@pytest.fixture
def record(path: Path) -> PutRecord:
    return PutRecord(path, marker=MARKER, clock=_Clock())


@pytest.fixture
def driver(record: PutRecord) -> _Driver:
    return _Driver(PutRecorder(record))


def _lines(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


class TestTheValues:
    @pytest.mark.parametrize(
        "value",
        [0.1, -0.0, 1e-320, math.inf, 7, -3, True, "", "RUN", "0.1 second", [1.5, 2.5], [1, "a"]],
    )
    def test_a_value_comes_back_as_it_went_in(self, value: Any) -> None:
        back = decode_value(json.loads(json.dumps(encode_value(value))))

        assert back == value and type(back) is type(value)
        if isinstance(value, float):
            assert math.copysign(1.0, back) == math.copysign(1.0, value)

    def test_a_float_is_written_as_the_bits_of_its_double(self) -> None:
        assert encode_value(0.1) == {"type": "float", "bits": "3fb999999999999a"}

    def test_a_not_a_number_keeps_its_bits(self) -> None:
        payload = struct.unpack(">d", bytes.fromhex("7ff8000000000abc"))[0]

        assert encode_value(payload)["bits"] == "7ff8000000000abc"

    def test_a_text_is_written_as_its_bytes(self) -> None:
        assert encode_value("5 Hz µ") == {"type": "text", "bytes": "5 Hz µ".encode().hex()}

    def test_an_array_holds_every_element(self) -> None:
        wave = [float(index) / 7 for index in range(500)]

        encoded = encode_value(wave)

        assert len(encoded["items"]) == 500
        assert decode_value(encoded) == wave

    def test_an_array_object_is_written_element_by_element(self) -> None:
        np = pytest.importorskip("numpy")

        assert decode_value(encode_value(np.array([1.0, 2.0, 4.0]))) == [1.0, 2.0, 4.0]
        assert encode_value(np.float64(0.1)) == encode_value(0.1)

    def test_a_value_of_no_known_kind_is_written_as_its_text(self) -> None:
        assert encode_value(None) == {"type": "other", "text": "None"}

    def test_a_value_this_module_did_not_write_is_refused(self) -> None:
        with pytest.raises(ValueError, match="not a put record value"):
            decode_value({"type": "double", "value": 1.0})


class TestTheFile:
    def test_the_header_says_what_the_record_cannot_hold(self, record: PutRecord) -> None:
        header = _lines(record.path)[0]

        assert header["record"] == "puts" and header["version"] == put_record.VERSION
        assert header["marker"] == MARKER
        assert header["absent"] == ["request type", "wait kind"]

    def test_the_header_says_which_puts_the_record_holds(self, record: PutRecord) -> None:
        header = _lines(record.path)[0]

        assert header["scope"] == put_record.SCOPE
        assert "PVAccess put is not recorded" in header["scope"]

    def test_no_refused_put_carries_an_applied_value(self, driver: _Driver, path: Path) -> None:
        driver.write(READING, 3.0)
        driver.write(SETPOINT, 4.0)
        driver.serve("refused by the model")
        driver.write(SETPOINT, 5.0)
        driver.serve()

        by_driver, by_model, accepted = read_put_record(path)

        assert (by_driver["verdict"], by_driver["offered"], by_driver["applied"]) == (
            REFUSED,
            None,
            None,
        )
        assert (by_model["verdict"], by_model["applied"]) == (REFUSED, None)
        assert decode_value(by_model["offered"]) == 4.0
        assert accepted["verdict"] == ACCEPTED
        assert decode_value(accepted["offered"]) == decode_value(accepted["applied"]) == 5.0

    def test_a_put_is_one_received_line_and_one_closed_line(
        self, driver: _Driver, path: Path
    ) -> None:
        driver.write(SETPOINT, 2.5)
        assert [line.get("event") for line in _lines(path)] == [None, "received"]

        driver.serve()

        received, closed = _lines(path)[1:]
        assert received["address"] == SETPOINT and received["native_type"] == FLOAT
        assert decode_value(received["received"]) == 2.5
        assert closed["seq"] == received["seq"] == 1
        assert closed["verdict"] == ACCEPTED and closed["cause"] is None
        assert decode_value(closed["applied"]) == decode_value(closed["offered"]) == 2.5

    def test_the_verdict_is_in_the_file_before_the_put_completes(
        self, driver: _Driver, path: Path
    ) -> None:
        seen: list[str | None] = []
        driver.write(SETPOINT, 1.0)
        values, done = driver.queued[0]
        assert done is not None
        driver.queued[0] = (
            values,
            lambda error: (seen.append(read_put_record(path)[0]["verdict"]), done(error))[1],
        )

        driver.serve()

        assert read_put_record(path)[0]["verdict"] == ACCEPTED
        assert driver.completed == [(SETPOINT, None)]
        # The wrapped callback closed the entry, then called the driver's own.
        assert seen == [None]

    def test_a_second_server_on_the_file_keeps_the_first_ones_puts(self, path: Path) -> None:
        for value in (1.0, 2.0):
            driver = _Driver(PutRecorder(PutRecord(path, clock=_Clock())))
            driver.write(SETPOINT, value)
            driver.serve()

        puts = read_put_record(path)

        assert [(put["run"], put["seq"]) for put in puts] == [(1, 1), (2, 1)]
        assert [decode_value(put["received"]) for put in puts] == [1.0, 2.0]

    def test_a_put_never_closed_reads_as_open(self, driver: _Driver, path: Path) -> None:
        driver.write(SETPOINT, 1.0)

        assert read_put_record(path)[0]["verdict"] is None

    def test_a_closed_line_with_no_put_is_refused(self, path: Path) -> None:
        path.write_text('{"seq":4,"event":"closed","verdict":"accepted"}\n', encoding="utf-8")

        with pytest.raises(ValueError, match="put 4 closed, never received"):
            read_put_record(path)

    def test_a_file_that_cannot_be_opened_is_an_error_at_the_start(self, tmp_path: Path) -> None:
        with pytest.raises(OSError):
            PutRecord(tmp_path / "absent" / "puts.jsonl")

    def test_a_line_that_cannot_be_written_does_not_stop_the_put(
        self, record: PutRecord, driver: _Driver, caplog: pytest.LogCaptureFixture
    ) -> None:
        record.close()

        assert driver.write(SETPOINT, 1.0) is True
        driver.serve()

        assert driver.completed == [(SETPOINT, None)]
        assert "could not be appended to" in caplog.text


class TestTheVerdicts:
    def test_a_put_outside_its_band_shows_the_value_received_and_the_value_applied(
        self, driver: _Driver, path: Path
    ) -> None:
        driver.write(SETPOINT, 25.0)
        driver.serve()

        (put,) = read_put_record(path)

        assert decode_value(put["received"]) == 25.0
        assert decode_value(put["applied"]) == 10.0
        assert put["verdict"] == ACCEPTED

    def test_a_put_to_a_read_only_name_is_refused_and_never_sent(
        self, driver: _Driver, path: Path
    ) -> None:
        assert driver.write(READING, 3.0) is False

        (put,) = read_put_record(path)

        assert (put["verdict"], put["cause"]) == (REFUSED, READ_ONLY)
        assert put["applied"] is None and decode_value(put["received"]) == 3.0
        assert driver.queued == []

    def test_an_index_that_names_no_state_is_refused_with_its_cause(
        self, driver: _Driver, path: Path
    ) -> None:
        assert driver.write(MODE, 7) is False

        (put,) = read_put_record(path)

        assert (put["verdict"], put["cause"]) == (REFUSED, INDEX_OUT_OF_RANGE)

    def test_an_index_is_received_as_a_number_and_applied_as_its_label(
        self, driver: _Driver, path: Path
    ) -> None:
        driver.write(MODE, 1)
        driver.serve()

        (put,) = read_put_record(path)

        assert decode_value(put["received"]) == 1 and decode_value(put["applied"]) == "RUN"

    def test_a_put_the_model_refuses_is_closed_as_refused_with_the_models_text(
        self, driver: _Driver, path: Path
    ) -> None:
        driver.write(SETPOINT, 4.0)
        driver.serve("value 4.0 is above the limit 3.0")

        (put,) = read_put_record(path)

        assert put["verdict"] == REFUSED
        assert put["cause"] == "value 4.0 is above the limit 3.0"
        # What was handed to the model stays in the record as offered; nothing was applied.
        assert decode_value(put["offered"]) == 4.0
        assert put["applied"] is None
        assert driver.completed == [(SETPOINT, "value 4.0 is above the limit 3.0")]

    def test_a_write_that_raises_is_closed_as_refused_and_raises(
        self, record: PutRecord, path: Path
    ) -> None:
        def write(_reason: str, _value: Any) -> bool:
            raise NameError("no variable")

        with pytest.raises(NameError):
            PutRecorder(record).write(
                SETPOINT, 1.0, write=write, native_type=None, cause=lambda *_: "unused"
            )

        (put,) = read_put_record(path)
        assert (put["verdict"], put["cause"]) == (REFUSED, "NameError: no variable")

    def test_a_put_the_driver_takes_without_the_model_is_closed_at_once(
        self, record: PutRecord, path: Path
    ) -> None:
        PutRecorder(record).write(
            "RESET", 1, write=lambda *_: True, native_type=None, cause=lambda *_: "unused"
        )

        (put,) = read_put_record(path)
        assert put["verdict"] == ACCEPTED and decode_value(put["applied"]) == 1

    def test_an_array_put_holds_every_element_received(self, driver: _Driver, path: Path) -> None:
        wave = [0.25 * index for index in range(64)]
        driver.write(WAVE, wave)
        driver.serve()

        (put,) = read_put_record(path)

        assert decode_value(put["received"]) == wave
        assert decode_value(put["applied"]) == wave


class TestTheOrder:
    def test_a_refusal_closes_before_an_earlier_put_still_waiting_and_keeps_its_place(
        self, driver: _Driver, path: Path
    ) -> None:
        driver.write(SETPOINT, 1.0)
        driver.write(READING, 2.0)
        driver.write(SETPOINT, 3.0)
        driver.serve()
        driver.serve()

        puts = read_put_record(path)

        assert [put["seq"] for put in puts] == [1, 2, 3]
        assert [put["address"] for put in puts] == [SETPOINT, READING, SETPOINT]
        assert [put["verdict"] for put in puts] == [ACCEPTED, REFUSED, ACCEPTED]
        closed = [line["seq"] for line in _lines(path) if line.get("event") == "closed"]
        assert closed == [2, 1, 3]

    def test_two_clients_puts_are_numbered_in_the_order_their_lines_stand(
        self, record: PutRecord, path: Path
    ) -> None:
        driver = _Driver(PutRecorder(record))
        start = threading.Barrier(2)

        def client(base: float) -> None:
            start.wait()
            for index in range(200):
                driver.write(SETPOINT, base + index)

        threads = [threading.Thread(target=client, args=(base,)) for base in (0.0, 1000.0)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()

        puts = read_put_record(path)

        assert [put["seq"] for put in puts] == list(range(1, 401))
        for base in (0.0, 1000.0):
            own = [
                decode_value(put["received"])
                for put in puts
                if base <= decode_value(put["received"]) < base + 1000.0  # type: ignore[operator]
            ]
            assert own == [base + index for index in range(200)]

    def test_an_item_another_thread_queues_during_a_write_is_left_alone(
        self, record: PutRecord, path: Path
    ) -> None:
        recorder = PutRecorder(record)
        inside = threading.Event()
        release = threading.Event()
        other: list[Any] = []
        own: list[Any] = []

        def write(reason: str, value: Any) -> bool:
            inside.set()
            release.wait(5.0)
            own.append(recorder.enqueue({reason: {"value": value, "ts": 0.0}}, None))
            return True

        def tick() -> None:
            inside.wait(5.0)
            other.append(recorder.enqueue({"OTHER": {"value": 9.0, "ts": 0.0}}, None))
            release.set()

        ticker = threading.Thread(target=tick)
        ticker.start()
        recorder.write(SETPOINT, 1.0, write=write, native_type=None, cause=lambda *_: "unused")
        ticker.join()

        assert other == [None]
        assert read_put_record(path)[0]["verdict"] is None
        own[0](None)
        (put,) = read_put_record(path)
        assert put["verdict"] == ACCEPTED and decode_value(put["applied"]) == 1.0

    def test_an_enqueue_outside_a_write_is_passed_through(self, record: PutRecord) -> None:
        def done(_error: str | None) -> None:
            return None

        assert PutRecorder(record).enqueue({SETPOINT: {"value": 1.0, "ts": 0.0}}, done) is done


class TestTheMarker:
    def test_the_marker_lands_between_the_puts_around_it(self, driver: _Driver, path: Path) -> None:
        driver.write(SETPOINT, 1.0)
        driver.write(MARKER, "unit 4 start")
        driver.write(SETPOINT, 2.0)
        driver.write(MARKER, "unit 4 end")
        driver.write(SETPOINT, 3.0)

        puts = read_put_record(path)

        assert [put["address"] for put in puts] == [SETPOINT, MARKER, SETPOINT, MARKER, SETPOINT]
        assert [put["marker"] for put in puts] == [
            None,
            "unit 4 start",
            "unit 4 start",
            "unit 4 end",
            "unit 4 end",
        ]

    def test_without_a_marker_address_no_put_sets_a_state(self, path: Path) -> None:
        driver = _Driver(PutRecorder(PutRecord(path)))
        driver.write(MARKER, "unit 4 start")
        driver.write(SETPOINT, 1.0)

        assert [put["marker"] for put in read_put_record(path)] == [None, None]


class TestSwitchedOff:
    def test_a_driver_without_a_recorder_writes_as_before(self, tmp_path: Path) -> None:
        driver = _Driver(None)

        assert driver.write(SETPOINT, 25.0) is True
        assert driver.write(READING, 1.0) is False
        driver.serve()

        assert driver.completed == [(SETPOINT, None)]
        assert list(tmp_path.iterdir()) == []

    def test_a_runner_built_without_a_record_queues_what_it_was_given(
        self,
        serving: tuple[Any, Any],  # noqa: F811 - the imported fixture
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        base, module = serving
        queued: list[tuple[Any, ...]] = []
        monkeypatch.setattr(
            base,
            "_enqueue",
            lambda _self, values, done=None, reset=False, **kwargs: queued.append(
                (values, done, reset, kwargs)
            ),
            raising=False,
        )
        runner = object.__new__(module.ModelRunner)
        runner._step_clock = StepClock()

        def done(_error: str | None) -> None:
            return None

        runner._enqueue({SETPOINT: {"value": 1.0, "ts": 0.0}}, done)
        runner._enqueue({}, jobs=[done])

        assert module.ModelRunner._put_recorder is None
        assert queued == [
            ({SETPOINT: {"value": 1.0, "ts": 0.0}}, done, False, {}),
            ({}, None, False, {"jobs": [done]}),
        ]

    def test_a_runner_with_a_record_closes_a_put_through_its_own_enqueue(
        self,
        serving: tuple[Any, Any],  # noqa: F811 - the imported fixture
        monkeypatch: pytest.MonkeyPatch,
        record: PutRecord,
        path: Path,
    ) -> None:
        base, module = serving
        queued: list[Any] = []
        monkeypatch.setattr(
            base,
            "_enqueue",
            lambda _self, values, done=None, reset=False, **kwargs: queued.append(done),
            raising=False,
        )
        runner = object.__new__(module.ModelRunner)
        runner._step_clock = StepClock()
        runner._put_recorder = PutRecorder(record)

        def write(reason: str, value: Any) -> bool:
            runner._enqueue({reason: {"value": value, "ts": 0.0}}, None)
            return True

        runner._put_recorder.write(
            SETPOINT, 1.0, write=write, native_type=FLOAT, cause=lambda *_: "unused"
        )
        queued[0]("the pass failed")

        (put,) = read_put_record(path)
        assert (put["verdict"], put["cause"]) == (REFUSED, "the pass failed")


class TestTheRefusalCause:
    """The runner names the cause of a refusal from what the driver tests."""

    def _runner(self, module: Any) -> Any:
        runner = object.__new__(module.ModelRunner)
        runner._step_clock = StepClock()
        runner.pv_to_var = {SETPOINT: SETPOINT, READING: READING, MODE: MODE}
        runner.pvdb = {
            SETPOINT: {"type": "float"},
            READING: {},
            MODE: {"type": "enum", "enums": ["IDLE", "RUN", "FAULT"]},
            WAVE: {"type": "float", "count": 64},
        }
        variable = type("Variable", (), {})
        runner.model = type("Model", (), {})()
        runner.model.supported_variables = {
            SETPOINT: variable(),
            READING: variable(),
            MODE: variable(),
        }
        runner.model.supported_variables[SETPOINT].read_only = False
        runner.model.supported_variables[READING].read_only = True
        runner.model.supported_variables[MODE].read_only = False
        return runner

    def test_each_refusal_of_the_driver_has_its_cause(
        self,
        serving: tuple[Any, Any],  # noqa: F811 - the imported fixture
    ) -> None:
        _, module = serving
        runner = self._runner(module)

        assert runner._ca_refusal_cause("ZZPR:NOT:SERVED", 1.0) == put_record.UNKNOWN_NAME
        assert runner._ca_refusal_cause(READING, 1.0) == READ_ONLY
        assert runner._ca_refusal_cause(MODE, 3) == INDEX_OUT_OF_RANGE
        assert runner._ca_refusal_cause(MODE, -1) == INDEX_OUT_OF_RANGE
        assert runner._ca_refusal_cause(MODE, "RUN") == INDEX_OUT_OF_RANGE
        assert runner._ca_refusal_cause(SETPOINT, 1.0) == put_record.REFUSED_BY_DRIVER

    def test_the_native_type_is_the_type_and_count_the_record_is_served_with(
        self,
        serving: tuple[Any, Any],  # noqa: F811 - the imported fixture
    ) -> None:
        _, module = serving
        runner = self._runner(module)

        assert runner._ca_native_type(SETPOINT) == {"type": "float", "count": 1}
        assert runner._ca_native_type(READING) == {"type": "float", "count": 1}
        assert runner._ca_native_type(MODE) == {"type": "enum", "count": 1}
        assert runner._ca_native_type(WAVE) == {"type": "float", "count": 64}
        assert runner._ca_native_type("ZZPR:NOT:SERVED") is None


def test_this_module_collects_its_whole_suite(request: pytest.FixtureRequest) -> None:
    """Vacuous-green guard: an empty or half-collected module fails here."""
    assert_module_collected(request, __file__, MIN_COLLECTED_TESTS)
