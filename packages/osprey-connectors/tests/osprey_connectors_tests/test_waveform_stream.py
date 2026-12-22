"""A waveform whose behaviour states ``stream`` is posted again at a rate, and its posts are counted.

A detector posts each frame it acquires, changed or not, and counts them. The
tests here hold the composite to that: when a post is due, what switches the
posts off and on, that the count is the number of posts, and that a view with
no ``stream`` is the view it was.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from osprey_connectors.simulation.archive import (
    SeedKnobs,
    build,
    seed_fingerprint,
)
from osprey_connectors.simulation.composite import Composite
from osprey_connectors.simulation.view import BEHAVIOURS_SCHEMA, SCHEMAS, SimulatorView

FRAME = "CAM1:image1:ArrayData"
COUNTER = "CAM1:image1:ArrayCounter_RBV"
ACQUIRE = "CAM1:cam1:Acquire"
OTHER = "CAM2:image1:ArrayData"
OTHER_COUNTER = "CAM2:image1:ArrayCounter_RBV"
CARRIED = "arrays/0123456789abcdef.npy"
PIXELS = np.arange(24, dtype=np.uint16).reshape(4, 6)
#: An instant on the grid of every rate the tests state.
T0 = 1_000_000.0


def _channel(address: str, value_type: str = "waveform", **fields: Any) -> dict[str, Any]:
    role = fields.pop("role", "readback")
    channel = {
        "address": address,
        "role": role,
        "pair": address if role == "setpoint" else None,
        "value_type": value_type,
        "unit": None,
        "description": None,
        "writable": role == "setpoint",
        "value_range": None,
        "owner": "texture",
        **fields,
    }
    if value_type == "waveform":
        channel.setdefault("shape", [4, 6])
        channel.setdefault("element_type", "uint16")
    return channel


def _camera(
    rate_hz: float = 1.0, *, enable: bool = True, acquiring: bool = True
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """A frame posted at ``rate_hz``, its counter and, with ``enable``, its switch."""
    stream: dict[str, Any] = {"rate_hz": rate_hz}
    channels = [_channel(FRAME), _channel(COUNTER, "int")]
    seeds: dict[str, Any] = {
        FRAME: {"start_array": CARRIED, "stream": stream},
        COUNTER: {"counts": FRAME},
    }
    if enable:
        stream["enable"] = ACQUIRE
        channels.append(_channel(ACQUIRE, "bool", role="setpoint", options=["Done", "Acquire"]))
        seeds[ACQUIRE] = {"start": "Acquire" if acquiring else "Done"}
    return channels, seeds


def _write_view(view: Path, channels: list[dict[str, Any]], seeds: dict[str, Any]) -> Path:
    documents = {
        "simulated_models.json": {"models": ["texture"]},
        "addresses.json": {"channels": [c["address"] for c in channels], "status": []},
        "variables.json": {"code": "T", "models": [], "channels": channels},
        "behaviours.json": {"behaviours": seeds},
        "scenarios.json": {"scenarios": [{"name": "nominal"}]},
    }
    (view / "arrays").mkdir(parents=True, exist_ok=True)
    np.save(view / CARRIED, PIXELS)
    for name, document in documents.items():
        schema = BEHAVIOURS_SCHEMA if name == "behaviours.json" else SCHEMAS[name]
        (view / name).write_text(json.dumps({"schema": schema, **document}), encoding="utf-8")
    return view


class _Clock:
    def __init__(self, t_s: float = T0) -> None:
        self.t_s = t_s

    def __call__(self) -> float:
        return self.t_s


def _composite(
    tmp_path: Path,
    channels: list[dict[str, Any]],
    seeds: dict[str, Any],
    clock: _Clock,
    **options: Any,
) -> Composite:
    options = {"evolve": True, "streams": True, **options}
    view = _write_view(tmp_path / "simulator", channels, seeds)
    return Composite(view, clock=clock, model_log=False, **options)


def _step(composite: Composite, clock: _Clock, t_s: float) -> frozenset[str]:
    """Advance to ``t_s`` and drain what was emitted."""
    clock.t_s = t_s
    composite.advance()
    return composite.emitted()


# --- when a post is due -------------------------------------------------------------


def test_nothing_is_posted_before_the_first_period_ends(tmp_path: Path) -> None:
    clock = _Clock(T0 + 0.25)
    composite = _composite(tmp_path, *_camera(1.0), clock)

    assert _step(composite, clock, T0 + 0.25) == frozenset()
    assert composite.next_deadline() == T0 + 1.0
    assert _step(composite, clock, T0 + 0.99) == frozenset()
    assert composite.stream_posts([FRAME]) == {FRAME: 0}


def test_a_post_is_due_on_the_grid_of_the_rate(tmp_path: Path) -> None:
    clock = _Clock(T0 + 0.25)
    composite = _composite(tmp_path, *_camera(1.0), clock)
    composite.advance()

    assert _step(composite, clock, T0 + 1.0) == {FRAME, COUNTER}
    assert composite.next_deadline() == T0 + 2.0
    assert _step(composite, clock, T0 + 1.5) == frozenset()
    assert _step(composite, clock, T0 + 2.2) == {FRAME, COUNTER}
    assert composite.next_deadline() == T0 + 3.0


@pytest.mark.parametrize("rate_hz", [0.1, 0.5, 1.0, 2.0, 3.0, 7.0, 30.0])
def test_a_pass_at_each_deadline_posts_once_per_period(tmp_path: Path, rate_hz: float) -> None:
    clock = _Clock(T0)
    composite = _composite(tmp_path, *_camera(rate_hz), clock)
    composite.advance()

    deadlines = []
    for _ in range(50):
        deadline = composite.next_deadline()
        assert deadline is not None and deadline > clock.t_s
        deadlines.append(deadline)
        assert _step(composite, clock, deadline) == {FRAME, COUNTER}

    assert composite.stream_posts([FRAME]) == {FRAME: 50}
    assert deadlines[-1] - deadlines[0] == pytest.approx(49 / rate_hz, abs=1e-6)
    assert np.diff(deadlines) == pytest.approx(1 / rate_hz, abs=1e-6)


def test_a_late_pass_posts_once_and_rejoins_the_grid(tmp_path: Path) -> None:
    clock = _Clock(T0)
    composite = _composite(tmp_path, *_camera(1.0), clock)
    composite.advance()

    assert _step(composite, clock, T0 + 5.4) == {FRAME, COUNTER}
    assert composite.stream_posts([FRAME]) == {FRAME: 1}
    assert composite.next_deadline() == T0 + 6.0


def test_asking_for_the_deadline_posts_nothing(tmp_path: Path) -> None:
    clock = _Clock(T0)
    composite = _composite(tmp_path, *_camera(1.0), clock)
    assert composite.next_deadline() == T0 + 1.0

    clock.t_s = T0 + 1.2
    assert composite.next_deadline() == T0 + 1.0
    assert composite.emitted() == frozenset()
    assert composite.stream_posts([FRAME]) == {FRAME: 0}
    assert _step(composite, clock, T0 + 1.2) == {FRAME, COUNTER}
    assert composite.next_deadline() == T0 + 2.0


def test_a_post_not_yet_drained_is_not_counted_twice(tmp_path: Path) -> None:
    clock = _Clock(T0)
    composite = _composite(tmp_path, *_camera(1.0), clock)
    composite.advance()

    for second in (1.0, 2.0, 3.0):
        clock.t_s = T0 + second
        composite.advance()

    assert composite.emitted() == {FRAME, COUNTER}
    assert composite.stream_posts([FRAME]) == {FRAME: 1}
    assert composite.emitted() == frozenset()


def test_a_read_advances_the_stream_as_a_pass_does(tmp_path: Path) -> None:
    clock = _Clock(T0)
    composite = _composite(tmp_path, *_camera(1.0), clock)
    composite.advance()

    clock.t_s = T0 + 1.0
    assert composite.get([COUNTER]) == {COUNTER: 1}
    assert composite.emitted() == {FRAME, COUNTER}


def test_each_stream_keeps_its_own_rate(tmp_path: Path) -> None:
    channels, seeds = _camera(1.0, enable=False)
    channels += [_channel(OTHER), _channel(OTHER_COUNTER, "int")]
    seeds[OTHER] = {"start_array": CARRIED, "stream": {"rate_hz": 2.0}}
    seeds[OTHER_COUNTER] = {"counts": OTHER}
    clock = _Clock(T0)
    composite = _composite(tmp_path, channels, seeds, clock)
    composite.advance()

    assert composite.next_deadline() == T0 + 0.5
    assert _step(composite, clock, T0 + 0.5) == {OTHER, OTHER_COUNTER}
    assert _step(composite, clock, T0 + 1.0) == {FRAME, COUNTER, OTHER, OTHER_COUNTER}
    assert composite.stream_posts([FRAME, OTHER, COUNTER]) == {FRAME: 1, OTHER: 2}


# --- the frame and the counter ------------------------------------------------------


def test_the_counter_reads_the_number_of_posts(tmp_path: Path) -> None:
    clock = _Clock(T0)
    composite = _composite(tmp_path, *_camera(2.0), clock)
    composite.advance()
    assert composite.get([COUNTER]) == {COUNTER: 0}

    posts = sum(bool(_step(composite, clock, T0 + tick / 2)) for tick in range(1, 8))

    assert posts == 7
    assert composite.get([COUNTER]) == {COUNTER: 7}
    assert composite.held([COUNTER]) == {COUNTER: 7}
    assert composite.stream_posts([FRAME]) == {FRAME: 7}


def test_a_post_leaves_the_frame_as_it_is_held(tmp_path: Path) -> None:
    clock = _Clock(T0)
    composite = _composite(tmp_path, *_camera(1.0), clock)
    before = composite.get([FRAME])[FRAME]

    _step(composite, clock, T0 + 1.0)
    after = composite.get([FRAME])[FRAME]

    assert after.dtype == np.dtype("uint16")
    assert np.array_equal(after, PIXELS)
    assert np.shares_memory(before, after)


def test_two_counters_count_one_stream(tmp_path: Path) -> None:
    channels, seeds = _camera(1.0, enable=False)
    second = "CAM1:Stats1:ArrayCounter_RBV"
    channels.append(_channel(second, "int"))
    seeds[second] = {"counts": FRAME}
    clock = _Clock(T0)
    composite = _composite(tmp_path, channels, seeds, clock)
    composite.advance()

    assert _step(composite, clock, T0 + 1.0) == {FRAME, COUNTER, second}
    assert composite.get([COUNTER, second]) == {COUNTER: 1, second: 1}


# --- the switch ---------------------------------------------------------------------


def test_a_stream_without_enable_is_always_posted(tmp_path: Path) -> None:
    clock = _Clock(T0)
    composite = _composite(tmp_path, *_camera(1.0, enable=False), clock)
    composite.advance()

    assert _step(composite, clock, T0 + 1.0) == {FRAME, COUNTER}


def test_a_stream_switched_off_at_the_start_posts_nothing(tmp_path: Path) -> None:
    clock = _Clock(T0)
    composite = _composite(tmp_path, *_camera(1.0, acquiring=False), clock)
    composite.advance()

    assert composite.next_deadline() is None
    assert _step(composite, clock, T0 + 10.0) == frozenset()
    assert composite.get([COUNTER]) == {COUNTER: 0}
    assert np.array_equal(composite.get([FRAME])[FRAME], PIXELS)


def test_switching_off_holds_the_counter_and_keeps_the_frame(tmp_path: Path) -> None:
    clock = _Clock(T0)
    composite = _composite(tmp_path, *_camera(1.0), clock)
    composite.advance()
    _step(composite, clock, T0 + 1.0)
    _step(composite, clock, T0 + 2.0)

    clock.t_s = T0 + 2.5
    composite.write({ACQUIRE: "Done"})

    assert _step(composite, clock, T0 + 3.0) == frozenset()
    assert _step(composite, clock, T0 + 9.0) == frozenset()
    assert composite.next_deadline() is None
    assert composite.get([COUNTER]) == {COUNTER: 2}
    assert np.array_equal(composite.get([FRAME])[FRAME], PIXELS)


def test_switching_on_again_resumes_at_the_next_grid_point(tmp_path: Path) -> None:
    clock = _Clock(T0)
    composite = _composite(tmp_path, *_camera(1.0), clock)
    composite.advance()
    _step(composite, clock, T0 + 1.0)
    clock.t_s = T0 + 1.5
    composite.write({ACQUIRE: "Done"})
    _step(composite, clock, T0 + 7.0)

    clock.t_s = T0 + 7.3
    composite.write({ACQUIRE: "Acquire"})

    assert composite.next_deadline() == T0 + 8.0
    assert _step(composite, clock, T0 + 7.9) == frozenset()
    assert _step(composite, clock, T0 + 8.0) == {FRAME, COUNTER}
    assert composite.get([COUNTER]) == {COUNTER: 2}


def test_a_post_made_before_the_switch_went_off_is_still_drained(tmp_path: Path) -> None:
    clock = _Clock(T0)
    composite = _composite(tmp_path, *_camera(1.0), clock)
    composite.advance()
    clock.t_s = T0 + 1.0
    composite.advance()

    composite.write({ACQUIRE: "Done"})

    assert composite.emitted() == {FRAME, COUNTER}
    assert composite.get([COUNTER]) == {COUNTER: 1}


# --- reset --------------------------------------------------------------------------


def test_a_reset_zeroes_the_counter_and_starts_the_grid_again(tmp_path: Path) -> None:
    clock = _Clock(T0)
    composite = _composite(tmp_path, *_camera(1.0, enable=False), clock)
    composite.advance()
    for second in (1.0, 2.0, 3.0):
        _step(composite, clock, T0 + second)
    clock.t_s = T0 + 4.0
    composite.advance()

    clock.t_s = T0 + 4.5
    composite.reset()

    assert composite.emitted() == frozenset()
    assert composite.get([COUNTER]) == {COUNTER: 0}
    assert composite.stream_posts([FRAME]) == {FRAME: 0}
    assert composite.next_deadline() == T0 + 5.0
    assert _step(composite, clock, T0 + 5.0) == {FRAME, COUNTER}
    assert composite.get([COUNTER]) == {COUNTER: 1}


# --- a composite that is not asked to post streams ----------------------------------


@pytest.mark.parametrize(
    "options",
    [{"evolve": True, "streams": False}, {"evolve": False, "streams": True}, {"evolve": False}],
    ids=["evolving", "streams-without-evolve", "neither"],
)
def test_a_composite_not_asked_to_posts_no_stream(tmp_path: Path, options: dict[str, Any]) -> None:
    clock = _Clock(T0)
    composite = _composite(tmp_path, *_camera(1.0), clock, **options)
    composite.advance()

    assert composite.next_deadline() is None
    assert _step(composite, clock, T0 + 5.0) == frozenset()
    assert composite.get([COUNTER]) == {COUNTER: 0}
    assert composite.stream_posts([FRAME]) == {FRAME: 0}


def test_the_default_composite_posts_no_stream(tmp_path: Path) -> None:
    clock = _Clock(T0)
    view = _write_view(tmp_path / "simulator", *_camera(1.0))
    composite = Composite(view, clock=clock, model_log=False, evolve=True)

    assert composite.next_deadline() is None
    assert _step(composite, clock, T0 + 5.0) == frozenset()


# --- a view without a stream --------------------------------------------------------


def _plain_camera() -> tuple[list[dict[str, Any]], dict[str, Any]]:
    channels = [
        _channel(FRAME),
        _channel(COUNTER, "int"),
        _channel(ACQUIRE, "bool", role="setpoint", options=["Done", "Acquire"]),
    ]
    return channels, {FRAME: {"start_array": CARRIED}, ACQUIRE: {"start": "Acquire"}}


def test_a_view_without_a_stream_has_no_deadline_and_emits_nothing(tmp_path: Path) -> None:
    clock = _Clock(T0)
    composite = _composite(tmp_path, *_plain_camera(), clock)
    composite.advance()

    assert composite.next_deadline() is None
    assert _step(composite, clock, T0 + 100.0) == frozenset()
    assert composite.stream_posts([FRAME, COUNTER]) == {}
    assert composite.get([COUNTER]) == {COUNTER: 0}


def test_a_view_without_a_stream_archives_every_channel_under_the_same_fingerprint(
    tmp_path: Path,
) -> None:
    channels, seeds = _plain_camera()
    view = SimulatorView.open(_write_view(tmp_path / "simulator", channels, seeds))
    knobs = SeedKnobs()

    with build(view, [], applied_at_s=T0) as archive:
        archived = archive.addresses

    assert archived == sorted(view.channels())
    assert seed_fingerprint(knobs, archived, compression="zstd") == seed_fingerprint(
        knobs, view.channels(), compression="zstd"
    )


# --- the archive --------------------------------------------------------------------


def test_a_counter_is_left_out_of_the_seeded_history(tmp_path: Path) -> None:
    view = SimulatorView.open(_write_view(tmp_path / "simulator", *_camera(1.0)))

    with build(view, [], applied_at_s=T0) as archive:
        assert archive.addresses == sorted([ACQUIRE, FRAME])
        assert COUNTER not in archive.scalar_addresses
        assert archive.waveform_addresses == [FRAME]
