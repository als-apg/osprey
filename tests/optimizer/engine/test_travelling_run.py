"""A run whose window is wider than one write may change a knob, on a real connector child.

The deployment, the grant and its ledger are those of ``test_write_authorization_run``;
the run goes through the worker's :class:`ExecutionService`. What was written is read
from the simulator's own journal, which the optimizer has no part in.
"""

from __future__ import annotations

import functools
import itertools
import json
import os
from collections.abc import Callable, Mapping
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from osprey_connectors import write_authorization as wa
from osprey_connectors.control_system._va_in_process_connector import (
    JOURNAL_DIR,
    JOURNAL_FILE,
    simulation_state_dir,
)
from osprey_optimizer.environments.interface import ConnectorInterface
from osprey_optimizer.environments.spec import EnvironmentFile
from osprey_optimizer.environments.write_authority import WriteAuthority, use_write_authority
from osprey_optimizer.events import EventType, OptimizationEvent
from osprey_optimizer.models.config import OptimizationConfig
from osprey_optimizer.models.exceptions import CancellationError, EvaluationError
from osprey_optimizer.optimization.state import get_optimization_reader
from osprey_optimizer.optimization.xopt_backend import XoptOptimizer
from osprey_optimizer.results import initialize_results_dir, read_interrupted_move
from osprey_optimizer.services.draft_resolution import resolve_draft_config
from osprey_optimizer.services.execution import ExecutionService
from osprey_optimizer.services.plugin_registry import EnvironmentSnapshot
from osprey_optimizer.utils.cancellation import get_cancellation_token
from tests._child_stubs import CHILD_STUBS
from tests.optimizer.engine.test_interrupted_move_run import MemoryRedis
from tests.optimizer.engine.test_write_authorization_run import (
    TARGET,
    A,
    B,
    Deployment,
    deployment,  # noqa: F401  (a fixture)
)

pytestmark = [pytest.mark.write_authorization_gate, pytest.mark.timeout(180)]

JOB = "job-1"
L = 0.4
"""The largest change per write of a knob that travels."""
LOW, HIGH = -2.0, 2.0
"""The search window: 10 L wide, with the knobs starting at 0 in its middle."""
TOLERANCE = 0.1
"""The readback tolerance, well under one write's change."""
OUTSIDE = 4.0
"""Outside the window and inside the channel limits."""
MOVE_WRITES = 12
"""The most writes of one move: 10 L in changes of at most 0.99 L, and one for rounding."""


@pytest.fixture
def run(
    deployment: Deployment,  # noqa: F811
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> Callable[..., SimpleNamespace]:
    """Runs a draft as the worker does: how it ended, its grant, its records and the journal.

    The largest changes per write are given by channel, for the environment and for the
    channel limits; a channel that is left out has none there.
    """
    memory = MemoryRedis()
    monkeypatch.setattr("osprey_optimizer.utils.redis_client.get_redis_client", lambda **_: memory)
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join([str(CHILD_STUBS), os.environ["PYTHONPATH"]]))
    deployment.switch("allowed")

    def start(
        *,
        environment: Mapping[str, float] | None = None,
        limits: Mapping[str, float] | None = None,
        on_event: Callable[[OptimizationEvent], None] | None = None,
        **fields: Any,
    ) -> SimpleNamespace:
        listed: dict[str, dict[str, Any]] = {
            name: {"writable": True, "min_value": -5.0, "max_value": 5.0} for name in (A, B)
        }
        for name, step in (limits or {}).items():
            listed[name]["max_step"] = step
        (tmp_path / "channel_limits.json").write_text(json.dumps(listed))

        knob = {"min": -5, "max": 5, "step_size": 0.1, "readback_tolerance": TOLERANCE}
        snapshot = EnvironmentSnapshot(
            name="knobs",
            revision="r1",
            channels={A: A, B: B},
            content=EnvironmentFile.model_validate(
                {
                    "name": "knobs",
                    "variables": {
                        name: {**knob, "max_step": (environment or {}).get(name)} for name in (A, B)
                    },
                    "observables": {"knob_a": {"channel": A, "direction": "MAXIMIZE"}},
                }
            ),
        )
        values: dict[str, Any] = {
            "environment_name": "knobs",
            "control_target": TARGET,
            "objective_name": "knob_a",
            "algorithm": "random",
            "variables": [A],
            "n_initial_samples": 2,
            "n_iterations": 1,
            "on_complete": "restore",
            **fields,
        }
        window = {"min": LOW, "max": HIGH, "step_size": 0.1}
        values["variable_overrides"] = dict.fromkeys(values["variables"], window)
        config = OptimizationConfig(**values)
        env = snapshot.build({"control_target": TARGET})
        with env:
            resolve_draft_config(config, env)

        run_dir = initialize_results_dir(config, JOB, tmp_path / "results", environment=snapshot)
        service = ExecutionService(
            results_dir=tmp_path / "results",
            control_key=JOB,
            specific_run_dir=run_dir,
            environment_factory=functools.partial(
                snapshot.build_checked, max_steps=config.max_steps
            ),
        )
        error = None
        try:
            service.start_optimization(config, on_event=on_event)
        except Exception as exc:
            error = exc

        reader = get_optimization_reader(JOB)
        authorization = reader.get_write_authorization()
        assert authorization is not None, error
        grant_file = deployment.ledger / f"{authorization['id']}.json"
        return SimpleNamespace(
            error=error,
            report=reader.get_interrupted_move(),
            saved_report=read_interrupted_move(str(run_dir)),
            stored=json.loads((run_dir / "config.json").read_text()),
            granted=wa._parse_grant(grant_file.read_text()).steps,
            spent=deployment.spent(authorization["id"]),
            journal=_journal(tmp_path),
        )

    return start


def _journal(tmp_path: Path) -> list[dict[str, float]]:
    """Every write the simulator took, in order, by channel."""
    view = tmp_path / "served" / "build" / "data" / "simulator"
    path = simulation_state_dir(view) / JOURNAL_DIR / JOURNAL_FILE
    entries = sorted(json.loads(path.read_text())["writes"])
    # The channels of one write share its time.
    return [
        {address: value for _seq, address, value, _at in batch}
        for _at, batch in itertools.groupby(entries, key=lambda entry: entry[3])
    ]


def _search_edge_to_edge(monkeypatch: pytest.MonkeyPatch, *knobs: str) -> None:
    """The search goes from where the knobs stand to LOW, and from there to HIGH."""
    monkeypatch.setattr("osprey_optimizer.optimization.runner.random.uniform", lambda lo, _hi: lo)
    monkeypatch.setattr(XoptOptimizer, "suggest", lambda _self: [dict.fromkeys(knobs, HIGH)])


def _changes(journal: list[dict[str, float]], knob: str) -> list[float]:
    """What each write changed *knob* by, from its start at 0."""
    path = [0.0, *(write[knob] for write in journal)]
    return [abs(after - before) for before, after in itertools.pairwise(path)]


def _written_by_another(values: dict[str, float]) -> Callable[[OptimizationEvent], None]:
    """An event callback: another writer writes *values* once the first point is measured."""
    done: list[bool] = []

    def move(event: OptimizationEvent) -> None:
        if event.type is EventType.ITERATION_COMPLETED and not done:
            done.append(True)
            with use_write_authority(WriteAuthority(required=False)):
                ConnectorInterface(TARGET).set_values(values)

    return move


# -- a window wider than one write -----------------------------------------------


@pytest.mark.parametrize(
    ("environment", "limits"),
    [
        pytest.param({}, {A: L}, id="limits"),
        pytest.param({A: L}, {}, id="environment"),
        pytest.param({A: 2 * L}, {A: L}, id="both-limits-smaller"),
        pytest.param({A: L}, {A: 2 * L}, id="both-environment-smaller"),
    ],
)
def test_a_run_crosses_a_window_of_ten_largest_changes_in_writes_of_at_most_one(
    run: Callable[..., SimpleNamespace],
    deployment: Deployment,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
    environment: dict[str, float],
    limits: dict[str, float],
) -> None:
    _search_edge_to_edge(monkeypatch, A)
    ended = run(environment=environment, limits=limits)

    assert ended.error is None
    assert (ended.report, ended.saved_report) == (None, None)
    reached = [write[A] for write in ended.journal]
    assert (min(reached), max(reached)) == pytest.approx((LOW, HIGH))
    assert deployment.values()[A] == pytest.approx(0.0)  # restored
    assert max(_changes(ended.journal, A)) <= L * (1 + 1e-9)

    # Three evaluations and the restore.
    assert ended.stored["max_steps"] == {A: L}
    assert ended.stored["writes"] == ended.granted == 4 * MOVE_WRITES
    assert ended.spent == len(ended.journal) <= ended.granted


# -- stopped on the way ------------------------------------------------------------


def test_a_cancel_during_a_move_leaves_the_knobs_where_the_report_says(
    run: Callable[..., SimpleNamespace],
    deployment: Deployment,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _search_edge_to_edge(monkeypatch, A, B)
    set_values = ConnectorInterface.set_values
    writes: list[dict[str, float]] = []

    def cancelled_at_the_fourth(self: ConnectorInterface, values: dict[str, float]) -> Any:
        done = set_values(self, values)
        writes.append(dict(values))
        if len(writes) == 4:
            get_cancellation_token(JOB).cancel()
        return done

    monkeypatch.setattr(ConnectorInterface, "set_values", cancelled_at_the_fourth)
    ended = run(environment={A: L, B: 2 * L}, variables=[A, B])

    assert isinstance(ended.error, CancellationError)
    # One write where the machine stood and three on the way to LOW; no restore after it.
    assert ended.spent == len(ended.journal) == 4
    assert ended.report is not None and ended.saved_report == ended.report
    assert (ended.report.cause, ended.report.known) == ("cancelled", True)
    assert ended.report.between_points
    assert not any(knob.uncertain for knob in ended.report.knobs)
    stands = deployment.values()
    left = {knob.name: knob.last_written for knob in ended.report.knobs}
    assert left == pytest.approx(stands, abs=TOLERANCE)
    assert all(LOW + L < value < -L for value in stands.values())


def test_a_travelling_knob_that_another_writer_moved_out_of_its_window_ends_the_run(
    run: Callable[..., SimpleNamespace],
    deployment: Deployment,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _search_edge_to_edge(monkeypatch, A, B)
    ended = run(environment={A: L}, variables=[A, B], on_event=_written_by_another({A: OUTSIDE}))

    assert isinstance(ended.error, EvaluationError)
    assert f"{A} was read at {OUTSIDE}, outside its range {LOW} to {HIGH}" in str(ended.error)
    assert ended.journal == [{A: 0.0, B: 0.0}, {A: OUTSIDE}]
    assert ended.spent == 1
    assert deployment.values() == pytest.approx({A: OUTSIDE, B: 0.0})
    assert ended.report is not None and ended.saved_report == ended.report
    assert (ended.report.cause, ended.report.between_points) == ("moved_by_others", False)
    assert [knob.last_written for knob in ended.report.knobs] == [None, None]


def test_a_knob_with_no_largest_change_is_written_back_into_its_window_in_one_write(
    run: Callable[..., SimpleNamespace], monkeypatch: pytest.MonkeyPatch
) -> None:
    _search_edge_to_edge(monkeypatch, A, B)
    ended = run(environment={A: L}, variables=[A, B], on_event=_written_by_another({B: OUTSIDE}))

    assert ended.error is None
    assert ended.stored["max_steps"] == {A: L, B: None}
    # B goes to the requested point at once, while A still travels there.
    first, moved, back, *_ = ended.journal
    assert (first, moved) == ({A: 0.0, B: 0.0}, {B: OUTSIDE})
    assert back[B] == pytest.approx(LOW)
    assert -L <= back[A] < 0
    assert ended.spent == len(ended.journal) - 1 <= ended.granted


# -- the count the draft records -----------------------------------------------------


@pytest.mark.parametrize(
    ("algorithm", "evaluations"),
    [
        pytest.param("random", 2, id="not-bayesian"),
        # A model needs two points before it suggests the third.
        pytest.param("upper_confidence_bound", 3, id="bayesian"),
    ],
)
def test_the_stored_write_count_is_the_one_the_run_was_granted(
    run: Callable[..., SimpleNamespace], algorithm: str, evaluations: int
) -> None:
    ended = run(environment={A: L}, algorithm=algorithm, n_initial_samples=None, on_complete="hold")

    assert ended.error is None
    assert ended.stored["writes"] == ended.granted == evaluations * MOVE_WRITES
    assert evaluations <= ended.spent <= ended.granted
    assert max(_changes(ended.journal, A)) <= L * (1 + 1e-9)
