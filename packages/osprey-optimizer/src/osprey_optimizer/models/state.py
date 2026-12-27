from typing import Any, Literal, Self

from pydantic import BaseModel, Field

from .enums import JobStatus
from .types import Direction


class KnobLeft(BaseModel):
    """Where a stopped move left one knob."""

    name: str

    # The last value the move is known to have written, None when it wrote nothing.
    last_written: float | None

    # The last write to this knob may or may not have landed.
    uncertain: bool


class MoveReport(BaseModel):
    """A move of the knobs that stopped before it was finished."""

    # False when nobody can say where the knobs are; ``knobs`` is then empty.
    known: bool

    # The knobs stand, or may stand, between the point the move left and the one
    # it was going to. Says nothing when ``known`` is False.
    between_points: bool

    cause: Literal[
        "cancelled",
        "write_failed",
        "write_refused",
        "readback_missing",
        "setpoint_unreadable",
        "moved_by_others",
        "setpoint_not_following",
        "worker_ended",
    ]

    knobs: list[KnobLeft]

    # One plain sentence for a person.
    detail: str

    @classmethod
    def worker_ended(cls) -> Self:
        """The report of a run whose worker ended without saying how."""
        return cls(
            known=False,
            between_points=False,
            cause="worker_ended",
            knobs=[],
            detail="The run's worker ended without an outcome; "
            "where it left the knobs is not known.",
        )


class OptimizationState(BaseModel):
    """Comprehensive optimization state.

    Used for real-time state synchronization between backend and frontend.
    """

    job_id: str
    status: JobStatus
    error_message: str | None = None
    results_path: str | None = None
    logs: str = ""
    data_version: int = 0
    environment_name: str | None = None
    objective_name: str | None = None
    objective_direction: Direction | None = None
    variable_names: list[str] | None = None

    # Resolved initial samples + iterations, set by the runner. Progress-bar denominator,
    # so it counts initial shots and not just iterations.
    total_evaluations: int | None = None

    # Data is stored as records (list of dicts) to avoid Pandas/Polars dependencies in models
    # and to be JSON-serializable for API responses.
    data: list[dict[str, float | str | int | None]] | None = None

    snapshots: dict[str, dict[str, float]] = Field(default_factory=dict)

    # Safety-clamped, grid-snapped VOCS bounds the run actually used. Normalizes the live
    # figure to a fixed [0, 1] band instead of the shifting observed column min/max.
    variable_bounds: dict[str, list[float]] | None = None

    # The run's write authorization: ``state`` is ``requesting``, ``awaiting`` (a
    # person has to approve ``id``), ``granted``, ``ended`` (``reason`` says why)
    # or ``released``; with the channels and ranges, ``steps`` and ``completion``
    # it asked for. None before the run asks for one, and for a readonly run.
    write_authorization: dict[str, Any] | None = None
