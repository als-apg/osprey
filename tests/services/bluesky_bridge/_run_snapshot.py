"""A `RunSnapshot` built from the fields a test states, every other field empty."""

from __future__ import annotations

from typing import Any

from osprey.services.bluesky_bridge.live_rows import RunSnapshot


def run_snapshot(
    columns: list[str],
    rows: list[list[Any]],
    *,
    total_seen: int | None = None,
    partial: bool = False,
    plan: Any = None,
    run_uid: str | None = None,
) -> RunSnapshot:
    """A snapshot of *rows* under *columns*, with no units, shapes or objects.

    ``total_seen`` defaults to the number of rows held, the count of a run
    whose every event was kept.
    """
    return RunSnapshot(
        columns=columns,
        rows=rows,
        total_seen=len(rows) if total_seen is None else total_seen,
        partial=partial,
        plan=plan,
        units={},
        shapes={},
        objects={},
        run_uid=run_uid,
    )
