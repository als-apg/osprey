"""Where a facility tree's sources lay before they were regrouped, as tests name them.

``osprey upgrade`` moves each of these paths and no build reads one. The table
is written out here so a test that needs an old path does not read it from the
upgrade entry it may be checking.
"""

from __future__ import annotations

from typing import NamedTuple


class FormerSource(NamedTuple):
    """One old path and the path its contents belong at now, relative to the facility root."""

    old: str
    new: str
    is_dir: bool = False


FORMER_SOURCES: tuple[FormerSource, ...] = (
    FormerSource("classes.yaml", "vocabulary/classes.yaml"),
    FormerSource("signals.yaml", "vocabulary/signals.yaml"),
    FormerSource("models.yaml", "simulation/models.yaml"),
    FormerSource("seeds.yaml", "simulation/behaviours.yaml"),
    FormerSource("simulation/seeds.yaml", "simulation/behaviours.yaml"),
    FormerSource("fixes.yaml", "provenance/fixes.yaml"),
    FormerSource("documents.yaml", "provenance/documents.yaml"),
    FormerSource("policy.yaml", "provenance/policy.yaml"),
    FormerSource("scenarios", "simulation/scenarios", is_dir=True),
    FormerSource("measurement", "simulation/measurement", is_dir=True),
    FormerSource("decks", "simulation/decks", is_dir=True),
    FormerSource("benchmarks/cross_paradigm/queries", "benchmarks/channel_finder", is_dir=True),
)

#: How an authored ``deck:`` value began, and how it begins now.
FORMER_DECK_PREFIX = "decks/"
DECK_PREFIX = "simulation/decks/"
