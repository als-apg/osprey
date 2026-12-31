"""MCP tool: archiver_read — retrieve historical data from the archiver."""

import asyncio
import json
import logging
import math
from collections import Counter
from collections.abc import Container
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np

from osprey.channel_roster import registered_channels
from osprey.mcp_server.control_system import target_banner
from osprey.mcp_server.control_system.error_handling import connector_error_handler
from osprey.mcp_server.control_system.login_start import NO_TARGET_WORD
from osprey.mcp_server.control_system.server import mcp
from osprey.mcp_server.errors import make_error
from osprey_connectors.archive_targets import archive_targets, archive_withheld
from osprey_connectors.archiver import PROCESSING_MODES
from osprey_connectors.config import get_facility_timezone
from osprey_connectors.refusals import KIND_WORDS
from osprey_connectors.simulation.values import LABELLED_TYPES, channel_labels
from osprey_connectors.types import published_target_kind, resolve_archiver_type

if TYPE_CHECKING:
    import pandas as pd

#: ``osprey_connectors.types.NO_ARCHIVER``, the archiver type of a deployment
#: that keeps no history. The released connectors floor does not carry the name
#: yet; import it from there once the floor does.
_NO_ARCHIVER = "no_archiver"

logger = logging.getLogger("osprey.mcp_server.tools.archiver_read")

#: Points per channel the default bin aims for when the caller names no
#: ``bin_size``; ``archiver.auto_bin_points`` in config.yml overrides it.
DEFAULT_AUTO_BIN_POINTS = 10_000

#: Waveform points one read may return, summed over every trace of every
#: waveform channel in the request: 64 traces of 500 points. An inclusive
#: one-hour window of a trace stored once a minute (61 traces, 30 500 points)
#: fits. Scalar samples do not count against it — their volume is governed by
#: the bin.
WAVEFORM_ELEMENT_BUDGET = 32_000

#: The summary note a read carries whenever a waveform channel answered.
WAVEFORM_NOTE = (
    "Waveform channels are never binned: every stored trace in range is returned "
    "raw, whole, at the channel's stored cadence (per_channel.<channel>.cadence_s). "
    "summary.bin_size applies to scalar channels only."
)

#: The note added when a waveform channel was read back reduced.
REDUCED_WAVEFORM_NOTE = (
    "The archive stores these waveform channels reduced, not whole: every returned "
    "trace has the elements of per_channel.<channel>.reduction.stored_shape (row-major), "
    "each the mean of a block of the live channel's elements, reduction.factors per axis. "
    "reduction.shape is the live channel's shape. Do not read a trace as the live shape."
)

#: The note added when an archiver sent a sample from before the window.
BEFORE_WINDOW_NOTE = (
    "per_channel.<channel>.last_before is the newest sample recorded before the window: "
    "the last recorded value, not a measurement in the window. It is not in points, min, "
    "max or mean. When you say it, give its time."
)

#: Seconds the archiver may take, over all empty channels of a read, to explain
#: them. The data is there already and does not wait longer.
COVERAGE_BUDGET_S = 10.0

#: The note of an empty channel that the archiver was not asked about.
NOT_ASKED_NOTE = "not asked: the time for all probes was over"

#: Key of the archiver frame's ``attrs`` under which a connector names the
#: waveform channels it returned reduced, each with its reduction.
_REDUCTIONS_ATTR = "waveform_reductions"

#: ``target_source`` when the session has selected a target of its own — the
#: state file named it, and it differs from the deployment baseline.
TARGET_SOURCE_SESSION = "session_switch"

#: ``target_source`` when no session selection was in force: no state file, an
#: unreadable one, or a session sitting on the baseline. All three mean the same
#: thing about the data — it was read while the deployment baseline was current
#: — and saying "baseline" is the honest spelling of all three. The key is
#: always present, so a reader never has to guess from an absent one.
TARGET_SOURCE_BASELINE = "baseline"


def auto_bin_seconds(span: timedelta, target_points: int) -> int:
    """The whole-second bin that keeps a continuously archived channel near *target_points*.

    ``ceil(span / target_points)``, never below one second: 1 s for anything
    up to the budget (2.8 h at 10 000), 9 s for a day, ~53 min for a year. A
    degenerate or inverted window gets the smallest legal bin rather than an
    exception — the read itself reports the empty window honestly.

    Whole seconds because the EPICS Archiver Appliance only bins in whole
    seconds (``lastSample_N``); a sub-second width would be refused there.
    Rounding up, never down, keeps the result under budget.

    Widening the bin loses nothing on a slowly or intermittently archived
    channel: ``raw`` keeps one real sample per bin and an empty bin yields no
    row, so the channels issue #117 was filed about come back exactly as before.
    """
    seconds = span.total_seconds()
    if seconds <= 0:
        return 1
    return max(1, math.ceil(seconds / target_points))


def _parse_time(time_str: str) -> datetime:
    """Parse a time string into a timezone-aware datetime.

    Accepts ``now``, simple relative expressions like ``1h ago``, ``30m ago``,
    ``2d ago``, and ISO-8601 (``datetime.fromisoformat``, which since 3.11 also
    takes the space-separated ``2026-04-03 14:00`` form).

    Nothing else. A dotted or slashed date is AMBIGUOUS — ``03.04.2026`` is the
    third of April to most of the world and the fourth of March in the US —
    and a general-purpose parser resolves it silently, one way, and stamps the
    result facility-local. An archiver window off by a month reads as "there is
    no data" or, worse, as somebody else's shift. So an unrecognized spelling
    raises here and the caller answers with the ``validation_error`` whose
    hints already name ISO-8601, rather than guessing. This matches the sibling
    entry point in :mod:`osprey.mcp_server.ariel.server`.

    Naive inputs (operator-provided wall-clock with no offset) are interpreted as
    facility-local — the agent rule promises operator times are facility-local, so the
    query window and the echoed range must honor the facility zone, not the box/UTC.

    Args:
        time_str: The operator's spelling of the instant.

    Returns:
        A timezone-aware datetime.

    Raises:
        ValueError: If *time_str* is not one of the accepted spellings.
    """
    tz = get_facility_timezone()
    if not time_str or time_str.strip().lower() == "now":
        return datetime.now(tz)

    stripped = time_str.strip().lower()

    # Relative time: "1h ago", "30m ago", "2d ago"
    if stripped.endswith(" ago"):
        amount_unit = stripped[:-4].strip()
        unit_map = {"s": "seconds", "m": "minutes", "h": "hours", "d": "days", "w": "weeks"}
        kwarg = unit_map.get(amount_unit[-1:])
        if kwarg is not None:
            try:
                return datetime.now(tz) - timedelta(**{kwarg: float(amount_unit[:-1])})
            except ValueError:
                pass  # unparseable amount — the ISO branch refuses it

    dt = datetime.fromisoformat(time_str.strip())
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=tz)
    return dt


class _CoverageProbe(NamedTuple):
    """What the connector could say about one empty channel."""

    available: bool | None
    metadata: Any  # ArchiverMetadata | None — untyped to keep the import lazy
    note: str | None


def _pin_utc(dt: datetime | None) -> datetime | None:
    """pymongo reads naive datetimes as UTC; make that explicit before comparing."""
    if dt is None:
        return None
    return dt.replace(tzinfo=UTC) if dt.tzinfo is None else dt.astimezone(UTC)


def _classify_coverage(
    start_utc: datetime, end_utc: datetime, probe: _CoverageProbe
) -> dict[str, Any]:
    """One empty channel's entry: a verdict, plus bounds when they are known."""
    md = probe.metadata
    # ``None`` from either probe is "this archiver cannot say", never "not archived".
    if probe.available is False or (md is not None and md.is_archived is False):
        return {"verdict": "never_recorded"}
    a_start = _pin_utc(md.archival_start) if md is not None else None
    a_end = _pin_utc(md.archival_end) if md is not None else None
    if a_start is None or a_end is None:
        entry: dict[str, Any] = {"verdict": "coverage_unknown"}
        if a_end is not None:
            entry["archive_end"] = a_end.isoformat()
        # A description beside "not known to be archived" is only why it cannot say.
        if md is not None and md.is_archived and md.description:
            entry["archiver_says"] = md.description
        if probe.note:
            entry["note"] = probe.note
        return entry
    if end_utc < a_start:
        verdict = "window_precedes_archive"
    elif start_utc > a_end:
        verdict = "window_follows_archive"
    else:
        verdict = "gap_within_coverage"
    return {
        "verdict": verdict,
        "archive_start": a_start.isoformat(),
        "archive_end": a_end.isoformat(),
    }


def _coverage_message(
    start_utc: datetime, end_utc: datetime, overall: str, channels: dict[str, dict[str, Any]]
) -> str:
    """Plain language for the agent: the asked window, the real bounds, no guessing."""
    window = f"{start_utc.isoformat()} → {end_utc.isoformat()}"
    n = len(channels)
    noun = "1 channel" if n == 1 else f"{n} channels"
    if overall == "window_precedes_archive":
        oldest = min(entry["archive_start"] for entry in channels.values())
        return (
            f"No archived data for {noun} in {window}: archiving begins {oldest}, "
            f"after the queried window ends. The archive reports only what it holds — "
            f"nothing is extrapolated. Data exists from {oldest} onward."
        )
    if overall == "window_follows_archive":
        newest = max(entry["archive_end"] for entry in channels.values())
        return (
            f"No archived data for {noun} in {window}: the archive's newest sample is "
            f"{newest}, before the queried window begins. If this deployment records "
            f"continuously, recording may have stopped."
        )
    if overall == "never_recorded":
        return (
            f"Not in this archive: {', '.join(channels)}. No history was ever "
            f"recorded for {'this channel' if n == 1 else 'these channels'}."
        )
    if overall == "gap_within_coverage":
        return (
            f"The queried window {window} lies inside archive coverage but holds no "
            f"samples for {noun}: nothing was recorded there. That is not data "
            f"awaiting synthesis — whether an empty window is expected depends on "
            f"how this deployment archives (continuously, on change, or per event)."
        )
    if overall == "coverage_unknown":
        return (
            f"No data in {window} for {noun}, and this archiver backend reports no "
            f"coverage bounds, so the reason cannot be determined from here."
        )
    counts = Counter(entry["verdict"] for entry in channels.values())
    parts = ", ".join(f"{count}× {verdict}" for verdict, count in counts.items())
    return (
        f"No archived data in {window} for {noun}, for differing reasons: {parts}. "
        f"See coverage.channels for each channel's verdict and bounds."
    )


async def _probe_coverage(connector: Any, channels: list[str]) -> dict[str, _CoverageProbe]:
    """Ask the connector about each empty channel; a failed probe is a note.

    A note names the failure's class only; its text, which can carry the
    archiver's URL, goes to the server log.

    All probes share :data:`COVERAGE_BUDGET_S`. Past it no further channel is
    asked: a request can run on in its thread after it is cancelled.

    A refused availability probe (an archiver that is not connected refuses
    it) is the note of a channel whose metadata answered. Failures degrade to
    ``coverage_unknown`` downstream rather than raising:
    the data that DID come back must never be lost to its own explanation.
    """
    loop = asyncio.get_running_loop()
    deadline = loop.time() + COVERAGE_BUDGET_S
    refused: str | None = None
    try:
        async with asyncio.timeout_at(deadline):
            availability = await connector.check_availability(channels)
    except Exception as exc:  # any probe failure degrades, none propagate
        logger.warning("archiver availability probe failed", exc_info=True)
        availability = {}
        refused = f"availability probe failed: {type(exc).__name__}"
    probes: dict[str, _CoverageProbe] = {}
    for ch in channels:
        if loop.time() >= deadline:
            note = refused or NOT_ASKED_NOTE
            probes[ch] = _CoverageProbe(available=availability.get(ch), metadata=None, note=note)
            continue
        try:
            async with asyncio.timeout_at(deadline):
                md = await connector.get_metadata(ch)
        except Exception as exc:
            logger.warning("archiver metadata probe failed for %s", ch, exc_info=True)
            note = f"metadata probe failed: {type(exc).__name__}"
            probes[ch] = _CoverageProbe(available=availability.get(ch), metadata=None, note=note)
        else:
            probes[ch] = _CoverageProbe(available=availability.get(ch), metadata=md, note=refused)
    return probes


def _compose_coverage(
    start_utc: datetime,
    end_utc: datetime,
    probes: dict[str, _CoverageProbe],
    earlier: Container[str] = (),
) -> dict[str, Any] | None:
    """Explain the empty channels of a read, from facts — or admit not knowing.

    *earlier* holds the channels that have a sample from before the window.

    Returns ``None`` when nothing was empty (the common path adds no block, no
    tokens, no schema noise). Never raises: an explanation that failed to
    compose must not cost the agent the data that DID come back.
    """
    if not probes:
        return None
    channels = {ch: _classify_coverage(start_utc, end_utc, probe) for ch, probe in probes.items()}
    verdicts = {entry["verdict"] for entry in channels.values()}
    overall = next(iter(verdicts)) if len(verdicts) == 1 else "mixed"
    message = _coverage_message(start_utc, end_utc, overall, channels)
    held = [ch for ch in channels if ch in earlier]
    if held:
        message += (
            f" {', '.join(held)}: a channel recorded on change has no sample while its value does "
            "not change, and a channel the archive lost has none either; this read cannot tell the "
            "two apart. Say last_before with its time, not as a measurement in the window."
        )
    if any("archiver_says" in entry for entry in channels.values()):
        message += " archiver_says is what the archiver says of the channel now, not of the window."
    return {"verdict": overall, "message": message, "channels": channels}


def _provenance(
    archiver_section: Any, connector: Any, situation: target_banner.TargetSituation
) -> dict[str, str]:
    """Who served this read: the session's control-system target and the archiver.

    Four keys, always all four, stamped identically onto the saved query block
    and the artifact's metadata — the ``bin_size_source`` rule applied to
    identity: a fact the tool knows and the reader cannot recover later has to
    travel with the data.

    * ``target`` / ``target_source`` — the control-system target the session was
      on when the read ran. Archived data is not routed through that target (see
      :func:`archiver_read`), but a plot of it is read next to live values from
      one, so which one was current is part of what the numbers mean. The target
      comes from the shared resolver in
      :mod:`~osprey.mcp_server.control_system.target_banner`, never from a second
      reading of the state file; a session on the baseline (or with no readable
      state at all) stamps :data:`TARGET_SOURCE_BASELINE`.
    * ``archiver_type`` — the configured archiver type, resolved by the same
      :func:`~osprey_connectors.types.resolve_archiver_type` the factory uses, so
      the stamp cannot disagree with what was actually built.
    * ``archiver_backend`` — the connector class that served it. The class name
      and nothing else: an endpoint or connection string would put a host — or a
      credential — into an artifact that outlives the session.

    Args:
        archiver_section: The ``archiver`` config block.
        connector: The archiver connector instance that served this read.
        situation: The session's target, as resolved once for this read.
    """
    return {
        "target": situation.control_target or NO_TARGET_WORD,
        "target_source": TARGET_SOURCE_SESSION if situation.switched else TARGET_SOURCE_BASELINE,
        "archiver_type": resolve_archiver_type(archiver_section),
        "archiver_backend": type(connector).__name__,
    }


def _is_trace(value: Any) -> bool:
    """Whether one archived sample is a waveform trace (a sequence of points)."""
    return isinstance(value, (list, tuple, np.ndarray))


def _json_trace(trace: Any) -> list[float | None]:
    """A trace as a JSON-safe list: floats, with JSON null for a NaN point."""
    return [
        None if (p is None or (isinstance(p, float) and math.isnan(p))) else p
        for p in (trace.tolist() if isinstance(trace, np.ndarray) else list(trace))
    ]


def _trace_stats(trace: Any) -> dict[str, Any]:
    """``points`` of one trace, and min/max/mean over its finite points."""
    arr = np.asarray(trace, dtype=float) if trace is not None else np.empty(0)
    stats: dict[str, Any] = {"points": int(arr.size)}
    finite = arr[np.isfinite(arr)]
    if finite.size:
        stats["min"] = float(finite.min())
        stats["max"] = float(finite.max())
        stats["mean"] = round(float(finite.mean()), 6)
    return stats


def _json_values(column: "pd.Series[Any]") -> list[Any]:
    """A value column as a JSON-safe list, with None for a null sample."""
    # ``.astype(object)`` first is required or ``where`` puts NaN back in
    # place of None on float columns.
    return column.astype(object).where(column.notna(), None).tolist()


def _last_before(
    rows: "pd.DataFrame", start: datetime, options: tuple[str, ...] | None
) -> dict[str, Any]:
    """The newest of a channel's *rows* from before the window, with its own time.

    A labelled channel (one with *options*) gives index and label, a waveform
    channel the stats of the trace.
    """
    newest = rows.tail(1)
    timestamp = newest["timestamp"].iloc[0]
    (value,) = _json_values(newest["value"])
    if options is not None:
        index, label = _index_and_label(value, options)
        sample = {"index": index, "label": label}
    elif _is_trace(value):
        sample = _trace_stats(value)
    else:
        sample = {"value": value}
    return {
        "timestamp": timestamp.isoformat(),
        **sample,
        "seconds_before_window": int((start - timestamp).total_seconds()),
    }


def _cadence_seconds(timestamps: "pd.Series[pd.Timestamp]") -> int | float | None:
    """The median spacing of a channel's traces, in seconds; None below two traces."""
    import pandas as pd

    if len(timestamps) < 2:
        return None
    seconds = float(pd.Series(timestamps).diff().dropna().median().total_seconds())
    return int(seconds) if seconds.is_integer() else seconds


def _machine_words(target: str) -> str:
    """The words a refusal names the machine *target* is by: the published kind's."""
    return KIND_WORDS[published_target_kind(target)]


def _roster_labels(config: dict[str, Any]) -> dict[str, tuple[str, ...]]:
    """Every labelled channel's labels, by address, read once from the channel roster.

    A ``bool`` or ``enum`` channel is archived as its option index; these are
    the labels those indices name. A bool the facility file gives no options
    takes the default labels. No roster means no labels: every channel is
    then returned as the archive served it.
    """
    roster = registered_channels(config)
    labels: dict[str, tuple[str, ...]] = {}
    for record in roster.records:
        if record.value_type not in LABELLED_TYPES:
            continue
        if record.options is None and record.value_type != "bool":
            continue
        labels[record.address] = tuple(channel_labels({"options": record.options}))
    return labels


def _index_and_label(value: Any, options: tuple[str, ...]) -> tuple[Any, str | None]:
    """One archived sample of a labelled channel as ``(index, label)``.

    An integral number is the option index; a string that is one of the labels
    is that label (a backend serving labels); a null is ``(None, None)``. An
    index outside the options keeps its value and has no label.
    """
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return None, None
    if isinstance(value, str):
        if value in options:
            return options.index(value), value
        return value, None
    integral = isinstance(value, int | np.integer | np.bool_) or (
        isinstance(value, float | np.floating) and float(value).is_integer()
    )
    if not integral:
        return value, None
    index = int(value)
    if 0 <= index < len(options):
        return index, options[index]
    return index, None


@mcp.tool()
async def archiver_read(
    channels: list[str],
    start_time: str,
    end_time: str = "now",
    processing: str = "raw",
    bin_size: int | None = None,
) -> str:
    """Retrieve historical archived data for one or more channels.

    Data is always saved to a workspace file and a compact summary is returned.

    Args:
        channels: List of PV/channel addresses to query.
        start_time: Start of the time range — ISO-8601 ("2026-04-03T14:00") or
            relative (e.g. "2h ago"). Nothing else: a dotted or slashed date is
            ambiguous and is refused rather than read one way.
        end_time: End of the time range (default "now"), same spellings.
        processing: Aggregation within each bin — one of "raw", "mean", "min",
            "max", "median", "std", "count".
        bin_size: Bin size in seconds. ``None`` (the default) picks a
            whole-second bin from the span so a continuously archived channel
            returns at most about 10 000 points (``archiver.auto_bin_points``
            in config.yml): 1 s for anything under ~2.8 hours, 9 s for a day,
            ~53 minutes for a year. The bin actually used is reported as
            ``summary.bin_size`` with ``summary.bin_size_source`` ``"auto"``;
            pass ``bin_size`` explicitly to override it. ``0`` requests full
            resolution — every real archived sample in range, with no per-bin
            decimation — and is only valid with processing="raw" (an aggregate
            has no bin to aggregate over). Negative values are rejected.
            A waveform channel is never binned, whatever ``bin_size`` says:
            every stored trace in range comes back whole and raw at the
            channel's stored cadence, and ``summary.waveforms`` says so.

    Returns:
        JSON summary with per-channel point counts and stats, the bin that was
        used and whether it was requested or chosen automatically, and the
        data file path. When a requested channel has zero points in the
        window, ``summary.coverage`` explains why — the window precedes/follows
        the archive's real bounds, the channel was never recorded, or the
        window holds an honest gap — so an empty answer is never a silent one.
        The newest sample from before the window, when a raw read brings one,
        is ``last_before`` in the channel's entry, with its own time. It is the
        last recorded value, not a point of the window: say it with its time,
        not as a measurement in the window.
        The saved query block and the artifact's metadata additionally carry a
        provenance stamp naming the session's control-system target and the
        archiver that served the data.

        A waveform channel's entry in ``summary.per_channel`` counts its traces
        as ``points`` and their summed length as ``elements``, and lists every
        trace's own stats (timestamp, points, min, max, mean) under
        ``traces``. A waveform the archive stores reduced (block means of a
        large waveform) also carries ``reduction`` there and in its series
        entry: the live channel's ``shape``, the ``stored_shape`` of every
        returned trace, the ``factors`` per axis and ``values: mean``; and
        ``summary.waveforms.reduced`` names those channels. One read may return at most ``WAVEFORM_ELEMENT_BUDGET``
        (32 000) waveform points over all its waveform channels; a larger
        read is refused, naming the budget, and a shorter time range fits.
    """
    import pandas as pd

    if not channels:
        return make_error(
            "validation_error",
            "No channels provided.",
            ["Provide at least one channel address."],
        )

    if processing not in PROCESSING_MODES:
        return make_error(
            "validation_error",
            f"Unknown processing mode '{processing}'.",
            [f"Use one of: {', '.join(PROCESSING_MODES)}."],
        )

    if bin_size is not None and bin_size < 0:
        return make_error(
            "validation_error",
            f"bin_size must be >= 0 (got {bin_size}).",
            ["Use 0 for full resolution, or a positive number of seconds."],
        )

    if bin_size == 0 and processing != "raw":
        return make_error(
            "validation_error",
            f"bin_size=0 (full resolution) requires processing='raw' (got "
            f"processing={processing!r}); an aggregate has no bin to aggregate over.",
            [
                "Use processing='raw' with bin_size=0 for full resolution.",
                "Or choose a positive bin_size to use an aggregate processing mode.",
            ],
        )

    try:
        start_dt = _parse_time(start_time)
    except Exception as exc:
        return make_error(
            "validation_error",
            f"Could not parse start_time '{start_time}': {exc}",
            [
                "Use ISO-8601 (2026-04-03, 2026-04-03T14:00) or a relative "
                "expression like '2h ago'.",
                "A dotted or slashed date (03.04.2026) is ambiguous and is not read.",
            ],
        )

    try:
        end_dt = _parse_time(end_time)
    except Exception as exc:
        return make_error(
            "validation_error",
            f"Could not parse end_time '{end_time}': {exc}",
            [
                "Use ISO-8601 (2026-04-03, 2026-04-03T14:00), a relative "
                "expression like '2h ago', or 'now'.",
                "A dotted or slashed date (03.04.2026) is ambiguous and is not read.",
            ],
        )

    async with connector_error_handler("archiver_read", connector_name="archiver"):
        from osprey.mcp_server.control_system.server_context import get_server_context

        registry = get_server_context()

        # The connector contract forbids a backend from serving a width other
        # than the one asked for, so the tool — the only layer that knows the
        # span — is where a default bin gets chosen. Having chosen it, it says
        # so in the summary: an auto-picked parameter the agent cannot see
        # would be the dishonest version of this feature.
        if bin_size is None:
            target_points = registry.get("archiver.auto_bin_points", DEFAULT_AUTO_BIN_POINTS)
            if (
                isinstance(target_points, bool)
                or not isinstance(target_points, int)
                or target_points < 1
            ):
                return make_error(
                    "configuration_error",
                    f"archiver.auto_bin_points must be a positive integer (got {target_points!r}).",
                    [
                        "Fix archiver.auto_bin_points under `config:` in profile.yml, or remove it "
                        "to use "
                        f"the default of {DEFAULT_AUTO_BIN_POINTS}.",
                    ],
                )
            resolved_bin = auto_bin_seconds(end_dt - start_dt, target_points)
            bin_source = "auto"
        else:
            resolved_bin = bin_size
            bin_source = "requested"

        # The archive belongs to the machine. One `archiver:` block serves the
        # deployment, and it holds the past of some targets and not others
        # (osprey_connectors.archive_targets): the facility's appliance for the
        # live machine and the stand-in that rehearses it, the deployment's own
        # store for the virtual accelerator. A session on any other target is
        # told it has no archive, never shown another machine's past.
        situation = target_banner.resolve_target_situation()
        # A login with no control target has no machine whose past this is.
        target_banner.refuse_without_a_target(situation, subject="The archive read")
        machine = situation.control_target or ""  # a target: refused above without one
        if archive_withheld(registry.config.raw, machine):
            served = sorted(archive_targets(registry.config.raw))
            if resolve_archiver_type(registry.config.archiver) == _NO_ARCHIVER:
                # The deployment states it keeps no history: the same answer,
                # with no target to send the session to.
                return make_error(
                    "no_archive",
                    f"No archive for {_machine_words(machine)} here: this "
                    f"deployment keeps no history (archiver.type is {_NO_ARCHIVER}), so no "
                    "target of it has a past to read.",
                    [
                        "Tell the user that this deployment records no history; "
                        "only live values can be read.",
                        "Do not reconstruct a history from live reads or from memory.",
                    ],
                    details={"target": situation.control_target, "archive_targets": served},
                )
            holds = ", ".join(_machine_words(t) for t in served) or "no machine"
            return make_error(
                "no_archive",
                f"No archive for {_machine_words(machine)} here: this "
                f"deployment's archiver ({resolve_archiver_type(registry.config.archiver)}) "
                f"holds the past of {holds}, and a session is never shown another "
                "machine's past.",
                [
                    "Switch to a target this archive belongs to before reading history.",
                    "Ask for the target roster to see which targets this deployment offers.",
                ],
                details={"target": situation.control_target, "archive_targets": served},
            )

        # The archiver connector is HTTP/pymongo-class — an appliance or a
        # database, never Channel Access — so this read is NOT routed through
        # the connector-host child that serves the control system, and must
        # never be gated on that child being alive: history stays readable
        # exactly when a diagnosis needs it most. Beyond the gate above, the
        # only thing the control target contributes is provenance.
        connector = await registry.archiver()
        provenance = _provenance(registry.config.archiver, connector.connector, situation)

        # Deduplicate: all counts below must describe what was actually queried.
        unique_channels = list(dict.fromkeys(channels))

        # A labelled channel is archived as its option index, whichever backend
        # stores it; its labels come from the roster, loaded once per read. It
        # is always requested raw — the last real sample per bin — because an
        # aggregate of option indices (a mean of 0 and 3) names no state.
        all_labels = _roster_labels(registry.config.raw)
        labels = {ch: all_labels[ch] for ch in unique_channels if ch in all_labels}
        if processing == "raw" or not labels:
            requests = [(unique_channels, processing)]
        else:
            requests = [
                ([ch for ch in unique_channels if ch not in labels], processing),
                ([ch for ch in unique_channels if ch in labels], "raw"),
            ]
            requests = [(chans, mode) for chans, mode in requests if chans]
        frames = [
            await connector.get_data(
                chans,
                start_dt,
                end_dt,
                precision_ms=resolved_bin * 1000,
                processing=mode,
            )
            for chans, mode in requests
        ]
        # Read before the frames are joined: a concatenation keeps no attrs.
        reductions: dict[str, Any] = {}
        for frame in frames:
            reductions.update(frame.attrs.get(_REDUCTIONS_ATTR) or {})
        df = frames[0] if len(frames) == 1 else pd.concat(frames, ignore_index=True)

        series: dict[str, dict[str, Any]] = {}
        per_channel: dict[str, dict[str, Any]] = {}
        total_points = 0

        # An archiver may send the newest sample from before the window ahead
        # of a raw read's samples, at its own time. It is not a point of the
        # window. A bin of an aggregate is: its stamp can lie before the start
        # although its samples lie inside.
        is_earlier = df["timestamp"] < start_dt
        if processing != "raw":
            is_earlier &= df["channel"].isin(list(labels))
        earlier_rows = dict(tuple(df[is_earlier].groupby("channel", sort=False)))
        earlier = {ch: earlier_rows[ch] for ch in unique_channels if ch in earlier_rows}
        by_channel = dict(tuple(df[~is_earlier].groupby("channel", sort=False)))
        no_samples = df.iloc[:0]

        # A channel whose samples are sequences is a waveform. The budget is
        # checked before anything is built or saved, so an over-budget read
        # leaves no artifact behind.
        waveform_channels = [
            ch
            for ch in unique_channels
            if any(
                _is_trace(v)
                for rows in (by_channel, earlier)
                for v in rows.get(ch, no_samples)["value"]
            )
        ]
        trace_lengths = [
            len(v)
            for ch in waveform_channels
            for v in by_channel.get(ch, no_samples)["value"]
            if _is_trace(v)
        ]
        elements = sum(trace_lengths)
        if elements > WAVEFORM_ELEMENT_BUDGET:
            trace_len = max(trace_lengths)
            fits = WAVEFORM_ELEMENT_BUDGET // max(1, trace_len * len(waveform_channels))
            return make_error(
                "validation_error",
                f"Read refused: {elements:,} waveform elements in range exceed the "
                f"{WAVEFORM_ELEMENT_BUDGET:,}-element budget of one archiver_read "
                f"({len(trace_lengths)} traces over {len(waveform_channels)} waveform "
                "channel(s)).",
                [
                    f"Request a shorter time range: about {fits} trace(s) of {trace_len} "
                    "points per waveform channel fit the budget.",
                    "Or read fewer waveform channels at once.",
                ],
            )

        # Iterate requested channels so key order matches the request and a
        # channel with no data still gets an empty entry.
        for ch in unique_channels:
            sub = by_channel.get(ch, no_samples)
            timestamps = [ts.isoformat() for ts in sub["timestamp"]]
            if ch in waveform_channels:
                traces = [_json_trace(v) if _is_trace(v) else None for v in sub["value"]]
                trace_stats = [
                    _trace_stats(v) if _is_trace(v) else {"points": 0} for v in sub["value"]
                ]
                series[ch] = {"timestamps": timestamps, "values": traces, "stats": trace_stats}
                if ch in reductions:
                    series[ch]["reduction"] = reductions[ch]
                points = len(sub)
                total_points += points
                waveform_entry: dict[str, Any] = {
                    "points": points,
                    "elements": sum(st["points"] for st in trace_stats),
                    "bin_size": 0,
                }
                cadence = _cadence_seconds(sub["timestamp"])
                if cadence is not None:
                    waveform_entry["cadence_s"] = cadence
                if ch in reductions:
                    waveform_entry["reduction"] = reductions[ch]
                waveform_entry["traces"] = [
                    {"timestamp": ts, **st} for ts, st in zip(timestamps, trace_stats, strict=True)
                ]
                per_channel[ch] = waveform_entry
                continue

            if ch in labels:
                options = labels[ch]
                pairs = [_index_and_label(v, options) for v in sub["value"].astype(object)]
                indices = [index for index, _ in pairs]
                sample_labels = [label for _, label in pairs]
                series[ch] = {
                    "timestamps": timestamps,
                    "values": indices,
                    "labels": sample_labels,
                    "options": list(options),
                }
                points = len(sub)
                total_points += points
                labelled_entry: dict[str, Any] = {
                    "points": points,
                    "processing": "raw",
                    "options": list(options),
                }
                if points:
                    labelled_entry["last"] = {
                        "timestamp": timestamps[-1],
                        "index": indices[-1],
                        "label": sample_labels[-1],
                    }
                per_channel[ch] = labelled_entry
                continue

            series[ch] = {"timestamps": timestamps, "values": _json_values(sub["value"])}

            points = len(sub)
            total_points += points

            stats: dict[str, Any] = {"points": points}
            # Enum/status channels hold strings: "points" counts every sample,
            # min/max/mean cover only the numeric ones.
            numeric = pd.to_numeric(sub["value"], errors="coerce")
            if numeric.notna().any():
                stats["min"] = float(numeric.min())
                stats["max"] = float(numeric.max())
                stats["mean"] = round(float(numeric.mean()), 6)
            per_channel[ch] = stats

        for ch, rows in earlier.items():
            last_before = _last_before(rows, start_dt, labels.get(ch))
            per_channel[ch]["last_before"] = last_before
            series[ch]["last_before"] = last_before

        empty_channels = [ch for ch in unique_channels if per_channel[ch]["points"] == 0]
        coverage = None
        if empty_channels:
            probes = await _probe_coverage(connector, empty_channels)
            coverage = _compose_coverage(
                start_dt.astimezone(UTC), end_dt.astimezone(UTC), probes, earlier
            )

        # Full data payload goes to file; compact summary returned inline
        data_payload: dict[str, Any] = {
            "query": {
                "channels": unique_channels,
                "start_time": str(start_dt),
                "end_time": str(end_dt),
                "processing": processing,
                "bin_size": resolved_bin,
                "bin_size_source": bin_source,
                **provenance,
            },
            "series": series,
        }
        waveforms = None
        if waveform_channels:
            waveforms = {
                "channels": waveform_channels,
                "elements": elements,
                "element_budget": WAVEFORM_ELEMENT_BUDGET,
                "note": WAVEFORM_NOTE,
            }
            reduced = [ch for ch in waveform_channels if ch in reductions]
            if reduced:
                waveforms["reduced"] = reduced
                waveforms["reduced_note"] = REDUCED_WAVEFORM_NOTE
            data_payload["query"]["waveforms"] = waveforms

        summary = {
            "channels_queried": len(unique_channels),
            "total_points": total_points,
            "time_range": {"start": str(start_dt), "end": str(end_dt)},
            "bin_size": resolved_bin,
            "bin_size_source": bin_source,
            "per_channel": per_channel,
        }
        if waveforms is not None:
            summary["waveforms"] = waveforms
        if earlier:
            summary["before_window"] = BEFORE_WINDOW_NOTE
        if coverage is not None:
            summary["coverage"] = coverage
        access_details = {
            "data_file_structure": {
                "root_keys": ["query", "series"],
                "series_format": (
                    "mapping of channel name to {'timestamps': [...], 'values': [...]}; "
                    "a labelled (bool/enum) channel also carries 'labels' and 'options'"
                ),
            },
            "access_pattern": (
                'json_data["series"]["<channel>"]  ->  {"timestamps": [...], "values": [...]}'
                " — one entry per requested channel; the channel names are the keys of"
                " summary.per_channel"
            ),
            "schema": {
                "query": (
                    "the parameters this read actually used, after deduplicating "
                    "channels. start_time/end_time are facility-local wall-clock "
                    "strings (e.g. with a '-08:00' offset) — NOT the UTC used for "
                    "series timestamps. It also carries the provenance stamp: "
                    "'target'/'target_source' name the control-system target the "
                    "session was on, and 'archiver_type'/'archiver_backend' name "
                    "the archiver that served the data."
                ),
                "series": (
                    "each channel's own real samples as two parallel arrays of equal "
                    "length, timestamps ascending within the channel. Channels are "
                    "NOT aligned to each other: independent timestamps and counts. In a raw "
                    "read a sample from before the window is not in the arrays: it is "
                    "'last_before' beside them."
                ),
                "timestamps": "ISO-8601 UTC strings, one per sample.",
                "values": (
                    "one real sample per timestamp: numeric, the channel's own string "
                    "for an enum/status channel, or JSON null where the archived "
                    "sample itself was null. 'points' counts all of them; min/max/mean "
                    "are computed over the numeric ones only. A waveform channel's value "
                    "is one whole trace per timestamp — a list of floats, JSON null for a "
                    "missing point — and its series also carries 'stats', one "
                    "{points, min, max, mean} per trace, parallel to 'values'. A "
                    "labelled (bool/enum) channel's value is its option index, and its "
                    "series also carries 'labels' (the state each index names, parallel "
                    "to 'values'; null for a null sample or an index outside the options) "
                    "and 'options' (every label, in index order). Name its state by the "
                    "label, never the bare index. A labelled channel is always read raw "
                    "(the last real sample per bin), whatever 'processing' says; its "
                    "summary entry says so and gives the 'last' sample's index and label."
                ),
            },
        }

        # Save via ArtifactStore (unified)
        from osprey.stores.artifact_store import get_artifact_store

        store = get_artifact_store()
        entry = store.save_data(
            tool="archiver_read",
            data=data_payload,
            title=f"Archiver data for {len(unique_channels)} channel(s)",
            description=(
                f"Archiver data for {len(unique_channels)} channel(s), {total_points} points"
            ),
            summary=summary,
            access_details=access_details,
            metadata={"data_type": "timeseries", **provenance},
        )

        return json.dumps(entry.to_tool_response(), default=str)
