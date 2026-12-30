"""Tests for the archiver_read MCP tool.

Covers: time parsing, raw vs processed data, artifact persistence,
timeout handling, and error format compliance.

Note: archiver_read uses the registry to get the archiver connector.
The connector returns the canonical long-format DataFrame (columns
``timestamp``, ``channel``, ``value``), and archiver_read always saves the
per-channel series to the ArtifactStore.
"""

import asyncio
import json
from datetime import UTC, datetime, timedelta
from unittest.mock import AsyncMock, patch

import pandas as pd
import pytest

from osprey.mcp_server.control_system.server_context import initialize_server_context
from osprey_connectors.archiver._timerange import long_frame
from osprey_connectors.workspace import DEFAULT_AGENT_DATA_BASE_DIR
from tests.facility.served_tree import served_tree
from tests.mcp_server.conftest import (
    assert_raises_error,
    extract_response_dict,
    get_tool_fn,
)

_FIRST_STAMP = "2024-01-15T10:00:00Z"


def _make_archiver_df(channels_data, first=_FIRST_STAMP):
    """Build a mock long-format DataFrame via :func:`long_frame`, the builder
    every real connector uses. Each channel has one value a minute from
    ``first`` on, so lengths may differ per channel.
    """
    series = {
        ch: pd.Series(values, index=pd.date_range(first, periods=len(values), freq="min"))
        for ch, values in channels_data.items()
    }
    return long_frame(series)


def _get_archiver_read():
    from osprey.mcp_server.control_system.tools.archiver_read import archiver_read

    return get_tool_fn(archiver_read)


def _wire_archiver_project(project, monkeypatch):
    """Make *project* the CWD, wired to the mock archiver, with the server context up."""
    monkeypatch.chdir(project)
    (project / "config.yml").write_text("archiver:\n  type: mock_archiver\n")
    initialize_server_context()
    return project


@pytest.fixture
def archiver_project(tmp_path, monkeypatch):
    """A project CWD wired to the mock archiver, with the server context up."""
    return _wire_archiver_project(tmp_path, monkeypatch)


@pytest.fixture
def archiver_read_tool(archiver_project):  # noqa: ARG001 - the tool resolves its archiver through the rendered project
    """``(tool, connector)`` with the archiver connector factory patched out.

    Set ``connector.get_data.return_value`` (or ``.side_effect``), then await
    the tool. Tests that need the real ``MockArchiverConnector`` take
    ``archiver_project`` instead.

    The coverage probes carry benign defaults — every channel available,
    metadata archived but boundless — because a bare ``AsyncMock`` would hand
    the empty-channel path awaitable mocks instead of ``ArchiverMetadata`` and
    blow up on the first datetime comparison. Boundless metadata classifies as
    ``coverage_unknown``, the verdict that asserts nothing about a store this
    mock never had. Tests that exercise a specific verdict override them.
    """
    from osprey_connectors.archiver._base import ArchiverMetadata

    connector = AsyncMock()
    connector.check_availability.side_effect = lambda chans: dict.fromkeys(chans, True)
    connector.get_metadata.side_effect = lambda ch: ArchiverMetadata(channel=ch, is_archived=True)
    with patch(
        "osprey_connectors.factory.ConnectorFactory.create_archiver_connector",
        new_callable=AsyncMock,
        return_value=connector,
    ):
        yield _get_archiver_read(), connector


async def test_archiver_read_basic(archiver_read_tool):
    """Basic archiver read returns summary with data file path."""
    fn, connector = archiver_read_tool
    connector.get_data.return_value = _make_archiver_df({"SR:CURRENT:RB": [500.1, 500.3]})

    result = await fn(
        channels=["SR:CURRENT:RB"],
        start_time="2024-01-15T10:00:00",
        end_time="2024-01-15T11:00:00",
    )

    data = extract_response_dict(result)
    assert data["status"] == "success"
    assert "artifact_id" in data
    assert "data_file" in data
    assert data["summary"]["channels_queried"] == 1
    assert data["summary"]["total_points"] == 2
    assert "SR:CURRENT:RB" in data["summary"]["per_channel"]
    assert data["summary"]["per_channel"]["SR:CURRENT:RB"]["points"] == 2

    # access_details is returned inline so Claude knows how to read the data file
    ad = data["access_details"]
    assert ad["data_file_structure"]["root_keys"] == ["query", "series"]
    assert 'json_data["series"]["<channel>"]' in ad["access_pattern"]
    # The schema text must say channels are not aligned, and that
    # query.start_time/end_time are facility-local strings.
    assert "not" in ad["schema"]["series"].lower()
    assert "aligned" in ad["schema"]["series"].lower()
    assert "facility-local" in ad["schema"]["query"].lower()
    # Values can be null, and "points" counts those nulls too.
    assert "null" in ad["schema"]["values"].lower()
    assert "points" in ad["schema"]["values"].lower()


async def test_access_details_states_the_read_rule_once(archiver_read_tool):
    """The inline read guidance is stated once, not once per channel.

    ``access_details`` rides on every response, so it must be identical for a
    1-channel and a 20-channel read, and carry nothing ``summary``/``query``
    already carry.
    """
    fn, connector = archiver_read_tool

    async def read(channels):
        connector.get_data.return_value = _make_archiver_df(dict.fromkeys(channels, [500.0, 500.1]))
        result = await fn(channels=channels, start_time="2024-01-15T10:00:00")
        return extract_response_dict(result)["access_details"]

    one = await read(["SR:CH00:RB"])
    twenty = await read([f"SR:CH{i:02d}:RB" for i in range(20)])

    assert one == twenty

    # Nothing that summary/query already report.
    for duplicated in ("total_points", "processing", "bin_size"):
        assert duplicated not in one

    # The access rule survives, stated once with a placeholder.
    pattern = one["access_pattern"]
    assert 'json_data["series"]' in pattern
    assert "timestamps" in pattern and "values" in pattern
    assert "per_channel" in pattern  # says where to find the channel names
    assert set(one["schema"]) == {"query", "series", "timestamps", "values"}


async def test_archiver_read_relative_time(archiver_read_tool):
    """Archiver read with relative time strings (e.g., '1h ago')."""
    fn, connector = archiver_read_tool
    connector.get_data.return_value = _make_archiver_df(
        {"SR:CURRENT:RB": [500.0, 500.1]}, first=datetime.now(UTC) - timedelta(minutes=30)
    )

    result = await fn(
        channels=["SR:CURRENT:RB"],
        start_time="1h ago",
        end_time="now",
    )

    data = extract_response_dict(result)
    assert data["status"] == "success"
    assert data["summary"]["per_channel"]["SR:CURRENT:RB"]["points"] == 2


def test_parse_time_interprets_naive_input_as_facility_local(monkeypatch):
    """A naive operator time string is localized to the facility zone, not UTC.

    Guards the contract the agent timezone rule promises (archiver_read times are
    facility-local). A regression to ``tzinfo=UTC`` would query a shifted window.
    """
    from zoneinfo import ZoneInfo

    from osprey.mcp_server.control_system.tools import archiver_read as mod

    tokyo = ZoneInfo("Asia/Tokyo")  # UTC+9, fixed offset (no DST)
    monkeypatch.setattr(mod, "get_facility_timezone", lambda: tokyo)

    parsed = mod._parse_time("2026-06-01 12:00:00")  # naive, no offset
    assert parsed.tzinfo is not None
    assert parsed.utcoffset().total_seconds() == 9 * 3600  # facility-local, not UTC

    # An explicit offset in the input is respected, not overridden.
    aware = mod._parse_time("2026-06-01T12:00:00+00:00")
    assert aware.utcoffset().total_seconds() == 0


@pytest.mark.parametrize(
    ("expression", "expected_delta"),
    [
        ("45s ago", timedelta(seconds=45)),
        ("30m ago", timedelta(minutes=30)),
        ("1h ago", timedelta(hours=1)),
        ("2d ago", timedelta(days=2)),
        ("1w ago", timedelta(weeks=1)),
        ("0.5h ago", timedelta(minutes=30)),  # fractional amount
        ("1e3s ago", timedelta(seconds=1000)),  # exponent notation
        ("-3h ago", timedelta(hours=-3)),  # negative amount: forward in time
        ("  10m   ago", timedelta(minutes=10)),  # outer and inner whitespace
        ("1H AGO", timedelta(hours=1)),  # case-insensitive
    ],
)
def test_parse_time_relative_expressions(expression, expected_delta, monkeypatch):
    """Every supported unit suffix maps to its own timedelta keyword."""
    from datetime import UTC

    from osprey.mcp_server.control_system.tools import archiver_read as mod

    monkeypatch.setattr(mod, "get_facility_timezone", lambda: UTC)

    before = datetime.now(UTC)
    parsed = mod._parse_time(expression)
    after = datetime.now(UTC)

    assert before - expected_delta <= parsed <= after - expected_delta


@pytest.mark.parametrize(
    "expression",
    [
        "2 days ago",  # spelled-out unit — "2 day" is not a float
        "1 hour ago",
        "1.5.2h ago",  # recognized unit, unparseable amount
        "abc ago",  # unrecognized suffix
        "5 ago",  # no unit at all
        " ago",  # empty amount — must not index off the end
        "M ago",
    ],
)
def test_parse_time_unrecognized_relative_falls_through_to_iso(expression, monkeypatch):
    """A "... ago" string the unit map cannot serve still reaches the ISO branch.

    None of these is ISO-8601, so the ``ValueError`` proves the fall-through
    happened and that it ends in a refusal rather than a guess.
    """
    from datetime import UTC

    from osprey.mcp_server.control_system.tools import archiver_read as mod

    monkeypatch.setattr(mod, "get_facility_timezone", lambda: UTC)

    with pytest.raises(ValueError):
        mod._parse_time(expression)


@pytest.mark.parametrize(
    "expression",
    [
        "03.04.2026",  # third of April, or fourth of March? Nobody can tell.
        "03/04/2026",
        "4 March 2026",
        "March 4, 2026",
        "next tuesday",
    ],
)
def test_parse_time_refuses_ambiguous_dates(expression, monkeypatch):
    """A dotted or slashed date has two readings a month apart; guessing is worse."""
    from datetime import UTC

    from osprey.mcp_server.control_system.tools import archiver_read as mod

    monkeypatch.setattr(mod, "get_facility_timezone", lambda: UTC)

    with pytest.raises(ValueError):
        mod._parse_time(expression)


@pytest.mark.parametrize(
    "expression",
    [
        "2026-04-03",
        "2026-04-03T14:00:00",
        "2026-04-03 14:00:00",  # the space form fromisoformat takes since 3.11
        "2026-04-03T14:00:00+02:00",
    ],
)
def test_parse_time_accepts_iso_spellings(expression, monkeypatch):
    """Everything the contract advertises still parses."""
    from datetime import UTC

    from osprey.mcp_server.control_system.tools import archiver_read as mod

    monkeypatch.setattr(mod, "get_facility_timezone", lambda: UTC)

    parsed = mod._parse_time(expression)

    assert parsed.tzinfo is not None
    assert parsed.year == 2026
    assert (parsed.month, parsed.day) == (4, 3)


@pytest.mark.parametrize(
    ("field", "bad_value", "kwargs"),
    [
        ("start_time", "not-a-timestamp", {"start_time": "not-a-timestamp"}),
        # An ambiguous date is a validation error, not a month-first guess.
        ("start_time", "03.04.2026", {"start_time": "03.04.2026"}),
        # A bad end_time is caught after a good start_time.
        (
            "end_time",
            "not-a-timestamp",
            {"start_time": "2024-01-15T10:00:00", "end_time": "not-a-timestamp"},
        ),
    ],
)
@pytest.mark.usefixtures("archiver_project")
async def test_archiver_read_unparseable_time(field, bad_value, kwargs):
    """A time outside the accepted spellings errors cleanly, naming the failing field."""
    fn = _get_archiver_read()
    with assert_raises_error(error_type="validation_error") as ctx:
        await fn(channels=["SR:CURRENT:RB"], **kwargs)

    assert field in ctx["envelope"]["error_message"]
    assert bad_value in ctx["envelope"]["error_message"]


async def test_archiver_read_file_persistence(tmp_path, archiver_read_tool):
    """Archiver read saves data to the agent-data artifacts dir via ArtifactStore."""
    fn, connector = archiver_read_tool
    connector.get_data.return_value = _make_archiver_df({"SR:CURRENT:RB": [500.0, 500.1]})

    result = await fn(
        channels=["SR:CURRENT:RB"],
        start_time="2024-01-15T10:00:00",
    )

    data = extract_response_dict(result)
    assert "data_file" in data

    # data_file is a repo-root-relative path (e.g.
    # ``var/agent_data/artifacts/{id}_archiver_read.json``) so the agent can
    # pass it directly to open(). Test resolves it from the repo root.
    assert data["data_file"].startswith(f"{DEFAULT_AGENT_DATA_BASE_DIR}/artifacts/")
    data_file = tmp_path / data["data_file"]
    assert data_file.exists()

    # Verify the data file is raw JSON (no _osprey_metadata envelope)
    file_content = json.loads(data_file.read_text())
    assert "query" in file_content
    assert "series" in file_content
    assert "SR:CURRENT:RB" in file_content["series"]
    assert "timestamps" in file_content["series"]["SR:CURRENT:RB"]
    assert "values" in file_content["series"]["SR:CURRENT:RB"]
    assert "_osprey_metadata" not in file_content

    # Verify the index file was created (inside the artifacts subdir)
    artifacts_dir = tmp_path / DEFAULT_AGENT_DATA_BASE_DIR / "artifacts"
    index_file = artifacts_dir / "artifacts.json"
    assert index_file.exists()


async def test_archiver_read_multiple_channels(archiver_read_tool):
    """Multi-channel archiver read returns summary for all channels."""
    fn, connector = archiver_read_tool
    connector.get_data.return_value = _make_archiver_df(
        {
            "SR:CURRENT:RB": [500.0, 500.1],
            "SR:ENERGY:RB": [1.9, 1.9],
        }
    )

    result = await fn(
        channels=["SR:CURRENT:RB", "SR:ENERGY:RB"],
        start_time="2024-01-15T10:00:00",
    )

    data = extract_response_dict(result)
    assert data["status"] == "success"
    assert data["summary"]["channels_queried"] == 2
    assert "SR:CURRENT:RB" in data["summary"]["per_channel"]
    assert "SR:ENERGY:RB" in data["summary"]["per_channel"]


async def test_archiver_read_follows_requested_channel_order(tmp_path, archiver_read_tool):
    """Every per-channel structure follows the caller's order, not the frame's.

    The long frame is sorted by channel name, so a caller who asks for Z
    before A must still get Z before A back.
    """
    requested = ["SR:ZED:RB", "SR:VOID:RB", "SR:ALPHA:RB", "SR:MID:RB"]
    # Frame order is alphabetical (long_frame sorts) and omits SR:VOID:RB.
    fn, connector = archiver_read_tool
    connector.get_data.return_value = _make_archiver_df(
        {
            "SR:ALPHA:RB": [1.0],
            "SR:MID:RB": [2.0, 2.1, 2.2],
            "SR:ZED:RB": [3.0, 3.1],
        }
    )

    result = await fn(channels=requested, start_time="2024-01-15T10:00:00")

    data = extract_response_dict(result)
    assert list(data["summary"]["per_channel"]) == requested

    file_content = json.loads((tmp_path / data["data_file"]).read_text())
    assert file_content["query"]["channels"] == requested
    assert list(file_content["series"]) == requested

    assert file_content["series"]["SR:ZED:RB"]["values"] == [3.0, 3.1]
    assert file_content["series"]["SR:VOID:RB"]["values"] == []
    assert file_content["series"]["SR:ALPHA:RB"]["values"] == [1.0]
    assert file_content["series"]["SR:MID:RB"]["values"] == [2.0, 2.1, 2.2]


async def test_archiver_read_timeout(archiver_read_tool):
    """Archiver read timeout returns error."""
    fn, connector = archiver_read_tool
    connector.get_data.side_effect = TimeoutError("archiver query timed out")

    with assert_raises_error(error_type="timeout_error") as _exc_ctx:
        await fn(
            channels=["SR:CURRENT:RB"],
            start_time="2020-01-01",
            end_time="2024-01-01",
        )

    data = _exc_ctx["envelope"]
    assert "error_message" in data
    assert "suggestions" in data


async def test_archiver_read_connection_error(archiver_read_tool):
    """Archiver connection error returns standard error format."""
    fn, connector = archiver_read_tool
    connector.get_data.side_effect = ConnectionError("archiver unreachable")

    with assert_raises_error(error_type="connection_error") as _exc_ctx:
        await fn(
            channels=["SR:CURRENT:RB"],
            start_time="2024-01-15T10:00:00",
        )

    data = _exc_ctx["envelope"]
    assert "error_message" in data
    assert "suggestions" in data


async def test_archiver_read_nan_channel_data(archiver_read_tool):
    """A numeric channel whose samples are all NaN reports no numeric stats.

    ``points`` is the real sample count for the channel (the archiver still
    returned two rows — it just recorded NaN in each), not zero.
    """
    fn, connector = archiver_read_tool
    connector.get_data.return_value = _make_archiver_df(
        {
            "SR:CURRENT:RB": [500.0, 500.1],
            "SR:MISSING:RB": [float("nan"), float("nan")],
        }
    )

    result = await fn(
        channels=["SR:CURRENT:RB", "SR:MISSING:RB"],
        start_time="2024-01-15T10:00:00",
    )

    data = extract_response_dict(result)
    assert data["status"] == "success"

    # The good channel should have real stats
    good = data["summary"]["per_channel"]["SR:CURRENT:RB"]
    assert good["points"] == 2
    assert good["min"] == 500.0
    assert good["max"] == 500.1
    assert good["mean"] is not None

    # The all-NaN channel omits numeric stats entirely (not NaN, which breaks JSON)
    bad = data["summary"]["per_channel"]["SR:MISSING:RB"]
    assert bad["points"] == 2
    assert "min" not in bad
    assert "max" not in bad
    assert "mean" not in bad

    # The result must be fully JSON-serializable without allow_nan
    json.dumps(data, allow_nan=False)  # Would raise if NaN slipped through


async def test_archiver_read_enum_channel_omits_numeric_stats(tmp_path, archiver_read_tool):
    """An enum/status channel (string values) reports point count, no stats.

    ``pd.to_numeric(..., errors="coerce")`` turns every string into NaN, so the
    channel takes the same "no numeric samples" path as an all-NaN channel.
    """
    fn, connector = archiver_read_tool
    connector.get_data.return_value = _make_archiver_df(
        {
            "SR:CURRENT:RB": [500.0, 500.1],
            "MACHINE:MODE": ["Standby", "Injecting"],
        }
    )

    result = await fn(
        channels=["SR:CURRENT:RB", "MACHINE:MODE"],
        start_time="2024-01-15T10:00:00",
    )

    data = extract_response_dict(result)
    assert data["status"] == "success"

    enum_summary = data["summary"]["per_channel"]["MACHINE:MODE"]
    assert enum_summary["points"] == 2
    assert "min" not in enum_summary
    assert "max" not in enum_summary
    assert "mean" not in enum_summary

    # The enum values themselves round-trip untouched in the data file.
    data_file = tmp_path / data["data_file"]
    file_content = json.loads(data_file.read_text())
    assert file_content["series"]["MACHINE:MODE"]["values"] == ["Standby", "Injecting"]

    json.dumps(data, allow_nan=False)


async def test_archiver_read_null_samples_become_json_null(tmp_path, archiver_read_tool):
    """A null sample is written as JSON ``null`` — never NaN, never dropped.

    Dropping the sample would misreport the channel's real cadence.
    """
    fn, connector = archiver_read_tool
    connector.get_data.return_value = _make_archiver_df(
        {
            "SR:GAPPY:RB": [500.0, float("nan"), 500.2],
            "SR:MISSING:RB": [float("nan"), float("nan")],
        }
    )

    result = await fn(
        channels=["SR:GAPPY:RB", "SR:MISSING:RB"],
        start_time="2024-01-15T10:00:00",
    )

    data = extract_response_dict(result)
    file_content = json.loads((tmp_path / data["data_file"]).read_text())
    series = file_content["series"]

    assert series["SR:GAPPY:RB"]["values"] == [500.0, None, 500.2]
    assert series["SR:MISSING:RB"]["values"] == [None, None]
    # The null keeps its slot: a null sample is still a real sample.
    assert len(series["SR:GAPPY:RB"]["timestamps"]) == 3
    # And the file is valid JSON with no NaN literal in it.
    json.dumps(file_content, allow_nan=False)


async def test_archiver_read_integer_channel_keeps_integer_values(tmp_path, archiver_read_tool):
    """An integer-valued channel (bucket count, status code) stays integral,
    never rewritten as ``3.0`` through a float representation.
    """
    fn, connector = archiver_read_tool
    connector.get_data.return_value = _make_archiver_df({"SR:BUCKET:COUNT": [3, 4, 5]})

    result = await fn(
        channels=["SR:BUCKET:COUNT"],
        start_time="2024-01-15T10:00:00",
    )

    data = extract_response_dict(result)
    file_content = json.loads((tmp_path / data["data_file"]).read_text())
    values = file_content["series"]["SR:BUCKET:COUNT"]["values"]

    assert values == [3, 4, 5]
    assert [type(v) for v in values] == [int, int, int]


async def test_archiver_read_enum_channel_keeps_null_gaps_between_strings(
    tmp_path, archiver_read_tool
):
    """A null inside a string-valued channel stays null — it never becomes a state.

    Rendering the gap as ``"nan"``/``"None"`` would report the machine in a
    mode it was never in.
    """
    fn, connector = archiver_read_tool
    connector.get_data.return_value = _make_archiver_df(
        {"MACHINE:MODE": ["Standby", None, "Injecting"]}
    )

    result = await fn(
        channels=["MACHINE:MODE"],
        start_time="2024-01-15T10:00:00",
    )

    data = extract_response_dict(result)
    file_content = json.loads((tmp_path / data["data_file"]).read_text())

    assert file_content["series"]["MACHINE:MODE"]["values"] == ["Standby", None, "Injecting"]


@pytest.mark.usefixtures("archiver_project")
async def test_archiver_read_empty_channels():
    """Empty channel list returns validation error."""
    fn = _get_archiver_read()
    with assert_raises_error(error_type="validation_error") as _exc_ctx:
        await fn(channels=[], start_time="2024-01-15T10:00:00")

    assert "No channels provided" in _exc_ctx["envelope"]["error_message"]


async def test_archiver_read_passes_processing_to_connector(archiver_read_tool):
    """The advertised processing mode must reach the connector, not just the echo."""
    fn, connector = archiver_read_tool
    connector.get_data.return_value = _make_archiver_df({"SR:CURRENT:RB": [500.1, 500.3]})

    await fn(
        channels=["SR:CURRENT:RB"],
        start_time="2024-01-15T10:00:00",
        end_time="2024-01-15T11:00:00",
        processing="mean",
        bin_size=60,
    )

    kwargs = connector.get_data.call_args.kwargs
    assert kwargs["processing"] == "mean"
    assert kwargs["precision_ms"] == 60_000


# ---------------------------------------------------------------------------
# Default bin: chosen from the span, never a fixed second (issue #117)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("span", "expected_seconds"),
    [
        (timedelta(hours=1), 1),  # anything up to the budget stays at 1 s
        (timedelta(seconds=10_000), 1),  # exactly the budget: still 1 s
        (timedelta(seconds=10_001), 2),  # one over: rounds UP, never under
        (timedelta(days=1), 9),
        (timedelta(days=7), 61),
        (timedelta(days=365), 3154),  # ~53 min
        (timedelta(0), 1),  # degenerate window: the smallest legal bin
        (timedelta(hours=-1), 1),  # end before start: same, not an exception
    ],
)
def test_auto_bin_seconds_scales_with_span(span, expected_seconds):
    from osprey.mcp_server.control_system.tools.archiver_read import auto_bin_seconds

    assert auto_bin_seconds(span, 10_000) == expected_seconds


async def test_default_bin_widens_for_a_long_span(archiver_read_tool):
    """A one-year read with no bin_size asks for ~53-minute bins, and says so."""
    fn, connector = archiver_read_tool
    connector.get_data.return_value = _make_archiver_df({"SR:CURRENT:RB": [500.1]})

    # 2023 is not a leap year: 365 days -> ceil(31_536_000 / 10_000) = 3154 s.
    result = await fn(
        channels=["SR:CURRENT:RB"],
        start_time="2023-01-01T00:00:00",
        end_time="2024-01-01T00:00:00",
    )

    assert connector.get_data.call_args.kwargs["precision_ms"] == 3154 * 1000
    summary = extract_response_dict(result)["summary"]
    assert summary["bin_size"] == 3154
    assert summary["bin_size_source"] == "auto"


async def test_default_bin_stays_one_second_for_a_short_span(archiver_read_tool):
    """Short reads keep the 1-second default they always had."""
    fn, connector = archiver_read_tool
    connector.get_data.return_value = _make_archiver_df({"SR:CURRENT:RB": [500.1]})

    result = await fn(
        channels=["SR:CURRENT:RB"],
        start_time="2024-01-15T10:00:00",
        end_time="2024-01-15T11:00:00",
    )

    assert connector.get_data.call_args.kwargs["precision_ms"] == 1000
    summary = extract_response_dict(result)["summary"]
    assert summary["bin_size"] == 1
    assert summary["bin_size_source"] == "auto"


async def test_explicit_bin_size_is_reported_as_requested(tmp_path, archiver_read_tool):
    """An explicit bin_size is used verbatim, and the echo says it was the caller's."""
    fn, connector = archiver_read_tool
    connector.get_data.return_value = _make_archiver_df({"SR:CURRENT:RB": [500.1]})

    result = await fn(
        channels=["SR:CURRENT:RB"],
        start_time="2024-01-01T00:00:00",
        end_time="2025-01-01T00:00:00",
        bin_size=60,
    )

    data = extract_response_dict(result)
    assert connector.get_data.call_args.kwargs["precision_ms"] == 60_000
    assert data["summary"]["bin_size"] == 60
    assert data["summary"]["bin_size_source"] == "requested"
    # The artifact's query block records the bin that was USED, not the
    # ``None`` the agent may have passed.
    query = json.loads((tmp_path / data["data_file"]).read_text())["query"]
    assert query["bin_size"] == 60
    assert query["bin_size_source"] == "requested"


async def test_full_resolution_is_reported_as_requested_zero(archiver_read_tool):
    fn, connector = archiver_read_tool
    connector.get_data.return_value = _make_archiver_df({"SR:CURRENT:RB": [500.1]})

    result = await fn(
        channels=["SR:CURRENT:RB"],
        start_time="2024-01-15T10:00:00",
        end_time="2024-01-15T11:00:00",
        bin_size=0,
    )

    summary = extract_response_dict(result)["summary"]
    assert summary["bin_size"] == 0
    assert summary["bin_size_source"] == "requested"


async def test_auto_bin_budget_comes_from_config(tmp_path, monkeypatch):
    """``archiver.auto_bin_points`` sets how many points the default bin aims for."""
    from osprey_connectors.archiver._base import ArchiverMetadata

    monkeypatch.chdir(tmp_path)
    (tmp_path / "config.yml").write_text(
        "archiver:\n  type: mock_archiver\n  auto_bin_points: 100\n"
    )
    initialize_server_context()

    connector = AsyncMock()
    connector.check_availability.side_effect = lambda chans: dict.fromkeys(chans, True)
    connector.get_metadata.side_effect = lambda ch: ArchiverMetadata(channel=ch, is_archived=True)
    connector.get_data.return_value = _make_archiver_df({"SR:CURRENT:RB": [500.1]})
    with patch(
        "osprey_connectors.factory.ConnectorFactory.create_archiver_connector",
        new_callable=AsyncMock,
        return_value=connector,
    ):
        result = await _get_archiver_read()(
            channels=["SR:CURRENT:RB"],
            start_time="2024-01-15T10:00:00",
            end_time="2024-01-15T11:00:00",
        )

    # 3600 s / 100 points -> 36 s bins
    assert connector.get_data.call_args.kwargs["precision_ms"] == 36_000
    assert extract_response_dict(result)["summary"]["bin_size"] == 36


async def test_invalid_auto_bin_budget_is_refused_not_guessed(tmp_path, monkeypatch):
    """A budget that is not a positive integer is a config error, not a silent default."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / "config.yml").write_text("archiver:\n  type: mock_archiver\n  auto_bin_points: 0\n")
    initialize_server_context()

    with assert_raises_error(error_type="configuration_error") as ctx:
        await _get_archiver_read()(
            channels=["SR:CURRENT:RB"],
            start_time="2024-01-15T10:00:00",
            end_time="2024-01-15T11:00:00",
        )
    assert "auto_bin_points" in ctx["envelope"]["error_message"]


@pytest.mark.usefixtures("archiver_project")
async def test_archiver_read_rejects_unknown_processing():
    """An unsupported mode errors with the valid set, rather than silently downgrading."""
    fn = _get_archiver_read()
    with assert_raises_error(error_type="validation_error") as ctx:
        await fn(
            channels=["SR:CURRENT:RB"],
            start_time="2024-01-15T10:00:00",
            processing="p99",
        )

    # The message names the bad mode; the suggestions carry the valid set.
    envelope = ctx["envelope"]
    assert "p99" in envelope["error_message"]
    suggestions = " ".join(envelope["suggestions"])
    for mode in ("raw", "mean", "min", "max", "median", "std", "count"):
        assert mode in suggestions


async def test_archiver_read_echoes_facility_local_time_range(archiver_read_tool, monkeypatch):
    """The tool keeps speaking facility-local; only the connector converts to UTC."""
    from zoneinfo import ZoneInfo

    monkeypatch.setattr(
        "osprey.mcp_server.control_system.tools.archiver_read.get_facility_timezone",
        lambda: ZoneInfo("America/Los_Angeles"),
    )

    fn, connector = archiver_read_tool
    # January in Los Angeles is PST (-08:00): 10:00 there is 18:00 UTC.
    connector.get_data.return_value = _make_archiver_df(
        {"SR:CURRENT:RB": [500.1, 500.3]}, first="2024-01-15T18:00:00Z"
    )

    result = await fn(
        channels=["SR:CURRENT:RB"],
        start_time="2024-01-15T10:00:00",
        end_time="2024-01-15T11:00:00",
    )

    data = extract_response_dict(result)
    assert "-08:00" in data["summary"]["time_range"]["start"]
    assert data["summary"]["per_channel"]["SR:CURRENT:RB"]["points"] == 2

    # The connector receives the facility-local instant; converting is its job.
    start_arg = connector.get_data.call_args.args[1]
    assert start_arg.utcoffset().total_seconds() == -8 * 3600


async def test_archiver_read_bin_size_zero_is_full_resolution(archiver_read_tool):
    """bin_size=0 requests full-resolution data: precision_ms=0 reaches the connector."""
    fn, connector = archiver_read_tool
    connector.get_data.return_value = _make_archiver_df({"SR:CURRENT:RB": [500.1, 500.3]})

    result = await fn(
        channels=["SR:CURRENT:RB"],
        start_time="2024-01-15T10:00:00",
        processing="raw",
        bin_size=0,
    )

    data = extract_response_dict(result)
    assert data["status"] == "success"

    kwargs = connector.get_data.call_args.kwargs
    assert kwargs["precision_ms"] == 0
    assert kwargs["processing"] == "raw"


@pytest.mark.usefixtures("archiver_project")
async def test_archiver_read_bin_size_zero_rejects_non_raw_processing():
    """bin_size=0 (full resolution) has no bin — only valid with processing='raw'."""
    fn = _get_archiver_read()
    with assert_raises_error(error_type="validation_error") as ctx:
        await fn(
            channels=["SR:CURRENT:RB"],
            start_time="2024-01-15T10:00:00",
            processing="mean",
            bin_size=0,
        )

    assert "bin_size" in ctx["envelope"]["error_message"]


@pytest.mark.usefixtures("archiver_project")
async def test_archiver_read_rejects_negative_bin_size():
    """A negative bin_size is nonsensical and must error, not silently misbehave."""
    fn = _get_archiver_read()
    with assert_raises_error(error_type="validation_error") as ctx:
        await fn(
            channels=["SR:CURRENT:RB"],
            start_time="2024-01-15T10:00:00",
            bin_size=-5,
        )

    assert "bin_size" in ctx["envelope"]["error_message"]


async def test_archiver_read_handles_ragged_channels(tmp_path, archiver_read_tool):
    """Channels with different sample counts are never forced onto a shared axis:
    one channel with 3 samples, another with 1, neither padded nor truncated.
    """
    fn, connector = archiver_read_tool
    connector.get_data.return_value = _make_archiver_df(
        {
            "SR:CURRENT:RB": [500.0, 500.1, 500.2],
            "SR:ENERGY:RB": [1.9],
        }
    )

    result = await fn(
        channels=["SR:CURRENT:RB", "SR:ENERGY:RB"],
        start_time="2024-01-15T10:00:00",
    )

    data = extract_response_dict(result)
    assert data["summary"]["per_channel"]["SR:CURRENT:RB"]["points"] == 3
    assert data["summary"]["per_channel"]["SR:ENERGY:RB"]["points"] == 1
    assert data["summary"]["total_points"] == 4

    data_file = tmp_path / data["data_file"]
    file_content = json.loads(data_file.read_text())
    assert len(file_content["series"]["SR:CURRENT:RB"]["timestamps"]) == 3
    assert len(file_content["series"]["SR:ENERGY:RB"]["timestamps"]) == 1


async def test_archiver_read_channel_absent_from_result_reports_zero_points(archiver_read_tool):
    """A requested channel with zero rows appears with points=0 and no numeric stats."""
    # Only SR:CURRENT:RB has any rows; SR:VOID:RB is requested but the
    # archiver returned nothing for it (e.g. out of archival range).
    fn, connector = archiver_read_tool
    connector.get_data.return_value = _make_archiver_df({"SR:CURRENT:RB": [500.0, 500.1]})

    result = await fn(
        channels=["SR:CURRENT:RB", "SR:VOID:RB"],
        start_time="2024-01-15T10:00:00",
    )

    data = extract_response_dict(result)
    assert data["status"] == "success"

    void = data["summary"]["per_channel"]["SR:VOID:RB"]
    assert void["points"] == 0
    assert "min" not in void
    assert "max" not in void
    assert "mean" not in void
    assert data["summary"]["total_points"] == 2  # only the real channel's points


async def test_archiver_read_emits_empty_series_entry_for_absent_channel(
    tmp_path, archiver_read_tool
):
    """The data file's series entry for a zero-row channel is exactly {timestamps: [], values: []}.

    Consumers like ``DATA_READER_SOURCE`` rely on every *requested* channel
    getting an entry in ``series``, even one with no data in range.
    """
    fn, connector = archiver_read_tool
    connector.get_data.return_value = _make_archiver_df({"SR:CURRENT:RB": [500.0, 500.1]})

    result = await fn(
        channels=["SR:CURRENT:RB", "SR:VOID:RB"],
        start_time="2024-01-15T10:00:00",
    )

    data = extract_response_dict(result)
    data_file = tmp_path / data["data_file"]
    file_content = json.loads(data_file.read_text())

    assert file_content["series"]["SR:VOID:RB"] == {"timestamps": [], "values": []}


async def test_archiver_read_dedupes_repeated_channel_name(archiver_read_tool):
    """A caller-repeated channel name is queried and summarized once, not double-counted."""
    fn, connector = archiver_read_tool
    connector.get_data.return_value = _make_archiver_df({"SR:CURRENT:RB": [500.0, 500.1]})

    result = await fn(
        channels=["SR:CURRENT:RB", "SR:CURRENT:RB"],
        start_time="2024-01-15T10:00:00",
    )

    data = extract_response_dict(result)
    assert data["summary"]["channels_queried"] == 1
    assert data["summary"]["total_points"] == 2  # not doubled
    assert list(data["summary"]["per_channel"].keys()) == ["SR:CURRENT:RB"]

    # The dedup happens before the connector call too.
    queried_channels = connector.get_data.call_args.args[0]
    assert queried_channels == ["SR:CURRENT:RB"]


class TestArchiverReadRealInProcessConnector:
    """End-to-end coverage through the real ``MockArchiverConnector``.

    Every test above patches the connector factory, so only these exercise a
    real connector's ``get_data`` — including its handling of ``precision_ms``.
    """

    @pytest.fixture
    def archiver_project(self, tmp_path, monkeypatch):
        """A rendered project wired to the mock archiver, serving the channel read here.

        The project is the render of a built tree holding ``SR:DCCT``, so the
        archiver finds the simulator view at ``data/simulator`` beside its
        config, where a rendered deployment keeps it. Its seed declares noise,
        so the samples of one bin differ.
        """
        project = served_tree(
            tmp_path,
            readings=["SR:DCCT"],
            channels={"SR:DCCT": {"simulation": {"start": 500.0, "noise": {"absolute": 1.0}}}},
        ).parent.parent
        return _wire_archiver_project(project, monkeypatch)

    @pytest.mark.usefixtures("archiver_project")
    @pytest.mark.parametrize(
        ("end_time", "bin_size", "points"),
        [
            # bin_size=0 (precision_ms=0) must not raise ZeroDivisionError on the
            # real connector. Full resolution at the mock's 1 Hz over 300 s is
            # exactly 300 samples; `> 0` would still pass a degraded ten-point floor.
            pytest.param("2024-01-15T10:05:00", 0, 300, id="bin-size-zero-full-resolution"),
            # An ordinary positive bin_size runs the real connector's binning path.
            # One sample per 60-second bin across a one-hour window.
            pytest.param("2024-01-15T11:00:00", 60, 60, id="normal-bin-size"),
        ],
    )
    async def test_bin_size_succeeds_with_the_expected_points(self, end_time, bin_size, points):
        fn = _get_archiver_read()
        result = await fn(
            channels=["SR:DCCT"],
            start_time="2024-01-15T10:00:00",
            end_time=end_time,
            processing="raw",
            bin_size=bin_size,
        )

        data = extract_response_dict(result)
        assert data["status"] == "success"
        assert data["summary"]["per_channel"]["SR:DCCT"]["points"] == points

    @pytest.mark.usefixtures("archiver_project")
    async def test_bin_size_zero_returns_more_points_than_binned(self):
        """Full resolution must strictly out-resolve a binned query on the same window.

        The hour-long window puts the binned count (60) above the old
        ten-point floor, so a regression pinning full resolution at 10 points
        fails this comparison too.
        """
        fn = _get_archiver_read()
        window = {
            "channels": ["SR:DCCT"],
            "start_time": "2024-01-15T10:00:00",
            "end_time": "2024-01-15T11:00:00",
            "processing": "raw",
        }
        full = extract_response_dict(await fn(**window, bin_size=0))
        binned = extract_response_dict(await fn(**window, bin_size=60))

        full_points = full["summary"]["per_channel"]["SR:DCCT"]["points"]
        binned_points = binned["summary"]["per_channel"]["SR:DCCT"]["points"]
        assert binned_points > 0
        assert full_points > binned_points

    @pytest.mark.usefixtures("archiver_project")
    async def test_processing_mode_succeeds(self, tmp_path):
        """A non-raw mode really aggregates: one derived value per bin, not raw in disguise.

        A five-minute window at a 60 s bin puts two real samples in each of
        the first four bins, so ``mean`` is a genuine reduction — and ``raw``
        returns the same six rows for this window, so a row count alone
        cannot tell the two apart.
        """
        fn = _get_archiver_read()
        window = {
            "channels": ["SR:DCCT"],
            "start_time": "2024-01-15T10:00:00",
            "end_time": "2024-01-15T10:05:00",
            "bin_size": 60,
        }

        async def channel_series(mode):
            data = extract_response_dict(await fn(**window, processing=mode))
            assert data["status"] == "success"
            file_content = json.loads((tmp_path / data["data_file"]).read_text())
            return file_content["series"]["SR:DCCT"]

        raw = await channel_series("raw")
        mean = await channel_series("mean")
        counts = await channel_series("count")
        lows = await channel_series("min")
        highs = await channel_series("max")

        # `count` proves the bins really hold several real samples.
        assert counts["values"] == [2, 2, 2, 2, 1, 1]

        assert len(mean["values"]) == len(raw["values"]) == 6
        # With two samples in a bin, their mean is exactly (min + max) / 2.
        assert mean["values"] != raw["values"]
        assert mean["values"] == pytest.approx(
            [(low + high) / 2 for low, high in zip(lows["values"], highs["values"], strict=True)]
        )

        # An aggregate is labelled at its bin; a raw sample keeps its own
        # recorded timestamp, which here falls inside the bin, not on its edge.
        assert mean["timestamps"] == [f"2024-01-15T10:0{minute}:00+00:00" for minute in range(6)]
        assert raw["timestamps"] != mean["timestamps"]


# ---------------------------------------------------------------------------
# Coverage verdicts (pure composer)
# ---------------------------------------------------------------------------


def _probe(available=True, start=None, end=None, is_archived=True, note=None):
    """A _CoverageProbe with an ArchiverMetadata built from bare bounds."""
    from osprey.mcp_server.control_system.tools.archiver_read import _CoverageProbe
    from osprey_connectors.archiver._base import ArchiverMetadata

    md = ArchiverMetadata(
        channel="X", is_archived=is_archived, archival_start=start, archival_end=end
    )
    return _CoverageProbe(available=available, metadata=md, note=note)


_WIN_START = datetime(2026, 7, 5, tzinfo=UTC)
_WIN_END = datetime(2026, 7, 6, tzinfo=UTC)
_ARC_START = datetime(2026, 7, 12, 9, 0, tzinfo=UTC)
_ARC_END = datetime(2026, 8, 11, 10, 40, tzinfo=UTC)


class TestComposeCoverage:
    """The pure composer: verdicts, bounds, degradation — no I/O anywhere."""

    def _compose(self, probes, start=_WIN_START, end=_WIN_END):
        from osprey.mcp_server.control_system.tools.archiver_read import _compose_coverage

        return _compose_coverage(start, end, probes)

    def test_no_empty_channels_composes_nothing(self):
        assert self._compose({}) is None

    def test_window_before_the_oldest_sample_precedes_the_archive(self):
        block = self._compose({"CH": _probe(start=_ARC_START, end=_ARC_END)})
        assert block["verdict"] == "window_precedes_archive"
        entry = block["channels"]["CH"]
        assert entry["verdict"] == "window_precedes_archive"
        assert entry["archive_start"] == _ARC_START.isoformat()
        assert entry["archive_end"] == _ARC_END.isoformat()
        # The message states the real bound and rules out synthesis.
        assert _ARC_START.isoformat() in block["message"]
        assert "extrapolat" in block["message"]

    def test_window_after_the_newest_sample_follows_the_archive(self):
        block = self._compose(
            {"CH": _probe(start=_ARC_START, end=_ARC_END)},
            start=_ARC_END + timedelta(days=1),
            end=_ARC_END + timedelta(days=2),
        )
        assert block["verdict"] == "window_follows_archive"
        assert _ARC_END.isoformat() in block["message"]

    def test_window_overlapping_coverage_is_an_honest_gap(self):
        block = self._compose(
            {"CH": _probe(start=_ARC_START, end=_ARC_END)},
            start=_ARC_START + timedelta(days=1),
            end=_ARC_START + timedelta(days=2),
        )
        assert block["verdict"] == "gap_within_coverage"
        assert "recorded" in block["message"]
        # The archiver observed an empty window; it did not observe *why*.
        # Whether silence means a dead channel or an on-change archiver that
        # simply had nothing to record is the deployment's fact, not ours.
        assert "not answering" not in block["message"]
        # The anti-hallucination clause is the point of the message and stays.
        assert "not data awaiting synthesis" in block["message"]

    def test_window_touching_the_archive_start_counts_as_overlap(self):
        # end == archival_start is NOT "precedes": the boundary sample's
        # instant is inside coverage, so an empty result there is a gap.
        block = self._compose(
            {"CH": _probe(start=_ARC_START, end=_ARC_END)},
            start=_ARC_START - timedelta(days=1),
            end=_ARC_START,
        )
        assert block["verdict"] == "gap_within_coverage"

    def test_unavailable_channel_was_never_recorded(self):
        block = self._compose({"CH": _probe(available=False, start=_ARC_START, end=_ARC_END)})
        assert block["verdict"] == "never_recorded"
        # No bounds on a channel that has none.
        assert "archive_start" not in block["channels"]["CH"]

    def test_metadata_saying_not_archived_means_never_recorded(self):
        block = self._compose({"CH": _probe(is_archived=False)})
        assert block["verdict"] == "never_recorded"

    def test_an_archiver_that_cannot_say_is_unknown_not_never_recorded(self):
        # The EPICS Archiver Appliance connector answers None for both probes.
        block = self._compose({"CH": _probe(available=None, is_archived=None)})
        assert block["verdict"] == "coverage_unknown"

    def test_boundless_metadata_is_unknown_not_guessed(self):
        block = self._compose({"CH": _probe(start=None, end=None)})
        assert block["verdict"] == "coverage_unknown"
        assert "archive_start" not in block["channels"]["CH"]

    def test_probe_failure_note_is_carried_not_raised(self):
        from osprey.mcp_server.control_system.tools.archiver_read import _CoverageProbe

        probe = _CoverageProbe(available=None, metadata=None, note="metadata probe failed: boom")
        block = self._compose({"CH": probe})
        assert block["verdict"] == "coverage_unknown"
        assert block["channels"]["CH"]["note"] == "metadata probe failed: boom"

    def test_naive_metadata_bounds_are_pinned_utc(self):
        # pymongo hands back naive datetimes read as UTC; comparison must not
        # depend on which layer attached the zone.
        block = self._compose(
            {"CH": _probe(start=_ARC_START.replace(tzinfo=None), end=_ARC_END.replace(tzinfo=None))}
        )
        assert block["verdict"] == "window_precedes_archive"
        assert block["channels"]["CH"]["archive_start"] == _ARC_START.isoformat()

    def test_differing_verdicts_report_mixed_with_per_channel_detail(self):
        block = self._compose(
            {
                "OLD": _probe(start=_ARC_START, end=_ARC_END),
                "GONE": _probe(available=False),
            }
        )
        assert block["verdict"] == "mixed"
        assert block["channels"]["OLD"]["verdict"] == "window_precedes_archive"
        assert block["channels"]["GONE"]["verdict"] == "never_recorded"
        assert "coverage.channels" in block["message"]


class TestCoverageInToolResponse:
    """The block reaches the agent — and costs nothing when nothing is empty."""

    async def test_empty_channel_gets_a_coverage_block(self, archiver_read_tool):
        from osprey_connectors.archiver._base import ArchiverMetadata

        fn, connector = archiver_read_tool
        connector.get_data.return_value = _make_archiver_df({})  # nothing at all
        # The fixture's benign probe defaults are side_effects; clear them or
        # these return_values are silently ignored (side_effect wins in Mock).
        connector.check_availability.side_effect = None
        connector.check_availability.return_value = {"SR:OLD:RB": True}
        connector.get_metadata.side_effect = None
        connector.get_metadata.return_value = ArchiverMetadata(
            channel="SR:OLD:RB",
            is_archived=True,
            archival_start=_ARC_START,
            archival_end=_ARC_END,
        )

        result = await fn(
            channels=["SR:OLD:RB"],
            start_time="2026-07-05T00:00:00+00:00",
            end_time="2026-07-06T00:00:00+00:00",
        )

        data = extract_response_dict(result)
        assert data["status"] == "success"
        cov = data["summary"]["coverage"]
        assert cov["verdict"] == "window_precedes_archive"
        assert cov["channels"]["SR:OLD:RB"]["archive_start"] == _ARC_START.isoformat()

    async def test_fully_answered_query_has_no_block_and_no_probe(self, archiver_read_tool):
        fn, connector = archiver_read_tool
        connector.get_data.return_value = _make_archiver_df({"SR:CURRENT:RB": [500.0]})

        result = await fn(channels=["SR:CURRENT:RB"], start_time="2024-01-15T10:00:00")

        data = extract_response_dict(result)
        assert "coverage" not in data["summary"]
        # The probes are the empty path's cost, and only the empty path's.
        connector.get_metadata.assert_not_awaited()
        connector.check_availability.assert_not_awaited()

    async def test_partial_result_explains_only_the_empty_channel(self, archiver_read_tool):
        from osprey_connectors.archiver._base import ArchiverMetadata

        fn, connector = archiver_read_tool
        connector.get_data.return_value = _make_archiver_df({"SR:CURRENT:RB": [500.0, 500.1]})
        connector.check_availability.side_effect = None
        connector.check_availability.return_value = {"SR:VOID:RB": False}
        connector.get_metadata.side_effect = None
        connector.get_metadata.return_value = ArchiverMetadata(
            channel="SR:VOID:RB", is_archived=False
        )

        result = await fn(
            channels=["SR:CURRENT:RB", "SR:VOID:RB"], start_time="2024-01-15T10:00:00"
        )

        data = extract_response_dict(result)
        cov = data["summary"]["coverage"]
        assert cov["verdict"] == "never_recorded"
        assert list(cov["channels"]) == ["SR:VOID:RB"]
        # The answered channel's data is untouched.
        assert data["summary"]["per_channel"]["SR:CURRENT:RB"]["points"] == 2

    async def test_probe_failure_degrades_to_unknown_not_error(self, archiver_read_tool):
        fn, connector = archiver_read_tool
        connector.get_data.return_value = _make_archiver_df({})
        connector.check_availability.side_effect = RuntimeError("store went away")
        connector.get_metadata.side_effect = RuntimeError("store went away")

        result = await fn(channels=["SR:OLD:RB"], start_time="2024-01-15T10:00:00")

        data = extract_response_dict(result)
        assert data["status"] == "success"  # the read itself did not fail
        cov = data["summary"]["coverage"]
        assert cov["verdict"] == "coverage_unknown"
        assert cov["channels"]["SR:OLD:RB"]["note"] == "metadata probe failed: RuntimeError"

    async def test_an_archiver_not_connected_reports_unknown_with_the_reason(
        self, archiver_read_tool
    ):
        """A refused availability probe still says why the coverage is unknown."""
        from osprey_connectors.archiver._base import ArchiverMetadata

        fn, connector = archiver_read_tool
        connector.get_data.return_value = _make_archiver_df({})
        connector.check_availability.side_effect = RuntimeError("Archiver not connected")
        connector.get_metadata.side_effect = lambda ch: ArchiverMetadata(
            channel=ch, is_archived=None
        )

        result = await fn(channels=["SR:OLD:RB"], start_time="2024-01-15T10:00:00")

        data = extract_response_dict(result)
        assert data["status"] == "success"
        entry = data["summary"]["coverage"]["channels"]["SR:OLD:RB"]
        assert entry["verdict"] == "coverage_unknown"
        assert entry["note"] == "availability probe failed: RuntimeError"

    async def test_a_failed_metadata_probe_never_serves_the_exception_text(
        self, archiver_read_tool
    ):
        fn, connector = archiver_read_tool
        connector.get_data.return_value = _make_archiver_df({})
        connector.check_availability.return_value = {}
        connector.get_metadata.side_effect = RuntimeError(
            "cannot reach https://reader:secret@archiver.example/mgmt"
        )

        result = await fn(channels=["SR:OLD:RB"], start_time="2024-01-15T10:00:00")

        data = extract_response_dict(result)
        entry = data["summary"]["coverage"]["channels"]["SR:OLD:RB"]
        assert entry["note"] == "metadata probe failed: RuntimeError"
        served = json.dumps(data)
        assert "archiver.example" not in served and "secret" not in served

    async def test_a_failed_availability_probe_never_serves_the_exception_text(
        self, archiver_read_tool
    ):
        from osprey_connectors.archiver._base import ArchiverMetadata

        fn, connector = archiver_read_tool
        connector.get_data.return_value = _make_archiver_df({})
        connector.check_availability.side_effect = RuntimeError(
            "cannot reach https://reader:secret@archiver.example/mgmt"
        )
        connector.get_metadata.side_effect = lambda ch: ArchiverMetadata(
            channel=ch, is_archived=None
        )

        result = await fn(channels=["SR:OLD:RB"], start_time="2024-01-15T10:00:00")

        data = extract_response_dict(result)
        entry = data["summary"]["coverage"]["channels"]["SR:OLD:RB"]
        assert entry["note"] == "availability probe failed: RuntimeError"
        served = json.dumps(data)
        assert "archiver.example" not in served and "secret" not in served


# --- A sample from before the window -----------------------------------------


def _samples(channels):
    """A long frame of ``{channel: {stamp: value}}``, each sample at its own time."""
    return long_frame(
        {
            ch: pd.Series(list(samples.values()), index=pd.to_datetime(list(samples), utc=True))
            for ch, samples in channels.items()
        }
    )


class TestSampleFromBeforeTheWindow:
    """An archiver may send the newest sample from before the window first.

    It is the last recorded value, not a point of the window.
    """

    _WINDOW = {"start_time": "2024-01-15T10:00:00Z", "end_time": "2024-01-15T11:00:00Z"}
    _WEEKS_OLD = "2023-12-25T10:00:00+00:00"

    @pytest.mark.parametrize(
        ("processing", "samples", "entry", "values"),
        [
            pytest.param(
                "raw",
                {_WEEKS_OLD: 401.2},
                {
                    "points": 0,
                    "last_before": {
                        "timestamp": _WEEKS_OLD,
                        "value": 401.2,
                        "seconds_before_window": 21 * 86400,
                    },
                },
                [],
                id="nothing-recorded-in-the-window",
            ),
            pytest.param(
                "raw",
                {
                    "2024-01-15T09:00:00Z": 8,
                    "2024-01-15T09:59:00Z": 9,
                    "2024-01-15T10:20:00Z": 1,
                    "2024-01-15T10:40:00Z": 3,
                },
                {
                    "points": 2,
                    "min": 1.0,
                    "max": 3.0,
                    "mean": 2.0,
                    "last_before": {
                        "timestamp": "2024-01-15T09:59:00+00:00",
                        "value": 9,
                        "seconds_before_window": 60,
                    },
                },
                [1, 3],
                id="the-newest-earlier-sample-beside-the-points",
            ),
            pytest.param(
                "raw",
                {"2024-01-15T10:00:00Z": 5.0},
                {"points": 1, "min": 5.0, "max": 5.0, "mean": 5.0},
                [5.0],
                id="a-sample-at-the-window-start-is-a-point",
            ),
            pytest.param(
                "mean",
                # A bin may be stamped before the start with its samples inside.
                {"2024-01-15T09:50:00Z": 7.0, "2024-01-15T10:50:00Z": 9.0},
                {"points": 2, "min": 7.0, "max": 9.0, "mean": 8.0},
                [7.0, 9.0],
                id="every-bin-of-an-aggregate-is-a-point",
            ),
        ],
    )
    async def test_a_scalar_channel(
        self, tmp_path, archiver_read_tool, processing, samples, entry, values
    ):
        fn, connector = archiver_read_tool
        connector.get_data.return_value = _samples({"SR:DCCT": samples})

        data = extract_response_dict(
            await fn(channels=["SR:DCCT"], **self._WINDOW, processing=processing)
        )

        summary = data["summary"]
        assert summary["per_channel"]["SR:DCCT"] == entry
        assert summary["total_points"] == entry["points"]
        assert ("before_window" in summary) == ("last_before" in entry)
        assert ("coverage" in summary) == (entry["points"] == 0)
        saved = json.loads((tmp_path / data["data_file"]).read_text())["series"]["SR:DCCT"]
        assert saved["values"] == values
        assert len(saved["timestamps"]) == len(values)
        assert saved.get("last_before") == entry.get("last_before")

    async def test_only_the_empty_channel_is_explained(self, archiver_read_tool):
        fn, connector = archiver_read_tool
        connector.get_data.return_value = _samples(
            {
                "SR:LOST": {self._WEEKS_OLD: 401.2},
                "SR:DCCT": {"2024-01-15T09:59:00Z": 499.0, "2024-01-15T10:20:00Z": 500.0},
            }
        )

        summary = extract_response_dict(
            await fn(channels=["SR:LOST", "SR:NEVER", "SR:DCCT"], **self._WINDOW)
        )["summary"]

        coverage = summary["coverage"]
        assert list(coverage["channels"]) == ["SR:LOST", "SR:NEVER"]
        # The sentence on the earlier value names the empty channel that has one.
        assert "cannot tell" in coverage["message"]
        assert "SR:LOST" in coverage["message"]
        assert "SR:NEVER" not in coverage["message"]
        assert "SR:DCCT" not in coverage["message"]

    async def test_a_row_of_a_channel_nobody_asked_for_is_ignored(self, archiver_read_tool):
        fn, connector = archiver_read_tool
        connector.get_data.return_value = _samples(
            {"SR:DCCT": {"2024-01-15T10:20:00Z": 5.0}, "SR:DCCT.VAL": {self._WEEKS_OLD: 401.2}}
        )

        summary = extract_response_dict(await fn(channels=["SR:DCCT"], **self._WINDOW))["summary"]

        assert summary["per_channel"] == {
            "SR:DCCT": {"points": 1, "min": 5.0, "max": 5.0, "mean": 5.0}
        }
        assert "before_window" not in summary

    @pytest.mark.parametrize(
        ("archived", "description"),
        [
            (True, "appliance status: Being archived; the appliance is connected to the channel"),
            (True, "appliance status: Paused; the appliance is not connected to the channel"),
            (True, None),
            (None, "not asked: no management interface is named"),
        ],
        ids=["connected", "not-connected", "no-description", "not-known-to-be-archived"],
    )
    async def test_what_the_archiver_says_of_the_channel_is_passed_on(
        self, archiver_read_tool, archived, description
    ):
        """An archiver without a first sample may still know the channel's state now.

        That is not the state in the window, so the message gives up all the same.
        """
        from osprey_connectors.archiver._base import ArchiverMetadata

        fn, connector = archiver_read_tool
        says = description if archived else None
        connector.get_data.return_value = _samples({"SR:SETPOINT": {self._WEEKS_OLD: 3.5}})
        connector.get_metadata.side_effect = lambda ch: ArchiverMetadata(
            channel=ch,
            is_archived=archived,
            archival_end=datetime.fromisoformat(self._WEEKS_OLD) if says else None,
            description=description,
        )

        coverage = extract_response_dict(await fn(channels=["SR:SETPOINT"], **self._WINDOW))[
            "summary"
        ]["coverage"]

        entry = coverage["channels"]["SR:SETPOINT"]
        assert entry["verdict"] == "coverage_unknown"
        assert entry.get("archiver_says") == says
        assert entry.get("archive_end") == (self._WEEKS_OLD if says else None)
        assert "cannot tell" in coverage["message"]
        assert "cannot be determined" in coverage["message"]
        assert ("archiver_says" in coverage["message"]) == (says is not None)

    @pytest.mark.parametrize("probe", ["check_availability", "get_metadata"])
    async def test_an_archiver_that_never_explains_does_not_hold_the_data(
        self, archiver_read_tool, monkeypatch, probe
    ):
        """All probes share one budget; past it no further channel is asked."""
        from osprey.mcp_server.control_system.tools import archiver_read as module

        monkeypatch.setattr(module, "COVERAGE_BUDGET_S", 0.05)
        fn, connector = archiver_read_tool
        quiet = ["SR:SP1", "SR:SP2", "SR:SP3"]
        connector.get_data.return_value = _samples(
            {
                **{ch: {self._WEEKS_OLD: 3.5} for ch in quiet},
                "SR:DCCT": {"2024-01-15T10:20:00Z": 500.0},
            }
        )

        async def never_answers(_channel):
            await asyncio.Event().wait()

        getattr(connector, probe).side_effect = never_answers

        async with asyncio.timeout(30):
            result = await fn(channels=[*quiet, "SR:DCCT"], **self._WINDOW)

        summary = extract_response_dict(result)["summary"]
        assert summary["per_channel"]["SR:DCCT"]["points"] == 1
        for ch in quiet:
            assert summary["per_channel"][ch]["last_before"]["value"] == 3.5
            assert summary["coverage"]["channels"][ch]["verdict"] == "coverage_unknown"
        notes = [summary["coverage"]["channels"][ch]["note"] for ch in quiet]
        if probe == "check_availability":
            assert notes == ["availability probe failed: TimeoutError"] * 3
            assert connector.get_metadata.await_count == 0
        else:
            assert notes[1:] == [module.NOT_ASKED_NOTE] * 2
            assert connector.get_metadata.await_count <= 1

    @pytest.mark.parametrize("inside", [64, 0])
    async def test_a_waveform_channel(self, tmp_path, archiver_read_tool, inside):
        """The earlier trace is told by its stats, and does not count to the budget."""
        fn, connector = archiver_read_tool
        index = pd.DatetimeIndex([pd.Timestamp(self._WEEKS_OLD)]).append(
            pd.date_range(self._WINDOW["start_time"], periods=inside, freq="30s")
        )
        traces = [[1.0, 3.0] * 250] + [[5.0] * 500] * inside
        connector.get_data.return_value = long_frame(
            {"SR:WAVE": pd.Series(traces, index=index, dtype=object)}
        )

        data = extract_response_dict(await fn(channels=["SR:WAVE"], **self._WINDOW))

        entry = data["summary"]["per_channel"]["SR:WAVE"]
        assert (entry["points"], entry["elements"]) == (inside, inside * 500)
        assert len(entry["traces"]) == inside
        assert entry.get("cadence_s") == (30 if inside else None)
        assert entry["last_before"] == {
            "timestamp": self._WEEKS_OLD,
            "points": 500,
            "min": 1.0,
            "max": 3.0,
            "mean": 2.0,
            "seconds_before_window": 21 * 86400,
        }
        assert ("coverage" in data["summary"]) == (inside == 0)
        saved = json.loads((tmp_path / data["data_file"]).read_text())["series"]["SR:WAVE"]
        assert saved["values"] == traces[1:]
        assert len(saved["stats"]) == inside
        assert saved["last_before"] == entry["last_before"]


# --- Waveform channels -------------------------------------------------------

_SEK = "SR:SEK:WAVEFORM"
_WAVE_T0 = datetime(2024, 1, 15, 10, 0, tzinfo=UTC)


def _sek_traces(count: int, spacing: timedelta = timedelta(minutes=1)):
    """``count`` realistic 500-point SEK traces, one per ``spacing``."""
    from osprey_connectors.simulation.pulse import trace

    stamps = [_WAVE_T0 + i * spacing for i in range(count)]
    values = [[float(x) for x in trace(_SEK, ts.timestamp(), 1.0, True)] for ts in stamps]
    assert all(len(v) == 500 for v in values)
    return pd.DatetimeIndex(stamps), values


def _waveform_df(count: int, scalars: dict | None = None):
    """A long frame holding ``count`` SEK traces, plus optional scalar channels."""
    index, values = _sek_traces(count)
    series = {_SEK: pd.Series(values, index=index, dtype=object)}
    for ch, vals in (scalars or {}).items():
        series[ch] = pd.Series(vals, index=index[: len(vals)])
    return long_frame(series), values


class TestWaveformReads:
    """Array samples: an element budget, per-trace stats, raw traces only."""

    async def test_inclusive_one_hour_window_fits_the_budget(self, tmp_path, archiver_read_tool):
        """61 traces x 500 points = 30 500 elements is under the 32 000 budget."""
        fn, connector = archiver_read_tool
        connector.get_data.return_value, values = _waveform_df(61)

        result = await fn(
            channels=[_SEK],
            start_time="2024-01-15T10:00:00+00:00",
            end_time="2024-01-15T11:00:00+00:00",
            bin_size=0,
        )

        data = extract_response_dict(result)
        assert data["status"] == "success"
        entry = data["summary"]["per_channel"][_SEK]
        assert entry["points"] == 61
        assert entry["elements"] == 30_500
        saved = json.loads((tmp_path / data["data_file"]).read_text())
        # Whole traces, exactly as stored: no decimation, no binning.
        assert saved["series"][_SEK]["values"] == values
        assert len(saved["series"][_SEK]["timestamps"]) == 61

    async def test_budget_constant_is_64_traces_of_500(self):
        from osprey.mcp_server.control_system.tools.archiver_read import (
            WAVEFORM_ELEMENT_BUDGET,
        )

        assert WAVEFORM_ELEMENT_BUDGET == 32_000 == 64 * 500

    async def test_over_budget_read_is_refused_naming_the_budget(
        self, tmp_path, archiver_read_tool
    ):
        """65 traces (32 500 elements) are refused, and nothing is saved."""
        fn, connector = archiver_read_tool
        connector.get_data.return_value, _ = _waveform_df(65)

        with assert_raises_error(error_type="validation_error") as ctx:
            await fn(
                channels=[_SEK],
                start_time="2024-01-15T10:00:00+00:00",
                end_time="2024-01-15T11:04:00+00:00",
                bin_size=0,
            )

        envelope = ctx["envelope"]
        assert "32000" in envelope["error_message"].replace(",", "").replace(" ", "")
        assert "32500" in envelope["error_message"].replace(",", "").replace(" ", "")
        hints = " ".join(envelope["suggestions"]).lower()
        assert "shorter" in hints and "range" in hints
        data_dir = tmp_path / DEFAULT_AGENT_DATA_BASE_DIR
        assert not data_dir.exists() or not any(
            p.is_file() and p.suffix == ".json" for p in data_dir.rglob("*")
        )

    async def test_budget_sums_elements_across_waveform_channels(self, archiver_read_tool):
        """Two waveform channels share one budget: 2 x 33 traces x 500 is over it."""
        fn, connector = archiver_read_tool
        index, values = _sek_traces(33)
        connector.get_data.return_value = long_frame(
            {
                _SEK: pd.Series(values, index=index, dtype=object),
                "SR:SEK2:WAVEFORM": pd.Series(values, index=index, dtype=object),
            }
        )

        with assert_raises_error(error_type="validation_error"):
            await fn(
                channels=[_SEK, "SR:SEK2:WAVEFORM"],
                start_time="2024-01-15T10:00:00+00:00",
                end_time="2024-01-15T11:00:00+00:00",
                bin_size=0,
            )

    async def test_scalar_samples_do_not_count_against_the_element_budget(self, archiver_read_tool):
        """A large scalar read is not a waveform read: no budget applies."""
        fn, connector = archiver_read_tool
        stamps = pd.date_range("2024-01-15T10:00:00", periods=40_000, freq="100ms", tz="UTC")
        connector.get_data.return_value = long_frame(
            {"SR:CURRENT:RB": pd.Series([500.0] * len(stamps), index=stamps)}
        )

        result = await fn(
            channels=["SR:CURRENT:RB"],
            start_time="2024-01-15T10:00:00+00:00",
            end_time="2024-01-15T11:00:00+00:00",
            bin_size=0,
        )

        assert extract_response_dict(result)["summary"]["total_points"] == 40_000

    async def test_each_trace_carries_its_own_stats(self, tmp_path, archiver_read_tool):
        fn, connector = archiver_read_tool
        connector.get_data.return_value, values = _waveform_df(3)

        result = await fn(
            channels=[_SEK],
            start_time="2024-01-15T10:00:00+00:00",
            end_time="2024-01-15T10:05:00+00:00",
            bin_size=0,
        )

        data = extract_response_dict(result)
        traces = data["summary"]["per_channel"][_SEK]["traces"]
        assert len(traces) == 3
        for stat, trace_values in zip(traces, values, strict=True):
            assert stat["points"] == 500
            assert stat["min"] == min(trace_values)
            assert stat["max"] == max(trace_values)
            assert stat["mean"] == pytest.approx(sum(trace_values) / 500, abs=1e-6)
        assert traces[0]["timestamp"] == _WAVE_T0.isoformat()
        # The saved series carries the same per-trace stats beside the traces.
        saved = json.loads((tmp_path / data["data_file"]).read_text())["series"][_SEK]
        assert saved["stats"] == [{k: v for k, v in t.items() if k != "timestamp"} for t in traces]

    async def test_trace_with_nan_elements_gets_json_safe_stats(self, tmp_path, archiver_read_tool):
        fn, connector = archiver_read_tool
        index = pd.DatetimeIndex([_WAVE_T0, _WAVE_T0 + timedelta(minutes=1)])
        connector.get_data.return_value = long_frame(
            {
                _SEK: pd.Series(
                    [[1.0, float("nan"), 3.0], [float("nan"), float("nan")]],
                    index=index,
                    dtype=object,
                )
            }
        )

        result = await fn(
            channels=[_SEK],
            start_time="2024-01-15T10:00:00+00:00",
            end_time="2024-01-15T10:05:00+00:00",
            bin_size=0,
        )

        data = extract_response_dict(result)
        first, second = data["summary"]["per_channel"][_SEK]["traces"]
        assert (first["points"], first["min"], first["max"], first["mean"]) == (3, 1.0, 3.0, 2.0)
        assert second["points"] == 2
        assert "min" not in second and "mean" not in second
        raw = (tmp_path / data["data_file"]).read_text()
        assert "NaN" not in raw
        assert json.loads(raw)["series"][_SEK]["values"][0] == [1.0, None, 3.0]

    async def test_default_bin_on_a_waveform_returns_raw_traces_and_says_so(
        self, tmp_path, archiver_read_tool
    ):
        """bin_size=None on SEK: whole 500-point traces at the stored cadence."""
        fn, connector = archiver_read_tool
        connector.get_data.return_value, values = _waveform_df(61)

        result = await fn(
            channels=[_SEK],
            start_time="2024-01-15T10:00:00+00:00",
            end_time="2024-01-15T11:00:00+00:00",
        )

        data = extract_response_dict(result)
        summary = data["summary"]
        entry = summary["per_channel"][_SEK]
        assert entry["points"] == 61
        assert entry["bin_size"] == 0
        assert entry["cadence_s"] == 60
        note = summary["waveforms"]["note"].lower()
        assert "raw" in note and "cadence" in note
        assert summary["waveforms"]["channels"] == [_SEK]
        saved = json.loads((tmp_path / data["data_file"]).read_text())
        assert saved["series"][_SEK]["values"] == values
        assert all(len(v) == 500 for v in saved["series"][_SEK]["values"])
        assert saved["query"]["waveforms"] == summary["waveforms"]

    async def test_waveform_beside_scalar_leaves_the_scalar_entry_unchanged(
        self, archiver_read_tool
    ):
        fn, connector = archiver_read_tool
        connector.get_data.return_value, _ = _waveform_df(2, {"SR:CURRENT:RB": [500.0, 502.0]})

        result = await fn(
            channels=["SR:CURRENT:RB", _SEK],
            start_time="2024-01-15T10:00:00+00:00",
            end_time="2024-01-15T11:00:00+00:00",
        )

        summary = extract_response_dict(result)["summary"]
        assert summary["per_channel"]["SR:CURRENT:RB"] == {
            "points": 2,
            "min": 500.0,
            "max": 502.0,
            "mean": 501.0,
        }
        assert summary["bin_size_source"] == "auto"
        assert summary["waveforms"]["channels"] == [_SEK]

    async def test_scalar_read_has_no_waveform_keys(self, tmp_path, archiver_read_tool):
        fn, connector = archiver_read_tool
        connector.get_data.return_value = _make_archiver_df({"SR:CURRENT:RB": [500.1, 500.3]})

        result = await fn(
            channels=["SR:CURRENT:RB"],
            start_time="2024-01-15T10:00:00",
            end_time="2024-01-15T11:00:00",
        )

        data = extract_response_dict(result)
        assert set(data["summary"]) == {
            "channels_queried",
            "total_points",
            "time_range",
            "bin_size",
            "bin_size_source",
            "per_channel",
        }
        saved = json.loads((tmp_path / data["data_file"]).read_text())
        assert set(saved["series"]["SR:CURRENT:RB"]) == {"timestamps", "values"}
        assert "waveforms" not in saved["query"]

    async def test_schema_describes_waveform_values(self, archiver_read_tool):
        fn, connector = archiver_read_tool
        connector.get_data.return_value, _ = _waveform_df(1)

        result = await fn(channels=[_SEK], start_time="2024-01-15T10:00:00+00:00", bin_size=0)

        values_text = extract_response_dict(result)["access_details"]["schema"]["values"].lower()
        assert "waveform" in values_text and "trace" in values_text


class TestWaveformThroughRealMongoConnector:
    """archiver_read over the real MongoDB connector's waveform union, no Docker."""

    @pytest.fixture
    def mongo_tool(self, archiver_project):  # noqa: ARG002 - wires the project CWD
        from osprey_connectors.simulation.archive import waveform_document
        from tests.connectors.test_mongodb_archiver_connector import _waveform_connector

        index, values = _sek_traces(61)
        expire = _WAVE_T0 + timedelta(days=30)
        docs = [
            waveform_document(_SEK, ts.to_pydatetime(), v, expire_at=expire)
            for ts, v in zip(index, values, strict=True)
        ]
        connector = _waveform_connector(waveforms=docs)
        with patch(
            "osprey_connectors.factory.ConnectorFactory.create_archiver_connector",
            new_callable=AsyncMock,
            return_value=connector,
        ):
            yield _get_archiver_read(), values

    async def test_default_bin_returns_whole_traces(self, tmp_path, mongo_tool):
        fn, values = mongo_tool

        result = await fn(
            channels=[_SEK],
            start_time="2024-01-15T10:00:00+00:00",
            end_time="2024-01-15T11:00:00+00:00",
        )

        data = extract_response_dict(result)
        assert data["status"] == "success"
        assert data["summary"]["per_channel"][_SEK]["elements"] == 30_500
        saved = json.loads((tmp_path / data["data_file"]).read_text())
        assert saved["series"][_SEK]["values"] == values


class TestReducedWaveformRead:
    """A waveform the archive stores as block means is reported as such."""

    _IMAGE = "CAM:image"

    @pytest.fixture
    def reduced_tool(self, archiver_project):  # noqa: ARG002 - wires the project CWD
        import numpy as np

        from osprey_connectors.simulation.archive import SeedKnobs, waveform_document
        from tests.connectors.test_mongodb_archiver_connector import (
            WAVEFORM_EXPIRES,
            WAVEFORM_T0,
            _sek_documents,
            _waveform_connector,
        )

        knobs = SeedKnobs(waveform_max_elements=6, waveform_oversize="downsample")
        images = [
            waveform_document(
                self._IMAGE,
                WAVEFORM_T0 + timedelta(minutes=i),
                np.arange(15, dtype=np.uint16) + i,
                expire_at=WAVEFORM_EXPIRES,
                stored=knobs.stored_waveform(self._IMAGE, [3, 5]),
            )
            for i in range(3)
        ]
        connector = _waveform_connector(waveforms=images + _sek_documents(1))
        with patch(
            "osprey_connectors.factory.ConnectorFactory.create_archiver_connector",
            new_callable=AsyncMock,
            return_value=connector,
        ):
            yield _get_archiver_read(), WAVEFORM_T0

    async def test_the_summary_and_the_data_file_state_the_reduction(self, tmp_path, reduced_tool):
        from osprey.mcp_server.control_system.tools.archiver_read import REDUCED_WAVEFORM_NOTE

        fn, t0 = reduced_tool
        reduction = {
            "shape": [3, 5],
            "stored_shape": [2, 3],
            "factors": [2, 2],
            "values": "mean",
        }

        result = await fn(
            channels=[self._IMAGE, "SR:SEK:WAVEFORM"],
            start_time=(t0 - timedelta(minutes=1)).isoformat(),
            end_time=(t0 + timedelta(minutes=30)).isoformat(),
        )

        data = extract_response_dict(result)
        assert data["status"] == "success"
        summary = data["summary"]
        assert summary["per_channel"][self._IMAGE]["reduction"] == reduction
        assert summary["per_channel"][self._IMAGE]["elements"] == 3 * 6
        assert "reduction" not in summary["per_channel"]["SR:SEK:WAVEFORM"]
        assert summary["waveforms"]["reduced"] == [self._IMAGE]
        assert summary["waveforms"]["reduced_note"] == REDUCED_WAVEFORM_NOTE
        saved = json.loads((tmp_path / data["data_file"]).read_text())
        assert saved["series"][self._IMAGE]["reduction"] == reduction
        assert all(len(trace) == 6 for trace in saved["series"][self._IMAGE]["values"])
        assert "reduction" not in saved["series"]["SR:SEK:WAVEFORM"]

    async def test_a_read_of_whole_traces_names_no_reduced_channel(self, reduced_tool):
        fn, t0 = reduced_tool

        result = await fn(
            channels=["SR:SEK:WAVEFORM"],
            start_time=(t0 - timedelta(minutes=1)).isoformat(),
            end_time=(t0 + timedelta(minutes=30)).isoformat(),
        )

        waveforms = extract_response_dict(result)["summary"]["waveforms"]
        assert "reduced" not in waveforms and "reduced_note" not in waveforms
