"""Tests for EPICS Archiver Appliance connector."""

import base64
import json
import logging
import urllib.error
import urllib.request
from datetime import UTC, datetime
from unittest.mock import MagicMock, patch
from zoneinfo import ZoneInfo

import pandas as pd
import pytest

from osprey_connectors.archiver._base import ArchiverMetadata
from osprey_connectors.archiver._epics_archiver_connector import EPICSArchiverConnector
from osprey_connectors.archiver._timerange import Processing
from osprey_connectors.errors import ConnectorUnavailableError
from osprey_connectors.factory import ConnectorFactory
from osprey_connectors_tests._harness import isolated_connector_registries
from osprey_connectors_tests._loopback_https import Reply, loopback_pair


def _make_open_response(payload: list) -> MagicMock:
    """Return a context-manager mock that yields a file-like object with JSON payload."""
    body = json.dumps(payload).encode()
    mock_resp = MagicMock()
    mock_resp.read.return_value = body
    mock_resp.__enter__ = lambda s: s
    mock_resp.__exit__ = MagicMock(return_value=False)
    return mock_resp


def _archiver_payload(pv: str, points: list) -> list:
    """Build a minimal archiver JSON payload for a single PV."""
    return [
        {
            "meta": {"name": pv},
            "data": [{"secs": s, "nanos": n, "val": v} for s, n, v in points],
        }
    ]


@pytest.fixture
def captured_urls():
    """Patch the connector's opener to record each request URL and answer with no data."""
    urls: list[str] = []

    def mock_open(req, timeout=None):  # noqa: ARG001 - stands in for the opener, whose caller names timeout
        urls.append(req.full_url)
        return _make_open_response([])

    with patch("urllib.request.OpenerDirector.open", side_effect=mock_open):
        yield urls


class TestConnectDisconnectLifecycle:
    """Tests for connect/disconnect lifecycle."""

    @pytest.mark.asyncio
    async def test_connect_success(self):
        """Test that connect succeeds with valid config."""
        connector = EPICSArchiverConnector()
        await connector.connect({"url": "https://archiver.example.com"})

        assert connector._connected is True
        assert connector._url == "https://archiver.example.com"

        await connector.disconnect()

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("config_timeout", "expected"), [(None, 60), (120, 120)], ids=["default", "configured"]
    )
    async def test_connect_timeout(self, config_timeout, expected):
        """The timeout is 60 s unless the config names one."""
        config = {"url": "https://archiver.example.com"}
        if config_timeout is not None:
            config["timeout_s"] = config_timeout
        connector = EPICSArchiverConnector()
        await connector.connect(config)

        assert connector._timeout == expected

        await connector.disconnect()

    @pytest.mark.asyncio
    @pytest.mark.parametrize("config", [{}, {"url": ""}], ids=["missing", "empty"])
    async def test_connect_without_url_raises_value_error(self, config):
        """connect() raises ValueError when the URL is missing or an empty string."""
        connector = EPICSArchiverConnector()

        with pytest.raises(ValueError, match="archiver URL is required"):
            await connector.connect(config)

    @pytest.mark.asyncio
    async def test_disconnect_clears_state(self):
        """Test that disconnect clears connection state."""
        connector = EPICSArchiverConnector()
        await connector.connect({"url": "https://archiver.example.com"})

        await connector.disconnect()

        assert connector._connected is False
        assert connector._url is None

    @pytest.mark.asyncio
    async def test_disconnect_when_not_connected(self):
        """Test that disconnect is safe to call when already disconnected."""
        connector = EPICSArchiverConnector()
        await connector.disconnect()

        assert connector._connected is False
        assert connector._url is None


class TestGetDataMethod:
    """Tests for get_data method."""

    @pytest.mark.asyncio
    async def test_get_data_single_pv_correct_values(self):
        """A single-PV fetch returns the canonical long-format DataFrame with the
        correct values, in timestamp order."""
        points = [(1704067200, 0, 1.0), (1704067201, 0, 2.0), (1704067202, 0, 3.0)]
        response = _make_open_response(_archiver_payload("PV:X", points))

        with patch("urllib.request.OpenerDirector.open", return_value=response):
            connector = EPICSArchiverConnector()
            await connector.connect({"url": "https://archiver.example.com"})

            df = await connector.get_data(
                channels=["PV:X"],
                start_date=datetime(2024, 1, 1),
                end_date=datetime(2024, 1, 1, 1),
            )

            assert isinstance(df, pd.DataFrame)
            assert list(df.columns) == ["timestamp", "channel", "value"]
            assert df["timestamp"].dtype == "datetime64[ns, UTC]"
            assert df["value"].dtype == "float64"
            assert (df["channel"] == "PV:X").all()
            assert list(df["value"]) == [1.0, 2.0, 3.0]

            await connector.disconnect()

    @pytest.mark.asyncio
    async def test_get_data_string_valued_pv_round_trips(self):
        """An mbbi/DBR_STRING-style PV archives a string ``val``; it must come
        back unchanged, not raise."""
        points = [(1704067200, 0, "CW"), (1704067201, 0, "CW"), (1704067202, 0, "STANDBY")]
        response = _make_open_response(_archiver_payload("RF:MODE", points))

        with patch("urllib.request.OpenerDirector.open", return_value=response):
            connector = EPICSArchiverConnector()
            await connector.connect({"url": "https://archiver.example.com"})

            df = await connector.get_data(
                channels=["RF:MODE"],
                start_date=datetime(2024, 1, 1),
                end_date=datetime(2024, 1, 1, 1),
            )

            assert (df["channel"] == "RF:MODE").all()
            assert list(df["value"]) == ["CW", "CW", "STANDBY"]

            await connector.disconnect()

    @pytest.mark.asyncio
    async def test_get_data_multi_pv_returns_rows_for_each_channel(self):
        """Test that multi-PV fetch returns long-format rows for each channel."""
        points = [(1704067200 + i, 0, float(i)) for i in range(5)]

        call_count = [0]

        def mock_open(req, timeout=None):  # noqa: ARG001 - stands in for the opener, whose caller names timeout
            idx = call_count[0]
            call_count[0] += 1
            pv = "PV:1" if idx == 0 else "PV:2"
            return _make_open_response(_archiver_payload(pv, points))

        with patch("urllib.request.OpenerDirector.open", side_effect=mock_open):
            connector = EPICSArchiverConnector()
            await connector.connect({"url": "https://archiver.example.com"})

            df = await connector.get_data(
                channels=["PV:1", "PV:2"],
                start_date=datetime(2024, 1, 1),
                end_date=datetime(2024, 1, 1, 0, 1),
            )

            assert isinstance(df, pd.DataFrame)
            assert list(df.columns) == ["timestamp", "channel", "value"]
            assert set(df["channel"]) == {"PV:1", "PV:2"}
            assert (df["channel"] == "PV:1").sum() == 5
            assert (df["channel"] == "PV:2").sum() == 5

            await connector.disconnect()

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "payload",
        [[], [{"meta": {"name": "BEAM:CURRENT"}, "data": []}]],
        ids=["no_series", "series_without_data"],
    )
    async def test_get_data_empty_payload_returns_typed_empty_frame(self, payload):
        """An archiver answer of ``[]`` or ``[{meta, data: []}]`` gives the typed empty frame."""
        response = _make_open_response(payload)

        with patch("urllib.request.OpenerDirector.open", return_value=response):
            connector = EPICSArchiverConnector()
            await connector.connect({"url": "https://archiver.example.com"})

            df = await connector.get_data(
                channels=["BEAM:CURRENT"],
                start_date=datetime(2024, 1, 1),
                end_date=datetime(2024, 1, 1, 1),
            )

            assert isinstance(df, pd.DataFrame)
            assert len(df) == 0
            assert list(df.columns) == ["timestamp", "channel", "value"]
            assert df["timestamp"].dtype == "datetime64[ns, UTC]"
            assert df["value"].dtype == "float64"

            await connector.disconnect()

    @pytest.mark.asyncio
    async def test_get_data_not_connected_raises_runtime_error(self):
        """Test that get_data raises RuntimeError when not connected."""
        connector = EPICSArchiverConnector()

        with pytest.raises(RuntimeError, match="Archiver not connected"):
            await connector.get_data(
                channels=["BEAM:CURRENT"],
                start_date=datetime(2024, 1, 1),
                end_date=datetime(2024, 1, 2),
                timeout=60,
            )

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "bound,start,end",
        [
            ("start_date", "2024-01-01", datetime(2024, 1, 2)),
            ("end_date", datetime(2024, 1, 1), "2024-01-02"),
        ],
        ids=["start", "end"],
    )
    async def test_non_datetime_bound_is_rejected(self, bound, start, end):
        """get_data raises TypeError naming whichever bound is not a datetime."""
        connector = EPICSArchiverConnector()
        await connector.connect({"url": "https://archiver.example.com"})

        with pytest.raises(TypeError, match=f"{bound} must be a datetime object"):
            await connector.get_data(
                channels=["BEAM:CURRENT"],
                start_date=start,
                end_date=end,
            )

        await connector.disconnect()


class TestMultiPVLongFormat:
    """Each channel in a multi-PV response keeps its own real timestamps."""

    @pytest.mark.asyncio
    async def test_multi_pv_each_channel_keeps_its_own_timestamps(self):
        """Channels sampled at different instants are not forced onto a shared index."""
        base = 1704067200
        pv1_points = [(base, 0, 1.0), (base + 2, 0, 2.0)]
        pv2_points = [(base + 1, 0, 10.0), (base + 3, 0, 20.0)]

        call_count = [0]

        def mock_open(req, timeout=None):  # noqa: ARG001 - stands in for the opener, whose caller names timeout
            idx = call_count[0]
            call_count[0] += 1
            payload = (
                _archiver_payload("PV:A", pv1_points)
                if idx == 0
                else _archiver_payload("PV:B", pv2_points)
            )
            return _make_open_response(payload)

        with patch("urllib.request.OpenerDirector.open", side_effect=mock_open):
            connector = EPICSArchiverConnector()
            await connector.connect({"url": "https://archiver.example.com"})

            df = await connector.get_data(
                channels=["PV:A", "PV:B"],
                start_date=datetime(2024, 1, 1),
                end_date=datetime(2024, 1, 1, 0, 0, 10),
                precision_ms=1000,
            )

            assert isinstance(df, pd.DataFrame)
            assert list(df.columns) == ["timestamp", "channel", "value"]
            assert len(df) == 4
            assert set(df["channel"]) == {"PV:A", "PV:B"}

            expected_a = list(pd.to_datetime([base, base + 2], unit="s", utc=True))
            expected_b = list(pd.to_datetime([base + 1, base + 3], unit="s", utc=True))

            a_timestamps = list(df.loc[df["channel"] == "PV:A", "timestamp"])
            b_timestamps = list(df.loc[df["channel"] == "PV:B", "timestamp"])

            assert a_timestamps == expected_a
            assert b_timestamps == expected_b
            # No shared/aligned grid was fabricated between them.
            assert set(a_timestamps).isdisjoint(set(b_timestamps))

            await connector.disconnect()


class TestGetDataErrorHandling:
    """Tests for error handling in get_data method."""

    @pytest.mark.asyncio
    async def test_url_error_raises_connection_error(self):
        """A urllib.error.URLError is the archiver connector being unavailable."""
        with patch(
            "urllib.request.OpenerDirector.open",
            side_effect=urllib.error.URLError("connection refused"),
        ):
            connector = EPICSArchiverConnector()
            await connector.connect({"url": "https://archiver.example.com"})

            with pytest.raises(ConnectorUnavailableError):
                await connector.get_data(
                    channels=["BEAM:CURRENT"],
                    start_date=datetime(2024, 1, 1),
                    end_date=datetime(2024, 1, 2),
                )

            await connector.disconnect()

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("connect_timeout", "match", "timeout"),
        [
            pytest.param(0.01, "timed out", 0.01, id="short-timeout"),
            # timeout=0 should trigger immediate timeout, not fall back to self._timeout=60
            pytest.param(60, "after 0s", 0, id="zero-is-respected-not-falsy"),
        ],
    )
    async def test_an_elapsed_timeout_raises_timeout_error(self, connect_timeout, match, timeout):
        """Test that asyncio timeout raises TimeoutError."""
        import asyncio

        async def slow_fetch(*args, **kwargs):
            await asyncio.sleep(10)

        with patch("asyncio.to_thread", side_effect=slow_fetch):
            connector = EPICSArchiverConnector()
            await connector.connect(
                {"url": "https://archiver.example.com", "timeout_s": connect_timeout}
            )

            with pytest.raises(TimeoutError, match=match):
                await connector.get_data(
                    channels=["BEAM:CURRENT"],
                    start_date=datetime(2024, 1, 1),
                    end_date=datetime(2024, 1, 2),
                    timeout=timeout,
                )

            await connector.disconnect()

    @pytest.mark.asyncio
    async def test_connection_refused_raises_connection_error(self):
        """A ConnectionRefusedError is the archiver connector being unavailable."""
        with patch(
            "urllib.request.OpenerDirector.open",
            side_effect=ConnectionRefusedError("Connection refused"),
        ):
            connector = EPICSArchiverConnector()
            await connector.connect({"url": "https://archiver.example.com"})

            with pytest.raises(ConnectorUnavailableError, match="Cannot connect to the archiver"):
                await connector.get_data(
                    channels=["BEAM:CURRENT"],
                    start_date=datetime(2024, 1, 1),
                    end_date=datetime(2024, 1, 2),
                )

            await connector.disconnect()

    @pytest.mark.asyncio
    async def test_generic_connection_error_raised(self):
        """A generic exception with 'connection' in its message is the connector unavailable."""
        with patch(
            "urllib.request.OpenerDirector.open",
            side_effect=Exception("Connection timed out: could not reach server"),
        ):
            connector = EPICSArchiverConnector()
            await connector.connect({"url": "https://archiver.example.com"})

            with pytest.raises(ConnectorUnavailableError, match="Network connectivity issue"):
                await connector.get_data(
                    channels=["BEAM:CURRENT"],
                    start_date=datetime(2024, 1, 1),
                    end_date=datetime(2024, 1, 2),
                )

            await connector.disconnect()

    @pytest.mark.asyncio
    async def test_waveform_pv_raises_value_error(self):
        """Test that array-valued val (waveform PV) raises ValueError."""
        payload = [
            {"meta": {"name": "CAM:IMAGE"}, "data": [{"secs": 1, "nanos": 0, "val": [1, 2, 3]}]}
        ]
        response = _make_open_response(payload)

        with patch("urllib.request.OpenerDirector.open", return_value=response):
            connector = EPICSArchiverConnector()
            await connector.connect({"url": "https://archiver.example.com"})

            with pytest.raises(ValueError, match="Waveform PVs not supported"):
                await connector.get_data(
                    channels=["CAM:IMAGE"],
                    start_date=datetime(2024, 1, 1),
                    end_date=datetime(2024, 1, 2),
                )

            await connector.disconnect()


class TestMetadataMethods:
    """Tests for metadata methods."""

    @pytest.mark.asyncio
    async def test_get_metadata_does_not_claim_the_channel_archived(self):
        """The connector does not ask the appliance, so membership is unknown."""
        connector = EPICSArchiverConnector()
        await connector.connect({"url": "https://archiver.example.com"})

        metadata = await connector.get_metadata("BEAM:CURRENT")

        assert isinstance(metadata, ArchiverMetadata)
        assert metadata.channel == "BEAM:CURRENT"
        assert metadata.is_archived is None
        assert "does not ask the appliance" in metadata.description

        await connector.disconnect()

    @pytest.mark.asyncio
    async def test_check_availability_answers_unknown_per_channel(self):
        """Every channel answers ``None``: the appliance is not asked."""
        connector = EPICSArchiverConnector()
        await connector.connect({"url": "https://archiver.example.com"})

        channels = ["PV:1", "PV:2", "PV:3"]
        availability = await connector.check_availability(channels)

        assert isinstance(availability, dict)
        assert len(availability) == len(channels)
        for pv in channels:
            assert pv in availability
            assert availability[pv] is None

        await connector.disconnect()

    @pytest.mark.asyncio
    async def test_check_availability_empty_list(self):
        """Test that check_availability returns empty dict for empty input."""
        connector = EPICSArchiverConnector()
        await connector.connect({"url": "https://archiver.example.com"})

        availability = await connector.check_availability([])

        assert isinstance(availability, dict)
        assert len(availability) == 0

        await connector.disconnect()


class TestConnectSideEffects:
    """connect() must be metadata-only: no third-party client, no stdout.

    Historical context (als-profiles GitLab #8): an earlier implementation
    constructed ``archivertools.ArchiverClient`` inside ``connect()``, whose
    ``__init__`` ICMP-pinged the server (fails in containers where ICMP is
    blocked but HTTP 17668 is open) and printed to stdout (corrupts MCP
    stdio transport). The connector now talks direct HTTP at fetch time;
    these tests pin that ``connect()`` never regresses to connect-time
    side effects.
    """

    @pytest.mark.asyncio
    async def test_connect_needs_no_archiver_client_library(self):
        """connect() succeeds with archivertools entirely absent."""
        with patch.dict("sys.modules", {"archivertools": None}):
            connector = EPICSArchiverConnector()
            await connector.connect({"url": "http://archiver.example.com:17668"})

            assert connector._connected is True
            await connector.disconnect()

    @pytest.mark.asyncio
    async def test_connect_does_not_pollute_stdout(self, capfd):
        """Nothing may print to stdout during connect() — MCP stdio safety.

        ``capfd`` captures file descriptor 1, so a write from a C extension or a
        subprocess is caught as well as one through ``sys.stdout``.
        """
        connector = EPICSArchiverConnector()
        capfd.readouterr()

        await connector.connect({"url": "http://archiver.example.com:17668"})

        out = capfd.readouterr().out
        assert out == "", f"stdout was polluted during connect(): {out!r}"
        assert connector._connected is True
        await connector.disconnect()

    @pytest.mark.asyncio
    async def test_connect_performs_no_network_io(self):
        """connect() must not open HTTP connections (fetch-time only)."""
        with patch(
            "urllib.request.OpenerDirector.open",
            side_effect=AssertionError("network I/O in connect"),
        ):
            connector = EPICSArchiverConnector()
            await connector.connect({"url": "http://archiver.example.com:17668"})

            assert connector._connected is True
            await connector.disconnect()


class TestFactoryIntegration:
    """Tests for factory integration."""

    @pytest.fixture(autouse=True)
    def setup_factory(self):
        """Register EPICS archiver connector and undo it afterward.

        These tests only need their own registration present, so the
        registries are bracketed rather than cleared: snapshot/restore drops
        this registration on teardown while leaving registrations made
        elsewhere in the process intact.
        """
        with isolated_connector_registries():
            ConnectorFactory.register_archiver("epics_archiver", EPICSArchiverConnector)
            yield

    @pytest.mark.asyncio
    async def test_factory_creates_epics_archiver_connector(self):
        """Test that factory creates and connects EPICSArchiverConnector."""
        config = {
            "type": "epics_archiver",
            "epics_archiver": {"url": "https://archiver.example.com", "timeout_s": 30},
        }

        connector = await ConnectorFactory.create_archiver_connector(config)

        assert isinstance(connector, EPICSArchiverConnector)
        assert connector._connected is True
        assert connector._timeout == 30

        await connector.disconnect()

    @pytest.mark.asyncio
    async def test_factory_with_missing_url_raises_error(self):
        """Test that factory propagates ValueError for missing URL."""
        config = {
            "type": "epics_archiver",
            "epics_archiver": {},  # Missing URL
        }

        with pytest.raises(ValueError, match="archiver URL is required"):
            await ConnectorFactory.create_archiver_connector(config)


class TestQueryWindowTimezone:
    """The wire format is UTC; a caller's zone must be converted, not relabeled.

    Regression: the connector used to strftime a literal 'Z' onto the caller's
    wall-clock digits, shifting every query by the caller's UTC offset.
    """

    _LA = ZoneInfo("America/Los_Angeles")

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("start", "end", "facility_local"),
        [
            # tz-aware, non-UTC: converted, not relabeled.
            (
                datetime(2026, 7, 30, 10, 0, 0, tzinfo=_LA),
                datetime(2026, 7, 30, 11, 0, 0, tzinfo=_LA),
                False,
            ),
            # already UTC: survives untouched.
            (
                datetime(2026, 7, 30, 17, 0, 0, tzinfo=UTC),
                datetime(2026, 7, 30, 18, 0, 0, tzinfo=UTC),
                False,
            ),
            # bare wall-clock: means facility-local, matching the tool layer.
            (datetime(2026, 7, 30, 10, 0, 0), datetime(2026, 7, 30, 11, 0, 0), True),
        ],
        ids=["aware_non_utc", "aware_utc", "naive_facility_local"],
    )
    async def test_window_reaches_the_archiver_as_the_same_utc_instant(
        self, monkeypatch, captured_urls, start, end, facility_local
    ):
        if facility_local:
            monkeypatch.setattr(
                "osprey_connectors.config.get_facility_timezone",
                lambda: ZoneInfo("America/Los_Angeles"),
            )

        connector = EPICSArchiverConnector()
        await connector.connect({"url": "https://archiver.example.com"})

        await connector.get_data(
            channels=["SR:DCCT"], start_date=start, end_date=end, precision_ms=1000
        )

        # 10:00 PDT is 17:00 UTC; 11:00 PDT is 18:00 UTC.
        assert "from=2026-07-30T17%3A00%3A00.000Z" in captured_urls[0]
        assert "to=2026-07-30T18%3A00%3A00.000Z" in captured_urls[0]

        await connector.disconnect()


class TestProcessingModes:
    """The requested aggregation must reach the archiver as an operator."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "mode,expected",
        [
            ("raw", "lastSample_60"),
            ("mean", "mean_60"),
            ("min", "min_60"),
            ("max", "max_60"),
            ("median", "median_60"),
            ("std", "std_60"),
            ("count", "count_60"),
        ],
    )
    async def test_mode_selects_the_archiver_operator(self, captured_urls, mode, expected):
        connector = EPICSArchiverConnector()
        await connector.connect({"url": "https://archiver.example.com"})

        await connector.get_data(
            channels=["SR:DCCT"],
            start_date=datetime(2026, 7, 30, 10, 0, 0, tzinfo=UTC),
            end_date=datetime(2026, 7, 30, 11, 0, 0, tzinfo=UTC),
            precision_ms=60_000,
            processing=mode,
        )

        assert expected in captured_urls[0]

        await connector.disconnect()

    @pytest.mark.asyncio
    async def test_unknown_mode_raises_value_error(self):
        connector = EPICSArchiverConnector()
        await connector.connect({"url": "https://archiver.example.com"})

        with pytest.raises(ValueError, match="Unknown processing mode"):
            await connector.get_data(
                channels=["SR:DCCT"],
                start_date=datetime(2026, 7, 30, 10, 0, 0, tzinfo=UTC),
                end_date=datetime(2026, 7, 30, 11, 0, 0, tzinfo=UTC),
                precision_ms=60_000,
                processing="p99",
            )

        await connector.disconnect()


class TestNonNumericAggregation:
    """Only ``raw`` is valid for an enum/status channel — on every backend.

    Regression: EPICS pushed the aggregation to the appliance without enforcing
    this, so a mean over a string PV returned raw values labelled as means.
    """

    @staticmethod
    def _connector_returning(payload: list):
        return patch(
            "urllib.request.OpenerDirector.open", return_value=_make_open_response(payload)
        )

    @pytest.mark.asyncio
    @pytest.mark.parametrize("mode", ["mean", "min", "max", "median", "std", "count"])
    async def test_aggregate_over_string_channel_raises_naming_it(self, mode):
        payload = _archiver_payload("SR:MODE", [(1000, 0, "CW"), (1060, 0, "STANDBY")])

        with self._connector_returning(payload):
            connector = EPICSArchiverConnector()
            await connector.connect({"url": "https://archiver.example.com"})

            with pytest.raises(ValueError, match="SR:MODE"):
                await connector.get_data(
                    channels=["SR:MODE"],
                    start_date=datetime(2026, 7, 30, 10, 0, 0, tzinfo=UTC),
                    end_date=datetime(2026, 7, 30, 11, 0, 0, tzinfo=UTC),
                    precision_ms=60_000,
                    processing=mode,
                )

            await connector.disconnect()

    @pytest.mark.asyncio
    async def test_raw_over_string_channel_is_allowed(self):
        """``raw`` never aggregates, so an enum channel passes through untouched."""
        payload = _archiver_payload("SR:MODE", [(1000, 0, "CW"), (1060, 0, "STANDBY")])

        with self._connector_returning(payload):
            connector = EPICSArchiverConnector()
            await connector.connect({"url": "https://archiver.example.com"})

            df = await connector.get_data(
                channels=["SR:MODE"],
                start_date=datetime(2026, 7, 30, 10, 0, 0, tzinfo=UTC),
                end_date=datetime(2026, 7, 30, 11, 0, 0, tzinfo=UTC),
                precision_ms=60_000,
                processing="raw",
            )

            assert df["value"].tolist() == ["CW", "STANDBY"]

            await connector.disconnect()

    @pytest.mark.asyncio
    async def test_empty_channel_does_not_fail_an_aggregate_query(self):
        """A channel that matched nothing has nothing to reject."""
        with self._connector_returning([]):
            connector = EPICSArchiverConnector()
            await connector.connect({"url": "https://archiver.example.com"})

            df = await connector.get_data(
                channels=["SR:DCCT"],
                start_date=datetime(2026, 7, 30, 10, 0, 0, tzinfo=UTC),
                end_date=datetime(2026, 7, 30, 11, 0, 0, tzinfo=UTC),
                precision_ms=60_000,
                processing="mean",
            )

            assert df.empty

            await connector.disconnect()


class TestSubSecondPrecision:
    """A bin width the appliance cannot express is rejected, not rounded.

    Regression: the width was floored with ``max(1, precision_ms // 1000)``,
    silently serving a 500 ms or 1500 ms request at 1 s.
    """

    @pytest.mark.asyncio
    @pytest.mark.parametrize("precision_ms", [1, 500, 999, 1500, 2500])
    async def test_non_whole_second_precision_is_rejected(self, precision_ms):
        connector = EPICSArchiverConnector()
        await connector.connect({"url": "https://archiver.example.com"})

        with pytest.raises(ValueError, match="whole number of seconds"):
            await connector.get_data(
                channels=["SR:DCCT"],
                start_date=datetime(2026, 7, 30, 10, 0, 0, tzinfo=UTC),
                end_date=datetime(2026, 7, 30, 11, 0, 0, tzinfo=UTC),
                precision_ms=precision_ms,
                processing="raw",
            )

        await connector.disconnect()

    @pytest.mark.asyncio
    async def test_rejection_follows_resolve_processing_rather_than_a_second_copy_of_the_rule(
        self, monkeypatch, captured_urls
    ):
        """Which widths are expressible is decided once, in ``resolve_processing``.

        The helper is forced to reject a width EPICS' own arithmetic would wave
        through; the request must be refused, not downgraded to a bare PV name.
        """
        monkeypatch.setattr(
            "osprey_connectors.archiver._epics_archiver_connector.resolve_processing",
            lambda processing, precision_ms, window_start: Processing(
                mode=processing,
                precision_ms=precision_ms,
                epics_operator=None,
                origin=pd.Timestamp(window_start),
            ),
        )

        connector = EPICSArchiverConnector()
        await connector.connect({"url": "https://archiver.example.com"})

        with pytest.raises(ValueError, match="whole number of seconds"):
            await connector.get_data(
                channels=["SR:DCCT"],
                start_date=datetime(2026, 7, 30, 10, 0, 0, tzinfo=UTC),
                end_date=datetime(2026, 7, 30, 11, 0, 0, tzinfo=UTC),
                precision_ms=60_000,
                processing="mean",
            )

        assert captured_urls == []

        await connector.disconnect()

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("processing", "precision_ms", "expected"),
        [
            ("mean", 1000, "mean_1"),
            ("mean", 60_000, "mean_60"),
            ("mean", 3600_000, "mean_3600"),
            # raw at a non-60s width: raw's operator width must track precision_ms.
            ("raw", 5000, "lastSample_5"),
        ],
    )
    async def test_whole_second_precision_renders_the_operator(
        self, captured_urls, processing, precision_ms, expected
    ):
        connector = EPICSArchiverConnector()
        await connector.connect({"url": "https://archiver.example.com"})

        await connector.get_data(
            channels=["SR:DCCT"],
            start_date=datetime(2026, 7, 30, 10, 0, 0, tzinfo=UTC),
            end_date=datetime(2026, 7, 30, 11, 0, 0, tzinfo=UTC),
            precision_ms=precision_ms,
            processing=processing,
        )

        assert len(captured_urls) == 1
        assert expected in captured_urls[0]

        await connector.disconnect()

    @pytest.mark.asyncio
    async def test_full_resolution_is_still_allowed(self, captured_urls):
        """precision_ms <= 0 is full resolution, not a sub-second bin width."""
        connector = EPICSArchiverConnector()
        await connector.connect({"url": "https://archiver.example.com"})

        await connector.get_data(
            channels=["SR:DCCT"],
            start_date=datetime(2026, 7, 30, 10, 0, 0, tzinfo=UTC),
            end_date=datetime(2026, 7, 30, 11, 0, 0, tzinfo=UTC),
            precision_ms=0,
            processing="raw",
        )

        # Bare PV name, no operator wrapper.
        assert "lastSample" not in captured_urls[0]

        await connector.disconnect()


class TestManagementInterface:
    """With ``management_url``, the appliance says what it holds.

    The rows are the shapes a real appliance answers: every value a string, a
    channel it does not know carrying ``pvName`` and ``status`` only.
    """

    _MGMT = "https://archiver.example.com:17665/mgmt/bpl"
    _CONNECTED = {
        "pvName": "SR:DCCT",
        "pvNameOnly": "SR:DCCT",
        "status": "Being archived",
        "appliance": "appliance0",
        "connectionState": "true",
        "lastEvent": "Sep/08/2026 19:19:17 -07:00",
        "samplingPeriod": "1.0",
        "isMonitored": "true",
    }
    _LOST = {
        "pvName": "BL:GAUGE",
        "status": "Being archived",
        "connectionState": "false",
        "lastEvent": "Never",
        "samplingPeriod": "10.0",
    }
    _PAUSED = {"pvName": "SR:OLD", "status": "Paused", "connectionState": "false"}
    _STARTING = {"pvName": "SR:NEW", "status": "Initial sampling"}
    _UNKNOWN = {"pvName": "NO:SUCH:PV", "status": "Not being archived"}

    @pytest.fixture
    def management(self):
        """Patch the opener: answer each management route from a table, record the URLs."""
        urls: list[str] = []
        answers: dict[str, object] = {}

        def mock_open(req, timeout=None):  # noqa: ARG001 - stands in for the opener
            urls.append(req.full_url)
            route = req.full_url.split("?")[0].rsplit("/", 1)[1]
            answer = answers[route]
            if isinstance(answer, Exception):
                raise answer
            return _make_open_response(answer)

        with patch("urllib.request.OpenerDirector.open", side_effect=mock_open):
            yield urls, answers

    async def _connected(self, **extra):
        connector = EPICSArchiverConnector()
        await connector.connect(
            {"url": "https://archiver.example.com", "management_url": self._MGMT, **extra}
        )
        return connector

    @pytest.mark.asyncio
    async def test_an_archived_connected_channel(self, management):
        urls, answers = management
        answers["getPVStatus"] = [self._CONNECTED]
        connector = await self._connected()

        metadata = await connector.get_metadata("SR:DCCT")

        assert urls == [f"{self._MGMT}/getPVStatus?pv=SR%3ADCCT"]
        assert metadata.is_archived is True
        assert metadata.archival_end == datetime(
            2026, 9, 8, 19, 19, 17, tzinfo=ZoneInfo("America/Los_Angeles")
        )
        assert metadata.sampling_period == 1.0
        assert metadata.archival_start is None
        assert metadata.description == (
            "appliance status: Being archived; the appliance is connected to the channel"
        )
        await connector.disconnect()

    @pytest.mark.asyncio
    async def test_an_archived_channel_the_appliance_lost_is_still_archived(self, management):
        _, answers = management
        answers["getPVStatus"] = [self._LOST]
        connector = await self._connected()

        metadata = await connector.get_metadata("BL:GAUGE")

        assert metadata.is_archived is True
        assert metadata.archival_end is None
        assert "not connected to the channel" in metadata.description
        await connector.disconnect()

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("row", "expected"),
        [(_PAUSED, True), (_UNKNOWN, False), (_STARTING, None)],
        ids=["paused-is-held", "unknown-to-the-appliance", "still-being-set-up"],
    )
    async def test_the_status_word_decides(self, management, row, expected):
        _, answers = management
        answers["getPVStatus"] = [row]
        connector = await self._connected()

        metadata = await connector.get_metadata(row["pvName"])

        assert metadata.is_archived is expected
        assert row["status"] in metadata.description
        await connector.disconnect()

    @pytest.mark.asyncio
    async def test_a_reply_without_the_channel_is_unknown(self, management):
        _, answers = management
        answers["getPVStatus"] = []
        connector = await self._connected()

        metadata = await connector.get_metadata("SR:DCCT")

        assert metadata.is_archived is None
        assert "gave no status" in metadata.description
        await connector.disconnect()

    @pytest.mark.asyncio
    async def test_an_unreachable_management_interface_raises(self, management):
        _, answers = management
        answers["getPVStatus"] = urllib.error.URLError("Connection refused")
        connector = await self._connected()

        with pytest.raises(ConnectorUnavailableError, match="17665/mgmt/bpl"):
            await connector.get_metadata("SR:DCCT")
        await connector.disconnect()

    @pytest.mark.asyncio
    async def test_availability_is_one_request_for_the_batch(self, management):
        urls, answers = management
        answers["getPVStatus"] = [self._CONNECTED, self._UNKNOWN, self._STARTING]
        connector = await self._connected()

        availability = await connector.check_availability(
            ["SR:DCCT", "NO:SUCH:PV", "SR:NEW", "SR:UNANSWERED"]
        )

        assert availability == {
            "SR:DCCT": True,
            "NO:SUCH:PV": False,
            "SR:NEW": None,
            "SR:UNANSWERED": None,
        }
        assert len(urls) == 1
        assert "pv=SR%3ADCCT%2CNO%3ASUCH%3APV%2CSR%3ANEW%2CSR%3AUNANSWERED" in urls[0]
        await connector.disconnect()

    @pytest.mark.asyncio
    async def test_availability_asks_in_batches_of_a_hundred(self, management):
        urls, answers = management
        answers["getPVStatus"] = []
        connector = await self._connected()

        await connector.check_availability([f"PV:{n}" for n in range(250)])

        assert len(urls) == 3
        await connector.disconnect()

    @pytest.mark.asyncio
    async def test_availability_is_unknown_when_the_appliance_does_not_answer(self, management):
        _, answers = management
        answers["getPVStatus"] = urllib.error.URLError("Connection refused")
        connector = await self._connected()

        assert await connector.check_availability(["PV:1", "PV:2"]) == {"PV:1": None, "PV:2": None}
        await connector.disconnect()

    @pytest.mark.asyncio
    async def test_the_extent_is_the_appliances_channel_list(self, management):
        urls, answers = management
        answers["getAllPVs"] = ["SR:DCCT", "SR:OLD", "BL:GAUGE"]
        connector = await self._connected()

        extent = await connector.store_extent()

        assert urls == [f"{self._MGMT}/getAllPVs?limit=-1"]
        assert extent.channels == frozenset({"SR:DCCT", "SR:OLD", "BL:GAUGE"})
        assert extent.oldest is None and extent.newest is None
        assert extent.reason is None
        await connector.disconnect()

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("answer", "reason"),
        [
            (urllib.error.URLError("Connection refused"), "did not answer"),
            ({"error": "no"}, "not a list of names"),
        ],
        ids=["unreachable", "wrong-shape"],
    )
    async def test_an_extent_that_cannot_be_read_says_why(self, management, answer, reason):
        _, answers = management
        answers["getAllPVs"] = answer
        connector = await self._connected()

        extent = await connector.store_extent()

        assert extent.channels is None
        assert reason in extent.reason
        await connector.disconnect()

    @pytest.mark.asyncio
    async def test_without_the_key_the_extent_names_it(self, management):
        urls, _ = management
        connector = EPICSArchiverConnector()
        await connector.connect({"url": "https://archiver.example.com"})

        extent = await connector.store_extent()

        assert extent.channels is None
        assert "archiver.settings.management_url" in extent.reason
        assert urls == []
        await connector.disconnect()

    @pytest.mark.asyncio
    async def test_a_trailing_slash_is_dropped(self, management):
        urls, answers = management
        answers["getAllPVs"] = []
        connector = await self._connected(management_url=self._MGMT + "/")

        await connector.store_extent()

        assert urls == [f"{self._MGMT}/getAllPVs?limit=-1"]
        await connector.disconnect()

    @pytest.mark.asyncio
    @pytest.mark.parametrize("value", ["archiver:17665/mgmt/bpl", "/mgmt/bpl", 17665, ""])
    async def test_a_value_that_is_not_a_url_is_refused_at_connect(self, value):
        connector = EPICSArchiverConnector()

        with pytest.raises(ValueError, match="archiver.settings.management_url"):
            await connector.connect(
                {"url": "https://archiver.example.com", "management_url": value}
            )


class TestRetrievalPath:
    """The retrieval servlet's mount point is configurable.

    A bare appliance serves it at ``/retrieval``; a facility that fronts the
    appliance with a reverse proxy may publish it under another prefix. The
    connector must build the same request either way.
    """

    _WINDOW = {
        "start_date": datetime(2026, 7, 30, 10, 0, 0, tzinfo=UTC),
        "end_date": datetime(2026, 7, 30, 11, 0, 0, tzinfo=UTC),
    }

    @pytest.mark.asyncio
    async def test_default_is_the_appliance_root(self, captured_urls):
        """No ``retrieval_path`` means the appliance's own ``/retrieval`` servlet."""
        connector = EPICSArchiverConnector()
        await connector.connect({"url": "https://archiver.example.com"})

        await connector.get_data(channels=["SR:DCCT"], **self._WINDOW)

        assert captured_urls[0].startswith(
            "https://archiver.example.com/retrieval/data/getData.json?"
        )

        await connector.disconnect()

    @pytest.mark.asyncio
    async def test_proxied_prefix_replaces_the_default(self, captured_urls):
        """A proxy that renames ``/retrieval`` is reached under its own prefix."""
        connector = EPICSArchiverConnector()
        await connector.connect(
            {"url": "https://controls-web.example.com", "retrieval_path": "/archappl_retrieve"}
        )

        await connector.get_data(channels=["SR:DCCT"], **self._WINDOW)

        assert captured_urls[0].startswith(
            "https://controls-web.example.com/archappl_retrieve/data/getData.json?"
        )
        assert "/retrieval/" not in captured_urls[0]

        await connector.disconnect()

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("url", "path"),
        [
            ("https://controls-web.example.com/", "/archappl_retrieve"),
            ("https://controls-web.example.com", "archappl_retrieve"),
            ("https://controls-web.example.com/", "archappl_retrieve/"),
        ],
        ids=["trailing_slash_on_url", "no_leading_slash", "both"],
    )
    async def test_slashes_are_normalized(self, captured_urls, url, path):
        """Neither a trailing slash on ``url`` nor a missing one on the path
        doubles or drops a separator."""
        connector = EPICSArchiverConnector()
        await connector.connect({"url": url, "retrieval_path": path})

        await connector.get_data(channels=["SR:DCCT"], **self._WINDOW)

        assert captured_urls[0].startswith(
            "https://controls-web.example.com/archappl_retrieve/data/getData.json?"
        )

        await connector.disconnect()


class TestLoginAndTrust:
    """A real loopback appliance on a throwaway CA: the login and the trust reach the wire."""

    _WINDOW = {"start_date": datetime(2024, 1, 1), "end_date": datetime(2024, 1, 2)}
    _SECRET = "tok-3f9a-not-a-real-secret"
    _DATA = "/retrieval/data/getData.json"

    @pytest.fixture
    def appliance(self, tmp_path):
        with loopback_pair(tmp_path) as pair:
            pair.https.routes[self._DATA] = Reply(body=_archiver_payload("SR:DCCT", [(1, 0, 1.5)]))
            yield pair

    def _config(self, appliance, **extra):
        return {
            "url": appliance.https.url,
            "tls": {"ca_bundle": str(appliance.ca_pem)},
            **extra,
        }

    @pytest.mark.asyncio
    async def test_a_token_reaches_the_appliance(self, appliance, monkeypatch):
        monkeypatch.setenv("ARCHIVER_TEST_TOKEN", self._SECRET)
        connector = EPICSArchiverConnector()
        await connector.connect(self._config(appliance, auth={"token_env": "ARCHIVER_TEST_TOKEN"}))

        frame = await connector.get_data(channels=["SR:DCCT"], **self._WINDOW)

        assert appliance.https.authorizations() == [f"Bearer {self._SECRET}"]
        assert len(frame) == 1
        await connector.disconnect()

    @pytest.mark.asyncio
    async def test_a_password_login_reaches_the_appliance_as_basic(self, appliance, monkeypatch):
        monkeypatch.setenv("ARCHIVER_TEST_PASSWORD", self._SECRET)
        connector = EPICSArchiverConnector()
        await connector.connect(
            self._config(
                appliance,
                auth={"username": "reader", "password_env": "ARCHIVER_TEST_PASSWORD"},
            )
        )

        await connector.get_data(channels=["SR:DCCT"], **self._WINDOW)

        (header,) = appliance.https.authorizations()
        scheme, encoded = header.split(" ", 1)
        assert scheme == "Basic"
        assert base64.b64decode(encoded).decode() == f"reader:{self._SECRET}"
        await connector.disconnect()

    @pytest.mark.asyncio
    async def test_no_login_sends_no_authorization_header(self, appliance):
        connector = EPICSArchiverConnector()
        await connector.connect(self._config(appliance))

        await connector.get_data(channels=["SR:DCCT"], **self._WINDOW)

        assert appliance.https.seen == [(self._DATA, None)]
        await connector.disconnect()

    @pytest.mark.asyncio
    async def test_every_request_goes_through_the_connect_time_opener(self, appliance):
        appliance.https.routes[self._DATA] = Reply(body=[])
        with patch.object(urllib.request, "urlopen", side_effect=AssertionError("bypassed")):
            connector = EPICSArchiverConnector()
            await connector.connect(self._config(appliance))
            await connector.get_data(channels=["SR:DCCT", "SR:TUNE"], **self._WINDOW)
            await connector.disconnect()

        assert len(appliance.https.seen) == 2

    @pytest.mark.asyncio
    async def test_an_unset_credential_variable_is_refused_at_connect(self, monkeypatch):
        monkeypatch.delenv("ARCHIVER_TEST_TOKEN", raising=False)
        connector = EPICSArchiverConnector()
        with pytest.raises(ConnectionError) as exc:
            await connector.connect(
                {
                    "url": "https://archiver.example.org",
                    "auth": {"token_env": "ARCHIVER_TEST_TOKEN"},
                }
            )
        assert "archiver.settings.auth.token_env" in str(exc.value)
        assert "ARCHIVER_TEST_TOKEN" in str(exc.value)
        assert connector._connected is False

    @pytest.mark.asyncio
    async def test_the_secret_never_reaches_the_log(self, appliance, monkeypatch, caplog):
        monkeypatch.setenv("ARCHIVER_TEST_TOKEN", self._SECRET)
        caplog.set_level(logging.DEBUG, logger="epics_archiver_connector")
        connector = EPICSArchiverConnector()
        await connector.connect(self._config(appliance, auth={"token_env": "ARCHIVER_TEST_TOKEN"}))
        await connector.get_data(channels=["SR:DCCT"], **self._WINDOW)
        await connector.disconnect()

        assert caplog.records, "the connector logged nothing at DEBUG"
        assert self._SECRET not in caplog.text

    @pytest.mark.asyncio
    @pytest.mark.parametrize("code", [401, 403])
    async def test_a_refused_login_names_the_key_not_reachability(
        self, appliance, monkeypatch, code
    ):
        appliance.https.routes[self._DATA] = Reply(status=code)
        monkeypatch.setenv("ARCHIVER_TEST_TOKEN", self._SECRET)
        connector = EPICSArchiverConnector()
        await connector.connect(self._config(appliance, auth={"token_env": "ARCHIVER_TEST_TOKEN"}))

        with pytest.raises(ConnectorUnavailableError) as exc:
            await connector.get_data(channels=["SR:DCCT"], **self._WINDOW)

        message = str(exc.value)
        assert "`archiver.settings.auth.token_env`" in message
        assert f"HTTP {code}" in message
        assert "ARCHIVER_TEST_TOKEN" in message
        assert "Cannot connect" not in message
        assert "Network connectivity issue" not in message
        assert self._SECRET not in message
        await connector.disconnect()

    @pytest.mark.asyncio
    async def test_an_appliance_that_asks_for_a_login_names_the_keys(self, appliance):
        appliance.https.routes[self._DATA] = Reply(status=401)
        connector = EPICSArchiverConnector()
        await connector.connect(self._config(appliance))

        with pytest.raises(ConnectorUnavailableError) as exc:
            await connector.get_data(channels=["SR:DCCT"], **self._WINDOW)

        message = str(exc.value)
        assert "asks for a login (HTTP 401)" in message
        assert "`archiver.settings.auth` names none" in message
        assert "Network connectivity issue" not in message
        await connector.disconnect()

    @pytest.mark.asyncio
    async def test_an_untrusted_certificate_names_tls_ca_bundle(self, appliance):
        connector = EPICSArchiverConnector()
        await connector.connect({"url": appliance.https.url})

        with pytest.raises(ConnectorUnavailableError) as exc:
            await connector.get_data(channels=["SR:DCCT"], **self._WINDOW)

        message = str(exc.value)
        assert "does not trust" in message
        assert "`archiver.settings.tls.ca_bundle`" in message
        assert "Network connectivity issue" not in message
        await connector.disconnect()

    @pytest.mark.asyncio
    async def test_other_http_errors_keep_their_wording(self, appliance):
        appliance.https.routes.pop(self._DATA)
        connector = EPICSArchiverConnector()
        await connector.connect(self._config(appliance))

        with pytest.raises(ConnectorUnavailableError, match="Cannot connect to archiver at"):
            await connector.get_data(channels=["SR:DCCT"], **self._WINDOW)
        await connector.disconnect()

    @pytest.mark.asyncio
    async def test_a_flat_timeout_is_refused_naming_timeout_s(self):
        connector = EPICSArchiverConnector()
        with pytest.raises(ValueError, match=r"`archiver\.settings\.timeout_s`"):
            await connector.connect({"url": "https://archiver.example.org", "timeout": 60})


class TestInstanceStatus:
    """``instance_status`` reads ``getInstanceMetrics``, whose values are all strings."""

    _MGMT = "https://archiver.example.com:17665/mgmt/bpl"
    _INSTANCE = {
        "instance": "appliance0",
        "status": "Working",
        "pvCount": "74,816",
        "connectedPVCount": "28,628",
        "disconnectedPVCount": "46,188",
        "eventRate": "60.98",
        "dataRate": "95,930.8",
    }

    @pytest.fixture
    def appliance(self):
        """Patch the opener: answer with ``answer["reply"]``, record the URLs and timeouts."""
        urls: list[str] = []
        answer: dict[str, object] = {}

        def mock_open(req, timeout=None):  # noqa: ARG001 - stands in for the opener
            urls.append(req.full_url)
            reply = answer["reply"]
            if isinstance(reply, Exception):
                raise reply
            return _make_open_response(reply)

        with patch("urllib.request.OpenerDirector.open", side_effect=mock_open):
            yield urls, answer

    async def _connected(self, **settings):
        connector = EPICSArchiverConnector()
        await connector.connect(
            {"url": "https://archiver.example.com", "management_url": self._MGMT, **settings}
        )
        return connector

    @pytest.mark.asyncio
    async def test_a_working_instance(self, appliance):
        urls, answer = appliance
        answer["reply"] = [self._INSTANCE]
        connector = await self._connected()

        assert await connector.instance_status() == [
            {"instance": "appliance0", "status": "Working", "channels": 74816, "connected": 28628}
        ]
        assert urls == [f"{self._MGMT}/getInstanceMetrics"]

    @pytest.mark.asyncio
    async def test_a_cluster_answers_one_row_per_instance(self, appliance):
        _, answer = appliance
        answer["reply"] = [self._INSTANCE, {"instance": "appliance1", "status": "Starting"}]
        connector = await self._connected()

        second = (await connector.instance_status())[1]

        assert second == {
            "instance": "appliance1",
            "status": "Starting",
            "channels": None,
            "connected": None,
        }

    @pytest.mark.asyncio
    @pytest.mark.parametrize("reply", [[], {"status": "Working"}, ["appliance0"], "Working"])
    async def test_another_reply_is_refused(self, appliance, reply):
        _, answer = appliance
        answer["reply"] = reply
        connector = await self._connected()

        with pytest.raises(ValueError, match="getInstanceMetrics"):
            await connector.instance_status()

    @pytest.mark.asyncio
    async def test_an_unreachable_interface_raises(self, appliance):
        _, answer = appliance
        answer["reply"] = urllib.error.URLError("refused")
        connector = await self._connected()

        with pytest.raises(ConnectorUnavailableError, match="17665/mgmt/bpl"):
            await connector.instance_status()

    @pytest.mark.asyncio
    async def test_without_the_key_there_is_nothing_to_ask(self, appliance):
        urls, _ = appliance
        connector = EPICSArchiverConnector()
        await connector.connect({"url": "https://archiver.example.com"})

        with pytest.raises(RuntimeError, match="archiver.settings.management_url"):
            await connector.instance_status()
        assert urls == []

    @pytest.mark.asyncio
    async def test_the_deadline_is_the_callers(self):
        import time

        connector = await self._connected()

        def slow(req, timeout=None):  # noqa: ARG001 - stands in for the opener
            time.sleep(0.5)
            return _make_open_response([self._INSTANCE])

        with patch("urllib.request.OpenerDirector.open", side_effect=slow):
            with pytest.raises(TimeoutError, match="0.05"):
                await connector.instance_status(timeout=0.05)


class TestManagementLoginScope:
    """The login goes to the origin of ``url`` only, whichever interface is asked."""

    _SECRET = "tok-3f9a-not-a-real-secret"
    _STATUS = "/archappl_mgmt/bpl/getPVStatus"

    @pytest.mark.asyncio
    async def test_a_proxy_that_serves_both_gets_the_login_on_both(self, tmp_path, monkeypatch):
        monkeypatch.setenv("ARCHIVER_TEST_TOKEN", self._SECRET)
        with loopback_pair(tmp_path) as pair:
            pair.https.routes[self._STATUS] = Reply(
                body=[{"pvName": "SR:DCCT", "status": "Being archived"}]
            )
            connector = EPICSArchiverConnector()
            await connector.connect(
                {
                    "url": pair.https.url,
                    "management_url": f"{pair.https.url}/archappl_mgmt/bpl",
                    "tls": {"ca_bundle": str(pair.ca_pem)},
                    "auth": {"token_env": "ARCHIVER_TEST_TOKEN"},
                }
            )

            metadata = await connector.get_metadata("SR:DCCT")
            await connector.disconnect()

            assert metadata.is_archived is True
            assert pair.https.seen == [(self._STATUS, f"Bearer {self._SECRET}")]

    @pytest.mark.asyncio
    async def test_a_management_port_of_its_own_gets_no_login(self, tmp_path, monkeypatch):
        monkeypatch.setenv("ARCHIVER_TEST_TOKEN", self._SECRET)
        with loopback_pair(tmp_path) as pair:
            pair.http.routes[self._STATUS] = Reply(
                body=[{"pvName": "SR:DCCT", "status": "Being archived"}]
            )
            connector = EPICSArchiverConnector()
            await connector.connect(
                {
                    "url": pair.https.url,
                    "management_url": f"{pair.http.url}/archappl_mgmt/bpl",
                    "tls": {"ca_bundle": str(pair.ca_pem)},
                    "auth": {"token_env": "ARCHIVER_TEST_TOKEN"},
                }
            )

            await connector.get_metadata("SR:DCCT")
            await connector.disconnect()

            assert pair.http.seen == [(self._STATUS, None)]
