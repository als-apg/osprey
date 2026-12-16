"""Tests for MongoDB Archiver connector."""

import copy
import json
import logging
import re
import ssl
import sys
from datetime import UTC, datetime, timedelta
from unittest.mock import AsyncMock, MagicMock, patch

import pandas as pd
import pytest

from osprey.port_layout import default_port
from osprey_connectors.archiver._base import ArchiverConnector, ArchiverMetadata
from osprey_connectors.archiver._field_names import field_name
from osprey_connectors.archiver._mongo_client import HOST_OVERRIDE_ENV, PORT_OVERRIDE_ENV
from osprey_connectors.archiver._mongodb_archiver_connector import (
    DEPLOY_HINT,
    MongoDBArchiverConnector,
    address_overrides,
)
from osprey_connectors.errors import ConnectorUnavailableError
from osprey_connectors.factory import ConnectorFactory
from tests.connectors._bundled_mongo import BUNDLED_CLIENT_KWARGS, bundled_block

# xdist_group("docker"): the session ``mongodb_container`` fixture starts a real
# container, and this file shares the group with the Postgres-backed ARIEL tests so
# every container start lands on one worker. Each worker is its own testcontainers
# session with its own ryuk reaper; two workers starting containers at once race the
# Docker daemon's port mapper and fail the reaper's port 8080 publish.
pytestmark = pytest.mark.xdist_group("docker")


@pytest.fixture
def static_mongo_config(monkeypatch):
    """A complete, connector-ready config that needs no container.

    For tests that fail inside ``connect()`` before a ``MongoClient`` is built.
    The in-network address overrides are cleared so a developer shell that sets
    them cannot supply the host a test has deleted.
    """
    monkeypatch.setenv("MONGODB_MOCK_PASSWORD", "secret")
    monkeypatch.delenv(HOST_OVERRIDE_ENV, raising=False)
    monkeypatch.delenv(PORT_OVERRIDE_ENV, raising=False)
    return {
        "host": "mongodb.example.invalid",
        "port": 27017,
        "name": "testdb",
        "collection": "testcoll",
        "auth": {
            "source": "admin",
            "username": "user",
            "password_env": "MONGODB_MOCK_PASSWORD",
        },
        "timeout_s": 10,
    }


class TestConnectDisconnectLifecycle:
    """Tests for connect/disconnect lifecycle."""

    @pytest.mark.asyncio
    async def test_connect_success(self, mongodb_config):
        """Test that connect succeeds with valid config."""
        connector = MongoDBArchiverConnector()
        await connector.connect(mongodb_config)

        assert connector._connected is True
        assert connector._client is not None
        assert connector._collection is not None

        await connector.disconnect()

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("config_timeout", "expected"), [(None, 60), (120, 120)], ids=["default", "configured"]
    )
    async def test_connect_timeout(self, static_mongo_config, config_timeout, expected):
        """The timeout is 60 s unless the config names one. A config-only read,
        so the client is patched rather than dialled."""
        config = static_mongo_config.copy()
        del config["timeout_s"]
        if config_timeout is not None:
            config["timeout_s"] = config_timeout

        connector = MongoDBArchiverConnector()
        with patch("pymongo.MongoClient"):
            await connector.connect(config)

        assert connector._timeout == expected

        await connector.disconnect()

    @pytest.mark.asyncio
    async def test_disconnect_clears_state(self, mongodb_config):
        """Test that disconnect clears connection state."""
        connector = MongoDBArchiverConnector()
        await connector.connect(mongodb_config)

        await connector.disconnect()

        assert connector._connected is False
        assert connector._client is None
        assert connector._collection is None

    @pytest.mark.asyncio
    async def test_disconnect_when_not_connected(self):
        """Test that disconnect is safe to call when already disconnected."""
        connector = MongoDBArchiverConnector()
        # Should not raise any exception
        await connector.disconnect()

        assert connector._connected is False
        assert connector._client is None
        assert connector._collection is None


class TestConnectValidationWithoutDocker:
    """connect() config validation, which fails before any client is built."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("key", "match"),
        [
            (("host",), "host is required"),
            (("name",), "name.*database name.*required"),
            (("collection",), "collection is required"),
            (("auth", "username"), r"auth\.username is required"),
            (("auth", "password_env"), r"auth\.password_env is required"),
            (("auth", "source"), r"auth\.source \(authentication database\) is required"),
        ],
        ids=[
            "missing_host",
            "missing_database_name",
            "missing_collection",
            "missing_auth_username",
            "missing_auth_password_env",
            "missing_auth_source",
        ],
    )
    async def test_connect_missing_key_raises_value_error(self, static_mongo_config, key, match):
        """Each required key missing from the config (with no environment
        override to stand in for it) is refused as an authoring error."""
        config = copy.deepcopy(static_mongo_config)
        *parents, leaf = key
        section = config
        for parent in parents:
            section = section[parent]
        del section[leaf]

        with pytest.raises(ValueError, match=match):
            await MongoDBArchiverConnector().connect(config)

    @pytest.mark.asyncio
    async def test_connect_unset_password_env_var_raises_connection_error(
        self, static_mongo_config
    ):
        """An unset password variable is a deployment state, not a config error.

        ``osprey up`` mints the password into the project's ``.env``, so this is
        exactly what a built-but-never-deployed project hits on its first
        archiver call. It must raise ConnectorUnavailableError, which reaches the
        agent as an actionable ``connection_error`` envelope naming the fix,
        rather than as an opaque internal error.
        """
        config = static_mongo_config.copy()
        config["auth"] = {**config["auth"], "password_env": "NONEXISTENT_ENV_VAR"}

        connector = MongoDBArchiverConnector()

        with pytest.raises(
            ConnectorUnavailableError, match="NONEXISTENT_ENV_VAR.*is not set"
        ) as exc_info:
            await connector.connect(config)

        assert "osprey up" in str(exc_info.value)


class TestImportErrorHandling:
    """Tests for import error handling when pymongo is missing."""

    @pytest.mark.asyncio
    async def test_connect_raises_import_error_when_pymongo_missing(self, static_mongo_config):
        """Test that connect raises ImportError with helpful message when pymongo missing."""
        # Remove pymongo from sys.modules if it exists
        original_modules = sys.modules.copy()

        # Mock the import to raise ImportError
        def mock_import(name, *args, **kwargs):
            if name == "pymongo" or name.startswith("pymongo."):
                raise ImportError("No module named 'pymongo'")
            return original_modules.get(name)

        connector = MongoDBArchiverConnector()

        with patch("builtins.__import__", side_effect=mock_import):
            with pytest.raises(ImportError) as exc_info:
                await connector.connect(static_mongo_config)

            # pymongo is a declared dependency of osprey-connectors, so the
            # message must name the package to reinstall — not an extra to
            # select, which would send the reader after one that no longer
            # exists.
            assert "pymongo is required" in str(exc_info.value)
            assert "osprey-connectors" in str(exc_info.value)
            assert "archiver-mongodb" not in str(exc_info.value)


class TestGetDataMethod:
    """Tests for get_data method."""

    @pytest.mark.asyncio
    async def test_get_data_multiple_pvs(self, mongodb_config, mongodb_test_data):
        """Test that get_data returns data for multiple PVs."""
        connector = MongoDBArchiverConnector()
        await connector.connect(mongodb_config)

        start_date = mongodb_test_data["start_date"]
        end_date = datetime(2024, 1, 1, 12, 0, 0)
        channels = mongodb_test_data["channels"]

        df = await connector.get_data(
            channels=channels,
            start_date=start_date,
            end_date=end_date,
        )

        assert isinstance(df, pd.DataFrame)
        assert list(df.columns) == ["timestamp", "channel", "value"]
        # All PVs should be represented as channels, long-format
        assert set(df["channel"]) == set(channels)
        assert len(df) > 0

        await connector.disconnect()

    @pytest.mark.asyncio
    async def test_get_data_empty_time_range(self, mongodb_config):
        """Test that get_data returns empty DataFrame for time range with no data."""
        connector = MongoDBArchiverConnector()
        await connector.connect(mongodb_config)

        # Use a time range that definitely has no data
        start_date = datetime(2025, 1, 1, 0, 0, 0)
        end_date = datetime(2025, 1, 2, 0, 0, 0)

        df = await connector.get_data(
            channels=["BEAM:CURRENT"],
            start_date=start_date,
            end_date=end_date,
        )

        assert isinstance(df, pd.DataFrame)
        assert len(df) == 0
        assert list(df.columns) == ["timestamp", "channel", "value"]
        assert str(df["timestamp"].dtype) == "datetime64[ns, UTC]"
        assert df["value"].dtype == "float64"

        await connector.disconnect()

    @pytest.mark.asyncio
    async def test_get_data_not_connected_raises_runtime_error(self):
        """Test that get_data raises RuntimeError when not connected."""
        connector = MongoDBArchiverConnector()

        with pytest.raises(RuntimeError, match="MongoDB archiver not connected"):
            await connector.get_data(
                channels=["BEAM:CURRENT"],
                start_date=datetime(2024, 1, 1),
                end_date=datetime(2024, 1, 2),
            )

    @pytest.mark.asyncio
    async def test_get_data_empty_channels_raises_value_error(self, mongodb_config):
        """Test that get_data raises ValueError when channels is empty."""
        connector = MongoDBArchiverConnector()
        await connector.connect(mongodb_config)

        with pytest.raises(ValueError, match="channels cannot be empty"):
            await connector.get_data(
                channels=[],
                start_date=datetime(2024, 1, 1),
                end_date=datetime(2024, 1, 2),
            )

        await connector.disconnect()

    @pytest.mark.asyncio
    async def test_get_data_time_range_filtering(self, mongodb_config, mongodb_test_data):
        """Test that get_data correctly filters by time range."""
        connector = MongoDBArchiverConnector()
        await connector.connect(mongodb_config)

        # Get first 6 hourly samples. The connector's range query is inclusive
        # on both ends ($gte/$lte), so end_date is the timestamp of the last
        # sample we want, not the exclusive upper bound. precision_ms matches
        # the seeded hourly cadence; bounds are tz-aware since the returned
        # timestamps are UTC.
        start_date = mongodb_test_data["start_date"].replace(tzinfo=UTC)
        end_date = datetime(2024, 1, 1, 5, 0, 0, tzinfo=UTC)

        df = await connector.get_data(
            channels=["BEAM:CURRENT"],
            start_date=start_date,
            end_date=end_date,
            precision_ms=3_600_000,
        )

        assert len(df) == 6  # hourly samples at 00:00..05:00 inclusive
        assert df["timestamp"].iloc[0] >= start_date
        assert df["timestamp"].iloc[-1] <= end_date

        await connector.disconnect()


class TestMetadataMethods:
    """Tests for metadata methods."""

    @pytest.mark.asyncio
    async def test_get_metadata_returns_archiver_metadata(self, mongodb_config, mongodb_test_data):
        """get_metadata reports the coverage the collection actually holds.

        The fixture seeds hourly documents from ``start_date`` up to (not
        including) ``end_date``, so the newest stored sample is one hour before
        ``end_date``. Asserting that exact boundary is what proves the bounds
        are read from the store rather than echoed from the request.
        """
        connector = MongoDBArchiverConnector()
        await connector.connect(mongodb_config)

        channel = mongodb_test_data["channels"][0]
        metadata = await connector.get_metadata(channel)

        assert isinstance(metadata, ArchiverMetadata)
        assert metadata.channel == channel
        assert metadata.is_archived is True  # Should be True since we have test data
        assert channel in metadata.description
        assert metadata.archival_start == mongodb_test_data["start_date"]
        assert metadata.archival_end == mongodb_test_data["end_date"] - timedelta(hours=1)

        await connector.disconnect()

    @pytest.mark.asyncio
    async def test_get_metadata_nonexistent_pv(self, mongodb_config):
        """Test that get_metadata returns is_archived=False for nonexistent PV."""
        connector = MongoDBArchiverConnector()
        await connector.connect(mongodb_config)

        metadata = await connector.get_metadata("NONEXISTENT:PV")

        assert isinstance(metadata, ArchiverMetadata)
        assert metadata.channel == "NONEXISTENT:PV"
        assert metadata.is_archived is False  # Should be False for nonexistent PV
        # No stored samples means no coverage window — not an invented one.
        assert metadata.archival_start is None
        assert metadata.archival_end is None

        await connector.disconnect()

    @pytest.mark.asyncio
    async def test_check_availability_mixed_pvs(self, mongodb_config, mongodb_test_data):
        """Test that check_availability correctly identifies available and unavailable PVs."""
        connector = MongoDBArchiverConnector()
        await connector.connect(mongodb_config)

        # Mix of existing and nonexistent PVs
        channels = mongodb_test_data["channels"] + ["NONEXISTENT:PV"]
        availability = await connector.check_availability(channels)

        assert isinstance(availability, dict)
        assert len(availability) == len(channels)

        # Existing PVs should be True
        for pv in mongodb_test_data["channels"]:
            assert availability[pv] is True

        # Nonexistent PV should be False
        assert availability["NONEXISTENT:PV"] is False

        await connector.disconnect()

    @pytest.mark.asyncio
    async def test_check_availability_empty_list(self, mongodb_config):
        """Test that check_availability returns empty dict for empty input."""
        connector = MongoDBArchiverConnector()
        await connector.connect(mongodb_config)

        availability = await connector.check_availability([])

        assert isinstance(availability, dict)
        assert len(availability) == 0

        await connector.disconnect()

    @pytest.mark.asyncio
    async def test_check_availability_not_connected_raises_runtime_error(self):
        """Test that check_availability raises RuntimeError when not connected."""
        connector = MongoDBArchiverConnector()

        with pytest.raises(RuntimeError, match="MongoDB archiver not connected"):
            await connector.check_availability(["BEAM:CURRENT"])

    @pytest.mark.asyncio
    async def test_get_metadata_not_connected_raises_runtime_error(self):
        """Test that get_metadata raises RuntimeError when not connected."""
        connector = MongoDBArchiverConnector()

        with pytest.raises(RuntimeError, match="MongoDB archiver not connected"):
            await connector.get_metadata("BEAM:CURRENT")


def _test_collection(mongodb_container):
    """The fixture collection, through a client the caller closes."""
    from pymongo import MongoClient

    client = MongoClient(
        host=mongodb_container["host"],
        port=mongodb_container["port"],
        username=mongodb_container["username"],
        password=mongodb_container["password"],
        authSource=mongodb_container["auth_db"],
    )
    return client, client[mongodb_container["db_name"]][mongodb_container["collection_name"]]


class TestDottedChannelAddresses:
    """A channel address carrying a field name is read under its own address."""

    @pytest.mark.asyncio
    async def test_a_dotted_channel_reads_back_by_its_address(
        self, mongodb_config, mongodb_container, mongodb_test_data
    ):
        start_date = mongodb_test_data["start_date"]
        client, collection = _test_collection(mongodb_container)
        try:
            collection.insert_many(
                [
                    {
                        "date": start_date + timedelta(minutes=30 + 60 * hour),
                        field_name("BEAM:REC.RBV"): float(hour),
                    }
                    for hour in range(3)
                ]
            )
        finally:
            client.close()

        connector = MongoDBArchiverConnector()
        await connector.connect(mongodb_config)
        try:
            df = await connector.get_data(
                channels=["BEAM:REC.RBV", "BEAM:CURRENT"],
                start_date=start_date.replace(tzinfo=UTC),
                end_date=(start_date + timedelta(hours=4)).replace(tzinfo=UTC),
            )
            metadata = await connector.get_metadata("BEAM:REC.RBV")
            availability = await connector.check_availability(["BEAM:REC.RBV"])
        finally:
            await connector.disconnect()

        assert set(df["channel"]) == {"BEAM:REC.RBV", "BEAM:CURRENT"}
        dotted = df[df["channel"] == "BEAM:REC.RBV"]
        assert list(dotted["value"]) == [0.0, 1.0, 2.0]
        assert metadata.is_archived is True
        assert metadata.channel == "BEAM:REC.RBV"
        assert availability == {"BEAM:REC.RBV": True}

    @pytest.mark.asyncio
    async def test_a_nested_document_is_not_read_as_a_dotted_channel(
        self, mongodb_config, mongodb_container, mongodb_test_data
    ):
        start_date = mongodb_test_data["start_date"]
        client, collection = _test_collection(mongodb_container)
        try:
            collection.insert_one(
                {"date": start_date + timedelta(minutes=30), "BEAM:REC": {"RBV": 9.0}}
            )
        finally:
            client.close()

        connector = MongoDBArchiverConnector()
        await connector.connect(mongodb_config)
        try:
            df = await connector.get_data(
                channels=["BEAM:REC.RBV"],
                start_date=start_date.replace(tzinfo=UTC),
                end_date=(start_date + timedelta(hours=4)).replace(tzinfo=UTC),
            )
            availability = await connector.check_availability(["BEAM:REC.RBV"])
        finally:
            await connector.disconnect()

        assert len(df) == 0
        assert availability == {"BEAM:REC.RBV": False}


class TestFactoryIntegration:
    """Tests for factory integration."""

    @pytest.fixture(autouse=True)
    def setup_factory(self):
        """Ensure built-in archivers (including mongodb_archiver) are registered.

        Idempotent: ``register_builtin_connectors`` no-ops only when all five
        required built-ins are already present, and otherwise re-registers the
        missing ones, so this is safe regardless of prior test state. No
        teardown — we leave built-ins in place so subsequent tests can rely on
        them.
        """
        from osprey_connectors.factory import register_builtin_connectors

        register_builtin_connectors()
        yield

    @pytest.mark.asyncio
    async def test_factory_creates_mongodb_archiver_connector(self, mongodb_config):
        """Test that factory creates and connects MongoDBArchiverConnector."""
        config = {
            "type": "mongodb_archiver",
            "mongodb_archiver": mongodb_config,
        }

        connector = await ConnectorFactory.create_archiver_connector(config)

        assert isinstance(connector, MongoDBArchiverConnector)
        assert connector._connected is True

        await connector.disconnect()

    @pytest.mark.asyncio
    async def test_factory_with_missing_host_raises_error(self, static_mongo_config):
        """Test that factory propagates ValueError for missing host."""
        config_without_host = static_mongo_config.copy()
        del config_without_host["host"]

        config = {
            "type": "mongodb_archiver",
            "mongodb_archiver": config_without_host,
        }

        with pytest.raises(ValueError, match="host is required"):
            await ConnectorFactory.create_archiver_connector(config)


class TestQueryShapeWithoutDocker:
    """Query construction, asserted against a stub collection — no container needed."""

    def _stub_connector(self, documents):
        """Return a connector wired to an in-memory stub collection."""
        from unittest.mock import MagicMock

        from osprey_connectors.archiver._mongodb_archiver_connector import (
            MongoDBArchiverConnector,
        )

        captured = {}

        class _Cursor:
            def sort(self, *_args):
                return iter(documents)

        collection = MagicMock()

        def _find(query, projection):
            captured["query"] = query
            captured["projection"] = projection
            return _Cursor()

        collection.find = _find

        connector = MongoDBArchiverConnector()
        connector._connected = True
        connector._collection = collection
        connector._timeout = 10
        return connector, captured

    @pytest.mark.asyncio
    async def test_pv_existence_is_ored_not_anded(self):
        """PVs archived in separate documents must not produce an empty frame."""
        connector, captured = self._stub_connector([])

        await connector.get_data(
            channels=["BEAM:CURRENT", "BEAM:LIFETIME"],
            start_date=datetime(2024, 1, 1, tzinfo=UTC),
            end_date=datetime(2024, 1, 2, tzinfo=UTC),
        )

        assert captured["query"]["$or"] == [
            {"BEAM:CURRENT": {"$exists": True}},
            {"BEAM:LIFETIME": {"$exists": True}},
        ]
        # ANDing a top-level key per PV is wrong; none may appear.
        assert "BEAM:CURRENT" not in captured["query"]

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("channels", "expected"),
        [
            (["BEAM:CURRENT"], {"date": 1, "BEAM:CURRENT": 1}),
            (
                ["BEAM:CURRENT", "BEAM:LIFETIME"],
                {"date": 1, "BEAM:CURRENT": 1, "BEAM:LIFETIME": 1},
            ),
            # A PV literally named "date" is projected under its own field,
            # beside the document's instant; a repeated PV collapses into one key.
            (["date"], {"date": 1, "%64ate": 1}),
            (["BEAM:CURRENT", "BEAM:CURRENT"], {"date": 1, "BEAM:CURRENT": 1}),
        ],
    )
    async def test_projection_requests_date_plus_exactly_the_requested_pvs(
        self, channels, expected
    ):
        """``date`` must be projected alongside the PVs, and nothing else.

        Drop ``date`` and every document is skipped as missing it; projecting
        more than the requested PVs pulls whole documents over the wire.
        """
        connector, captured = self._stub_connector([])

        await connector.get_data(
            channels=channels,
            start_date=datetime(2024, 1, 1, tzinfo=UTC),
            end_date=datetime(2024, 1, 2, tzinfo=UTC),
        )

        assert captured["projection"] == expected

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("processing", "expected"),
        [("max", [1.0, 3.0, 5.0]), ("mean", [0.5, 2.5, 4.5])],
        ids=["max", "mean"],
    )
    async def test_precision_ms_bins_with_the_selected_aggregation(self, processing, expected):
        """precision_ms must actually downsample a non-raw mode rather than being a
        no-op, and ``processing`` selects the aggregation applied to each bin."""
        documents = [
            {"date": datetime(2024, 1, 1, 0, 0, s, tzinfo=UTC), "BEAM:CURRENT": float(s)}
            for s in range(6)
        ]
        connector, _ = self._stub_connector(documents)

        df = await connector.get_data(
            channels=["BEAM:CURRENT"],
            start_date=datetime(2024, 1, 1, tzinfo=UTC),
            end_date=datetime(2024, 1, 1, 0, 1, tzinfo=UTC),
            precision_ms=2000,
            processing=processing,
        )

        # Six 1-second samples binned at 2 s, i.e. three bins of two samples.
        assert df.loc[df["channel"] == "BEAM:CURRENT", "value"].tolist() == expected

    @pytest.mark.asyncio
    async def test_raw_processing_decimates_to_last_real_sample_per_bin(self):
        """ "raw" with a real precision_ms keeps one real sample per bin, at its
        own real timestamp. Six 1s-apart documents at precision_ms=2000 -> three
        2s bins."""
        documents = [
            {"date": datetime(2024, 1, 1, 0, 0, s, tzinfo=UTC), "BEAM:CURRENT": float(s)}
            for s in range(6)
        ]
        connector, _ = self._stub_connector(documents)

        df = await connector.get_data(
            channels=["BEAM:CURRENT"],
            start_date=datetime(2024, 1, 1, tzinfo=UTC),
            end_date=datetime(2024, 1, 1, 0, 1, tzinfo=UTC),
            precision_ms=2000,
        )

        rows = df.loc[df["channel"] == "BEAM:CURRENT"]
        assert rows["value"].tolist() == [1.0, 3.0, 5.0]
        # Real archived timestamps (t=1,3,5s), not the bin edges (t=0,2,4s).
        assert rows["timestamp"].tolist() == [
            documents[1]["date"],
            documents[3]["date"],
            documents[5]["date"],
        ]

    @pytest.mark.asyncio
    async def test_raw_processing_at_full_resolution_returns_every_sample(self):
        """precision_ms <= 0 is "raw" processing's full-resolution case: every
        real sample, unbinned."""
        documents = [
            {"date": datetime(2024, 1, 1, 0, 0, s, tzinfo=UTC), "BEAM:CURRENT": float(s)}
            for s in range(6)
        ]
        connector, _ = self._stub_connector(documents)

        df = await connector.get_data(
            channels=["BEAM:CURRENT"],
            start_date=datetime(2024, 1, 1, tzinfo=UTC),
            end_date=datetime(2024, 1, 1, 0, 1, tzinfo=UTC),
            precision_ms=0,
        )

        assert df.loc[df["channel"] == "BEAM:CURRENT", "value"].tolist() == [
            0.0,
            1.0,
            2.0,
            3.0,
            4.0,
            5.0,
        ]

    @pytest.mark.asyncio
    @pytest.mark.parametrize("processing", ["raw", "mean"])
    async def test_empty_window_returns_the_typed_empty_long_frame(self, processing):
        # Regression: the non-numeric guard ran before the emptiness check, so
        # an empty (object-dtype) channel raised a misleading "non-numeric".
        connector, _ = self._stub_connector([])

        df = await connector.get_data(
            channels=["BEAM:CURRENT"],
            start_date=datetime(2024, 1, 1, tzinfo=UTC),
            end_date=datetime(2024, 1, 2, tzinfo=UTC),
            processing=processing,
        )

        assert list(df.columns) == ["timestamp", "channel", "value"]
        assert df.empty
        assert str(df["timestamp"].dtype) == "datetime64[ns, UTC]"
        assert df["value"].dtype == "float64"

    @pytest.mark.asyncio
    async def test_timeout_zero_respected_not_falsy(self):
        """timeout=0 must mean zero, not fall back to the 60 s default."""
        connector, _ = self._stub_connector([])
        connector._timeout = 60

        with pytest.raises(TimeoutError):
            await connector.get_data(
                channels=["BEAM:CURRENT"],
                start_date=datetime(2024, 1, 1, tzinfo=UTC),
                end_date=datetime(2024, 1, 2, tzinfo=UTC),
                timeout=0,
            )

    @pytest.mark.asyncio
    async def test_sparse_documents_are_not_upsampled(self):
        """A fine precision_ms must not manufacture samples faster than the ingester wrote them."""
        documents = [
            {"date": datetime(2024, 1, 1, h, 0, 0, tzinfo=UTC), "BEAM:CURRENT": float(h)}
            for h in range(6)
        ]
        connector, _ = self._stub_connector(documents)

        df = await connector.get_data(
            channels=["BEAM:CURRENT"],
            start_date=datetime(2024, 1, 1, tzinfo=UTC),
            end_date=datetime(2024, 1, 1, 5, 0, 0, tzinfo=UTC),
            precision_ms=1000,
        )

        # Documents are 1 hour apart; naive 1 s resampling would reindex onto
        # an 18,001-row grid.
        values = df.loc[df["channel"] == "BEAM:CURRENT", "value"]
        assert len(values) == 6
        assert values.tolist() == [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]

    @pytest.mark.asyncio
    @pytest.mark.parametrize("processing", ["raw", "mean"])
    async def test_absent_pv_contributes_no_rows_not_nan(self, processing):
        """A PV present in zero matched documents contributes no rows at all -- not a NaN row.

        Regression: under "mean", one requested PV matching zero documents used
        to raise "non-numeric" and kill the whole query.
        """
        documents = [
            {"date": datetime(2024, 1, 1, 0, 0, s, tzinfo=UTC), "BEAM:CURRENT": float(s)}
            for s in range(3)
        ]
        connector, _ = self._stub_connector(documents)

        df = await connector.get_data(
            channels=["BEAM:CURRENT", "BEAM:LIFETIME"],
            start_date=datetime(2024, 1, 1, tzinfo=UTC),
            end_date=datetime(2024, 1, 1, 0, 1, tzinfo=UTC),
            processing=processing,
        )

        assert set(df["channel"]) == {"BEAM:CURRENT"}

    @pytest.mark.asyncio
    async def test_document_missing_date_is_skipped(self):
        """A document without a 'date' field is skipped; its values contribute no rows."""
        documents = [
            {"BEAM:CURRENT": 99.0},  # no 'date' field: must not become a row
            {"date": datetime(2024, 1, 1, 0, 0, 1, tzinfo=UTC), "BEAM:CURRENT": 1.0},
        ]
        connector, _ = self._stub_connector(documents)

        df = await connector.get_data(
            channels=["BEAM:CURRENT"],
            start_date=datetime(2024, 1, 1, tzinfo=UTC),
            end_date=datetime(2024, 1, 2, tzinfo=UTC),
            precision_ms=0,
        )

        assert df["value"].tolist() == [1.0]

    @pytest.mark.asyncio
    async def test_mixed_cadence_channels_aggregate_independently(self):
        """A 10 Hz and a much sparser channel queried together must each be
        aggregated over only their own samples.

        Regression: the deleted median-gap floor picked one bin width from the
        combined timestamp union of every requested PV; the 50 SLOW samples
        1500 ms apart dominate that median and corrupted FAST's bins (a single
        sparse sample would not have).
        """
        base = datetime(2024, 1, 1, 0, 0, 0, tzinfo=UTC)
        fast_docs = [
            {"date": base + timedelta(milliseconds=i * 100), "FAST": float(i)}
            for i in range(40)  # 10 Hz, 4 true 1s bins of 10 samples each
        ]
        slow_docs = [
            {"date": base + timedelta(milliseconds=i * 1500), "SLOW": 500.0 + i}
            for i in range(50)  # far sparser, but numerous and evenly spread
        ]
        documents = sorted(fast_docs + slow_docs, key=lambda d: d["date"])
        connector, _ = self._stub_connector(documents)

        df = await connector.get_data(
            channels=["FAST", "SLOW"],
            start_date=base,
            end_date=base + timedelta(milliseconds=49 * 1500 + 100),
            precision_ms=1000,
            processing="mean",
        )

        fast_values = df.loc[df["channel"] == "FAST", "value"].tolist()
        slow_values = df.loc[df["channel"] == "SLOW", "value"].tolist()

        # FAST: the true per-1s-bin means.
        assert fast_values == pytest.approx([4.5, 14.5, 24.5, 34.5])
        # SLOW: its own 50 real samples, each its own bin.
        assert len(slow_values) == 50
        assert slow_values == pytest.approx([500.0 + i for i in range(50)])


class TestClientKwargsWithoutDocker:
    """The keyword arguments the connector hands pymongo, with the client patched."""

    @pytest.mark.asyncio
    async def test_a_bundled_block_builds_the_six_keyword_client(self, monkeypatch):
        monkeypatch.setenv("MONGO_ROOT_PASSWORD", "pw")
        monkeypatch.delenv(HOST_OVERRIDE_ENV, raising=False)
        monkeypatch.delenv(PORT_OVERRIDE_ENV, raising=False)

        with patch("pymongo.MongoClient") as mock_client_cls:
            await MongoDBArchiverConnector().connect(bundled_block())

        assert mock_client_cls.call_args.kwargs == BUNDLED_CLIENT_KWARGS

    @pytest.mark.asyncio
    async def test_a_ca_bundle_becomes_tls_ca_file(self, monkeypatch):
        monkeypatch.setenv("MONGO_ROOT_PASSWORD", "pw")
        monkeypatch.delenv(HOST_OVERRIDE_ENV, raising=False)
        monkeypatch.delenv(PORT_OVERRIDE_ENV, raising=False)
        block = {**bundled_block(), "tls": {"ca_bundle": "/etc/ssl/certs/site-ca.pem"}}

        with patch("pymongo.MongoClient") as mock_client_cls:
            await MongoDBArchiverConnector().connect(block)

        assert mock_client_cls.call_args.kwargs == {
            **BUNDLED_CLIENT_KWARGS,
            "tlsCAFile": "/etc/ssl/certs/site-ca.pem",
        }

    @pytest.mark.asyncio
    async def test_no_ca_bundle_passes_no_tls_key(self, monkeypatch):
        monkeypatch.setenv("MONGO_ROOT_PASSWORD", "pw")
        monkeypatch.delenv(HOST_OVERRIDE_ENV, raising=False)
        monkeypatch.delenv(PORT_OVERRIDE_ENV, raising=False)

        with patch("pymongo.MongoClient") as mock_client_cls:
            await MongoDBArchiverConnector().connect({**bundled_block(), "tls": {}})

        assert mock_client_cls.call_args.kwargs == BUNDLED_CLIENT_KWARGS


class TestUrlWithoutDocker:
    """A block that names its store by a connection string, with the client patched."""

    URL = "mongodb://h1.example.org:27017,h2.example.org:27018/?replicaSet=rs0&tls=true"

    @staticmethod
    def _config(url, **extra):
        return {"url": url, "name": "testdb", "collection": "testcoll", **extra}

    @pytest.mark.asyncio
    async def test_a_url_is_passed_verbatim_as_host(self, monkeypatch):
        monkeypatch.delenv(HOST_OVERRIDE_ENV, raising=False)
        monkeypatch.delenv(PORT_OVERRIDE_ENV, raising=False)

        with patch("pymongo.MongoClient") as mock_client_cls:
            await MongoDBArchiverConnector().connect(self._config(self.URL))

        assert mock_client_cls.call_args.kwargs == {
            "host": self.URL,
            "serverSelectionTimeoutMS": 60000,
        }

    @pytest.mark.asyncio
    async def test_a_url_ignores_the_address_overrides(self, monkeypatch):
        monkeypatch.setenv(HOST_OVERRIDE_ENV, "archiver-mongodb")
        monkeypatch.setenv(PORT_OVERRIDE_ENV, "27017")

        with patch("pymongo.MongoClient") as mock_client_cls:
            await MongoDBArchiverConnector().connect(self._config(self.URL, host="localhost"))

        kwargs = mock_client_cls.call_args.kwargs
        assert kwargs["host"] == self.URL
        assert "port" not in kwargs

    @pytest.mark.asyncio
    async def test_a_url_with_a_login_passes_it_as_keywords(self, monkeypatch):
        monkeypatch.setenv("MONGODB_MOCK_PASSWORD", "secret")
        auth = {"source": "archive", "username": "reader", "password_env": "MONGODB_MOCK_PASSWORD"}

        with patch("pymongo.MongoClient") as mock_client_cls:
            await MongoDBArchiverConnector().connect(self._config(self.URL, auth=auth))

        assert mock_client_cls.call_args.kwargs == {
            "host": self.URL,
            "username": "reader",
            "password": "secret",
            "authSource": "archive",
            "serverSelectionTimeoutMS": 60000,
        }

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "url",
        [
            "mongodb://u:p@h.example.org/",
            "mongodb://u@h.example.org/",
            "mongodb://h.example.org/?tlsCertificateKeyFilePassword=x",
            "mongodb://h.example.org/?tls=true;tlsCertificateKeyFilePassword=x",
        ],
    )
    async def test_a_url_carrying_a_credential_is_refused(self, url):
        with pytest.raises(ValueError, match=r"archiver\.settings\.url") as exc_info:
            await MongoDBArchiverConnector().connect(self._config(url))

        assert url not in str(exc_info.value)

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("option", "key"),
        [
            ("authSource", "auth.source"),
            ("authsource", "auth.source"),
            ("tlsCAFile", "tls.ca_bundle"),
            ("serverSelectionTimeoutMS", "timeout_s"),
        ],
    )
    async def test_a_url_option_with_its_own_key_is_refused(self, option, key):
        url = f"mongodb://h.example.org/?{option}=x"

        with pytest.raises(ValueError, match=rf"`{option}`.*`{re.escape(key)}`"):
            await MongoDBArchiverConnector().connect(self._config(url))

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "option", ["tlsInsecure", "tlsAllowInvalidCertificates", "tlsAllowInvalidHostnames"]
    )
    async def test_a_url_option_that_turns_verification_off_is_refused(self, option):
        url = f"mongodb://h.example.org/?tls=true&{option}=true"

        with pytest.raises(ValueError, match=rf"`{option}`.*certificate verification"):
            await MongoDBArchiverConnector().connect(self._config(url))

    @pytest.mark.asyncio
    async def test_a_malformed_url_is_refused_by_key(self):
        url = "mongodb://[::1/"

        with pytest.raises(
            ValueError, match=r"archiver\.settings\.url.*not a valid connection string"
        ):
            await MongoDBArchiverConnector().connect(self._config(url))

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("url", "option", "key"),
        [
            ("mongodb://h.example.org/?tls=true;authSource=x", "authSource", "auth.source"),
            (
                "mongodb://h.example.org/?tls=true;serverSelectionTimeoutMS=5",
                "serverSelectionTimeoutMS",
                "timeout_s",
            ),
        ],
    )
    async def test_an_option_after_a_semicolon_separator_is_refused(self, url, option, key):
        with pytest.raises(ValueError, match=rf"`{option}`.*`{re.escape(key)}`"):
            await MongoDBArchiverConnector().connect(self._config(url))

    @pytest.mark.asyncio
    async def test_a_url_with_another_scheme_is_refused(self):
        with pytest.raises(ValueError, match="mongodb://"):
            await MongoDBArchiverConnector().connect(self._config("https://h.example.org/"))

    @pytest.mark.asyncio
    async def test_the_route_is_logged_once_per_process(self, monkeypatch, caplog):
        from osprey_connectors.archiver import _mongodb_archiver_connector as module

        monkeypatch.setattr(module, "_ROUTE_LOGGED", False)
        monkeypatch.setattr(module.logger, "propagate", True, raising=False)
        caplog.set_level(logging.INFO)

        with patch("pymongo.MongoClient"):
            await MongoDBArchiverConnector().connect(self._config(self.URL))
            await MongoDBArchiverConnector().connect(self._config(self.URL))

        routes = [r.getMessage() for r in caplog.records if "reaches its store" in r.getMessage()]
        assert routes == [
            "MongoDB archiver reaches its store by `url`; host, port and the "
            "OSPREY_ARCHIVER_MONGODB_* overrides are not applied"
        ]
        assert self.URL not in caplog.text


class TestErrorHandlingWithoutDocker:
    """Exception mapping and degradation paths, with the pymongo client mocked."""

    @staticmethod
    def _erroring_connector(**side_effects):
        """Return a connected connector whose named collection methods raise."""
        connector = MongoDBArchiverConnector()
        connector._connected = True
        connector._collection = MagicMock()
        connector._timeout = 10
        for method, exception in side_effects.items():
            getattr(connector._collection, method).side_effect = exception
        return connector

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("raised", "match"),
        [
            ("ConnectionFailure", "Cannot connect to MongoDB"),
            ("ConfigurationError", "MongoDB configuration error"),
            (TimeoutError("unreachable"), "MongoDB connection failed"),
            (OSError("unreachable"), "MongoDB connection failed"),
            (RuntimeError("driver bug"), "MongoDB connection failed"),
        ],
    )
    async def test_connect_failures_map_to_connection_error(self, raised, match, monkeypatch):
        """Every connect()-time failure surfaces as ConnectorUnavailableError, message per cause."""
        if isinstance(raised, str):  # pymongo exception class, imported lazily
            pymongo_errors = pytest.importorskip("pymongo.errors")
            raised = getattr(pymongo_errors, raised)("refused")
        monkeypatch.setenv("MONGODB_MOCK_PASSWORD", "secret")
        connector = MongoDBArchiverConnector()
        config = {
            "host": "mongodb.example.invalid",
            "port": default_port("mongo"),
            "name": "testdb",
            "collection": "testcoll",
            "auth": {
                "source": "admin",
                "username": "user",
                "password_env": "MONGODB_MOCK_PASSWORD",
            },
        }

        with patch("pymongo.MongoClient") as mock_client_cls:
            mock_client_cls.return_value.admin.command.side_effect = raised
            with pytest.raises(ConnectorUnavailableError, match=match) as exc_info:
                await connector.connect(config)

        assert isinstance(exc_info.value.__cause__, type(raised))

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "raised",
        [
            ssl.SSLError("no certificate"),
            FileNotFoundError(2, "No such file or directory"),
            IsADirectoryError(21, "Is a directory"),
            PermissionError(13, "Permission denied"),
        ],
    )
    async def test_an_unreadable_ca_bundle_is_named(self, raised, monkeypatch):
        """pymongo reads the CA file while it builds the client, before any ping."""
        monkeypatch.setenv("MONGODB_MOCK_PASSWORD", "secret")
        config = {
            "host": "mongodb.example.invalid",
            "port": default_port("mongo"),
            "name": "testdb",
            "collection": "testcoll",
            "auth": {
                "source": "admin",
                "username": "user",
                "password_env": "MONGODB_MOCK_PASSWORD",
            },
            "tls": {"ca_bundle": "/etc/ssl/certs/missing-site-ca.pem"},
        }

        with patch("pymongo.MongoClient", side_effect=raised):
            with pytest.raises(ConnectorUnavailableError, match=r"tls\.ca_bundle") as exc_info:
                await MongoDBArchiverConnector().connect(config)

        assert exc_info.value.__cause__ is raised
        assert DEPLOY_HINT not in str(exc_info.value)

    @pytest.mark.asyncio
    async def test_a_missing_file_without_a_ca_bundle_is_not_blamed_on_one(self, monkeypatch):
        monkeypatch.setenv("MONGODB_MOCK_PASSWORD", "secret")
        config = {
            "host": "mongodb.example.invalid",
            "port": default_port("mongo"),
            "name": "testdb",
            "collection": "testcoll",
            "auth": {
                "source": "admin",
                "username": "user",
                "password_env": "MONGODB_MOCK_PASSWORD",
            },
        }

        with patch("pymongo.MongoClient", side_effect=FileNotFoundError(2, "missing")):
            with pytest.raises(
                ConnectorUnavailableError, match="MongoDB connection failed"
            ) as exc_info:
                await MongoDBArchiverConnector().connect(config)

        assert "tls.ca_bundle" not in str(exc_info.value)

    @pytest.mark.asyncio
    async def test_a_bearer_token_is_refused_by_name(self, monkeypatch):
        """The store authenticates a user and a password; a token has nowhere to go."""
        monkeypatch.setenv("MONGODB_MOCK_TOKEN", "secret")

        with pytest.raises(ValueError, match="not a bearer token") as exc_info:
            await MongoDBArchiverConnector().connect(
                {
                    "host": "mongodb.example.invalid",
                    "port": default_port("mongo"),
                    "name": "testdb",
                    "collection": "testcoll",
                    "auth": {"source": "admin", "token_env": "MONGODB_MOCK_TOKEN"},
                }
            )

        assert "archiver.settings.auth" in str(exc_info.value)

    @pytest.mark.asyncio
    async def test_a_missing_port_is_refused_rather_than_guessed(self, monkeypatch):
        """No layout to derive from here, so a missing port is an authoring error.

        ``osprey-connectors`` is a separate wheel with no dependency on
        ``osprey``, so it cannot compute the ``mongo`` slot of the deployment's
        block. Guessing a number would dial a port that, on a host running two
        deployments, belongs to the other one's archive.
        """
        monkeypatch.setenv("MONGODB_MOCK_PASSWORD", "secret")
        monkeypatch.delenv("OSPREY_ARCHIVER_MONGODB_PORT", raising=False)
        connector = MongoDBArchiverConnector()

        with pytest.raises(ValueError, match="port is required for MongoDB archiver"):
            await connector.connect(
                {
                    "host": "mongodb.example.invalid",
                    "name": "testdb",
                    "collection": "testcoll",
                    "auth": {
                        "source": "admin",
                        "username": "user",
                        "password_env": "MONGODB_MOCK_PASSWORD",
                    },
                }
            )

    @pytest.mark.asyncio
    async def test_the_environment_port_alone_satisfies_the_requirement(self, monkeypatch):
        """A container is given its address entirely through the environment."""
        monkeypatch.setenv("MONGODB_MOCK_PASSWORD", "secret")
        monkeypatch.setenv("OSPREY_ARCHIVER_MONGODB_HOST", "archiver-mongodb")
        monkeypatch.setenv("OSPREY_ARCHIVER_MONGODB_PORT", "27017")
        connector = MongoDBArchiverConnector()

        with patch("pymongo.MongoClient") as mock_client_cls:
            await connector.connect(
                {
                    "name": "testdb",
                    "collection": "testcoll",
                    "auth": {
                        "source": "admin",
                        "username": "user",
                        "password_env": "MONGODB_MOCK_PASSWORD",
                    },
                }
            )

        assert mock_client_cls.call_args.kwargs["port"] == 27017

    @pytest.mark.asyncio
    async def test_disconnect_swallows_close_error_and_clears_state(self):
        """A failing client.close() is logged, not raised, and state is still cleared."""
        connector = self._erroring_connector()
        connector._client = MagicMock()
        connector._client.close.side_effect = RuntimeError("socket already closed")

        await connector.disconnect()

        assert connector._client is None
        assert connector._collection is None
        assert connector._connected is False

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("raised", "expected", "match"),
        [
            (TimeoutError("slow server"), TimeoutError, "MongoDB query timed out after 10s"),
            (
                ConnectionError("connection reset"),
                ConnectorUnavailableError,
                "Network connectivity issue with MongoDB",
            ),
            (ValueError("bad document"), ValueError, "Error retrieving data from MongoDB"),
            (TypeError("bad document"), ValueError, "Error retrieving data from MongoDB"),
            # The helper's connector never ran connect(), so the pymongo types are
            # unbound and ``_connection_error_types()`` is an empty tuple; an empty
            # tuple in an ``except`` clause must simply not match, not blow up.
            pytest.param(
                RuntimeError("cursor lost"),
                ValueError,
                "Error retrieving data from MongoDB",
                id="unbound_pymongo_types",
            ),
        ],
    )
    async def test_get_data_failures_map_per_exception_type(self, raised, expected, match):
        """Each get_data()-time failure re-raises as the documented type and message."""
        connector = self._erroring_connector(find=raised)

        with pytest.raises(expected, match=match) as exc_info:
            await connector.get_data(
                channels=["BEAM:CURRENT"],
                start_date=datetime(2024, 1, 1, tzinfo=UTC),
                end_date=datetime(2024, 1, 2, tzinfo=UTC),
            )

        assert isinstance(exc_info.value.__cause__, type(raised))

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("bound", "start", "end"),
        [
            ("start_date", "2024-01-01", datetime(2024, 1, 2)),
            ("end_date", datetime(2024, 1, 1), "2024-01-02"),
        ],
        ids=["start", "end"],
    )
    async def test_non_datetime_bound_is_rejected(self, bound, start, end):
        """get_data raises TypeError naming whichever bound is not a datetime."""
        connector = self._erroring_connector()

        with pytest.raises(TypeError, match=f"{bound} must be a datetime object"):
            await connector.get_data(channels=["BEAM:CURRENT"], start_date=start, end_date=end)

        connector._collection.find.assert_not_called()

    @pytest.mark.skipif(
        not hasattr(ArchiverConnector, "store_extent"),
        reason="installed osprey-connectors reports a failed read as not archived",
    )
    @pytest.mark.asyncio
    async def test_availability_query_errors_degrade_to_unknown(self):
        """get_metadata()/check_availability() report unknown (None) instead of raising."""
        connector = self._erroring_connector(
            find_one=RuntimeError("cursor lost"),
            count_documents=RuntimeError("cursor lost"),
        )

        metadata = await connector.get_metadata("BEAM:CURRENT")
        assert isinstance(metadata, ArchiverMetadata)
        assert metadata.channel == "BEAM:CURRENT"
        assert metadata.is_archived is None
        # An unreadable store reports no coverage rather than inventing one.
        assert metadata.archival_start is None
        assert metadata.archival_end is None

        availability = await connector.check_availability(["BEAM:CURRENT", "BEAM:LIFETIME"])
        assert availability == {"BEAM:CURRENT": None, "BEAM:LIFETIME": None}

    @pytest.mark.asyncio
    async def test_get_data_pymongo_connection_loss_maps_to_connector_unavailable(self):
        """A pymongo connection-class failure mid-query is the connector being unavailable.

        The supervisor rebuilds an unavailable archiver connector, so mapping
        this to the generic ValueError would leave a dead client cached and
        every later archiver call failing until the server restarted.
        """
        pymongo_errors = pytest.importorskip("pymongo.errors")
        # ServerSelectionTimeoutError -> AutoReconnect -> ConnectionFailure: the
        # deepest subclass, so this proves the whole family is covered.
        lost = pymongo_errors.ServerSelectionTimeoutError("no replica set members available")

        connector = self._erroring_connector(find=lost)
        connector._ConnectionFailure = pymongo_errors.ConnectionFailure

        with pytest.raises(
            ConnectorUnavailableError, match="Lost connection to MongoDB"
        ) as exc_info:
            await connector.get_data(
                channels=["BEAM:CURRENT"],
                start_date=datetime(2024, 1, 1, tzinfo=UTC),
                end_date=datetime(2024, 1, 2, tzinfo=UTC),
            )

        assert exc_info.value.__cause__ is lost

    @pytest.mark.asyncio
    async def test_a_lost_connection_makes_the_supervisor_drop_the_archiver(self):
        """The mapping is only useful if the MCP supervisor drops the connector for it.

        This is the half a per-connector unit test cannot see: ``get_data``
        raising ConnectorUnavailableError and the supervisor that owns the
        archiver dropping it are two separate pieces, and the recovery is the
        claim that spans them. Wiring the real connector's failure through the
        real supervised handle and the real handler is what pins it.
        """
        from fastmcp.exceptions import ToolError

        from osprey.mcp_server.control_system import server_context
        from osprey.mcp_server.control_system.error_handling import connector_error_handler

        pymongo_errors = pytest.importorskip("pymongo.errors")
        connector = self._erroring_connector(find=pymongo_errors.AutoReconnect("primary stepped"))
        connector._ConnectionFailure = pymongo_errors.ConnectionFailure
        connector.disconnect = AsyncMock()

        context = server_context.ControlSystemContext()
        context._config = server_context.MCPServerConfig(raw={})
        context._connectors["archiver"] = server_context.ConnectorEntry(
            config={}, instance=connector, connector_type="archiver"
        )

        with pytest.raises(ToolError) as raised:
            async with connector_error_handler("archiver_read", connector_name="archiver"):
                archiver = await context.archiver()
                await archiver.get_data(
                    channels=["BEAM:CURRENT"],
                    start_date=datetime(2024, 1, 1, tzinfo=UTC),
                    end_date=datetime(2024, 1, 2, tzinfo=UTC),
                )

        envelope = json.loads(str(raised.value))
        assert envelope["error_type"] == "connection_error"
        assert [r["action"] for r in envelope["details"]["recovery"]] == ["connector_dropped"]
        connector.disconnect.assert_awaited_once()
        assert context._connectors["archiver"].instance is None


class TestHonestMetadataWithoutDocker:
    """``get_metadata`` reports the coverage the store actually holds."""

    @staticmethod
    def _connector_with_extent(oldest, newest):
        """A connected connector whose find_one returns the given boundary docs."""
        connector = MongoDBArchiverConnector()
        connector._connected = True
        connector._collection = MagicMock()
        calls = []

        def _find_one(query, projection, sort):  # noqa: ARG001 - stands in for the collection's find_one, whose caller names sort
            calls.append(sort)
            if oldest is None:
                return None
            return oldest if sort == [("date", 1)] else newest

        connector._collection.find_one = _find_one
        return connector, calls

    @pytest.mark.asyncio
    async def test_reports_the_oldest_and_newest_stored_sample(self):
        """archival_start/end come from the store, not from a declared window."""
        first = datetime(2025, 6, 1, 12, 0, tzinfo=UTC)
        last = datetime(2025, 7, 1, 12, 0, tzinfo=UTC)
        connector, calls = self._connector_with_extent({"date": first}, {"date": last})

        metadata = await connector.get_metadata("BEAM:CURRENT")

        assert metadata.is_archived is True
        assert metadata.archival_start == first
        assert metadata.archival_end == last
        # Ascending then descending: the two ends of the {date: 1} index.
        assert calls == [[("date", 1)], [("date", -1)]]

    @pytest.mark.asyncio
    async def test_unstored_pv_reports_no_coverage(self):
        """A PV with no documents is not archived and claims no coverage window.

        The mock archiver's habit of reporting archival_start=2000 for anything
        asked of it is precisely the fiction this replaces.
        """
        connector, calls = self._connector_with_extent(None, None)

        metadata = await connector.get_metadata("NOT:STORED")

        assert metadata.is_archived is False
        assert metadata.archival_start is None
        assert metadata.archival_end is None
        # No second lookup once the first comes back empty.
        assert calls == [[("date", 1)]]


class TestInNetworkAddressOverride:
    """The config block is the host-side truth; the environment is the
    per-container translation, and it wins.

    Both halves matter. A container handed the host-side address dials its own
    loopback and reaches nothing; a host process handed a compose alias dials a
    name that does not resolve. One config, two vantage points, and the
    environment is what says which one this process is at.
    """

    @staticmethod
    def _config(**overrides):
        config = {
            "host": "localhost",
            "port": 27017,
            "name": "testdb",
            "collection": "testcoll",
            "auth": {
                "source": "admin",
                "username": "user",
                "password_env": "MONGODB_MOCK_PASSWORD",
            },
        }
        config.update(overrides)
        return config

    def test_no_environment_means_no_override(self, monkeypatch):
        monkeypatch.delenv(HOST_OVERRIDE_ENV, raising=False)
        monkeypatch.delenv(PORT_OVERRIDE_ENV, raising=False)

        assert address_overrides() == (None, None)

    @pytest.mark.parametrize(
        ("host", "port", "expected"),
        [
            pytest.param(
                "archiver-mongodb",
                "27017",
                ("archiver-mongodb", 27017),
                id="read-as-host-and-typed-port",
            ),
            # A compose file that renders an empty value must not point the reader
            # at the empty string — it must leave the configured value alone.
            pytest.param("   ", "  ", (None, None), id="whitespace-is-unset-not-an-address"),
        ],
    )
    def test_the_environment_is_read_as_host_and_typed_port(
        self, monkeypatch, host, port, expected
    ):
        monkeypatch.setenv(HOST_OVERRIDE_ENV, host)
        monkeypatch.setenv(PORT_OVERRIDE_ENV, port)

        assert address_overrides() == expected

    def test_the_halves_are_independent(self, monkeypatch):
        monkeypatch.setenv(HOST_OVERRIDE_ENV, "archiver-mongodb")
        monkeypatch.delenv(PORT_OVERRIDE_ENV, raising=False)

        assert address_overrides() == ("archiver-mongodb", None)

    def test_a_port_that_is_not_a_port_is_refused_not_ignored(self, monkeypatch):
        """Falling back to the host-side port would send a container to an
        address nothing serves, for a reason nobody is looking at."""
        monkeypatch.setenv(PORT_OVERRIDE_ENV, "27017a")

        with pytest.raises(ValueError, match=PORT_OVERRIDE_ENV):
            address_overrides()

    @pytest.mark.asyncio
    async def test_the_connector_dials_the_override_over_its_config(self, monkeypatch):
        """The end this exists for: the worker's `archiver_read` reaches the
        store by its network alias while config.yml still says localhost."""
        monkeypatch.setenv("MONGODB_MOCK_PASSWORD", "secret")
        monkeypatch.setenv(HOST_OVERRIDE_ENV, "archiver-mongodb")
        monkeypatch.setenv(PORT_OVERRIDE_ENV, "27017")

        connector = MongoDBArchiverConnector()
        with patch("pymongo.MongoClient") as mock_client_cls:
            await connector.connect(self._config(host="localhost", port=27117))

        kwargs = mock_client_cls.call_args.kwargs
        assert kwargs["host"] == "archiver-mongodb"
        assert kwargs["port"] == 27017

    @pytest.mark.asyncio
    async def test_the_connector_keeps_its_config_when_no_override_is_set(self, monkeypatch):
        """The host-side path, which is every agent running outside a container."""
        monkeypatch.setenv("MONGODB_MOCK_PASSWORD", "secret")
        monkeypatch.delenv(HOST_OVERRIDE_ENV, raising=False)
        monkeypatch.delenv(PORT_OVERRIDE_ENV, raising=False)

        connector = MongoDBArchiverConnector()
        with patch("pymongo.MongoClient") as mock_client_cls:
            await connector.connect(self._config(host="facility-mongo.example.org", port=27117))

        kwargs = mock_client_cls.call_args.kwargs
        assert kwargs["host"] == "facility-mongo.example.org"
        assert kwargs["port"] == 27117

    @pytest.mark.asyncio
    async def test_an_environment_only_address_is_a_legitimate_one(self, monkeypatch):
        """The required-ness check is about having an address, not about where
        it came from."""
        monkeypatch.setenv("MONGODB_MOCK_PASSWORD", "secret")
        monkeypatch.setenv(HOST_OVERRIDE_ENV, "archiver-mongodb")
        config = self._config()
        del config["host"]

        connector = MongoDBArchiverConnector()
        with patch("pymongo.MongoClient") as mock_client_cls:
            await connector.connect(config)

        assert mock_client_cls.call_args.kwargs["host"] == "archiver-mongodb"

    def test_the_recorder_reads_this_same_contract(self):
        """Two consumers, one reader — so they cannot come to disagree about
        what an empty value means or how the port is typed."""
        from osprey.services.archiver_recorder import config as recorder_config

        assert recorder_config.address_overrides is address_overrides


# ---------------------------------------------------------------------------
# Waveform channels
# ---------------------------------------------------------------------------

#: A pulsed-supply trace channel, as the demo facility names it.
WAVEFORM_CHANNEL = "SR:SEK:WAVEFORM"
WAVEFORM_T0 = datetime(2024, 1, 1, 6, 0, 0, tzinfo=UTC)
WAVEFORM_EXPIRES = datetime(2030, 1, 1, tzinfo=UTC)


def _sek_documents(count: int, spacing: timedelta = timedelta(milliseconds=100)):
    """``count`` archived SEK traces, built the way every writer builds them."""
    from osprey_connectors.simulation.archive import waveform_document
    from osprey_connectors.simulation.pulse import trace

    documents = []
    for i in range(count):
        date = WAVEFORM_T0 + i * spacing
        values = trace(WAVEFORM_CHANNEL, date.timestamp(), driver=2.5, enable=True)
        assert values.shape == (500,)
        documents.append(
            waveform_document(WAVEFORM_CHANNEL, date, values, expire_at=WAVEFORM_EXPIRES)
        )
    return documents


class _StubStore:
    """An in-memory stand-in for one pymongo collection.

    ``find`` and ``find_one`` honour the ``$exists`` field test and the date
    sort, which is all the connector asks of a store; ``raises`` makes every
    method fail the way a dropped connection does.
    """

    def __init__(self, documents=(), raises: BaseException | None = None):
        self.documents = list(documents)
        self.raises = raises
        self.calls: list[str] = []

    def _matching(self, query):
        self.calls.append("read")
        if self.raises is not None:
            raise self.raises
        fields = [next(iter(clause)) for clause in query.get("$or", [])]
        fields += [key for key in query if key not in ("$or", "date")]
        return [doc for doc in self.documents if any(field in doc for field in fields)]

    def find(self, query, projection):  # noqa: ARG002 - the stub ignores projection
        matching = self._matching(query)

        class _Cursor:
            def sort(self, key, direction):
                return iter(sorted(matching, key=lambda doc: doc[key], reverse=direction < 0))

        return _Cursor()

    def find_one(self, query, projection, sort):  # noqa: ARG002 - the stub ignores projection
        matching = sorted(self._matching(query), key=lambda doc: doc["date"])
        if not matching:
            return None
        return matching[0] if sort == [("date", 1)] else matching[-1]

    def count_documents(self, query, limit):
        return min(len(self._matching(query)), limit)


def _waveform_connector(scalars=(), waveforms=(), waveform_raises=None):
    """A connected connector reading the two stub stores."""
    connector = MongoDBArchiverConnector()
    connector._connected = True
    connector._collection = _StubStore(scalars)
    connector._waveforms = _StubStore(waveforms, raises=waveform_raises)
    connector._timeout = 10
    return connector


def _scalar_documents():
    """Hourly scalar snapshots of one numeric channel."""
    return [{"date": WAVEFORM_T0 + timedelta(hours=h), "BEAM:CURRENT": 100.0 + h} for h in range(4)]


class TestWaveformReadWithoutDocker:
    """The waveform contract of ``get_data``, ``get_metadata`` and ``check_availability``."""

    @pytest.mark.asyncio
    async def test_raw_returns_each_stored_trace_as_a_float_list(self):
        documents = _sek_documents(3)
        connector = _waveform_connector(waveforms=documents)

        df = await connector.get_data(
            channels=[WAVEFORM_CHANNEL],
            start_date=WAVEFORM_T0 - timedelta(minutes=1),
            end_date=WAVEFORM_T0 + timedelta(minutes=1),
        )

        assert list(df["channel"]) == [WAVEFORM_CHANNEL] * 3
        for sample, document in zip(df["value"], documents, strict=True):
            assert isinstance(sample, list)
            assert len(sample) == 500
            assert all(type(x) is float for x in sample)
            assert sample == document[field_name(WAVEFORM_CHANNEL)]

    @pytest.mark.asyncio
    @pytest.mark.parametrize("precision_ms", [0, 1000, 60_000])
    async def test_raw_is_unbinned_whatever_precision_ms(self, precision_ms):
        """Ten traces 100 ms apart are all returned, at their own instants."""
        documents = _sek_documents(10)
        connector = _waveform_connector(waveforms=documents)

        df = await connector.get_data(
            channels=[WAVEFORM_CHANNEL],
            start_date=WAVEFORM_T0,
            end_date=WAVEFORM_T0 + timedelta(seconds=5),
            precision_ms=precision_ms,
        )

        assert len(df) == 10
        expected = [pd.Timestamp(doc["date"]) for doc in documents]
        assert list(df["timestamp"]) == expected

    @pytest.mark.asyncio
    @pytest.mark.parametrize("processing", ["mean", "min", "max", "median", "std", "count"])
    async def test_non_raw_on_a_waveform_channel_is_refused(self, processing):
        connector = _waveform_connector(waveforms=_sek_documents(3))

        with pytest.raises(ValueError, match=r"waveform.*processing='raw'") as excinfo:
            await connector.get_data(
                channels=[WAVEFORM_CHANNEL],
                start_date=WAVEFORM_T0,
                end_date=WAVEFORM_T0 + timedelta(minutes=1),
                processing=processing,
            )
        assert WAVEFORM_CHANNEL in str(excinfo.value)

    @pytest.mark.asyncio
    async def test_non_raw_is_refused_even_with_no_trace_in_the_window(self):
        """A waveform channel is a waveform channel outside its stored range too."""
        connector = _waveform_connector(waveforms=_sek_documents(3))

        with pytest.raises(ValueError, match="waveform"):
            await connector.get_data(
                channels=[WAVEFORM_CHANNEL],
                start_date=WAVEFORM_T0 + timedelta(days=10),
                end_date=WAVEFORM_T0 + timedelta(days=11),
                processing="mean",
            )

    @pytest.mark.asyncio
    async def test_non_raw_on_a_scalar_channel_still_works(self):
        connector = _waveform_connector(scalars=_scalar_documents(), waveforms=_sek_documents(3))

        df = await connector.get_data(
            channels=["BEAM:CURRENT"],
            start_date=WAVEFORM_T0,
            end_date=WAVEFORM_T0 + timedelta(hours=4),
            precision_ms=7_200_000,
            processing="mean",
        )

        assert list(df["value"]) == [100.5, 102.5]

    @pytest.mark.asyncio
    async def test_scalar_and_waveform_channels_in_one_request(self):
        connector = _waveform_connector(scalars=_scalar_documents(), waveforms=_sek_documents(2))

        df = await connector.get_data(
            channels=["BEAM:CURRENT", WAVEFORM_CHANNEL],
            start_date=WAVEFORM_T0,
            end_date=WAVEFORM_T0 + timedelta(hours=4),
        )

        scalar = df[df["channel"] == "BEAM:CURRENT"]["value"]
        waveform = df[df["channel"] == WAVEFORM_CHANNEL]["value"]
        assert list(scalar) == [100.0, 101.0, 102.0, 103.0]
        assert [len(sample) for sample in waveform] == [500, 500]

    @pytest.mark.asyncio
    async def test_a_waveform_only_channel_is_available(self):
        connector = _waveform_connector(scalars=_scalar_documents(), waveforms=_sek_documents(1))

        availability = await connector.check_availability(
            ["BEAM:CURRENT", WAVEFORM_CHANNEL, "NOT:STORED"]
        )

        assert availability == {
            "BEAM:CURRENT": True,
            WAVEFORM_CHANNEL: True,
            "NOT:STORED": False,
        }

    @pytest.mark.asyncio
    async def test_a_waveform_only_channel_reports_its_stored_extent(self):
        documents = _sek_documents(4, spacing=timedelta(minutes=10))
        connector = _waveform_connector(scalars=_scalar_documents(), waveforms=documents)

        metadata = await connector.get_metadata(WAVEFORM_CHANNEL)

        assert metadata.is_archived is True
        assert metadata.archival_start == documents[0]["date"]
        assert metadata.archival_end == documents[-1]["date"]

    @pytest.mark.asyncio
    async def test_the_extent_spans_both_collections(self):
        """A channel held in both stores reports the union of its coverage."""
        early = {"date": WAVEFORM_T0 - timedelta(days=1), WAVEFORM_CHANNEL: [0.0, 1.0]}
        documents = _sek_documents(2, spacing=timedelta(hours=1))
        connector = _waveform_connector(scalars=[early], waveforms=documents)

        metadata = await connector.get_metadata(WAVEFORM_CHANNEL)

        assert metadata.archival_start == early["date"]
        assert metadata.archival_end == documents[-1]["date"]

    @pytest.mark.skipif(
        not hasattr(ArchiverConnector, "store_extent"),
        reason="installed osprey-connectors reports a failed read as not archived",
    )
    @pytest.mark.asyncio
    async def test_an_interrupted_read_reports_unknown_not_an_error(self):
        pymongo_errors = pytest.importorskip("pymongo.errors")
        lost = pymongo_errors.AutoReconnect("connection reset")
        connector = _waveform_connector(waveforms=_sek_documents(1), waveform_raises=lost)

        availability = await connector.check_availability([WAVEFORM_CHANNEL])
        metadata = await connector.get_metadata(WAVEFORM_CHANNEL)

        assert availability == {WAVEFORM_CHANNEL: None}
        assert metadata.is_archived is None
        assert metadata.archival_start is None
        assert metadata.archival_end is None

    @pytest.mark.asyncio
    async def test_a_connector_without_a_waveform_handle_reads_scalars_only(self):
        connector = _waveform_connector(scalars=_scalar_documents())
        connector._waveforms = None

        df = await connector.get_data(
            channels=["BEAM:CURRENT"],
            start_date=WAVEFORM_T0,
            end_date=WAVEFORM_T0 + timedelta(hours=4),
            processing="max",
            precision_ms=3_600_000 * 4,
        )

        assert list(df["value"]) == [103.0]
        assert await connector.check_availability([WAVEFORM_CHANNEL]) == {WAVEFORM_CHANNEL: False}

    @pytest.mark.asyncio
    async def test_disconnect_drops_the_waveform_handle(self):
        connector = _waveform_connector(waveforms=_sek_documents(1))

        await connector.disconnect()

        assert connector._waveforms is None


class TestWaveformReadAgainstMongo:
    """The waveform sibling collection, read through a real store."""

    @pytest.fixture
    def waveform_store(self, mongodb_container, mongodb_test_data):  # noqa: ARG002 - seeds the scalars
        from osprey_connectors.simulation.archive import _prepare_collection, waveform_collection

        client, scalars = _test_collection(mongodb_container)
        waveforms = scalars.database[waveform_collection(scalars.name)]
        waveforms.delete_many({})
        _prepare_collection(scalars, waveforms=waveforms)
        documents = _sek_documents(5)
        waveforms.insert_many([dict(doc) for doc in documents])
        try:
            yield documents
        finally:
            waveforms.drop()
            client.close()

    @pytest.mark.asyncio
    async def test_raw_reads_the_sek_traces(self, mongodb_config, waveform_store):
        connector = MongoDBArchiverConnector()
        await connector.connect(mongodb_config)
        try:
            df = await connector.get_data(
                channels=[WAVEFORM_CHANNEL],
                start_date=WAVEFORM_T0,
                end_date=WAVEFORM_T0 + timedelta(minutes=1),
                precision_ms=60_000,
            )
        finally:
            await connector.disconnect()

        assert len(df) == len(waveform_store)
        for sample, document in zip(df["value"], waveform_store, strict=True):
            assert isinstance(sample, list)
            assert len(sample) == 500
            assert all(type(x) is float for x in sample)
            assert sample == document[field_name(WAVEFORM_CHANNEL)]

    @pytest.mark.asyncio
    async def test_availability_metadata_and_processing(self, mongodb_config, waveform_store):
        connector = MongoDBArchiverConnector()
        await connector.connect(mongodb_config)
        try:
            availability = await connector.check_availability([WAVEFORM_CHANNEL, "BEAM:CURRENT"])
            metadata = await connector.get_metadata(WAVEFORM_CHANNEL)
            with pytest.raises(ValueError, match="waveform"):
                await connector.get_data(
                    channels=[WAVEFORM_CHANNEL],
                    start_date=WAVEFORM_T0,
                    end_date=WAVEFORM_T0 + timedelta(minutes=1),
                    processing="mean",
                )
            scalar = await connector.get_data(
                channels=["BEAM:CURRENT"],
                start_date=datetime(2024, 1, 1, tzinfo=UTC),
                end_date=datetime(2024, 1, 1, 4, tzinfo=UTC),
                precision_ms=3_600_000,
                processing="mean",
            )
        finally:
            await connector.disconnect()

        assert availability == {WAVEFORM_CHANNEL: True, "BEAM:CURRENT": True}
        assert metadata.is_archived is True
        assert pd.Timestamp(metadata.archival_start).tz_localize(None) == pd.Timestamp(
            waveform_store[0]["date"]
        ).tz_localize(None)
        assert len(scalar) > 0


class _MemoryStore:
    """An in-memory collection answering the reads ``store_extent`` and metadata make."""

    def __init__(self, documents, *, fail: bool = False):
        self._documents = list(documents)
        self._fail = fail

    def _check(self):
        if self._fail:
            raise RuntimeError("store down")

    def find_one(self, query, _projection=None, sort=None):
        self._check()
        rows = [d for d in self._documents if self._matches(d, query)]
        if sort:
            key, direction = sort[0]
            rows.sort(key=lambda d: d[key], reverse=direction < 0)
        return rows[0] if rows else None

    def find(self, query, _projection=None):
        self._check()
        return [d for d in self._documents if self._matches(d, query)]

    def count_documents(self, query, **_options):
        self._check()
        return sum(1 for d in self._documents if self._matches(d, query))

    @staticmethod
    def _matches(document, query):
        for key, condition in query.items():
            if isinstance(condition, dict) and "$exists" in condition:
                if (key in document) != condition["$exists"]:
                    return False
            elif document.get(key) != condition:
                return False
        return True


def _memory_connector(scalars, waveforms=(), *, fail=False):
    connector = MongoDBArchiverConnector()
    connector._connected = True
    connector._collection = _MemoryStore(scalars, fail=fail)
    connector._waveforms = _MemoryStore(waveforms, fail=fail)
    connector._timeout = 10
    return connector


@pytest.mark.skipif(
    not hasattr(ArchiverConnector, "store_extent"),
    reason="installed osprey-connectors predates ArchiverConnector.store_extent",
)
class TestStoreExtentWithoutDocker:
    """``store_extent`` answers the store's channels and its sample span."""

    @pytest.mark.asyncio
    async def test_a_two_tier_store_answers_every_channel_and_its_span(self):
        base = datetime(2026, 1, 1, tzinfo=UTC)
        coarse = [
            {"_id": n, "date": base + timedelta(minutes=n), "SR:A": 1.0, "OLD:ONLY": 3.0}
            for n in range(0, 60, 10)
        ]
        dense = [
            {
                "_id": 100 + n,
                "date": base + timedelta(minutes=60, seconds=10 * n),
                "SR:A": 1.0,
                field_name("REC.RBV"): 2.0,
                "expireAt": base,
            }
            for n in range(6)
        ]
        traces = [
            {"date": base + timedelta(minutes=30), field_name("SR:WAVE"): [1.0, 2.0]},
            {"date": base + timedelta(minutes=50), field_name("SR:WAVE"): [1.0, 2.0]},
            {"date": base + timedelta(minutes=50), field_name("SR:TRACE.X"): [3.0]},
        ]
        connector = _memory_connector(coarse + dense, traces)

        extent = await connector.store_extent()

        # The newest documents name the channels: one dropped since is not listed.
        assert extent.channels == frozenset({"SR:A", "REC.RBV", "SR:WAVE", "SR:TRACE.X"})
        assert extent.oldest == base
        assert extent.newest == base + timedelta(minutes=60, seconds=50)
        assert extent.reason is None

    @pytest.mark.asyncio
    async def test_a_failing_store_answers_unknown_with_a_reason(self):
        connector = _memory_connector([], fail=True)

        extent = await connector.store_extent()

        assert extent.channels is None
        assert extent.oldest is None and extent.newest is None
        assert "could not be read" in extent.reason

    @pytest.mark.asyncio
    async def test_an_empty_store_holds_no_channels(self):
        extent = await _memory_connector([]).store_extent()

        assert extent.channels == frozenset()
        assert extent.newest is None

    @pytest.mark.asyncio
    async def test_a_failed_read_is_unknown_not_unarchived(self):
        connector = _memory_connector([], fail=True)

        metadata = await connector.get_metadata("SR:A")
        availability = await connector.check_availability(["SR:A", "SR:B"])

        assert metadata.is_archived is None
        assert "could not be read" in metadata.description
        assert availability == {"SR:A": None, "SR:B": None}

    @pytest.mark.asyncio
    async def test_a_failed_read_never_answers_the_exception_text(self):
        connector = _memory_connector([])
        leak = ConnectionError("cannot reach mongodb://reader:secret@archive.example:27017")

        class Leaking:
            def find_one(self, *_args, **_kwargs):
                raise leak

            find = find_one

        connector._collection = connector._waveforms = Leaking()

        metadata = await connector.get_metadata("SR:A")
        extent = await connector.store_extent()

        assert metadata.description == "the MongoDB archive could not be read: ConnectionError"
        assert extent.reason == "the MongoDB archive could not be read: ConnectionError"


# ---------------------------------------------------------------------------
# Waveforms the archive stores as block means
# ---------------------------------------------------------------------------

IMAGE_CHANNEL = "CAM:image"


def _image_documents(count: int, *, limit: int | None = 6, start: int = 0):
    """``count`` archived frames of [3, 5], reduced to ``limit`` elements or whole."""
    import numpy as np

    from osprey_connectors.simulation.archive import SeedKnobs, waveform_document

    knobs = SeedKnobs(waveform_max_elements=limit or 15, waveform_oversize="downsample")
    stored = knobs.stored_waveform(IMAGE_CHANNEL, [3, 5])
    return [
        waveform_document(
            IMAGE_CHANNEL,
            WAVEFORM_T0 + timedelta(minutes=start + i),
            np.arange(15, dtype=np.uint16) + i,
            expire_at=WAVEFORM_EXPIRES,
            stored=stored,
        )
        for i in range(count)
    ]


class TestReducedWaveformRead:
    """A read reports the stored shape and the reduction, never the channel's shape."""

    WINDOW = {
        "start_date": WAVEFORM_T0 - timedelta(minutes=1),
        "end_date": WAVEFORM_T0 + timedelta(hours=1),
    }

    @pytest.mark.asyncio
    async def test_the_frame_states_the_reduction_of_a_reduced_channel(self):
        connector = _waveform_connector(waveforms=_image_documents(2) + _sek_documents(2))

        df = await connector.get_data(channels=[IMAGE_CHANNEL, WAVEFORM_CHANNEL], **self.WINDOW)

        assert df.attrs["waveform_reductions"] == {
            IMAGE_CHANNEL: {
                "shape": [3, 5],
                "stored_shape": [2, 3],
                "factors": [2, 2],
                "values": "mean",
            }
        }
        traces = list(df[df["channel"] == IMAGE_CHANNEL]["value"])
        assert traces == [
            [3.0, 5.0, 6.5, 10.5, 12.5, 14.0],
            [4.0, 6.0, 7.5, 11.5, 13.5, 15.0],
        ]

    @pytest.mark.asyncio
    async def test_a_read_of_whole_traces_states_no_reduction(self):
        connector = _waveform_connector(
            scalars=_scalar_documents(), waveforms=_image_documents(2, limit=None)
        )

        df = await connector.get_data(channels=[IMAGE_CHANNEL, "BEAM:CURRENT"], **self.WINDOW)

        assert df.attrs["waveform_reductions"] == {}
        assert [len(v) for v in df[df["channel"] == IMAGE_CHANNEL]["value"]] == [15, 15]

    @pytest.mark.asyncio
    async def test_a_window_holding_one_channel_under_two_reductions_is_refused(self):
        documents = _image_documents(2) + _image_documents(2, limit=None, start=10)
        connector = _waveform_connector(waveforms=documents)

        with pytest.raises(ValueError, match="more than one reduction") as excinfo:
            await connector.get_data(channels=[IMAGE_CHANNEL], **self.WINDOW)

        assert IMAGE_CHANNEL in str(excinfo.value)

    @pytest.mark.asyncio
    async def test_the_reduction_is_asked_of_the_waveform_store_only(self):
        connector = _waveform_connector(scalars=_scalar_documents(), waveforms=_image_documents(1))
        asked: dict[str, dict] = {}
        for name, store in (
            ("scalars", connector._collection),
            ("waveforms", connector._waveforms),
        ):
            find = store.find

            def recording(query, projection, _name=name, _find=find):
                asked[_name] = dict(projection)
                return _find(query, projection)

            store.find = recording

        await connector.get_data(channels=[IMAGE_CHANNEL, "BEAM:CURRENT"], **self.WINDOW)

        assert asked["waveforms"]["reduction"] == 1
        assert "reduction" not in asked["scalars"]
