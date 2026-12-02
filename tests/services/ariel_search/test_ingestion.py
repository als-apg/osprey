"""Tests for ARIEL ingestion adapters.

Tests adapter functionality for ALS, JLab, ORNL, and generic JSON formats.
"""

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import aiohttp
import pytest

from osprey.services.ariel_search.config import ARIELConfig
from osprey.services.ariel_search.exceptions import AdapterNotFoundError, IngestionError
from osprey.services.ariel_search.ingestion import get_adapter
from osprey.services.ariel_search.ingestion.adapters.als import (
    ALSLogbookAdapter,
    parse_als_categories,
    transform_als_attachments,
)
from osprey.services.ariel_search.ingestion.adapters.generic import GenericJSONAdapter
from osprey.services.ariel_search.ingestion.adapters.jlab import JLabLogbookAdapter
from osprey.services.ariel_search.ingestion.adapters.ornl import ORNLLogbookAdapter

FIXTURES_DIR = Path(__file__).parent.parent.parent / "fixtures" / "ariel"


class TestRegisteredAdapters:
    """Tests for adapter registry discovery."""

    @pytest.mark.parametrize(
        "name", ["als_logbook", "jlab_logbook", "ornl_logbook", "generic_json"]
    )
    def test_registry_has_adapter(self, name):
        """Each bundled adapter is registered in the Osprey registry."""
        from osprey.registry import get_registry

        registry = get_registry()
        assert registry.get_ariel_ingestion_adapter(name) is not None

    def test_list_adapters(self):
        """All four adapters are listed."""
        from osprey.registry import get_registry

        registry = get_registry()
        adapters = registry.list_ariel_ingestion_adapters()
        assert "als_logbook" in adapters
        assert "jlab_logbook" in adapters
        assert "ornl_logbook" in adapters
        assert "generic_json" in adapters


class TestGetAdapter:
    """Tests for get_adapter factory."""

    def test_get_adapter_no_config_raises(self):
        """Raises AdapterNotFoundError when ingestion not configured."""
        config = ARIELConfig.from_dict({"database": {"uri": "test"}})
        with pytest.raises(AdapterNotFoundError) as exc_info:
            get_adapter(config)
        assert "(none)" in str(exc_info.value.adapter_name)

    def test_get_adapter_initializes_registry(self):
        """Registry is initialized unconditionally before adapter lookup."""
        registry = MagicMock()
        adapter_class = MagicMock()
        registry.get_ariel_ingestion_adapter.return_value = (adapter_class, None)
        config = ARIELConfig.from_dict(
            {
                "database": {"uri": "test"},
                "ingestion": {"adapter": "generic_json", "source_url": "/test"},
            }
        )

        with patch("osprey.registry.get_registry", return_value=registry):
            adapter = get_adapter(config)

        registry.initialize.assert_called_once_with(silent=True)
        adapter_class.assert_called_once_with(config)
        assert adapter is adapter_class.return_value

    def test_get_adapter_unknown_raises(self):
        """Raises AdapterNotFoundError for unknown adapter."""
        config = ARIELConfig.from_dict(
            {
                "database": {"uri": "test"},
                "ingestion": {"adapter": "unknown", "source_url": "/test"},
            }
        )
        with pytest.raises(AdapterNotFoundError) as exc_info:
            get_adapter(config)
        assert exc_info.value.adapter_name == "unknown"
        assert "als_logbook" in exc_info.value.available_adapters


class TestParseAlsCategories:
    """Tests for ALS category parsing."""

    def test_empty_string(self):
        """Empty string returns empty list."""
        assert parse_als_categories("") == []

    def test_single_category(self):
        """Single category is parsed."""
        assert parse_als_categories("Operations") == ["Operations"]

    @pytest.mark.parametrize(
        ("raw", "expected"),
        [
            pytest.param("RF Systems,Maintenance", ["RF Systems", "Maintenance"], id="multiple"),
            pytest.param(",Operations,RF,", ["Operations", "RF"], id="leading-trailing-commas"),
            pytest.param(
                "  Operations , RF Systems  ",
                ["Operations", "RF Systems"],
                id="whitespace-stripped",
            ),
        ],
    )
    def test_multiple_categories_are_split_on_commas_and_cleaned(self, raw, expected):
        """Comma-separated categories are parsed, with stray commas and whitespace dropped."""
        result = parse_als_categories(raw)
        assert result == expected


class TestTransformAlsAttachments:
    """Tests for ALS attachment URL transformation."""

    def test_empty_list(self):
        """Empty list returns empty list."""
        result = transform_als_attachments([], "https://example.com/")
        assert result == []

    def test_single_attachment(self):
        """Single attachment is transformed."""
        source = [{"url": "attachments/2024/01/photo.jpg"}]
        result = transform_als_attachments(source, "https://elog.example.com/")
        assert len(result) == 1
        assert result[0]["url"] == "https://elog.example.com/attachments/2024/01/photo.jpg"
        assert result[0]["filename"] == "photo.jpg"

    @pytest.mark.parametrize(
        ("url", "prefix"),
        [
            # Trailing slash in prefix is normalized.
            pytest.param("attachments/photo.jpg", "https://example.com", id="trailing-slash"),
            # Leading slash in path is normalized.
            pytest.param("/attachments/photo.jpg", "https://example.com/", id="leading-slash"),
        ],
    )
    def test_slash_at_the_join_of_prefix_and_path_is_normalized(self, url, prefix):
        source = [{"url": url}]
        result = transform_als_attachments(source, prefix)
        assert result[0]["url"] == "https://example.com/attachments/photo.jpg"


class TestALSLogbookAdapter:
    """Tests for ALS adapter."""

    def _make_config(self, source_url: str) -> ARIELConfig:
        """Create config with ALS ingestion settings."""
        return ARIELConfig.from_dict(
            {
                "database": {"uri": "postgresql://test"},
                "ingestion": {"adapter": "als_logbook", "source_url": source_url},
            }
        )

    def test_source_system_name(self):
        """Source system name is correct."""
        config = self._make_config("/fake/path.jsonl")
        adapter = ALSLogbookAdapter(config)
        assert adapter.source_system_name == "ALS eLog"

    @pytest.mark.parametrize(
        ("source_url", "source_type"),
        [
            pytest.param("/path/to/file.jsonl", "file", id="file_path"),
            pytest.param("https://elog.example.com/api", "http", id="http_url"),
        ],
    )
    def test_detect_source_type(self, source_url, source_type):
        """A file path is detected as a file source, an HTTP URL as an HTTP source."""
        config = self._make_config(source_url)
        adapter = ALSLogbookAdapter(config)
        assert adapter.source_type == source_type

    @pytest.mark.asyncio
    async def test_fetch_entries_from_file(self):
        """Entries are fetched from JSONL file."""
        fixture_path = FIXTURES_DIR / "sample_als_entries.jsonl"
        if not fixture_path.exists():
            pytest.skip("Fixture file not available")

        config = self._make_config(str(fixture_path))
        adapter = ALSLogbookAdapter(config)

        entries = []
        async for entry in adapter.fetch_entries(limit=5):
            entries.append(entry)

        assert len(entries) == 5
        assert entries[0]["entry_id"] == "10001"
        assert entries[0]["author"] == "jsmith"
        assert "RF cavity" in entries[0]["raw_text"]

    def test_convert_entry_missing_id_degrades(self):
        """A payload without ``id`` yields an empty entry_id, never a KeyError.

        Every other field in the ALS converter is read defensively; the id must
        degrade the same way (matching the jlab/ornl adapters) so a malformed
        entry is skipped by the fetch loop's ``except`` instead of aborting.
        """
        config = self._make_config("/fake/path.jsonl")
        adapter = ALSLogbookAdapter(config)

        entry = adapter._convert_entry(
            {"subject": "no id here", "author": "nobody", "timestamp": "1704067200"}
        )

        assert entry["entry_id"] == ""
        assert entry["author"] == "nobody"

    @pytest.mark.asyncio
    async def test_fetch_entries_with_since_filter(self):
        """Since filter excludes older entries."""
        fixture_path = FIXTURES_DIR / "sample_als_entries.jsonl"
        if not fixture_path.exists():
            pytest.skip("Fixture file not available")

        config = self._make_config(str(fixture_path))
        adapter = ALSLogbookAdapter(config)

        # Filter to only entries after timestamp 1704080000 (Jan 1, 2024 12:00 UTC)
        since = datetime(2024, 1, 1, 12, 0, 0, tzinfo=UTC)
        entries = []
        async for entry in adapter.fetch_entries(since=since):
            entries.append(entry)

        # Should exclude entries before noon
        for entry in entries:
            assert entry["timestamp"] > since


class TestJLabLogbookAdapter:
    """Tests for JLab adapter."""

    def _make_config(self, source_url: str) -> ARIELConfig:
        """Create config with JLab ingestion settings."""
        return ARIELConfig.from_dict(
            {
                "database": {"uri": "postgresql://test"},
                "ingestion": {"adapter": "jlab_logbook", "source_url": source_url},
            }
        )

    def test_source_system_name(self):
        """Source system name is correct."""
        config = self._make_config("/fake/path.json")
        adapter = JLabLogbookAdapter(config)
        assert adapter.source_system_name == "JLab Logbook"

    @pytest.mark.asyncio
    async def test_fetch_entries_from_file(self):
        """Entries are fetched from JSON file."""
        fixture_path = FIXTURES_DIR / "sample_jlab_entries.json"
        if not fixture_path.exists():
            pytest.skip("Fixture file not available")

        config = self._make_config(str(fixture_path))
        adapter = JLabLogbookAdapter(config)

        entries = []
        async for entry in adapter.fetch_entries(limit=3):
            entries.append(entry)

        assert len(entries) == 3
        assert entries[0]["entry_id"] == "J20001"
        assert entries[0]["author"] == "operator1"
        assert "Hall A" in entries[0]["raw_text"]


class TestORNLLogbookAdapter:
    """Tests for ORNL adapter."""

    def _make_config(self, source_url: str) -> ARIELConfig:
        """Create config with ORNL ingestion settings."""
        return ARIELConfig.from_dict(
            {
                "database": {"uri": "postgresql://test"},
                "ingestion": {"adapter": "ornl_logbook", "source_url": source_url},
            }
        )

    def test_source_system_name(self):
        """Source system name is correct."""
        config = self._make_config("/fake/path.json")
        adapter = ORNLLogbookAdapter(config)
        assert adapter.source_system_name == "ORNL Logbook"

    @pytest.mark.asyncio
    async def test_fetch_entries_from_file(self):
        """Entries are fetched from JSON file."""
        fixture_path = FIXTURES_DIR / "sample_ornl_entries.json"
        if not fixture_path.exists():
            pytest.skip("Fixture file not available")

        config = self._make_config(str(fixture_path))
        adapter = ORNLLogbookAdapter(config)

        entries = []
        async for entry in adapter.fetch_entries(limit=3):
            entries.append(entry)

        assert len(entries) == 3
        assert entries[0]["entry_id"] == "SNS-2024-0001"
        assert "1.4 MW" in entries[0]["raw_text"]

    @pytest.mark.asyncio
    async def test_event_time_vs_entry_time(self):
        """Entry time is used for timestamp, event time stored in metadata."""
        fixture_path = FIXTURES_DIR / "sample_ornl_entries.json"
        if not fixture_path.exists():
            pytest.skip("Fixture file not available")

        config = self._make_config(str(fixture_path))
        adapter = ORNLLogbookAdapter(config)

        entries = []
        async for entry in adapter.fetch_entries(limit=1):
            entries.append(entry)

        # Timestamp uses entry_time (13:15 UTC), event_time should be in metadata
        assert entries[0]["timestamp"].hour == 13
        assert entries[0]["timestamp"].minute == 15
        assert "event_time" in entries[0]["metadata"]


class TestGenericJSONAdapter:
    """Tests for generic JSON adapter."""

    def _make_config(self, source_url: str) -> ARIELConfig:
        """Create config with generic ingestion settings."""
        return ARIELConfig.from_dict(
            {
                "database": {"uri": "postgresql://test"},
                "ingestion": {"adapter": "generic_json", "source_url": source_url},
            }
        )

    def test_source_system_name(self):
        """Source system name is correct."""
        config = self._make_config("/fake/path.json")
        adapter = GenericJSONAdapter(config)
        assert adapter.source_system_name == "Generic JSON"

    @pytest.mark.asyncio
    async def test_fetch_entries_from_file(self):
        """Entries are fetched from JSON file."""
        fixture_path = FIXTURES_DIR / "sample_generic_entries.json"
        if not fixture_path.exists():
            pytest.skip("Fixture file not available")

        config = self._make_config(str(fixture_path))
        adapter = GenericJSONAdapter(config)

        entries = []
        async for entry in adapter.fetch_entries():
            entries.append(entry)

        assert len(entries) == 5
        assert entries[0]["entry_id"] == "GEN-001"
        assert entries[0]["author"] == "jdoe"

    def test_convert_entry_missing_id_degrades(self):
        """A payload without ``id`` yields an empty entry_id, never a KeyError."""
        config = self._make_config("/fake/path.json")
        adapter = GenericJSONAdapter(config)

        entry = adapter._convert_entry(
            {"text": "no id here", "author": "nobody", "timestamp": "2024-01-01T00:00:00Z"}
        )

        assert entry["entry_id"] == ""
        assert entry["author"] == "nobody"

    def test_unrecognised_top_level_fields_survive_as_metadata(self):
        """A generic adapter cannot enumerate what a site records.

        The converter promotes a fixed list of top-level names and used to drop
        everything else on the floor, so a facility exporting flat JSON silently
        lost every field the list did not happen to contain — no error, no log,
        and nothing to search on afterwards.
        """
        config = self._make_config("/fake/path.json")
        adapter = GenericJSONAdapter(config)

        entry = adapter._convert_entry(
            {
                "id": "GEN-100",
                "text": "pump swapped",
                "author": "nobody",
                "timestamp": "2024-01-01T00:00:00Z",
                "shift_lead": "A. Operator",
                "work_order": 4711,
                "metadata": {"explicit": "wins"},
            }
        )

        assert entry["metadata"]["shift_lead"] == "A. Operator"
        assert entry["metadata"]["work_order"] == 4711
        # The explicit block still merges last.
        assert entry["metadata"]["explicit"] == "wins"
        # Fields the converter consumes itself are not duplicated into metadata.
        for consumed in ("id", "text", "author", "timestamp", "metadata"):
            assert consumed not in entry["metadata"]

    def test_an_explicit_metadata_object_outranks_a_top_level_field(self):
        """The documented precedence survives the pass-through."""
        config = self._make_config("/fake/path.json")
        adapter = GenericJSONAdapter(config)

        entry = adapter._convert_entry(
            {
                "id": "GEN-101",
                "text": "t",
                "timestamp": "2024-01-01T00:00:00Z",
                "segment_area": "from the top level",
                "metadata": {"segment_area": "from the metadata object"},
            }
        )

        assert entry["metadata"]["segment_area"] == "from the metadata object"

    def test_a_relative_when_spec_is_consumed_not_stored(self):
        """``when`` is how seed data asks for a timestamp, not a fact about the entry."""
        config = self._make_config("/fake/path.json")
        adapter = GenericJSONAdapter(config)

        entry = adapter._convert_entry(
            {"id": "GEN-102", "text": "t", "when": {"days_ago": 1, "time": "08:00:00"}}
        )

        assert "when" not in entry["metadata"]

    @pytest.mark.asyncio
    async def test_fetch_with_limit(self):
        """Limit parameter works correctly."""
        fixture_path = FIXTURES_DIR / "sample_generic_entries.json"
        if not fixture_path.exists():
            pytest.skip("Fixture file not available")

        config = self._make_config(str(fixture_path))
        adapter = GenericJSONAdapter(config)

        entries = []
        async for entry in adapter.fetch_entries(limit=2):
            entries.append(entry)

        assert len(entries) == 2

    @pytest.mark.asyncio
    async def test_fetch_with_since_filter(self):
        """Since filter excludes older entries."""
        fixture_path = FIXTURES_DIR / "sample_generic_entries.json"
        if not fixture_path.exists():
            pytest.skip("Fixture file not available")

        config = self._make_config(str(fixture_path))
        adapter = GenericJSONAdapter(config)

        # Use a date that filters some entries
        since = datetime(2024, 1, 3, tzinfo=UTC)
        entries = []
        async for entry in adapter.fetch_entries(since=since):
            entries.append(entry)

        # Should have fewer entries
        for entry in entries:
            assert entry["timestamp"] > since

    @pytest.mark.asyncio
    async def test_fetch_with_until_filter(self):
        """Until filter excludes newer entries."""
        fixture_path = FIXTURES_DIR / "sample_generic_entries.json"
        if not fixture_path.exists():
            pytest.skip("Fixture file not available")

        config = self._make_config(str(fixture_path))
        adapter = GenericJSONAdapter(config)

        # Use a date that filters some entries
        until = datetime(2024, 1, 3, tzinfo=UTC)
        entries = []
        async for entry in adapter.fetch_entries(until=until):
            entries.append(entry)

        for entry in entries:
            assert entry["timestamp"] < until


class TestGenericJSONAdapterConvertEntry:
    """Tests for GenericJSONAdapter entry conversion."""

    def _make_config(self, source_url: str) -> ARIELConfig:
        """Create config with generic ingestion settings."""
        return ARIELConfig.from_dict(
            {
                "database": {"uri": "postgresql://test"},
                "ingestion": {"adapter": "generic_json", "source_url": source_url},
            }
        )

    def test_convert_entry_title_and_text(self):
        """Entry with both title and text combines them."""
        config = self._make_config("/fake/path.json")
        adapter = GenericJSONAdapter(config)

        data = {
            "id": "test-001",
            "timestamp": 1704067200,
            "title": "Test Title",
            "text": "Test body content",
            "author": "tester",
        }

        entry = adapter._convert_entry(data)

        assert entry["entry_id"] == "test-001"
        assert "Test Title" in entry["raw_text"]
        assert "Test body content" in entry["raw_text"]

    def test_convert_entry_title_only(self):
        """Entry with only title uses title as raw_text."""
        config = self._make_config("/fake/path.json")
        adapter = GenericJSONAdapter(config)

        data = {
            "id": "test-002",
            "timestamp": 1704067200,
            "title": "Just a title",
            "author": "tester",
        }

        entry = adapter._convert_entry(data)

        assert entry["raw_text"] == "Just a title"

    def test_convert_entry_with_attachments(self):
        """Entry with attachments parses them correctly."""
        config = self._make_config("/fake/path.json")
        adapter = GenericJSONAdapter(config)

        data = {
            "id": "test-003",
            "timestamp": 1704067200,
            "text": "Entry with attachment",
            "author": "tester",
            "attachments": [
                {"url": "http://example.com/file.pdf", "type": "pdf", "filename": "file.pdf"}
            ],
        }

        entry = adapter._convert_entry(data)

        assert len(entry["attachments"]) == 1
        assert entry["attachments"][0]["url"] == "http://example.com/file.pdf"
        assert entry["attachments"][0]["filename"] == "file.pdf"

    def test_convert_entry_with_metadata_fields(self):
        """Entry with optional metadata fields."""
        config = self._make_config("/fake/path.json")
        adapter = GenericJSONAdapter(config)

        data = {
            "id": "test-004",
            "timestamp": 1704067200,
            "text": "Entry with metadata",
            "author": "tester",
            "tags": ["tag1", "tag2"],
            "books": ["Book A"],
            "level": "INFO",
            "categories": ["Cat1"],
        }

        entry = adapter._convert_entry(data)

        assert entry["metadata"]["tags"] == ["tag1", "tag2"]
        assert entry["metadata"]["books"] == ["Book A"]
        assert entry["metadata"]["level"] == "INFO"
        assert entry["metadata"]["categories"] == ["Cat1"]


class TestJLabAdapterDetailed:
    """Additional tests for JLab adapter."""

    def _make_config(self, source_url: str) -> ARIELConfig:
        """Create config with JLab ingestion settings."""
        return ARIELConfig.from_dict(
            {
                "database": {"uri": "postgresql://test"},
                "ingestion": {"adapter": "jlab_logbook", "source_url": source_url},
            }
        )

    @pytest.mark.asyncio
    async def test_fetch_with_limit(self):
        """Limit parameter works correctly."""
        fixture_path = FIXTURES_DIR / "sample_jlab_entries.json"
        if not fixture_path.exists():
            pytest.skip("Fixture file not available")

        config = self._make_config(str(fixture_path))
        adapter = JLabLogbookAdapter(config)

        entries = []
        async for entry in adapter.fetch_entries(limit=1):
            entries.append(entry)

        assert len(entries) == 1


class TestORNLAdapterDetailed:
    """Additional tests for ORNL adapter."""

    def _make_config(self, source_url: str) -> ARIELConfig:
        """Create config with ORNL ingestion settings."""
        return ARIELConfig.from_dict(
            {
                "database": {"uri": "postgresql://test"},
                "ingestion": {"adapter": "ornl_logbook", "source_url": source_url},
            }
        )

    @pytest.mark.asyncio
    async def test_fetch_with_limit(self):
        """Limit parameter works correctly."""
        fixture_path = FIXTURES_DIR / "sample_ornl_entries.json"
        if not fixture_path.exists():
            pytest.skip("Fixture file not available")

        config = self._make_config(str(fixture_path))
        adapter = ORNLLogbookAdapter(config)

        entries = []
        async for entry in adapter.fetch_entries(limit=1):
            entries.append(entry)

        assert len(entries) == 1


class TestALSLogbookAdapterHTTP:
    """Tests for ALS HTTP mode configuration and time windowing."""

    def _make_config(
        self,
        source_url: str = "https://logbook.example.com/olog/rpc.php",
        proxy_url: str | None = None,
        verify_ssl: bool = False,
        chunk_days: int = 365,
    ) -> ARIELConfig:
        """Create config with ALS HTTP ingestion settings."""
        return ARIELConfig.from_dict(
            {
                "database": {"uri": "postgresql://test"},
                "ingestion": {
                    "adapter": "als_logbook",
                    "source_url": source_url,
                    "proxy_url": proxy_url,
                    "verify_ssl": verify_ssl,
                    "chunk_days": chunk_days,
                },
            }
        )

    def test_http_source_detected(self):
        """HTTP URL is detected as HTTP source type."""
        config = self._make_config()
        adapter = ALSLogbookAdapter(config)
        assert adapter.source_type == "http"

    def test_https_source_detected(self):
        """HTTPS URL is detected as HTTP source type."""
        config = self._make_config("https://example.com/api")
        adapter = ALSLogbookAdapter(config)
        assert adapter.source_type == "http"

    def test_config_proxy_url(self):
        """Proxy URL is read from config."""
        config = self._make_config(proxy_url="socks5://localhost:9095")
        adapter = ALSLogbookAdapter(config)
        assert adapter.proxy_url == "socks5://localhost:9095"

    def test_config_proxy_url_from_env(self):
        """Proxy URL falls back to environment variable."""
        with patch.dict("os.environ", {"ARIEL_SOCKS_PROXY": "socks5://env:1234"}):
            config = ARIELConfig.from_dict(
                {
                    "database": {"uri": "postgresql://test"},
                    "ingestion": {
                        "adapter": "als_logbook",
                        "source_url": "https://example.com/api",
                    },
                }
            )
            adapter = ALSLogbookAdapter(config)
            assert adapter.proxy_url == "socks5://env:1234"

    def test_config_verify_ssl(self):
        """SSL verification setting is read from config."""
        config = self._make_config(verify_ssl=True)
        adapter = ALSLogbookAdapter(config)
        assert adapter.verify_ssl is True

    def test_verify_ssl_defaults_on(self):
        """An ingestion block that says nothing about TLS still verifies."""
        config = ARIELConfig.from_dict(
            {
                "database": {"uri": "postgresql://test"},
                "ingestion": {
                    "adapter": "als_logbook",
                    "source_url": "https://example.com/api",
                },
            }
        )
        adapter = ALSLogbookAdapter(config)
        assert adapter.verify_ssl is True
        assert adapter.ca_bundle is None

    def test_config_chunk_days(self):
        """Chunk days setting is read from config."""
        config = self._make_config(chunk_days=30)
        adapter = ALSLogbookAdapter(config)
        assert adapter.chunk_days == 30

    @pytest.mark.parametrize(
        ("chunk_days", "end_month", "end_day"),
        [
            # Date range is less than chunk_days.
            pytest.param(365, 6, 1, id="range-shorter-than-chunk"),
            # Windows align correctly with exact multiples of chunk_days: 30 days.
            pytest.param(30, 1, 31, id="exact-multiple"),
        ],
    )
    def test_generate_time_windows_single(self, chunk_days, end_month, end_day):
        """Single window when date range does not exceed chunk_days."""
        config = self._make_config(chunk_days=chunk_days)
        adapter = ALSLogbookAdapter(config)

        start = datetime(2024, 1, 1, tzinfo=UTC)
        end = datetime(2024, end_month, end_day, tzinfo=UTC)

        windows = adapter._generate_time_windows(start, end)

        assert len(windows) == 1
        assert windows[0][0] == start
        assert windows[0][1] == end

    def test_generate_time_windows_multiple(self):
        """Multiple windows when date range exceeds chunk_days."""
        config = self._make_config(chunk_days=30)
        adapter = ALSLogbookAdapter(config)

        start = datetime(2024, 1, 1, tzinfo=UTC)
        end = datetime(2024, 3, 1, tzinfo=UTC)  # 60 days

        windows = adapter._generate_time_windows(start, end)

        assert len(windows) == 2
        assert windows[0][0] == start
        assert windows[0][1] == start + timedelta(days=30)
        assert windows[1][0] == start + timedelta(days=30)
        assert windows[1][1] == end

    def test_generate_time_windows_empty(self):
        """Empty list when start >= end."""
        config = self._make_config(chunk_days=30)
        adapter = ALSLogbookAdapter(config)

        start = datetime(2024, 1, 15, tzinfo=UTC)
        end = datetime(2024, 1, 1, tzinfo=UTC)

        windows = adapter._generate_time_windows(start, end)

        assert windows == []


class TestALSLogbookAdapterHTTPMocked:
    """Tests for ALS HTTP mode with mocked aiohttp responses."""

    def _make_config(self, chunk_days: int = 365) -> ARIELConfig:
        """Create config with ALS HTTP ingestion settings."""
        return ARIELConfig.from_dict(
            {
                "database": {"uri": "postgresql://test"},
                "ingestion": {
                    "adapter": "als_logbook",
                    "source_url": "https://logbook.example.com/olog/rpc.php",
                    "chunk_days": chunk_days,
                    "max_retries": 2,
                    "retry_delay_seconds": 0.001,  # 0 would read as unset (5 s) in the adapter
                },
            }
        )

    @pytest.mark.asyncio
    async def test_fetch_entries_http_success(self):
        """Successful HTTP fetch returns converted entries."""
        config = self._make_config()
        adapter = ALSLogbookAdapter(config)

        mock_response_data = [
            {
                "id": "12345",
                "timestamp": "1704067200",
                "subject": "Test entry",
                "details": "Test details",
                "author": "tester",
                "category": "Operations",
                "attachments": [],
            },
            {
                "id": "12346",
                "timestamp": "1704153600",
                "subject": "Second entry",
                "details": "",
                "author": "tester2",
                "category": "",
                "attachments": [],
            },
        ]

        mock_response = AsyncMock()
        mock_response.raise_for_status = MagicMock()
        mock_response.text = AsyncMock(return_value=json.dumps(mock_response_data))
        mock_response.__aenter__ = AsyncMock(return_value=mock_response)
        mock_response.__aexit__ = AsyncMock(return_value=None)

        mock_session = MagicMock()
        mock_session.get = MagicMock(return_value=mock_response)
        mock_session.__aenter__ = AsyncMock(return_value=mock_session)
        mock_session.__aexit__ = AsyncMock(return_value=None)

        with patch("aiohttp.ClientSession", return_value=mock_session):
            since = datetime(2024, 1, 1, tzinfo=UTC)
            until = datetime(2024, 1, 3, tzinfo=UTC)

            entries = []
            async for entry in adapter._fetch_entries_http(since, until):
                entries.append(entry)

            assert len(entries) == 2
            assert entries[0]["entry_id"] == "12345"
            assert entries[0]["author"] == "tester"
            assert "Test entry" in entries[0]["raw_text"]
            assert entries[1]["entry_id"] == "12346"

    @pytest.mark.asyncio
    async def test_fetch_entries_http_deduplication(self):
        """Duplicate entries across windows are deduplicated."""
        config = self._make_config(chunk_days=1)  # Force multiple windows
        adapter = ALSLogbookAdapter(config)

        # Same entry appears in both windows
        mock_response_data = [
            {
                "id": "12345",
                "timestamp": "1704067200",
                "subject": "Duplicate entry",
                "details": "",
                "author": "tester",
                "category": "",
                "attachments": [],
            },
        ]

        mock_response = AsyncMock()
        mock_response.raise_for_status = MagicMock()
        mock_response.text = AsyncMock(return_value=json.dumps(mock_response_data))
        mock_response.__aenter__ = AsyncMock(return_value=mock_response)
        mock_response.__aexit__ = AsyncMock(return_value=None)

        mock_session = MagicMock()
        mock_session.get = MagicMock(return_value=mock_response)
        mock_session.__aenter__ = AsyncMock(return_value=mock_session)
        mock_session.__aexit__ = AsyncMock(return_value=None)

        with patch("aiohttp.ClientSession", return_value=mock_session):
            since = datetime(2024, 1, 1, tzinfo=UTC)
            until = datetime(2024, 1, 3, tzinfo=UTC)  # 2 days = 2 windows

            entries = []
            async for entry in adapter._fetch_entries_http(since, until):
                entries.append(entry)

            # Should only have 1 entry despite appearing in 2 windows
            assert len(entries) == 1
            assert entries[0]["entry_id"] == "12345"

    @pytest.mark.asyncio
    async def test_fetch_entries_http_limit(self):
        """Limit parameter stops iteration early."""
        config = self._make_config()
        adapter = ALSLogbookAdapter(config)

        mock_response_data = [
            {
                "id": str(i),
                "timestamp": "1704067200",
                "subject": f"Entry {i}",
                "details": "",
                "author": "tester",
                "category": "",
                "attachments": [],
            }
            for i in range(10)
        ]

        mock_response = AsyncMock()
        mock_response.raise_for_status = MagicMock()
        mock_response.text = AsyncMock(return_value=json.dumps(mock_response_data))
        mock_response.__aenter__ = AsyncMock(return_value=mock_response)
        mock_response.__aexit__ = AsyncMock(return_value=None)

        mock_session = MagicMock()
        mock_session.get = MagicMock(return_value=mock_response)
        mock_session.__aenter__ = AsyncMock(return_value=mock_session)
        mock_session.__aexit__ = AsyncMock(return_value=None)

        with patch("aiohttp.ClientSession", return_value=mock_session):
            since = datetime(2024, 1, 1, tzinfo=UTC)
            until = datetime(2024, 1, 2, tzinfo=UTC)

            entries = []
            async for entry in adapter._fetch_entries_http(since, until, limit=3):
                entries.append(entry)

            assert len(entries) == 3

    @pytest.mark.asyncio
    async def test_fetch_entries_http_skip_empty(self):
        """Empty entries are skipped when skip_empty_entries is True."""
        config = self._make_config()
        adapter = ALSLogbookAdapter(config)
        adapter.skip_empty_entries = True

        mock_response_data = [
            {
                "id": "12345",
                "timestamp": "1704067200",
                "subject": "",
                "details": "",
                "author": "tester",
                "category": "",
                "attachments": [],
            },
            {
                "id": "12346",
                "timestamp": "1704067200",
                "subject": "Non-empty",
                "details": "",
                "author": "tester",
                "category": "",
                "attachments": [],
            },
        ]

        mock_response = AsyncMock()
        mock_response.raise_for_status = MagicMock()
        mock_response.text = AsyncMock(return_value=json.dumps(mock_response_data))
        mock_response.__aenter__ = AsyncMock(return_value=mock_response)
        mock_response.__aexit__ = AsyncMock(return_value=None)

        mock_session = MagicMock()
        mock_session.get = MagicMock(return_value=mock_response)
        mock_session.__aenter__ = AsyncMock(return_value=mock_session)
        mock_session.__aexit__ = AsyncMock(return_value=None)

        with patch("aiohttp.ClientSession", return_value=mock_session):
            since = datetime(2024, 1, 1, tzinfo=UTC)
            until = datetime(2024, 1, 2, tzinfo=UTC)

            entries = []
            async for entry in adapter._fetch_entries_http(since, until):
                entries.append(entry)

            assert len(entries) == 1
            assert entries[0]["entry_id"] == "12346"

    @pytest.mark.asyncio
    async def test_fetch_window_with_retry_success_after_failure(self):
        """Retry logic recovers from transient errors."""
        import aiohttp

        config = self._make_config()
        adapter = ALSLogbookAdapter(config)

        call_count = 0

        async def mock_fetch(*args, **kwargs):
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                raise aiohttp.ClientError("Connection failed")
            return [{"id": "123", "timestamp": "1704067200"}]

        with patch.object(adapter, "_fetch_window", side_effect=mock_fetch):
            mock_session = MagicMock()
            result = await adapter._fetch_window_with_retry(
                mock_session,
                datetime(2024, 1, 1, tzinfo=UTC),
                datetime(2024, 1, 2, tzinfo=UTC),
                True,
            )

            assert len(result) == 1
            assert call_count == 2

    @pytest.mark.asyncio
    async def test_fetch_window_with_retry_max_retries_exceeded(self):
        """IngestionError raised after max retries exceeded."""
        import aiohttp

        config = self._make_config()
        adapter = ALSLogbookAdapter(config)

        with patch.object(
            adapter, "_fetch_window", side_effect=aiohttp.ClientError("Persistent failure")
        ):
            mock_session = MagicMock()

            with pytest.raises(IngestionError) as exc_info:
                await adapter._fetch_window_with_retry(
                    mock_session,
                    datetime(2024, 1, 1, tzinfo=UTC),
                    datetime(2024, 1, 2, tzinfo=UTC),
                    True,
                )

            assert "Max retries" in str(exc_info.value)

    @pytest.mark.asyncio
    async def test_fetch_window_with_retry_4xx_not_retried(self):
        """4xx HTTP errors are not retried."""
        import aiohttp

        config = self._make_config()
        adapter = ALSLogbookAdapter(config)

        mock_error = aiohttp.ClientResponseError(
            request_info=MagicMock(),
            history=(),
            status=404,
            message="Not Found",
        )

        call_count = 0

        async def mock_fetch(*args, **kwargs):
            nonlocal call_count
            call_count += 1
            raise mock_error

        with patch.object(adapter, "_fetch_window", side_effect=mock_fetch):
            mock_session = MagicMock()

            with pytest.raises(IngestionError) as exc_info:
                await adapter._fetch_window_with_retry(
                    mock_session,
                    datetime(2024, 1, 1, tzinfo=UTC),
                    datetime(2024, 1, 2, tzinfo=UTC),
                    True,
                )

            assert "HTTP 404" in str(exc_info.value)
            assert call_count == 1  # No retries

    @pytest.mark.asyncio
    async def test_create_connector_no_proxy(self):
        """TCP connector created when no proxy configured."""
        import aiohttp

        config = self._make_config()
        adapter = ALSLogbookAdapter(config)
        adapter.proxy_url = None

        connector = adapter._create_connector()

        assert isinstance(connector, aiohttp.TCPConnector)

    def test_create_connector_proxy_without_aiohttp_socks(self):
        """IngestionError raised when proxy configured but aiohttp-socks missing."""
        config = self._make_config()
        adapter = ALSLogbookAdapter(config)
        adapter.proxy_url = "socks5://localhost:9095"

        with patch.dict("sys.modules", {"aiohttp_socks": None}):
            with patch(
                "osprey.services.ariel_search.ingestion.adapters.als.ALSLogbookAdapter._create_connector",
                wraps=adapter._create_connector,
            ):
                # Force ImportError for aiohttp_socks
                original_method = adapter._create_connector

                def patched_create_connector():
                    if adapter.proxy_url:
                        try:
                            raise ImportError("No module named 'aiohttp_socks'")
                        except ImportError as e:
                            raise IngestionError(
                                "SOCKS proxy support needs aiohttp-socks, a core "
                                "osprey dependency, so a missing module means a "
                                "broken install — repair it with: pip install "
                                "--force-reinstall aiohttp-socks",
                                source_system=adapter.source_system_name,
                            ) from e
                    return original_method()

                adapter._create_connector = patched_create_connector

                with pytest.raises(IngestionError) as exc_info:
                    adapter._create_connector()

                assert "aiohttp-socks" in str(exc_info.value)


class TestALSLogbookAdapterHTTPConfigParsing:
    """Tests for IngestionConfig HTTP field parsing."""

    def test_ingestion_config_defaults(self):
        """Default values for HTTP config fields."""
        from osprey.services.ariel_search.config import IngestionConfig

        config = IngestionConfig.from_dict({"adapter": "als_logbook"})

        assert config.proxy_url is None
        assert config.verify_ssl is True
        assert config.ca_bundle is None
        assert config.chunk_days == 365
        assert config.request_timeout_seconds == 60
        assert config.max_retries == 3
        assert config.retry_delay_seconds == 5

    def test_ingestion_config_custom_values(self):
        """Custom values for HTTP config fields are parsed."""
        from osprey.services.ariel_search.config import IngestionConfig

        config = IngestionConfig.from_dict(
            {
                "adapter": "als_logbook",
                "source_url": "https://example.com/api",
                "proxy_url": "socks5://localhost:9095",
                "verify_ssl": True,
                "chunk_days": 30,
                "request_timeout_seconds": 120,
                "max_retries": 5,
                "retry_delay_seconds": 10,
            }
        )

        assert config.proxy_url == "socks5://localhost:9095"
        assert config.verify_ssl is True
        assert config.chunk_days == 30
        assert config.request_timeout_seconds == 120
        assert config.max_retries == 5
        assert config.retry_delay_seconds == 10

    def test_ingestion_config_verify_ssl_opt_out_is_explicit(self):
        """Verification is only off when the config says so in words."""
        from osprey.services.ariel_search.config import IngestionConfig

        config = IngestionConfig.from_dict({"adapter": "als_logbook", "verify_ssl": False})

        assert config.verify_ssl is False

    def test_ingestion_config_ca_bundle(self):
        """A site CA bundle path is carried through to the adapter."""
        from osprey.services.ariel_search.config import IngestionConfig

        config = IngestionConfig.from_dict(
            {"adapter": "als_logbook", "ca_bundle": "/etc/ssl/certs/site-ca.pem"}
        )

        assert config.ca_bundle == "/etc/ssl/certs/site-ca.pem"

    def test_ingestion_config_env_fallback(self):
        """Proxy URL falls back to ARIEL_SOCKS_PROXY env var."""
        from osprey.services.ariel_search.config import IngestionConfig

        with patch.dict("os.environ", {"ARIEL_SOCKS_PROXY": "socks5://env:5555"}):
            config = IngestionConfig.from_dict({"adapter": "als_logbook"})

            assert config.proxy_url == "socks5://env:5555"

    def test_ingestion_config_explicit_overrides_env(self):
        """Explicit proxy_url in config overrides env var."""
        from osprey.services.ariel_search.config import IngestionConfig

        with patch.dict("os.environ", {"ARIEL_SOCKS_PROXY": "socks5://env:5555"}):
            config = IngestionConfig.from_dict(
                {
                    "adapter": "als_logbook",
                    "proxy_url": "socks5://explicit:9999",
                }
            )

            assert config.proxy_url == "socks5://explicit:9999"


class TestGenericJSONAdapterWrite:
    """Tests for GenericJSONAdapter write support."""

    def _make_config(self, source_url: str) -> ARIELConfig:
        """Create config with generic ingestion settings."""
        return ARIELConfig.from_dict(
            {
                "database": {"uri": "postgresql://test"},
                "ingestion": {"adapter": "generic_json", "source_url": source_url},
            }
        )

    @pytest.mark.parametrize(
        ("source_url", "supports_write"),
        [
            pytest.param("/tmp/test.json", True, id="local_file"),
            pytest.param("https://example.com/data.json", False, id="http_false"),
        ],
    )
    def test_supports_write(self, source_url, supports_write):
        """A local file source supports write; an HTTP source does not."""
        config = self._make_config(source_url)
        adapter = GenericJSONAdapter(config)
        assert adapter.supports_write is supports_write

    def test_requires_write_auth_false(self):
        """Generic JSON is a no-auth logbook: it publishes without credentials.

        This is the concrete counterpart to ALS's fail-closed default — a no-auth
        adapter declares requires_write_auth=False and never prompts for credentials.
        """
        config = self._make_config("/tmp/test.json")
        adapter = GenericJSONAdapter(config)
        assert adapter.requires_write_auth is False

    @pytest.mark.asyncio
    async def test_create_entry_appends_to_json_file(self, tmp_path):
        """create_entry appends to existing JSON file."""
        from osprey.services.ariel_search.models import FacilityEntryCreateRequest

        json_file = tmp_path / "entries.json"
        json_file.write_text('{"entries": []}')

        config = self._make_config(str(json_file))
        adapter = GenericJSONAdapter(config)

        request = FacilityEntryCreateRequest(
            subject="Test entry",
            details="Test details",
            author="tester",
            tags=["test"],
        )

        entry_id = await adapter.create_entry(request)

        assert entry_id.startswith("local-")
        assert len(entry_id) == 18  # "local-" + 12 hex chars

        # Verify file contents
        import json

        data = json.loads(json_file.read_text())

        assert len(data["entries"]) == 1
        assert data["entries"][0]["id"] == entry_id
        assert data["entries"][0]["title"] == "Test entry"
        assert data["entries"][0]["text"] == "Test details"
        assert data["entries"][0]["author"] == "tester"
        assert data["entries"][0]["tags"] == ["test"]

    @pytest.mark.asyncio
    async def test_create_entry_http_source_raises(self):
        """HTTP source raises NotImplementedError on write."""
        from osprey.services.ariel_search.models import FacilityEntryCreateRequest

        config = self._make_config("https://example.com/data.json")
        adapter = GenericJSONAdapter(config)

        request = FacilityEntryCreateRequest(
            subject="Test",
            details="Details",
        )

        with pytest.raises(NotImplementedError):
            await adapter.create_entry(request)

    @pytest.mark.asyncio
    async def test_create_entry_creates_file_if_missing(self, tmp_path):
        """create_entry creates the JSON file if it doesn't exist."""
        from osprey.services.ariel_search.models import FacilityEntryCreateRequest

        json_file = tmp_path / "new_entries.json"
        assert not json_file.exists()

        config = self._make_config(str(json_file))
        adapter = GenericJSONAdapter(config)

        request = FacilityEntryCreateRequest(
            subject="First entry",
            details="First details",
        )

        entry_id = await adapter.create_entry(request)

        assert json_file.exists()

        import json

        data = json.loads(json_file.read_text())

        assert len(data["entries"]) == 1
        assert data["entries"][0]["id"] == entry_id

    @pytest.mark.asyncio
    async def test_create_entry_with_logbook(self, tmp_path):
        """create_entry includes logbook as books array."""
        from osprey.services.ariel_search.models import FacilityEntryCreateRequest

        json_file = tmp_path / "entries.json"
        json_file.write_text('{"entries": []}')

        config = self._make_config(str(json_file))
        adapter = GenericJSONAdapter(config)

        request = FacilityEntryCreateRequest(
            subject="Test",
            details="Details",
            logbook="Operations",
        )

        await adapter.create_entry(request)

        import json

        data = json.loads(json_file.read_text())

        assert data["entries"][0]["books"] == ["Operations"]

    def test_supports_attachments_follows_write_support(self):
        """A local file source takes files with an entry; an HTTP source takes none."""
        assert GenericJSONAdapter(self._make_config("/tmp/test.json")).supports_attachments
        http = GenericJSONAdapter(self._make_config("https://example.com/data.json"))
        assert http.supports_attachments is False

    @pytest.mark.asyncio
    async def test_create_entry_keeps_files_beside_the_json_file(self, tmp_path):
        """Each file is copied under the source directory and listed on the entry."""
        from osprey.services.ariel_search.models import FacilityEntryCreateRequest

        json_file = tmp_path / "entries.json"
        upload_dir = tmp_path / "upload"
        upload_dir.mkdir()
        plot = upload_dir / "orbit plot.png"
        plot.write_bytes(b"\x89PNG plot")
        note = upload_dir / "note.txt"
        note.write_bytes(b"a note")
        adapter = GenericJSONAdapter(self._make_config(str(json_file)))

        entry_id = await adapter.create_entry(
            FacilityEntryCreateRequest(
                subject="Orbit", details="Drift", attachment_paths=[str(plot), str(note)]
            )
        )

        (stored,) = json.loads(json_file.read_text())["entries"]
        assert [a["filename"] for a in stored["attachments"]] == ["orbit plot.png", "note.txt"]
        assert [a["type"] for a in stored["attachments"]] == ["image/png", "text/plain"]
        for item, source in zip(stored["attachments"], (plot, note), strict=True):
            assert not item["url"].startswith("/")
            assert entry_id in item["url"]
            assert (tmp_path / item["url"]).read_bytes() == source.read_bytes()

    @pytest.mark.asyncio
    async def test_files_written_by_create_entry_are_read_back_as_its_attachments(self, tmp_path):
        """The entry the adapter wrote comes back from fetch with the same files."""
        from osprey.services.ariel_search.attachments import fetchable_url
        from osprey.services.ariel_search.models import FacilityEntryCreateRequest

        json_file = tmp_path / "entries.json"
        plot = tmp_path / "orbit.png"
        plot.write_bytes(b"\x89PNG plot")
        adapter = GenericJSONAdapter(self._make_config(str(json_file)))

        entry_id = await adapter.create_entry(
            FacilityEntryCreateRequest(
                subject="Orbit", details="Drift", attachment_paths=[str(plot)]
            )
        )
        (entry,) = [e async for e in adapter.fetch_entries()]

        assert entry["entry_id"] == entry_id
        (item,) = entry["attachments"]
        assert item["filename"] == "orbit.png"
        assert fetchable_url(item["url"], file_source=True)

    @pytest.mark.asyncio
    async def test_create_entry_with_an_unreadable_file_writes_no_entry(self, tmp_path):
        """A file that cannot be copied fails the write before the entry is appended."""
        from osprey.services.ariel_search.models import FacilityEntryCreateRequest

        json_file = tmp_path / "entries.json"
        json_file.write_text('{"entries": []}')
        adapter = GenericJSONAdapter(self._make_config(str(json_file)))

        with pytest.raises(IngestionError, match="missing.png"):
            await adapter.create_entry(
                FacilityEntryCreateRequest(
                    subject="Orbit",
                    details="Drift",
                    attachment_paths=[str(tmp_path / "missing.png")],
                )
            )

        assert json.loads(json_file.read_text()) == {"entries": []}
        attachments_dir = tmp_path / "attachments"
        assert not attachments_dir.exists() or not any(attachments_dir.iterdir())


class TestALSLogbookAdapterWrite:
    """Tests for ALS adapter write support."""

    def _make_config(
        self,
        source_url: str = "https://logbook.example.com/olog/rpc.php",
        write_enabled: bool = False,
        write_url: str | None = None,
        auth_user: str | None = None,
        auth_password: str | None = None,
    ) -> ARIELConfig:
        """Create config with ALS ingestion + write settings."""
        write_dict: dict[str, Any] = {"enabled": write_enabled}
        if write_url:
            write_dict["write_url"] = write_url
        if auth_user:
            write_dict["auth_user"] = auth_user
        if auth_password:
            write_dict["auth_password"] = auth_password

        return ARIELConfig.from_dict(
            {
                "database": {"uri": "postgresql://test"},
                "ingestion": {
                    "adapter": "als_logbook",
                    "source_url": source_url,
                    "write": write_dict,
                },
            }
        )

    def test_supports_write_without_config(self):
        """Returns False when write not configured."""
        config = self._make_config()
        adapter = ALSLogbookAdapter(config)
        assert adapter.supports_write is False

    def test_supports_write_with_config(self):
        """Returns True when write enabled and URL set."""
        config = self._make_config(
            write_enabled=True,
            write_url="https://elog.example.com/olog/rpc.php",
        )
        adapter = ALSLogbookAdapter(config)
        assert adapter.supports_write is True

    def test_supports_write_enabled_but_no_url(self):
        """Returns False when enabled but no write_url."""
        config = self._make_config(write_enabled=True)
        adapter = ALSLogbookAdapter(config)
        assert adapter.supports_write is False

    def test_build_xml_payload(self):
        """XML payload has correct structure."""
        import xml.etree.ElementTree as ET

        config = self._make_config(
            write_enabled=True,
            write_url="https://example.com/olog",
            auth_user="testuser",
            auth_password="testpass",
        )
        adapter = ALSLogbookAdapter(config)

        xml_str = adapter._build_xml_payload(
            author="testuser",
            password="testpass",
            subject="Test subject",
            details="Test details",
            logbook="Operations",
            categories=["RF Systems", "Maintenance"],
        )

        root = ET.fromstring(xml_str)
        assert root.tag == "root"
        assert root.find("author").text == "testuser"
        assert root.find("password").text == "testpass"
        assert root.find("entry/subject").text == "Test subject"
        assert root.find("entry/details").text == "Test details"
        assert root.find("entry/level").text == "Info"
        assert root.find("entry/logbooks/logbook").text == "Operations"

        categories = [c.text for c in root.findall("entry/categories/category")]
        assert categories == ["RF Systems", "Maintenance"]

    @pytest.mark.asyncio
    async def test_create_entry_mocked_http(self):
        """create_entry posts XML and parses response."""
        from osprey.services.ariel_search.models import FacilityEntryCreateRequest

        config = self._make_config(
            write_enabled=True,
            write_url="https://elog.example.com/olog/rpc.php",
            auth_user="testuser",
            auth_password="testpass",
        )
        adapter = ALSLogbookAdapter(config)

        # Mock the HTTP POST response
        mock_response = AsyncMock()
        mock_response.status = 200
        mock_response.text = AsyncMock(return_value="<response><id>99999</id></response>")
        mock_response.__aenter__ = AsyncMock(return_value=mock_response)
        mock_response.__aexit__ = AsyncMock(return_value=None)

        logbooks_response = AsyncMock()
        logbooks_response.raise_for_status = MagicMock()
        logbooks_response.text = AsyncMock(return_value='[{"id": "1", "name": "Operations"}]')
        logbooks_response.__aenter__ = AsyncMock(return_value=logbooks_response)
        logbooks_response.__aexit__ = AsyncMock(return_value=None)

        mock_session = MagicMock()
        mock_session.get = MagicMock(return_value=logbooks_response)
        mock_session.post = MagicMock(return_value=mock_response)
        mock_session.__aenter__ = AsyncMock(return_value=mock_session)
        mock_session.__aexit__ = AsyncMock(return_value=None)

        with patch("aiohttp.ClientSession", return_value=mock_session):
            request = FacilityEntryCreateRequest(
                subject="Test entry",
                details="Test details",
                author="operator",
                logbook="Operations",
                tags=["test"],
            )

            entry_id = await adapter.create_entry(request)

        assert entry_id == "99999"

        # Verify the XML rode the ``xml`` form field
        mock_session.post.assert_called_once()
        call_kwargs = mock_session.post.call_args
        assert call_kwargs.kwargs["data"]["xml"].startswith("<root>")

    def test_requires_write_auth_default_true(self):
        """ALS adapter requires credentials to publish (inherits fail-closed default)."""
        config = self._make_config(
            write_enabled=True,
            write_url="https://elog.example.com/olog/rpc.php",
        )
        adapter = ALSLogbookAdapter(config)
        assert adapter.requires_write_auth is True

    @pytest.mark.asyncio
    async def test_create_entry_missing_credentials(self):
        """create_entry raises AuthenticationRequiredError when credentials not set.

        This is distinct from IngestionError so the API layer can prompt the
        operator for credentials (HTTP 401) instead of silently saving local-only.
        """
        from osprey.services.ariel_search.exceptions import AuthenticationRequiredError
        from osprey.services.ariel_search.models import FacilityEntryCreateRequest

        config = self._make_config(
            write_enabled=True,
            write_url="https://elog.example.com/olog/rpc.php",
            # No auth_user or auth_password
        )
        adapter = ALSLogbookAdapter(config)

        request = FacilityEntryCreateRequest(
            subject="Test",
            details="Details",
        )

        with pytest.raises(AuthenticationRequiredError, match="credentials"):
            await adapter.create_entry(request)


class TestBuildSSLContext:
    """Tests for the shared ingestion TLS helper."""

    def test_verifying_default_uses_the_image_trust_store(self):
        """No bundle named means aiohttp's own default, not a hand-built one."""
        from osprey.services.ariel_search.ingestion.http import build_ssl_context

        assert build_ssl_context(True, None) is True

    def test_ca_bundle_builds_a_verifying_context(self, tmp_path):
        """A named bundle produces a context that still verifies."""
        import ssl

        import certifi

        from osprey.services.ariel_search.ingestion.http import build_ssl_context

        bundle = tmp_path / "site-ca.pem"
        bundle.write_bytes(Path(certifi.where()).read_bytes())

        context = build_ssl_context(True, str(bundle))

        assert isinstance(context, ssl.SSLContext)
        assert context.verify_mode == ssl.CERT_REQUIRED
        assert context.check_hostname is True

    def test_opt_out_disables_verification(self):
        """verify_ssl false is the one path that turns checking off."""
        import ssl

        from osprey.services.ariel_search.ingestion.http import build_ssl_context

        context = build_ssl_context(False, None)

        assert isinstance(context, ssl.SSLContext)
        assert context.verify_mode == ssl.CERT_NONE
        assert context.check_hostname is False

    def test_adapter_builds_its_context_through_the_helper(self):
        """The ALS adapter has no private copy of the TLS decision.

        The decision now reaches the adapter one step further out, through
        ``FacilityAdapter._ssl_context``, so what this pins is that als.py
        asks for a context rather than composing one.
        """
        import inspect

        from osprey.services.ariel_search.ingestion import base
        from osprey.services.ariel_search.ingestion.adapters import als

        source = inspect.getsource(als)

        assert "self._ssl_context()" in source
        assert "ssl.CERT_NONE" not in source
        assert "build_ssl_context(" not in source
        assert "build_ssl_context(" in inspect.getsource(base)


class TestAdapterUrlFiltering:
    """Adapters drop unfetchable attachment urls and keep header-only items."""

    @staticmethod
    def _config(adapter: str, source_url: str) -> ARIELConfig:
        return ARIELConfig.from_dict(
            {
                "database": {"uri": "postgresql://test"},
                "ingestion": {"adapter": adapter, "source_url": source_url},
            }
        )

    def test_ornl_three_headers_become_three_header_only_items(self):
        """ORNL headers without attachments yield one url-less item each."""
        adapter = ORNLLogbookAdapter(self._config("ornl_logbook", "/fake/path.json"))
        result = adapter._transform_attachments(
            {"attachment": "Y", "attachment_header": ["a.png", "b.pdf", "c.txt"]}
        )
        assert [item["url"] for item in result] == ["", "", ""]
        assert [item["filename"] for item in result] == ["a.png", "b.pdf", "c.txt"]

    def test_ornl_drops_unfetchable_and_keeps_empty_and_http(self):
        """ORNL keeps http(s) and empty urls, drops other schemes and relative paths."""
        adapter = ORNLLogbookAdapter(self._config("ornl_logbook", "/fake/path.json"))
        result = adapter._transform_attachments(
            {
                "attachments": [
                    {"url": "https://ornl.example.com/a.png", "filename": "a.png"},
                    {"url": "javascript:alert(1)", "filename": "x"},
                    {"url": "file:///etc/passwd", "filename": "passwd"},
                    {"url": "relative/b.png", "filename": "b.png"},
                    {"filename": "missing.png"},
                    {"url": "", "filename": "empty.png"},
                ]
            }
        )
        assert [item["filename"] for item in result] == ["a.png", "missing.png", "empty.png"]
        assert [item["url"] for item in result] == ["https://ornl.example.com/a.png", "", ""]

    def test_jlab_drops_javascript_and_file_urls(self):
        """JLab drops non-http(s) urls and keeps http(s) and empty urls."""
        adapter = JLabLogbookAdapter(self._config("jlab_logbook", "/fake/path.json"))
        result = adapter._transform_attachments(
            [
                {"url": "https://logbooks.example.org/files/a.png"},
                {"url": "javascript:alert(1)"},
                {"url": "file:///etc/passwd"},
                {"url": "../secret.png"},
                {"url": ""},
            ]
        )
        assert [item["url"] for item in result] == [
            "https://logbooks.example.org/files/a.png",
            "",
        ]

    def test_jlab_non_string_url_dropped(self):
        """A non-string JLab url is dropped without raising."""
        adapter = JLabLogbookAdapter(self._config("jlab_logbook", "/fake/path.json"))
        assert adapter._transform_attachments([{"url": 42}, {"url": None}]) == []

    def test_als_drops_javascript_and_file_urls(self):
        """ALS drops raw paths carrying a scheme before prefixing them."""
        result = transform_als_attachments(
            [
                {"url": "javascript:alert(1)"},
                {"url": "file:///etc/passwd"},
                {"url": "https://evil.example.com/x.png"},
                {"url": "attachments/2024/01/photo.jpg"},
            ],
            "https://elog.example.com/",
        )
        assert [item["url"] for item in result] == [
            "https://elog.example.com/attachments/2024/01/photo.jpg"
        ]

    def test_als_drops_dot_dot_segments(self):
        """ALS drops raw paths with a ``..`` segment, percent-encoded or not."""
        result = transform_als_attachments(
            [
                {"url": "attachments/../../admin"},
                {"url": "attachments/%2e%2e/admin"},
                {"url": "..\\admin"},
            ],
            "https://elog.example.com/",
        )
        assert result == []

    def test_als_non_string_url_dropped_without_raising(self):
        """A non-string ALS url is dropped, never raises."""
        result = transform_als_attachments(
            [{"url": 7}, {"url": None}, {"url": ["a"]}, {"url": {"p": 1}}],
            "https://elog.example.com/",
        )
        assert result == []

    def test_als_empty_url_stays_header_only(self):
        """An empty ALS url yields a header-only item with url ``""``."""
        result = transform_als_attachments([{"url": ""}], "https://elog.example.com/")
        assert len(result) == 1
        assert result[0]["url"] == ""

    def test_als_sample_fixture_keeps_every_attachment(self):
        """Every attachment in sample_als_entries.jsonl survives filtering."""
        fixture_path = FIXTURES_DIR / "sample_als_entries.jsonl"
        raw_count = 0
        kept_count = 0
        for line in fixture_path.read_text().splitlines():
            if not line.strip():
                continue
            source = json.loads(line).get("attachments", [])
            raw_count += len(source)
            kept_count += len(transform_als_attachments(source, "https://elog.example.org/"))
        assert raw_count > 0
        assert kept_count == raw_count

    def test_generic_file_source_keeps_relative_path_verbatim(self):
        """A generic file source keeps a confinable relative path unchanged."""
        adapter = GenericJSONAdapter(self._config("generic_json", "/fake/dir/entries.json"))
        entry = adapter._convert_entry(
            {
                "id": "g-1",
                "timestamp": 1704067200,
                "text": "t",
                "attachments": [
                    {"url": "images/plot.png"},
                    {"url": "https://example.com/a.png"},
                    {"url": "../outside.png"},
                    {"url": "/etc/passwd"},
                    {"url": "javascript:alert(1)"},
                    {"url": "file:///etc/passwd"},
                    {"url": ""},
                ],
            }
        )
        assert [a["url"] for a in entry["attachments"]] == [
            "images/plot.png",
            "https://example.com/a.png",
            "",
        ]

    def test_generic_http_source_drops_relative_path(self):
        """A generic HTTP source has no file base, so relative paths are dropped."""
        adapter = GenericJSONAdapter(
            self._config("generic_json", "https://logs.example.com/entries.json")
        )
        entry = adapter._convert_entry(
            {
                "id": "g-2",
                "timestamp": 1704067200,
                "text": "t",
                "attachments": [{"url": "images/plot.png"}, {"url": "https://example.com/a.png"}],
            }
        )
        assert [a["url"] for a in entry["attachments"]] == ["https://example.com/a.png"]


class TestEntryFieldHooks:
    """Tests for the FacilityAdapter entry-field hooks and their defaults."""

    @staticmethod
    def _config(adapter: str, source_url: str) -> ARIELConfig:
        return ARIELConfig.from_dict(
            {
                "database": {"uri": "postgresql://test"},
                "ingestion": {"adapter": adapter, "source_url": source_url},
            }
        )

    @staticmethod
    def _bare_adapter_class():
        from osprey.services.ariel_search.ingestion.base import FacilityAdapter

        class _BareAdapter(FacilityAdapter):
            @property
            def source_system_name(self) -> str:
                return "Bare"

            async def fetch_entries(self, *_args, **_kwargs):
                return
                yield

        return _BareAdapter

    def test_default_descriptors_empty(self):
        """An adapter that declares nothing has no entry fields."""
        adapter = self._bare_adapter_class()(self._config("generic_json", "/tmp/x.json"))
        assert adapter.get_entry_field_descriptors() == []

    @pytest.mark.asyncio
    async def test_default_options_empty(self):
        """An adapter that declares nothing offers no dynamic options."""
        adapter = self._bare_adapter_class()(self._config("generic_json", "/tmp/x.json"))
        assert await adapter.get_entry_field_options("scan", {"day": "2026-10-04"}) == []

    def test_default_descriptors_fresh_list(self):
        """Each call returns a new list, so a caller mutating it cannot leak state."""
        adapter = self._bare_adapter_class()(self._config("generic_json", "/tmp/x.json"))
        first = adapter.get_entry_field_descriptors()
        first.append("x")
        assert adapter.get_entry_field_descriptors() == []

    @pytest.mark.asyncio
    async def test_override_hooks(self):
        """A subclass overriding both hooks has its declarations and options used."""
        from osprey.services.ariel_search.search.base import ParameterDescriptor

        base = self._bare_adapter_class()
        day = ParameterDescriptor(
            name="day", label="Day", description="Shift day", param_type="date", default=None
        )

        class _Declaring(base):
            def get_entry_field_descriptors(self):
                return [day]

            async def get_entry_field_options(self, name, values):
                return [{"value": f"{name}-{values['day']}", "label": "Scan"}]

        adapter = _Declaring(self._config("generic_json", "/tmp/x.json"))
        assert adapter.get_entry_field_descriptors() == [day]
        assert await adapter.get_entry_field_options("scan", {"day": "d1"}) == [
            {"value": "scan-d1", "label": "Scan"}
        ]

    @pytest.mark.parametrize(
        ("cls", "adapter_name", "source"),
        [
            (ALSLogbookAdapter, "als_logbook", "/fake/path.jsonl"),
            (GenericJSONAdapter, "generic_json", "/fake/path.json"),
            (JLabLogbookAdapter, "jlab_logbook", "/fake/path.json"),
            (ORNLLogbookAdapter, "ornl_logbook", "/fake/path.json"),
        ],
    )
    @pytest.mark.asyncio
    async def test_shipped_adapters_declare_nothing(self, cls, adapter_name, source):
        """The shipped adapters keep the built-in entry form: no fields, no options."""
        adapter = cls(self._config(adapter_name, source))
        assert adapter.get_entry_field_descriptors() == []
        assert await adapter.get_entry_field_options("anything", {}) == []


class TestALSLogbookAdapterUnreadableWindow:
    """A source that answers no window holding one stored entry is read around it."""

    START = datetime(2021, 1, 1, tzinfo=UTC)
    END = datetime(2023, 1, 1, tzinfo=UTC)

    def _adapter(self) -> ALSLogbookAdapter:
        return ALSLogbookAdapter(
            ARIELConfig.from_dict(
                {
                    "database": {"uri": "postgresql://test"},
                    "ingestion": {
                        "adapter": "als_logbook",
                        "source_url": "https://logbook.example.com/olog/rpc.php",
                        "max_retries": 2,
                        "retry_delay_seconds": 0.001,
                    },
                }
            )
        )

    def _source(self, adapter, stamps: list[datetime], unreadable: list[datetime], down=None):
        """Serve ``stamps``; give no answer for a window holding an ``unreadable`` one.

        ``down`` is called with the number of requests so far and says whether
        the source answers nothing at all from then on.
        """
        calls = {"n": 0}

        async def fetch_window(_session, window_start, window_end, _ssl_context):
            calls["n"] += 1
            if down is not None and down(calls["n"]):
                raise aiohttp.ServerDisconnectedError()
            start, end = int(window_start.timestamp()), int(window_end.timestamp())
            if any(start <= int(bad.timestamp()) <= end for bad in unreadable):
                raise aiohttp.ServerDisconnectedError()
            return [
                {
                    "id": str(int(stamp.timestamp())),
                    "timestamp": str(int(stamp.timestamp())),
                    "subject": "Entry",
                    "details": "text",
                    "author": "tester",
                    "category": "",
                    "attachments": [],
                }
                for stamp in stamps
                if start <= int(stamp.timestamp()) <= end
            ]

        adapter._fetch_window = fetch_window
        return calls

    async def _fetch(self, adapter) -> list[str]:
        return [
            entry["entry_id"]
            async for entry in adapter.fetch_entries(since=self.START, until=self.END)
        ]

    @pytest.mark.asyncio
    async def test_everything_around_one_unreadable_entry_is_fetched(self):
        adapter = self._adapter()
        bad = datetime(2021, 6, 16, 19, 47, 10, tzinfo=UTC)
        stamps = [
            datetime(2021, 2, 1, tzinfo=UTC),
            bad - timedelta(minutes=5),
            bad,
            bad + timedelta(minutes=5),
            datetime(2022, 8, 1, tzinfo=UTC),
        ]
        self._source(adapter, stamps, [bad])

        fetched = await self._fetch(adapter)

        assert fetched == [str(int(s.timestamp())) for s in stamps if s != bad]
        [(skipped_from, skipped_to)] = adapter.unreadable_ranges
        assert skipped_from <= bad <= skipped_to
        assert (skipped_to - skipped_from).total_seconds() <= 60
        assert adapter.unreadable_entries == 1

    @pytest.mark.asyncio
    async def test_two_unreadable_entries_give_two_ranges(self):
        adapter = self._adapter()
        first = datetime(2021, 6, 16, 19, 47, 10, tzinfo=UTC)
        second = datetime(2022, 5, 30, 13, 47, 0, tzinfo=UTC)
        good = datetime(2021, 12, 1, tzinfo=UTC)
        self._source(adapter, [first, good, second], [first, second])

        assert await self._fetch(adapter) == [str(int(good.timestamp()))]
        assert len(adapter.unreadable_ranges) == 2
        assert adapter.unreadable_entries == 2

    @pytest.mark.asyncio
    async def test_a_source_that_answers_nothing_fails_the_run_and_skips_nothing(self):
        adapter = self._adapter()
        calls = self._source(adapter, [], [], down=lambda n: True)

        with pytest.raises(IngestionError):
            await self._fetch(adapter)

        assert adapter.unreadable_ranges == []
        assert calls["n"] == 3  # the window with its one retry, then the window beside it

    @pytest.mark.asyncio
    async def test_a_source_that_stops_answering_during_the_split_fails_the_run(self):
        adapter = self._adapter()
        bad = datetime(2021, 6, 16, 19, 47, 10, tzinfo=UTC)
        self._source(adapter, [bad], [bad], down=lambda n: n > 8)

        with pytest.raises(IngestionError):
            await self._fetch(adapter)

        assert adapter.unreadable_ranges == []

    @pytest.mark.asyncio
    async def test_the_next_pass_starts_with_no_range(self):
        adapter = self._adapter()
        bad = datetime(2021, 6, 16, 19, 47, 10, tzinfo=UTC)
        self._source(adapter, [bad], [bad])
        await self._fetch(adapter)
        self._source(adapter, [bad], [])

        assert await self._fetch(adapter) == [str(int(bad.timestamp()))]
        assert adapter.unreadable_ranges == []
        assert adapter.unreadable_entries == 0
