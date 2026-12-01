"""Tests for the facility knowledge MCP tools: list_concepts, read_concept, search.

Tools are tested by patching the ``_bundle`` singleton in the server module
so that tests run against an in-process OKFBundle backed by a tmp_path fixture
bundle — no live MCP transport needed.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from osprey.deployment.qmd_service import QMDServiceConfig
from osprey.services.qmd import QMDClient, QMDSearchResult
from tests.mcp_server._facility_bundle import install_bundle, write_doc, write_minimal_bundle
from tests.mcp_server.conftest import assert_raises_error, get_tool_fn

# ---------------------------------------------------------------------------
# Bundle fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def fixture_bundle(tmp_path: Path) -> Path:
    """Minimal OKF bundle used across all tool tests."""
    return write_minimal_bundle(tmp_path / "bundle")


class _FakeQMDClient(QMDClient):
    """A configured client that answers every query with canned hits.

    Subclasses the real client so the bundle is driven through the type it
    actually holds; the MCP conversation itself is proven in
    ``tests/services/qmd/test_client.py``.

    Args:
        hits: Results :meth:`query` returns.
    """

    def __init__(self, hits: list[QMDSearchResult]) -> None:
        super().__init__(QMDServiceConfig(port=8180))
        self._hits = hits

    def is_available(self) -> bool:
        """Report the sidecar as up without probing it."""
        return True

    def query(self, *args: object, **kwargs: object) -> list[QMDSearchResult]:
        """Return the canned hits."""
        return self._hits


@pytest.fixture(autouse=True)
def _patch_bundle(fixture_bundle: Path, monkeypatch):
    """Inject the fixture bundle into the server module's ``_bundle`` global."""
    install_bundle(monkeypatch, fixture_bundle)


# ---------------------------------------------------------------------------
# list_concepts
# ---------------------------------------------------------------------------


class TestListConcepts:
    """list_concepts returns the index-level listing without reading doc bodies."""

    @pytest.mark.asyncio
    async def test_returns_concepts_list(self):
        from osprey.mcp_server.facility_knowledge.server import list_concepts

        result = json.loads(await get_tool_fn(list_concepts)())

        assert "concepts" in result
        assert "count" in result
        assert result["count"] == len(result["concepts"])

    @pytest.mark.asyncio
    async def test_includes_expected_concept_ids(self):
        from osprey.mcp_server.facility_knowledge.server import list_concepts

        result = json.loads(await get_tool_fn(list_concepts)())
        ids = {c["concept_id"] for c in result["concepts"]}

        assert "accelerator_overview" in ids
        assert "tables/beam_params" in ids

    @pytest.mark.asyncio
    async def test_each_entry_has_required_fields(self):
        from osprey.mcp_server.facility_knowledge.server import list_concepts

        result = json.loads(await get_tool_fn(list_concepts)())

        for entry in result["concepts"]:
            assert "concept_id" in entry
            assert "title" in entry
            assert "description" in entry

    @pytest.mark.asyncio
    async def test_each_entry_carries_the_concept_url(self):
        from osprey.mcp_server.facility_knowledge.server import list_concepts

        result = json.loads(await get_tool_fn(list_concepts)())
        by_id = {c["concept_id"]: c for c in result["concepts"]}

        for entry in result["concepts"]:
            assert entry["url"] == f"panel/okf#{entry['concept_id']}"
        assert by_id["tables/beam_params"]["url"] == "panel/okf#tables/beam_params"

    @pytest.mark.asyncio
    async def test_a_discovered_id_with_a_space_is_encoded_in_its_url(self, fixture_bundle: Path):
        write_doc(
            fixture_bundle / "procedures" / "orbit correction.md",
            """\
            ---
            type: procedure
            title: Orbit Correction
            description: How the orbit is corrected.
            ---
            Steps for correcting the orbit.
            """,
        )
        from osprey.mcp_server.facility_knowledge.server import list_concepts

        result = json.loads(await get_tool_fn(list_concepts)())
        by_id = {c["concept_id"]: c for c in result["concepts"]}

        assert by_id["procedures/orbit correction"]["url"] == (
            "panel/okf#procedures/orbit%20correction"
        )

    @pytest.mark.asyncio
    async def test_index_md_not_in_results(self):
        """Reserved files must never appear as concepts."""
        from osprey.mcp_server.facility_knowledge.server import list_concepts

        result = json.loads(await get_tool_fn(list_concepts)())
        ids = {c["concept_id"] for c in result["concepts"]}

        assert "index" not in ids

    @pytest.mark.asyncio
    async def test_returns_error_when_bundle_not_initialised(self, monkeypatch):
        import osprey.mcp_server.facility_knowledge.server as srv
        from osprey.mcp_server.facility_knowledge.server import list_concepts

        monkeypatch.setattr(srv, "_bundle", None)

        with assert_raises_error(error_type="server_not_initialised"):
            await get_tool_fn(list_concepts)()


# ---------------------------------------------------------------------------
# read_concept
# ---------------------------------------------------------------------------


class TestReadConcept:
    """read_concept loads a concept document by OKF §2 ID."""

    @pytest.mark.asyncio
    async def test_reads_existing_concept(self):
        from osprey.mcp_server.facility_knowledge.server import read_concept

        result = json.loads(await get_tool_fn(read_concept)(concept_id="accelerator_overview"))

        assert result["concept_id"] == "accelerator_overview"
        assert result["frontmatter"]["type"] == "facility_overview"
        assert "synchrotron" in result["body"]

    @pytest.mark.asyncio
    async def test_reads_nested_concept(self):
        from osprey.mcp_server.facility_knowledge.server import read_concept

        result = json.loads(await get_tool_fn(read_concept)(concept_id="tables/beam_params"))

        assert result["frontmatter"]["title"] == "Beam Parameters"

    @pytest.mark.asyncio
    async def test_carries_the_concept_url(self):
        from osprey.mcp_server.facility_knowledge.server import read_concept

        result = json.loads(await get_tool_fn(read_concept)(concept_id="tables/beam_params"))

        assert result["url"] == "panel/okf#tables/beam_params"

    @pytest.mark.asyncio
    async def test_not_found_returns_error_envelope(self):
        from osprey.mcp_server.facility_knowledge.server import read_concept

        with assert_raises_error(error_type="not_found") as ctx:
            await get_tool_fn(read_concept)(concept_id="no/such/concept")

        assert (
            "no/such/concept" in ctx["envelope"]["error_message"]
            or len(ctx["envelope"]["suggestions"]) > 0
        )

    @pytest.mark.asyncio
    async def test_broken_cross_links_still_load(self, fixture_bundle: Path):
        """A concept with dangling cross-links must load (OKF §6.1 tolerance)."""
        write_doc(
            fixture_bundle / "dangling.md",
            """\
            ---
            type: note
            title: Dangling
            description: Has a broken link.
            ---
            See [missing](/tables/ghost.md) for details.
            """,
        )
        from osprey.mcp_server.facility_knowledge.server import read_concept

        result = json.loads(await get_tool_fn(read_concept)(concept_id="dangling"))

        assert result["frontmatter"]["title"] == "Dangling"
        assert "ghost" in result["body"]

    @pytest.mark.asyncio
    async def test_returns_error_when_bundle_not_initialised(self, monkeypatch):
        import osprey.mcp_server.facility_knowledge.server as srv
        from osprey.mcp_server.facility_knowledge.server import read_concept

        monkeypatch.setattr(srv, "_bundle", None)

        with assert_raises_error(error_type="server_not_initialised"):
            await get_tool_fn(read_concept)(concept_id="accelerator_overview")


# ---------------------------------------------------------------------------
# read_concept images
# ---------------------------------------------------------------------------


def _picture(fmt: str = "PNG") -> bytes:
    """A small real raster image, encoded at test time."""
    import io

    from PIL import Image

    buffer = io.BytesIO()
    Image.new("RGB", (4, 3), (200, 40, 40)).save(buffer, format=fmt)
    return buffer.getvalue()


_SVG = b'<?xml version="1.0"?>\n<svg xmlns="http://www.w3.org/2000/svg" width="4" height="3"/>\n'


def _write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


def _concept(root: Path, concept_id: str, body: str) -> None:
    """Write a concept whose body is *body*, taken verbatim."""
    path = root / f"{concept_id}.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        f"---\ntype: note\ntitle: {concept_id}\ndescription: Images.\n---\n{body}",
        encoding="utf-8",
    )


async def _read(concept_id: str) -> dict:
    from osprey.mcp_server.facility_knowledge.server import read_concept

    return json.loads(await get_tool_fn(read_concept)(concept_id=concept_id))


class TestReadConceptImages:
    """read_concept lists the in-bundle images a concept embeds (C6, decision 10)."""

    @pytest.mark.asyncio
    async def test_two_embedded_images_are_listed(self, fixture_bundle: Path):
        _write_bytes(fixture_bundle / "devices" / "figures" / "orbit.png", _picture("PNG"))
        _write_bytes(fixture_bundle / "shared" / "layout.jpg", _picture("JPEG"))
        _concept(
            fixture_bundle,
            "devices/bpm",
            "Orbit:\n\n![Closed orbit](figures/orbit.png)\n\n"
            "Layout: ![Ring layout](/shared/layout.jpg)\n",
        )

        result = await _read("devices/bpm")

        assert result["images"] == [
            {"path": "devices/figures/orbit.png", "alt": "Closed orbit", "viewable": True},
            {"path": "shared/layout.jpg", "alt": "Ring layout", "viewable": True},
        ]

    @pytest.mark.asyncio
    async def test_concept_without_images_lists_none(self):
        result = await _read("accelerator_overview")

        assert result["images"] == []

    @pytest.mark.asyncio
    async def test_existing_keys_keep_names_order_and_values(self):
        result = await _read("tables/beam_params")

        assert list(result) == ["concept_id", "frontmatter", "body", "url", "images"]
        assert result["concept_id"] == "tables/beam_params"
        assert result["url"] == "panel/okf#tables/beam_params"

    @pytest.mark.asyncio
    async def test_unviewable_images_carry_their_reason(self, fixture_bundle: Path):
        from osprey.services.facility_knowledge.okf.assets import MAX_IMAGE_BYTES

        figures = fixture_bundle / "figures"
        _write_bytes(figures / "diagram.svg", _SVG)
        _write_bytes(figures / "notes.png", b"this is plain text, not a picture\n")
        big = figures / "huge.png"
        _write_bytes(big, _picture("PNG"))
        with big.open("r+b") as handle:
            handle.truncate(MAX_IMAGE_BYTES + 1)
        _write_bytes(fixture_bundle / ".hidden" / "a.png", _picture("PNG"))
        _concept(
            fixture_bundle,
            "gallery",
            "![svg](figures/diagram.svg)\n"
            "![gone](figures/missing.png)\n"
            "![big](figures/huge.png)\n"
            "![text](figures/notes.png)\n"
            "![dot](.hidden/a.png)\n",
        )

        result = await _read("gallery")

        assert result["images"] == [
            {"path": "figures/diagram.svg", "alt": "svg", "viewable": False, "reason": "svg"},
            {
                "path": "figures/missing.png",
                "alt": "gone",
                "viewable": False,
                "reason": "not_found",
            },
            {"path": "figures/huge.png", "alt": "big", "viewable": False, "reason": "too_large"},
            {
                "path": "figures/notes.png",
                "alt": "text",
                "viewable": False,
                "reason": "not_an_image",
            },
            {"path": ".hidden/a.png", "alt": "dot", "viewable": False, "reason": "dot_path"},
        ]

    @pytest.mark.asyncio
    async def test_external_and_escaping_embeds_are_not_listed(self, fixture_bundle: Path):
        _write_bytes(fixture_bundle.parent / "outside.png", _picture("PNG"))
        _write_bytes(fixture_bundle / "figures" / "kept.png", _picture("PNG"))
        _concept(
            fixture_bundle,
            "mixed",
            "![remote](https://example.org/a.png)\n"
            "![proto](//example.org/b.png)\n"
            "![data](data:image/png;base64,AAAA)\n"
            "![escape](../outside.png)\n"
            "![encoded](%2e%2e/outside.png)\n"
            "![kept](figures/kept.png)\n",
        )

        result = await _read("mixed")

        assert result["images"] == [
            {"path": "figures/kept.png", "alt": "kept", "viewable": True},
        ]

    @pytest.mark.asyncio
    async def test_leading_slash_id_lists_the_same_images(self, fixture_bundle: Path):
        _write_bytes(fixture_bundle / "devices" / "figures" / "orbit.png", _picture("PNG"))
        _write_bytes(fixture_bundle / "figures" / "root.png", _picture("PNG"))
        _concept(
            fixture_bundle,
            "devices/bpm",
            "![rel](figures/orbit.png) ![missing](figures/root.png)\n",
        )

        plain = await _read("devices/bpm")
        slashed = await _read("/devices/bpm")

        assert slashed["concept_id"] == "/devices/bpm"
        assert slashed["images"] == plain["images"]
        assert plain["images"][0] == {
            "path": "devices/figures/orbit.png",
            "alt": "rel",
            "viewable": True,
        }
        assert plain["images"][1]["reason"] == "not_found"

    @pytest.mark.asyncio
    async def test_no_image_decoder_is_called(self, fixture_bundle: Path, monkeypatch):
        import PIL.Image

        _write_bytes(fixture_bundle / "figures" / "a.png", _picture("PNG"))
        _write_bytes(fixture_bundle / "figures" / "b.gif", _picture("GIF"))
        _concept(fixture_bundle, "decoded", "![a](figures/a.png) ![b](figures/b.gif)\n")

        def _refuse(*args: object, **kwargs: object) -> None:
            raise AssertionError("an image decoder was called")

        monkeypatch.setattr(PIL.Image, "open", _refuse)

        result = await _read("decoded")

        assert [image["viewable"] for image in result["images"]] == [True, True]


# ---------------------------------------------------------------------------
# search
# ---------------------------------------------------------------------------


class TestSearch:
    """search matches across frontmatter values and body text."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("query", "concept_id"),
        [
            pytest.param("synchrotron", "accelerator_overview", id="body-text"),
            pytest.param("epics", "tables/beam_params", id="frontmatter-value"),
        ],
    )
    async def test_matches_body_text_and_frontmatter_values(self, query, concept_id):
        from osprey.mcp_server.facility_knowledge.server import search

        result = json.loads(await get_tool_fn(search)(query=query))

        ids = {r["concept_id"] for r in result["results"]}
        assert concept_id in ids

    @pytest.mark.asyncio
    async def test_case_insensitive(self):
        from osprey.mcp_server.facility_knowledge.server import search

        lower = {
            r["concept_id"]
            for r in json.loads(await get_tool_fn(search)(query="synchrotron"))["results"]
        }
        upper = {
            r["concept_id"]
            for r in json.loads(await get_tool_fn(search)(query="SYNCHROTRON"))["results"]
        }

        assert lower == upper

    @pytest.mark.asyncio
    async def test_no_match_returns_empty_results(self):
        from osprey.mcp_server.facility_knowledge.server import search

        result = json.loads(await get_tool_fn(search)(query="zyxwvutsrqponmlkjihgfedcba"))

        assert result["results"] == []
        assert result["count"] == 0

    @pytest.mark.asyncio
    async def test_result_has_required_fields(self):
        from osprey.mcp_server.facility_knowledge.server import search

        result = json.loads(await get_tool_fn(search)(query="beam"))

        assert result["results"]
        for r in result["results"]:
            assert "concept_id" in r
            assert "title" in r
            assert "description" in r
            assert "score" in r
            assert "snippet" in r
            assert "url" in r

    @pytest.mark.asyncio
    async def test_results_carry_the_concept_url(self):
        from osprey.mcp_server.facility_knowledge.server import search

        result = json.loads(await get_tool_fn(search)(query="beam"))

        assert result["results"]
        for r in result["results"]:
            assert r["url"] == f"panel/okf#{r['concept_id']}"

    @pytest.mark.asyncio
    async def test_fallback_results_score_null(self):
        """No sidecar means no ranking, and the response has to say so."""
        from osprey.mcp_server.facility_knowledge.server import search

        result = json.loads(await get_tool_fn(search)(query="beam"))

        assert result["results"]
        assert all(r["score"] is None for r in result["results"])

    @pytest.mark.asyncio
    async def test_fallback_snippet_is_the_body_prefix(self):
        """Without a sidecar excerpt the snippet leads with the body."""
        from osprey.mcp_server.facility_knowledge.server import search

        result = json.loads(await get_tool_fn(search)(query="synchrotron"))
        by_id = {r["concept_id"]: r for r in result["results"]}

        assert by_id["accelerator_overview"]["snippet"].startswith(
            "The facility uses a synchrotron"
        )

    @pytest.mark.asyncio
    async def test_snippet_is_truncated(self, fixture_bundle: Path):
        """Body snippets must be at most 200 characters."""
        long_body = "word " * 200
        write_doc(
            fixture_bundle / "long_doc.md",
            f"---\ntype: note\ntitle: Long\ndescription: A long doc.\n---\n\n{long_body}\n",
        )
        from osprey.mcp_server.facility_knowledge.server import search

        result = json.loads(await get_tool_fn(search)(query="word"))
        by_id = {r["concept_id"]: r for r in result["results"]}

        assert "long_doc" in by_id
        assert len(by_id["long_doc"]["snippet"]) <= 200

    @pytest.mark.asyncio
    async def test_returns_query_in_response(self):
        from osprey.mcp_server.facility_knowledge.server import search

        result = json.loads(await get_tool_fn(search)(query="beam"))

        assert result["query"] == "beam"

    @pytest.mark.asyncio
    async def test_returns_error_when_bundle_not_initialised(self, monkeypatch):
        import osprey.mcp_server.facility_knowledge.server as srv
        from osprey.mcp_server.facility_knowledge.server import search

        monkeypatch.setattr(srv, "_bundle", None)

        with assert_raises_error(error_type="server_not_initialised"):
            await get_tool_fn(search)(query="anything")


class TestSearchRanked:
    """What the tool reports when a sidecar ranks the hits.

    The bundle's own mapping of qmd hits onto concepts is covered in
    ``tests/services/facility_knowledge/test_okf_ranked_search.py``; what is
    proven here is only what the MCP response adds on top of it.
    """

    @pytest.fixture
    def ranked_bundle(self, fixture_bundle: Path, monkeypatch):
        """Install a bundle whose sidecar returns caller-supplied hits."""
        import osprey.mcp_server.facility_knowledge.server as srv
        from osprey.services.facility_knowledge.okf.bundle import OKF_COLLECTION, OKFBundle

        def install(*hits: QMDSearchResult) -> None:
            monkeypatch.setattr(
                srv, "_bundle", OKFBundle(fixture_bundle, qmd_client=_FakeQMDClient(list(hits)))
            )

        def hit(file: str, *, score: float, snippet: str) -> QMDSearchResult:
            return QMDSearchResult(
                docid="#abc123",
                file=file,
                collection=OKF_COLLECTION,
                title="",
                score=score,
                line=1,
                snippet=snippet,
            )

        install.hit = hit  # type: ignore[attr-defined]
        return install

    @pytest.mark.asyncio
    async def test_ranked_results_carry_the_score(self, ranked_bundle):
        from osprey.mcp_server.facility_knowledge.server import search

        ranked_bundle(
            ranked_bundle.hit("accelerator_overview.md", score=1.0, snippet="1: ring"),
            ranked_bundle.hit("tables/beam_params.md", score=0.5, snippet="1: pvs"),
        )

        result = json.loads(await get_tool_fn(search)(query="what steers the beam"))

        assert [(r["concept_id"], r["score"]) for r in result["results"]] == [
            ("accelerator_overview", 1.0),
            ("tables/beam_params", 0.5),
        ]

    @pytest.mark.asyncio
    async def test_ranked_snippet_is_the_sidecar_excerpt(self, ranked_bundle):
        """The match-centred excerpt wins over the body prefix."""
        from osprey.mcp_server.facility_knowledge.server import search

        ranked_bundle(
            ranked_bundle.hit(
                "accelerator_overview.md",
                score=1.0,
                snippet="7: bright X-ray light is produced here",
            )
        )

        result = json.loads(await get_tool_fn(search)(query="x-rays"))

        assert result["results"][0]["snippet"] == "7: bright X-ray light is produced here"

    @pytest.mark.asyncio
    async def test_ranked_snippet_falls_back_to_body_when_absent(self, ranked_bundle):
        """A ranked hit with no excerpt still gets a usable snippet."""
        from osprey.mcp_server.facility_knowledge.server import search

        ranked_bundle(ranked_bundle.hit("accelerator_overview.md", score=1.0, snippet=""))

        result = json.loads(await get_tool_fn(search)(query="x-rays"))

        assert result["results"][0]["snippet"].startswith("The facility uses a synchrotron")

    @pytest.mark.asyncio
    async def test_ranked_entry_reports_concept_id_and_frontmatter(self, ranked_bundle):
        """A hit names a qmd path; the response names the concept it is."""
        from osprey.mcp_server.facility_knowledge.server import search

        ranked_bundle(ranked_bundle.hit("tables/beam_params.md", score=0.33, snippet="1: epics"))

        result = json.loads(await get_tool_fn(search)(query="control system"))

        assert result["results"][0]["concept_id"] == "tables/beam_params"
        assert result["results"][0]["title"] == "Beam Parameters"

    @pytest.mark.asyncio
    async def test_ranked_entry_carries_the_concept_url(self, ranked_bundle):
        """The url names the concept the hit resolved to, never the sidecar's file path."""
        from osprey.mcp_server.facility_knowledge.server import search

        ranked_bundle(ranked_bundle.hit("tables/beam_params.md", score=0.33, snippet="1: epics"))

        result = json.loads(await get_tool_fn(search)(query="control system"))

        assert result["results"][0]["url"] == "panel/okf#tables/beam_params"


# ---------------------------------------------------------------------------
# concept_url
# ---------------------------------------------------------------------------


class TestConceptUrl:
    """The link a concept is cited by is relative to the operator's page."""

    def test_the_url_is_relative_and_names_the_panel(self):
        from osprey.mcp_server.facility_knowledge.server import concept_url

        url = concept_url("tables/beam_params")

        assert url == "panel/okf#tables/beam_params"
        assert not url.startswith("/")
        assert "://" not in url

    def test_a_character_the_fragment_cannot_carry_is_encoded(self):
        from osprey.mcp_server.facility_knowledge.server import concept_url

        assert concept_url("a#b") == "panel/okf#a%23b"
        assert concept_url("procedures/orbit correction") == (
            "panel/okf#procedures/orbit%20correction"
        )


# ---------------------------------------------------------------------------
# create_server() lifecycle paths
# ---------------------------------------------------------------------------


class TestCreateServer:
    """create_server() success and not-initialised paths."""

    def test_success_path_sets_bundle(self, fixture_bundle: Path, monkeypatch):
        """create_server() with a valid config sets _bundle to an OKFBundle."""
        import osprey.mcp_server.facility_knowledge.server as srv
        import osprey_connectors.workspace as ws
        from osprey.services.facility_knowledge.okf.bundle import OKFBundle

        monkeypatch.setattr(srv, "_bundle", None)

        config_file = fixture_bundle.parent / "config.yml"
        config_file.write_text("", encoding="utf-8")
        config = {"facility_knowledge": {"bundle_path": str(fixture_bundle)}}

        monkeypatch.setattr(ws, "resolve_config_path", lambda: config_file)
        monkeypatch.setattr(ws, "load_osprey_config", lambda: config)

        result = srv.create_server()

        assert srv._bundle is not None
        assert isinstance(srv._bundle, OKFBundle)
        assert result is srv.mcp

    def test_configured_sidecar_reaches_the_bundle(self, fixture_bundle: Path, monkeypatch):
        """With ``services.qmd`` configured, search is wired to the sidecar.

        Without a client the bundle falls back to substring search silently,
        so the agent never ranks even while the sidecar answers.
        """
        import osprey.mcp_server.facility_knowledge.server as srv
        import osprey_connectors.workspace as ws
        from osprey.deployment.qmd_service import (
            OKF_CORPUS,
            corpus_url_env,
            resolve_qmd_corpus_config,
        )

        monkeypatch.setattr(srv, "_bundle", None)
        monkeypatch.delenv(corpus_url_env(OKF_CORPUS), raising=False)

        config_file = fixture_bundle.parent / "config.yml"
        config_file.write_text("", encoding="utf-8")
        config = {
            "facility_knowledge": {
                "bundle_path": str(fixture_bundle),
                "search": {"candidate_limit": 7},
            },
            "services": {"qmd": {}},
        }
        assert resolve_qmd_corpus_config(config, OKF_CORPUS) is not None

        monkeypatch.setattr(ws, "resolve_config_path", lambda: config_file)
        monkeypatch.setattr(ws, "load_osprey_config", lambda: config)

        srv.create_server()

        assert srv._bundle is not None
        assert srv._bundle.qmd_client is not None
        assert srv._bundle.qmd_client.is_configured
        assert srv._bundle.search_settings.candidate_limit == 7

    def test_missing_key_sets_none(self, tmp_path: Path, monkeypatch):
        """create_server() with no facility_knowledge key leaves _bundle=None (no crash)."""
        import osprey.mcp_server.facility_knowledge.server as srv
        import osprey_connectors.workspace as ws

        monkeypatch.setattr(srv, "_bundle", None)

        config_file = tmp_path / "config.yml"
        config_file.write_text("", encoding="utf-8")

        monkeypatch.setattr(ws, "resolve_config_path", lambda: config_file)
        monkeypatch.setattr(ws, "load_osprey_config", lambda: {})  # no key

        srv.create_server()

        assert srv._bundle is None

    def test_bad_bundle_path_sets_none(self, tmp_path: Path, monkeypatch):
        """create_server() with a bundle_path that doesn't exist logs an error, _bundle=None."""
        import osprey.mcp_server.facility_knowledge.server as srv
        import osprey_connectors.workspace as ws

        monkeypatch.setattr(srv, "_bundle", None)

        config_file = tmp_path / "config.yml"
        config_file.write_text("", encoding="utf-8")
        config = {"facility_knowledge": {"bundle_path": str(tmp_path / "nonexistent")}}

        monkeypatch.setattr(ws, "resolve_config_path", lambda: config_file)
        monkeypatch.setattr(ws, "load_osprey_config", lambda: config)

        srv.create_server()

        assert srv._bundle is None

    @pytest.mark.asyncio
    async def test_tools_work_after_create_server(self, fixture_bundle: Path, monkeypatch):
        """After create_server() succeeds, list_concepts/read_concept/search all work."""
        import osprey.mcp_server.facility_knowledge.server as srv
        import osprey_connectors.workspace as ws
        from osprey.mcp_server.facility_knowledge.server import list_concepts

        monkeypatch.setattr(srv, "_bundle", None)

        config_file = fixture_bundle.parent / "config.yml"
        if not config_file.exists():
            config_file.write_text("", encoding="utf-8")
        config = {"facility_knowledge": {"bundle_path": str(fixture_bundle)}}

        monkeypatch.setattr(ws, "resolve_config_path", lambda: config_file)
        monkeypatch.setattr(ws, "load_osprey_config", lambda: config)

        srv.create_server()

        result = json.loads(await get_tool_fn(list_concepts)())
        assert "concepts" in result


# ---------------------------------------------------------------------------
# Exception handler coverage (internal_error paths)
# ---------------------------------------------------------------------------


class TestToolInternalErrors:
    """Exercise the internal_error except-Exception branches in each tool."""

    @pytest.mark.asyncio
    async def test_list_concepts_internal_error(self, monkeypatch):
        """list_concepts returns internal_error when bundle.list_concepts raises unexpectedly."""
        import osprey.mcp_server.facility_knowledge.server as srv
        from osprey.mcp_server.facility_knowledge.server import list_concepts

        monkeypatch.setattr(
            srv._bundle, "list_concepts", lambda: (_ for _ in ()).throw(RuntimeError("boom"))
        )

        with assert_raises_error(error_type="internal_error"):
            await get_tool_fn(list_concepts)()

    @pytest.mark.asyncio
    async def test_read_concept_internal_error(self, monkeypatch):
        """read_concept returns internal_error for unexpected (non-OKFBundleError) exceptions."""
        import osprey.mcp_server.facility_knowledge.server as srv
        from osprey.mcp_server.facility_knowledge.server import read_concept

        monkeypatch.setattr(
            srv._bundle,
            "read_concept",
            lambda concept_id: (_ for _ in ()).throw(RuntimeError("unexpected")),
        )

        with assert_raises_error(error_type="internal_error"):
            await get_tool_fn(read_concept)(concept_id="accelerator_overview")

    @pytest.mark.asyncio
    async def test_search_internal_error(self, monkeypatch):
        """search returns internal_error when bundle.search raises unexpectedly."""
        import osprey.mcp_server.facility_knowledge.server as srv
        from osprey.mcp_server.facility_knowledge.server import search

        monkeypatch.setattr(
            srv._bundle,
            "search",
            lambda query: (_ for _ in ()).throw(RuntimeError("search boom")),
        )

        with assert_raises_error(error_type="internal_error"):
            await get_tool_fn(search)(query="anything")

    @pytest.mark.asyncio
    async def test_read_concept_not_found_via_okf_error(self, monkeypatch):
        """read_concept maps OKFBundleError → not_found (distinct from internal_error)."""
        import osprey.mcp_server.facility_knowledge.server as srv
        from osprey.mcp_server.facility_knowledge.server import read_concept
        from osprey.services.facility_knowledge.okf.bundle import OKFBundleError

        monkeypatch.setattr(
            srv._bundle,
            "read_concept",
            lambda concept_id: (_ for _ in ()).throw(OKFBundleError("missing")),
        )

        with assert_raises_error(error_type="not_found"):
            await get_tool_fn(read_concept)(concept_id="no/such")
