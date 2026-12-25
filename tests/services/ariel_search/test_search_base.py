"""Tests for the public extension types in `search/base.py`.

Covers the parameter descriptor's opt-in fields (`required`, `depends_on`),
the tool descriptor's opt-in fields (`accepts_expansion`, `query_parser`),
the parsed-query types (`PatternSpan`, `ParsedKeywordQuery`), the expansion
transparency types (`ExpansionGroup`, `QueryExpansion`) and the richer module
return shape (`ModuleOutput`), plus their package re-exports.
"""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock

import pytest

from osprey.services.ariel_search.config import ARIELConfig
from osprey.services.ariel_search.search import keyword, qmd, semantic
from osprey.services.ariel_search.search.base import (
    ExpansionGroup,
    ParameterDescriptor,
    SearchToolDescriptor,
)
from osprey.services.ariel_search.search.keyword import KeywordSearchInput
from osprey.services.ariel_search.search.keyword import (
    get_tool_descriptor as keyword_get_tool_descriptor,
)
from osprey.services.ariel_search.search.qmd import (
    get_tool_descriptor as hybrid_get_tool_descriptor,
)
from osprey.services.ariel_search.search.semantic import (
    get_tool_descriptor as semantic_get_tool_descriptor,
)


class TestDescriptorNewFields:
    """The two new opt-in fields on SearchToolDescriptor."""

    def test_positional_construction_is_unchanged(self):
        """The pre-existing fields keep their positional order."""
        execute = AsyncMock()
        format_result = MagicMock()
        desc = SearchToolDescriptor(
            "positional_search",
            "A positionally built tool",
            "keyword",
            KeywordSearchInput,
            execute,
            format_result,
            True,
        )
        assert desc.name == "positional_search"
        assert desc.needs_embedder is True
        assert desc.accepts_expansion is False
        assert desc.query_parser is None


class TestBuiltInDescriptors:
    """The three built-in modules still build a descriptor that carries the fields."""

    @pytest.mark.parametrize(
        ("factory", "query_parser"),
        [
            pytest.param(keyword_get_tool_descriptor, keyword.parse_keyword_query, id="keyword"),
            pytest.param(semantic_get_tool_descriptor, None, id="semantic"),
            pytest.param(hybrid_get_tool_descriptor, None, id="hybrid"),
        ],
    )
    def test_built_in_descriptor_exposes_new_fields(self, factory, query_parser):
        """Existing descriptors construct and expose both new fields: all three accept
        expansion, and only keyword brings its own query parser."""
        desc = factory()
        assert isinstance(desc, SearchToolDescriptor)
        assert desc.accepts_expansion is True
        assert desc.query_parser is query_parser


def _image_search_config() -> ARIELConfig:
    """A config under which the hybrid module also offers picture search."""
    return ARIELConfig.from_dict(
        {
            "database": {"uri": "postgresql://test"},
            "search_modules": {"hybrid": {"enabled": True}},
            "enhancement_modules": {"image_embedding": {"enabled": True}},
        }
    )


class TestParameterDescriptorRequiredDependsOn:
    """The `required` and `depends_on` opt-in fields on ParameterDescriptor."""

    def test_set_fields_are_serialized(self):
        """A descriptor that declares both fields serializes them JSON-friendly."""
        desc = ParameterDescriptor(
            name="scan",
            label="Scan",
            description="Scan of the chosen day",
            param_type="dynamic_select",
            default=None,
            required=True,
            depends_on=("book", "day"),
        )
        d = desc.to_dict()
        assert d["required"] is True
        assert d["depends_on"] == ["book", "day"]
        assert isinstance(d["depends_on"], list)

    def test_fields_serialize_independently(self):
        """Each field is emitted on its own when only it is set."""
        only_required = ParameterDescriptor("a", "A", "", "text", None, required=True).to_dict()
        assert only_required["required"] is True
        assert "depends_on" not in only_required

        only_depends = ParameterDescriptor("b", "B", "", "text", None, depends_on=("a",)).to_dict()
        assert only_depends["depends_on"] == ["a"]
        assert "required" not in only_depends

    def test_positional_construction_is_unchanged(self):
        """The pre-existing fields keep their positional order."""
        desc = ParameterDescriptor(
            "threshold",
            "Threshold",
            "help",
            "float",
            0.5,
            0.0,
            1.0,
            0.1,
            None,
            "Retrieval",
            "type here",
            "/api/options",
        )
        assert desc.section == "Retrieval"
        assert desc.options_endpoint == "/api/options"
        assert desc.required is False
        assert desc.depends_on == ()


_KEYWORD_SNAPSHOT = [
    {
        "name": "include_highlights",
        "label": "Include Highlights",
        "description": "Include highlighted snippets in search results",
        "type": "bool",
        "default": True,
        "section": "Options",
    },
    {
        "name": "fuzzy_fallback",
        "label": "Fuzzy Fallback",
        "description": "Fall back to fuzzy matching when no exact matches are found",
        "type": "bool",
        "default": True,
        "section": "Options",
    },
]

_SEMANTIC_SNAPSHOT = [
    {
        "name": "similarity_threshold",
        "label": "Similarity Threshold",
        "description": "Minimum cosine similarity score for results (0-1)",
        "type": "float",
        "default": 0.5,
        "section": "Retrieval",
        "min": 0.0,
        "max": 1.0,
        "step": 0.01,
    },
]

_HYBRID_SNAPSHOT = [
    {
        "name": "rerank",
        "label": "Rerank Results",
        "description": (
            "Re-order candidates with the sidecar's reranker model for better ordering. "
            "Significantly slower \u2014 an LLM reviews each result. If reranking fails, "
            "the results are shown without it."
        ),
        "type": "bool",
        "default": True,
        "section": "Retrieval",
    },
    {
        "name": "candidate_limit",
        "label": "Candidate Limit",
        "description": (
            "How many candidates each RRF lane considers, or qmd's candidate pool for its "
            "native strategy. Lowering it trades recall for latency."
        ),
        "type": "int",
        "default": 40,
        "section": "Retrieval",
        "min": 1,
        "max": 200,
        "step": 1,
    },
]

_HYBRID_IMAGE_SNAPSHOT = [
    *_HYBRID_SNAPSHOT,
    {
        "name": "include_images",
        "label": "Search Pictures",
        "description": (
            "Also match entries by what their attached plots, screenshots and photos show."
        ),
        "type": "bool",
        "default": True,
        "section": "Retrieval",
    },
]


class TestShippedParameterDescriptorSnapshot:
    """Every shipped module's parameter descriptors serialize exactly as before."""

    @pytest.mark.parametrize(
        ("build", "expected"),
        [
            pytest.param(keyword.get_parameter_descriptors, _KEYWORD_SNAPSHOT, id="keyword"),
            pytest.param(semantic.get_parameter_descriptors, _SEMANTIC_SNAPSHOT, id="semantic"),
            pytest.param(
                lambda: semantic.get_parameter_descriptors(_image_search_config()),
                _SEMANTIC_SNAPSHOT,
                id="semantic-config",
            ),
            pytest.param(qmd.get_parameter_descriptors, _HYBRID_SNAPSHOT, id="hybrid"),
            pytest.param(
                lambda: qmd.get_parameter_descriptors(_image_search_config()),
                _HYBRID_IMAGE_SNAPSHOT,
                id="hybrid-images",
            ),
        ],
    )
    def test_output_matches_snapshot(self, build, expected):
        """The serialized list is identical, including key order, and adds no new keys."""
        serialized = [p.to_dict() for p in build()]
        assert serialized == expected
        assert [list(d) for d in serialized] == [list(d) for d in expected]
        for d in serialized:
            assert "required" not in d
            assert "depends_on" not in d


class TestExpansionGroup:
    """The transparency unit."""

    def test_to_dict(self):
        """to_dict() renders the documented JSON shape."""
        group = ExpansionGroup(original="t/s", alternatives=("touschek", "touschek lifetime"))
        assert group.to_dict() == {
            "original": "t/s",
            "alternatives": ["touschek", "touschek lifetime"],
        }


class TestPackageExports:
    """The new names are re-exported from the search package."""

    @pytest.mark.parametrize(
        "name",
        [
            "ExpansionGroup",
            "ModuleOutput",
            "ParsedKeywordQuery",
            "PatternSpan",
            "QueryExpansion",
        ],
    )
    def test_new_name_is_exported(self, name):
        """Each new type is importable from `osprey.services.ariel_search.search`."""
        from osprey.services.ariel_search import search as search_pkg

        assert name in search_pkg.__all__
        assert getattr(search_pkg, name) is not None

    def test_existing_exports_are_intact(self):
        """No pre-existing export was removed or renamed."""
        from osprey.services.ariel_search import search as search_pkg

        for name in (
            "ALLOWED_FIELD_PREFIXES",
            "ALLOWED_OPERATORS",
            "ARIEL_COLLECTION",
            "HybridSearchInput",
            "HybridSearchSettings",
            "KeywordSearchInput",
            "MAX_QUERY_LENGTH",
            "SearchToolDescriptor",
            "SemanticSearchInput",
            "SqlQueryInput",
            "format_keyword_result",
            "format_qmd_result",
            "format_semantic_result",
            "format_sql_result",
            "hybrid_search",
            "keyword_search",
            "parse_query",
            "semantic_search",
            "sql_query",
            "validate_sql_query",
        ):
            assert name in search_pkg.__all__
            assert hasattr(search_pkg, name)

    def test_base_module_all(self):
        """`search.base.__all__` lists the new public types."""
        from osprey.services.ariel_search.search import base

        assert base.__all__ == [
            "ExpansionGroup",
            "ModuleOutput",
            "ParameterDescriptor",
            "ParsedKeywordQuery",
            "PatternSpan",
            "QueryExpansion",
            "SearchToolDescriptor",
        ]
