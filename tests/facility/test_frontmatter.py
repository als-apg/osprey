"""The facility layer's Markdown-with-frontmatter reader."""

from __future__ import annotations

import pytest

from osprey_facility.frontmatter import FrontmatterError, split_frontmatter
from tests._fresh_import import modules_added_by_import

_NO_DELIMITER = "# Title\n\n---\nnot: frontmatter\n---\n"


@pytest.mark.parametrize(
    ("text", "body"),
    [
        pytest.param(_NO_DELIMITER, _NO_DELIMITER, id="no_leading_delimiter_is_all_body"),
        pytest.param("", "", id="empty_text_is_all_body"),
        pytest.param("---\n---\nbody", "body", id="empty_block_is_an_empty_mapping"),
    ],
)
def test_text_that_states_no_frontmatter(text: str, body: str) -> None:
    assert split_frontmatter(text) == ({}, body)


def test_frontmatter_and_body_split() -> None:
    frontmatter, body = split_frontmatter("---\ndevice_id: BPM1\n---\n\n# Page\n")
    assert frontmatter == {"device_id": "BPM1"}
    assert body == "# Page"


def test_body_drops_exactly_one_leading_blank_line() -> None:
    _, body = split_frontmatter("---\na: 1\n---\n\n\n# Page")
    assert body == "\n# Page"


@pytest.mark.parametrize(
    ("text", "match"),
    [
        pytest.param(
            "---\na: 1\n", "^Unterminated YAML frontmatter block$", id="unterminated_block"
        ),
        pytest.param("---\na: [1\n---\n", "^Invalid YAML in frontmatter: ", id="invalid_yaml"),
        pytest.param(
            "---\n- a\n- b\n---\n", "^Frontmatter must be a YAML mapping$", id="non_mapping_yaml"
        ),
    ],
)
def test_raises(text: str, match: str) -> None:
    with pytest.raises(FrontmatterError, match=match):
        split_frontmatter(text)


def test_error_is_a_value_error() -> None:
    assert issubclass(FrontmatterError, ValueError)


def test_facility_build_does_not_import_knowledge() -> None:
    added = modules_added_by_import("osprey_facility.build")
    assert not any(
        name == "osprey.services.facility_knowledge"
        or name.startswith("osprey.services.facility_knowledge.")
        for name in added
    )
