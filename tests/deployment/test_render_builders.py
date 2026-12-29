"""The test suite's render builders say what they build."""

from __future__ import annotations

import doctest

import tests._renders


def test_the_render_builders_spell_the_projection_entry() -> None:
    result = doctest.testmod(tests._renders, verbose=False)
    assert result.attempted and not result.failed
