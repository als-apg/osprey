"""The retired gallery write switch is refused, in one sentence, by build and validate alike.

The Scaffold Gallery shows the agent's artifacts and writes none of them, so
``web.scaffold_gallery.write_enabled`` has nothing left to switch. A deployment
that still sets it is refused at the one parse point every profile document
passes (``refuse_retired_spellings``), so ``osprey build`` and ``osprey
validate`` print the same sentence: it names the key and ``osprey init
--revalidate``, which deletes it.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from osprey.cli.build_profile_document import (
    RETIRED_GALLERY_WRITE_KEY,
    RetiredSpellingError,
    refuse_retired_spellings,
)
from osprey.cli.build_profile_resolve import BuildProfileError
from tests.cli.test_person_layer_acceptance import (
    _build,
    _deployment,
    _edit_profile,
    _validate,
    _write_tier,
)

KEY = "web.scaffold_gallery.write_enabled"


def _sentence(source: str) -> str:
    return (
        f"{source}: `{KEY}` is retired because the scaffold gallery no longer writes. "
        "Run `osprey init --revalidate` to delete it."
    )


def test_the_retired_key_is_the_gallery_write_switch() -> None:
    assert RETIRED_GALLERY_WRITE_KEY == KEY


@pytest.mark.parametrize(
    "config",
    [
        {KEY: True},
        {KEY: False},
        {"web.scaffold_gallery": {"write_enabled": True}},
        {"web": {"scaffold_gallery": {"write_enabled": False}}},
        {"web.scaffold_gallery": {}},
        {"web": {"scaffold_gallery": {}}},
    ],
    ids=["dotted-on", "dotted-off", "partly-nested", "nested", "bare-block", "nested-bare-block"],
)
def test_every_spelling_and_value_is_refused_at_the_parse_point(config: dict) -> None:
    with pytest.raises(RetiredSpellingError) as refused:
        refuse_retired_spellings({"config": config}, "profile.yml")
    assert str(refused.value) == _sentence("profile.yml")


def test_a_set_pair_is_told_to_drop_the_pair() -> None:
    with pytest.raises(RetiredSpellingError) as refused:
        refuse_retired_spellings({"config": {KEY: True}}, "--set")
    assert str(refused.value.on_the_command_line()) == (
        f"--set: `{KEY}` is retired because the scaffold gallery no longer writes; drop the pair."
    )


def test_a_neighbouring_gallery_key_is_not_refused_by_this_rule() -> None:
    refuse_retired_spellings({"config": {"web.config_panel.enabled": True}}, "profile.yml")


def test_the_refusal_is_a_build_profile_error() -> None:
    assert issubclass(RetiredSpellingError, BuildProfileError)


def _squeezed(text: str) -> str:
    """*text* without whitespace: the build's log wraps a long path across lines."""
    return "".join(text.split())


@pytest.mark.slow
@pytest.mark.parametrize("place", ["profile", "tier"])
def test_build_and_validate_refuse_with_the_same_sentence(tmp_path: Path, place: str) -> None:
    repo = _deployment(tmp_path)
    if place == "profile":
        _edit_profile(repo, lambda config: config.__setitem__(KEY, True))
        source = str(repo / "profile.yml")
    else:
        _write_tier(repo, "readonly", f"config:\n  {KEY}: true\n")
        source = "tiers/readonly.yml"

    built = _build(repo)
    validated = _validate(repo)

    assert built.exit_code != 0, built.output
    assert validated.exit_code != 0, validated.output
    sentence = _squeezed(_sentence(source))
    assert sentence in _squeezed(built.output), built.output
    assert sentence in _squeezed(validated.output), validated.output
