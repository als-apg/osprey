"""``--set`` pairs are a document too: the retired write keys are refused there.

A command line's pairs are checked like a file (as a root named ``--set``)
before they edit the resolved profile, so a retired-key pair is refused naming
the tier key and the pair to pass instead, on every path a ``--set`` edit
takes: the preset build, ``osprey init --set`` and ``osprey set``. A command
line has no file for ``osprey init --revalidate`` to rewrite, so no refusal
there promises one. A command line spelling both forms is refused naming the
pair to keep, or, when the two disagree, the pair to drop; an invalid tier
value is refused.
"""

from __future__ import annotations

import pytest
from click.testing import CliRunner

from osprey.cli.build_profile_emit import emit_standalone_profile_yaml
from osprey.cli.build_profile_resolve import (
    cli_edit_layer,
    resolve_build_profile,
    write_back_cli_overrides,
)
from osprey.cli.set_cmd import set as set_command
from osprey_connectors.errors import BuildProfileError

_RETIRED_PAIRS = (
    "config.control_system.writes_enabled=false",
    "config.control_system.connector.va.writes_enabled=true",
)
_INSTEAD = {
    _RETIRED_PAIRS[0]: "pass `--set config.control_system.writes=never` instead",
    _RETIRED_PAIRS[1]: "pass `--set config.control_system.writes=allowed` instead",
}


@pytest.mark.parametrize("pair", _RETIRED_PAIRS, ids=["global", "per-type"])
def test_a_retired_key_pair_is_refused_in_the_edit_layer(pair):
    with pytest.raises(BuildProfileError) as excinfo:
        cli_edit_layer((pair,))
    message = str(excinfo.value)
    assert message.startswith("--set: ")
    assert "`control_system.writes: never | asked | allowed`" in message
    assert _INSTEAD[pair] in message
    assert "revalidate" not in message


@pytest.mark.parametrize("pair", _RETIRED_PAIRS, ids=["global", "per-type"])
def test_a_retired_key_pair_is_refused_by_the_preset_build(pair):
    """The preset build path (`resolve_build_profile` with ``--set`` pairs)."""
    with pytest.raises(BuildProfileError) as excinfo:
        resolve_build_profile(None, "hello-world", set_pairs=(pair,))
    assert _INSTEAD[pair] in str(excinfo.value)


@pytest.mark.parametrize(
    ("pairs", "fix"),
    [
        (
            ("config.control_system.writes_enabled=true", "config.control_system.writes=allowed"),
            "pass `--set config.control_system.writes=allowed` instead",
        ),
        (
            (
                "config.control_system.connector.epics.writes_enabled=false",
                "config.control_system.writes=never",
            ),
            "pass `--set config.control_system.writes=never` instead",
        ),
        (
            ("config.control_system={writes: never, writes_enabled: true}",),
            "disagree (the retired leaves amount to 'allowed', `control_system.writes` is "
            "'never'); delete `control_system.writes_enabled`",
        ),
    ],
    ids=["agree-global", "agree-per-type", "disagree"],
)
def test_a_command_line_spelling_both_forms_is_refused(pairs, fix):
    with pytest.raises(BuildProfileError) as excinfo:
        cli_edit_layer(pairs)
    message = str(excinfo.value)
    assert message.startswith("--set: ")
    assert fix in message
    assert "revalidate" not in message
    with pytest.raises(BuildProfileError):
        resolve_build_profile(None, "hello-world", set_pairs=pairs)


def test_an_invalid_tier_value_on_the_command_line_is_refused():
    with pytest.raises(BuildProfileError):
        resolve_build_profile(None, "hello-world", set_pairs=("config.control_system.writes=yes",))


def test_init_set_refuses_a_retired_key():
    with pytest.raises(BuildProfileError, match="control_system.writes_enabled"):
        emit_standalone_profile_yaml(
            "hello-world",
            ("config.control_system.writes_enabled=true",),
            "Demo",
            project_name="demo",
        )


def _materialized(tmp_path):
    path = tmp_path / "profile.yml"
    path.write_text(
        emit_standalone_profile_yaml("demo", (), "Demo", project_name="demo"),
        encoding="utf-8",
    )
    return path


def test_the_write_back_refuses_a_retired_key_and_leaves_the_profile(tmp_path):
    path = _materialized(tmp_path)
    before = path.read_bytes()
    with pytest.raises(BuildProfileError) as excinfo:
        write_back_cli_overrides(path, (_RETIRED_PAIRS[0],))
    assert _INSTEAD[_RETIRED_PAIRS[0]] in str(excinfo.value)
    assert path.read_bytes() == before


@pytest.mark.parametrize("pair", _RETIRED_PAIRS, ids=["global", "per-type"])
def test_the_set_command_refuses_a_retired_key_before_writing(pair, tmp_path):
    path = _materialized(tmp_path)
    before = path.read_bytes()

    result = CliRunner().invoke(set_command, ["--repo", str(tmp_path), pair])

    assert result.exit_code != 0
    assert "retired" in result.output and "never | asked | allowed" in result.output
    assert path.read_bytes() == before
