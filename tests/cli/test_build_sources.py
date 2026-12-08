"""Where each ``config:`` leaf of a resolved profile came from.

Resolution records, as it merges, the file and line (or the preset, or the
merge step) behind every ``config:`` leaf and every top-level field, and the
record rides on the :class:`~osprey.cli.build_profile_load.LoadedProfile` the
build gets. Asked for nothing, resolution records nothing and returns exactly
what it returns without the accumulator.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml

from osprey.cli.build_profile_document import RetiredSpellingError
from osprey.cli.build_profile_load import load_profile_document
from osprey.cli.build_profile_merge import resolve_profile_document
from osprey.cli.build_profile_resolve import resolve_build_document, write_back_cli_overrides
from osprey.cli.build_sources import (
    ConfigProvenance,
    ProfileLayer,
    config_leaves,
    profile_lines,
)

_WRITES = "control_system.writes"
_PANEL = "web.config_panel.enabled"
_DENY = "claude_code.permissions.deny"
_ENABLED = "modules.web_terminals.enabled"

_HOST: dict[str, Any] = {
    "name": "Facility",
    "model": "opus",
    "hooks": ["approval", "limits", "turn-state"],
    "skills": ["diagnose"],
    "config": {
        _WRITES: "allowed",
        _PANEL: True,
        "claude_code.hooks.PreToolUse": ["hooks/guard.py"],
        _DENY: ["Bash(rm:*)"],
    },
}


def _write(path: Path, body: dict[str, Any] | str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = body if isinstance(body, str) else yaml.safe_dump(body, sort_keys=False)
    path.write_text(text, encoding="utf-8")
    return path


def _line(path: Path, needle: str) -> int:
    """The 1-based line of the first line of *path* containing *needle*."""
    for number, text in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if needle in text:
            return number
    raise AssertionError(f"{needle!r} not in {path}")


def _sources(loaded) -> ConfigProvenance:
    assert loaded.provenance is not None
    return loaded.provenance


# ── the line reader ──────────────────────────────────────────────────────────


def test_dotted_nested_and_mixed_spellings_fold_to_one_dotted_key() -> None:
    text = (
        "name: Facility\n"  # 1
        "config:\n"  # 2
        "  a.b: 1\n"  # 3
        "  c:\n"  # 4
        "    d: 2\n"  # 5
        "    e.f: [x]\n"  # 6
        "  g:\n"  # 7
        "    h.i:\n"  # 8
        "      j: {}\n"  # 9
        "exclude:\n"  # 10
        "  config:\n"  # 11
        "    deployed_services: [beta]\n"  # 12
    )
    lines = profile_lines(text)

    assert lines.fields == {"name": 1, "config": 2, "exclude": 10}
    assert lines.config == 2
    assert lines.keys["a.b"] == 3
    assert lines.keys["c.d"] == 5
    assert lines.keys["c.e.f"] == 6
    assert lines.keys["g.h.i.j"] == 9
    assert lines.exclusions == {"deployed_services": 12}
    assert config_leaves(yaml.safe_load(text)["config"]) == {
        "a.b": 1,
        "c.d": 2,
        "c.e.f": ["x"],
        "g.h.i.j": {},
    }


def test_a_retired_spelling_is_read_under_its_own_key_only() -> None:
    lines = profile_lines(
        "config:\n"
        "  control_system:\n"
        "    writes_enabled: true\n"
        "  modules.web_terminals.default_persona: ops\n"  # retired-spelling
    )

    assert lines.keys["control_system.writes_enabled"] == 3
    assert lines.keys["modules.web_terminals.default_persona"] == 4  # retired-spelling
    assert _WRITES not in lines.keys
    assert "modules.web_terminals.default_tier" not in lines.keys


def test_a_retired_write_leaf_in_a_profile_is_refused_before_anything_is_recorded(
    tmp_path: Path,
) -> None:
    profile = _write(
        tmp_path / "profile.yml",
        "name: Facility\nconfig:\n  control_system:\n    writes_enabled: true\n",
    )

    with pytest.raises(RetiredSpellingError, match="control_system.writes_enabled"):
        load_profile_document(profile, track_provenance=True)


# ── nothing asked, nothing recorded ──────────────────────────────────────────


def test_without_the_accumulator_resolution_is_unchanged(tmp_path: Path) -> None:
    _write(tmp_path / "profile.yml", _HOST)
    login = _write(tmp_path / "tiers" / "ops.yml", {"name": "Ops", "skills": ["extra"]})

    plain = resolve_build_document(login, None)
    tracked = resolve_build_document(login, None, track_provenance=True)

    assert plain.provenance is None
    assert load_profile_document(login).provenance is None
    assert tracked.provenance is not None
    assert tracked.document.raw == plain.document.raw
    assert tracked.profile == plain.profile


# ── source kinds ─────────────────────────────────────────────────────────────


def test_a_profile_leaf_and_field_name_their_file_and_line(tmp_path: Path) -> None:
    profile = _write(tmp_path / "profile.yml", _HOST)

    sources = _sources(resolve_build_document(profile, None, track_provenance=True))

    assert sources.sources(_PANEL) == [f"profile.yml:{_line(profile, _PANEL)}"]
    assert sources.field_source("model") == f"profile.yml:{_line(profile, 'model:')}"
    assert sources.field_source("name") == "profile.yml:1"


def test_a_local_extends_base_names_its_own_file(tmp_path: Path) -> None:
    base = _write(tmp_path / "base.yml", {"name": "Base", "config": {"a.base_only": 1, "a.x": 1}})
    profile = _write(tmp_path / "profile.yml", {"extends": "./base.yml", "config": {"a.x": 2}})

    sources = _sources(resolve_build_document(profile, None, track_provenance=True))

    assert sources.sources("a.base_only") == [f"base.yml:{_line(base, 'a.base_only')}"]
    assert sources.sources("a.x") == [f"profile.yml:{_line(profile, 'a.x')}"]
    assert sources.field_source("name") == "base.yml:1"


def test_a_bundled_preset_is_named_as_one(tmp_path: Path) -> None:
    profile = _write(
        tmp_path / "profile.yml", {"extends": "hello-world", "config": {"custom.key": 1}}
    )

    loaded = resolve_build_document(profile, None, track_provenance=True)
    sources = _sources(loaded).keys()

    assert sources["custom.key"] == [f"profile.yml:{_line(profile, 'custom.key')}"]
    from_preset = [key for key, found in sources.items() if found == ["preset:hello-world"]]
    assert from_preset, sources
    assert set(sources) == set(config_leaves(loaded.document.raw["config"]))


def test_preset_mode_names_the_preset() -> None:
    loaded = resolve_build_document(None, "hello-world", track_provenance=True)
    sources = _sources(loaded).keys()

    assert sources
    assert set(sources) == set(config_leaves(loaded.document.raw["config"]))
    assert all(found == ["preset:hello-world"] for found in sources.values()), sources


def test_a_host_variant_overlay_names_its_file(tmp_path: Path) -> None:
    profile = _write(tmp_path / "profile.yml", {"name": "Facility", "config": {"a.x": 1}})
    overlay = _write(tmp_path / "variants" / "big.yml", {"config": {"a.x": 2, "a.y": 3}})

    sources = _sources(resolve_build_document(profile, None, (overlay,), track_provenance=True))

    assert sources.sources("a.x") == [f"variants/big.yml:{_line(overlay, 'a.x')}"]
    assert sources.sources("a.y") == [f"variants/big.yml:{_line(overlay, 'a.y')}"]


def test_a_host_variant_exclude_is_a_contributor_of_the_list(tmp_path: Path) -> None:
    base = _write(
        tmp_path / "base.yml",
        {"name": "Base", "config": {"deployed_services": ["alpha", "beta", "gamma"]}},
    )
    profile = _write(tmp_path / "profile.yml", {"extends": "./base.yml", "name": "Facility"})
    overlay = _write(
        tmp_path / "variants" / "small-host.yml",
        {"exclude": {"config": {"deployed_services": ["beta"]}}},
    )

    loaded = resolve_build_document(profile, None, (overlay,), track_provenance=True)

    assert loaded.document.raw["config"]["deployed_services"] == ["alpha", "gamma"]
    assert _sources(loaded).sources("deployed_services") == [
        f"base.yml:{_line(base, 'deployed_services')}",
        f"variants/small-host.yml:{_line(overlay, 'deployed_services')}",
    ]


def test_a_unioned_list_names_every_layer_that_contributed(tmp_path: Path) -> None:
    base = _write(tmp_path / "base.yml", {"name": "Base", "config": {_DENY: ["A"]}})
    profile = _write(
        tmp_path / "profile.yml",
        {"extends": "./base.yml", "config": {_DENY: ["B"]}},
    )
    overlay = _write(tmp_path / "variants" / "v.yml", {"config": {_DENY: ["C"]}})

    loaded = resolve_build_document(profile, None, (overlay,), track_provenance=True)

    assert _sources(loaded).sources(_DENY) == [
        f"base.yml:{_line(base, _DENY)}",
        f"profile.yml:{_line(profile, _DENY)}",
        f"variants/v.yml:{_line(overlay, _DENY)}",
    ]


def test_an_osprey_set_edit_is_a_line_of_the_profile(tmp_path: Path) -> None:
    profile = _write(tmp_path / "profile.yml", _HOST)

    write_back_cli_overrides(profile, ("config.facility.timezone=UTC",))
    sources = _sources(resolve_build_document(profile, None, track_provenance=True))

    assert sources.sources("facility.timezone") == [
        f"profile.yml:{_line(profile, 'facility.timezone')}"
    ]


def test_a_set_pair_at_resolution_is_derived(tmp_path: Path) -> None:
    profile = _write(tmp_path / "profile.yml", _HOST)

    sources = _sources(
        resolve_build_document(
            profile, None, set_pairs=("config.facility.timezone=UTC",), track_provenance=True
        )
    )

    assert sources.sources("facility.timezone") == ["derived:set"]
    assert sources.sources(_PANEL) == [f"profile.yml:{_line(profile, _PANEL)}"]


def test_a_shorthand_fold_names_the_shorthand_line(tmp_path: Path) -> None:
    profile = _write(
        tmp_path / "profile.yml", {"name": "Facility", "connector": "epics", "port_base": 20000}
    )

    sources = _sources(resolve_build_document(profile, None, track_provenance=True))

    assert sources.sources("control_system.type") == [f"profile.yml:{_line(profile, 'connector:')}"]
    assert sources.sources("deployment.port_base") == [
        f"profile.yml:{_line(profile, 'port_base:')}"
    ]
    assert sources.field_source("connector") is None


def test_a_nested_spelling_records_the_dotted_leaf(tmp_path: Path) -> None:
    profile = _write(
        tmp_path / "profile.yml",
        {"name": "Facility", "config": {"facility": {"label": "x", "site.code": "y"}}},
    )

    sources = _sources(resolve_build_document(profile, None, track_provenance=True))

    assert sources.sources("facility.label") == [f"profile.yml:{_line(profile, 'label:')}"]
    assert sources.sources("facility.site.code") == [f"profile.yml:{_line(profile, 'site.code:')}"]


# ── logins ───────────────────────────────────────────────────────────────────


def _login_repo(tmp_path: Path, login: dict[str, Any], *, shared: bool) -> tuple[Path, Path]:
    host = dict(_HOST)
    config = dict(host["config"])
    if shared:
        config["modules.web_terminals.shared"] = ["narrow"]
    host["config"] = config
    profile = _write(tmp_path / "profile.yml", host)
    return profile, _write(tmp_path / "tiers" / "narrow.yml", login)


def test_a_login_leaf_names_the_login_file_and_the_host_keeps_its_own(tmp_path: Path) -> None:
    profile, login = _login_repo(
        tmp_path, {"name": "Narrow", "config": {"facility.label": "ops"}}, shared=False
    )

    loaded = resolve_build_document(login, None, track_provenance=True)
    sources = _sources(loaded)

    assert sources.sources("facility.label") == [
        f"tiers/narrow.yml:{_line(login, 'facility.label')}"
    ]
    assert sources.sources(_PANEL) == [f"profile.yml:{_line(profile, _PANEL)}"]
    assert sources.field_source("name") == "tiers/narrow.yml:1"
    assert sources.field_source("model") == f"profile.yml:{_line(profile, 'model:')}"
    assert sources.sources(_ENABLED) == ["derived:attachment"]
    assert set(sources.keys()) == set(config_leaves(loaded.document.raw["config"]))


def test_a_lists_own_login_takes_its_own_lists_and_unions_the_host_denies(
    tmp_path: Path,
) -> None:
    profile, login = _login_repo(
        tmp_path,
        {
            "name": "Narrow",
            "lists": "own",
            "hooks": ["turn-state"],
            "config": {_DENY: ["Bash(curl:*)"]},
        },
        shared=False,
    )

    loaded = resolve_build_document(login, None, track_provenance=True)
    sources = _sources(loaded)

    assert loaded.document.raw["config"][_DENY] == ["Bash(rm:*)", "Bash(curl:*)"]
    assert sources.sources(_DENY) == [
        f"profile.yml:{_line(profile, _DENY)}",
        f"tiers/narrow.yml:{_line(login, _DENY)}",
    ]
    assert sources.field_source("skills") is None  # owned by the login, which omits it
    assert sources.sources(_WRITES) == [f"profile.yml:{_line(profile, _WRITES)}"]
    assert set(sources.keys()) == set(config_leaves(loaded.document.raw["config"]))


def test_a_shared_logins_forced_writes_are_derived_from_the_seal(tmp_path: Path) -> None:
    _profile, login = _login_repo(
        tmp_path, {"name": "Narrow", "lists": "own", "hooks": []}, shared=True
    )

    loaded = resolve_build_document(login, None, track_provenance=True)
    sources = _sources(loaded)

    assert loaded.document.raw["config"][_WRITES] == "never"
    assert sources.sources(_WRITES) == ["derived:login-seal"]
    assert sources.sources(_PANEL) == ["derived:login-seal"]
    assert sources.field_source("hooks") == "derived:login-seal"


def test_a_shared_login_pin_is_derived_even_where_the_host_already_said_never(
    tmp_path: Path,
) -> None:
    host = {**_HOST, "config": {**_HOST["config"], _WRITES: "never"}}
    host["config"]["modules.web_terminals.shared"] = ["narrow"]
    _write(tmp_path / "profile.yml", host)
    login = _write(tmp_path / "tiers" / "narrow.yml", {"name": "Narrow"})

    sources = _sources(load_profile_document(login, track_provenance=True))

    assert sources.sources(_WRITES) == ["derived:login-seal"]


def test_load_profile_document_carries_the_same_record(tmp_path: Path) -> None:
    _profile, login = _login_repo(
        tmp_path, {"name": "Narrow", "config": {"facility.label": "ops"}}, shared=False
    )

    loaded = load_profile_document(login, track_provenance=True)
    built = resolve_build_document(login, None, track_provenance=True)

    assert _sources(loaded).keys() == _sources(built).keys()
    assert _sources(loaded).fields() == _sources(built).fields()


def test_resolve_profile_document_records_into_a_given_accumulator(tmp_path: Path) -> None:
    profile = _write(tmp_path / "profile.yml", _HOST)
    provenance = ConfigProvenance(root=tmp_path)
    raw = yaml.safe_load(profile.read_text(encoding="utf-8"))

    document = resolve_profile_document(raw, profile, warn=False, provenance=provenance)

    assert document.raw == resolve_profile_document(dict(raw), profile, warn=False).raw
    assert provenance.sources(_WRITES) == [f"profile.yml:{_line(profile, _WRITES)}"]


@pytest.mark.parametrize("outside", [True, False])
def test_a_file_outside_the_root_renders_absolute(tmp_path: Path, outside: bool) -> None:
    provenance = ConfigProvenance(root=tmp_path / "repo")
    path = (tmp_path / "elsewhere.yml") if outside else (tmp_path / "repo" / "x.yml")
    _write(path, {"config": {"a": 1}})
    provenance.merge(None, {"config": {"a": 1}}, (ProfileLayer({"config": {"a": 1}}, path=path),))

    expected = f"{path.as_posix()}:2" if outside else "x.yml:2"
    assert provenance.sources("a") == [expected]
