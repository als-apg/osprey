"""The profile ``apps:`` block: one line per application.

``profile.yml`` lists the deployment's applications under ``apps:`` — one entry
per application it runs, closed against that application's ``app.yml``: a
free-form ``config`` and per-container ``services.<key>`` axes (``network``,
``env``). An application is on when it is listed and off when it is not, so
there is no ``enabled`` key, and its tool server is projected by the build, so
no tool-server key is written here. The entry is also the application's line:
``shown`` lists the members it is shown to (``host``, ``tier:<t>``,
``user:<id>``, ``roster``, card names), and ``panel_hidden`` and ``access`` are
mappings keyed by those members. A login file (``tiers/<name>.yml``) carries no
``apps:``; its ``lists: own | add`` decides the default of an absent line, and
its writes are armed by its own ``control_system.writes`` tier.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml

from osprey.cli.build_profile_load import (
    _KNOWN_MCP_SERVER_KEYS,
    ROOT_ONLY_KEYS,
    TIER_KIND_KEYS,
    _parse_profile,
    load_profile_document,
    reject_unknown_kind_keys,
)
from osprey.cli.build_profile_merge import _deep_merge
from osprey.cli.build_profile_resolve import resolve_build_profile
from osprey.cli.profile_root import ProfileKind
from osprey_connectors.errors import BuildProfileError
from tests.apps._contract import with_contract

_MANIFEST = with_contract({"name": "knob", "containers": {"knob": {"runtime": "osprey"}}})


def _write_yaml(path: Path, body: dict[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(body, sort_keys=False), encoding="utf-8")
    return path


def _repo(tmp_path: Path, root: dict[str, Any]) -> Path:
    """A deployment repo with one application, ``knob``, and the given root profile."""
    _write_yaml(tmp_path / "apps" / "knob" / "app.yml", _MANIFEST)
    _write_yaml(tmp_path / "profile.yml", {"name": "site", **root})
    return tmp_path


def _login_refusal(body: dict[str, Any]) -> str:
    with pytest.raises(BuildProfileError) as excinfo:
        reject_unknown_kind_keys({"name": "ro", **body}, ProfileKind.TIER, "tiers/ro.yml")
    return str(excinfo.value)


def _parse_refusal(apps: Any) -> str:
    with pytest.raises(BuildProfileError) as excinfo:
        _parse_profile({"name": "site", "apps": apps})
    return str(excinfo.value)


# ---------------------------------------------------------------------------
# The profile's apps block
# ---------------------------------------------------------------------------


def test_the_apps_block_parses_config_and_service_axes() -> None:
    profile = _parse_profile(
        {
            "name": "site",
            "apps": {
                "knob": {
                    "config": {"step": 0.5, "labels": ["a"]},
                    "services": {"knob": {"network": "host", "env": ["HTTP_PROXY"]}},
                },
                "other": None,
            },
        }
    )

    knob = profile.apps["knob"]
    assert knob.config == {"step": 0.5, "labels": ["a"]}
    assert knob.services["knob"].network == "host"
    assert knob.services["knob"].env == ["HTTP_PROXY"]
    assert knob.shown is None
    assert profile.apps["other"].config == {}
    assert profile.lists == "add"


def test_a_profile_without_apps_has_none() -> None:
    profile = _parse_profile({"name": "site"})

    assert profile.apps == {}


@pytest.mark.parametrize(
    ("key", "hint"),
    [
        pytest.param("enabled", "remove the entry", id="enabled-names-removal-of-the-entry"),
        pytest.param("arm_writes", "control_system.writes", id="arm-writes-names-the-tier"),
    ],
)
def test_a_retired_app_key_is_refused_naming_its_fix(key: str, hint: str) -> None:
    message = _parse_refusal({"knob": {key: True}})

    assert f"apps.knob.{key}" in message
    assert hint in message


@pytest.mark.parametrize("key", sorted(_KNOWN_MCP_SERVER_KEYS))
def test_a_tool_server_key_is_refused_naming_the_projection(key: str) -> None:
    message = _parse_refusal({"knob": {key: "x"}})

    assert f"apps.knob.{key}" in message
    assert "projects mcp_servers.knob" in message


def test_an_unknown_entry_key_is_refused_naming_the_valid_keys() -> None:
    message = _parse_refusal({"knob": {"confg": {}}})

    assert "apps.knob.confg" in message
    assert "access, config, panel_hidden, services, shown" in message


@pytest.mark.parametrize("key", ["image", "ports", "volumes", "http"])
def test_a_service_carries_only_axis_keys(key: str) -> None:
    message = _parse_refusal({"knob": {"services": {"knob": {key: "x"}}}})

    assert f"apps.knob.services.knob.{key}" in message
    assert "env, mounts, network" in message


@pytest.mark.parametrize(
    ("entry", "words"),
    [
        ({"config": ["a"]}, "apps.knob.config must be a mapping"),
        ({"services": ["knob"]}, "apps.knob.services must be a mapping"),
        ({"services": {"knob": "host"}}, "apps.knob.services.knob must be a mapping"),
        ({"shown": "yes"}, "apps.knob.shown is 'yes', which is not a list of members"),
    ],
)
def test_entry_shapes_are_checked(entry: dict[str, Any], words: str) -> None:
    assert words in _parse_refusal({"knob": entry})


def test_the_block_must_be_a_mapping() -> None:
    assert "apps must be a mapping" in _parse_refusal(["knob"])


def test_lists_takes_own_or_add() -> None:
    assert _parse_profile({"name": "s", "lists": "own"}).lists == "own"
    with pytest.raises(BuildProfileError, match="lists must be one of own, add"):
        _parse_profile({"name": "s", "lists": "all"})


# ---------------------------------------------------------------------------
# Closed against the manifest
# ---------------------------------------------------------------------------


def test_a_listed_application_loads(tmp_path: Path) -> None:
    repo = _repo(tmp_path, {"apps": {"knob": {"services": {"knob": {"network": "host"}}}}})

    loaded = load_profile_document(repo / "profile.yml")

    assert loaded.profile.apps["knob"].services["knob"].network == "host"


def test_an_unknown_application_is_refused(tmp_path: Path) -> None:
    repo = _repo(tmp_path, {"apps": {"knobs": {}}})

    with pytest.raises(BuildProfileError) as excinfo:
        load_profile_document(repo / "profile.yml")

    message = str(excinfo.value)
    assert "apps.knobs" in message
    assert "no application" in message
    assert "knob" in message.split("apps.knobs", 1)[1]


def test_a_service_the_manifest_does_not_declare_is_refused(tmp_path: Path) -> None:
    repo = _repo(tmp_path, {"apps": {"knob": {"services": {"worker": {"network": "host"}}}}})

    with pytest.raises(BuildProfileError, match=r"apps\.knob\.services\.worker"):
        load_profile_document(repo / "profile.yml")


@pytest.mark.parametrize(
    ("axes", "words"),
    [
        ({"network": "lan"}, "apps.knob.services.knob.network must be one of bridge, host"),
        ({"env": "HTTP_PROXY"}, "apps.knob.services.knob.env must be a list"),
        ({"mounts": "/nfs/lattices"}, "apps.knob.services.knob.mounts must be a list"),
        ({"mounts": ["/nfs/lattices:/lattices"]}, "mounts[0] must be a mapping"),
        ({"mounts": [{"source": "/nfs/lattices"}]}, "mounts[0] lacks target"),
        (
            {"mounts": [{"source": "/nfs", "target": "/lattices", "read_only": False}]},
            "mounts[0].read_only is not a key of a mount (source, target): every mount is "
            "read-only",
        ),
        (
            {"mounts": [{"source": "lattices", "target": "/lattices"}]},
            "mounts[0].source must be an absolute host path (got 'lattices')",
        ),
        (
            {"mounts": [{"source": "$HOME/lattices", "target": "/lattices"}]},
            "mounts[0].source may not carry a variable",
        ),
        (
            {"mounts": [{"source": "/nfs/lattices", "target": "lattices"}]},
            "mounts[0].target must be an absolute container path (got 'lattices')",
        ),
        (
            {"mounts": [{"source": "/nfs/lattices", "target": "/data/../app"}]},
            "mounts[0].target may not carry `..`",
        ),
        (
            {"mounts": [{"source": "/nfs/lattices", "target": "/app/project/decks"}]},
            "mounts[0].target is inside /app, which the container's own files and binds use",
        ),
        (
            {"mounts": [{"source": "/nfs/lattices", "target": "/"}]},
            "mounts[0].target is the container's root",
        ),
        (
            {
                "mounts": [
                    {"source": "/nfs/a", "target": "/lattices"},
                    {"source": "/nfs/b", "target": "/lattices/"},
                ]
            },
            "mounts[1].target /lattices is already the target of apps.knob.services.knob.mounts[0]",
        ),
    ],
)
def test_service_axes_are_validated(tmp_path: Path, axes: dict[str, Any], words: str) -> None:
    repo = _repo(tmp_path, {"apps": {"knob": {"services": {"knob": axes}}}})

    with pytest.raises(BuildProfileError) as excinfo:
        load_profile_document(repo / "profile.yml")

    assert words in str(excinfo.value)


def test_a_runtime_container_takes_read_only_mounts(tmp_path: Path) -> None:
    mounts = [{"source": "/nfs/oag/lattices", "target": "/lattices"}]
    repo = _repo(tmp_path, {"apps": {"knob": {"services": {"knob": {"mounts": mounts}}}}})

    loaded = load_profile_document(repo / "profile.yml")

    assert loaded.profile.apps["knob"].services["knob"].mounts == mounts


def test_an_image_container_states_its_binds_in_its_fragment(tmp_path: Path) -> None:
    manifest = {"contract": 1, "name": "knob", "containers": {"knob": {"image": "redis:7"}}}
    mounts = [{"source": "/nfs/oag/lattices", "target": "/lattices"}]
    repo = _repo(tmp_path, {"apps": {"knob": {"services": {"knob": {"mounts": mounts}}}}})
    _write_yaml(tmp_path / "apps" / "knob" / "app.yml", manifest)
    (tmp_path / "apps" / "knob" / "compose" / "knob").mkdir(parents=True)
    (tmp_path / "apps" / "knob" / "compose" / "knob" / "docker-compose.yml.j2").write_text(
        "services:\n  {{ service_key }}:\n    image: {{ service.image }}\n", encoding="utf-8"
    )

    with pytest.raises(BuildProfileError) as excinfo:
        load_profile_document(repo / "profile.yml")

    assert (
        "apps.knob.services.knob.mounts is for a runtime: osprey container; knob runs its "
        "own image, whose compose fragment states its binds" in str(excinfo.value)
    )


def test_a_manifest_refusal_reaches_validate_as_its_violations(tmp_path: Path, runner) -> None:
    from osprey.apps.errors import AppsRefusedError
    from osprey.cli.validate_cmd import validate

    repo = _repo(tmp_path, {"apps": {"knob": {}}})
    _write_yaml(repo / "apps" / "knob" / "app.yml", {**_MANIFEST, "colour": "blue"})

    result = runner.invoke(validate, [str(repo / "profile.yml")])
    with pytest.raises(AppsRefusedError) as excinfo:
        load_profile_document(repo / "profile.yml")

    assert [v.rule for v in excinfo.value.violations] == ["extra_forbidden"]
    assert result.exit_code == 2, result.output
    assert "apps/knob/app.yml: colour: " in result.output
    assert "[extra_forbidden]" in result.output
    assert "1 violation(s)." in result.output


def test_a_manifest_refusal_is_a_profile_error_to_every_other_reader(tmp_path: Path) -> None:
    # A command that only asks whether the profile resolves (a profile card, the
    # scaffold, a tolerant loop over logins) catches BuildProfileError or
    # ConfigurationError; the refusal reaches it as one, never as a traceback.
    from osprey_connectors.errors import ConfigurationError

    repo = _repo(tmp_path, {"apps": {"knob": {}}})
    _write_yaml(repo / "apps" / "knob" / "app.yml", {**_MANIFEST, "colour": "blue"})

    with pytest.raises(ConfigurationError) as excinfo:
        load_profile_document(repo / "profile.yml")

    assert isinstance(excinfo.value, BuildProfileError)
    assert "apps/knob/app.yml: colour: " in str(excinfo.value)
    assert "[extra_forbidden]" in str(excinfo.value)


def test_a_manifest_refusal_is_reported_beside_the_other_profile_errors(tmp_path: Path) -> None:
    from osprey.apps.errors import AppsRefusedError

    repo = _repo(tmp_path, {"apps": {"knob": {}}, "channel_finder_mode": "bogus"})
    _write_yaml(repo / "apps" / "knob" / "app.yml", {**_MANIFEST, "colour": "blue"})

    with pytest.raises(AppsRefusedError) as excinfo:
        load_profile_document(repo / "profile.yml")

    assert [v.rule for v in excinfo.value.violations] == ["extra_forbidden"]
    assert any("channel_finder_mode" in error for error in excinfo.value.errors)
    assert "channel_finder_mode" in str(excinfo.value)


def test_the_profile_may_not_spell_lists(tmp_path: Path) -> None:
    repo = _repo(tmp_path, {"lists": "own", "apps": {"knob": {}}})

    with pytest.raises(BuildProfileError) as excinfo:
        load_profile_document(repo / "profile.yml")

    message = str(excinfo.value)
    assert "lists" in message
    assert "tiers/" in message


def test_a_login_render_refuses_a_root_lists(tmp_path: Path) -> None:
    repo = _repo(tmp_path, {"lists": "own", "apps": {"knob": {}}})
    layer = _write_yaml(repo / "tiers" / "ro.yml", {"name": "ro"})

    with pytest.raises(BuildProfileError, match="lists"):
        load_profile_document(layer)


# ---------------------------------------------------------------------------
# An application's line: who sees it, whose panel is hidden, who opens it
# ---------------------------------------------------------------------------


def test_a_member_list_naming_the_host_loads(tmp_path: Path) -> None:
    repo = _repo(tmp_path, {"apps": {"knob": {"shown": ["host", "tier:admin", "alice"]}}})

    profile = load_profile_document(repo / "profile.yml").profile

    assert profile.apps["knob"].shown == ("host", "tier:admin", "alice")


def test_an_empty_member_list_shows_the_application_to_nobody() -> None:
    profile = _parse_profile({"name": "site", "apps": {"knob": {"shown": []}}})

    assert profile.apps["knob"].shown == ()


def test_an_absent_line_keeps_the_default() -> None:
    knob = _parse_profile({"name": "site", "apps": {"knob": {}}}).apps["knob"]

    assert knob.shown is None
    assert knob.panel_hidden == {}
    assert knob.access is None


def test_panel_hidden_and_access_are_keyed_by_members(tmp_path: Path) -> None:
    line = {
        "shown": ["host", "tier:admin", "alice"],
        "panel_hidden": {"host": True, "tier:admin": False},
        "access": {"tier:admin": ["self"], "alice": ["user:bob@example.org"]},
    }
    repo = _repo(tmp_path, {"apps": {"knob": line}})

    knob = load_profile_document(repo / "profile.yml").profile.apps["knob"]

    assert knob.panel_hidden == {"host": True, "tier:admin": False}
    assert knob.access == {"tier:admin": ["self"], "alice": ["user:bob@example.org"]}


@pytest.mark.parametrize("value", [True, False])
def test_a_boolean_shown_is_refused_naming_the_member_list(value: bool) -> None:
    message = _parse_refusal({"knob": {"shown": value}})

    assert f"apps.knob.shown: {str(value).lower()}" in message
    assert "[host, ...]" in message
    assert "`host` to keep knob on the host render" in message
    assert "`[]` for nobody" in message
    assert "profile.yml" in message
    assert "osprey init --revalidate" in message


def test_a_boolean_panel_hidden_is_refused_naming_the_mapping() -> None:
    message = _parse_refusal({"knob": {"panel_hidden": True}})

    assert "apps.knob.panel_hidden: true" in message
    assert "mapping from member to true or false" in message
    assert "osprey init --revalidate" in message


@pytest.mark.parametrize("access", [["roster"], "roster"])
def test_a_single_access_set_is_refused_naming_the_mapping(access: Any) -> None:
    message = _parse_refusal({"knob": {"access": access}})

    assert "apps.knob.access" in message
    assert "mapping from member to the access set" in message
    assert "osprey init --revalidate" in message


@pytest.mark.parametrize(
    ("line", "words"),
    [
        pytest.param({"shown": "host"}, "apps.knob.shown is 'host'", id="shown-not-a-list"),
        pytest.param({"shown": ["self"]}, "a member 'self'", id="shown-self"),
        pytest.param({"shown": ["domain:example.org"]}, "'domain:' admits", id="shown-domain"),
        pytest.param(
            {"panel_hidden": ["host"]},
            "apps.knob.panel_hidden must be a mapping",
            id="panel-hidden-not-a-mapping",
        ),
        pytest.param({"panel_hidden": {"self": True}}, "a member 'self'", id="panel-hidden-self"),
        pytest.param(
            {"panel_hidden": {"host": "yes"}},
            "apps.knob.panel_hidden['host'] must be true or false",
            id="panel-hidden-not-a-boolean",
        ),
        pytest.param(
            {"access": 3}, "apps.knob.access must be a mapping", id="access-not-a-mapping"
        ),
        pytest.param({"access": {"self": ["roster"]}}, "a member 'self'", id="access-key-self"),
        pytest.param(
            {"access": {"domain:example.org": ["roster"]}},
            "'domain:' admits",
            id="access-key-domain",
        ),
        pytest.param(
            {"access": {"user:": ["roster"]}}, "no usable identity", id="access-key-empty-user"
        ),
    ],
)
def test_line_members_are_read_by_the_app_line_grammar(line: dict[str, Any], words: str) -> None:
    assert words in _parse_refusal({"knob": line})


@pytest.mark.parametrize(
    "member", ["host", "roster", "tier:admin", "user:bob@example.org", "alice"]
)
def test_every_app_line_member_keys_access(member: str) -> None:
    profile = _parse_profile({"name": "site", "apps": {"knob": {"access": {member: ["roster"]}}}})

    assert profile.apps["knob"].access == {member: ["roster"]}


def test_an_access_value_is_read_as_an_access_set(tmp_path: Path) -> None:
    repo = _repo(tmp_path, {"apps": {"knob": {"access": {"tier:admin": ["host"]}}}})

    with pytest.raises(BuildProfileError) as excinfo:
        load_profile_document(repo / "profile.yml")

    message = str(excinfo.value)
    assert "apps.knob.access" in message
    assert "names the host render" in message
    assert "'tier:admin'" in message


# ---------------------------------------------------------------------------
# A login file carries no apps:
# ---------------------------------------------------------------------------


def test_apps_is_a_deployment_key() -> None:
    assert "apps" in ROOT_ONLY_KEYS
    assert "apps" not in TIER_KIND_KEYS


def test_a_login_file_spelling_apps_is_refused_naming_the_profile() -> None:
    message = _login_refusal({"apps": {"knob": {"shown": ["tier:ro"]}}})

    assert "tiers/ro.yml" in message
    assert "'apps' (legal only in the deployment's profile.yml)" in message
    assert "apps.knob" in message
    assert "a login file no longer selects applications" in message
    assert "apps.<app>.shown: [host, tier:<tier>]" in message
    assert "osprey init --revalidate" in message


def test_a_login_file_spelling_apps_is_refused_when_loaded(tmp_path: Path) -> None:
    repo = _repo(tmp_path, {"apps": {"knob": {}}})
    layer = _write_yaml(repo / "tiers" / "x.yml", {"name": "x", "apps": {"knob": {"config": {}}}})

    with pytest.raises(BuildProfileError) as excinfo:
        load_profile_document(layer)

    message = str(excinfo.value)
    assert "tiers/x.yml" in message
    assert "profile.yml" in message
    assert "apps.knob" in message


def test_a_login_files_boolean_shown_is_refused_naming_the_profile(tmp_path: Path) -> None:
    repo = _repo(tmp_path, {"apps": {"knob": {}}})
    layer = _write_yaml(repo / "tiers" / "x.yml", {"name": "x", "apps": {"knob": {"shown": True}}})

    with pytest.raises(BuildProfileError) as excinfo:
        load_profile_document(layer)

    message = str(excinfo.value)
    assert "tiers/x.yml" in message
    assert "apps.knob.shown: true" in message
    assert "profile.yml" in message
    assert "osprey init --revalidate" in message


def test_validate_refuses_a_login_file_as_the_loader_does(tmp_path: Path, runner) -> None:
    from osprey.cli.validate_cmd import validate

    repo = _repo(tmp_path, {})
    layer = _write_yaml(repo / "tiers" / "ro.yml", {"name": "ro", "apps": {"knob": {"config": {}}}})

    result = runner.invoke(validate, [str(layer)])
    with pytest.raises(BuildProfileError) as excinfo:
        load_profile_document(layer)

    assert result.exit_code == 2, result.output
    assert "apps.knob" in result.output
    assert "apps.knob" in str(excinfo.value)


@pytest.mark.parametrize("key", ["exclude", "extends"])
def test_a_login_never_subtracts_or_inherits(key: str) -> None:
    message = _login_refusal({key: {"apps": ["knob"]}})

    assert f"{key!r} (legal only in the deployment's profile.yml)" in message


def test_a_login_lists_value_is_checked() -> None:
    assert "lists must be one of own, add" in _login_refusal({"lists": "none"})


def test_a_login_reports_unknown_keys_and_its_apps_at_once() -> None:
    message = _login_refusal({"port_base": 9000, "apps": {"knob": {}}})

    assert "'port_base'" in message
    assert "'apps' (legal only in the deployment's profile.yml)" in message


def test_a_login_renders_the_deployments_lines(tmp_path: Path) -> None:
    line = {"config": {"step": 1}, "shown": ["tier:ro"], "panel_hidden": {"tier:ro": True}}
    repo = _repo(tmp_path, {"apps": {"knob": line}})
    layer = _write_yaml(repo / "tiers" / "ro.yml", {"name": "ro", "lists": "own"})

    knob = load_profile_document(layer).profile.apps["knob"]

    assert knob.config == {"step": 1}
    assert knob.shown == ("tier:ro",)
    assert knob.panel_hidden == {"tier:ro": True}


# ---------------------------------------------------------------------------
# The same refusals in a variant overlay, an extends base and --set
# ---------------------------------------------------------------------------


def _resolve(repo: Path, *overlays: dict[str, Any], set_pairs: tuple[str, ...] = ()) -> Any:
    paths = tuple(
        _write_yaml(repo / "profiles" / f"v{index}.yml", overlay)
        for index, overlay in enumerate(overlays)
    )
    profile, _ = resolve_build_profile(
        repo / "profile.yml", None, overlays=paths, set_pairs=set_pairs
    )
    return profile


def test_a_variant_overlays_boolean_shown_is_refused(tmp_path: Path) -> None:
    repo = _repo(tmp_path, {"apps": {"knob": {"shown": ["host"]}}})

    with pytest.raises(BuildProfileError) as excinfo:
        _resolve(repo, {"apps": {"knob": {"shown": True}}})

    message = str(excinfo.value)
    assert "v0.yml" in message
    assert "apps.knob.shown: true" in message
    assert "osprey init --revalidate" in message


def test_a_variant_overlays_list_access_is_refused(tmp_path: Path) -> None:
    repo = _repo(tmp_path, {"apps": {"knob": {}}})

    with pytest.raises(BuildProfileError, match=r"apps\.knob\.access"):
        _resolve(repo, {"apps": {"knob": {"access": ["roster"]}}})


def test_an_extends_bases_boolean_shown_is_refused_even_when_replaced(tmp_path: Path) -> None:
    _write_yaml(tmp_path / "base.yml", {"name": "base", "apps": {"knob": {"shown": True}}})
    repo = _repo(tmp_path, {"extends": "./base.yml", "apps": {"knob": {"shown": ["host"]}}})

    with pytest.raises(BuildProfileError) as excinfo:
        load_profile_document(repo / "profile.yml")

    message = str(excinfo.value)
    assert "base.yml" in message
    assert "apps.knob.shown: true" in message


def test_a_set_pair_spelling_a_boolean_shown_is_refused(tmp_path: Path) -> None:
    repo = _repo(tmp_path, {"apps": {"knob": {}}})

    with pytest.raises(BuildProfileError) as excinfo:
        _resolve(repo, set_pairs=("apps.knob.shown=true",))

    message = str(excinfo.value)
    assert "--set" in message
    assert "apps.knob.shown=[host, tier:<tier>]" in message


# ---------------------------------------------------------------------------
# The merge rule: a line's shown and each member's access replace
# ---------------------------------------------------------------------------


def test_an_overlays_empty_line_shows_the_application_to_nobody(tmp_path: Path) -> None:
    repo = _repo(tmp_path, {"apps": {"knob": {"shown": ["host", "tier:admin"]}}})

    profile = _resolve(repo, {"apps": {"knob": {"shown": []}}})

    assert profile.apps["knob"].shown == ()


def test_an_overlay_narrows_a_line(tmp_path: Path) -> None:
    repo = _repo(tmp_path, {"apps": {"knob": {"shown": ["host", "tier:admin", "alice"]}}})

    profile = _resolve(repo, {"apps": {"knob": {"shown": ["tier:admin"]}}})

    assert profile.apps["knob"].shown == ("tier:admin",)


@pytest.mark.parametrize(
    ("child", "expected"),
    [
        pytest.param([], (), id="empty-is-nobody"),
        pytest.param(["tier:admin"], ("tier:admin",), id="narrows"),
    ],
)
def test_a_profile_over_its_extends_base_replaces_the_line(
    tmp_path: Path, child: list[str], expected: tuple[str, ...]
) -> None:
    _write_yaml(
        tmp_path / "base.yml",
        {"name": "base", "apps": {"knob": {"shown": ["host", "tier:admin", "alice"]}}},
    )
    repo = _repo(tmp_path, {"extends": "./base.yml", "apps": {"knob": {"shown": child}}})

    profile = load_profile_document(repo / "profile.yml").profile

    assert profile.apps["knob"].shown == expected


def test_an_overlay_replaces_one_members_access_and_keeps_the_rest(tmp_path: Path) -> None:
    line = {
        "config": {"step": 1},
        "panel_hidden": {"host": True, "tier:admin": False},
        "access": {"tier:admin": ["self", "alice"], "roster": ["roster"]},
    }
    repo = _repo(tmp_path, {"apps": {"knob": line}})

    profile = _resolve(
        repo,
        {
            "apps": {
                "knob": {
                    "panel_hidden": {"tier:admin": True},
                    "access": {"tier:admin": ["bob"]},
                    "config": {"limit": 2},
                }
            }
        },
    )

    knob = profile.apps["knob"]
    assert knob.access == {"tier:admin": ["bob"], "roster": ["roster"]}
    assert knob.panel_hidden == {"host": True, "tier:admin": True}
    assert knob.config == {"step": 1, "limit": 2}


def test_an_overlay_without_a_line_keeps_the_roots(tmp_path: Path) -> None:
    repo = _repo(tmp_path, {"apps": {"knob": {"shown": ["host", "tier:admin"]}}})

    profile = _resolve(repo, {"apps": {"knob": {"config": {"step": 1}}}})

    assert profile.apps["knob"].shown == ("host", "tier:admin")


def test_set_replaces_a_line(tmp_path: Path) -> None:
    repo = _repo(tmp_path, {"apps": {"knob": {"shown": ["host", "tier:admin", "alice"]}}})

    profile = _resolve(repo, set_pairs=("apps.knob.shown=[tier:admin]",))

    assert profile.apps["knob"].shown == ("tier:admin",)


def test_set_replaces_one_members_access(tmp_path: Path) -> None:
    line = {"access": {"tier:admin": ["self", "carol"], "roster": ["roster"]}}
    repo = _repo(tmp_path, {"apps": {"knob": line}})

    profile = _resolve(repo, set_pairs=("apps.knob.access.tier:admin=[alice]",))

    assert profile.apps["knob"].access == {"tier:admin": ["alice"], "roster": ["roster"]}


def test_a_nested_key_named_apps_still_unions() -> None:
    base = {"mcp_servers": {"srv": {"apps": ["a", "b"]}}, "apps": {"knob": {"shown": ["host"]}}}
    child = {"mcp_servers": {"srv": {"apps": ["c"]}}, "apps": {"knob": {"shown": ["alice"]}}}

    merged = _deep_merge(base, child)

    assert merged["mcp_servers"]["srv"]["apps"] == ["a", "b", "c"]
    assert merged["apps"]["knob"]["shown"] == ["alice"]


def test_a_nested_apps_entry_is_not_an_application_line() -> None:
    base = {"config": {"apps": {"knob": {"shown": ["host"]}}}}
    child = {"config": {"apps": {"knob": {"shown": ["alice"]}}}}

    merged = _deep_merge(base, child)

    assert merged["config"]["apps"]["knob"]["shown"] == ["host", "alice"]


def test_a_root_apps_block_still_merges_unrelated_lists() -> None:
    base = {"apps": {"knob": {"services": {"knob": {"env": ["A"]}}}}, "hooks": ["h1"]}
    child = {"apps": {"knob": {"services": {"knob": {"env": ["B"]}}}}, "hooks": ["h2"]}

    merged = _deep_merge(base, child)

    assert merged["apps"]["knob"]["services"]["knob"]["env"] == ["A", "B"]
    assert merged["hooks"] == ["h1", "h2"]


# ---------------------------------------------------------------------------
# Application panels
# ---------------------------------------------------------------------------

_PANEL_MANIFEST = {
    **_MANIFEST,
    "panel": {"id": "knob-board", "label": "Knob", "container": "knob"},
}


def _panel_repo(tmp_path: Path, **keys: Any) -> Path:
    repo = _repo(tmp_path, {"apps": {"knob": {"shown": ["tier:ro"]}}, **keys})
    _write_yaml(repo / "apps" / "knob" / "app.yml", _PANEL_MANIFEST)
    return repo


def test_a_profile_may_open_on_a_listed_applications_panel(tmp_path: Path) -> None:
    """Which render shows the panel is judged per render group, not here."""
    repo = _panel_repo(tmp_path, default_panel="knob-board")

    profile = load_profile_document(repo / "profile.yml").profile

    assert profile.default_panel == "knob-board"


def test_a_preset_may_lay_out_a_listed_applications_panel(tmp_path: Path) -> None:
    presets = {"Knob": {"tabs": ["knob-board"]}}
    repo = _panel_repo(tmp_path, panel_presets=presets)

    profile = load_profile_document(repo / "profile.yml").profile

    assert profile.panel_presets == presets


def test_an_unknown_default_panel_is_still_refused(tmp_path: Path) -> None:
    repo = _panel_repo(tmp_path, default_panel="knob-bored")

    with pytest.raises(BuildProfileError, match="Unknown default_panel 'knob-bored'"):
        load_profile_document(repo / "profile.yml")


@pytest.mark.parametrize(("shown", "expected"), [(True, {"knob-board"}), (False, set())])
def test_shown_app_panels_follow_the_selection(
    tmp_path: Path, shown: bool, expected: set[str]
) -> None:
    from osprey.apps.rules import AppSelection, LoginSelection

    repo = _panel_repo(tmp_path)
    profile = load_profile_document(repo / "profile.yml").profile
    selection = LoginSelection(
        audience="person",
        apps={"knob": AppSelection(shown=shown)},
        tier="never",
        shared_cards=(),
    )

    assert set(profile.shown_app_panels(repo, selection)) == expected
